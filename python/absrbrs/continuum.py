"""The water-vapour continuum.

The sum over the lines of H2O, each cut off 25 cm^-1 from its centre, leaves out part of the
absorption: the lines' far wings and whatever else varies slowly with the wavenumber. The
continuum supplies it, as smooth coefficients fitted to measurements. MT_CKD, the most used one,
is defined so that it contains the lines' pedestals (each line's value at its cutoff) too, so
the lines go with it in this way::

    lines = absrbrs.cross_section(h2o, subtract_pedestal=True, cutoff=25.0, **where)
    continuum = absrbrs.WaterContinuum.from_mt_ckd("absco-ref_wv-mt-ckd.nc")
    total = lines.values + continuum.cross_section(**where).values

With the lines' pedestals left in, they would be counted twice.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from absrbrs import _absrbrs
from absrbrs._convert import read_only, real, reals
from absrbrs.engine import (
    CrossSection,
    _caller_order,
    _check_size,
    _conditions,
    _derivative_names,
    _sorted_grid,
    _threads,
)

__all__ = ["WaterContinuum"]


class WaterContinuum:
    """The water-vapour continuum of a set of coefficients, in MT_CKD's form.

    The cross section per H2O molecule at the wavenumber nu is, with t = T_ref/T,

    R(nu, T) (C_s(nu) t^n(nu) VMR + C_f(nu) (1 - VMR)) t p/p_ref,

    where R = nu tanh(c2 nu/(2 T)) is the radiation term, C_s and C_f are the self and the foreign
    coefficients at T_ref and p_ref, and n is the exponent of the self coefficient. It is
    evaluated at the nodes, whose wavenumbers are uniformly spaced, and interpolated between them
    with a cubic, as MT_CKD does; outside the nodes it is zero.

    Build one with :meth:`from_mt_ckd` or :meth:`from_arrays`; the constructor is not public. A
    continuum is immutable, and every array property returns a fresh read-only copy.
    """

    __slots__ = ("_inner",)
    _inner: _absrbrs.WaterContinuum

    def __init__(self) -> None:
        raise TypeError("use WaterContinuum.from_mt_ckd or WaterContinuum.from_arrays")

    @classmethod
    def _wrap(cls, inner: _absrbrs.WaterContinuum) -> WaterContinuum:
        self = cls.__new__(cls)
        self._inner = inner
        return self

    @classmethod
    def from_mt_ckd(
        cls, path: str | os.PathLike[str], *, foreign: str = "standard"
    ) -> WaterContinuum:
        """The MT_CKD continuum, from AER's file ``absco-ref_wv-mt-ckd.nc``.

        The file is in the ``data`` directory of https://github.com/AER-RC/MT_CKD_H2O, and
        linked from https://hitran.org/mtckd/. absrbrs does not contain it, and absrbrs's licence
        does not cover it: AER licenses it for scientific and research purposes only, and not for
        use in a commercial product without its written consent (see the ``LICENSE.md`` that
        comes with it).

        Parameters
        ----------
        path : str or os.PathLike
            The file (versions 4.0.1 to 4.3 have been checked).
        foreign : {"standard", "closure"}, optional
            Which foreign coefficients to use: the model's own, or the alternative that AER gives
            since version 4.2 for the infrared window, which brings calculations into agreement
            with measured surface radiances, presumably because it includes the radiative effect
            of aerosols.

        Raises
        ------
        InvalidInputError
            If ``foreign`` is not one of the two.
        ParseError
            If the file is not a netCDF file in the classic format (as AER's is), or does not
            have the coefficients, or they are invalid.
        OSError
            If the file cannot be read.
        """
        if not isinstance(foreign, str):
            raise TypeError(f"foreign must be a str, not {type(foreign).__name__}")
        return cls._wrap(_absrbrs.WaterContinuum.from_mt_ckd(path, foreign))

    @classmethod
    def from_arrays(
        cls,
        *,
        wavenumber: ArrayLike,
        self_coefficient: ArrayLike,
        self_exponent: ArrayLike,
        foreign_coefficient: ArrayLike,
        reference_temperature: float,
        reference_pressure: float,
    ) -> WaterContinuum:
        """A continuum with the given coefficients.

        Parameters
        ----------
        wavenumber : array_like
            The nodes, cm^-1: at least two, increasing in equal steps.
        self_coefficient, foreign_coefficient : array_like
            C_s and C_f at the nodes, cm^2/(molecule cm^-1); non-negative.
        self_exponent : array_like
            n at the nodes.
        reference_temperature, reference_pressure : float
            T_ref (K) and p_ref (Pa) of the coefficients.

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If a value is invalid or the columns differ in length.
        """
        columns = [
            reals(name, name, values)
            for name, values in (
                ("wavenumber", wavenumber),
                ("self_coefficient", self_coefficient),
                ("self_exponent", self_exponent),
                ("foreign_coefficient", foreign_coefficient),
            )
        ]
        return cls._wrap(
            _absrbrs.WaterContinuum.from_columns(
                *columns,
                real("reference_temperature", reference_temperature),
                real("reference_pressure", reference_pressure),
            )
        )

    @property
    def title(self) -> str:
        """The title of the file, which names the model's version ("" without one)."""
        return self._inner.title()

    @property
    def wavenumber(self) -> NDArray[np.float64]:
        """The nodes, cm^-1."""
        return read_only(self._inner.column("wavenumber"))

    @property
    def self_coefficient(self) -> NDArray[np.float64]:
        """C_s at the nodes, cm^2/(molecule cm^-1)."""
        return read_only(self._inner.column("self_coefficient"))

    @property
    def self_exponent(self) -> NDArray[np.float64]:
        """n at the nodes."""
        return read_only(self._inner.column("self_exponent"))

    @property
    def foreign_coefficient(self) -> NDArray[np.float64]:
        """C_f at the nodes, cm^2/(molecule cm^-1)."""
        return read_only(self._inner.column("foreign_coefficient"))

    @property
    def reference_temperature(self) -> float:
        """T_ref, K."""
        return self._inner.reference()[0]

    @property
    def reference_pressure(self) -> float:
        """p_ref, Pa."""
        return self._inner.reference()[1]

    def __repr__(self) -> str:
        nu = self.wavenumber
        title = f"{self.title!r}, " if self.title else ""
        return f"WaterContinuum({title}{nu.size} nodes, {nu[0]:g} to {nu[-1]:g} cm^-1)"

    def cross_section(
        self,
        *,
        wavenumber: ArrayLike,
        temperature: ArrayLike,
        pressure: ArrayLike,
        vmr: ArrayLike,
        derivatives: str | Sequence[str] = (),
        num_threads: int = 1,
    ) -> CrossSection:
        """The continuum's cross sections, m^2 per H2O molecule, and optionally their derivatives.

        Parameters
        ----------
        wavenumber, temperature, pressure, vmr, derivatives, num_threads
            As for :meth:`absrbrs.LineByLine.cross_section`; ``vmr`` is that of H2O.

        Returns
        -------
        CrossSection
            In the shape of :meth:`absrbrs.LineByLine.cross_section`'s for the same arguments, so
            that the values, and the derivatives, can be added.

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            As :meth:`absrbrs.LineByLine.cross_section`.
        MemoryError
            If the outputs cannot be allocated.
        RuntimeError
            If a thread pool for ``num_threads`` cannot be built.
        """
        nu = reals("wavenumber", "wavenumber", wavenumber)
        t, p, x = _conditions(temperature, pressure, vmr)
        names = _derivative_names(derivatives)
        threads = _threads(num_threads)
        _check_size(t.shape, nu.size, len(names))
        grid, order = _sorted_grid(nu)
        t, p, x = np.array(t), np.array(p), np.array(x)
        values, jac = self._inner.cross_section(
            grid, t.ravel(), p.ravel(), x.ravel(), names, threads
        )
        shape = (*t.shape, nu.size)
        jac = jac.reshape((len(names), *shape))
        return CrossSection(
            _caller_order(values.reshape(shape), order),
            {name: _caller_order(jac[k], order) for k, name in enumerate(names)},
            read_only(nu.copy()),
            read_only(t),
            read_only(p),
            read_only(x),
        )
