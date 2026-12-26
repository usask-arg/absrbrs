"""The continua of water vapour and of carbon dioxide, and collision-induced absorption.

They vary slowly with the wavenumber, come from tables instead of a line list, and are added to
the cross sections of the lines.

The sum over the lines of H2O, each cut off 25 cm^-1 from its centre, leaves out part of the
absorption: the lines' far wings and whatever else varies slowly with the wavenumber. The
continuum supplies it, as smooth coefficients fitted to measurements. MT_CKD, the most used one,
is defined so that it contains the lines' pedestals (each line's value at its cutoff) too, so
the lines go with it in this way::

    mt_ckd = dict(cutoff=25.0, van_vleck_huber=True)
    lines = absrbrs.cross_section(h2o, subtract_pedestal=True, **mt_ckd, **where)
    continuum = absrbrs.WaterContinuum.from_mt_ckd("absco-ref_wv-mt-ckd.nc")
    total = lines.values + continuum.cross_section(**where).values

With the lines' pedestals left in, they would be counted twice. The Van Vleck-Huber shape is that of
the lines that MT_CKD was fitted with; it matters at low wavenumbers.

MT_CKD's continuum of CO2 goes with lines that are tapered to zero at the cutoff instead, and that
have the line mixing of AER's line file::

    co2 = absrbrs.LineList.from_aer("02_CO2")
    lines = absrbrs.cross_section(co2, taper=True, **mt_ckd, **where)
    continuum = absrbrs.CarbonDioxideContinuum.from_mt_ckd("mt-ckd.nc")
    total = lines.values + continuum.cross_section(**where).values

Collision-induced absorption is that of a pair of colliding molecules, A and B, that neither
absorbs alone. For O2 and N2, whose own lines are weak, it is nearly all of the absorption near
6.4 and 4.3 um in the lower atmosphere, and about half of that by O2 near 1.27 um at the surface.
HITRAN tabulates it. The cross sections are per molecule of A, for a VMR of the partner B::

    lines = absrbrs.cross_section(o2, vmr=0.2095, **where)
    o2_o2 = absrbrs.CollisionInducedAbsorption.from_hitran("O2-O2_2024.cia")
    o2_n2 = absrbrs.CollisionInducedAbsorption.from_hitran("O2-N2_2024.cia")
    total = (
        lines.values
        + o2_o2.cross_section(partner_vmr=0.2095, **where).values
        + o2_n2.cross_section(partner_vmr=0.7808, **where).values
    )

MT_CKD has its own for N2 and O2, from the same file as its continuum of CO2::

    o2_air = absrbrs.CollisionInducedAbsorption.from_mt_ckd("mt-ckd.nc", "O2-air")
    total = lines.values + o2_air.cross_section(partner_vmr=1.0, **where).values
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from absrbrs import _absrbrs, _mt_ckd
from absrbrs._convert import invalid_input, read_only, real, reals
from absrbrs.engine import (
    CrossSection,
    _caller_order,
    _check_size,
    _conditions,
    _derivative_names,
    _sorted_grid,
    _threads,
)

__all__ = ["CarbonDioxideContinuum", "CollisionInducedAbsorption", "WaterContinuum"]


class _Table(Protocol):
    """What the extension's classes of this module have in common."""

    def cross_section(
        self,
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        derivatives: list[str],
        num_threads: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


def _cross_section(
    table: _Table,
    wavenumber: ArrayLike,
    conditions: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    derivatives: str | Sequence[str],
    num_threads: int,
) -> CrossSection:
    """The table's cross sections for the broadcast conditions (see ``_conditions``)."""
    nu = reals("wavenumber", "wavenumber", wavenumber)
    names = _derivative_names(derivatives)
    threads = _threads(num_threads)
    _check_size(conditions[0].shape, nu.size, len(names))
    grid, order = _sorted_grid(nu)
    t, p, x = (np.array(a) for a in conditions)
    values, jac = table.cross_section(grid, t.ravel(), p.ravel(), x.ravel(), names, threads)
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
        conditions = _conditions(temperature, pressure, vmr)
        return _cross_section(self._inner, wavenumber, conditions, derivatives, num_threads)


class CarbonDioxideContinuum:
    """The continuum of CO2 in air of a set of coefficients, in MT_CKD's form.

    The cross section per CO2 molecule at the wavenumber nu is, with t = T_ref/T,

    R(nu, T) C(nu) t^n(nu) t p/p_ref,

    where R = nu tanh(c2 nu/(2 T)) is the radiation term, C is the coefficient at T_ref and p_ref,
    and n is its exponent. It is proportional to the density of the air and does not depend on the
    VMR of CO2. It is evaluated at the nodes, whose wavenumbers are uniformly spaced, and
    interpolated between them with a cubic, as MT_CKD does; outside the nodes it is zero.

    MT_CKD's is defined for lines that are tapered (``taper=True``) with ``cutoff=25.0``, the
    default, and that have first-order line mixing, as those of AER's line file do
    (:meth:`absrbrs.LineList.from_aer`). Added to lines that are not tapered it counts their wings
    twice.

    Build one with :meth:`from_mt_ckd` or :meth:`from_arrays`; the constructor is not public. A
    continuum is immutable, and every array property returns a fresh read-only copy.
    """

    __slots__ = ("_inner",)
    _inner: _absrbrs.CarbonDioxideContinuum

    def __init__(self) -> None:
        raise TypeError(
            "use CarbonDioxideContinuum.from_mt_ckd or CarbonDioxideContinuum.from_arrays"
        )

    @classmethod
    def _wrap(cls, inner: _absrbrs.CarbonDioxideContinuum) -> CarbonDioxideContinuum:
        self = cls.__new__(cls)
        self._inner = inner
        return self

    @classmethod
    def from_mt_ckd(cls, path: str | os.PathLike[str]) -> CarbonDioxideContinuum:
        """The CO2 continuum of MT_CKD 2.5 to 4.3, from the file ``mt-ckd.nc`` of pyLBL.

        AER does not publish the coefficients of CO2 as a data file, only within the source code of
        its models. The file is that of another project, GFDL's pyLBL
        (``pyLBL/mt_ckd/mt-ckd.nc`` in https://github.com/GRIPS-code/pyLBL), which has them for
        several gases; its CO2 continuum is that of AER's LBLRTM 12.17 (MT_CKD 4.3) to 1e-4.
        absrbrs does not contain it, and absrbrs's licence does not cover it: pyLBL's is LGPL-2.1,
        and the coefficients are AER's, which licenses its model for scientific and research
        purposes only, and not for use in a commercial product without its written consent.

        Needs netCDF4 (``pip install 'absrbrs[netcdf]'``).

        Parameters
        ----------
        path : str or os.PathLike
            The file.

        Raises
        ------
        ImportError
            If netCDF4 is not installed.
        ParseError
            If the file is not a netCDF file, or does not have the coefficients, or they are
            invalid.
        OSError
            If the file cannot be read.
        """
        wavenumber, coefficient, exponent = _mt_ckd.read_carbon_dioxide(path)
        return cls.from_arrays(
            wavenumber=wavenumber,
            coefficient=coefficient,
            exponent=exponent,
            reference_temperature=_mt_ckd.REFERENCE_TEMPERATURE,
            reference_pressure=_mt_ckd.REFERENCE_PRESSURE,
        )

    @classmethod
    def from_arrays(
        cls,
        *,
        wavenumber: ArrayLike,
        coefficient: ArrayLike,
        exponent: ArrayLike,
        reference_temperature: float,
        reference_pressure: float,
    ) -> CarbonDioxideContinuum:
        """A continuum with the given coefficients.

        Parameters
        ----------
        wavenumber : array_like
            The nodes, cm^-1: at least two, increasing in equal steps.
        coefficient : array_like
            C at the nodes, cm^2/(molecule cm^-1); non-negative.
        exponent : array_like
            n at the nodes; positive where C falls with the temperature.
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
                ("coefficient", coefficient),
                ("exponent", exponent),
            )
        ]
        return cls._wrap(
            _absrbrs.CarbonDioxideContinuum.from_columns(
                *columns,
                real("reference_temperature", reference_temperature),
                real("reference_pressure", reference_pressure),
            )
        )

    @property
    def wavenumber(self) -> NDArray[np.float64]:
        """The nodes, cm^-1."""
        return read_only(self._inner.column("wavenumber"))

    @property
    def coefficient(self) -> NDArray[np.float64]:
        """C at the nodes, cm^2/(molecule cm^-1)."""
        return read_only(self._inner.column("coefficient"))

    @property
    def exponent(self) -> NDArray[np.float64]:
        """n at the nodes."""
        return read_only(self._inner.column("exponent"))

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
        return f"CarbonDioxideContinuum({nu.size} nodes, {nu[0]:g} to {nu[-1]:g} cm^-1)"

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
        """The continuum's cross sections, m^2 per CO2 molecule, and optionally their derivatives.

        Parameters
        ----------
        wavenumber, temperature, pressure, vmr, derivatives, num_threads
            As for :meth:`absrbrs.LineByLine.cross_section`. ``vmr`` is that of CO2: it takes part
            in the shape of the result, but the values do not depend on it, and its derivative is
            zero.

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
        conditions = _conditions(temperature, pressure, vmr)
        return _cross_section(self._inner, wavenumber, conditions, derivatives, num_threads)


class CollisionInducedAbsorption:
    """The absorption by pairs of colliding molecules, A-B, that neither absorbs alone.

    The absorption coefficient is k(nu, T) times the number densities of A and B, where k is the
    tabulated binary coefficient, so the cross section per molecule of A is

    k(nu, T) VMR_B p/(k_B T).

    k is linear between the tabulated wavenumbers and between the temperatures of the tables, and
    constant beyond the lowest and the highest of these. Outside the bands it is zero.

    Build one with :meth:`from_hitran`, :meth:`from_mt_ckd` or :meth:`from_arrays`; the constructor
    is not public. An instance is immutable.
    """

    __slots__ = ("_inner",)
    _inner: _absrbrs.CollisionInducedAbsorption

    def __init__(self) -> None:
        raise TypeError(
            "use CollisionInducedAbsorption.from_hitran, CollisionInducedAbsorption.from_mt_ckd "
            "or CollisionInducedAbsorption.from_arrays"
        )

    @classmethod
    def _wrap(cls, inner: _absrbrs.CollisionInducedAbsorption) -> CollisionInducedAbsorption:
        self = cls.__new__(cls)
        self._inner = inner
        return self

    @classmethod
    def from_hitran(cls, path: str | os.PathLike[str]) -> CollisionInducedAbsorption:
        """The absorption of a HITRAN ``.cia`` file, such as ``O2-O2_2024.cia``.

        The files are at https://hitran.org/cia/. absrbrs does not contain them, and HITRAN states
        no licence for them; cite HITRAN and the sources that it names when you use them.

        A file has data sets for several bands and temperatures, without saying which belong
        together. Those that share at least half of the shorter one's range are taken as one band.
        If two references give the same band over the same temperatures, the later one in the file
        is used where both have data, as HITRAN recommends for O2-O2 above 20000 cm^-1. Data sets
        of a band on the same grid less than 1 K apart are averaged. :attr:`bands` shows the
        outcome.

        The files ``*-air`` are for air as the partner. Do not add them to those of the same
        molecule with O2 or N2, which they include.

        Parameters
        ----------
        path : str or os.PathLike
            The file.

        Raises
        ------
        ParseError
            If the file is not in HITRAN's format, a data set is incomplete or invalid, or a band
            has two data sets for one temperature from one reference (as in some files for H2,
            with variants for the ratio of ortho- to para-hydrogen).
        OSError
            If the file cannot be read.
        """
        return cls._wrap(_absrbrs.CollisionInducedAbsorption.from_hitran(path))

    @classmethod
    def from_mt_ckd(cls, path: str | os.PathLike[str], pair: str) -> CollisionInducedAbsorption:
        """The absorption by N2 or O2 in MT_CKD 4.3, from the file ``mt-ckd.nc`` of pyLBL.

        The file and its terms are those of :meth:`CarbonDioxideContinuum.from_mt_ckd`: AER does not
        publish these coefficients as a data file, and its model is for scientific and research
        purposes only. absrbrs does not contain them, and absrbrs's licence does not cover them.
        The results are those of AER's LBLRTM 12.17, to 2e-4 in the median and 6e-3 of a band's peak
        at most.

        They stand in for HITRAN's files: use one or the other for all pairs of a molecule, not
        both. For moist air, add the absorption with ``"N2-air"``, for the VMR of the dry air, and
        that with ``"N2-H2O"``, for the VMR of H2O; likewise for O2.

        The bands are those of N2 below 350 cm^-1, at 4.3 um and at 2.16 um, and those of O2 at 6.4,
        1.27 and 0.76 um and from 0.34 to 0.66 um (O2-O2 only). **MT_CKD's band of O2 near 1.06 um
        (9100 to 11000 cm^-1) is not in the file**: take HITRAN's there. MT_CKD goes with lines
        that are computed as LBLRTM does; see :doc:`/theory/lblrtm`.

        MT_CKD's coefficients are smooth functions of the wavenumber and the temperature. Here they
        are tabulated finely (every 2 K from 100 to 400 K, :attr:`bands`), which changes them by
        less than 4e-4 of a band's peak.

        Needs netCDF4 (``pip install 'absrbrs[netcdf]'``).

        Parameters
        ----------
        path : str or os.PathLike
            The file.
        pair : str
            ``"N2-N2"``, ``"N2-O2"``, ``"N2-H2O"``, ``"N2-air"``, ``"O2-O2"``, ``"O2-N2"``,
            ``"O2-H2O"`` or ``"O2-air"``: the absorber and its partner. Air is dry: 79 % N2, with
            argon counted as N2, and 21 % O2.

        Raises
        ------
        ImportError
            If netCDF4 is not installed.
        TypeError
            If ``pair`` is not a str.
        InvalidInputError
            If ``pair`` is none of the above.
        ParseError
            If the file is not a netCDF file, or does not have the coefficients, or they are
            invalid.
        OSError
            If the file cannot be read.
        """
        if not isinstance(pair, str):
            raise TypeError(f"pair must be a str, not {type(pair).__name__}")
        if pair not in _mt_ckd.PAIRS:
            raise invalid_input(f"pair must be one of {', '.join(_mt_ckd.PAIRS)}, not {pair!r}")
        bands = [
            [(float(t), wavenumber, row) for t, row in zip(temperatures, k, strict=True)]
            for temperatures, wavenumber, k in _mt_ckd.read_pair(path, pair)
        ]
        return cls._wrap(_absrbrs.CollisionInducedAbsorption.from_bands(bands, pair))

    @classmethod
    def from_arrays(
        cls, bands: Sequence[Sequence[tuple[float, ArrayLike, ArrayLike]]]
    ) -> CollisionInducedAbsorption:
        """The absorption with the given coefficients.

        Parameters
        ----------
        bands : sequence of sequence of (float, array_like, array_like)
            For each band, its data sets, each at another temperature and in any order: the
            temperature (K), the wavenumbers (cm^-1, at least two, strictly increasing) and the
            coefficient k at them (cm^5/molecule^2, HITRAN's unit; measured ones can be negative,
            by their noise). The data sets of a band may cover different ranges: at a wavenumber,
            those that cover it are used. Where a band covers wavenumbers of an earlier one, it
            replaces it: the bands are not added.

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If there is no band, a band has no data set, two of a band have the same temperature,
            or a data set is invalid.
        """
        checked = []
        for b, band in enumerate(bands):
            sets = []
            for s, data_set in enumerate(band):
                where = f"bands[{b}][{s}]"
                if len(data_set) != 3:
                    raise invalid_input(
                        f"{where} must be (temperature, wavenumber, coefficient), "
                        f"not {len(data_set)} values"
                    )
                temperature, *columns = data_set
                wavenumber, coefficient = (
                    reals(f"the {name} of {where}", f"the {name} of {where}", values)
                    for name, values in zip(("wavenumber", "coefficient"), columns, strict=True)
                )
                temperature = real(f"the temperature of {where}", temperature)
                sets.append((temperature, wavenumber, coefficient))
            checked.append(sets)
        return cls._wrap(_absrbrs.CollisionInducedAbsorption.from_bands(checked, ""))

    @property
    def pair(self) -> str:
        """The pair of the file, A before B, such as "O2-N2" ("" without a file)."""
        return self._inner.pair()

    @property
    def bands(
        self,
    ) -> tuple[tuple[tuple[float, NDArray[np.float64], NDArray[np.float64]], ...], ...]:
        """The data sets of each band by increasing temperature, as :meth:`from_arrays` takes them.

        The arrays are fresh read-only copies.
        """
        return tuple(
            tuple((t, read_only(nu), read_only(k)) for t, nu, k in band)
            for band in self._inner.bands()
        )

    def __repr__(self) -> str:
        bands = self.bands
        pair = f"{self.pair!r}, " if self.pair else ""
        count = "1 band" if len(bands) == 1 else f"{len(bands)} bands"
        first = min(nu[0] for band in bands for _, nu, _ in band)
        last = max(nu[-1] for band in bands for _, nu, _ in band)
        return f"CollisionInducedAbsorption({pair}{count}, {first:g} to {last:g} cm^-1)"

    def cross_section(
        self,
        *,
        wavenumber: ArrayLike,
        temperature: ArrayLike,
        pressure: ArrayLike,
        partner_vmr: ArrayLike,
        derivatives: str | Sequence[str] = (),
        num_threads: int = 1,
    ) -> CrossSection:
        """The cross sections, m^2 per molecule of A, and optionally their derivatives.

        Parameters
        ----------
        wavenumber, temperature, pressure, num_threads
            As for :meth:`absrbrs.LineByLine.cross_section`.
        partner_vmr : array_like
            The VMR of the partner B (0 to 1), broadcast with the temperature and the pressure:
            that of N2 for O2-N2, that of O2 for O2-O2, and for O2-air that of O2 and N2 together
            (1 for dry air).
        derivatives : str or sequence of str, optional
            Any of ``"temperature"``, ``"pressure"`` and ``"vmr"``, each at most once; ``"vmr"``
            is the partner's. At a temperature of the tables, the temperature derivative is that
            of the interval above.

        Returns
        -------
        CrossSection
            In the shape of :meth:`absrbrs.LineByLine.cross_section`'s for the same arguments. Its
            ``vmr`` is ``partner_vmr``.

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
        conditions = _conditions(temperature, pressure, partner_vmr, "partner_vmr")
        return _cross_section(self._inner, wavenumber, conditions, derivatives, num_threads)
