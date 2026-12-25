"""Cross sections from tables, for molecules with too many lines to list, such as the CFCs.

They are measured in the laboratory at a number of temperatures and pressures, and published as
tables over the wavenumber. HITRAN has those of several hundred molecules, one file for each
temperature and pressure, and LBLRTM comes with a selection::

    files = sorted(Path("cfc-11").glob("CCl3F_*.xsc"))
    cfc_11 = absrbrs.CrossSectionTable.from_hitran(files)
    cfc_11 = absrbrs.CrossSectionTable.from_lblrtm("cross-sections/FSCDXS", "F11")
    sigma = cfc_11.cross_section(
        wavenumber=nu, temperature=250.0, pressure=5e4, vmr=2.3e-10, derivatives="temperature"
    )

They are the whole absorption of the molecule in the bands of the tables: do not add those of its
lines there.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from absrbrs import _absrbrs
from absrbrs._convert import invalid_input, number, read_only, real, reals
from absrbrs.continuum import _cross_section
from absrbrs.engine import CrossSection, _conditions, _sorted_gradient, _threads

__all__ = ["CrossSectionTable", "StateGradient"]


class StateGradient:
    """The gradient of a scalar L with respect to the state, from :meth:`CrossSectionTable.vjp`.

    ``temperature``, ``pressure`` and ``vmr`` are read-only arrays, shaped like the conditions.
    Units: those of L per K, per Pa and per unit VMR.
    """

    __slots__ = ("_pressure", "_temperature", "_vmr")

    def __init__(
        self,
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
    ) -> None:
        self._temperature = temperature
        self._pressure = pressure
        self._vmr = vmr

    @property
    def temperature(self) -> NDArray[np.float64]:
        """dL/dT, per K, shaped like the conditions."""
        return self._temperature

    @property
    def pressure(self) -> NDArray[np.float64]:
        """dL/dp, per Pa, shaped like the conditions."""
        return self._pressure

    @property
    def vmr(self) -> NDArray[np.float64]:
        """dL/d(VMR), shaped like the conditions."""
        return self._vmr

    def __repr__(self) -> str:
        return f"StateGradient(conditions {self._temperature.shape})"


class CrossSectionTable:
    """The tabulated cross sections of a molecule, in one band or several.

    Each band has data sets at different temperatures and pressures. Between them the cross
    section is linear in the wavenumber, in ln(p + 1 torr) and in T: it is interpolated to p at
    the nearest temperatures on either side of T, and then to T. Outside the data:

    - Above the highest pressure p' at a temperature, the table for p' is broadened to p: it is
      convolved with a Lorentzian of the half width ``gamma_air`` (296 K / T)^``n_air`` (p - p').
      Many tables were measured at a low pressure, and are too sharp for a higher one.
    - Below the lowest pressure at a temperature it is constant.
    - Beyond the first and the last temperature it goes on linearly, by at most the range that the
      temperatures span, and is constant from there on. With one temperature it does not depend on
      T. Neither holds for the width of the broadening, which is always that at T.
    - Outside the bands it is zero.

    It does not depend on the VMR. Measured cross sections can be slightly negative, by their noise.

    The width of the broadening is about that of many heavy molecules, 0.08 cm^-1/atm, unless
    :meth:`with_broadening` gives the molecule's own, or 0 to turn the broadening off. It conserves
    the integral over a table, which is continued beyond its ends by its mirror image.

    Build one with :meth:`from_hitran`, :meth:`from_lblrtm` or :meth:`from_arrays`; the constructor
    is not public. An instance is immutable.
    """

    __slots__ = ("_inner",)
    _inner: _absrbrs.CrossSectionTable

    def __init__(self) -> None:
        raise TypeError(
            "use CrossSectionTable.from_hitran, CrossSectionTable.from_lblrtm or "
            "CrossSectionTable.from_arrays"
        )

    @classmethod
    def _wrap(cls, inner: _absrbrs.CrossSectionTable) -> CrossSectionTable:
        self = cls.__new__(cls)
        self._inner = inner
        return self

    @classmethod
    def from_hitran(
        cls,
        paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
        *,
        broadener: str | Sequence[str] = (),
        reference: int | Sequence[int] = (),
    ) -> CrossSectionTable:
        """The cross sections of a molecule from HITRAN ``.xsc`` files.

        The files are at https://hitran.org/xsc/, one for each temperature and pressure; give those
        of a whole series. absrbrs does not contain them, and HITRAN states no licence for them;
        cite HITRAN and the sources that it names when you use them.

        Data sets that share at least half of the shorter one's range are taken as one band. In a
        band, data sets whose temperatures are less than 3 K from the next are taken as measured at
        the same one, their mean, unless two of them have the same pressure: a series that is meant
        to be at 202 K has data at 202.3 and 202.4 K. :attr:`bands` shows the outcome.

        HITRAN can have several experiments for a band, and several broadeners. They are not mixed
        unasked: if a band has more than one, choose with ``broadener`` and ``reference``. To use
        one experiment inside its band and another elsewhere, read each by itself and join their
        :attr:`bands` with :meth:`from_arrays`, in which later bands replace earlier ones.

        Parameters
        ----------
        paths : str, os.PathLike or iterable
            The path of a file, or those of several, all of the same molecule.
        broadener : str or sequence of str, optional
            Use only the data sets with this broadener, or with any of these, together: ``"air"``,
            ``"N2"``, ..., or ``"self"`` for those whose header does not name one, as HITRAN's of
            the pure gas. ``("self", "air")`` joins a series in air with one of the pure gas at a
            low pressure.
        reference : int or sequence of int, optional
            Use only the data sets with this reference number, or with any of these, together: the
            last field of the headers (0 where it is blank).

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If there are no files, no data set has the broadener and the reference asked for, a
            band has several and none was asked for (the message names them), or two data sets of a
            band have the same temperature and pressure.
        ParseError
            If a file is not in HITRAN's format, a data set is incomplete or invalid, or it is of
            another molecule than the first.
        OSError
            If a file cannot be read.
        """
        files = [paths] if isinstance(paths, str | os.PathLike) else list(paths)
        broadeners = [broadener] if isinstance(broadener, str) else list(broadener)
        for b in broadeners:
            if not isinstance(b, str):
                raise TypeError(f"broadener must be a str, not {type(b).__name__}")
        references = [reference] if isinstance(reference, int | np.integer) else list(reference)
        checked = [number("reference", r) for r in references]
        return cls._wrap(_absrbrs.CrossSectionTable.from_hitran(files, broadeners, checked))

    @classmethod
    def from_lblrtm(cls, path: str | os.PathLike[str], molecule: str) -> CrossSectionTable:
        """The cross sections of a molecule from LBLRTM's tables.

        They are in the directory ``cross-sections`` of LBLRTM (https://github.com/AER-RC/LBLRTM
        and https://github.com/AER-RC/cross-sections): an index, ``FSCDXS``, and the tables that it
        names, in ``xs``. absrbrs does not contain them, and absrbrs's licence does not cover them:
        they are a part of LBLRTM, which AER licenses for scientific and research purposes only,
        and not for use in a commercial product without its written consent.

        The data sets are sorted into bands and temperatures as by :meth:`from_hitran`. Most were
        measured at a low pressure, and are broadened for a higher one, as LBLRTM does; see
        :meth:`with_broadening`.

        Parameters
        ----------
        path : str or os.PathLike
            The index, ``FSCDXS``. The tables are found relative to its directory.
        molecule : str
            The name in the index, such as ``"F11"`` or ``"CCL4"``, in either case.

        Raises
        ------
        InvalidInputError
            If the index does not have the molecule (the message lists those that it has).
        ParseError
            If a table is not in LBLRTM's or HITRAN's format, or is incomplete or invalid.
        OSError
            If the index or a table cannot be read.
        """
        if not isinstance(molecule, str):
            raise TypeError(f"molecule must be a str, not {type(molecule).__name__}")
        return cls._wrap(_absrbrs.CrossSectionTable.from_lblrtm(path, molecule))

    @classmethod
    def from_arrays(
        cls, bands: Sequence[Sequence[tuple[float, float, ArrayLike, ArrayLike]]]
    ) -> CrossSectionTable:
        """The cross sections with the given data sets.

        Parameters
        ----------
        bands : sequence of sequence of (float, float, array_like, array_like)
            For each band, its data sets, in any order: the temperature (K), the pressure (Pa, while
            HITRAN's files have torr; 0 for one that is too low to matter), the wavenumbers (cm^-1,
            at least two, strictly increasing) and the cross section at them (cm^2/molecule,
            HITRAN's unit). The pressures need not be the same at each temperature, and the data
            sets of a band may cover different ranges: at a wavenumber, those that cover it are
            used. Where a band covers wavenumbers of an earlier one, it replaces it: the bands are
            not added.

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If there is no band, a band has no data set, two of a band have the same temperature
            and pressure, or a data set is invalid.
        """
        checked = []
        for b, band in enumerate(bands):
            sets = []
            for s, data_set in enumerate(band):
                where = f"bands[{b}][{s}]"
                if len(data_set) != 4:
                    raise invalid_input(
                        f"{where} must be (temperature, pressure, wavenumber, cross_section), "
                        f"not {len(data_set)} values"
                    )
                temperature, pressure, wavenumber, cross_section = data_set
                nu, sigma = (
                    reals(f"the {name} of {where}", f"the {name} of {where}", values)
                    for name, values in (
                        ("wavenumber", wavenumber),
                        ("cross_section", cross_section),
                    )
                )
                t = real(f"the temperature of {where}", temperature)
                p = real(f"the pressure of {where}", pressure)
                sets.append((t, p, nu, sigma))
            checked.append(sets)
        return cls._wrap(_absrbrs.CrossSectionTable.from_bands(checked))

    def with_broadening(self, gamma_air: float, n_air: float = 0.75) -> CrossSectionTable:
        """This table with another broadening above the highest measured pressures.

        The half width is a mean over the molecule's lines. The one that a table starts with is a
        guess for a heavy molecule whose lines are not known.

        Parameters
        ----------
        gamma_air : float
            The half width at half maximum at 296 K, cm^-1/atm, as HITRAN's: finite and
            non-negative. 0 turns the broadening off: the cross section is then constant above the
            highest pressure.
        n_air : float, optional
            The exponent of its temperature dependence, as HITRAN's; finite.

        Returns
        -------
        CrossSectionTable
            A new table with the same data sets.

        Raises
        ------
        TypeError
            If an argument is not a number.
        InvalidInputError
            If an argument is out of range.
        """
        gamma, n = real("gamma_air", gamma_air), real("n_air", n_air)
        return self._wrap(self._inner.with_broadening(gamma, n))

    @property
    def gamma_air(self) -> float:
        """The half width of the broadening above the highest measured pressures, cm^-1/atm at
        296 K; see :meth:`with_broadening`."""
        return self._inner.broadening()[0]

    @property
    def n_air(self) -> float:
        """The temperature exponent of :attr:`gamma_air`."""
        return self._inner.broadening()[1]

    @property
    def molecule(self) -> str:
        """The molecule as the files name it, such as "CCl3F" ("" without a file)."""
        return self._inner.molecule()

    @property
    def bands(
        self,
    ) -> tuple[tuple[tuple[float, float, NDArray[np.float64], NDArray[np.float64]], ...], ...]:
        """The data sets of each band, as :meth:`from_arrays` takes them, by increasing temperature
        and, at a temperature, by increasing pressure.

        The arrays are fresh read-only copies, of the data as they were given: without broadening.
        """
        return tuple(
            tuple((t, p, read_only(nu), read_only(sigma)) for t, p, nu, sigma in band)
            for band in self._inner.bands()
        )

    def __repr__(self) -> str:
        bands = self.bands
        molecule = f"{self.molecule!r}, " if self.molecule else ""
        count = "1 band" if len(bands) == 1 else f"{len(bands)} bands"
        first = min(nu[0] for band in bands for _, _, nu, _ in band)
        last = max(nu[-1] for band in bands for _, _, nu, _ in band)
        return f"CrossSectionTable({molecule}{count}, {first:g} to {last:g} cm^-1)"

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
        """The cross sections, m^2/molecule, and optionally their derivatives.

        Parameters
        ----------
        wavenumber, temperature, pressure, vmr, derivatives, num_threads
            As for :meth:`absrbrs.LineByLine.cross_section`. ``vmr`` is that of the molecule: it
            takes part in the shape of the result, but the values do not depend on it, and its
            derivative is zero. At a temperature or a pressure of the tables, the derivatives are
            those of the interval above, except at the last temperature. The pressure derivative
            is zero below the lowest pressure of the tables, and that of the broadening from the
            highest on.

        Returns
        -------
        CrossSection
            In the shape of :meth:`absrbrs.LineByLine.cross_section`'s for the same arguments.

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

    def vjp(
        self,
        grad: ArrayLike,
        *,
        wavenumber: ArrayLike,
        temperature: ArrayLike,
        pressure: ArrayLike,
        vmr: ArrayLike,
        num_threads: int = 1,
    ) -> StateGradient:
        """The gradient of a scalar L with respect to the state.

        Given ``grad`` = dL/d(sigma) at the cross sections of :meth:`cross_section` for the same
        grid and conditions, the vector-Jacobian product: ``gradient.temperature`` equals
        ``sum(grad * cross_section.d("temperature"), axis=-1)``, and likewise ``pressure`` and
        ``vmr``, without storing the derivatives. As :meth:`absrbrs.LineByLine.vjp`, without the
        line fields.

        Parameters
        ----------
        grad : array_like
            dL/d(sigma), per m^2/molecule, shaped ``condition_shape + (n_grid,)`` with the grid in
            the caller's order; finite.
        wavenumber, temperature, pressure, vmr, num_threads
            As for :meth:`cross_section`.

        Returns
        -------
        StateGradient

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If ``grad`` has the wrong shape or a value that is not finite, the cross sections would
            hold more than :data:`absrbrs.MAX_CROSS_SECTION_VALUES` values, or as for
            :meth:`cross_section`.
        """
        nu = reals("wavenumber", "wavenumber", wavenumber)
        conditions = _conditions(temperature, pressure, vmr)
        threads = _threads(num_threads)
        g, grid = _sorted_gradient(grad, conditions[0].shape, nu)
        t, p, x = (np.array(a) for a in conditions)
        state = self._inner.vjp(g, grid, t.ravel(), p.ravel(), x.ravel(), threads)
        state = state.reshape((*t.shape, 3))
        return StateGradient(*(read_only(state[..., k].copy()) for k in range(3)))
