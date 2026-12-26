"""Line-by-line absorption cross sections and their derivatives.

A line at nu_0 contributes to the grid points nu with nu_0 - W <= nu < nu_0 + W, where W is the
cutoff (25 cm^-1 by default) and nu_0 the unshifted line centre; its Voigt profile is centred on
the pressure-shifted centre. Cross sections are in m^2/molecule, per molecule of the species
with every isotopologue at its natural abundance (HITRAN intensities include the abundance).
The state derivatives are with respect to the temperature (K), the total pressure (Pa) and the
volume mixing ratio, each with the other two held fixed; the VMR derivative includes the
self-broadening and self-shift terms. The line-parameter derivatives and the adjoint are
described in :mod:`absrbrs.line_derivatives`.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from absrbrs import _absrbrs
from absrbrs._convert import flag, invalid_input, number, numeric, read_only, real, reals
from absrbrs._convert import molecule as to_molecule
from absrbrs.line_derivatives import FIELDS, LineGradient, LineJacobian, LineParam
from absrbrs.lines import LineList

if TYPE_CHECKING:
    import xarray

__all__ = [
    "MAX_CROSS_SECTION_VALUES",
    "MAX_LINE_PARAMETER_ENTRIES",
    "MAX_THREADS",
    "CrossSection",
    "LineByLine",
    "cross_section",
]

#: The most values (the cross sections and every requested derivative together, the line
#: derivatives counting their stored values) one call may return: 2**28 (2 GiB of float64).
#: Larger requests raise ``InvalidInputError`` before anything is allocated.
MAX_CROSS_SECTION_VALUES: Final[int] = _absrbrs.MAX_CROSS_SECTION_VALUES

#: The most (line, field) entries the line parameters of one call may have together (a mask
#: counts its True values): 2**24. The extension resolves them into a layout of about 100
#: bytes per entry, so this bounds that memory (about 1.6 GiB) to the order of
#: :data:`MAX_CROSS_SECTION_VALUES`. Larger requests raise ``InvalidInputError`` before any
#: mask is resolved.
MAX_LINE_PARAMETER_ENTRIES: Final[int] = _absrbrs.MAX_LINE_PARAMETER_ENTRIES

#: The most threads a call may use (``num_threads``).
MAX_THREADS: Final[int] = _absrbrs.MAX_THREADS

#: The state directions, in the order the derivatives may be requested.
STATES = ("temperature", "pressure", "vmr")
_UNITS = {
    "temperature": "m2 molecule-1 K-1",
    "pressure": "m2 molecule-1 Pa-1",
    "vmr": "m2 molecule-1",
}

PartitionTables = Mapping[tuple[int | str, int], tuple[ArrayLike, ArrayLike]]


class CrossSection:
    """Cross sections on a wavenumber grid for a set of conditions, with their derivatives.

    Returned by :func:`cross_section` and :meth:`LineByLine.cross_section`; the attributes
    are read-only properties and every array is read-only.

    Attributes
    ----------
    values : numpy.ndarray
        The cross sections, m^2/molecule, shaped ``condition_shape + (n_grid,)``, where
        ``condition_shape`` is the broadcast shape of the temperature, pressure and VMR.
    wavenumber : numpy.ndarray
        The grid, cm^-1, in the caller's order (the order of the last axis of ``values``).
    temperature, pressure, vmr : numpy.ndarray
        The conditions, K, Pa and dimensionless, broadcast to ``condition_shape``.
    derivatives : tuple of str
        The names of the derivatives computed, for :meth:`d`: the state directions, then the
        line parameters.
    line_jacobian : LineJacobian or None
        The line-parameter derivatives, window-sparse (None without line parameters).
    """

    __slots__ = (
        "_derivatives",
        "_line_jacobian",
        "_pressure",
        "_temperature",
        "_values",
        "_vmr",
        "_wavenumber",
    )

    def __init__(
        self,
        values: NDArray[np.float64],
        derivatives: dict[str, NDArray[np.float64]],
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        line_jacobian: LineJacobian | None = None,
    ) -> None:
        self._values = values
        self._derivatives = derivatives
        self._wavenumber = wavenumber
        self._temperature = temperature
        self._pressure = pressure
        self._vmr = vmr
        self._line_jacobian = line_jacobian

    @property
    def values(self) -> NDArray[np.float64]:
        """The cross sections, m^2/molecule, shaped ``condition_shape + (n_grid,)``."""
        return self._values

    @property
    def wavenumber(self) -> NDArray[np.float64]:
        """The grid, cm^-1, in the caller's order."""
        return self._wavenumber

    @property
    def temperature(self) -> NDArray[np.float64]:
        """The temperatures, K, shaped ``condition_shape``."""
        return self._temperature

    @property
    def pressure(self) -> NDArray[np.float64]:
        """The total pressures, Pa, shaped ``condition_shape``."""
        return self._pressure

    @property
    def vmr(self) -> NDArray[np.float64]:
        """The volume mixing ratios, shaped ``condition_shape``."""
        return self._vmr

    @property
    def derivatives(self) -> tuple[str, ...]:
        """The names of the derivatives computed, in the order requested: the state
        directions, then the line parameters."""
        lines = () if self._line_jacobian is None else self._line_jacobian.names
        return (*self._derivatives, *lines)

    @property
    def line_jacobian(self) -> LineJacobian | None:
        """The line-parameter derivatives (None if none was requested)."""
        return self._line_jacobian

    def d(self, name: str) -> NDArray[np.float64]:
        """The derivative of the cross sections with respect to ``name``.

        Parameters
        ----------
        name : str
            ``"temperature"`` (m^2/(molecule K)), ``"pressure"`` (m^2/(molecule Pa)),
            ``"vmr"`` (m^2/molecule), or the name of a line parameter (m^2/molecule per unit
            of the parameter), made dense (see :meth:`LineJacobian.d`).

        Returns
        -------
        numpy.ndarray
            Shaped like :attr:`values`.

        Raises
        ------
        KeyError
            If the derivative was not requested.
        """
        if name in self._derivatives:
            return self._derivatives[name]
        if self._line_jacobian is not None and name in self._line_jacobian.names:
            return self._line_jacobian.d(name)
        requested = ", ".join(map(repr, self.derivatives)) or "none"
        message = f"derivative {name!r} was not requested (requested: {requested})"
        raise KeyError(message)

    def to_xarray(self) -> xarray.Dataset:
        """The cross sections as an ``xarray.Dataset``.

        The variables are ``cross_section`` and ``d_<name>`` for each state derivative (the
        line-parameter derivatives stay in :attr:`line_jacobian`), with dims
        ``(*condition dims, "wavenumber")``: the condition dims are ``"condition"`` for 1-D
        conditions and ``"condition_0"``, ``"condition_1"``, ... otherwise (none for scalar
        conditions). ``wavenumber``, ``temperature``, ``pressure`` and ``vmr`` are
        coordinates. Every variable carries its ``units``.

        Raises
        ------
        ImportError
            If xarray is not installed (``pip install 'absrbrs[xarray]'``).
        """
        try:
            import xarray
        except ImportError as error:
            raise ImportError(
                "CrossSection.to_xarray needs xarray: pip install 'absrbrs[xarray]'"
            ) from error
        ndim = self.temperature.ndim
        dims = ("condition",) if ndim == 1 else tuple(f"condition_{k}" for k in range(ndim))
        full = (*dims, "wavenumber")
        data: dict[str, Any] = {
            "cross_section": (full, self.values, {"units": "m2 molecule-1"}),
        }
        for name, d in self._derivatives.items():
            data[f"d_{name}"] = (full, d, {"units": _UNITS[name]})
        coords = {
            "wavenumber": ("wavenumber", self.wavenumber, {"units": "cm-1"}),
            "temperature": (dims, self.temperature, {"units": "K"}),
            "pressure": (dims, self.pressure, {"units": "Pa"}),
            "vmr": (dims, self.vmr, {"units": "1"}),
        }
        return xarray.Dataset(data, coords=coords)

    def __repr__(self) -> str:
        names = ", ".join(self.derivatives) or "none"
        return (
            f"CrossSection(conditions {self.temperature.shape}, {self.wavenumber.size} "
            f"wavenumbers, derivatives: {names})"
        )


def _tables(
    partition: PartitionTables | None,
) -> list[tuple[int, int, NDArray[np.float64], NDArray[np.float64]]]:
    """The user partition tables as (molecule, isotopologue, T, Q) for the extension."""
    if partition is None:
        return []
    if not isinstance(partition, Mapping):
        raise TypeError("partition must map (molecule, isotopologue) to (temperature, q)")
    tables = []
    seen: dict[tuple[int, int], object] = {}
    for key, value in partition.items():
        try:
            molecule, isotopologue = key
            temperature, q = value
        except (TypeError, ValueError):
            raise TypeError(
                f"partition must map (molecule, isotopologue) to (temperature, q), not "
                f"{key!r} to {type(value).__name__}"
            ) from None
        what = f"the partition table of {key!r}"
        ids = (to_molecule(molecule), number("isotopologue", isotopologue))
        if ids in seen:
            raise invalid_input(
                f"the partition keys {seen[ids]!r} and {key!r} are both molecule {ids[0]}, "
                f"isotopologue {ids[1]}"
            )
        seen[ids] = key
        tables.append(
            (
                *ids,
                reals("temperature", f"{what}: temperature", temperature),
                reals("q", f"{what}: q", q),
            )
        )
    return tables


def _conditions(
    temperature: ArrayLike, pressure: ArrayLike, vmr: ArrayLike, vmr_name: str = "vmr"
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The conditions broadcast together, as float64 views (nothing is copied at the
    broadcast shape); ``vmr_name`` is what the caller calls the VMR."""
    arrays = [
        np.asarray(numeric(name, value, "iuf", "real numbers"), dtype=np.float64)
        for name, value in (("temperature", temperature), ("pressure", pressure), (vmr_name, vmr))
    ]
    try:
        t, p, x = np.broadcast_arrays(*arrays)
    except ValueError:
        shapes = ", ".join(str(a.shape) for a in arrays)
        raise invalid_input(
            f"temperature, pressure and {vmr_name} do not broadcast together (shapes {shapes})"
        ) from None
    return t, p, x


def _derivative_names(derivatives: str | Sequence[str]) -> list[str]:
    """The requested derivatives, checked: each one of :data:`STATES`, at most once."""
    names = [derivatives] if isinstance(derivatives, str) else list(derivatives)
    for k, name in enumerate(names):
        if not isinstance(name, str):
            raise TypeError(f"derivative names must be str, not {type(name).__name__}")
        if name not in STATES:
            raise invalid_input(
                f'unknown derivative {name!r}: expected "temperature", "pressure" or "vmr"'
            )
        if name in names[:k]:
            raise invalid_input(f"the derivative {name!r} is requested twice")
    return names


def _line_params(line_derivatives: LineParam | Sequence[LineParam]) -> list[LineParam]:
    """The requested line parameters, checked: LineParams with distinct names that are not
    those of the state directions, with at most :data:`MAX_LINE_PARAMETER_ENTRIES` entries
    together (counted before any mask is resolved)."""
    if isinstance(line_derivatives, LineParam):
        params = [line_derivatives]
    else:
        params = list(line_derivatives)
    names: set[str] = set()
    entries = 0
    for param in params:
        if not isinstance(param, LineParam):
            raise TypeError(f"line derivatives must be LineParams, not {type(param).__name__}")
        if param.name in STATES:
            raise invalid_input(f"the line parameter name {param.name!r} is a state direction")
        if param.name in names:
            raise invalid_input(f"the line parameter name {param.name!r} is used twice")
        names.add(param.name)
        entries += param._entries()
    if entries > MAX_LINE_PARAMETER_ENTRIES:
        raise invalid_input(
            f"the line parameters have {entries} entries, more than "
            f"MAX_LINE_PARAMETER_ENTRIES = {MAX_LINE_PARAMETER_ENTRIES}"
        )
    return params


def _sorted_grid(nu: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.intp] | None]:
    """The grid, finite and sorted, and the order that sorts it (None if it was sorted)."""
    bad = np.flatnonzero(~np.isfinite(nu))
    if bad.size:
        i = int(bad[0])
        raise invalid_input(f"the wavenumber grid is not finite: {nu[i]} at index {i}")
    order = None if np.all(nu[1:] > nu[:-1]) else np.argsort(nu, kind="stable")
    grid = nu if order is None else np.ascontiguousarray(nu[order])
    if order is not None and np.any(grid[1:] == grid[:-1]):
        raise invalid_input("the wavenumber grid has duplicate values")
    return grid, order


def _caller_order(
    array: NDArray[np.float64], order: NDArray[np.intp] | None
) -> NDArray[np.float64]:
    """``array``, whose last axis is the sorted grid, in the caller's order (see
    :func:`_sorted_grid`), read-only."""
    if order is None:
        return read_only(array)
    out = np.empty_like(array)
    out[..., order] = array
    return read_only(out)


def _sorted_gradient(
    grad: ArrayLike, shape: tuple[int, ...], nu: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``grad``, checked to have the shape of the cross sections for conditions of ``shape`` on the
    grid ``nu``, with the sorted grid as its last axis and flattened, and that grid."""
    # As in cross_section: before grad (perhaps a broadcast view) or the conditions are copied at
    # the broadcast shape.
    total = math.prod(shape) * max(nu.size, 1)
    if total > MAX_CROSS_SECTION_VALUES:
        raise invalid_input(
            f"the cross sections would hold {total} values, more than "
            f"MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
        )
    g = numeric("grad", grad, "iuf", "real numbers")
    if g.shape != (*shape, nu.size):
        raise invalid_input(
            f"grad has shape {g.shape}, but the cross sections have shape {(*shape, nu.size)}"
        )
    g = np.asarray(g, dtype=np.float64)
    # Here, in the caller's order: the extension would name the value by its index in the sorted
    # grid.
    bad = np.flatnonzero(~np.isfinite(g))
    if bad.size:
        i = int(bad[0])
        raise invalid_input(f"grad is not finite: {g.flat[i]} at index {i}")
    grid, order = _sorted_grid(nu)
    if order is not None:
        g = g[..., order]
    return np.ascontiguousarray(g.reshape(-1)), grid


def _check_size(shape: tuple[int, ...], n_grid: int, n_states: int) -> None:
    """Checks the number of values of the cross sections and ``n_states`` derivatives, before
    anything is copied at the broadcast shape; max(..., 1) also bounds an empty grid with very
    many conditions."""
    total = math.prod(shape) * max(n_grid, 1) * (1 + n_states)
    if total > MAX_CROSS_SECTION_VALUES:
        raise invalid_input(
            f"the outputs would hold {total} values, more than "
            f"MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
        )


def _threads(num_threads: int) -> int:
    """``num_threads``, checked to be an int from 1 to :data:`absrbrs.MAX_THREADS`."""
    if isinstance(num_threads, bool | np.bool_):
        raise TypeError("num_threads must be an int, not a bool")
    threads = operator.index(num_threads)
    if not 1 <= threads <= MAX_THREADS:
        raise invalid_input(f"num_threads must be 1 to {MAX_THREADS}, not {threads}")
    return threads


class LineByLine:
    """A line-by-line cross-section calculator: a line list prepared for repeated evaluation.

    Construction does the per-line work once (culling, isotopologue masses, the partition
    functions at 296 K); each :meth:`cross_section` call then evaluates the conditions.

    Parameters
    ----------
    lines : LineList
        The lines.
    tier : {"fast", "accurate"}, optional
        The accuracy tier of the Faddeeva kernel (see :mod:`absrbrs.special`).
    cutoff : float, optional
        The cutoff width W, cm^-1 (finite and positive).
    cull_below : float, optional
        If given, the lines with S_ref below it (cm^-1/(molecule cm^-2)) are dropped.
    line_mixing : bool, optional
        Whether to use the list's line-mixing coefficients (default True; it changes nothing for
        a list without them). A line with the coefficients Y and G contributes
        A ((1 + p^2 G) Re w + p Y Im w), with p the total pressure in atm, and every derivative
        includes both terms. Cross sections with mixing can be slightly negative where the
        lines nearly cancel; they are not clamped.
    subtract_pedestal : bool, optional
        Whether each line contributes its profile less its pedestal, the profile's value at the
        distance ``cutoff`` from the line's centre (default False). For use with a continuum that
        contains the pedestals (:class:`absrbrs.WaterContinuum`), with the cutoff that it is
        defined for. The part of a line that comes from its mixing is multiplied by
        1 - (nu - nu0')^2/W^2 instead, where nu0' is the shifted centre and W is ``cutoff``. LBLRTM
        does both for every molecule but CO2.
    taper : bool, optional
        Whether each line's profile, with its mixing, is multiplied by
        (1 - (nu - nu0')^2/W^2)^2, where nu0' is the shifted centre and W is ``cutoff``, which
        takes it smoothly to zero at the cutoff (default False). For CO2 with MT_CKD's continuum
        (:class:`absrbrs.CarbonDioxideContinuum`), which is defined for lines tapered in this
        way. Not together with ``subtract_pedestal``.
    van_vleck_huber : bool, optional
        Whether the lines have the shape of Van Vleck and Huber: each profile F(nu) becomes
        (F(nu) + F(-nu)) R(nu)/R(nu0), where R(nu) = nu tanh(c2 nu/(2 T)) is the radiation term
        (default False, HITRAN's definition of the cross section, which has neither). It matters
        below some 100 cm^-1, where nu changes by much of itself within a line's wings. LBLRTM uses
        this shape. The grid must then not have negative wavenumbers.
    self_in_air : bool, optional
        Whether ``gamma_air`` and ``delta_air`` of O2 and N2 count the collisions in air with the
        absorber itself, 21 % of them for O2 and 79 % for N2 (default False, HITRAN's formula, in
        which gamma_self adds to gamma_air (1 - vmr) for every molecule, so that those collisions
        count twice). With it a line of O2 has the width gamma_air where ``vmr`` is 0.21, in air.
        LBLRTM does this. It changes nothing for the other molecules. It is not for the lines of
        O2 above 44 000 cm^-1, whose widths do not have this meaning.
    interpolate_wings : bool, optional
        Whether the wings of the lines are interpolated (default True): away from its centre, a
        line is evaluated at a few nodes of cells of the grid whose size grows with the distance,
        not at every grid point. The errors stay within the bounds of the tier, and the results
        are the same, bitwise, for any number of threads; but the value at a grid point then
        depends on the rest of the grid, within those bounds. Where it would not be faster (grids
        that are short or coarse), every line is evaluated at every grid point within ``cutoff``.
        False does that always.
    partition : dict, optional
        User partition functions, ``{(molecule, isotopologue): (temperature, q)}``: Q at the
        temperatures (K) of a table, for the isotopologues it covers; the others use
        TIPS-2021. ``molecule`` may be a number or a name; two keys for the same
        isotopologue (``("CO2", 1)`` and ``(2, 1)``) raise ``InvalidInputError``. Each table
        must cover 296 K and the temperatures of every call; it is interpolated in ln Q
        against ln T.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    InvalidInputError
        If an option or a table is invalid, ``subtract_pedestal`` is set together with ``taper``,
        two partition keys name the same isotopologue, an isotopologue of the lines has no known
        mass, or a partition function does not cover 296 K.
    MissingPartitionFunctionError
        If an isotopologue has no partition function.
    """

    __slots__ = ("_inner",)

    def __init__(
        self,
        lines: LineList,
        *,
        tier: str = "fast",
        cutoff: float = 25.0,
        cull_below: float | None = None,
        line_mixing: bool = True,
        subtract_pedestal: bool = False,
        taper: bool = False,
        van_vleck_huber: bool = False,
        self_in_air: bool = False,
        interpolate_wings: bool = True,
        partition: PartitionTables | None = None,
    ) -> None:
        if not isinstance(lines, LineList):
            raise TypeError(f"lines must be a LineList, not {type(lines).__name__}")
        if not isinstance(tier, str):
            raise TypeError(f"tier must be a str, not {type(tier).__name__}")
        cull = None if cull_below is None else real("cull_below", cull_below)
        self._inner = _absrbrs.LineByLine(
            lines._inner,
            tier,
            real("cutoff", cutoff),
            cull,
            flag("line_mixing", line_mixing),
            flag("subtract_pedestal", subtract_pedestal),
            flag("taper", taper),
            flag("van_vleck_huber", van_vleck_huber),
            flag("self_in_air", self_in_air),
            flag("interpolate_wings", interpolate_wings),
            _tables(partition),
        )

    def __len__(self) -> int:
        """The number of lines evaluated (after culling)."""
        return len(self._inner)

    def cross_section(
        self,
        *,
        wavenumber: ArrayLike,
        temperature: ArrayLike,
        pressure: ArrayLike,
        vmr: ArrayLike,
        derivatives: str | Sequence[str] = (),
        line_derivatives: LineParam | Sequence[LineParam] = (),
        num_threads: int = 1,
    ) -> CrossSection:
        """Cross sections, and optionally their derivatives, on a wavenumber grid.

        Parameters
        ----------
        wavenumber : array_like
            The grid, cm^-1: 1-D, finite and without duplicates, in any order (the results
            follow it). A grid that is not strictly increasing is sorted into a copy and each
            output is put back in the caller's order in a new array, which about doubles the
            peak memory of the call.
        temperature, pressure, vmr : array_like
            The conditions: temperatures (K, > 0), total pressures (Pa, >= 0) and volume
            mixing ratios (0 to 1), broadcast together; the conditions are the broadcast
            elements in C order. Errors name a condition by its index ``k`` in that order
            (the flat index into the broadcast shape, as in ``numpy.ravel``).
        derivatives : str or sequence of str, optional
            Any of ``"temperature"``, ``"pressure"`` and ``"vmr"``, each at most once.
        line_derivatives : LineParam or sequence of LineParam, optional
            Line parameters (:func:`absrbrs.line_param`, :func:`absrbrs.line_scale`, ...),
            with distinct names other than the state directions and at most
            :data:`absrbrs.MAX_LINE_PARAMETER_ENTRIES` (line, field) entries together. Their
            derivatives (m^2/molecule per unit of the parameter) are in
            :attr:`CrossSection.line_jacobian` and through :meth:`CrossSection.d`.
        num_threads : int, optional
            The number of threads, 1 to :data:`absrbrs.MAX_THREADS`. The results are bitwise
            identical for any value. Each thread count above 1 uses a pool that is created on
            first use and kept in a cache of the 4 most recently used pools.

        Returns
        -------
        CrossSection

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If the grid has duplicates or non-finite values, or negative ones with
            ``van_vleck_huber``, a condition is invalid, the width of a line that reaches the grid
            would be negative with ``self_in_air`` (its ``gamma_air`` is less than the absorber's
            own part of it), a derivative is unknown or repeated, a line parameter is invalid (a
            line index out of range, a mask of the wrong length, a weight that is not finite, a
            (line, field) given twice, no entry; these errors name the parameter by its position in
            ``line_derivatives``, as ``line parameter 0``) or its name is repeated or a state
            direction, the line parameters have more than :data:`absrbrs.MAX_LINE_PARAMETER_ENTRIES`
            entries, ``num_threads`` is not 1 to :data:`absrbrs.MAX_THREADS`, or the outputs would
            exceed :data:`absrbrs.MAX_CROSS_SECTION_VALUES` values (the line derivatives counting
            their stored values; checked before anything is allocated).
        OutsideTableError
            If a temperature is outside an isotopologue's partition-function table.
        MemoryError
            If the outputs cannot be allocated.
        RuntimeError
            If a thread pool for ``num_threads`` cannot be built, or the thread-pool cache's
            lock is poisoned.
        """
        nu = reals("wavenumber", "wavenumber", wavenumber)
        t, p, x = _conditions(temperature, pressure, vmr)
        names = _derivative_names(derivatives)
        params = _line_params(line_derivatives)
        threads = _threads(num_threads)
        # The line block is counted by the extension, once its size is known.
        _check_size(t.shape, nu.size, len(names))
        grid, order = _sorted_grid(nu)
        n_lines = self._inner.list_len()
        specs = [param._spec(n_lines) for param in params]
        t, p, x = np.array(t), np.array(p), np.array(x)
        values, jac, line_values, indices, indptr = self._inner.cross_section(
            grid, t.ravel(), p.ravel(), x.ravel(), names, specs, threads
        )
        shape = (*t.shape, nu.size)
        values = _caller_order(values.reshape(shape), order)
        jac = jac.reshape((len(names), *shape))
        derivative = {name: _caller_order(jac[k], order) for k, name in enumerate(names)}
        line_jacobian = None
        if params:
            # In place: the extension's uint64 indices are below 2**63.
            index = indices.view(np.intp)
            if order is not None:
                np.take(order, index, out=index)
            line_jacobian = LineJacobian(
                tuple(param.name for param in params),
                read_only(line_values.reshape((*t.shape, index.size))),
                read_only(index),
                read_only(indptr.view(np.intp)),
                nu.size,
            )
        return CrossSection(
            values,
            derivative,
            read_only(nu.copy()),
            read_only(t),
            read_only(p),
            read_only(x),
            line_jacobian,
        )

    def vjp(
        self,
        grad: ArrayLike,
        *,
        wavenumber: ArrayLike,
        temperature: ArrayLike,
        pressure: ArrayLike,
        vmr: ArrayLike,
        num_threads: int = 1,
    ) -> LineGradient:
        """The gradient of a scalar L with respect to every line field and the state.

        Given ``grad`` = dL/d(sigma) at the cross sections of :meth:`cross_section` for the
        same grid and conditions, the vector-Jacobian product: for a line parameter with
        weights w, ``sum(w * gradient.field(f)[l])`` equals
        ``sum(grad * cross_section.d(parameter))``, and ``gradient.temperature`` equals
        ``sum(grad * cross_section.d("temperature"), axis=-1)`` (likewise ``pressure`` and
        ``vmr``). It costs about one state Jacobian, whatever the number of lines.

        Parameters
        ----------
        grad : array_like
            dL/d(sigma), per m^2/molecule, shaped ``condition_shape + (n_grid,)`` with the grid
            in the caller's order; finite (an error names a value by its flat index in C
            order).
        wavenumber, temperature, pressure, vmr, num_threads
            As for :meth:`cross_section`.

        Returns
        -------
        LineGradient

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If ``grad`` has the wrong shape or a value that is not finite, the cross sections
            would hold more than :data:`absrbrs.MAX_CROSS_SECTION_VALUES` values (checked
            before anything is copied at the broadcast shape), or as for
            :meth:`cross_section`.
        OutsideTableError
            If a temperature is outside an isotopologue's partition-function table.
        """
        nu = reals("wavenumber", "wavenumber", wavenumber)
        t, p, x = _conditions(temperature, pressure, vmr)
        threads = _threads(num_threads)
        g, grid = _sorted_gradient(grad, t.shape, nu)
        t, p, x = np.array(t), np.array(p), np.array(x)
        fields, state = self._inner.vjp(g, grid, t.ravel(), p.ravel(), x.ravel(), threads)
        state = state.reshape((*t.shape, 3))
        return LineGradient(
            {name: read_only(f) for name, f in zip(FIELDS, fields, strict=True)},
            read_only(state[..., 0].copy()),
            read_only(state[..., 1].copy()),
            read_only(state[..., 2].copy()),
        )


def cross_section(
    lines: LineList,
    *,
    wavenumber: ArrayLike,
    temperature: ArrayLike,
    pressure: ArrayLike,
    vmr: ArrayLike,
    tier: str = "fast",
    cutoff: float = 25.0,
    cull_below: float | None = None,
    line_mixing: bool = True,
    subtract_pedestal: bool = False,
    taper: bool = False,
    van_vleck_huber: bool = False,
    self_in_air: bool = False,
    interpolate_wings: bool = True,
    derivatives: str | Sequence[str] = (),
    line_derivatives: LineParam | Sequence[LineParam] = (),
    partition: PartitionTables | None = None,
    num_threads: int = 1,
) -> CrossSection:
    """Cross sections of ``lines``, and optionally their derivatives.

    A thin wrapper: ``LineByLine(lines, tier=..., ...).cross_section(wavenumber=..., ...)``, with
    the options ``tier`` to ``interpolate_wings`` and ``partition`` for :class:`LineByLine`. Build a
    :class:`LineByLine` once to evaluate the same lines repeatedly. See it and
    :meth:`LineByLine.cross_section` for the parameters, the return value and the exceptions.
    """
    lbl = LineByLine(
        lines,
        tier=tier,
        cutoff=cutoff,
        cull_below=cull_below,
        line_mixing=line_mixing,
        subtract_pedestal=subtract_pedestal,
        taper=taper,
        van_vleck_huber=van_vleck_huber,
        self_in_air=self_in_air,
        interpolate_wings=interpolate_wings,
        partition=partition,
    )
    return lbl.cross_section(
        wavenumber=wavenumber,
        temperature=temperature,
        pressure=pressure,
        vmr=vmr,
        derivatives=derivatives,
        line_derivatives=line_derivatives,
        num_threads=num_threads,
    )
