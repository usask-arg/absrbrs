"""Derivatives with respect to line parameters, and the gradient of the adjoint.

A line parameter is a sparse linear combination of per-line fields: its derivative is
``sum(w[l, f] * d(sigma)/d(field f of line l))``. Lines are named by their index in the
:class:`~absrbrs.LineList` the calculator was built from (its sorted order); lines removed by
culling contribute zero. With ``n_self`` absent, the derivative with respect to ``n_air``
includes the self-broadening term and the one with respect to ``n_self`` is the partial at
``n_self = n_air`` (likewise ``delta_self`` and ``delta_air``; an absent ``deltap_air`` is 0).

A line contributes on its window ``nu_0 - W <= nu < nu_0 + W`` about the unshifted ``nu_0``,
which does not move with it: the ``nu`` derivative is that of the profile inside the window,
without the jumps where a grid point crosses a window edge.

Units: a derivative is in m^2/molecule per HITRAN unit of its fields (cm^-1 for ``nu`` and
``e_lower``, cm^-1/(molecule cm^-2) for ``s_ref``, cm^-1 atm^-1 for the widths and shifts,
cm^-1 atm^-1 K^-1 for ``deltap_air``; the exponents ``n_air`` and ``n_self`` are
dimensionless), times its weights; that of a :func:`~absrbrs.line_scale` is per unit
relative change of the field (m^2/molecule).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from absrbrs._convert import invalid_input, read_only, real

if TYPE_CHECKING:
    import scipy.sparse  # type: ignore[import-untyped]

__all__ = [
    "FIELDS",
    "LineGradient",
    "LineJacobian",
    "LineParam",
    "line_combination",
    "line_offset",
    "line_param",
    "line_scale",
]

#: The largest line index (the extension takes them as uint64).
_LINE_MAX = int(np.iinfo(np.uint64).max)

#: The line fields, in the order of the extension's gradient arrays.
FIELDS = (
    "nu",
    "s_ref",
    "e_lower",
    "gamma_air",
    "gamma_self",
    "n_air",
    "n_self",
    "delta_air",
    "deltap_air",
    "delta_self",
)


def _field(field: str) -> str:
    if not isinstance(field, str):
        raise TypeError(f"a line field must be a str, not {type(field).__name__}")
    if field not in FIELDS:
        raise invalid_input(f"unknown line field {field!r}: expected one of {', '.join(FIELDS)}")
    return field


def _line(line: int) -> int:
    if isinstance(line, bool | np.bool_):
        raise TypeError("a line index must be an int, not a bool")
    index = operator.index(line)
    if index < 0:
        raise invalid_input(f"line index {index} is negative")
    if index > _LINE_MAX:
        raise invalid_input(f"line index {index} is too large")
    return index


def _index(what: str, value: int) -> int:
    """An int index (not a bool)."""
    if isinstance(value, bool | np.bool_):
        raise TypeError(f"{what} must be an int, not a bool")
    return operator.index(value)


def _name(name: str | None, default: str) -> str:
    if name is None:
        return default
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, not {type(name).__name__}")
    return name


class LineParam:
    """A line parameter, for ``line_derivatives=`` of :meth:`LineByLine.cross_section`.

    Build it with :func:`line_param`, :func:`line_scale`, :func:`line_offset` or
    :func:`line_combination`; the constructor is not public. Line indices are checked against
    the calculator when the parameter is used.

    Attributes
    ----------
    name : str
        The parameter's name, for :meth:`CrossSection.d` and :class:`LineJacobian`.
    """

    __slots__ = ("_fields", "_kind", "_lines", "_name", "_weights")

    _kind: str
    _fields: tuple[str, ...]
    _lines: NDArray[Any]
    _weights: NDArray[np.float64]
    _name: str

    def __init__(self) -> None:
        raise TypeError(
            "use line_param, line_scale, line_offset or line_combination to build a LineParam"
        )

    @classmethod
    def _new(
        cls,
        kind: str,
        fields: tuple[str, ...],
        lines: NDArray[Any],
        weights: NDArray[np.float64],
        name: str,
    ) -> LineParam:
        param = object.__new__(cls)
        param._kind = kind
        param._fields = fields
        param._lines = read_only(lines)
        param._weights = read_only(weights)
        param._name = name
        return param

    @property
    def name(self) -> str:
        """The parameter's name."""
        return self._name

    def _entries(self) -> int:
        """The number of (line, field) entries, without resolving a mask."""
        if self._lines.dtype == np.bool_:
            return int(np.count_nonzero(self._lines))
        return int(self._lines.size)

    def _spec(self, n_lines: int) -> tuple[str, list[str], NDArray[np.uint64], NDArray[np.float64]]:
        """The parameter for the extension, its lines resolved for a list of ``n_lines``."""
        lines = self._lines
        if lines.dtype == np.bool_:
            if lines.shape != (n_lines,):
                raise invalid_input(
                    f"line parameter {self._name!r}: the mask has shape {lines.shape}, but the "
                    f"list has {n_lines} lines"
                )
            lines = np.flatnonzero(lines)
        return (
            self._kind,
            list(self._fields),
            np.ascontiguousarray(lines, dtype=np.uint64),
            np.ascontiguousarray(self._weights),
        )

    def __repr__(self) -> str:
        return f"LineParam({self._name!r})"


def _lines(name: str, lines: ArrayLike) -> NDArray[Any]:
    """Line indices (non-negative integers) or a boolean mask, as a 1-D array."""
    array = np.asarray(lines)
    if array.size == 0 and array.dtype.kind == "f":
        array = array.astype(np.int64)  # an empty list is float64 to numpy
    if array.dtype.kind not in "biu":
        raise TypeError(f"{name} must be line indices or a boolean mask, not {array.dtype}")
    if array.ndim != 1:
        raise invalid_input(f"{name} must be 1-D, not {array.ndim}-D")
    if array.dtype.kind == "i" and array.size and array.min() < 0:
        raise invalid_input(f"line index {int(array.min())} is negative")
    return array.copy()


def line_param(field: str, *, line: int, name: str | None = None) -> LineParam:
    """One field of one line.

    Parameters
    ----------
    field : str
        The field: ``"nu"``, ``"s_ref"``, ``"e_lower"``, ``"gamma_air"``, ``"gamma_self"``,
        ``"n_air"``, ``"n_self"``, ``"delta_air"``, ``"deltap_air"`` or ``"delta_self"``.
    line : int
        The line's index in the :class:`~absrbrs.LineList`.
    name : str, optional
        The name; default ``"<field>[<line>]"``, for example ``"s_ref[10]"``.

    Returns
    -------
    LineParam
    """
    field, index = _field(field), _line(line)
    lines = np.array([index], dtype=np.uint64)
    return LineParam._new(
        "combination", (field,), lines, np.ones(1), _name(name, f"{field}[{index}]")
    )


def line_scale(field: str, *, lines: ArrayLike, name: str | None = None) -> LineParam:
    """A factor s on one field of a set of lines, at s = 1.

    The derivative is ``sum(value[l] * d(sigma)/d(field of line l))``, with the fields'
    values (those of the defaults for absent optional fields): the change of the cross
    sections per unit relative change of the field.

    Parameters
    ----------
    field : str
        The field (see :func:`line_param`).
    lines : array_like of int or bool
        Line indices, or a boolean mask over the :class:`~absrbrs.LineList`.
    name : str, optional
        The name; default ``"scale(<field>)"``.

    Returns
    -------
    LineParam
    """
    field = _field(field)
    return LineParam._new(
        "scale", (field,), _lines("lines", lines), np.empty(0), _name(name, f"scale({field})")
    )


def line_offset(field: str, *, lines: ArrayLike, name: str | None = None) -> LineParam:
    """An offset added to one field of a set of lines: weights 1.

    Parameters
    ----------
    field : str
        The field (see :func:`line_param`).
    lines : array_like of int or bool
        Line indices, or a boolean mask over the :class:`~absrbrs.LineList`.
    name : str, optional
        The name; default ``"offset(<field>)"``.

    Returns
    -------
    LineParam
    """
    field = _field(field)
    return LineParam._new(
        "offset", (field,), _lines("lines", lines), np.empty(0), _name(name, f"offset({field})")
    )


def line_combination(
    weights: Mapping[tuple[int, str], float], *, name: str | None = None
) -> LineParam:
    """An explicit combination ``{(line, field): weight}``.

    Parameters
    ----------
    weights : dict
        ``{(line, field): weight}``, with finite weights.
    name : str, optional
        The name; default ``"combination(<field>[<line>], ...)"``.

    Returns
    -------
    LineParam
    """
    if not isinstance(weights, Mapping):
        raise TypeError("weights must map (line, field) to a weight")
    lines, fields, values = [], [], []
    for key, weight in weights.items():
        try:
            line, field = key
        except (TypeError, ValueError):
            raise TypeError(f"weights must map (line, field) to a weight, not {key!r}") from None
        lines.append(_line(line))
        fields.append(_field(field))
        values.append(real(f"the weight of {key!r}", weight))
    entries = ", ".join(f"{f}[{n}]" for n, f in zip(lines, fields, strict=True))
    return LineParam._new(
        "combination",
        tuple(fields),
        np.array(lines, dtype=np.uint64),
        np.array(values, dtype=np.float64),
        _name(name, f"combination({entries})"),
    )


class LineJacobian:
    """The derivatives of the cross sections with respect to line parameters, window-sparse.

    Parameter ``j`` is non-zero only on the merged windows of its lines. Its values at a
    condition are ``values[..., indptr[j]:indptr[j + 1]]``, at the grid points
    ``indices[indptr[j]:indptr[j + 1]]`` (indices into the caller's grid): per condition, the
    compressed-sparse-column form of the ``n_grid x n_params`` matrix. The indices of a
    parameter are increasing for an increasing grid, and in no particular order otherwise
    (they follow the sorted grid). A parameter whose lines are all culled or have no grid
    point in their windows has no values (``indptr[j] == indptr[j + 1]``). The values are in
    m^2/molecule per unit of the parameter (see :mod:`absrbrs.line_derivatives`). Every
    array is read-only.

    Attributes
    ----------
    names : tuple of str
        The parameters' names, in order.
    values : numpy.ndarray
        Shaped ``condition_shape + (nnz,)``.
    indices, indptr : numpy.ndarray
        The grid index of each value, and where each parameter's values start.
    """

    __slots__ = ("_indices", "_indptr", "_n_grid", "_names", "_values")

    def __init__(
        self,
        names: tuple[str, ...],
        values: NDArray[np.float64],
        indices: NDArray[np.intp],
        indptr: NDArray[np.intp],
        n_grid: int,
    ) -> None:
        self._names = names
        self._values = values
        self._indices = indices
        self._indptr = indptr
        self._n_grid = n_grid

    @property
    def names(self) -> tuple[str, ...]:
        """The parameters' names."""
        return self._names

    @property
    def values(self) -> NDArray[np.float64]:
        """The values, shaped ``condition_shape + (nnz,)``."""
        return self._values

    @property
    def indices(self) -> NDArray[np.intp]:
        """The grid index of each value (in the caller's order of the grid; within a
        parameter, increasing only if the grid is)."""
        return self._indices

    @property
    def indptr(self) -> NDArray[np.intp]:
        """Where each parameter's values start, ``n_params + 1`` of them."""
        return self._indptr

    @property
    def shape(self) -> tuple[int, ...]:
        """The dense shape, ``condition_shape + (n_params, n_grid)``."""
        return (*self._values.shape[:-1], len(self._names), self._n_grid)

    def _index(self, name: str) -> int:
        try:
            return self._names.index(name)
        except ValueError:
            raise KeyError(f"no line parameter {name!r}") from None

    def d(self, name: str) -> NDArray[np.float64]:
        """The derivative with respect to the parameter ``name``, dense.

        Returns
        -------
        numpy.ndarray
            Shaped ``condition_shape + (n_grid,)``, zero outside the parameter's windows.

        Raises
        ------
        KeyError
            If there is no parameter of that name.
        """
        j = self._index(name)
        a, b = self._indptr[j], self._indptr[j + 1]
        out = np.zeros((*self._values.shape[:-1], self._n_grid))
        out[..., self._indices[a:b]] = self._values[..., a:b]
        return read_only(out)

    def toarray(self) -> NDArray[np.float64]:
        """Every derivative, dense: ``condition_shape + (n_params, n_grid)``.

        Raises
        ------
        InvalidInputError
            If the array would hold more than :data:`absrbrs.MAX_CROSS_SECTION_VALUES` values.
        """
        from absrbrs.engine import MAX_CROSS_SECTION_VALUES

        shape = self.shape
        if math.prod(shape) > MAX_CROSS_SECTION_VALUES:
            raise invalid_input(
                f"the dense line Jacobian would hold {math.prod(shape)} values, more than "
                f"MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
            )
        n_params, n_grid = shape[-2:]
        n_conditions = math.prod(shape[:-2])
        flat = np.zeros((n_conditions, n_params * n_grid))
        params = np.repeat(np.arange(n_params), np.diff(self._indptr))
        flat[:, params * n_grid + self._indices] = self._values.reshape(
            n_conditions, self._indices.size
        )
        return read_only(flat.reshape(shape))

    def to_scipy(self, condition: int | tuple[int, ...] | None = None) -> scipy.sparse.csr_array:
        """The derivatives at one condition as a ``scipy.sparse.csr_array``,
        ``n_grid x n_params``.

        Parameters
        ----------
        condition : int or tuple of int, optional
            The condition: an index into ``condition_shape`` (a tuple), or the flat index in
            C order (an int). It may be left out when there is one condition.

        Raises
        ------
        ImportError
            If scipy is not installed (``pip install 'absrbrs[scipy]'``).
        IndexError
            If the condition is out of range, or a tuple whose length is not the number of
            dimensions of ``condition_shape``.
        TypeError
            If ``condition`` is not an int or a tuple of ints (a bool is not an index), or is
            left out but there is not exactly one condition.
        """
        try:
            import scipy.sparse
        except ImportError as error:
            raise ImportError(
                "LineJacobian.to_scipy needs scipy: pip install 'absrbrs[scipy]'"
            ) from error
        condition_shape = self._values.shape[:-1]
        n_conditions = math.prod(condition_shape)
        values = self._values.reshape(n_conditions, self._indices.size)
        if condition is None:
            if n_conditions != 1:
                raise TypeError(
                    f"there are {n_conditions} conditions: give the condition to convert"
                )
            k = 0
        elif isinstance(condition, tuple):
            if len(condition) != len(condition_shape):
                raise IndexError(
                    f"condition {condition} has {len(condition)} indices, but the conditions "
                    f"have shape {condition_shape}"
                )
            index = []
            for i, n in zip(condition, condition_shape, strict=True):
                i = _index("a condition index", i)
                if not -n <= i < n:
                    raise IndexError(
                        f"condition {condition} is out of range for the shape {condition_shape}"
                    )
                index.append(i % n)
            k = int(np.ravel_multi_index(index, condition_shape)) if index else 0
        else:
            k = _index("condition", condition)
            if not -n_conditions <= k < n_conditions:
                raise IndexError(f"condition {k} is out of range for {n_conditions}")
        shape = (self._n_grid, len(self._names))
        csc = scipy.sparse.csc_array((values[k], self._indices, self._indptr), shape=shape)
        return csc.tocsr()

    def __repr__(self) -> str:
        return (
            f"LineJacobian({len(self._names)} parameters, conditions "
            f"{self._values.shape[:-1]}, {self._n_grid} wavenumbers, {self._indices.size} "
            "values per condition)"
        )


class LineGradient:
    """The gradient of a scalar L from :meth:`LineByLine.vjp`.

    One read-only array per line field (``nu``, ``s_ref``, ... as attributes, or
    :meth:`field`), each with one value per line of the :class:`~absrbrs.LineList` in its
    order (zero for culled lines), summed over the conditions; and ``temperature``,
    ``pressure`` and ``vmr``, shaped like the conditions. Units: those of L per unit of the
    field, per K, per Pa and per unit VMR.
    """

    __slots__ = ("_fields", "_pressure", "_temperature", "_vmr")

    def __init__(
        self,
        fields: dict[str, NDArray[np.float64]],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
    ) -> None:
        self._fields = fields
        self._temperature = temperature
        self._pressure = pressure
        self._vmr = vmr

    def field(self, name: str) -> NDArray[np.float64]:
        """dL/d(``name``) of every line."""
        if name not in self._fields:
            raise KeyError(f"no line field {name!r}")
        return self._fields[name]

    @property
    def nu(self) -> NDArray[np.float64]:
        """dL/d(nu), per cm^-1."""
        return self._fields["nu"]

    @property
    def s_ref(self) -> NDArray[np.float64]:
        """dL/d(S_ref), per cm^-1/(molecule cm^-2)."""
        return self._fields["s_ref"]

    @property
    def e_lower(self) -> NDArray[np.float64]:
        """dL/d(E''), per cm^-1."""
        return self._fields["e_lower"]

    @property
    def gamma_air(self) -> NDArray[np.float64]:
        """dL/d(gamma_air), per cm^-1 atm^-1."""
        return self._fields["gamma_air"]

    @property
    def gamma_self(self) -> NDArray[np.float64]:
        """dL/d(gamma_self), per cm^-1 atm^-1."""
        return self._fields["gamma_self"]

    @property
    def n_air(self) -> NDArray[np.float64]:
        """dL/d(n_air) (including the self term where n_self is absent)."""
        return self._fields["n_air"]

    @property
    def n_self(self) -> NDArray[np.float64]:
        """dL/d(n_self) (the partial at n_self = n_air where it is absent)."""
        return self._fields["n_self"]

    @property
    def delta_air(self) -> NDArray[np.float64]:
        """dL/d(delta_air), per cm^-1 atm^-1 (including the self shift where delta_self is
        absent)."""
        return self._fields["delta_air"]

    @property
    def deltap_air(self) -> NDArray[np.float64]:
        """dL/d(deltap_air), per cm^-1 atm^-1 K^-1."""
        return self._fields["deltap_air"]

    @property
    def delta_self(self) -> NDArray[np.float64]:
        """dL/d(delta_self), per cm^-1 atm^-1 (the partial at delta_self = delta_air where it
        is absent)."""
        return self._fields["delta_self"]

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
        return (
            f"LineGradient({self._fields['nu'].size} lines, conditions {self._temperature.shape})"
        )
