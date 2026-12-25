# API reference

This is the Python API. The Rust API reference will be on [docs.rs](https://docs.rs/absrbrs)
once the crate is published. Both follow the {doc}`conventions`.

## `absrbrs`

```{eval-rst}
.. automodule:: absrbrs
   :no-members:

.. py:data:: __version__
   :type: str

   The installed package's version: the version of the Rust workspace, in PEP 440 form (the
   pre-release ``0.1.0-alpha.1``, for example, is ``0.1.0a1``).
```

The package also re-exports {func}`absrbrs.cross_section`, {class}`absrbrs.LineByLine`,
{class}`absrbrs.CrossSection`, {data}`absrbrs.MAX_CROSS_SECTION_VALUES`,
{data}`absrbrs.MAX_LINE_PARAMETER_ENTRIES`, {data}`absrbrs.MAX_THREADS`,
{class}`absrbrs.LineList`, {class}`absrbrs.WaterContinuum`,
{class}`absrbrs.CarbonDioxideContinuum`,
{class}`absrbrs.CollisionInducedAbsorption`, {class}`absrbrs.CrossSectionTable`,
{class}`absrbrs.StateGradient`, the line-parameter constructors and classes of
{mod}`absrbrs.line_derivatives` and the exceptions of {mod}`absrbrs.errors`, and provides
{mod}`absrbrs.partition` and {mod}`absrbrs.special`.

## Cross sections

```{eval-rst}
.. automodule:: absrbrs.engine
   :no-members:

.. autofunction:: absrbrs.cross_section

.. autoclass:: absrbrs.LineByLine
   :members: cross_section, vjp

.. autoclass:: absrbrs.CrossSection
   :members: values, wavenumber, temperature, pressure, vmr, derivatives, line_jacobian, d,
      to_xarray

.. py:data:: MAX_CROSS_SECTION_VALUES
   :module: absrbrs
   :type: int
   :value: 268435456

   The most values (the cross sections and every requested derivative together, the line
   derivatives counting their stored values) one call may return: 2**28 (2 GiB of float64).
   Larger requests raise ``InvalidInputError`` before anything is allocated.

.. py:data:: MAX_LINE_PARAMETER_ENTRIES
   :module: absrbrs
   :type: int
   :value: 16777216

   The most (line, field) entries the line parameters of one call may have together (a mask
   counts its True values): 2**24. The extension resolves them into a layout of about 100
   bytes per entry, so this bounds that memory (about 1.6 GiB) to the order of
   ``MAX_CROSS_SECTION_VALUES``. Larger requests raise ``InvalidInputError`` before any mask
   is resolved.

.. py:data:: MAX_THREADS
   :module: absrbrs
   :type: int
   :value: 1024

   The most threads a call may use (``num_threads``).
```

## Line-parameter derivatives and the adjoint

```{eval-rst}
.. automodule:: absrbrs.line_derivatives
   :no-members:

.. autofunction:: absrbrs.line_param

.. autofunction:: absrbrs.line_scale

.. autofunction:: absrbrs.line_offset

.. autofunction:: absrbrs.line_combination

.. autoclass:: absrbrs.LineParam
   :members: name

.. autoclass:: absrbrs.LineJacobian
   :members: names, values, indices, indptr, shape, d, toarray, to_scipy

.. autoclass:: absrbrs.LineGradient
   :members: field, nu, s_ref, e_lower, gamma_air, gamma_self, n_air, n_self, delta_air,
      deltap_air, delta_self, temperature, pressure, vmr
```

`LineJacobian.to_scipy` needs the optional `scipy` extra (`pip install 'absrbrs[scipy]'`).

## `absrbrs.LineList`

```{eval-rst}
.. automodule:: absrbrs.lines
   :no-members:

.. autoclass:: absrbrs.LineList
   :members:
```

## Continua and collision-induced absorption

```{eval-rst}
.. automodule:: absrbrs.continuum
   :no-members:

.. autoclass:: absrbrs.WaterContinuum
   :members:

.. autoclass:: absrbrs.CarbonDioxideContinuum
   :members:

.. autoclass:: absrbrs.CollisionInducedAbsorption
   :members:
```

## Tabulated cross sections

```{eval-rst}
.. automodule:: absrbrs.tabulated
   :no-members:

.. autoclass:: absrbrs.CrossSectionTable
   :members:

.. autoclass:: absrbrs.StateGradient
   :members:
```

## `absrbrs.partition`

```{eval-rst}
.. automodule:: absrbrs.partition
   :members:
```

## `absrbrs.special`

```{eval-rst}
.. automodule:: absrbrs.special
   :members:
```

## `absrbrs.errors`

```{eval-rst}
.. automodule:: absrbrs.errors
   :members:
   :show-inheritance:
```
