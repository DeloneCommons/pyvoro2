# High-level API

`pyvoro2.compute(...)` returns the shared
[TessellationResult (2D/3D)](result.md) by default. Use
`output='cells'` only when a low-level workflow deliberately needs raw cell
dictionaries or the raw diagnostics tuple.

[Missing NumPy entries](index.md#missing-numpy-entries) in input
coordinates, IDs, weights or radii raise `ValueError` before native computation.

Use `return_geometry=True` (default) or `False` on structured calls.
Only `output="cells"` accepts the individual `return_vertices`,
`return_adjacency`, `return_faces` and `include_empty` flags.
Use `result.to_cells()` for an editable export from the same operation.
In the combined signature, `DEFAULT_TRUE` and `DEFAULT_FALSE` indicate
omitted arguments that default to `True` and `False` on their own route.
The overloads show the valid flags and return types for each route.
See [output selection](result.md#output-selection).

`tessellation_check='diagnose'` computes diagnostics without acting on the
result. `'warn'` emits one summary warning when `diagnostics.ok` is false, and
`'raise'` raises `TessellationError` in exactly the same case.

::: pyvoro2.api
