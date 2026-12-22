# Planar normalization API

Pass a `TessellationResult` for normalization with the default copy policy.
Use `result.to_cells()` and `contacts=result.contacts` for editing with
`copy_cells=False`. Normalized wrappers retain their selected table;
in-place normalization does not write that selection into cells. Staged topology
uses the wrapper selection unless explicitly overridden. Previously returned
wrappers retain their selection after result publication.

::: pyvoro2.planar.normalize
