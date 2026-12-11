# Planar normalization API

Pass a `TessellationResult` directly, or select `contacts=table` explicitly for
extracted same-capture raw lists. Normalized wrappers retain their selected table;
in-place normalization does not write that selection into cells. Staged topology
uses the wrapper selection unless explicitly overridden. Previously returned
wrappers retain their selection after result publication.

::: pyvoro2.planar.normalize
:::
