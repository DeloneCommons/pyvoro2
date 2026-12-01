# Planar normalization validation API

Ordinary `validate_normalized_topology(normalized, domain, level='strict')`
checks local vertex ID/shift metadata, consumed attribution and each local
edge's assigned global representation when topology is available. Coherent
reciprocal edges may remain separate. Construction's exact finite-reconstruction
check against `tol` is unchanged and is not replayed by this validator.

`check_vertex_edge_shift`, `check_edge_vertex_sets` and `check_incidence` now
default to **False**. Select the first two explicitly to require shared vertex
ID/image transport or matching vertex ID multisets across verified reciprocal
occurrences. Unavailable correspondence then produces an error; graph keys
cannot supply missing reciprocal evidence. The vertex-set count counts
mismatched directed edge occurrences; the shift count counts unmatched vertex
images across directed occurrences. Legitimate different images of one global
vertex ID are retained. The optional incidence check counts edge images in
fully periodic topology without walls; separate coherent representations may
not satisfy its thresholds.

Counts and `ok_*` statuses are `None` when unchecked or inapplicable, including
checks skipped after an internal representation error. Requested but unavailable
correspondence has status `False` and `RECIPROCAL_BOUNDARY_UNAVAILABLE`, even if
the numeric mismatch count is zero. Actual local mapping/consumed-evidence errors
use `INVALID_NORMALIZED_REPRESENTATION`. `ok` means no error-level issues under
the selected checks; strict raises exactly when `ok` is false and does not enable
additional checks. This is not G1b global incidence, equivalence or winding
certification, nor an audit of every mutable field.

`check_polygon=True` remains the default. Warning-only `LOW_VERTEX_INCIDENCE` and
`BAD_POLYGON_COUNT` findings can leave their descriptive subchecks false while
overall `ok` remains true. Strict normalized validation raises only for an
error-severity finding. Example limits never suppress findings. See the
[ordinary and explicit shared-check examples](../../guide/periodic-contacts.md#normalization-validation).

::: pyvoro2.planar.validation
:::
