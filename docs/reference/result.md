# Common tessellation result

`pyvoro2.compute` and `pyvoro2.planar.compute` return one `TessellationResult`
by default or with `output="result"`. Obtain the result from a computation.
Direct construction from dictionaries is retired. See
[local cells and migration](../guide/forward/local-cells.md) for executable
examples in both dimensions.

## Output selection

| Request | Return value and geometry |
| --- | --- |
| Default or `return_geometry=True` | `TessellationResult` with all local geometry. |
| `return_geometry=False` | Same type, all rows, coordinates, shifts, measures and empty states. |
| `output="cells"` | Editable `list[dict]` with the original low-level ordering, flags and schema. |
| `output="cells", return_diagnostics=True` | A pair of the raw list and dimension-specific diagnostics. |
| `result.to_cells()` | Fresh editable dictionaries from this operation in input order, including empty sites. Respects the selected local geometry. |

Use `include_empty`, `return_vertices`, `return_adjacency` and `return_faces`
or `return_edges` only with `output="cells"`. Each route rejects explicit
options reserved for the other, even if they equal the displayed defaults.
Individual geometry flags default to true in raw mode. Raw `include_empty`
defaults to false. Even with it enabled the native order can differ from
input order. Explicit contact products, complex assembly and planar
normalization require structured output.

Structured diagnostics are attached to `tessellation_diagnostics` whenever
computed. They count hidden slots. Raw diagnostics still report omitted
power sites with `HIDDEN_IDS`. Planar `normalized_vertices` and
`normalized_topology` are separate products. The `global_vertices` and
`global_edges` conveniences refer to these products. Checks, contacts,
normalization and assembly can use private geometry without enabling
suppressed local fields.

## Row and coordinate contract

`result.cells` is a read-only sequence of `LocalCell`. `cells[i]` uses the
input position, including negative indexing. Slices return tuples.
`cells.by_id(k)` uses the external ID. Both addresses accept integer
indices including NumPy integers. Booleans and invalid scalar keys raise
`ValueError`, bad positions raise `IndexError`, and unknown integer IDs
raise `KeyError`.

| Members | Meaning |
| --- | --- |
| `dimension`, `periodic_axes`, `periodic_dimension` | Cartesian dimension \(d\) (2 or 3), tuple of active directions, number of active directions. |
| `origin`, `translation_vectors` | Lower bounds or supplied lattice origin. Read-only \((d,d)\) matrix of Cartesian row vectors, or `None` if no periodic directions. Rectangular domains use the full box-length diagonal. Only active rows admit translations. |
| `sites`, `anchors`, `site_shifts` | Read-only \((n,d)\) arrays of original sites, actual reported generator anchors and preparation coefficients. An unavailable reported anchor has a NaN row. |
| `ids`, `cell_measures`, `empty_mask` | Read-only input-aligned arrays. Native disposition determines emptiness. A computed zero-measure cell stays computed. |
| `input_weights`, `backend_radii`, `representation_shift` | Original weights when supplied, radii for power mode, and the common shift for weight-first input. |

In ordinary periodic cases `site ≈ anchor + site_shift @ translation_vectors`.
Preparation coefficients have the `remap_cart` sign. Preparation may snap,
and native readback may differ from the submitted point. These coefficients
are recorded during preparation, independently of display rounding and
user-basis wrapping. Shifts are full-length tuples of Python integers on local
objects, with zero inactive coefficients.

## Local observations

`pyvoro2.LocalCell` and `pyvoro2.planar.LocalCell` name the same class.
`site_index`, `site_id`, `site`, `anchor`, `site_shift` and `is_empty` belong
to the inserted row. A spatial cell has `volume` and `faces`. A planar cell
has `area` and `edges`. An inapplicable dimension-specific attribute raises
`AttributeError`. Cell measures are native floats. `vertices`, `adjacency`
and side collections are tuples. Points are Cartesian tuples in the anchor
image. Adjacency entries are tuples of vertex indices.

An empty cell retains its anchor and a zero measure, with empty collections
and `centroid is None`. On computed cells, omitted geometry raises `ValueError`
for vertices, adjacency, sides and centroid. `has_boundaries` reports the
geometry selection. `require_boundaries()` returns tuples of typed sides aligned
with input rows, or raises when geometry was disabled.

Each `pyvoro2.LocalFace` or `pyvoro2.planar.LocalEdge` has an `owner`,
`occurrence` (external owner ID, original native ordinal), `native_label`,
`vertex_indices` and `vertices` in original slot order. The label alone
establishes no identity. Spatial `area` is the magnitude of the vector area.
Planar `length` is the segment length. The outward unit `normal` transforms
as a polar vector, including under reflection. Side `centroid` uses the
segment midpoint or the area-weighted fan rooted at the original first
vertex. Cell `centroid` uses signed simplex moments, including for off-site
power generators.

All descriptors use original owner-relative offsets before absolute rounding.
Unavailable positions, measures, directions or centroids individually return
`None`. A zero-length edge can have a midpoint and no normal. A zero vector
area has no normal. A face fan with no positive triangles or a cell with
nonpositive signed total has no centroid. Reading properties starts no
native solve, contact search, publication or assembly.

## Contact selection

`side.contact` returns the currently selected immutable `ContactBoundary`
or `None`. It and `side.neighbor_status` are always safe to read. A local
area or length does not request the independent table measure.

| `neighbor_status` | `neighbor_index`, `neighbor_id` | `anchor_shift`, `effective_shift`, `wall` |
| --- | --- | --- |
| `"not_requested"` | `ValueError` with request guidance. Includes retained-only and measures-only cases. | Same error. |
| `"neighbor"` | Input row and external ID. | Walking shift, source-relative transport if established, and `None`. |
| `"wall"` | Both `None`. | Both shifts are `None`. `wall` is a `PhysicalWall`. |
| `"unresolved"` | `ValueError` with occurrence and reason. | Same error. |

Missing reciprocity, slot correspondence or effective transport alone leaves
an established neighbor intact. Inspect the row's `issues`, `reciprocal`,
`slot_map`, `measure` and `search_work`. Distinguish retained evidence
(`has_contact_evidence`), a selected table (`has_contacts`), and coverage
(`table.is_complete(...)`). `has_periodic_shifts` requires complete anchor
accounting in a periodic domain.

## Publication, copies and export

`result.derive_contacts(product=None, *, measures=False)` publishes cumulative
immutable products. Satisfied requests reuse the table. Saved local sides
on that result observe upgrades. Earlier rows, tables and normalization
wrappers keep their selections. Attached planar wrappers are updated without
rebuilding geometry. Derivation on a table stays detached. Serialize updates
on a result.

`derive_complex()` publishes reciprocal contacts first, then an assembled
[ObservedComplex](complex.md) or a structural refusal. Assembled `g.cells[i]`
aligns with `result.cells[i]`. The checked `g.boundary_for(side)` preserves
the occurrence's lift. Use `cell.observation(interface)` and
`cell.across(interface)` on the incident cell image. On that image
`local_area` (2D) or `local_volume` (3D) preserves `result.cell_measures[i]`.
Its `area` or `volume` measures the assembled boundary. Reading either
leaves the table's selected products unchanged.

With `from copy import copy`, `copy(result.cells)` returns the same read-only
sequence. It sees contact upgrades even for cells first accessed through
the alias. Use `copy(result)` to share immutable provenance and publish
independently. A separately copied side keeps the selection at copy time.

A saved local cell or side can retain its owner's geometry, selected rows,
indices and operation token. Global images keep the complex alive. Deep copy
or pickle related objects together to preserve associations with fresh
provenance. Pickle support is for the same package version.

`to_cells()` detaches nested editable containers and applies raw reporting
conventions, including reversed cycles under reflection. Plain records remap
labels to external IDs. Captured records keep immutable occurrence references
for same-operation joins without projecting adjacency. Supply
`contacts=result.contacts` when editing these records. Raw-only implicit
diagnostics and inverse `return_cells=True` keep their terminal projection.
See [contact products and coverage](../guide/periodic-contacts.md).

## Result members

::: pyvoro2.result.TessellationResult

## Local classes

::: pyvoro2.local.LocalCellSequence

::: pyvoro2.local.LocalCell

::: pyvoro2.local.LocalFace
    options:
      inherited_members: true
      show_bases: false

::: pyvoro2.local.LocalEdge
    options:
      inherited_members: true
      show_bases: false

## Observed-boundary attribution

::: pyvoro2.contacts
