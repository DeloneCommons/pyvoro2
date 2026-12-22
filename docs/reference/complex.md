# Observed complex (2D and 3D)

Both `pyvoro2` and `pyvoro2.planar` export the same provisional
`ObservedComplex` and `ComplexError`. The view and record types below live
in `pyvoro2.complex`. Obtain them through the [structured result](result.md).
Constructors are private. See [working with images](../guide/observed-complex.md)
for executable examples.

## Requests and status

Both compute functions take the keyword-only `complex=None` (default) or
`complex="established"`. The latter requires `output="result"` and includes
reciprocal contacts. `TessellationResult.complex` is read-only and initially
`None` without a request. `result.derive_complex(*, source="established")`
requires retained contact evidence and publishes and returns the same product.
Invalid choices, explicit `source=None` and absent capture raise `ValueError`.
No consumer implicitly requests assembly.

A contact upgrade publishes first, including selection on attached planar
normalizations. A failed upgrade leaves earlier products intact. A structural
refusal or unexpected assembly exception preserves the published contacts.
Only completed attempts are cached. Later contact measures leave the complex
unchanged. Shallow copies fork publication. Joint deep copies and same-version
pickle preserve associations. Views can outlive the result. Serialize updates
on each result.

| Member of `g` | Meaning |
| --- | --- |
| `source`, `dimension`, `periodic_axes` | `"established"`, 2 or 3, and a tuple of active-axis flags. |
| `status`, `ok` | `"assembled"` and true, or `"refused"` and false. |
| `issues` | Tuple of frozen `ComplexIssue(code, message, keys, roles, witness)` records. Empty on success. Keys locate original observations. Witnesses include contact reasons or a cycle residual. |
| `raise_for_status()` | Returns `None` on success. On refusal this and all data access below raise `ComplexError`, a `ValueError` with `.issues`. |

Refusal includes incomplete reciprocal evidence, ambiguous slots, fragmented
interfaces, coincident computed owners modulo the native lattice, invalid
local charts and inconsistent translated or oriented attachments. It exposes
no partial IDs. Empty catalogues can succeed with zero checks and empty arrays.

## Images and ordered uses

`g.vertices`, `g.edges`, `g.faces`, `g.cells` are read-only sequences of
`Vertex`, `Edge`, `Face`, `Cell` zero images. Lower ranks use dense IDs in
representative order. Cell IDs are input rows. IDs apply only within this
complex. In 2D cells occupy rank two and faces are empty.
In 3D faces occupy rank two and cells rank three.

Each image has `id`, `shift` and `translated(delta)`. Shifts are tuples of
unbounded integers with inactive entries zero. Use exact non-Boolean indices.
Invalid shifts raise `ValueError`. Equality and hashing use complex identity,
kind, ID and shift. All navigation results below are tuples.

| Member | Order and multiplicity |
| --- | --- |
| `x.boundary` | `Attachment(parent, child, ordinal, sign)` for every immediate use. Vertices have none. |
| `x.coboundary` | Same uses sorted by parent ID, parent shift and parent ordinal. Cells have none. For a use `a`, `a.parent.boundary[a.ordinal] == a`. |
| `e.vertices` | Tail and head with signs −1 and +1, including loops. |
| `f.edges`, planar `c.edges`, spatial `c.faces` | Children in attachment order, retaining repeats and their own orientation. Spatial faces point out of the representative owner. |
| `f.vertices`, planar `c.vertices` | Oriented edge starts, without a closing duplicate. Planar cells run counterclockwise. |
| Spatial `c.vertices`, `c.edges` | Distinct images in first encounter order through the cell's faces, reversing negatively attached faces. |
| `v.edges`, `v.faces`, `v.cells`, `e.faces`, `e.cells`, `f.cells` | Distinct incident images sorted by ID and shift. |
| `f.wall`, planar `e.wall` | `PhysicalWall` or `None`. |

## Input-aligned cells

`g.cells: CellSequence` is a read-only `Sequence[Cell]` of length `n`, the
number of inserted sites. `g.cells[i]` returns a `Cell` by input row, with
negative indexing. A slice returns a `tuple[Cell, ...]`. The method
`g.cells.by_id(site_id) -> Cell` uses the external ID. Both addresses accept
exact non-Boolean integer indices, including NumPy integers. Invalid scalar
types raise `ValueError`, out-of-range positions raise `IndexError` and
unknown integer IDs raise `KeyError`.

In every image, `c.id == c.site_index` and `c.site_id == g.site_ids[c.id]`.
`g.site_ids` is the input-order tuple of external IDs. `g.native_anchor(site_id)`
returns the stored native point. The Boolean `c.is_empty` records native
disposition, independent of raw output, measure and metric agreement. An empty
slot supports translation and retains its anchor, zero native measure, `None`
centroid and empty incidence. Only active rows contribute regions. See the
[migration example](../guide/observed-complex.md#find-a-cell-by-input-row-or-external-id).

## Traverse one observed interface

`g.boundary_for(side)` takes an original `LocalFace` or `LocalEdge` from
this computation and returns its spatial `Face` or planar `Edge` image
including the member's original lift. It rejects a local object from a
different operation with `ValueError`, even when occurrence keys match.
Tuple lookup remains available. To walk from a translated owner `c`, use
`f = g.boundary_for(side).translated(c.shift)`.

- `c.observation(f) -> BoundaryObservation` selects the exact directed use
  in this owner image, including a self-neighbor.
- `c.across(f) -> Cell | None` returns the other incident image or `None`
  for a physical wall.
- `c.outward_normal(f) -> tuple[float, ...] | None` applies this use's
  attachment sign to the shared normal. The boundary keeps its own
  orientation. Walls have one use, self-interfaces have two different
  incident images. An undefined direction returns `None`.

All three methods raise `ValueError` for a wrong boundary kind (a face
is required in 3D, an edge in 2D), foreign complex, wrong lift, nonincident
boundary or empty owner. Structural refusal blocks incidence access. Metric
disagreement alone leaves traversal available.
See [the two-image example](../guide/forward/local-cells.md).

## Original observations

Each lower image has `observations` ordered by `(owner input row, *key[1:])`.
The tail is a vertex slot, a planar edge or spatial face ordinal, or a spatial
edge's increasing pair of native slots. The first observation is the
`representative`, with zero potential and sign +1. Sort these representatives
by the same order within each rank to obtain element IDs. Public keys still
start with the external site ID. All records have `key`, `potential`, `sign`
and `cell`. An observation of image shift $s$ belongs to cell shift $s-p$ for
potential $p$. Unknown keys raise `KeyError`. Each forward lookup below returns
the image in the original owner's zero cell. For an observation `o`,
translate by `o.cell.shift` to recover the selected image.

| Lookup and record | Additional members |
| --- | --- |
| `g.vertex_for((site_id, slot))` → `Vertex`, with `VertexObservation` | Native offset `local_position`, reported `position`, exact `tolerance`, `native_residual_squared`, `reported_residual_squared`. |
| `g.boundary_for((site_id, ordinal))` → planar `Edge` or spatial `Face`, with `BoundaryObservation` | `native_label`, original `vertex_indices`, native `local_vertices`, `measure`, `length` (2D) or `area` (3D), `centroid`, `normal`. The key is the same operation's contact `occurrence`. |
| `g.edge_for((site_id, lo, hi))` → spatial `Edge`, with `EdgeObservation` | `local_vertices` in increasing native slot order, once per local edge. Requires `lo < hi`. |

`c.site_id` identifies the generator. `c.anchor` reports its stored anchor
in this image. `c.local_area` (2D) or `c.local_volume` (3D) is the original
input-aligned native float. `c.local_centroid` uses signed simplex moments, with the
original outward fan in 3D, even for an anchor outside the cell.

Directed boundary measures use native segment length or vector-area magnitude.
Directed centroids use the midpoint or the unsigned triangle-area weighted
fan rooted at the first native slot. Normals are outward unit vectors in the
reporting frame. `o.length` (2D) and `o.area` (3D) return `o.measure`,
including `None`. An observation can have a measure while
`result.contacts[o.key].measure` is unrequested. No geometry read publishes
products or updates raw records. These views retain the captured geometry
even with `return_geometry=False` or after releasing the result.

## Graph geometry and agreement

`native_lattice` $L$, `reporting_matrix` $M$, `reporting_origin` $b$ and
`reporting_parity` describe the captured frame. For each vertex, align
original slots as $q=a+u-pL$ (anchor, local offset, potential) and take their
exact mean $m$, one vote per occurrence. `v.position` rounds $b+(m+sL)M$
once at shift $s$. `e.endpoints` reports each endpoint independently.

The read-only properties below use these unrounded lifts in Cartesian
reporting coordinates, preserving every ordered use and its image.
Scalars are `float` and points, vectors and directions are immutable
`tuple[float, ...]`. Unavailable results are `None`. Dimension-inapplicable
properties, including on observations and local measurements, raise
`AttributeError`.

| Image | Shared measurement |
| --- | --- |
| `Edge` | `vector` points from tail to head. `length` is its magnitude. `centroid` is the midpoint. In 2D only, `normal` is the right unit normal $(v_y,-v_x)/\lVert v\rVert$. |
| `Face` (3D) | `area_vector` is half the cyclic sum of cross products of consecutive vertices. `area` is its magnitude and `normal` its unit direction. `centroid` is the signed area centroid of the orthogonal projection onto the plane through the vertex mean perpendicular to the area vector. |
| `Cell` (2D) | `area` and `centroid` use signed polygon moments along the oriented edge walk. |
| `Cell` (3D) | `volume` and `centroid` use signed tetrahedra. Each face fans from its vertex mean to the original shared edges, including for a warped ring. The projected face centroid plays no part in this sum. |

Exports round independently. An overflowing vector component withholds
the tuple. Positive measures that overflow or round to zero are unavailable.
A collapsed edge retains its midpoint and has zero length. A zero area
vector gives zero area and no projected centroid. Neither degeneracy has
a unit normal. A distant lift can lose its absolute positions while retaining
directions and measures. Zero signed cell content gives zero measure and no
shared centroid. Negative content withholds both. Neither changes `is_empty`
or the original descriptors.

See the [measurement migration](../guide/observed-complex.md#migrate-earlier-development-code)
and [moment definitions](../development/g1b-observed-complex.md#lifted-graph-geometry).

### Coordinate agreement

`g.metric` and `v.metric` are shift-independent `MetricSummary` records.
`native` checks the squared distance between $q$ and $m$. `reported` checks
the larger squared error at shifts zero and $p$ between the actual rounded
mean export and the unrounded transformed observation. Both compare inclusively
with the squared tolerance of that occurrence's owner. These checks do not
gate incidence or certify arbitrary lifts.

Each `MetricCheck` has `n_checked`, `n_failed` (over budget among checked),
`n_unavailable`, `max_squared` (exact `Fraction`), `max_distance_upper`
(rational upper bound), and `worst` (`MetricWitness.vertex_id`, `.key`,
`.shift`, with shift `None` for native). At equal maximal squared error,
both vertex and complex summaries choose the least vertex ID, then owner
input row, native slot and audited shift. The witness key retains the
external site ID. See [relabeling and migration](../guide/observed-complex.md#relabel-sites-without-reorienting-the-geometry).
Unavailable members count once and have no reported residual. Extrema and
witnesses are `None` without checked members. `ok` requires zero failures and
zero unavailable members in the check or both checks for the summary.

## Compact read-only NumPy exports

| Access | Shape and dtype |
| --- | --- |
| `g.vertex_positions` | `(V,d)` float64 zero-image positions. |
| `g.positions(vertex_ids, shifts)` | Integer IDs of shape `S` and absolute shifts of shape `S + (d,)` give that latter shape, float64. No broadcasting or negative IDs. |
| `g.edge_vectors`, `g.edge_lengths` | `(E,d)` and `(E,)` float64 in global edge order. |
| `g.empty_mask` | `(n,)` bool in input order, true for native-empty sites. |
| `g.boundary_arrays(k)` | `BoundaryArrays(offsets, child_ids, shifts, signs)` for parent rank `1 <= k <= d`. |

For parent ID `i` use `offsets[i]:offsets[i+1]` in the three payloads.
Offsets are intp of length parent count plus one, including `[0]` for an empty
rank. The top rank has `n + 1` offsets, repeated across each empty input row.
For $m$ uses, child IDs are intp and signs int8 of length $m$. Relative
shifts have shape `(m,d)` and dtype int64, or object containing Python integers
if any coefficient exceeds range. Add them on descent and subtract on ascent.
Widen operands before fixed-width arithmetic. Unavailable geometry gives NaN
scalars or all-NaN rows. See the [mathematical contract](../development/g1b-observed-complex.md).
