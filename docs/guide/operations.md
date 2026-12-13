# Operations

pyvoro2 exposes three high-level operations. They correspond to three common
questions you may ask about a set of sites. The same three verbs also exist in
`pyvoro2.planar` for 2D workflows.

1. **What does the full tessellation look like?**  
   (Compute every Voronoi/power cell.)
2. **Which site owns this location in space?**  
   (Assign arbitrary query points to sites.)
3. **What would the cell of a hypothetical point be?**  
   (Compute a “probe” cell by temporarily adding the point.)

All operations are **stateless**: `compute` and `locate` load one native
container for a call, whereas `ghost_cells` loads a fresh container for each
query. Results are returned as Python data structures; there is no persistent
container object that you need to manage.

The same three operation names also exist in the dedicated 2D namespace
`pyvoro2.planar`. See [Planar 2D](planar.md) for the planar-specific domains,
result schema, and wrapper conveniences.

## Coordinate scale and numerical safety

Voro++ uses **fixed absolute tolerances** internally. pyvoro2 reserves the
distance through `1e-5` (squared distance at most `1e-10`) as a mandatory
backend-safety regime and rejects pairs there on the prepared Cartesian and
submitted native operands before insertion. Relevant fully periodic spatial
insertions also require the [unchanged-coordinate guard](#fully-periodic-spatial-insertion-admission).
This prevents public duplicate options from admitting a known fatal/invalid
native pair, but very small unit systems can still be unsuitable for meaningful
geometry.

pyvoro2 intentionally does **not** rescale inputs automatically.
If you work in very small or very large units, **rescale explicitly** before
calling `compute`, `locate`, or `ghost_cells` (for example, multiply all
coordinates and domain vectors by a constant).
Scale radii by the same factor and mathematical weights by its square.

You can also request an optional **Python-side** policy above the mandatory
floor:

```python
result = pyvoro2.compute(
    points,
    domain=cell,
    duplicate_check='raise',
    duplicate_threshold=1e-3,
)
```

`duplicate_check='off'` disables only this additional policy. `warn` warns for
a safe pair strictly below the user threshold and then proceeds; `raise`
raises `DuplicateError`. A threshold at or below `1e-5` adds no optional range.
`duplicate_wrap=False` selects unwrapped Cartesian distance only for the
optional policy. Mandatory periodic safety always uses certified minimum-image
geometry, including seams, corners, partial periodicity, and triclinic cells.

All inserted generators also obey native containment. On every non-periodic
axis the valid interval is half-open: `lo <= x < hi`. Periodic axes are remapped
to their primary interval. This applies to the persistent sites used by all
three operations and to temporary `ghost_cells` generators. Locate queries are
not inserted; admitted queries retain their existing outside-query behavior.
See [query admission](#current-locate-query-restriction) for possible refusal.

## Native construction controls and rejection

Every `compute`, `locate`, and `ghost_cells` call validates its inputs before
constructing the stateless native container. Site coordinates must have shape
`(n, 3)`, query coordinates must have shape `(m, 3)`, and all coordinates must
be finite. Power radii must have shape `(n,)`, while ghost radii are scalar or
query-aligned as documented; every radius must be finite and non-negative.
Box bounds must be finite and strictly ordered, and periodic parameters must
produce finite, safe native constructor arithmetic. Invalid values raise
`ValueError` before native construction.

Fully periodic 3D `PeriodicCell` operations accept either source handedness
when [frame qualification and numerical admission](domains.md) succeed.
Reflection reporting preserves face and cyclic vertex-adjacency orientation,
including faces-only and adjacency-only output. Numerical frame failure is an
operation-level `ValueError`, not a declaration of mathematical singularity.

The three native grid controls have strict meanings:

- `init_mem` is the positive initial per-block particle capacity. It must be
  a positive exact non-Boolean index-protocol scalar within the C++ `int`
  range. Python integers and in-range NumPy signed or unsigned integer scalars
  are common examples; other genuine index-protocol scalars are accepted too.
  Python/NumPy Booleans, floats, strings, complex values, and scalar arrays are
  rejected.
- `blocks` is an explicit length-3 sequence of positive exact non-Boolean
  index-protocol scalars, one per axis, with the same examples, rejections, and
  C++ `int` range. When supplied, these are the selected counts instead of
  counts derived from `block_size`.
- `block_size` is an optional positive finite real scalar used to derive block
  counts. A supplied value is validated even when explicit `blocks` select the
  counts.

Before allocation, pyvoro2 also checks native integer products and a
source-derived estimate of allocations known to occur eagerly during container
construction. The aggregate estimate may be at most exactly 1 GiB
(1,073,741,824 bytes); a larger estimate raises `ValueError`. This is a safety
limit, not a promise about total peak memory, and there is no unsafe override.
Use fewer blocks, a larger derived `block_size`, or a smaller `init_mem` when a
valid configuration exceeds it. These guards change rejection behavior only;
valid in-cap tessellations follow the existing numerical path.

### Actual insertion presence

All native compute and locate routes check the actual primary population `N`
after persistent insertion, before any cell evaluation or owner search. Locate
checks even an empty query batch. Each nonempty independent ghost query checks
`N+1` after inserting the sentinel. A mismatch raises `RuntimeError`; it cannot
be reported as an empty power cell, a missing owner, or an ordinary empty ghost.
Lazy periodic image copies do not count as primary particles. With the existing
fresh-container and distinct-ID preconditions this establishes insertion
presence, not unchanged coordinates or preserved pair separation.

The narrow [vendor correction](https://github.com/DeloneCommons/pyvoro2/blob/dev/vendor/voro%2B%2B/PATCHES.md)
retains strictly contained generators whose inactive-axis upper block index
rounded out of range, in both rectangular dimensions. It preserves half-open
bounds and changes the index only. The separate locate-query remapping path
and periodic remapping retain their existing numerical limits.

### Fully periodic spatial insertion admission

For 3D `PeriodicCell` operations, native preflight requires inserted coordinates
with a possible duplicate partner to remain unchanged during ordinary Voro++
insertion:

| Operation | Rows checked for additional native remapping |
|---|---|
| `compute` or `locate`, at least two persistent sites | Every persistent row, even when locate's query array is empty |
| `compute` or `locate`, zero or one persistent site | Exempt from this pair hazard |
| Nonempty ghost batch with persistent sites | Every persistent row and every inserted ghost row |
| Empty ghost batch or ghosts without persistent sites | Exempt; an empty ghost batch constructs no query container |

Uninserted locate queries retain their separate [F2-A1 admission](#current-locate-query-restriction).
Outward binary64 intervals enclose `width = period / block_count`,
`reciprocal = 1 / width`, and `scaled = coordinate * reciprocal` in native
source order. Each scaled interval must stay within `[0, block_count)`.
Ambiguity between primary blocks is allowed; exact lower seams remain admitted.
Coordinate-specific refusals identify the inserted role, row and axis in a
`ValueError`; unsupported batch-wide arithmetic also raises `ValueError`.
All checks precede native construction, run once per batch and do not change
the submitted coordinates.

This bounded refusal prevents a near-upper endpoint from triggering additional
native periodic remapping: coupled shear subtraction can shrink a previously
safe pair below Voro++'s fatal duplicate threshold. The distance floor is
unchanged. Even a well-separated, half-open contained row within a few rounding
steps of an upper endpoint can be refused conservatively. Ordinary public
preparation snaps upper seams away from this strip; containment by itself is
not the admission proof. A different block layout can change admission, but is
not a guaranteed remedy. Positive subnormal coordinates whose scaling
underflows can also refuse when outward bounds extend below zero; exact zero
remains admitted. Splitting ghost or locate query batches does not relax the
persistent-site check.

The shared check covers the confirmed persistent and ghost remapping witnesses
in both standard and power modes, including direct native calls. It changes
neither source lifting, snapping, frames or reporting, nor planar/rectangular
insertion. This is not universal native insertion certification; inherited
planar degeneracy behavior, extreme-power arithmetic, lazy periodic
image creation and other separately documented native limitations remain.

## 1) `compute(...)`: tessellate all sites

`compute` computes the Voronoi (standard) or power/Laguerre (weighted) cell for
each site. It returns a `TessellationResult` by default in both dimensions.

### Standard Voronoi

```python
result = pyvoro2.compute(points, domain=box, mode='standard')
```

This is the classic “midplane” Voronoi construction. Raw cell dictionaries are
available as `result.cells`; input-aligned measures and empty state are
available as `result.cell_measures` and `result.empty_mask`.

### Power/Laguerre (weighted)

```python
result = pyvoro2.compute(
    points,
    domain=box,
    mode='power',
    weights=weights,
    include_empty=True,
)
```

Here `weights[i]` is the \(w_i\) in
\(\lVert x-p_i\rVert^2-w_i\). Weights have squared-length units and may be
negative. pyvoro2 uses one common global shift to convert them to non-negative
backend radii before entering Voro++; this representation shift does not change
the diagram. Adding a common constant to all weights is therefore geometrically
invariant. The input and converted representation must remain finite;
non-finite input or overflow during conversion raises `ValueError` before the
native call.
Finite representability is necessary for conversion but does not guarantee a
numerically resolvable native tessellation. Voro++ evaluates radical geometry
with binary64 squared-radius arithmetic, so very large absolute `radii**2`
values or genuine weight ranges relative to squared coordinate/domain scales
can lose geometric resolution. There is no universal safe cutoff: the onset
depends on scale, geometry, platform, and compiler, and periodic power
tessellations are a particularly sensitive regime. Historical problematic
examples around radii `1e8` are evidence, not a universal safe/unsafe threshold;
real weight contrasts and floating-point representation also matter. See the
[R-O03 investigation register](https://github.com/DeloneCommons/pyvoro2/blob/dev/notes/maintainer-review/review-register.md).
The periodic QR frame improves numerical stability but does not repair this
backend limitation or introduce a radius cutoff or automatic workaround.

Power-mode `compute(...)` requires exactly one of `weights=` or the existing
`radii=` representation. Radii have length units and should not be interpreted
as unique physical radii; valid radius-based power computations remain
unchanged. Standard-mode `compute(...)` rejects both representations. Direct
weights are available on `compute(...)`, not on `locate(...)` or
`ghost_cells(...)`.

Power diagrams can produce **empty cells** (volume 0). Voro++ omits those in its iteration;
pyvoro2 can reinsert explicit empty-cell records when `include_empty=True`.

### Periodic neighbor image shifts

In periodic domains, a face between $i$ and $j$ corresponds to a specific periodic image of $j$.
If your goal is a periodic neighbor graph, this image information is essential.

Request it with:

```python
result = pyvoro2.compute(points, domain=cell, return_faces=True, return_vertices=True, contacts="reciprocal", boundary_measures=True)
```

`result.require_contacts()` returns authoritative partial evidence; require
coverage explicitly before interpreting missing graph keys.
`result.require_boundaries()` accesses raw geometry aligned with input order.
Captured structured boundaries expose `native_label` and `occurrence` alongside
local geometry. Use `row = result.contacts[face['occurrence']]` for the established
neighbor and `row.anchor_shift` or `row.effective_shift`. See
[both references and raw-return migration](periodic-contacts.md).

For oriented uses, lifted vertices and reverse incidence, request
`complex="established"` or call `result.derive_complex()` on a captured result.
Check [structural status and coordinate agreement](observed-complex.md)
separately.

### Structured and raw cell output

The structured result is the normal path. Code that deliberately needs the raw
cell dictionaries can select the explicit low-level output mode:

```python
cells = pyvoro2.compute(points, domain=box, output='cells')
```

`output='cells'` is a supported current output mode and is retained in v0.8; it
is not part of the compatibility-removal list. With this mode,
`return_diagnostics=True` returns `(cells, diagnostics)`. With the preferred
structured output,
diagnostics are stored in `result.tessellation_diagnostics` and the return is
always one `TessellationResult`:

```python
result = pyvoro2.compute(
    points,
    domain=box,
    return_diagnostics=True,
)
diagnostics = result.require_tessellation_diagnostics()
```

## 2) `locate(...)`: assign query points to sites

`locate` answers a simpler question than full tessellation:

> Given a query point $q$, which site owns it?

This wraps the Voro++ routine `find_voronoi_cell`.

```python
out = pyvoro2.locate(points, queries, domain=cell, return_owner_position=True)
owner_ids = out['owner_id']
```

If `return_owner_position=True`, the output also contains `owner_pos`.
In periodic domains this position may be a **periodic image** of the generator, chosen
consistently with the query point.
It is a reported numerical native position, not a source-image coefficient or
an exact reconstruction of an original input point.

### Current locate-query restriction

Uninserted queries follow a different path from inserted generators. In
particular, `PeriodicCell` queries are projected directly into the native frame;
they do not use the stable source-lifting preparation described in the
[domain guide](domains.md#backend-primary-remapping-helpers).

All six spatial/planar standard/power locate bindings conservatively check the
complete query batch before constructing the native container. Admission covers
query remapping (including coupled triclinic shears), signed quotient products,
block/search indices, worklist truncation/reflection and integer owner-image
corrections. An unsupported query raises `ValueError` identifying its zero-based
row, axis and failed operation. Finiteness alone is not an admission guarantee:
even a representable initial block index can fail a later product or correction,
and cancellation at large origins can invalidate a worklist index.

Preflight does not snap, wrap or otherwise alter queries; admitted queries
follow the existing native remapping and search. Ordinary seam owners, external
IDs, native periodic-image positions and missing-owner sentinels are preserved.
ID-only calls have the same admission boundary because the backend still
assembles owner positions. A nonperiodic outside return established by the guard
ends that query's route. If interval bounds cannot establish an earlier outside
return, the guard may inspect a later axis and conservatively refuse an extreme
coordinate, even when the unguarded native path would have returned no owner.
Such a `ValueError` denotes unsupported arithmetic for the batch, not a
missing-owner result. Empty query batches retain constructor checks without
hypothetical find-specific refusals.

**Known rectangular upper-boundary limitation.** In both dimensions, on a
nonperiodic axis, a query strictly inside the domain can still be reported
as not found when floating-point block arithmetic rounds its index to the
excluded upper block. For example, with bounds `[-1, 1)`, one block on that
axis and query coordinate `np.nextafter(1.0, 0.0)`, the native subtraction
can round to the full interval width. This affects the separate
`find_voronoi_cell` query remapping in standard and power modes, even when
all generators were successfully inserted. The insertion correction does
not fix this query path. Consequently, a missing-owner result in this
boundary case is not evidence that the query is outside the domain. The
limitation and a focused follow-up correction are recorded in the
[functional plan](../development/plans/functional-sequencing.md#f2-bounded-query-corrections-before-api-extensions).

Keep queries near the domain at a numerically suitable scale; do not use this
interface for arbitrary remote coordinates. For a finite box, classify clearly
outside queries in the application before dispatch when their magnitudes are
extreme. There is no universal coordinate cutoff independent of the domain
and selected block grid.

For periodic queries, generate local coordinates directly when the application
can do so without losing the intended location. Applying generator
`remap_cart` as a generic workaround changes the query convention: its snapping
can change ownership near a separator. It also does not supply a validated
remote owner-position reconstruction. Admission is a bounded arithmetic safety
check, not an ownership-accuracy certificate for large residuals, recovery of
phase lost during projection, or certification of inherited lazy triclinic
image creation and extreme-power arithmetic. Conservative refusal is possible
when rounding bounds cannot establish safety. Remote-query recovery remains
separate work in the
[functional plan](../development/plans/functional-sequencing.md#current-implementation-priority).

## 3) `ghost_cells(...)`: compute probe (ghost) cells

`ghost_cells` asks a slightly different question:

> What would the cell of $q$ look like if $q$ were inserted as an additional site?

Both dimensions construct a fresh native container for each query, insert the
prepared persistent sites and exactly one ghost through normal insertion, and
compute only the ghost cell. Its native identity is initialized before any
periodic image or cell computation. Output is copied into Python-owned records
before destroying that query's native state.

```python
ghost = pyvoro2.ghost_cells(points, queries, domain=cell)
```

Each returned record describes the polyhedron of the ghost cell.

A ghost query is temporarily inserted. It must therefore lie in every
non-periodic half-open interval and be safely distinct from the persistent
generators. An outside non-periodic ghost now raises `ValueError`; a valid
inserted ghost may still produce an empty cell geometrically.

### Independent queries, empty cells and legacy labels

Queries do not compete with one another. Batch order, repeated positions and
repeated positions with different radii do not retain earlier query images or
radius state. Separate singleton calls are no longer needed to avoid the
former 3D periodic batch-state defect.

A strictly dominated power ghost can have a genuinely empty cell: its record
has zero measure and `empty=True`. `include_empty=False` omits records with the
empty flag while preserving original `query_index` values. At exact zero-area
equality, the inherited planar backend can return `area=0` with `empty=False`
and degenerate vertices; filtering empty records does not guarantee removal of
all zero-measure geometry. Strict domination and zero-measure degeneracy are
distinct. Every independent query checks the actual primary population after
persistent and sentinel insertion. Missing insertion or missing sentinel
selection raises `RuntimeError` in both dimensions, rather than an empty cell.
Contained coordinates that round to an excluded upper block on an inactive
rectangular axis now use the last block without changing the coordinate. With no persistent sites, each ghost has the domain/self-image-
bounded cell, independent of its radius. An empty query batch returns `[]`
after validation, including resource checks; it creates no container.

Persistent native IDs remain `0..n-1`; the inserted ghost uses positive
`INT_MAX`, while its public record keeps `id=-1`. Raw boundary labels in
`[0,n)` are remapped to external IDs. Positive `INT_MAX` and negative labels
are preserved. External IDs equal to `n` or `INT_MAX` remain legal; a legal
external `INT_MAX` is numerically indistinguishable from the reserved marker
in legacy output. Geometry calls do not reject that collision.

Initialized identity does **not** certify complete periodic ghost contacts.
Fully periodic seed-cell labels can be zero, and rectangular/planar periodic
seed supports can retain negative labels. Not every self-image boundary gets
`INT_MAX`, and a legacy label need not identify a physical wall or persistent
owner. Ghost attribution is unavailable in both dimensions; the former planar
shift options are removed. For attributed queries, append one query with a fresh
legal external ID and appropriate power operand to ordinary G1a compute, then
repeat independently for each additional query. This augmented tessellation is
not promised bitwise identical to `ghost_cells`. See [observed contacts](periodic-contacts.md).
Typed identities and ghost-image metadata remain separate work.

### Repeated setup cost

For `M` queries and `N` persistent sites, setup performs `M` constructions and
`M*N` persistent-site insertions. Unit-cell setup, periodic images and search
workspaces repeat. Fully periodic insertion also checks duplicates within
blocks; this repeated work can reach `O(M*sum(n_b**2))` for block occupancies
`n_b`. Large batches or crowded blocks can therefore be expensive.

Only one query's native container and cell workspace remain live at once.
The existing 1 GiB known eager allocation cap applies per construction, not
multiplied by `M`; later dynamic growth and accumulated Python results are
outside that estimate. The scan-based ghost selector adds no ordering array.
For a nonempty query batch, the augmented count `N+1` must fit C++ `int`.

### `query` vs `site` in periodic domains

For periodic domains, an inserted ghost is prepared in the native primary
chart before cell computation. Each spatial (3D) record contains:

- `query`: the original coordinate you supplied
- `site`: the prepared/native representative reported in Cartesian coordinates

Both fields use Cartesian reporting coordinates, but projection, numerical
remapping, snapping and reporting can change their difference beyond an exact
integer lattice translation. In a triclinic domain, `site` is not the literal
internal coordinate submitted to Voro++. See the
[preparation limits](domains.md#backend-primary-remapping-helpers).
Planar records currently provide `site` and `query_index` without the extra
original-coordinate `query` field; retain the input queries when that provenance
is needed.
