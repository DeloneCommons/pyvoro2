# Observed contacts and image shifts

Select the information needed by each consumer in 2D and 3D standard/power
compute. Products account for boundaries actually observed by Voro++; they do
not reconstruct missing source facets or certify a source-complete diagram.

| Request | Product and work |
| --- | --- |
| `contacts=None, boundary_measures=False, complex=None` (default) | Local cells; no optional capture unless an implicit consumer requires it. |
| `contacts="retain"` | Immutable same-operation evidence and tolerance policy; no attribution table, owner preparation, search or boundary scalars. |
| `contacts="identity"` | Established anchor/effective identities and physical walls, with partial coverage and reasons. |
| `contacts="reciprocal"` | Identity plus attempted mutually unique whole-boundary correspondence and unique slot maps where available. |
| `boundary_measures=True` | Independent directed observed area (3D) or length (2D); may be requested alone or with any contact product. |
| `complex="established"` | [Observed complex](observed-complex.md) plus reciprocal contacts. Assembly leaves directed scalar publication optional. |

Actual products are the union of explicit requests and implicit consumer needs.
Compute-time diagnostics request identity and reciprocity, without measures.
Planar topology and periodic vertex normalization request identity; finite
vertex-only normalization needs none. Local cell measures and visualization
need no contact evidence.

## Progressive result derivation

```python
import pyvoro2 as pv

domain = pv.Box(((0., 1.),) * 3)
result = pv.compute([[.25, .5, .5], [.75, .5, .5]],
                    domain=domain, contacts="retain")
identities = result.derive_contacts("identity")
assert result.contacts is identities
matched = result.derive_contacts("reciprocal")
full = result.derive_contacts(measures=True)
assert result.contacts is full
assert result.derive_contacts("identity") is full
assert identities.products == {"identity"}  # earlier immutable value

# Table derivation is detached: this does not change result.contacts.
branch = identities.derive_contacts(measures=True)
assert branch.products == {"identity", "measures"}
assert result.contacts is full
```

Both result and table expose `derive_contacts(product=None, *, measures=False)`.
Allowed products are `None`, `"identity"`, `"reciprocal"`; adding neither a
product nor measures raises, even after publication. Result calls publish and
return the current cumulative immutable table. A satisfied request returns that
same object, including a partial attempt; it never retries silently. Table calls
remain detached. Chaining on a returned table publishes only the first result
call; use successive calls on the result to publish each upgrade. Both union
products and preserve
established identities. `products` is a read-only frozenset drawn from
`"identity"`, `"reciprocal"`, `"measures"`; reciprocity includes identity.

Derivation uses the original immutable capture and validated tolerance. It never
reruns generator preparation, insertion or Voro++, reads mutable raw geometry,
or backfills raw annotations. No tolerance override is accepted on derive.
Plain compute without evidence raises an informative `ValueError`; run a new
compute to change operands or tolerance. A changed identity from the same
capture/policy is an invariant violation, not a silent replacement. A stronger
failure preserves earlier established evidence. Periodic identity may use joint
search internally; a later correspondence upgrade can repeat Python predicates.
Requested measures are reused. Capture lives as long as a result, derivative or
associated raw record owns it, with no global registry or persistent proof cache.

`has_contact_evidence` reports retained capture without deriving. Retain-only
has evidence but no table. `require_contacts()` checks table availability and
never derives. It raises on pure retain. `has_contacts` includes measures-only tables; it is not a completeness
claim. `has_periodic_shifts` still requires complete periodic anchor attribution.

The result remains frozen and slotted: callers cannot assign its fields. One
controlled publication replaces the contact table and the selections of any
attached compute-time planar normalization wrappers. It reuses their cells,
coordinates and mappings without rerunning normalization. Earlier tables,
earlier wrappers and standalone normalizations retain their selection. Invalid
requests, conflicting established evidence and unexpected staging exceptions
leave the previous table and views unchanged; valid partial products publish.

Aliases see publication. Shallow copies have independent publication targets,
sharing mutable raw cells and immutable capture/products. Deepcopy and same-version
pickle preserve joint associations and read-only aligned arrays, even after raw
edits. Supplied constructor tables must share the identical capture, including
empty results; equal inputs do not establish operation identity. Serialize
upgrades on one result; there is no thread-safe multi-field read guarantee.

Eager and deferred requests with the same observations, policy, flags and
implicit-consumer product union have equivalent public content and downstream
behavior. Ordinary staged upgrades agree too. Under constrained work, retain
previous proofs: finite identity may establish anchors that direct reciprocal
search cannot establish at the same allowance. Upgrading preserves them and the
actual stronger-attempt exhaustion/work; no identity prepass or retry is added.
Adding measures alone does not repeat identity work. For independent measures,
start from a pristine retained result (or a shallow fork made before publication).

## Request and inspect attribution

```python
import pyvoro2 as pv

cell = pv.PeriodicCell(((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
result = pv.compute([[.25, .5, .5], [.75, .5, .5]],
                    domain=cell, contacts="reciprocal", boundary_measures=True)
contacts = result.require_contacts()
for boundary in contacts.for_cell(0):
    print(boundary.occurrence, boundary.adjacent_cell,
          boundary.anchor_shift, boundary.effective_shift,
          boundary.reciprocal, boundary.measure, boundary.issues)

keys = contacts.keys(reference='effective')
verified_keys = contacts.keys(reference='effective', reciprocal=True)
contacts.require_complete(reference='effective', reciprocal=False)
```

The same API is exported by `pyvoro2.planar`. Explicit attribution requires
structured output: any explicit non-None `contacts` or true `boundary_measures`
with `output="cells"` raises. Implicit diagnostics preserve raw output shapes. Use
`result.cells` when raw dictionaries are also needed. Raw `return_vertices`,
`return_faces` and `return_edges` flags do not disable private evidence required
by attribution or a derived consumer. Ordinary compute without such a consumer
has no attribution capture or search cost.

A row's `occurrence` is `(external_cell_id, original_boundary_ordinal)` within
this computation. `contacts[occurrence]` retrieves it. The table retains every
original occurrence, its `native_label`, `vertex_indices` and a shared immutable
owner-local vertex pool exposed through `local_vertices`. Native 3D cycles are
inward; planar segments retain their native order. Reporting-frame rotations
and caller/raw-cell mutation do not change this evidence. Deep copies and
same-version pickle round trips preserve it.

Established neighbor ID and `anchor_shift` are available together, or both
are `None`. `effective_shift`, `reciprocal`, `slot_map`, `wall` and `measure`
are independently available evidence. A verified inactive-axis wall has a
`PhysicalWall(axis, side, coordinate)` in the native rectangular frame. A
negative native label alone does not establish a wall.

## References and reciprocal evidence

The **anchor** coefficient describes the observed connector from the owner's
stored native anchor to a neighbor's stored anchor plus a lattice translation.
The **effective** coefficient transports that identity through the same
operation's preparation into the source-indexed numerical image family, in
the original user-basis coefficient convention. It does not assert numerical
equality with the connector formed from the original source coordinates.

Both references preserve exact reversal, inactive zero coefficients, nonzero
self-images and arbitrary-size Python integer shifts. Effective transport can
fail while anchor identity and verified reciprocity remain usable. No other
reference is silently substituted. See [ADR 0033](../development/decisions/0033-source-connectors-and-realization-reference.md).

Identity and reciprocity answer different questions. One-sided local geometry
can establish a unique neighbor image even if the other cell is native-empty,
its boundary is absent, or its observed polygon is incompatible. `reciprocal`
is set only after both endpoints completely establish a unique compatible
relation: their whole finite boundaries must match in reversed order and each
must satisfy its own directed power-plane predicate. Coplanarity or equal graph
keys alone do not establish correspondence. `slot_map`, when available, maps
original vertex slots to the reciprocal occurrence; it can remain unavailable
if a tolerated whole-boundary match has more than one slot correspondence.

## Partial results and strict coverage

Partial attribution is the normal result. Inspect `issues` and use
`incomplete(reference=..., reciprocal=False, slots=False)`, `is_complete(...)` or
`require_complete(...)` for the evidence your consumer needs. The reference
must always be explicit. Identity completeness requires every observed
nonwall occurrence to have an identity in that reference. Reciprocal
completeness additionally requires verified correspondence. Invalid and exactly
degenerate boundary rows block strict coverage even when every positive row is
attributable. Inserted native-empty sites without boundaries add no independent
coverage requirement. `slots=True` also requires a unique slot map and implies
reciprocity. Verified walls are exempt from reciprocal/slot checks. Graph and
coverage checks require the relevant requested product: `keys`, `incomplete`
and `require_complete` raise for an unrequested product; `is_complete` returns
False. Empty tables are complete only for a requested applicable product.

Issue strings distinguish invalid/degenerate geometry, unknown labels or
invalid walls, missing eligible counterparts, incompatible observed counterparts,
reciprocal or local ambiguity, incomplete searches, unavailable measures and
unavailable effective transport. A failed geometry match is not a missing
counterpart. `search_work` records reciprocal and local work separately.

`keys()` returns sorted observed identities, canonicalized by the lexicographic
minimum of `(i, j, shift)` and `(j, i, -shift)`. Deduplication merges only graph
identity, never occurrences, polygons or directed measures. It retains distinct
images and nonzero self-image contacts. The example above has six graph keys:
two between the sites and four self-image keys along y and z.

A missing key under incomplete coverage is **unknown**. A missing key after
complete observed accounting is **not observed in this numerical result**.
Neither statement establishes mathematical absence in the source diagram. The
weighted-cross regression illustrates the limit: a positive source facet at
`epsilon=2**-52` can be omitted by the native producer while observed attribution
is complete; at `2**-20` it is observed.

## Geometry, tolerances and resource limits

The common predicate uses exact arithmetic on the captured finite binary64
operands, including exact squares of stored radii. It tests directed support,
owner-side containment with a strictly interior witness, and fixed-orientation
projected convexity. It does not orient a power boundary toward its generator.
Ordered collinear polygon vertices are allowed; crossings, repeated projected
vertices and backtracking are rejected. There is no tiny-measure cutoff.

Each owner's default distance allowance is the exact binary64 constant `1e-10`
times an outward dyadic enclosure of its captured local bounding-box diagonal.
`contact_tol=<finite nonnegative distance>` replaces that allowance. The
neighbor's scale never relaxes the owner's directed test. Whole-boundary
correspondence uses the maximum of the two owner allowances. This is a declared
observed-geometry tolerance, not an error bound on the native producer.

`measure` is the directed segment length in 2D or vector-area magnitude in 3D,
rounded from exact local operands to binary64. A positive unrepresentable result
is `None` with `measure_unavailable`, never fabricated zero. Without the measures
product, `measure=None` means unrequested; exact zero classification still runs
for identity/correspondence without materializing or rounding a scalar. For tolerated nonplanarity, vector-area
magnitude is not a uniquely defined physical surface area. Reciprocal measures
are retained independently without averaging.

Candidate discovery uses exact necessary Cartesian bounds and complete
triangular lattice-box enumeration, followed by the same directed predicate.
Periodic identity and all reciprocal requests search reciprocally first;
unresolved rows receive an independent complete
one-sided search. Finite identity directly validates the sole allowed image
zero, charging one eligible-owner probe and no lattice-prefix work. Each phase has a private allowance of 100,000 owner/counterpart
probes and coefficient-prefix extensions per occurrence. Exhaustion means
incomplete search, never absence or uniqueness. There is no nearest-image
restriction, fixed coefficient radius, repair, public search-size option or
fallback heuristic. Exact arithmetic has material cost; difficult admitted
bases and large candidate universes can produce partial results. The table
retains local pools and bounded issue information, not candidate histories.

## Consumers and migration

The pre-v0.9 `return_contacts` keyword is removed without an alias. Its exact full
replacement is `contacts="reciprocal", boundary_measures=True`. Choose identity
for graphs/Boolean realization, reciprocal for correspondence, and measures
only when the consumer needs boundary scalars. This is an intentional change on
the unpublished development line. The lifecycle and projection changes to
accepted P1 are integrated through [PR #187](https://github.com/DeloneCommons/pyvoro2/pull/187).

The old `return_face_shifts`, `return_edge_shifts`, `face_shift_search`,
`edge_shift_search`, `validate_*_shifts`, `repair_*_shifts` and `*_shift_tol`
keywords are removed, without aliases. Replace them with `contacts="reciprocal", boundary_measures=True`
and, when needed, `contact_tol`.

Captured structured cells carry local geometry, the signed internal `native_label`
and public `occurrence=(external_owner_id, original_boundary_ordinal)`. They omit
`adjacent_cell`, `adjacent_shift` and `attribution`; the immutable table is the
contact interface. Join geometry explicitly:

```python
for face in result.cells[0]["faces"]:
    row = result.require_contacts()[face["occurrence"]]
    print(face["vertices"], row.adjacent_cell, row.anchor_shift)
```

Plain compute without capture preserves low-level `adjacent_cell` labels and
external-ID remapping, with no verified image/wall claim. Raw-only compute with
implicit diagnostics and inverse `return_cells=True` retain a fixed projection:
`attribution` is the selected row, neighbor ID and anchor shift are present
together or both null, and verified walls use their negative label/null shift.
Inverse matching continues to use effective identity. No projection occurs when
inverse cells are omitted. Derivation never rewrites raw records.
`has_contacts` reports availability;
`has_periodic_shifts` reports complete anchor accounting in a periodic domain.
`require_boundaries()` accesses raw geometry and does not establish identity
coverage.

Diagnostics request common attribution implicitly. Public analyzers accept a
result or `contacts=...` with raw cells, and report unavailable identity separately
from missing or incompatible reciprocal geometry. Removed plane/line mismatch
tolerances no longer define a second attribution policy. Existing cell-measure
and diagnose/warn/raise policies remain. Tiny rows are not filtered out of strict
attribution accounting.

Normalization accepts `contacts=derived_table` with the originating result or
raw cells. Its returned wrapper retains the selection; cell dictionaries do not.
Explicit selection takes precedence over wrapper selection, then a historical
fixed projection where present. Extracting/recombining cell lists loses wrapper
selection: pass `contacts=table` explicitly for same-capture subsets.
Normalization consumes reliable anchor identities only where needed; it does
not require effective transport or universal reciprocal completeness. Merged
occurrences must have the same normalized vertex IDs and relative lattice shifts,
up to cyclic reversal and common translation. Verified reciprocal contacts can
remain separate normalized faces/edges when those representations differ, even
if their coordinates are very close. Contact tolerance never overrides
normalization tolerance. Exact reconstruction checks refuse mappings outside the
requested tolerance in any Cartesian component, including remapping roundoff.
Such refusal leaves the contact table intact. The old
`require_face_shifts=False` and `require_edge_shifts=False` bypasses are removed.
Nonperiodic vertex-only normalization still works without contacts. These
helpers are not G1b global-complex certification.
Structured and raw inputs both support `copy_cells=False`, returning the original
cell list with annotations; the default shallow-copy behavior remains available.

### Normalization validation

Ordinary validation accepts separate, internally coherent normalized boundaries.
It checks vertex ID/shift metadata, consumed attribution and each local boundary's
assigned global mapping when topology is available. The constructor's exact
finite-reconstruction check against `tol` remains unchanged. Normalized boundary
counts need not equal canonical contact-key counts.

```python
normalized = pv.normalize_topology(result, domain=cell)
diagnostics = pv.validate_normalized_topology(normalized, cell, level='strict')
assert diagnostics.ok
assert diagnostics.ok_face_vertex_sets is None  # not requested

# Inspect a stronger requirement without raising on its failure:
shared = pv.validate_normalized_topology(
    normalized, cell, check_face_vertex_sets=True, check_vertex_face_shift=True,
)
print(shared.ok_face_vertex_sets, shared.ok_vertex_face_shift)
# Add level='strict' to require these checks: NormalizationError is possible
# even when the ordinary validation above succeeds.
```

For `pyvoro2.planar`, use the same calls with `check_edge_vertex_sets=True` and
`check_vertex_edge_shift=True`. Both dimensions also offer
`check_incidence=True` for image-qualified incidence sanity checks in fully
periodic topology without walls. These three options now default to `False`.
The Euler/polygon sanity check remains enabled and warning-level. Incidence
retains its documented warning/error thresholds; it is not a G1b guarantee.

`level='strict'` raises for error-level findings under the selected checks; it
does not switch on additional requirements. Shared checks follow actual verified
reciprocal occurrences. Failure to share normalized IDs/images, or unavailable
reciprocity, is an unmet optional requirement rather than an internally broken
representation. Different periodic images of one global vertex ID are valid.
Unchecked/inapplicable counts and statuses are `None`. Requested but unavailable
correspondence has status `False` and an explanatory issue, even with zero
established mismatches. Overall `ok` is not a claim of shared correspondence or
a globally coherent periodic complex. None of these checks certifies G1b global
incidence, equivalence or winding. See the [3D](../reference/validation.md) and
[2D](../reference/planar/validation.md) API references for counts and severities.

### Other attributed consumers

Pass the result to `annotate_face_properties(result, domain)` or
`annotate_edge_properties(result, domain)`, or pass the table explicitly as
`contacts=` with raw cells. They reuse requested measures or compute the exact local scalar from captured
geometry when it was not requested. No rounded world-coordinate reconstruction
is used for a captured scalar. They use fixed
outward orientation. Unknown images produce `other_site=None`; they do not
substitute the unshifted neighbor. The obsolete edge length cutoff is removed;
face `tol` remains an intersection-descriptor tolerance only.

Pass the result directly to contact-dependent consumers. For extracted bound
lists or subsets, pass `contacts=result.contacts` (or an older same-capture table)
explicitly. A bare unprojected list has no selected table; local property helpers
can use captured local operands but leave neighbor descriptors unavailable.
Reordering boundaries and adding unrelated annotations are supported. Consumers
check capture identity, original native-boundary membership, exact owner/ordinal,
native label, domain and consumed geometry/site under the reporting/reflection
convention. Foreign/stale associations and injected projection fields refuse.
Diagnostic marking joins original occurrences without requiring unused vertices;
contact totals use the whole table, cell-measure totals use supplied cells.
Standalone readers never derive or replace compute-time diagnostics. Publication
leaves explicit property annotations unchanged; rerun the helper to refresh them.

Removing `attribution` detaches only an actually projected compatibility record;
a supplied derivative cannot reattach it. On captured structured records, absent
`attribution` is normal and does not permit mixing edited geometry with capture.
For deliberately edited local geometry, construct fresh plain records from copied
IDs, sites, vertices, boundary indices and required measure/empty fields, without
capture or projection metadata. Deepcopy alone preserves association. Derivation
from immutable capture remains available after allowed raw edits.

Separator realization requests identity and boundary measures only for scalar
consumption; optional diagnostics promote reciprocity. It requires
`require_complete(reference='effective', reciprocal=False)` before Boolean
classification, including unrequested observed boundaries. One-sided positive
identities count. Scalar measure requests refuse multiple same-direction
occurrences rather than silently summing, averaging or overwriting them.
Rows sharing a directed `(owner, adjacent, anchor_shift)` carry
`duplicate_directed_identity`, whether their finite geometry agrees or conflicts.
They remain distinct, retain their measures and established identities, and do
not fail Boolean identity coverage solely because of multiplicity. Opposite
observations, different images and physical walls are not such duplicates.

`match_realized_pairs(..., contact_tol=None)` forwards the same override to
spatial or planar compute, with weights or radii. The existing active-set
`solve_self_consistent_power_weights(..., contact_tol=None)` forwards it to every
path realization and the final accepted-state realization. Neither this option
nor a permissive diagnostic policy bypasses complete effective accounting.

Planar `ghost_cells` no longer performs edge attribution and no longer accepts
the old shift/search/validation/repair/tolerance options. Ordinary independent
ghost geometry and insertion safety remain. For an attributed query, append
**one** query to the persistent generator set with a fresh legal external ID and
the appropriate power operand, run ordinary G1a compute, and repeat independently
for each further query. Appending all independent queries together changes the
problem. This augmented tessellation is not a promise of bitwise identity with
`ghost_cells`; typed 2D/3D ghost attribution is future work.


## Practical support limits

The independent acceptance audit of PR #175 at `680bd6b` reported these
near-symmetric FCC fixtures under the default engineering tolerance:

| Cartesian jitter | Positive rows | Identified | Reciprocal |
|---|---:|---:|---:|
| `1e-8` | 439 | 373 | 158 |
| `1e-6` | 448 | 445 | 426 |
| `1e-4` | 448 | 448 | 448 |
| `1e-3` | 448 | 448 | 448 |

For all 69 unidentified positive rows in the first two fixtures, the audit
completed the candidate search: candidates failed the declared plane-distance
threshold despite valid projected polygons. Some were ordinary-area faces.
This is a possible tolerance-compatibility limit of represented native geometry,
not an enumeration failure. The default has not been widened. The audited
`1e-8` jitter fixture recovered identity coverage with `contact_tol=1e-8` while
retaining one-sided rows; the `1e-6` fixture recovered reciprocity with `1e-9`.
Those values belong to those coordinate scales and fixtures, not a universal
tolerance recommendation.

The same audit's planar square-grid controls found 3, 19 and 84 exactly zero
rows for 4, 16 and 64 sites, respectively. All 16, 69 and 256 positive rows were
identified. Positive identities remain useful, but exact zero observations block
strict coverage and therefore strict inverse Boolean realization. Increasing
`contact_tol` cannot cure exact degeneracy. Diagnostic filtering cannot make
incomplete observed accounting complete. Geometry repair and a different
degeneracy policy remain separate scientific decisions.

Exact relation reuse reduces repeated work, but attributed compute and repeated
inverse realization remain materially more expensive than bare Voro++ compute.
See the reproducible measurements in the repository's `benchmarks/README.md`.
Tolerance compatibility, observed coverage, source completeness and practical
throughput are separate properties.


The targeted corrections received independent closure acceptance in PR #175.
G1b global
incidence, source-complete certification, omitted-facet reconstruction, automatic
repair and new inverse solver semantics remain outside G1a.
