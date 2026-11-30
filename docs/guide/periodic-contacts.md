# Observed contacts and image shifts

`return_contacts=True` adds one immutable boundary-attribution table to the
existing `TessellationResult`. It works in 2D and 3D, in standard and power
mode, and in periodic, mixed-periodic and nonperiodic domains. Attribution
accounts for boundaries actually returned by the native computation. It does
not reconstruct missing source facets or certify a source-complete diagram.

## Request and inspect attribution

```python
import pyvoro2 as pv

cell = pv.PeriodicCell(((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
result = pv.compute([[.25, .5, .5], [.75, .5, .5]],
                    domain=cell, return_contacts=True)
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
structured output: `output='cells', return_contacts=True` raises. Use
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
`incomplete(reference=..., reciprocal=...)`, `is_complete(...)` or
`require_complete(...)` for the evidence your consumer needs. The reference
must always be explicit. Identity completeness requires every observed
nonwall occurrence to have an identity in that reference. Reciprocal
completeness additionally requires verified correspondence. Invalid and exactly
degenerate boundary rows block strict coverage even when every positive row is
attributable. Inserted native-empty sites without boundaries add no independent
coverage requirement.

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
is `None`, never fabricated zero. For tolerated nonplanarity, vector-area
magnitude is not a uniquely defined physical surface area. Reciprocal measures
are retained independently without averaging.

Candidate discovery uses exact necessary Cartesian bounds and complete
triangular lattice-box enumeration, followed by the same directed predicate.
Reciprocal search runs first; unresolved rows receive an independent complete
one-sided search. Each phase has a private allowance of 100,000 owner/counterpart
probes and coefficient-prefix extensions per occurrence. Exhaustion means
incomplete search, never absence or uniqueness. There is no nearest-image
restriction, fixed coefficient radius, repair, public search-size option or
fallback heuristic. Exact arithmetic has material cost; difficult admitted
bases and large candidate universes can produce partial results. The table
retains local pools and bounded issue information, not candidate histories.

## Consumers and migration

The old `return_face_shifts`, `return_edge_shifts`, `face_shift_search`,
`edge_shift_search`, `validate_*_shifts`, `repair_*_shifts` and `*_shift_tol`
keywords are removed, without aliases. Replace them with `return_contacts=True`
and, when needed, `contact_tol`. Raw boundary projections carry the immutable
row as `attribution`. `adjacent_shift` means anchor identity only; it is `None`
for an unknown identity or a physical wall. `has_contacts` reports availability;
`has_periodic_shifts` reports complete anchor accounting in a periodic domain.
`require_boundaries()` accesses raw geometry and does not establish identity
coverage.

Diagnostics request common attribution implicitly. Public analyzers accept a
result or `contacts=...` with raw cells, and report unavailable identity separately
from missing or incompatible reciprocal geometry. Removed plane/line mismatch
tolerances no longer define a second attribution policy. Existing cell-measure
and diagnose/warn/raise policies remain. Tiny rows are not filtered out of strict
attribution accounting.

Normalization consumes reliable anchor identities only where needed; it does
not require effective transport or universal reciprocal completeness. Merged
occurrences require verified reciprocal correspondence or agreement as
normalized finite polygons/segments. The old
`require_face_shifts=False` and `require_edge_shifts=False` bypasses are removed.
Nonperiodic vertex-only normalization still works without contacts. These
helpers are not G1b global-complex certification.

Pass the result to `annotate_face_properties(result, domain)` or
`annotate_edge_properties(result, domain)`, or pass the table explicitly as
`contacts=` with raw cells. They use the common directed measure and fixed
outward orientation. Unknown images produce `other_site=None`; they do not
substitute the unshifted neighbor. The obsolete edge length cutoff is removed;
face `tol` remains an intersection-descriptor tolerance only.

Separator realization requires
`require_complete(reference='effective', reciprocal=False)` before Boolean
classification, including unrequested observed boundaries. One-sided positive
identities count. Scalar measure requests refuse multiple same-direction
occurrences rather than silently summing, averaging or overwriting them.

Planar `ghost_cells` no longer performs edge attribution and no longer accepts
the old shift/search/validation/repair/tolerance options. Ordinary independent
ghost geometry and insertion safety remain. For an attributed query, append
**one** query to the persistent generator set with a fresh legal external ID and
the appropriate power operand, run ordinary G1a compute, and repeat independently
for each further query. Appending all independent queries together changes the
problem. This augmented tessellation is not a promise of bitwise identity with
`ghost_cells`; typed 2D/3D ghost attribution is future work.

This implementation awaits independent integrated acceptance review. G1b global
incidence, source-complete certification, omitted-facet reconstruction, automatic
repair and new inverse solver semantics remain outside G1a.
