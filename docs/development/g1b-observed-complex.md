# G1b production contract for the observed complex

**Selected 13 December 2026. Independent implementation acceptance pending.** This is the detailed
development contract adopted by [ADR 0029](decisions/0029-image-qualified-geometry-and-optional-global-complex.md).
It records the recommendation of `pyvoro2-G1b-product-and-API-review.md`,
the independent design review of [the integrated lifecycle baseline](https://github.com/DeloneCommons/pyvoro2/commit/7c7ded8638e9d09a9e0dff5091d8e8c121537d26).
[Issue #190](https://github.com/DeloneCommons/pyvoro2/issues/190) authorized
the provisional implementation on this branch. See the [guide](../guide/observed-complex.md)
and [reference](../reference/complex.md) for current behavior.
[Issue #195](https://github.com/DeloneCommons/pyvoro2/issues/195) revises
cell addressing, representative order and metric ties on the unpublished
development line. [Issue #205](https://github.com/DeloneCommons/pyvoro2/issues/205)
supersedes the provisional descriptor names and face summaries with
[shared geometry](#lifted-graph-geometry) and separately accessible
[original measurements](#properties-of-the-original-observations).
No release scope or milestone follows.

## What assembly establishes

G1b constructs an **oriented periodic incidence quotient of admitted
observations**. Whole-interface matches identify original occurrences.
Integer translations and orientation signs tell a caller which images meet
and how each is used. Incidence survives disagreement about coordinates.
Conforming geometric interpretations need additional hypotheses, including
complete, facet-connected stars. Even exact agreement can miss a positive
source facet, as in the [G0](https://github.com/DeloneCommons/pyvoro2/issues/149#issuecomment-7079961449)
weighted cross at $2^{-52}$.

Use one dimension-aware implementation for finite boxes, all four planar
rectangular and all eight spatial orthorhombic periodicity masks, and currently
admitted fully periodic spatial lattices of either reporting parity. Cover
standard calls and both weight-first and radius-first power calls. Keep all
current preparation and safety checks. The first provider uses established
reciprocal correspondence under [ADR 0035](decisions/0035-unified-observed-boundary-attribution.md)
and the [accepted contact lifecycle](decisions/0036-selectable-contact-evidence-and-verification.md).
Local computation, contacts, normalization and inverse realization retain
their independent contracts.

## Request and publication

Both `pyvoro2.compute` and `pyvoro2.planar.compute` gain the keyword-only
`complex: Literal["established"] | None = None` beside `contacts` and
`boundary_measures`. Use `complex="established"` despite shadowing the
Python built-in in these wrappers. Preserve all other defaults, arguments
and return shapes. `TessellationResult` gains the read-only slot
`complex: ObservedComplex | None` and the method
`TessellationResult.derive_complex(*, source="established")` returning
`ObservedComplex`. The sole source is `Literal["established"]`.

Export the same `ObservedComplex` and `ComplexError` types from both
namespaces. Document views, attachments, observations, metrics and array types
in `pyvoro2.complex`. Keep constructors, capture handles, planning and provider
details private. Only the result can both publish dependencies and supply the
native cell measures. Keep table derivation detached. There is no table or raw
list assembly entry point, second publication verb, `TessellationResult.status`,
derive-time tolerance or verification switch. The planar `r.global_vertices`
and `r.global_edges` still refer solely to normalization.

### One path with two publication points

1. Validate all supplied options before promotion, including weaker contact
   requests. Reject booleans, aliases, `"native"`, unsupported choices and
   explicit `source=None` with `ValueError`. Require `output="result"` for
   complex requests and refuse explicit raw-only combinations before native
   work. With no request, retain implicit raw diagnostic projections.
2. At the existing eager request union, add identity and reciprocity whether
   contacts were omitted, retained, identity or reciprocal. Include explicit
   measures and actual diagnostic and normalization dependencies. Respect raw
   suppression flags for vertices, edges, faces and adjacency. No consumer
   implicitly requests G1b. Without other consumers, plain and tolerance-only
   compute skip optional capture, and retain alone skips attribution and assembly.
3. Finish normal structured compute on both spatial branches and the planar
   path. Existing raising checks and normalization failures can still terminate
   compute. The public wrappers then call the same `r.derive_complex` as a
   deferred caller.
4. **Publish contacts first.** Validate the source even on a hit. Return any
   equivalent completed complex attempt by identity. Otherwise require retained
   evidence and call `r.derive_contacts("reciprocal")`. This reuses even an
   incomplete reciprocal attempt, preserves measures from a measures-only
   start and publishes the cumulative immutable table with staged replacements
   of attached planar wrappers. An upgrade or staging exception preserves the
   previous selections.
5. **Publish the complex separately.** Build and check the whole candidate
   privately, including the metric audit on success. Publish one immutable
   attempt by a single reference in `r.complex`. Refusal or an assembly
   exception leaves published contacts in place. Unexpected eager exceptions
   propagate without returning a result. Later measure publication preserves
   the same complex, descriptors and earlier views. Never consult a changing
   parent table, edit raw data, backfill rows or repeat native computation,
   generator preparation, insertion or capture.

Compare eager and deferred paths for equivalent inputs, policy and actual
evidence. Preserve G1a schedules, allowances and prior proofs. With the
existing constrained finite allowance, direct reciprocal establishes zero of
three anchors while identity followed by reciprocal retains three. Neither
finds mates. Both refuse assembly without retry, a mandatory identity prepass
or loss of earlier proofs.

### Observable states

| Situation | Outcome |
| --- | --- |
| No request | `r.complex is None`. Reading it never starts work. |
| No capture | `r.has_contact_evidence` is false. Derivation raises `ValueError` naming `contacts="retain"` and the eager alternative. The slot stays `None`. |
| Expected structural refusal | `g.status == "refused"`, `g.ok is False`, nonempty `g.issues`. Repeated derivation returns this attempt. Structure, mappings, arrays and `g.metric` raise `ComplexError`, even for dimensionally empty access. No partial complex or provisional IDs escape. |
| Success | `g.status == "assembled"`, `g.ok is True`, `g.issues == ()`. Reuse this attempt even if `g.metric.ok` is false. All incidence remains available. |
| No inserted sites | Success with zero elements, shaped empty arrays, zero checks, vacuous agreement and no maxima or worst observations. |
| Invalid arguments, broken private invariants or unexpected errors | Raise normally. Publish no new complex and never cache an exception as a refusal. |

Both outcomes expose `source`, `dimension`, `periodic_axes`, `status`, `ok`
and `issues`. `g.raise_for_status()` checks structure only. It returns `None`
on success and otherwise raises `ComplexError`, a `ValueError` carrying the
immutable issues. Use `g is None` for absence and `g.ok` for success without a
custom truth rule. A short `repr` gives source, dimension, separate site and
active-region counts, lower counts and metric outcome, or the first refusal
and issue count.

Use frozen `ComplexIssue` records with stable `code`, plain `message`, original
keys and roles, and an optional immutable witness. Keep contact reasons and
keys for locating search work. Emit `ambiguous_slots` even if a unique mate
without a slot map has no contact issues. Other examples include
`missing_reciprocal`, `non_strict_polygon`, `invalid_link`, `translation_cycle`,
`orientation_cycle`, `attachment_mismatch` and `boundary_squared`. Report in
deterministic order and stop at the failed stage. One located witness suffices
for a downstream contradiction. For a cycle give the original relation path
and residual shift or sign.

## Admission of the complete catalogue

One private adapter supplies immutable operation-local input and located issues.
Pass the original capture, policy, frame, generator and boundary catalogues,
source tag, disjoint walls and paired interfaces $(A,B,c,\sigma)$, and local
plane witnesses or established facts. The common engine performs no contact
search, provider-specific key inference or native calls. Unsupported or
inconsistent structural input refuses the **whole** complex.

### Established correspondence

- Require identical capture. Foreign capture or impossible private association
  is a programming error. Use `table.incomplete(reference="anchor", slots=True)`
  to locate coverage failures. This implies reciprocity and exempts verified
  walls, but visits only existing rows. Independently compare original keys
  and multiplicities across capture, rows and the final wall/pair partition.
  Even deletion of both sides must be detected. This accounts only for what
  the producer captured.
- Preserve all inserted external IDs and dispositions, including native-empty
  sites. Require genuine anchors, full original vertex pools and complete
  ordered boundaries for computed owners. Reject known incomplete evidence.
- A wall is one directed occurrence with an established `PhysicalWall` on
  an inactive axis. Negative seeds on active rectangular axes may indicate
  self-images. Neither a shared plane nor a native label establishes a wall
  or a merge.
- Otherwise require distinct mutual keys, opposite owners correctly identified,
  nonzero connectors, exactly opposite allowed anchor shifts, equal arity and
  mutually inverse slot bijections. Require reversed cyclic order in 3D and
  exchanged endpoints in 2D. Match `row.vertex_indices[k]` to
  `mate.vertex_indices[sigma[k]]` in their respective original pools. A
  boundary slot is not necessarily a pool index. Order each pair by original
  key $A<B$, inverting the map and negating $c$ on exchange. This ordering
  records the relation. Either side can become its geometric representative.
- Count **exactly one** occurrence on each side $(i,j,c)$ and $(j,i,-c)$.
  Reject missing, ambiguous or multiply covered sides, including fragments
  that individually have unique mates. This retains G0-P1's unsplit-interface
  restriction. The [G1b-D0 prototype](https://github.com/DeloneCommons/pyvoro2/pull/185#issuecomment-7569896523)
  checked occurrence pairing without this separate directed-key count.
  Preserve distinct shifts, nonzero $(i,i,c)$ self-images
  and every attachment. Never assemble from deduplicated
  `table.keys(reference="anchor")`.
- One-sided identity, exhausted reciprocal search or nonunique slots cannot
  support gluing. Neither effective-reference transport nor scalar measures
  are prerequisites. Unrelated `effective_unavailable` or `measure_unavailable`
  leaves valid anchor correspondence usable.

A future [native-origin provider](https://github.com/DeloneCommons/pyvoro2/issues/182)
would need atomic same-operation per-boundary origins, full accounting, valid
origin kinds and coefficients, distinct reciprocal partners, unique geometric
correspondence, local support and all common checks. Producer history cannot
establish alternative exclusion or populate established fields. A deduplicated
owner graph cannot supply the partition. No native source, fallback in either
direction, provider registry or multi-source cache is included.

### Local charts

Require a combinatorial ball with tolerance-supported local geometry. Use
exact sign and equality decisions on represented operands. Reuse G1a finite,
rank, dimension, orientation, plane-proximity, owner-side support and exact
strict-interior witness facts for each side. A computed cell needs boundaries,
finite distinct local positions, valid slots, full affine rank, nonzero edges
and use of every vertex. Power generators can lie outside their cells.

Refuse distinct **computed** owners with exactly coincident stored anchors
modulo active rows of the represented native lattice. For an exact comparison
key, reduce by active triangular rows from last pivot to first, subtracting
the floor multiple of each row. Leave inactive rectangular components alone
and hash the rational tuple. No tolerance, snapping or general image search
applies. This makes G0's exclusion explicit. A native-empty generator has no
chart and sharing its anchor alone cannot disqualify a computed owner.

**Planar cells.** Follow successors from the least slot, since the binding
enumerates `(i, cell.ed[2*i])` in index order. Require one connected
counterclockwise cycle, one incoming and one outgoing edge at every slot,
no repeated unoriented edge and every nonendpoint vertex strictly left of
each directed segment.

**Spatial cells.** Reverse native inward cycles for native outward tests.
Require at least three distinct positions and slots per face. For the
established connector or verified outward wall normal $n$, every edge and
every nonincident vertex of that face must satisfy

$$
n\cdot\big((v_{k+1}-v_k)\times(v_j-v_k)\big)>0.
$$

This excludes collinear subdivisions allowed by G1a and stars that could pass
a consecutive-turn test. Never soften these signs with `contact_tol`. Keep
G1a's tolerated plane and support policy.

Form local edges from unordered pairs of original owner slots. Require exactly
two opposite face uses per edge, a connected boundary graph and at each vertex
one connected cyclic link of degree two without duplicate link edges. Then
require $V-E+F=2$. This gives the combinatorial spherical boundary check.
Exact planarity and embeddedness do not follow. No hull sorting, splitting,
snapping or repair is allowed.

## Integer transport and oriented incidence

Use row vectors. Let $\Gamma$ be the integer shifts with inactive entries
zero, $L$ the represented native row lattice and $a_i$ the stored anchor of
owner $i$. Use arbitrary-size integers throughout. A matched pair on owners
$i,j$ has native connector $a_j-a_i+cL$. Identify $(o_A,0)\sim(o_B,c)$
for the interface and its corresponding lower occurrences. Within each rank
solve for potentials $p_o\in\Gamma$ and orientation signs

$$
p_A-p_B=c,\qquad \eta_A=\epsilon_{AB}\eta_B,\qquad \eta_o\in\{-1,+1\}.
$$

Use checked graph traversal with parent witnesses or an equivalent potential
forest. A return to the same original occurrence with residual shift or
reversed sign contradicts a bounded oriented lift and forces refusal.
**Never identify endpoints merely because they share an edge.** A closed
quotient walk can legitimately end at another image of the starting vertex.
Keep parallel edges and repeated lower elements.

### Gauge and orientation

- Order lower occurrences lexicographically by input row followed by the
  unchanged tail of their original key. The tail is the native vertex slot,
  the boundary ordinal for planar edges or spatial faces, or the increasing
  pair of native slots for spatial edges. Give the first member zero shift
  and positive sign. Order classes by that same representative order for
  dense zero-based IDs per rank. Vertex signs are positive. Cells have zero
  potential and positive sign. Their IDs are input rows, including
  native-empty slots.
- In 2D orient each local edge along its directed boundary. In 3D orient
  each local edge from smaller to larger native slot. Its relation sign
  $\epsilon_{AB}$ records whether endpoint mapping preserves this order.
  Paired planar edges and paired spatial faces have opposite outward uses
  with $\epsilon_{AB}=-1$.
- Public spatial faces point out of the representative cell in the reporting
  frame. For positive parity reverse the native inward cycle, for negative
  parity keep it. Thus reflection reverses native-outward edge order and
  negates face-to-edge signs. Transform the top orientation consistently,
  preserving cell-to-face signs. Begin the cycle at the least original vertex
  slot. Always match with original slots, never the raw reporting reversal.
  Spatial cells list faces by original boundary ordinal without imposing a
  cyclic shell order.

For fixed input rows, equivalent captured observations and the same admitted
correspondence, relabeling preserves the ordered geometry, signed incidence
arrays and metrics after mapping public owner IDs back to input rows. The
occurrence keys and contact graph canonicalization still use external IDs.
This statement excludes changes in row order, native slots, correspondence
or arbitrary diagnostic text. A change from the earlier label-based gauge
can reorient an interface and change its zero image. Compare outward cycles
in the same owner image, applying the attachment sign and allowing a cyclic
rotation. This preserves the directed geometry of each original side.

### Uses and consistency

Occurrence $o$ in owner image $t$ gives $(\mathrm{id}_o,p_o+t)$. For an
oriented local use $P\to Q$ of sign $b$, store the relative shift and sign

$$
\Delta=p_Q-p_P,\qquad \sigma=\eta_P b\,\eta_Q.
$$

From parent image $s$ the child is at $s+\Delta$. From child image $u$ the
parent is at $u-\Delta$, with the **same** incidence sign. Tail and head
signs are $-1,+1$.

Reconstruct each original edge's endpoints and each face's full ordered
boundary from the representative with signs, reversal and shifts. Allow only
the corresponding cyclic rotation for faces. Check every top-cell use against
its mapped local chart and opposite side, including opposing cell signs on
paired interfaces. Walks must join as images. For every parent of rank
$k\ge 2$ check the translated boundary squared,

$$
\sum_{P\to Q\to R}\sigma_{PQ}\sigma_{QR}
  [\,\mathrm{id}_R,\ \Delta_{PQ}+\Delta_{QR}\,]=0.
$$

Require zero for **each** ID and summed translation separately. Untranslated
counts can hide bad gluing. Keep the original ordered uses even when terms
cancel. The quotient can be nonregular and need not have global manifold
links. Impose no global Euler or zero-winding condition.

## Images and original observations

On success `g.vertices`, `g.edges`, `g.faces` and `g.cells` are lazy read-only
sequences of lightweight `Vertex`, `Edge`, `Face` and `Cell` views. Index by ID
for the zero image with ordinary sequence bounds. In 2D, cells occupy rank
two and `g.faces` and inapplicable `.faces` navigation are empty. In 3D faces
occupy rank two.

A view has `id: int` and `shift: tuple[int, ...]`. `translated(delta)` adds an
integer vector and returns a view without wrapping. Use exact non-Boolean
indices. Invalid shift length, coefficients or inactive components raise
`ValueError`. Compare and hash images by owning complex identity, kind,
ID and shift, independently of coordinates. Keep representations concise.
Repeated access may create new views. Deterministic IDs require a fixed
capture and relation set. No persistence of IDs across runs, permutations,
slot numbering, basis changes or backend versions is promised.

### Ordered uses versus distinct images

Navigation sequences below are tuples. A path through reverse uses can reach
a cell image several times. Count paths through `coboundary`, distinct images
through the convenience sequences, and original occurrences through
`observations`.

| Access | Meaning |
| --- | --- |
| `x.boundary` | Immediate attachment occurrences in parent order, empty for vertices. |
| `x.coboundary` | Reverse occurrences sorted by parent ID, parent shift and parent ordinal, empty for cells. |
| `Attachment` | Frozen `parent` and `child` images, zero-based parent boundary `ordinal` and `sign`. Either direction gives the same use, recoverable as `a.parent.boundary[a.ordinal]`. |
| `e.vertices` | Tail and head images, even for equal IDs. |
| `f.edges`, planar `c.edges`, spatial `c.faces` | Direct children in attachment order, including repeats. Each child keeps its own orientation. Read the sign on the attachment. |
| `f.vertices`, planar `c.vertices` | Start vertex of each oriented edge use, respecting its sign, with no closing duplicate. |
| `v.edges`, `v.faces`, `v.cells`, `e.faces`, `e.cells`, `f.cells` | Follow reverse uses across ranks for unique images sorted by ID then shift. Deduplicating by ID alone loses images. |
| Spatial `c.vertices` and `c.edges` | Unique images in first-encounter order through face uses, reversing negative faces. Each face use supplies its polygon. |
| `f.wall`, planar `e.wall` | Established `PhysicalWall` or `None`. A wall has a single incident cell and no artificial exterior owner. |

### Both directions of the observation map

Keys are local to the complex. Forward lookup returns the element image seen
from the original owner's zero cell. Translate the result by $t$ to see it
from owner image $t$.

| Lookup | Reverse access |
| --- | --- |
| `g.vertex_for((site_id, native_vertex_slot))` | `VertexObservation` gives unchanged native offset `local_position`, original reported `position` in the selected lift and residual details. |
| `g.boundary_for((site_id, original_boundary_ordinal))` | A planar edge or spatial face has `BoundaryObservation` records with `key` equal to `ContactBoundary.occurrence`, `native_label`, `vertex_indices`, `local_vertices` and directed descriptors. |
| `g.edge_for((site_id, lo_slot, hi_slot))` | Spatial edge with `lo_slot < hi_slot`. `EdgeObservation.local_vertices` gives the two original offsets in local edge order. Count this edge once across its two local faces. |
| `g.cells.by_id(site_id)` | The zero image at the external ID's input row, including a native-empty site. |

Each lower element's `x.observations` is a tuple of immutable records in
[representative order](#gauge-and-orientation).
`x.representative` is the first actual observation and
can differ from the graph mean. Each record exposes invariant `key`,
`potential` (integer tuple) and `sign`. For `x.shift` equal to $s$, its
`o.cell` is the supporting owner at **$s-p_o$**, including for self-interfaces.
Slots and local offsets stay fixed. Reported positions and centroids follow
that owner image.

`g.site_ids` lists all external IDs as a tuple in input order. The read-only
`CellSequence` in `g.cells` has one slot per input row. For every cell image
`c.id == c.site_index` and `c.site_id == g.site_ids[c.id]`. Negative positions
and tuple slices are supported. Positions and ID lookups use exact non-Boolean
indices, including NumPy integers. Invalid scalar types raise `ValueError`
and out-of-range positions raise `IndexError`.

`g.native_anchor(site_id)` gives the genuine stored anchor even for hidden
sites. `c.anchor` reports the translated Cartesian anchor, which may differ
from `r.sites`. Both `c.is_empty` and `g.empty_mask[c.id]` negate the captured
`NativeGenerator.computed` flag. Empty slots have zero measure, no
centroid and no incidence. Only active rows have charts and count as regions
or top-dimensional chain generators. A computed zero-measure cell retains
its disposition and must pass the same admission checks. Neither raw omission
nor refusal establishes emptiness. Unknown site IDs or occurrence keys raise
`KeyError`.

An integer address cannot authenticate another operation with the same IDs.
Join a captured raw boundary by `occurrence` to its own table, then use the
immutable row's `vertex_indices` for vertices. Current raw indices may have
been renumbered. Never infer original slots by proximity, use dictionaries
as provenance or add raw-cell back-pointers. With a typed local side from
the same operation, use `g.boundary_for(side)`. For a translated starting
cell `c` translate that boundary by `c.shift` before crossing it.

## Graph coordinates and agreement

### One mean per vertex

Publish `native_lattice` $L$, `reporting_matrix` $M$, `reporting_origin` $b$
and `reporting_parity`. Use the reporting map $H(x)=b+xM$. Anchor coefficients
follow original row order and a shift $s$ translates by $(sL)M$. Neither
the source matrix nor effective-reference coefficients can replace these
operands. The [qualified QR frame](decisions/0031-qualified-native-periodic-qr-frame.md)
does not promise exact orthogonality or exact recovery of the user lattice.

Align the unchanged native offset $u_o$ at anchor $a_i$ by its potential.
For a class $v$ of $m_v$ original vertex occurrences, use

$$
q_o=a_i+u_o-p_oL,\qquad
\mu_v=\frac{1}{m_v}\sum_{o\in v}q_o,\qquad
P_v(s)=\operatorname{RN}_{64}\big(H(\mu_v+sL)\big).
$$

Each distinct original vertex occurrence contributes once, including separate
slots of one generator. This mean minimizes the equal-weight sum of squared
native displacements. Neither face valence nor inverse tolerances weight the
mean. Retain the representative gauge $p=0$. Wrapping a single representative
would change its incident translations.

Treat binary64 inputs as exact operands. Align dyadics by integer scaling,
sum in wide integers and divide once by multiplicity. Retain the exact
rational mean or equivalent scaled numerator and denominator, which may have
an odd factor. Standard-library rationals suffice as a reference. Use one
routine for views and arrays, reconstructing each lift directly and rounding
each final reported component once to binary64, nearest with ties to even.
Never translate a rounded mean or accumulate floating translations. For
$1/3$ shifted by $-1$ in a unit period, the result is `-0.6666666666666666`.
Rounding the mean first gives `-0.6666666666666667`.

### Two fixed checks on every structural success

For each original member evaluate

$$
D_o^2=\|\mu_v-q_o\|_2^2,\qquad
R_o^2=\max_{s\in\{0,p_o\}}
\left\|P_v(s)-H(q_o+sL)\right\|_2^2.
$$

- $D_o$ measures intrinsic native disagreement before export. All zero
  means exact agreement of stored operands after transport.
- $R_o$ compares the **actual rounded output** with the **unrounded**
  transformed observation. Check the base array against each aligned member
  at zero and the original owner's lift at $p_o$, where
  $q_o+p_oL=a_i+u_o$. Check a coincident lift only once. This includes the
  frame and reporting-rounding effects that a comparison between two rounded
  positions can hide. It covers the endpoints of every zero-image edge via
  its representative owner, without certifying arbitrary translated images.
- Compare each square exactly and inclusively against **its own occurrence
  owner's** $\tau_i^2$ in each named chart. Reuse `OwnerGeometry.tau`,
  the outward enclosure of the owner-local box diagonal times represented
  `1e-10` or the captured absolute override, including zero. Reserve
  $\max(\tau_i,\tau_j)$ for G1a matching. No root rounding, ULP padding,
  angle option or division by tolerance enters a decision.

`g.metric` and `v.metric` give the same kind of shift-independent
`MetricSummary` for the complex and a vertex respectively. Its `native`
and `reported` fields each expose `ok`, `n_checked`, `n_failed`,
`n_unavailable`, `max_squared`, `max_distance_upper` and `worst`.

Count each occurrence once per check. If either required export is unavailable,
count that member as unavailable for the reported check. Otherwise count it
as checked and, when over budget, failed. Each `ok` requires zero failures
and zero unavailable members. `metric.ok` requires both checks to pass.
Use only checked members for the exact `Fraction` maximum square and its
rational `sqrt_upper` distance bound. Identify the vertex ID and original
key in `worst`, including the maximizing shift for exports. For equal maximal
squares in either summary, minimize `(vertex ID, owner input row, native slot,
audited shift)` lexicographically. Native witnesses use `None` for the shift.
The key in the witness remains `(external site ID, native slot)`. Absent
maxima and witnesses are `None`.

The zero lift depends on the representative. Changing from the earlier
external-ID convention can change the rounded error and hence the reported
verdict, even if the contact rows agree. A translation can cross a binary64
spacing boundary. The original owner lift, exact native distances, two-lift
rule and inclusive comparison retain their meanings.

On vertex observations expose `o.tolerance`, `o.native_residual_squared` and
`o.reported_residual_squared` as exact `Fraction` values for these fixed lifts.
Use `None` for an unavailable reported residual. Detail can be recomputed
lazily. A smaller residual can fail a tighter budget even when the largest
passes. A finite disagreement leaves coordinates accessible. Compute each
requested image separately. Out-of-range components withhold that position
alone, preserving other lifts, independently computable vectors and incidence.

**Difference from D0.** The drift cycle
$0,3/4,3/2,9/4,3,9/4,3/2,3/4$ has consistent shifts and adjacent gaps
$3/4$. At tolerance 1 the mean is $3/2$, the maximum squared residual
is $9/4$ and two members fail. The prototype's original representative gave
9. Conversely, observations $0,1$ with budgets $1/4,1$ admit the common
point 0 but fail at the mean. The checks describe these particular coordinates.
They neither optimize a fit nor prove that no feasible coordinates exist.

### Lifted graph geometry

Use the ordered attachment occurrences with signs and multiplicity. For each
vertex use the full composed shift $s_i$ and the exact aligned mean $\mu_i$.
The unrounded lift in Cartesian reporting coordinates is
$x_i=H(\mu_i+s_iL)$. The spatial cycle already includes reporting parity.
Work in relative coordinates to cancel common translations. Preserve the
represented operands and rational distinctions through moments and round
only on export. Never minimize an image, subtract displayed points or
average descriptor values across owners.

**Edges.** `v.position` and each of `e.endpoints` report the corresponding
lift. `e.vector` is $v=x_1-x_0$ in `e.vertices` order. `e.length` is
$\lVert v\rVert$ and `e.centroid` is $(x_0+x_1)/2$. In 2D only, `e.normal`
is the right unit normal $(v_y,-v_x)/\lVert v\rVert$. Even when the displayed
corners of a translated unit square coincide, its edges can have length one.

**Spatial faces.** For the $m$ vertices of `f.vertices` without a closing
duplicate, take indices cyclically and define

$$
p=\frac{1}{m}\sum_i x_i,\quad u_i=x_i-p,\quad
a_i=\frac12 u_i\times u_{i+1},\quad A=\sum_i a_i.
$$

Use $A$ for `f.area_vector`, $\lVert A\rVert$ for `f.area` and
$A/\lVert A\rVert$ for `f.normal`. For nonzero $A$, `f.centroid` is the
signed area centroid in the orthogonal projection onto the plane through
$p$ perpendicular to $A$. With $P_A(v)=v-A(v\cdot A)/(A\cdot A)$,

$$
C_f=p+P_A\left(\frac13\sum_i
\frac{a_i\cdot A}{A\cdot A}(u_i+u_{i+1})\right).
$$

This projection defines a descriptor only. Keep the original shared edges.
Changing the cyclic start preserves all results. Reversing the cycle negates
the area vector and normal while preserving area and centroid. The sum of
unsigned triangle areas can differ from the magnitude of the vector area.

**Cell moments.** Choose any common reference $q$ and write $y_i=x_i-q$.
In 2D walk the oriented edges of the cell. With $w_i=\det(y_i,y_{i+1})$,
use signed area $S$ and centroid $C_c$ for `c.area` and `c.centroid`.

$$
S=\tfrac12\sum_i w_i,\qquad
C_c=q+\frac{\sum_i w_i(y_i+y_{i+1})}{6S}.
$$

In 3D use the vertex mean $p_f$ as the fan hub for both owners, with
$h_f=p_f-q$. For each face use of sign $\sigma_f$ keep its unprojected
vertices in face order. Use the same signed shell for `c.volume` and
`c.centroid`, even when the generator lies outside the cell.

$$
v_{fi}=\frac{\sigma_f}{6}\det(h_f,y_i,y_{i+1}),\qquad
V=\sum_{f,i}v_{fi}=\frac13\sum_f\sigma_f A_f\cdot h_f,
$$

$$
C_c=q+\frac{\sum_{f,i} v_{fi}(h_f+y_i+y_{i+1})}{4V}.
$$

For a defined projected centroid, $A_f\cdot C_f=A_f\cdot p_f$. A fan at
$C_f$ can therefore agree in volume while changing the first moment.
Keep signed weights and divide by the shared content throughout.

**Direction and availability.** `c.outward_normal(boundary)` multiplies
a shared planar edge or spatial face normal by this image's attachment sign.
Use the same incidence check as `c.observation(boundary)` and `c.across(boundary)`.
Raise `ValueError` for a wrong dimension, foreign complex, wrong lift,
nonincident boundary or empty owner. Walls have one owner and a periodic
self-interface has two different owner images with opposite signs.

Export scalars as floats and vectors, points and directions as immutable
float tuples. Use `None` independently for unavailable descriptors.
Dimension-inapplicable properties raise `AttributeError`. Round vector
components separately, withholding the tuple on overflow. Take magnitudes
from exact squares and normalize scale-safely before export. A positive
measure rounding to zero or overflowing is unavailable. An unavailable
absolute point in a distant lift leaves intrinsic measurements accessible.

A collapsed edge retains its midpoint and has zero length. A zero area
vector gives a zero vector, zero area and no projected centroid. Both
degeneracies lack a unit normal. Zero signed cell content gives zero
measure and no shared centroid. Negative content withholds both. Preserve
the original local values and the captured empty/computed disposition.

Keep work local and on demand. A graph walk skips geometry. Measures never
require projected centroids. Cell moments use the attached vertices directly.
Metric disagreement blocks neither traversal nor measurement. Even perfect
agreement guarantees neither exact planarity, embedding, filling of the
domain nor source completeness. It gives no physical, accessibility, bonding
or QTAIM classification.

## Properties of the original observations

The original observations use immutable captured local data, independently
of shared coordinates, `return_geometry` on the result, and later publication.
Never annotate raw data or upgrade the contact table for these properties.
See the [pre-0.9 name and meaning changes](../guide/observed-complex.md#migrate-earlier-development-code).

| Property | Meaning |
| --- | --- |
| `o.measure`, `o.length` (2D), `o.area` (3D) | Original directed segment length or vector-area magnitude. The dimension-specific property returns `measure`, including `None`. |
| `o.normal`, `o.centroid` | Original side's reported outward unit normal and centroid in the selected image. |
| `c.local_area` (2D), `c.local_volume` (3D) | Input-aligned native scalar, preserved verbatim. |
| `c.local_centroid` | Signed simplex moment of the original local boundary reported in this cell image. |

Use `observed_measure` on native offsets or the identical already-requested
scalar. This preserves [ADR 0035](decisions/0035-unified-observed-boundary-attribution.md)'s
independent `ContactBoundary.measure` selection. A local `o.measure` can be
available while the table value remains `None`.

**Directed normals.** Use `outward_normal` on original native slots,
negating the inward spatial area vector. Transform as a polar vector with
$M$ and normalize scale-safely. Apply no extra parity sign. This direction
can differ from `o.cell.outward_normal(boundary)`.

**Directed centroids.** Use the segment midpoint in 2D. In 3D follow
`face_properties._poly_centroid_area_normal`'s fan rooted at the first
**native** slot before any cyclic reindexing. Weight local triangle centroids
by unsigned triangle areas. Use exact scaled cross products and a common
power-of-two scale for triangle magnitudes. An unrepresentable positive
relative weight or unsafe total makes the descriptor unavailable. On a
tolerated warp the fan can depend on its root. For local centroid $z_o$
and boundary shift $s$ report $H(a_i+z_o+(s-p_o)L)$ in the supporting
owner's image.

**Cell centroids.** Use each counterclockwise 2D edge or each outward 3D
face-fan triangle, preserving the fan root when reversing an inward triangle.
For owner-local vectors $u_1,\ldots,u_d$ and signed simplex weight
$w=\det(u_1,\ldots,u_d)$, use

$$
z=\frac{\sum w\,\sum_{j=1}^d u_j}{(d+1)\sum w},
\qquad C(t)=H(a_i+z+tL).
$$

Accumulate signed integer determinants and moments on a common local scale,
restoring units at division. The anchor can be outside a power cell. Use
the same triangulation in both sums and never divide by the independent
native measure. Require positive total signed content and finite export,
otherwise return `None`. A planar-faced convex shell gives the geometric
centroid. A tolerated warp gives the specified triangulated shell's signed
first moment without a claim of unique solid realization.

## Compact exports

Use read-only NumPy arrays with immutable backing and fresh headers, or
detached read-only copies. Export directly without constructing every view.

| Access | Shape and contents |
| --- | --- |
| `g.vertex_positions` | `(V,d)` float64 zero-image reported means. |
| `g.positions(vertex_ids, shifts)` | For integer IDs of shape `S` and absolute shifts of shape `S + (d,)` return `S + (d,)` float64 using the view rounding routine. Validate IDs and shifts. No implicit broadcasting. |
| `g.edge_vectors` and `g.edge_lengths` | On demand, `(E,d)` and `(E,)` float64 in global edge orientation, matching the views. |
| `g.empty_mask` | `(n,)` Boolean array aligned with the result's original `empty_mask`, including all inserted sites. |
| `g.boundary_arrays(k)` | `BoundaryArrays(offsets, child_ids, shifts, signs)` for all immediate uses at parent rank `1 <= k <= d`. |

Use all-NaN rows for unavailable coordinates or vectors and NaN entries for
unavailable scalars. Valid values are finite. Use `np.isfinite` for masks.
Never drop an edge or substitute zero. The frame uses captured finite inputs.

For $n_k$ parents and $m$ uses, `offsets` is `intp[n_k+1]` from 0 to $m$.
Slice `offsets[i]:offsets[i+1]` into `child_ids` of type `intp[m]`, `shifts`
of shape `(m,d)` and `signs` of type `int8[m]`. Preserve order and repeats.
Both endpoint shifts, like all attachment shifts, are relative to the parent.
Empty layers have offsets `[0]` and zero-length payloads.
The top export has `n+1` offsets. Each empty row repeats the preceding offset
without adding a use. Reverse uses address the same input rows directly.

Check before exporting shifts as int64. If any coefficient exceeds range,
export that shift array as a detached object array of Python integers.
Never reinterpret object pointers as bytes. Build, compose, reverse and
check using wide integers, including negation of the minimum int64 value.
Callers must widen fixed-width operands before potentially overflowing arithmetic.

## Ownership and implementation responsibilities

The following division keeps one common engine. Private module names indicate
proposed locations.

- **Compute and `result.py`.** Integrate at the existing request unions in
  `api.py` and `planar/api.py` and finish via the public wrappers. Leave
  internal inverse calls unchanged. Give the frozen result a non-initializer,
  non-repr product slot with controlled publication, included in
  `_snapshot_state` and restoration. Constructors and `replace` cannot attach
  foreign complexes.
- **Evidence.** Share `ContactCapture`, `NativeEvidence` and original slot
  pools. For captured structured results, take a private immutable byte
  snapshot of the input-aligned `TessellationResult.cell_measures` array at
  construction using `_ArraySnapshot` or equivalent. This costs eight bytes
  per site plus metadata and protects deferred values against public header
  changes or re-enabled writes. Share it into the complex and preserve it on
  copy. Index it directly by cell ID. Reuse the captured owner lookup for
  external keys. Keep no separate dense numbering of active cells.
  No new native payload, table field, raw scan on derive or plain-compute
  work is needed.
- **`_internal/complex_input.py`.** Adapt attribution to the checked
  partition and local witnesses. Keep admission and parity handling together.
  Reuse exact geometry without retaining search state or rerunning alternative
  exclusion.
- **`_internal/complex_assembly.py`.** Solve occurrence relations, check and
  compact. Keep one ordered boundary store per rank. Index forward uses by
  child for reverse incidence with recoverable parent ID and ordinal. Keep
  original-to-global maps and grouped indices into the same rows. Derive
  higher incidence on demand. Discard propagation graphs, temporary counters
  and prepared geometry after assembly.
- **Geometry and public views.** A private geometry module owns exact means,
  frame operations, audit, shared moments and local property kernels. Share scalar rounding
  where useful. Keep fans and simplex calculations lazy. `complex.py` owns
  the public result and typed views. Avoid public plugins and general property
  infrastructure.

Views retain an immutable complex or shared store. They outlive the result,
raw dictionaries and contact tables. Any table retained for reuse is a fixed
snapshot. No mutable parent reference or table history is needed. Preserve
identity-based result equality, independent shallow publication forks, shared
raw data and immutable products, and joint deepcopy and same-version pickle
associations. Restore disposable indexes and array headers without revalidating
edited raw geometry. Separate round trips need not share identity. Callers
serialize updates on one result. There is no concurrent multi-field atomicity
or cross-version archive promise.

Storage follows captured occurrences, attachment uses and admitted elements by
rank. The metric visits a bounded number of lifts per observation for fixed
dimension. Avoid eager image expansion. Integer bit costs and all-edge polygon
checks preclude assuming linear total cost.

## Prospective workflows

These contract examples now run together as a maintained integration test.
The snippets share names.

### Eager assembly, deferred assembly and refusal

```python
import numpy as np
import pyvoro2 as pv
from pyvoro2 import planar

box = pv.Box(((0., 1.),) * 3)
points = [[.25, .5, .5], [.75, .5, .5]]
r = pv.compute(points, domain=box, ids=[91, 4], contacts="retain",
               complex="established")
g = r.complex
g.raise_for_status()
assert g is r.derive_complex(source="established")
assert r.contacts.products == {"identity", "reciprocal"}
assert (len(g.cells), len(g.faces)) == (2, 11)

later = pv.compute(points, domain=box, contacts="retain",
                   return_geometry=False)
assert later.contacts is later.complex is None
assert later.derive_complex().ok

bad = pv.compute(points, domain=box, contact_tol=2., complex="established")
assert bad.contacts.is_complete(reference="anchor", reciprocal=True)
assert not bad.contacts.is_complete(reference="anchor", slots=True)
assert bad.complex.status == "refused" and bad.derive_complex() is bad.complex
assert any(i.code == "ambiguous_slots" for i in bad.complex.issues)
print(bad.complex.issues, bad.cell_measures)
```

Here tolerance 2 admits four reversed cyclic starts on the one interior
square. The mate remains unique. Both `bad.complex.vertices` and
`bad.complex.raise_for_status()` would raise `pv.ComplexError`.

### Winding and reverse incidence

```python
square = planar.RectangularCell(((0., 1.),) * 2, periodic=(True, True))
rs = planar.compute([[.5, .5]], domain=square, contacts="retain")
s = rs.derive_complex()
assert s is rs.complex and (len(s.vertices), len(s.edges), len(s.cells)) == (1, 2, 1)
e = s.edges[0]
start, junction = e.vertices
assert start.id == junction.id and start.shift != junction.shift
assert len(junction.edges) == 4
step = next(u for u in junction.edges if u.id == e.id and u.vertices[0] == junction)
finish = step.vertices[1]
winding = tuple(b - a for a, b in zip(start.shift, finish.shift))
assert finish.id == start.id and sum(map(abs, winding)) == 2
assert s.cells[0].area == s.cells[0].local_area == 1.
assert e.length == e.representative.length == 1. and e.centroid is not None

cube = pv.OrthorhombicCell(((0., 1.),) * 3, periodic=(True,) * 3)
h = pv.compute([[.5, .5, .5]], domain=cube, ids=[37], complex="established").complex
assert tuple(map(len, (h.vertices, h.edges, h.faces, h.cells))) == (1, 3, 3, 1)
assert len(h.vertices[0].cells) == 8
f = h.faces[0]
assert len(f.cells) == 2 and f.cells[0].shift != f.cells[1].shift
assert sorted(a.sign for a in f.coboundary) == [-1, 1]
assert all(a.parent.boundary[a.ordinal].child == f for a in f.coboundary)
```

### Observation joins, descriptors and residuals

```python
face = next(f for f in g.faces if f.wall is None)
assert face.representative.key[0] == 91  # first input, despite the smaller ID 4
assert face.normal == face.area_vector == (1., 0., 0.)
assert g.metric.native.worst.key == (91, 0)
for side in face.observations:
    row = r.contacts[side.key]
    assert g.boundary_for(row.occurrence).translated(side.cell.shift) == face
    corner = g.vertex_for((side.cell.site_id, row.vertex_indices[0]))
    assert corner.translated(side.cell.shift) in face.vertices
    assert side.area == side.measure == 1. and row.measure is None
    print(side.sign, side.area, side.centroid, side.normal)
assert face.area == 1. and "measures" not in r.contacts.products
print(face.centroid, face.normal)
owner = g.cells.by_id(91)
assert owner.outward_normal(face) == face.normal
assert owner.across(face).outward_normal(face) == (-1., 0., 0.)
print(owner.anchor, owner.local_volume, owner.local_centroid)
print(owner.volume, owner.centroid)

print(h.metric.native, h.metric.reported)
for v in h.vertices:
    o = v.representative
    assert h.vertex_for(o.key).translated(o.cell.shift) == v
    if not v.metric.ok:
        for obs in v.observations:
            n, p = obs.native_residual_squared, obs.reported_residual_squared
            if p is None or max(n, p) > obs.tolerance**2:
                print(v.id, v.position, obs.key, n, p, obs.tolerance)
```

### Array export and the boundary of two lifted cells

```python
from collections import defaultdict

B = h.boundary_arrays(1)
xyz = h.positions(B.child_ids.reshape(-1, 2), B.shifts.reshape(-1, 2, h.dimension))
assert np.array_equal(xyz[0], h.edges[0].endpoints)
segments = xyz[np.isfinite(xyz).all(axis=(1, 2))]

coefficients = defaultdict(int)
for cell in (h.cells[0], h.cells[0].translated((1, 0, 0))):
    for use in cell.boundary:
        coefficients[use.child] += use.sign
exterior = [(f, n) for f, n in coefficients.items() if n]
assert len(exterior) == 10 and all(abs(n) == 1 for _, n in exterior)
for f, n in exterior:
    cycle = f.vertices if n > 0 else f.vertices[::-1]
    print(n, tuple(v.position for v in cycle))
```

Key by full face image so only the common image cancels. In general retain
nonunit coefficients and check positions before plotting. The chain boundary
includes cavity walls and gives no embedded outer hull or unbounded-component
test. The planar analogue yields oriented edge images.

### Hidden generators, walls and an empty catalogue

```python
w = pv.compute(points, domain=box, ids=[20, 10], mode="power", radii=[1., 2.],
               complex="established").complex
assert w.site_ids == (20, 10) and w.cells.by_id(20).is_empty
assert len(w.cells) == 2 and w.cells[1].site_id == 10
assert w.cells[0].centroid is w.cells[0].local_centroid is None
assert w.cells[0].volume == 0. and not w.cells[0].boundary
assert np.count_nonzero(~w.empty_mask) == 1
assert w.boundary_arrays(3).offsets.tolist() == [0, 0, 6]
assert len(w.faces) == 6
assert all(f.wall is not None and len(f.coboundary) == 1 for f in w.faces)
print(w.native_anchor(20), w.cells[1].local_centroid)

empty = pv.compute(np.empty((0, 3)), domain=box, complex="established").complex
assert empty.ok and len(empty.vertices) == len(empty.cells) == 0
assert empty.boundary_arrays(3).offsets.tolist() == [0]
assert empty.metric.native.n_checked == 0
```

## Focused acceptance for the future implementation

Keep the Python product together, including examples, without an intermediate
experimental API. Use small synthetic checks at each boundary and exercise the
periodic square and cube through the public result first. Reuse existing contact
and lifecycle fixtures, including the [integer controls](https://github.com/DeloneCommons/pyvoro2/blob/7c7ded8638e9d09a9e0dff5091d8e8c121537d26/tests/forward/common/test_contact_integer_controls.py),
[constrained work](https://github.com/DeloneCommons/pyvoro2/blob/7c7ded8638e9d09a9e0dff5091d8e8c121537d26/tests/forward/common/test_result_lifecycle.py#L239-L261)
and [association corrections](https://github.com/DeloneCommons/pyvoro2/blob/7c7ded8638e9d09a9e0dff5091d8e8c121537d26/tests/forward/common/test_result_lifecycle_corrections.py).

| Area | Evidence to require |
| --- | --- |
| Independent topology | For one rectangular site and every mask, compare rank counts with coefficients of $(1+t)^p(2+t)^{d-p}$ for $p$ periodic axes. Compare translated uses, signs, winding and walls with products of circles and intervals, allowing gauge changes per rank. Include a finite two-box split, multiple images per owner pair, parallel edges with equal endpoint IDs and repeated uses. |
| Provider and local admission | Corrupt actual captures in small controlled copies. Remove one or both sides, duplicate a directed interface, exchange owners, break inverse maps and use inactive shifts or unclassified labels. Check collinear, crossed and disconnected cycles, bad links despite plausible Euler counts, unused slots, coincident lifted owners and unequal subdivisions. Preserve contacts on refusal. Confirm valid anchor assembly with effective transport or scalar unavailable. |
| Integer consistency | Inject nonzero translation and reversed orientation on separate identity cycles and require located witnesses. Alter an edge or face use while preserving unshifted cancellation. Check translated reconstruction and boundary squared independently. Include a wide coefficient and a true winding loop. |
| Scientific limits | Keep D0's omitted positive source facet as a fixed regression allowing successful observed incidence with zero residual. Cover ordinary, skew, lifted and reflected fixtures, both power inputs, hidden generators omitted and returned, and a captured difficult refusal without assuming platform-invariant native topology. |
| Metric | Use independent rational checks for eight-member drift, unequal budgets, zero tolerance, exact threshold equality, repeated slots across faces, one-third rounding, large-origin cancellation, nonfinite export with another valid lift and positive out-of-range length. Compare accessor values with audited exports. Preserve incidence on disagreement. |
| Original properties | Check both directed values, walls, translated centroids, normal signs on reflection and use reversal, unavailability, warped fan area conventions and absence of implicit measure publication. In both dimensions the unit-box pair at $x=1/4,3/4$ with radii $5/8,0$ cuts at $57/64$. The second nonempty cell has centroid $x=121/128$ with its generator outside. |
| Shared geometry | Compare exact polygon and projected moments and independently integrate signed shell moments. Distinguish the vertex mean fan from a projected-centroid fan on a warped ring. Check oriented area closure and differences between original sides, the shared interface and selected table products. |
| Lifecycle and ownership | Cover absent capture, tolerance alone, retain, measures alone, identity, reciprocal, diagnostics and planar normalization. Instrument native work, capture, attribution, scalar rounding and assembly. Test validation before hits, reuse of success and refusal, exceptions at both publications, constrained-work monotonicity, shallow forks, joint deepcopy/pickle, released parents and immutable arrays. Reorder, renumber, edit and clear raw cells before derivation. Reject same-input foreign captures internally. |
| User workflows | Run the prospective workflows as maintained examples once implemented. Check reverse ordinals, shift inversion, cycles, exterior cancellation, array/view agreement, unavailable masks, empty shapes and checked wide shifts. Preserve normalization conveniences, inverse projections and raw-only returns. |

If useful, give ordinary end-to-end, incremental and retained-allocation context
for one planar success, one spatial success and one refusal. Distinguish an
existing reciprocal table from fresh compute. No timing gate, archived v0.9
comparison, performance campaign or repeat qualification is required. D0 used
a different representative audit.

Keep [further forward API work](https://github.com/DeloneCommons/pyvoro2/issues/188)
and native lineage separate. Defer other sources, arbitrary gluing providers,
table-only assembly, partial complexes, subdivision repair, coordinate fitting,
primary-cell materialization, supercells, graph algorithms, inertia tensors,
exact source reconstruction, surface fitting and universal certification. The selected
scope needs no dependency, native or vendor changes.
