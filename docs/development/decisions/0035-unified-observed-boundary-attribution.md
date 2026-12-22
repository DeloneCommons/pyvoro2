# 0035 — Unified observed boundary attribution

- **Status:** Accepted — both implementation packages independently accepted and integrated (PRs #174/#175)
- **Date:** 2026-11-29
- **Investigated revision:** [0c67d025](https://github.com/DeloneCommons/pyvoro2/commit/0c67d025a2bf4492a9bfdb4268306517a1579371)
- **Scope:** G1a-D0 closure; necessary F1-C2/C3/C4; bounded ordinary insertion correction; attribution migration and pre-v0.9.0 API policy
- **Research:** [G1a-D0 evidence and derivations](https://github.com/DeloneCommons/pyvoro2/blob/dev/notes/maintainer-review/contracts/g1a-d0.md)
- **Related:** [ADR 0029](0029-image-qualified-geometry-and-optional-global-complex.md), [ADRs 0030–0034](index.md), [ADR 0028](0028-upstream-voro-vendor-policy.md), [functional sequencing](../plans/functional-sequencing.md), [API lifecycle](../api-lifecycle.md)

Implementation closure: PR #175 was accepted at `9029ac86` (tree `076cbdde`)
and merged into `dev` as `b73c0bd`. The text below records the accepted G1a
contract. [ADR 0036](0036-selectable-contact-evidence-and-verification.md)
records the selectable P1 contract from issue #179, independently accepted and
integrated through PR #180. Its product/lifetime API supersedes the former full
request; this record continues to govern established identity and predicates.

## Context

The initial G1a-D0 study selected reciprocal whole-boundary agreement.
The focused reassessment established a complete one-sided candidate region
using the same integer enumerator. The maintainer selects a single optional
operation, retaining useful identity even without reciprocal geometry.
The linked research note records proofs, experiments and limits. Baseline
experiments also established dropped insertion in ordinary rectangular
compute, locate and ghost routes; subsequent upstream source inspection
found a narrow correction. The maintainer requires addressing the known
cause in addition to checking insertion presence.

## Decision

### Product and scope

Implement one shared attribution capability across 3D Box, all eight
OrthorhombicCell masks, fully periodic PeriodicCell (both admitted source
handedness signs), planar Box and all four RectangularCell masks, in
standard and weight-first/radius-first power compute. Existing numerical
admission remains. Plain local cells remain independently useful, without
extra boundary capture or matching unless an explicit or derived consumer
needs it. Ordinary insertion correctness is mandatory regardless.

An occurrence is a boundary of one captured cell, identified within the
operation by (external owner ID, original boundary ordinal). Preserve its
original directed geometry, native label, measure and evidence.

- **Reciprocal identity:** exactly one eligible opposite occurrence/image
  satisfies both directed predicates and reversed whole-boundary agreement;
  the mate has the same unique reverse relation. Both alternative searches
  must be complete. Joint evidence may resolve local ambiguity.
- **One-sided identity:** exactly one eligible owner/image satisfies the
  directed predicate after complete local search. No verified reciprocal
  pointer is implied.

Search reciprocally first, then perform complete one-sided attribution
for remaining eligible occurrences. No nearest-image or greedy winner.
Fallback never overrides a reciprocal assignment, prunes local candidates
because a mate is occupied, or invents reciprocal pointers. Distinct
occurrences with equal keys remain distinct; flag duplicate/conflicting
evidence where appropriate. Canonical graph keys deduplicate the identity
(lexicographic minimum of (i,j,s) and (j,i,-s)), not geometry or measures.
Retain multiple images of one owner pair and nonzero self-images; reject
zero connector and (i,i,0) as positive intercell contacts. Verified physical
walls are separate from neighbors.

### Shared predicates and complete search

Use the actual native lattice L, genuine stored anchors a and owner-local
offsets u. Power operands rho are exact squares of represented stored radii
(zero for standard), not original weights or a replay of floating cutters.
For D=a_j-a_i+cL != 0 and Delta=rho_i-rho_j require every boundary vertex to
satisfy

    |2D·u - ||D||² - Delta| <= 2||D|| tau_i.

Require full affine rank of owner vertices, proper owner-side support
within tau_i, and an exact strictly negative residual at some owner vertex
(a strict interior witness exists). The generator need not lie inside its
cell. Fix outward orientation from native order: reverse the inward 3D
cycle, or use the right normal of the 2D ordered segment. Preserve F1-A
reporting parity.

Projection onto the candidate bisector is a validity witness only. Require
distinct projected positions, nonzero edges, positive projected dimension
and signed measure. In 3D every oriented edge supports every vertex (the
nonnegative D-normal triple-product criterion); admit correctly ordered
redundant collinear vertices, not backtracking, repetition, stars or
self-intersection. In 2D require nonzero projected segment and proper
outward orientation. Walls require verified inactive-axis plane, positive
geometry and side/orientation support. Active-axis negative seeds are not
walls. Use source-justified eligible owners only: known ordinary native
labels, active-axis rectangular self seeds, and the fully periodic seed-zero
alternative between owner zero and current-owner self where applicable.
Unknown labels are unresolved, not a global owner-repair search.

Reciprocal candidates use the intersection of coordinate-minimum and
-maximum displacement intervals (width <= 2 tau_ij per axis). For one-sided
candidates use the finite face-mean power ball: with q the exact mean of the
owner-local vertices, every compatible D obeys

    ||D-q|| <= tau_i + sqrt((||q||+tau_i)^2-Delta).

A certified negative radicand excludes that eligible owner. Enclose the ball
in a sound outward Cartesian box. Both searches use one private exact
diagonal/triangular integer enumerator; inactive coefficients are zero.
See the linked research note for derivations. Bounds are necessary, never
sufficient. Validate every candidate by the directed predicates and, for
reciprocity, whole reversed cyclic slot agreement or swapped endpoints
within Euclidean tolerance. Count alternatives at both endpoints; a cache
hit cannot waive completeness. Use exact signs and exact/outward-bounded
arithmetic for discrete decisions, squared distance tests and bounds.
No stencil, nearest winner, guessed normal or automatic repair. Unequal
subdivisions may prevent reciprocity without preventing local identity.

### Tolerances, measures and cost

Default tau_i=1e-10 S_i, where S_i is the deterministic outward enclosure
of the owner-local bounding-box diagonal specified in the research note.
The absolute term is zero. Directed support and wall tests use their own
owner threshold; reciprocal whole geometry uses tau_ij=max(tau_i,tau_j).
Expose one optional finite nonnegative absolute distance override
(proposed contact_tol); None selects the default, zero exact compatibility.
Explicit scalar replaces the relative policy. No public options object,
angular cutoff, stencil or budget. The default is engineering policy, not
a native producer-error theorem.

Reuse existing area/length semantics (vector-area magnitude in 3D,
segment length in 2D), safely from local operands. Keep both directed
measures and geometry, with no second public area definition or automatic
averaging, snapping, union, cleanup or reconstruction. Do not remove small
positive faces by measure. A nonplanar vector-area measure does not define
a unique physical surface area. Unrepresentable positive measure is
unavailable, not fabricated zero.

Use a private per-occurrence, per-phase bound on candidate-pair/owner
probes and integer-prefix extensions (initial allowance 100,000, tunable).
Share it across alternatives including direct nonperiodic tests, with
separate fallback allowance. Do not impose an operation-wide cap on
routine vertex comparisons or a new runtime qualification framework.
Exhaustion is incomplete evidence, not absence or uniqueness. Preserve
unrelated completed results and concise issue details, not full histories.

### Both references and partial results

Reuse F1-A and ADR 0033. For submitted v, stored a, nominal preparation K,
require exact allowed-integer membership

    (v_j-v_i)-(a_j-a_i) = hL;  s = c-K_j+K_i-h.

Expose both anchor coefficient c and effective/source-indexed coefficient
s, in the original user-basis coefficient convention. The latter identifies
the symbolic numerical family E_i=v_i+K_iL; it is not exact source/native
equivalence. The actual connector a_j-a_i+cL and source connector
p_j-p_i+sA may differ numerically. Use wide integers for intermediate
and contact tuples; check fixed-width exports. Keep exact reversal,
inactive zero coefficients and self-image semantics. If effective transport
fails, retain anchor identity and verified reciprocal evidence, never
silently substitute a different reference. The second reference enables
whole-molecule indexing without requiring atoms inside the primary cell.

Attach one optional immutable attribution table to the existing structured
compute result. Expose cell-oriented boundary views and deduplicated graph
keys with explicit reference and optional reciprocal-only selection. Use
owned local vertex pools and indices; raw cell mutation cannot change the
evidence. Retain the original label separately. Neighbor ID and anchor
shift are available together only for established identity. Effective shift,
reciprocal mate, wall and issue information are independently available as
appropriate. No confidence score or redundant status hierarchy. Distinguish
missing eligible counterpart, incompatible observed counterpart, ambiguity
and incomplete search.

Partial attribution is normal. Explicit strict completeness checks select
anchor/effective identity coverage and optionally reciprocity. Invalid or
exactly degenerate observed boundary rows block strict coverage; verified
walls count as classified. Inserted native-empty sites without boundaries
do not by themselves block observed coverage. Missing key in partial
coverage is unknown; in complete coverage it means not observed in the
numerical result, not proved absent from source. Preserve unrelated
successful evidence. The original G1a design left open partial G1b using
verified pairs with unique slot maps and independent coherent periodic
equivalence cycles. Reciprocity alone does not establish those stronger
conditions. See the [subsequent G1b decision](#g1b-scope-clarification-2026-12-13).

Illustrative API (concise names/layout may be refined):

~~~python
result = pv.compute(points, domain=domain, return_contacts=True)
attribution = result.require_contacts()
for boundary in attribution.for_cell(atom_id):
    print(boundary.adjacent_cell, boundary.anchor_shift,
          boundary.effective_shift, boundary.reciprocal)
keys = attribution.keys(reference="effective")
attribution.require_complete(reference="effective", reciprocal=False)
~~~

Request attribution on structured output, not a new raw tuple return shape.
Raw geometry flags control raw output; private capture may obtain needed
geometry regardless. Any useful raw annotation is a projection of this
table, not a second authority. If retained, adjacent_shift means anchor
reference only. Unknown identity is explicit, never zero guess; partial
fields cannot advertise complete shift availability.

### Migration and pre-v0.9.0 API policy

Reasoned, issue-scoped API changes on the unpublished v0.9 development
line are permitted without mandatory legacy transition layers. This
temporarily supersedes the transition-path presumption of
[ADR 0003](0003-compatibility-first-evolution.md). Preserve existing
behavior when no material correctness, usability or architectural reason
warrants change. Document the reason, actual changed semantics, migration
where available, tests, examples and release notes. Do not retain aliases,
no-op keywords, dual engines or fallback paths solely for compatibility.
From publication of v0.9.0 onward use the normal compatibility and
deprecation policy. This is not a waiver of input/native safety, scientific
evidence or scoped approval.

Replace old face/edge-shift attribution with the common mechanism. Remove
obsolete fixed-search, validation-bypass and repair controls rather than
keep parseable no-ops; use the single new tolerance policy. Prefer a single
attribution request rather than separately maintained shift modes. Useful
raw access may remain as a projection, without preserving signatures or
all-or-fail legacy behavior solely for compatibility. No legacy heuristic
or separate compatibility engine remains at completion.

Remove planar ghost edge-shift attribution and its shift/search/validation/
repair/tolerance options in the same migration. Ordinary ghost geometry and
measures remain supported. An augmented ordinary compute with one appended
query at a time, fresh legal ID and appropriate power operand is the interim
route to attributed query cells (not promised bitwise equivalent to ghost
output). R-G02a is a separately scoped future 2D/3D identity capability,
not a G1a prerequisite.

Migrate implicit planar diagnostics, normalization, boundary properties and
realization in package 2. Diagnostics retain diagnose/warn/raise policy.
Normalization needs the reliable anchor identities it consumes; merging
occurrences requires correspondence or independent normalized-polygon
agreement, not equal keys alone. Property helpers must not substitute an
unshifted neighbor for unavailable image geometry or use generator-to-face
direction as outward power evidence. Existing Boolean realization requires
complete effective identity coverage, not mandatory reciprocity; a one-sided
positive counts. Unknown unrequested identities prevent false negatives.
Ambiguous same-direction scalar measures refuse instead of last-write-wins
or summing pieces. I0/I1 remain independent; I2 needs trustworthy G1a, not G1b.

### Ordinary insertion correctness and optional capture

Check actual primary population before any cell computation or owner search:
N after persistent puts; N+1 after persistent and sentinel puts for each
independent nonempty ghost query. Existing unique-ID and one-primary-per-put
preconditions make this sufficient for insertion presence, not coordinate
preservation or pair separation. Count primary records only, not lazy image
copies. A mismatch raises an explicit operation error (RuntimeError
baseline), never an empty power cell or not-found owner. Empty-query locate
still checks insertion; empty ghost batches create no container and remain
a no-op after existing preflight. Preserve genuine hidden/dominated cells,
output-ID validation and F2 pre-put safety.

Under ADR 0028, **correct the reproduced rectangular inactive-axis upper-block
rounding defect**, not only detect it. The selected candidate is the minimal
equivalent backport of the upstream dev upper-index correction identified at
61099f682c6672a275b6be7de5923f2a1a7bf05e. Reproduce the original case on vendored
and pinned upstream code and independently validate the narrow correction in
both dimensions/modes. Assign a strictly contained coordinate whose rounded
index reaches the excluded upper block to the last valid block, without
moving the coordinate. Preserve the public half-open bounds and existing
safety. Do not adopt upstream's broader closed-wall convention or unrelated
changes. If the proposed correction fails the oracle or reveals a wider
defect, resolve the scoped issue rather than silently ship refusal as the
selected fix. Retain population checking after correction. No general
upstream migration, blanket active-axis remap ban or speculative new guard.

Extend the existing same-operation reference capture and shared forward
workers with actual inserted IDs, genuine stored anchors/radii,
independent native-cell disposition, direct native-local vertex pools,
original cycles/endpoints/labels/ordinals and preparation/frame/source
association. Read actual inserted records independently of compute_cell
success, before synthetic empties and external-ID reporting. No subtraction
of rounded global positions to reconstruct offsets. Use existing native
local-vertex overloads. Malformed capture fails the operation; invalid
observed geometry is a local issue. No full insertion history, live native
container, repeated tessellation, global registry or wholesale snapshot.

## Implementation and review

| Unit | Disposition |
| --- | --- |
| B1 | Deferred as prerequisite; reopen reduction/pruning for demonstrated useful workload costs. |
| C1 | Independent nearest-image tie policy, not a contact selector. |
| C2 | Mandatory presence, narrow insertion correction and actual operands/disposition capture; not all historical hazards. |
| C3 | With C2: owned immutable operation-local geometry and occurrences. |
| C4 | Within G1a: private complete Cartesian-box integer search, common predicates and explicit incomplete outcomes. |

Two implementation packages:

1. Native evidence and ordinary insertion correctness (including the narrow
   upstream backport and focused verification). Native review before the
   contact engine.
2. Common attribution, public access and all consumer migration. Integrated
   independent acceptance across the entire matrix, including G0 negative
   controls, completes G1a. No feature split by dimension or mandatory G1b.

The linked research record supplies design and acceptance material. Both
packages have since landed through PRs #174/#175; that scoped acceptance does
not select v0.9.0 release scope.

## Alternatives and consequences

Reciprocal-only acceptance loses useful one-sided identities. Separate
heuristic/verified modes, retained legacy engines and speculative
certification add maintenance without sufficient benefit. Direct normal
recovery is not a complete or well-conditioned search; a general reducer
is not justified by measured ordinary workloads. Full source
reconstruction, repairs, global qualification and full ghost attribution
remain outside G1a. Population checking alone detects rather than corrects
the confirmed insertion defect; the narrow upstream correction is selected
as well.

Exact predicates cannot recover preparation loss, omitted facets, native
cutter error or original-weight equivalence. Successful observed
accounting is not mathematical source completeness, physical bonding or
globally consistent incidence. The defaults and private search allowances
have bounded research support and were accepted within the G1a scope.

## Structured/raw separation refinement — 2026-12-10

The accepted issue #186 lifecycle correction is recorded in
[ADR 0036's dated supersession](0036-selectable-contact-evidence-and-verification.md#lifecycleprojection-supersession-2026-12-10).
It makes the progressively enriched result and immutable scientific products
primary, with raw occurrence joins and only two terminal compatibility
projections. This refines API publication/selection under the pre-v0.9 policy;
it leaves established identity, predicates, tolerances, resource accounting,
native safety and previous acceptance evidence unchanged.
[PR #187 completed the lifecycle work](0036-selectable-contact-evidence-and-verification.md#lifecycle-acceptance-and-integration-2026-12-11).

## G1b scope clarification (2026-12-13)

The [selected G1b contract](../g1b-observed-complex.md) requires whole-complex
refusal on structural failure. G1a still retains partial attribution. In
particular, duplicate directed observations remain distinct here even when
they prevent assembly. The future spatial face's
[`observed_area` and related descriptors](../g1b-observed-complex.md#properties-of-the-original-observations)
summarize original observations on demand. Each directed contact row stays
intact. Reading a face summary leaves measure publication and the unrequested
and unavailable meanings of `ContactBoundary.measure` unchanged.

**Subsequent change under [#205](https://github.com/DeloneCommons/pyvoro2/issues/205).**
The [shared ring descriptors](../g1b-observed-complex.md#lifted-graph-geometry)
replace the provisional face summaries above. Each original side remains
available through `f.observations`. Contact selection and attribution are unchanged.
