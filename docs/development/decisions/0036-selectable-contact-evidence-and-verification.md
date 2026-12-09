# 0036 — Selectable contact evidence and verification

- **Status:** Proposed — architecture and research direction; no new API or implementation approved
- **Date:** 2026-12-02
- **Inspected baseline:** merged G1a, [`b73c0bd`](https://github.com/DeloneCommons/pyvoro2/commit/b73c0bd122862d96e0843cba1e8f21690e207e61), [PR #175](https://github.com/DeloneCommons/pyvoro2/pull/175)
- **Related:** [ADR 0029](0029-image-qualified-geometry-and-optional-global-complex.md), [ADR 0035](0035-unified-observed-boundary-attribution.md), [functional sequencing](../plans/functional-sequencing.md#post-g1a-research-and-performance-work-proposed)
- **Authority:** ADR 0035 continues to govern implemented attribution. Acceptance of this proposal would select the boundaries below; an implementation scope must identify any replaced algorithm or public signature explicitly.

[Issue #177](https://github.com/DeloneCommons/pyvoro2/issues/177) separately
authorizes exact Python kernel acceleration of the existing full product (P2).
It preserves ADR 0035 and does not accept this proposal, select a P1 API or
authorize alternate scheduling, compiled kernels or native lineage.

## Context

G1a establishes one immutable table of observed boundary occurrences, with
independent identity, reference, reciprocity, slot-map, measure and issue
information. Its accepted implementation searches reciprocal boundaries first
and completes one-sided attribution where necessary. Boolean inverse
realization requires complete effective identities, including one-sided
identities; it does not require full boundary correspondence or a global
complex. The producer currently computes more evidence than that consumer
requires. Other consumers do need correspondence, measures or global incidence.

The recorded [G1a benchmark](https://github.com/DeloneCommons/pyvoro2/blob/b73c0bd122862d96e0843cba1e8f21690e207e61/benchmarks/README.md#g1a-acceptance-correction-successful-reciprocal-reuse)
shows material remaining cost after successful-relation reuse. That correction
reduced local elapsed time by 28–37% in four selected workloads while preserving
all row fields and coverage. It already halves duplicate successful directed
and whole-boundary evaluations. Removing the remaining whole-boundary tests
alone is therefore not a demonstrated large speedup. Current measured costs
must be refreshed before selecting an optimization.

The goals are to let callers request useful information without unnecessary
work, retain precise scientific meanings, and support later G1b and inverse
development without another attribution framework. Public confidence scores,
full source reconstruction and restoration of historical qualification
machinery are not goals.

## Proposed decision

### Information products, evidence and error policy are separate

Use the following four levels as an explanation of information products, not
as a numeric API, a scalar quality score or a mandatory execution sequence.

| Explanatory level | Product and useful consumers | Required interpretation |
| --- | --- | --- |
| **0 — Local cells** | Native local geometry and measures; forward computation and visualization | Original numerical observations. Optional attribution failure does not invalidate independently usable local data. |
| **1 — Contact identities** | Owner/image keys; contact graphs and realized-observation checks | State the image reference, how an identity was established and the coverage on which absence can be concluded. |
| **2 — Boundary correspondence** | Opposite occurrences and, when established, vertex-slot correspondence; interface comparisons and input to assembly | A mutually unique reciprocal pair and a unique slot map are distinct claims. Retain the original directed geometry and measures. |
| **3 — Observed complex** | Global vertices, edges, faces and cells with oriented translated attachments; winding and incidence consumers | Establish coherent equivalence and incidence on an explicit supported scope. Distinguish an abstract quotient from any additional metric-coordinate consistency claim; pairwise matches alone do not prove either. |

Three separate choices answer different user questions:

1. **Product:** what data are needed: local cells, contact keys, correspondence,
   measures or a global complex?
2. **Evidence requirement:** what must be established, for which rows or
   components, in which reference and under which tolerance policy?
3. **Error policy:** return partial evidence, report/warn, or raise when the
   selected requirement is not met?

Named operations on the existing structured result and shared occurrence table
are the preferred direction. A few named presets may combine common requests
once actual consumers establish useful combinations. Do not introduce a public
`verification_level=0..N`, a universal `attained_level`, or a large options
object before that need exists. Existing `strict` validation remains an error
policy under selected checks, not a request for every stronger check.

### Distinctions within contact identity

There is useful intermediate information within explanatory level 1, but it
does not form a single confidence ladder.

| Information | What it establishes | What remains open |
| --- | --- | --- |
| **Native generating identity** (research candidate) | Which owner/image generated the retained native occurrence, if correctly captured and associated | Positive observed geometry, compatibility with the chosen ideal operands, uniqueness under a tolerance, reciprocity and source completeness |
| **Candidate identity** (research candidate) | A proposed owner/image from an estimate, prior iteration or producer hint | The applicable geometric predicates and alternatives |
| **Compatible candidate** (research candidate) | That particular candidate passes the selected directed predicates | Whether another eligible owner/image also passes; incomplete search cannot establish uniqueness |
| **Established observed identity** (implemented G1a) | Unique identity established by complete one-sided search or mutually unique reciprocal evidence under ADR 0035 | Optional effective transport, unique slots, global coherence and source-semantic truth |

Native provenance can be exact about the producer while disagreeing with
geometric compatibility. Conversely, reciprocal geometry can establish an
identity without native provenance. One-sided and joint proofs are alternative
ways to establish the contact claim, not different probabilities of being
correct. Joint evidence may resolve a one-sided ambiguity.

Keep established identity as the meaning of the ordinary contact-key view.
Candidate/provenance views would require an explicit consumer request and
distinct evidence fields in the same occurrence model. They must not silently
fill fields currently reserved for established identity. Whether to expose such
a view publicly, instead of using hints privately, remains a research decision.
No numerical confidence score or probability is implied by a small residual,
a successful check or the rarity of disagreements on a sample.

Do not turn every distinction into a user switch. The first public selection
to investigate is **identity versus reciprocal correspondence**. Candidate-only
and native-provenance products should be added only if a measured use case
justifies their semantics and maintenance cost.

### Required evidence semantics

- Preserve original occurrence identity, external site IDs, self-images,
  multiple images per pair and the anchor/effective reference distinction.
  Effective transport is independent of reciprocal agreement. A native
  coefficient does not automatically bypass that transport.
- Requesting a level-1 product may still use reciprocal search internally when
  it resolves an otherwise ambiguous identity. Product selection does not
  prescribe one-sided-first execution or prohibit useful internal work.
- A reciprocal mate does not imply a unique slot map. The current matcher can
  return a mate with `slot_map=None`; current
  `require_complete(reciprocal=True)` does not require unique slots. A future
  assembler must request and check its actual additional prerequisites.
- Scope completeness explicitly: all captured observed rows, a declared subset
  or selected components. A positive key and proof that a requested key was
  not observed require different coverage. An unresolved row cannot silently
  become a negative. Complete observed accounting is not source completeness.
- Keep unrequested, inapplicable, ambiguous, resource-incomplete and witnessed
  mismatch outcomes distinguishable where they affect the requested claim.
  Preserve unrelated successful evidence. Do not infer success from an empty
  issue list when a check was not requested.
- Use exact decisions or sound filters with exact fallback for claims retaining
  G1a semantics. The exact predicate may contain a nonzero tolerance; exact
  arithmetic does not make the native output an exact source diagram.
  Changing tolerance changes the proposition and can introduce ambiguity.
- Retain exact degeneracy checks even if measure materialization is omitted.
  A native-origin coefficient for a zero-measure row is not a positive contact.
  Changing degenerate-row coverage is a separate scientific policy, not a
  performance optimization. Verified physical walls remain distinct from
  periodic seed labels and unresolved occurrences.
- Graph-key deduplication does not authorize summing or averaging measures of
  different occurrences. Consumer requirements for Boolean identity, scalar
  measure and geometric correspondence remain separate.

### Shared execution and lifetime

Keep one immutable, operation-local evidence source and shared predicates.
Candidate generation, directed validation, reciprocal correspondence, reference
transport, measure materialization and complex assembly can be separately
scheduled without becoming independent authorities or duplicate engines.
The retained evidence must identify the operand/reference and tolerance policy
needed to interpret a result; exact public field names remain open.

If an upgrade API is introduced, it should reuse sufficient immutable evidence
from the same operation. Plain compute currently need not capture that evidence;
do not make it pay for future upgrades implicitly. If evidence was not retained,
require an explicit new computation or report unavailability. Recomputed
occurrences are new observations. Mutable raw dictionaries and reused external
IDs alone are not valid cache keys.

For unchanged operands, reference and predicate policy, additional work can
resolve unknowns and add evidence; it must not silently replace an established
identity with a different one. Failure of a stronger check does not erase a
valid weaker claim. Changing tolerance or source operands is a new analysis,
not an evidence upgrade. Candidate hints may be superseded, with their origin
kept distinct from established results.

Global assembly must check equivalence and integer-transport consistency
beyond pairwise tolerance matches. Approximate proximity is not transitive.
Preserve legitimate nonzero winding along translated incidence paths; do not
require all cycles in the quotient graph to have zero translation. Existing
normalized output may retain separate coherent representations and is not
automatically a G1b complex. A coherent abstract quotient can still contain
disagreement between original lifted coordinates. Agreement with a selected
global coordinate representation and its error bound are additional metric
claims, to be selected and verified explicitly in G1b admission. Neither
abstract consistency nor local tolerance matches imply a globally injective
embedding or source completeness. ADR 0029's initial G1b scope is restricted 3D.
The G1b admission study must also assess a common 2D/3D architecture: use
shared dimension-aware element/occurrence identities, translated incidence,
orientation and evidence semantics where justified, with dimension-specific
geometry and assembly predicates. Compare the cost and scientific scope of
including planar assembly with a restricted 3D-first implementation. Avoid
freezing a 3D-only public model merely because the existing prototype is 3D.
This is a design question, not approval of 2D implementation, arbitrary
degeneracies or new domain families.

### API direction and what remains open

The current API already demonstrates the separation of an optional product
from a consumer's completeness requirement:

```python
result = pv.compute(points, domain=domain, return_contacts=True)
contacts = result.require_contacts()
keys = contacts.keys(reference="effective")
contacts.require_complete(reference="effective", reciprocal=False)
```

This example describes current behavior: the call still runs the full G1a
attribution operation. It is not a new identity-only fast path.

A possible responsibility sketch for the research is below. These names and
keywords are illustrative, unimplemented and not selected signatures:

```python
result = pv.compute(points, domain=domain, contacts="identity")
contacts = result.require_contacts()
contacts.require_complete(reference="effective")  # check already available data
matched = match_boundaries(contacts)                # derive additional evidence
complex_result = assemble_observed_complex(matched) # check stronger prerequisites
```

An explicit `contacts="reciprocal"` shortcut could request the correspondence
product at compute time. An identity request may use joint evidence privately;
it promises a requested result, not a ban on reciprocal calculations. Both
derivation calls would return new evidence/results instead of mutating the
original immutable table. A `require_*` operation should inspect availability
and requirements, without unexpectedly triggering expensive computation.

A future API should let a consumer request identity work, request or add
reciprocal/slot evidence, and assemble an observed complex in separate explicit
operations, with convenient compute-time shortcuts if useful. Keep the existing
structured result as the entry point; do not design a new top-level geometry
container solely for this work. Freeze the meaning of the requests before
their keyword names, preset vocabulary, eager/deferred syntax or storage layout.

Before implementing a selectable path, decide its default, interaction with
implicit consumers, partial-result report and migration from `return_contacts`.
Changing or replacing a pre-v0.9 keyword is possible under ADR 0035; redundant
compatibility engines are unnecessary. No new callable API is created by this
document. Source-semantic diagnostics remain an independent optional capability,
not an automatic level 4 or an inherited promise of level 3.

## Legacy evidence and acceleration choices

The protected archive contains two relevant mechanisms:

- [Planar WP6](https://github.com/DeloneCommons/pyvoro2/blob/b5e1aa6f53cd5edd94c0ae376047cb53278d2158/docs/development/decisions/0022-wp6-source-certified-planar-edge-provenance.md)
  captured the actual integer image at particle-cut sites and propagated
  occurrence-local tokens through outgoing-edge topology. Direct producer
  attribution did not require reverse plane matching.
- [Spatial WP5](https://github.com/DeloneCommons/pyvoro2/blob/b5e1aa6f53cd5edd94c0ae376047cb53278d2158/src/pyvoro2/_internal/spatial/wp5_producer.py)
  used retained owner/cutter operands and source-compatible binary64 route
  replay to identify one image class. Shifts-only use could omit independent
  ideal-cell reconstruction. This was not a stock exported per-face shift.

Those facts motivate studying compact producer metadata or hints, not importing
replay, full cut histories or old N/E/S runtime certification. Rectangular
image tracking is simpler than triclinic lazy-image lineage, additional
worklist wraps and unit-cell seed provenance. G1p-D0 should assess feasibility
and the removable share of end-to-end cost, targeting fully periodic triclinic
3D as the decisive difficult case rather than extrapolating from rectangular
or planar success. Existing NativeEvidence already supports the selected
observed-attribution contract and is sufficient to study selectable evidence
and global assembly without additional producer metadata.

Defer production native owner/image lineage to a separate future decision;
it is not a deliverable of G1p-P1/P2 or a prerequisite for G1b or inverse work.
Reconsider it only after backend-independent optimization, if representative
end-to-end measurements (including capture, conversion and required checks)
show a substantial benefit over the optimized alternative, with more than
roughly twofold speedup as a practical preference for accepting vendor-specific
complexity, not a universal timing gate. Require a coherent approach including
triclinic 3D and assess portability across the supported domain matrix.
A rectangular-only speedup is not sufficient justification for adding several
container-specific mechanisms. A future generalized oblique/triclinic backend
with arbitrary periodic-axis masks is a possible separate project, not an
approved dependency; avoid changes that unnecessarily couple contact evidence
to the present image/block implementation. Any separately approved native
prototype must check retained-occurrence association, seeds, image copies,
additional wraps and unchanged clipping behavior; report its supported scope
honestly. Additional metadata may remain optional and private in the shared
evidence model, without changing ordinary contact-key semantics.

Compare three implementation directions against the same requested claims:

1. **Schedule less work with existing predicates.** Test complete one-sided
   identity first, with reciprocal resolution for unresolved rows. A locally
   unique image constrains any possible reciprocal result to that image. A
   joint fallback must nevertheless search both endpoints and all eligible
   alternatives, including counterparts already identified elsewhere. Do not
   mark them occupied or skip uniqueness checks. Wider one-sided bounds and
   fallback costs may outweigh avoided whole-boundary work.
2. **Accelerate the demonstrated kernels.** Reuse prepared integer geometry,
   reduce allocations, use sound numerical filters or batch exact hot loops
   into C++. Preserve overflow, ambiguity and incomplete outcomes. Measure
   binding conversion and exact-arithmetic cost; changing implementation
   language alone is not a speedup argument.
3. **Assess compact native generating information (research only for now).**
   Estimate the achievable saving and feasibility in triclinic 3D; defer its
   production implementation under the criteria above. A producer hint may
   order candidates; accepting the first compatible hint does not establish
   uniqueness under G1a. Proving producer identity and proving observed
   geometric identity require separate comparisons.

The earlier [one-sided research probe](https://github.com/DeloneCommons/pyvoro2/blob/b73c0bd122862d96e0843cba1e8f21690e207e61/notes/maintainer-review/contracts/g1a-d0.md#3-bounded-experiments)
resolved 4,300 selected nonwall rows with 4,392 candidates, but used pre-final
capture/predicates and was not a production benchmark. It justifies a current
experiment, not selecting one-sided-first in advance. The existing engine is
a reference for its declared observed predicates, not an oracle of native
provenance or missing source facets. Independent analytic controls remain needed.

## Consequences, risks and alternatives

The preferred **product-specific operations with explicit evidence** extend
the existing design and keep common workflows small. A single declarative
request object could express arbitrary products/checks/error policies, but
would freeze many combinations before demonstrated demand. A numeric or
totally ordered preset ladder is simple to advertise but hides independent
references, provenance, slot uniqueness and coverage. Named presets may later
be a convenience layer over the preferred operations.

The principal rework risks and responses are:

| Risk | Decision now / evidence still needed |
| --- | --- |
| Confusing native origin with observed compatibility | Separate the claims now; defer public provenance views until a real consumer and a bounded native study justify them. |
| Identity-only work is not faster | Benchmark full consumers and difficult tails before changing execution or defaults. Retain the shared algorithm that meets the requested claim most efficiently. |
| More modes create inconsistent algorithms | One occurrence model, shared predicates and explicit target claims; no separate approximate compatibility engine. |
| A cheap path loses useful joint resolution | Require complete local or joint evidence and compare coverage, not just positive-key agreement. |
| Lazy upgrades retain too much data or use stale raw geometry | Make capture/lifetime explicit; measure memory and preserve operation-local ownership. |
| Tolerance gluing or ambiguous slots produce invalid topology | Keep G1b's separate admission and coherent-attachment checks, including winding and partial-scope rules. |
| Native changes become a large backend project | Defer producer lineage; prefer backend-independent kernels. Revisit only with substantial measured full-call benefit, a coherent triclinic 3D approach and acceptable portability/maintenance cost; separate native approval and focused regressions are required. |
| Fast inverse changes the active-set path | Schedule it separately; compare returned weights, components, active rows and final realization, not only contact timing. |

The [sequencing proposal](../plans/functional-sequencing.md#post-g1a-research-and-performance-work-proposed)
specifies the experiments and exits. G1b and I1 row-vector constraints have
priority over inverse-specific acceleration. I0 remains available for confirmed
correctness defects, and I2 still does not mathematically require G1b. This
proposal makes no new release, throughput or universal-convergence commitment.
