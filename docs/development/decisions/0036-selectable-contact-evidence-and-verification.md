# 0036 — Selectable contact evidence and verification

- **Status:** Accepted — P1 integrated through PR #180 and the lifecycle refinement through PR #187
- **Date:** 2026-12-09
- **Authority:** [Issue #179](https://github.com/DeloneCommons/pyvoro2/issues/179), [PR #180](https://github.com/DeloneCommons/pyvoro2/pull/180) and maintainer authorization to record acceptance
- **Base:** accepted P2, `27d4b7a01d092d2a8c47b534ff1a16c826a553cd`
- **Related:** [ADR 0029](0029-image-qualified-geometry-and-optional-global-complex.md), [ADR 0035](0035-unified-observed-boundary-attribution.md), [sequencing](../plans/functional-sequencing.md)

## Context and scope

Accepted G1a defines established observed identity through complete one-sided
or mutually unique joint evidence. Accepted P2 accelerates its exact Python
kernels without changing that contract. Consumers need different subsets of
identity, correspondence and directed scalar measures. Producing them all for
every consumer imposes avoidable work.

The G1p-D0 report/archive supported the bounded P1 scope in issue #179.
Independent final acceptance covered `9a111307e04e15399e4da3d7148a2ec1411a0d3a`.
Final PR HEAD `e23526326db4ad28e62aa54aec2ec4e3e5248c72` added only the subsequent
minor container-compatibility correction and focused tests. PR #180 integrated
P1 as squash commit `5b34f8f0cb53c8caf22cffaee7492de3ef26a3dc`; the maintainer
authorizes recording that acceptance. These revisions are distinct from the
revisions used for earlier measurements. No release scope or milestone is
activated. This contract supersedes the former proposed P1 vocabulary and
unconditional full-product request, while preserving ADR 0035's scientific
identity and tolerance semantics.

## Lifecycle/projection supersession — 2026-12-10

[Issue #186](https://github.com/DeloneCommons/pyvoro2/issues/186) defined the
Python-only lifecycle correction before G1b. It supersedes the publication,
structured projection and normalization-selection portions below. The P1/P3
scientific contracts and historical acceptance and evidence pins remain unchanged.

- `TessellationResult.derive_contacts` publishes and returns the cumulative
  immutable table. Validate before satisfied hits; partial attempts are retained
  without retry. Table derivation stays detached and can outlive the result.
  `has_contact_evidence` exposes capture presence without work.
- Keep the frozen/slotted identity-based result. Stage the candidate and shallow
  replacements of attached planar normalized wrappers before publishing. Reuse
  cells/coordinates/mapping aliases. Exceptions preserve previous selections;
  earlier wrappers and tables remain unchanged. No dictionary rewrite or native
  replay. Callers serialize updates; shallow copies fork publication and share
  raw geometry and immutable capture/products. Joint deepcopy/pickle preserves
  association without revalidating edited raw data. Constructor tables require
  identical existing capture, including empty results.
- Bind raw occurrences once after external-ID/reporting transforms. Captured
  structured boundaries retain `native_label`, public `occurrence`, local geometry
  and private original membership; omit derived adjacency/attribution fields and
  per-cell table selections. Consumers use the result or an explicit same-capture
  table with extracted lists. Keep association/domain/consumed-geometry checks.
- Only raw-only compute with implicit diagnostics and inverse returned cells
  receive a fixed projection, joined by original occurrence. Preserve external
  neighbor plus anchor shift, verified walls and actual projection detachment.
  Inverse matching still requires complete effective coverage; omitted cells
  skip projection. Plain no-capture geometry retains its low-level labels.
- Normalized wrappers retain a private keyword-only, non-comparing selection.
  Prefer explicit selection, then wrapper selection, then fixed projections.
  In-place normalization never leaks selection into bare lists. Keep existing
  algorithms, mappings, tolerances and optional reciprocal validation findings.
- Eager/deferred and ordinary staged equivalence compare public content and
  supported consumers for equal effective product unions. Preserve the accepted
  constrained-work exception: earlier finite identity proofs can survive a
  stronger exhausted reciprocal attempt even when direct reciprocal establishes
  none. Preserve actual search work; no mandatory prepass, allowance or schedule
  change. Measures-only additions do no identity search.

Migration and executable examples are in the
[contact guide](../../guide/periodic-contacts.md).

### Lifecycle acceptance and integration (2026-12-11)

The maintainer accepted the lifecycle work and integrated
[PR #187](https://github.com/DeloneCommons/pyvoro2/pull/187) into `dev` as
[squash `7c7ded8638e9d09a9e0dff5091d8e8c121537d26`](https://github.com/DeloneCommons/pyvoro2/commit/7c7ded8638e9d09a9e0dff5091d8e8c121537d26).
The technical work is complete. Issue #186 remains open on GitHub.

1. The initial independent audit covered `f313ccfd4a5c8a21672cb85150cd1b9b3a8df5ce`.
2. The final independent closure review of corrected HEAD
   `a5f3f7615d1d9b5f4c6aea8f1b7319d3456f2c3d` returned **Ready for acceptance**.
   It closed I1, M1, M3, M4, O1 and the original M2 counterexample.
3. Final HEAD `c5693d6d8e378ed11c57632c2e13a9fd7584cbc2` corrected the remaining
   non-gating M2 inconsistency in both dimensions. Vertex and direct topology
   normalization reject an unassociated empty raw list paired with a nonempty
   table. A result or wrapper can still establish association when its raw
   list is empty. ChatGPT reviewed this narrow change and the maintainer
   accepted it. The independent Pro review ended at the preceding HEAD.
   [CI run 48690109882](https://github.com/DeloneCommons/pyvoro2/actions/runs/48690109882)
   passed all six required jobs on the final HEAD.

This acceptance covers the result lifecycle and existing consumers. G1b,
native lineage and further forward API changes require separate implementation
approval. No new performance campaign or release scope follows.

## Selected P1 public contract (historical publication rule)

Both dimensions use keyword-only `contacts=None` and `boundary_measures=False`
on `compute`, retaining `contact_tol=None` and every unrelated default/flag.
Strictly validate the named choices and booleans. The former development
`return_contacts` is removed directly; its full replacement is
`contacts="reciprocal", boundary_measures=True`. No compatibility engine/alias.

| Request without implicit consumers | Meaning |
| --- | --- |
| None, no measures | Plain local computation, without optional capture. |
| `"retain"` | Immutable native evidence and original validated tolerance; no materialized attribution table or predicate preparation/search/scalars. |
| `"identity"` | Established anchor/effective owner-image identities and physical walls, including partial coverage/reasons. |
| `"reciprocal"` | Identity plus attempted mutual whole-boundary correspondence and unique slot maps where available. |
| Measures alone | Directed observed area/length without owner preparation, wall inference, candidate/mate search or reference transport. |

Explicit non-None contacts or measures require structured output. Implicit
consumers preserve legacy raw `output="cells"` shapes. Raw geometry flags control
raw output, not private capture. A tolerance override alone requests no capture.
Actual products are the union of explicit and genuine implicit requirements.

`TessellationResult.derive_contacts(product=None, *, measures=False)` and
`BoundaryAttribution.derive_contacts(product=None, *, measures=False)` return
`BoundaryAttribution`. Product is None, identity or reciprocal; None adds no
identity request, so measures alone is independent. Adding nothing is invalid.
The read-only `products` frozenset contains identity, reciprocal and/or measures;
reciprocal implies identity. An upgrade adds products and returns a new immutable
table; a satisfied request may return self. `require_contacts` only checks table
availability and fails on pure retain. `has_contacts` includes measures-only
and says nothing about completeness. `has_periodic_shifts` still requires
complete periodic anchor identities.

`keys(*, reference, reciprocal=False)` retains explicit anchor/effective
selection. `incomplete`, `is_complete`, `require_complete` add `slots=False`,
which implies reciprocity. Required products must have been requested: the first
and third checks and keys raise otherwise; `is_complete` returns False. An empty
table is complete only for an actually requested product. Verified walls are
exempt from reciprocal/slot requirements; a unique mate need not have unique
slots. Availability and coverage checks never initiate geometric computation.

## Same-operation lifetime and monotone evidence (P1 baseline)

A private immutable capture handle owns the existing `NativeEvidence` and the
validated tolerance once per operation. Results, derivatives and captured raw
records share that handle; no global provenance registry or raw-cell snapshot
is retained. Upgrades never rerun Voro++, preparation or insertion. They do not
read mutable dictionaries, change earlier tables, or backfill raw annotations.
A plain result without evidence raises. A different source or tolerance requires
a new computation/analysis; derive exposes no tolerance argument.

A stronger failure preserves established identity/reference/wall fields. An
apparent conflicting established identity raises an invariant violation rather
than replacing the weaker proof. Python predicates may repeat on upgrade;
already requested measures are reused. No generalized persistent proof cache.
Copy/deepcopy and same-version pickle preserve shared ownership relationships.

Each captured raw boundary retains its original occurrence ID. A consumer checks
the identical immutable capture, original membership, owner/domain, consistency
of the original projected annotations, and the geometry it actually consumes.
It then selects the requested derivative's row by original occurrence, never by
current list ordinal. Harmless reorder and raw subsets remain supported; foreign
same-ID captures, edited projections and stale consumed geometry refuse. Removing
an existing attribution explicitly detaches that raw record for local properties;
it cannot subsequently inherit identity from a supplied derivative. Retain-only
records remain associated without presenting native labels as established images.

Normalization's optional `contacts=` selects a same-capture derivative. Its output
cell views remember that selection, leaving original projection annotations intact.
Explicit annotation helpers retain their documented mutation behavior.

## Shared execution and exact decisions

Keep P2's exact kernels, native label/wall eligibility, directed validity,
reference transport, per-phase protection and original observation rows.
Full reciprocal+measures preserves every old row field and actual search count.
Identity without measures still rejects exactly invalid/zero geometry. The
shared integer squared measure determines exact zero without binary64 scalar
rounding. Positive unrepresentable measures are distinct from zero. With measures
unrequested, None means unrequested; when requested it means unavailable and
retains the established reason. Directed scalar values are never averaged.

Finite identity uses the sole possible image c=0. Each eligible owner costs one
logical probe; the complete directed predicate, physical-wall checks, zero-self
exclusion and exact reference rules still apply. No opposite boundary, lattice
bound or prefix search is required. Exhaustion remains incomplete, not absence.
These cheaper proof counts differ intentionally from P2's full schedule.

Periodic identity retains the optimized reciprocal-first schedule and complete
one-sided fallback. Joint evidence may be required to resolve locally ambiguous
power roots. Every endpoint still searches its complete alternatives, including
counterparts used elsewhere. Public reciprocal/slot fields are omitted when
unrequested; actual search exhaustion and unresolved identity reasons remain.
There is no periodic speed target, separate identity-quick mode, unchecked native
label shortcut or competing attribution engine.

## Consumer requirements

| Consumer | Required product and coverage |
| --- | --- |
| Ordinary local cells, cell area/volume, visualization | None. |
| Image-qualified graph | Identity in an explicit reference; complete observed coverage for negative/count claims. |
| Local properties | Captured local geometry/scalar; identity only for adjacent-site/connector fields. Compute unrequested scalars from the exact local kernel, not rounded world coordinates. |
| Compute diagnostics | Identity+reciprocal, without boundary measures; existing meaning/severity preserved. Standalone unavailable checks report unavailability without deriving. |
| Normalization | No identity for finite vertices; reliable consumed anchor/wall classification for periodic vertices/topology. Optional shared checks require actual reciprocal evidence. |
| Inverse realization | Complete effective identity accounting before every Boolean absence/other-image/unaccounted conclusion. Scalars only when consumed; diagnostics may promote reciprocity. |

Inverse scalar uniqueness refusal, forward-preferred reverse fallback, active-set
choices, error policies and return semantics remain. Internal no-cells realization
suppresses unused raw geometry. Failure of a stronger check does not erase usable
one-sided identity or exact anchor identity when effective transport is unavailable.
Complete observed accounting is never source-diagram completeness.

## Evidence, boundaries and deferred opportunities

[The P1 implementation report](https://github.com/DeloneCommons/pyvoro2/blob/7f7e1b3c3c4dcf89189f7885bfbe2219ff3a691b/benchmarks/g1p-p1.md)
records exact revisions/native provenance, analytic and per-occurrence differential
checks, consumer integration, avoided-call instrumentation, paired quiet samples,
retained/peak Python allocation, lifetime and limits. The
[closure report](https://github.com/DeloneCommons/pyvoro2/blob/9a111307e04e15399e4da3d7148a2ec1411a0d3a/benchmarks/g1p-p1-closure.md)
and PR #180 distinguish independent acceptance, the final compatibility delta
and required CI. Historical P1/P2 measurements remain attributable to their
recorded revisions, not the later closure or integration commits.

P1 selected no new runtime dependency, compiled/native/vendor change, producer lineage,
approximate identity, tolerance relaxation, global complex or inverse solver
redesign. Subsequent G1p-D1 research is complete; its
[published report and evidence](https://github.com/DeloneCommons/pyvoro2/issues/181#issuecomment-7554193578)
support only the narrow operation-local exact preparation/reuse package selected
in [#181](https://github.com/DeloneCommons/pyvoro2/issues/181). The
[P3 implementation evidence](https://github.com/DeloneCommons/pyvoro2/blob/9fd17c197532b7958b9681f744a0dbe8b61c90c0/benchmarks/g1p-p3.md)
and [published independent acceptance](https://github.com/DeloneCommons/pyvoro2/pull/184#issuecomment-7562745932)
are distinct from D1's historical measurements. P3 was independently accepted at
`9fd17c197532b7958b9681f744a0dbe8b61c90c0`, tree
`fa7bd6b6d03ae514bf65642c07051d0bf59125e3`, and integrated through PR #184 as
`3cfbb945879427945c24edaa2a53fa69f579abff`. The audit found no Blocking, Important
or Minor production findings and confirmed exact scientific equivalence,
unchanged scheduling/logical resource accounting, meaningful acceleration and
reduced peak Python allocation. Issue #181 is closed; the selected shared-contact
performance campaign is complete. Further local search scheduling, compiled
filters/engines and generalized persistent caches remain deferred or unjustified;
no further optimization package is selected.

NL-D0 is also completed research, with its
[report and evidence](https://github.com/DeloneCommons/pyvoro2/issues/182#issuecomment-7554215503)
preserved under [proposal #182](https://github.com/DeloneCommons/pyvoro2/issues/182).
Native owner/image lineage is a distinct producer-provenance claim, not a
lower-precision established identity. Keep backend-independent attribution and
geometric verification separate. Neither native implementation, a vendor patchset
nor a public API is selected. Following completed G1b-D0 admission research, the
maintainer prefers considering separately scoped native-lineage implementation
after G1b and before realization-heavy inverse development. Concrete I0
correctness and algebraic I1 work remain technically independent; no inverse
track or G1b acquires a mandatory native-lineage dependency. Production scope,
API, supported producer families and native safety still require separate
approval. A new native-lineage ADR is unnecessary at this point.

G1b-D0 establishes that the current immutable evidence suffices for
established-reciprocal assembly without an evidence extension or additional native computation.
The [admission disposition](../plans/functional-sequencing.md#g1b-d0-completed-admission-research-and-selected-direction)
and ADR 0029's dated addition select a common initial established-input 2D/3D
architecture with a clean future native-provider boundary. Mutual pairs and
unique slots still require additional local admission and global consistency
checks. Reciprocal attachment relations are mathematical prerequisites; this
ADR's public reciprocal product is only one possible provider. Abstract incidence,
metric agreement, injective embedding and source completeness remain distinct.
The [selected G1b contract](../g1b-observed-complex.md#one-path-with-two-publication-points)
uses this lifecycle to publish reciprocal contacts before publishing a
separate complex attempt. A structural refusal preserves the contacts.
The contact table gains no assembly method or implicit measure request.
Implementation requires separate approval.
