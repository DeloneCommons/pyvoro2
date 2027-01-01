# Functional research and implementation sequencing

- **Status:** Draft — G0/P0 research is complete. F1-A, bounded F2-A1/A2, both
  G1a packages, G1p-P2/P1/P3 and the result lifecycle are accepted and integrated.
  The selected shared-contact performance campaign is complete and #181 is closed.
  [G1b's production contract](../g1b-observed-complex.md) is selected after
  G1b-D0. [Issue #190](https://github.com/DeloneCommons/pyvoro2/issues/190)
  authorizes the implementation, now awaiting independent acceptance.
  Prefer separately scoped native lineage after G1b and before realization-heavy
  inverse development; [#182](https://github.com/DeloneCommons/pyvoro2/issues/182)
  remains open. No release scope is selected.
- **Plan revision:** 0.12 (lifecycle closure, G1b contract and deferred forward API)
- **Target release:** Not fixed; candidate work for the v0.8-based v0.9
  development line and, when justified, later releases
- **Base release:** published v0.8.0; historical v0.9 attempt is evidence only
- **Integration branch:** `dev`
- **Planning agreement:** 2026-11-19
- **GitHub milestone:** none; create only after selecting actual release outcomes

## Intended outcome

Build a bounded, coherent periodic foundation before production image-qualified
contacts. The post-G0 refinement in
[#151](https://github.com/DeloneCommons/pyvoro2/issues/151) prioritizes, in order,
scientific/mathematical correctness, long-term architectural reliability and
avoiding rework, implementation and verification cost, then earliest G1a
delivery. Independently useful forward/query work and algebraic inverse work
remain technically independent. G1a/P2/P1/P3 are accepted and integrated;
the selected shared-contact performance campaign has ended. Completed G1b-D0
admission research supports **established-input G1b first, with a common initial
2D/3D architecture and a clean future native-provider boundary**. The selected
contract builds on the accepted lifecycle in PR #187. Prefer
considering native-lineage implementation after G1b and before realization-heavy
inverse development through a separate scope. Concrete I0 correctness repairs
and algebraic I1 work remain independent. Vectorized graph-constraint work
remains ahead of inverse-specific acceleration; no new contact-performance
package is selected. Historical v0.9 qualification machinery remains outside
the plan.

Preserve experimental scope and apply the bounded pre-v0.9.0 API policy in
[ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md). No
intermediate release is planned before the future v0.9 line; no v0.9 scope,
deadline or milestone is selected.

This plan establishes **research order and dependency gates**, not an approved
implementation, feature list, release timeline, public contract or permission
to rewrite numerical/native code. Prefer the smallest useful scientific
contract and shared implementation. Extreme counterexamples can test a general
algorithm without making every finite input executable; judge added complexity
and runtime cost against demonstrated failures and representative workloads.
The G0 architecture direction is selected in
[ADR 0029](../decisions/0029-image-qualified-geometry-and-optional-global-complex.md);
[ADR 0027](../decisions/0027-v0.9-reboot-from-v0.8.md)
continues to govern the reboot, and the
[review register](https://github.com/DeloneCommons/pyvoro2/blob/dev/notes/maintainer-review/review-register.md)
remains the source of per-capability decisions.

## Baseline and architectural constraints

The current library provides local 2D/3D Voronoi/power cells, periodic
image-labelled contacts when requested, normalized result helpers and stable
fixed-observation separator fitting. The preserved historical v0.9 work has
useful tests and counterexamples but is **not** automatically adopted.

Keep three geometric responsibilities separate:

1. **Local cells:** usable forward geometry and measures regardless of whether
   optional adjacency/globalization succeeds.
2. **Image-qualified realized contacts:** neighbor identity, periodic image
   shift and face/edge evidence, including self-images and multiple images per
   pair.
3. **Global periodic complex:** vertex/edge/face correspondence, incidence and
   winding across cell and lattice images.

The **separator-observation graph** is not the realized-contact graph. A fitted
pairwise separator equation need not correspond to an actual boundary.
A realized-contact checker need not require the entire global complex.

The historical N/E/S certificates, native-operation replay and blanket
native-artifact qualification are not adopted as mandatory runtime machinery.
This does **not** assert that the current Voro++ face list is complete or that
a future global-complex algorithm has an unconditional correctness guarantee.

## Sequenced tracks and dependencies

| Track | Priority and purpose | Dependency / decision gate |
|---|---|---|
| **G0 — geometry architecture research** (R-O01, P-01a) | **Completed research; direction accepted in ADR 0029.** Independent incidence-first and source-semantic prototypes establish a restricted layering and its limits. | Exit evidence archived in [#149](https://github.com/DeloneCommons/pyvoro2/issues/149); no production feature approved by G0. |
| **P0 — contract and baseline counterexamples** | **Completed research:** vocabulary, candidate contracts and independent baseline characterization. | [#153](https://github.com/DeloneCommons/pyvoro2/issues/153) / [PR #154](https://github.com/DeloneCommons/pyvoro2/pull/154); delivery is not blanket acceptance of its candidates. |
| **F1-A — user lattice, source coordinates and native frame** (R-L01, R-L03a) | **Accepted within the selected F1-A scope**; A1/A2/R/S/P compose under ADRs 0030–0034, with final independent review and acceptance in [PR #167](https://github.com/DeloneCommons/pyvoro2/pull/167). | Preserve accepted contracts and documented numerical limits. No F1-B/C closure, universal native qualification or release approval. Pure user operations remain separate from native admission. |
| **F1-B — private computational basis** (R-L02b) | Deferred as a G1a prerequisite; profile demonstrated difficult useful workloads before selecting a reducer. | ADR 0035; no unconditional reduction, public reducer or native rebasing. |
| **F1-C — integration, evidence and G1-ready foundation** (R-L02a, R-L03b, R-T02a, R-M01b) | C1 independent; selected C2/C3 in native package, C4 private search within G1a. | [ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md); no blanket foundation closure or general history/certification. |
| **F2 — independent forward/query extensions** (R-Q01, R-G01a/b, R-G02a, R-M01a) | Bounded F2-A1/A2 accepted and integrated (PRs #171/#172). Retain weight-first queries and query-owner/ghost-image metadata as separately scoped work. | No further F2 prerequisite; selected ordinary insertion correction is in G1a package 1. Remote-query recovery remains separate. |
| **G1a — derived image-qualified adjacency** | **Accepted and integrated** through PRs #174/#175: one optional reciprocal-first + complete one-sided partial attribution product across all current compute families, both references. | [ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md); preserve accepted predicates, evidence and documented limits. Post-G1a acceleration does not reopen acceptance. |
| **G1p — selectable evidence and shared contact performance** | P2/P1/P3 accepted and integrated; D1 research complete. The selected campaign is complete; no further package selected. | [Issue #181](https://github.com/DeloneCommons/pyvoro2/issues/181) is closed after P3's independent acceptance under [ADR 0036](../decisions/0036-selectable-contact-evidence-and-verification.md). Separate from inverse-specific tuning. |
| **NL — optional native owner/image lineage** | NL-D0 and the G1b-D0 workflow comparison are complete. Prefer considering separately scoped implementation after G1b and before realization-heavy inverse development. | [Proposal #182](https://github.com/DeloneCommons/pyvoro2/issues/182) remains open; production scope, API, supported producer families and native safety need approval. No mandatory dependency for G1b or any inverse track. |
| **G1b — optional global periodic complex** | Common 2D/3D established-input [contract selected](../g1b-observed-complex.md). G1b-D0 and the pre-G1b lifecycle work are complete. | ADR 0029 records the decision. The implementation under #190 awaits independent acceptance. Current immutable reciprocal evidence suffices without extending capture or computing native geometry again. |
| **I0 — inverse correctness first** (R-I05, R-I06) | Reproduce historical final-state, hard-feasibility, affine-residual and numeric-diagnostic failures on the *current* v0.8-based source, repair only confirmed defects with independent oracles. | Technically independent and available for urgent confirmed defects; relevant baseline review precedes expansion of unstable inverse semantics. |
| **I1 — algebraic inverse model/API** (R-I01–R-I03) | Review independent term spaces and vectorized row bounds/applicability/shape parameters with stable source-row identity and zero semantics. Prioritize this expressivity over inverse-specific acceleration. | Can design independently after relevant I0 review. Observation-graph parameters do not require G1b; a separate descriptor consuming global incidence would. Each model/API change needs its own contract and tests. |
| **I2 — realization-aware facade** (R-I04) | Design a normal high-level workflow over fitting, actual contacts/images, final-state and outer termination while retaining appropriate advanced/experimental controls. | Requires reliable G1a contact semantics and validated inverse state; does **not** require full G1b. |
| **I-P — inverse-specific performance** (proposed) | Reduce repeated realization and unused output costs; evaluate query-scoped work, reuse and optional approximate intermediate policies. Queue behind G1b and I1 functional priorities. | Relevant I0/final-state contract and trustworthy selected contact evidence; no mathematical G1b dependency. Approximate intermediate policies require explicit separate semantics and validation. |
| **U — upstream Voro++ triage** (R-O02a/b, R-O03) | Per-defect comparison against pinned upstream dev; selected upper-block insertion fix in package 1. A separate review of small upstream corrections is a candidate, not required work. | ADR 0028; no blanket backport or vendor migration. Other changes need concrete evidence and approval. |

**Completed A3 integration:** R → S → P, followed by the accepted F1-A
composition review. S did not mathematically require P, and no A3 unit
required B1.

**Dependencies toward G1a:** F1-A and bounded F2 corrections are integrated.
G1a-D0 has selected the concrete contract in [ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md).
B1 is deferred, C1 independent, C2/C3 required in package 1, and C4's required
disposition is the G1a-specific private complete box enumerator in package 2.
G1b remains optional. Its contract adds admission and translated incidence
checks beyond reciprocal correspondence.

F2 API work, I0/I1 and per-defect upstream triage remain independent; I2 needs
G1a and validated inverse state, not G1b.

### Current implementation priority

1. **Completed:** G0/P0, F1-A, bounded F2-A1/A2 (#171/#172; integrated at
   0c67d025), and G1a-D0 design reassessment. See ADR 0035 and its linked
   research record.
2. **Package 1 — accepted:** native evidence, ordinary insertion correction
   and mandatory population checks are integrated at `a0865791` (PR #174).
   The independent audit accepted the native evidence needed by G1a.
3. **Package 2 — accepted and integrated:** the common reciprocal-first
   and complete one-sided engine, exact transport, immutable public table and
   consumer migration replace obsolete attribution paths. Independent integrated
   review of `680bd6b` concluded "ready after targeted corrections" and confirmed
   the core engine. PR #175 addresses stable consumer association, structured
   in-place normalization, coherent finite mappings, exact reciprocal reuse,
   duplicate issue information and realization tolerance forwarding. Final I3-V
   validator integration and independent acceptance completed at `9029ac86`
   (tree `076cbdde`); required CI run `46762111430` passed. PR #175 was merged
   into `dev` as `b73c0bd` on 2026-12-01 UTC. Near-symmetric tolerance failures,
   exact planar degeneracy and material exact-arithmetic cost remain documented
   limits. This accepts the scoped G1a work, not a release.
4. **P2/P1 — accepted and integrated:** P2 at `27d4b7a`; P1 independent
   acceptance at `9a111307`, final compatibility/test delta at `e2352632`,
   integration at `5b34f8f0` through PR #180. See the P1 record below; earlier
   measurements retain their original revisions. D1 and NL-D0 research are complete.
5. **P3 — accepted and integrated:** independent acceptance at `9fd17c19`,
   tree `fa7bd6b6`, squash `3cfbb945` through PR #184. Issue #181 is closed;
   the selected shared-contact performance campaign is complete. The exact
   pins and independent measurements are recorded below.
6. **Lifecycle accepted and integrated.** PR #187 completed #186 at `7c7ded86`.
   See the [acceptance record](../decisions/0036-selectable-contact-evidence-and-verification.md#lifecycle-acceptance-and-integration-2026-12-11).
7. **G1b implemented under #190.** Independent acceptance of the
   established-input product remains pending. Revisit the remaining forward
   API after G1b acceptance.
8. **Subsequent priority:** prefer considering separately scoped native lineage
   after G1b and before realization-heavy inverse development. Concrete I0
   correctness and algebraic I1 work remain technically independent; urgent
   repairs must not wait. Keep I2's dependency on contact and inverse-state
   semantics and I1 expressivity ahead of I-P. No inverse track acquires a
   mandatory native-lineage dependency.

The research note linked by ADR 0035 preserves mathematical and empirical
justification and acceptance groups. Issue-level scopes and review track
implementation; no intermediate public feature per container, separate
compatibility engine or new release gate is required. No optional G1a
geometry capture for plain compute. Preserve the observed/source-completeness
distinction. Existing F2 admission, remote-query recovery and richer query
metadata remain distinct responsibilities.

## Post-G1a evidence, selected work and open priorities

Current disposition: P2 (#177/#178), P1 (#179/#180) and P3 (#181/#184) are accepted
and integrated. G1p-D0, D1, NL-D0 and G1b-D0 are completed research. The selected
shared-contact performance campaign is complete; #182 remains an open feature
proposal with the sequencing preference below.
Research descriptions preserve rationale, not additional implementation authority.

[ADR 0036](../decisions/0036-selectable-contact-evidence-and-verification.md)
records accepted information products with explicit evidence requirements and
an independent error policy. No numeric selector, confidence score or mandatory
execution sequence is introduced.
Completed packages retain their historical scope and exit criteria. D0 evidence
led to P2/P1, and D1 to the selected P3 scope. The published D1/NL-D0 issue comments
are the durable references for reports and reproducibility archives; do not copy
them into the repository or create a parallel research register.

### G1p-D0 — consumer requirements and bounded cost study

**Disposition:** completed research; the supplied report and reproducibility archive are
supporting evidence for issues #177 and #179, which select their respective
implementation scopes. Alternate scheduling experiments remain research evidence.
The following preserves the historical research brief and exit criteria.

**Goal:** select the smallest useful contact operation and the first worthwhile
performance change on accepted G1a, while supplying G1b's admission review.

Study four actual use cases: local forward cells; contact keys/Boolean
realization; reciprocal interface geometry and measures; global assembly.
Record each consumer's required reference, coverage, positive/negative claims,
geometry, measures and optional returned diagnostics. Inspect implicit consumers
as well as explicit `return_contacts`; omitting a returned field does not prove
its construction was skipped.

Reuse `benchmarks/benchmark_contacts.py` and
`benchmarks/benchmark_contact_reuse.py`. Pin source and native binaries and
refresh representative 2D/3D standard/power, finite/periodic and molecular-like
workloads. Separate preparation, native computation/capture, row construction,
enumeration, directed predicates, whole-boundary matching and output cost.
Report elapsed time, memory, candidate/prefix counts, expensive fallbacks and
coverage; include repeated consumer calls where relevant. These are bounded
measurements, not a cross-platform timing gate or a claim that synthetic motifs
are experimental molecular structures.

On identical immutable evidence, compare current reciprocal-first attribution
with complete one-sided identity and selective joint resolution. Preserve
joint resolution for locally ambiguous or resource-incomplete rows, searching
both endpoints and all eligible alternatives. Measure end-to-end benefit and
the slow tail; a wider one-sided search can erase the saving. Assess compact
native-origin/hint feasibility and the upper bound on removable cost, focusing
on fully periodic triclinic 3D rather than simpler rectangular cases. Contrast
rectangular and planar paths and identify dependencies on current vendor image
storage, worklists and seed handling. Source analysis and cost estimates are
sufficient for this research exit; a new native prototype or implementation is
not required. Record a separate future decision candidate only under the
criteria in ADR 0036.

Retain a small discriminating control set: nonnearest contacts, multiple images
and self-images, seed-zero ambiguity, true walls, reflected/skew frames,
off-site power generators, unequal subdivisions, ambiguous slots, tolerance
failures, exact zero rows and exhausted searches. Use the missing-source-facet
control to prevent strengthening observed claims. Reuse existing analytic cases
and the G0 archive; this research is not another full acceptance matrix.

**Exit:** a consumer/claim matrix; reproducible measured cost breakdown and
coverage comparison; recommendation for P1, P2, both or neither; a bounded
change scope and its success criteria; and unresolved API/native risks. Existing
one-sided research and recorded benchmark figures are inputs, not fresh results.
Do not select a new default or relax predicates merely to improve timing.

### G1p-P1 — accepted products, lifetime and consumer work

**Authority:** [issue #179](https://github.com/DeloneCommons/pyvoro2/issues/179),
implemented and integrated through [PR #180](https://github.com/DeloneCommons/pyvoro2/pull/180)
after accepted P2 at `27d4b7a01d092d2a8c47b534ff1a16c826a553cd`.

- **Independently accepted revision:** `9a111307e04e15399e4da3d7148a2ec1411a0d3a`.
- **Final PR HEAD:** `e23526326db4ad28e62aa54aec2ec4e3e5248c72`; only the subsequent
  minor container-compatibility correction and focused tests follow that review.
- **Integrated squash:** `5b34f8f0cb53c8caf22cffaee7492de3ef26a3dc`.

ADR 0036's products, immutable same-capture derivation, consumer requirements
and resource policies are accepted. Retain/identity/reciprocal and independent
directed measures preserve P2 full rows/work counts, complete effective inverse
Boolean accounting and accepted predicates. Finite identity directly validates
c=0; periodic identity retains reciprocal-first execution and complete one-sided
fallback. No identity-quick API was introduced.

PR #180 records acceptance and required CI separately from historical
[implementation measurements](https://github.com/DeloneCommons/pyvoro2/blob/7f7e1b3c3c4dcf89189f7885bfbe2219ff3a691b/benchmarks/g1p-p1.md)
and the [closure report](https://github.com/DeloneCommons/pyvoro2/blob/9a111307e04e15399e4da3d7148a2ec1411a0d3a/benchmarks/g1p-p1-closure.md).
Do not reattribute earlier measurements to the final compatibility or integration
revisions. This acceptance activates no release scope or milestone.

### G1p-P2 — backend-independent exact Python kernels

**Accepted and integrated:** #178 at `27d4b7a01d092d2a8c47b534ff1a16c826a553cd`.
The following retains the selected scope and historical exit criteria.

**Selected scope:** [issue #177](https://github.com/DeloneCommons/pyvoro2/issues/177)
authorizes a small Python implementation of aligned exact operands, owner rank,
directed predicates, projected validity, whole-boundary matching and correctly
rounded directed measures. Preserve the full G1a product, public API,
reciprocal-first schedule, successful-relation reuse, complete fallback,
tolerances, work charges and both references occurrence by occurrence.

Compare base and candidate on identical immutable captures with independent
exact oracles. Measure ordinary/capture-only compute, attribution and complete
public full/graph calls on the D0 workloads. The local engineering target is
approximately 25% lower full end-to-end time on both triclinic clouds and the
molecular motif, with proportionate memory and code cost. Preserve reproducible
raw results, provenance and commands for independent acceptance. The
[implementation evidence](https://github.com/DeloneCommons/pyvoro2/blob/dev/benchmarks/g1p-p2.md)
records actual outcomes; implementation does not mark acceptance.

P2's scope excluded P1 product selection, finite identity shortcuts, alternate
scheduling, floating filters, compiled kernels, new dependencies and native/vendor
changes. P1 and the subsequent D1/NL-D0 research have their separate records.

### G1p-D1 — completed research; narrow P3 selected

The [published D1 report and reproducibility archive](https://github.com/DeloneCommons/pyvoro2/issues/181#issuecomment-7554193578)
record certified local identity recovery, exact operation-local preparation reuse
and compiled certified predicates on accepted P1 integration
`5b34f8f0cb53c8caf22cffaee7492de3ef26a3dc`.

- Exact preparation reuse reduced representative whole-call established identity
  time by approximately 13–19%, full reciprocal-plus-measures time by 16–18%,
  and the measured Boolean inverse realization by approximately 17%.
- Full-product comparisons preserved original occurrence fields, order, issues,
  measures, mates, slots and logical work counts across seven deterministic
  research fixtures containing 8,866 original occurrences.
- Certified local identity recovery was mathematically successful, but ordinary
  spatial acceleration was modest (about 4–6%) and periodic planar geometry regressed.
- Compiled certified positive filters worked, but their incremental measured
  benefit after preparation reuse (about 3–6%) did not justify a larger project.

These are historical single-runtime research results, not implemented or accepted
P3 performance or cross-platform guarantees. The selected **G1p-P3 — exact
operation-local contact geometry preparation and reuse** is only the narrow
package in [#181](https://github.com/DeloneCommons/pyvoro2/issues/181), the
implementation authority. It reuses demand-driven exact owner
and boundary preparation within one attribution invocation, preserving the
accepted engine, evidence, predicates, occurrence semantics and logical work.
It remains a backend-independent Python optimization under the existing
scientific contract: no public API change, new dependency, native/vendor change,
altered tolerance or alternative attribution engine is selected.

### G1p-P3 — independently accepted and integrated; campaign complete

- **Independently accepted HEAD:** `9fd17c197532b7958b9681f744a0dbe8b61c90c0`.
- **Accepted tree:** `fa7bd6b6d03ae514bf65642c07051d0bf59125e3`.
- **Integrated squash:** `3cfbb945879427945c24edaa2a53fa69f579abff` through
  [PR #184](https://github.com/DeloneCommons/pyvoro2/pull/184).
- **Independent acceptance report and evidence:**
  [published acceptance](https://github.com/DeloneCommons/pyvoro2/pull/184#issuecomment-7562745932).

Independent acceptance found **no Blocking, Important or Minor production
findings**. It confirmed exact scientific equivalence, unchanged search
scheduling and logical resource accounting, practically meaningful performance
improvement and reduced peak Python allocation. Representative independent
paired results were 11.3–15.4% lower whole-call identity elapsed time,
14.7–17.6% lower full reciprocal-plus-measures elapsed time, 15.9% lower actual
Boolean inverse realization elapsed time, and approximately 10–14% lower peak
traced Python allocation. These are bounded runtime measurements, not universal
timing guarantees or CI thresholds.

The [implementation evidence](https://github.com/DeloneCommons/pyvoro2/blob/9fd17c197532b7958b9681f744a0dbe8b61c90c0/benchmarks/g1p-p3.md),
D1's historical research measurements above, and the independent acceptance
measurements are distinct records with their own revisions and provenance.
[Issue #181](https://github.com/DeloneCommons/pyvoro2/issues/181) is closed.
**The selected shared-contact performance campaign is complete.** Do not select
another contact-performance package. Further local search scheduling, compiled
filters/engines and generalized persistent caches remain deferred or unjustified.
P3's practical priority did not create a mathematical prerequisite for G1b.

### NL-D0 — completed feasibility research; production decision open

[Proposal #182](https://github.com/DeloneCommons/pyvoro2/issues/182) and its
[published NL-D0 report and reproducibility archive](https://github.com/DeloneCommons/pyvoro2/issues/182#issuecomment-7554215503)
record a working native owner/image lineage prototype on accepted P1 integration
`5b34f8f0cb53c8caf22cffaee7492de3ef26a3dc`, covering the difficult fully periodic
triclinic spatial standard and power paths.

- A narrow vendor metadata patch and extension adapter reuse the existing
  neighbor-label propagation mechanism without changing clipping arithmetic or
  topology-update algorithms. The vendor delta was 117 inserted and 71 deleted
  lines across five files: experimental counts, not a production effort estimate.
- Complete native graph production cost approximately 3.67–4.93 times plain
  compute on ordinary periodic fixtures, while being approximately 10–11 times
  faster than established identity. The roughly 2× plain-compute aspiration was
  not met; reference transport and Python preparation/association remain material costs.
- Repeated inverse realization on six fixed weight states was approximately
  9.43× faster with equal compared classifications. This does not establish a
  full-solve, convergence, trajectory or solution improvement.
- Additional container-family support, native resource/safety qualification,
  evidence lifetime and public-product design remain future work.

The timings compare different scientific products in NL-D0's own paired runs,
including full P1 capture and exact effective-reference transport. The measured
policy reports unverified producer-boundary associations; compact capture and
geometry-filtered native graphs were not measured. These are not cross-platform
guarantees or a paired comparison with D1's separate timing runs.
Native lineage is a distinct producer-provenance claim, not lower-precision
established identity. It does not itself establish geometric positivity or
validity, unique geometric compatibility, reciprocal correspondence, unique
slots, global consistency or source-diagram completeness. Preserve
backend-independent established attribution and separate producer metadata from
geometric verification; native keys must not silently become established identities.

Issue #182 authorizes neither implementation, a vendor patchset nor a new public
API. ADR 0028's vendor policy remains unchanged; a feature-specific scope and
decision are needed for production work. No new native-lineage ADR is required
until a production contract and scope are selected.

**Selected sequencing after G1b-D0 (2026-12-10):** established-input G1b first,
with a clean future native-provider boundary. Native lineage remains useful and
is not rejected. Prefer considering its separately scoped implementation after
G1b and before realization-heavy inverse development. This supersedes the earlier
open placement alternatives; it does not approve production work under #182.
Production scope, API, supported producer families and native-safety requirements
still need separate approval. The proposal remains open.

Concrete I0 correctness repairs and algebraic I1 work remain technically
independent. Do not delay urgent correctness repairs or make native lineage a
mandatory dependency of G1b, I0, I1, I2 or I-P. Relevant inverse correctness review
remains necessary before approving changed solver policies; native intermediate
evaluations followed by strict final verification do not guarantee identical
optimization trajectories or solutions.

### Result lifecycle correction before G1b

[Issue #186](https://github.com/DeloneCommons/pyvoro2/issues/186) remains open
on GitHub. Its technical work is complete, accepted and integrated through
[PR #187](https://github.com/DeloneCommons/pyvoro2/pull/187) as
`7c7ded8638e9d09a9e0dff5091d8e8c121537d26`. Result publication, detached table
derivation, occurrence binding, the two fixed projections and normalized
selection are governed by [ADR 0036](../decisions/0036-selectable-contact-evidence-and-verification.md#lifecycleprojection-supersession-2026-12-10).
Its acceptance record distinguishes the independent closure review from the
final empty-list correction. G1a/P1/P2/P3 science and evidence pins stand.

### G1b-D0: completed admission research and selected direction

**Disposition (2026-12-10):** admission research is complete, with sufficient
evidence to select the initial architectural direction. The maintainer selects
**established-input G1b first, with one common initial 2D/3D assembly architecture
and a clean input boundary for a later native-origin provider**. This research
decision preceded the [production disposition](#production-disposition-and-deferred-forward-api).

#### Evidence and provenance

The report `pyvoro2-G1b-D0.md` (9 December 2026) and publication supplement
`pyvoro2-G1b-D0-evidence.zip` use accepted P3 baseline
`3cfbb945879427945c24edaa2a53fa69f579abff`, tree
`fa7bd6b6d03ae514bf65642c07051d0bf59125e3`. They remain outside the maintained
repository. The maintainer [published both with their provenance on PR #185](https://github.com/DeloneCommons/pyvoro2/pull/185#issuecomment-7569896523).

- Report SHA-256: `c0061a9527aa246598ab83b3d1791a20133e58429d81198262d421ed2fdf3ecc`.
- Publication archive SHA-256: `3c003e02b5318abdf5a8613c8c7bf7e620174f8834c951c94099d3987055a217`.
- All **70** entries in the publication `SHA256SUMS` were verified before use.
  `PUBLICATION_NOTES.md` and `PUBLICATION_PROVENANCE.json` explain normalization
  of environment-specific paths in historical receipts. The report, experimental
  patch, scripts and scientific results are unchanged; publication did not rerun
  the experiments or turn historical build hashes into hashes of normalized receipts.

The study transfers the accepted [G0 occurrence-equivalence, integer-transport
and translated-attachment construction](https://github.com/DeloneCommons/pyvoro2/issues/149#issuecomment-7079961449)
to current immutable evidence. Relevant supplementary material includes
`prototype/assembly.py`, `prototype/experiment.py`, independent `math/` controls,
`results/current-controls.json`, `results/extra-controls.json`, the raw
`results/timing-*.json`, `native/BUILD-NOTES.md` and `build/provenance.json`.
The unchanged NL-D0 patch was applied only in disposable research, with fresh
source-matched builds. Synthetic controls are distinguished from actual traced
native-origin measurements; neither is a production implementation.

#### Selected architecture and scientific boundaries

Current accepted immutable evidence is sufficient for established-reciprocal
assembly: **no evidence-contract extension or additional native computation is
required**. G0's occurrence equivalence, integer transport and translated
attachments transfer, and one dimension-aware 2D/3D engine is experimentally
feasible. Independent cubical controls cover all 12 rectangular periodicity
masks. Established reciprocal evidence supplies necessary interface
correspondence; additional local admission and global consistency checks remain
necessary. Reciprocal attachment relations are mathematical prerequisites for
the selected face-first construction, but the existing public
`contacts="reciprocal"` product is not their only conceivable provider. A later
native-origin provider can establish the necessary correspondence under an
explicitly different input-origin contract and reuse the common engine.

The proposed global object is an **oriented periodic incidence quotient presented
by local cellular charts and translated attachment occurrences**. Preserve:

- Original observed geometry versus the mathematical source diagram. The fresh
  omitted-source-facet control assembled observed incidence with zero metric
  residual while a positive source facet remained absent.
- Global incidence versus a globally injective geometric embedding.
- Abstract consistency versus metric agreement: pairwise tolerance matches do
  not supply a global reconstruction error bound.
- Integer identity contradictions versus legitimate periodic winding; endpoint
  adjacency is not an identity equation.
- Ordered attachment occurrences with multiplicity versus sets of element IDs.

Retain original observations, nonzero self-image interfaces, parallel edges and
translated attachments. Assembly must explicitly refuse unsupported or inconsistent
input; do not infer global identity from coordinate proximity. No mandatory N/E/S
certification, native replay, source reconstruction or automatic geometric repair
is introduced. Observed consistency does not establish source completeness.

ADR 0029 originally selected a restricted 3D target. Its dated admission
disposition now selects a common initial established-input 2D/3D architecture,
rather than unrelated globalization engines. This bounded planar inclusion
preserves the existing scientific restrictions and admission boundaries. It does
not admit arbitrary degeneracies, nonconforming boundaries, generalized
dimensional support or new domain/backend families. Production coverage and
acceptance still belong to the separately approved implementation scope.

#### Complete native-origin workflow comparison

G1b-D0 measured both complete routes, including local admission, correspondence,
global assembly, consistency checks, result materialization and the same metric
audit. These are seven-round paired research measurements on the recorded
runtime, with actual producer-derived lineage for the native route. Elapsed
times are separate medians; paired speedup is the median of within-round ratios.

| Workload | Established route | Native-origin route | Median paired speedup |
| --- | ---: | ---: | ---: |
| Triclinic 64 | 515.5 ms | 293.9 ms | 1.753× |
| Triclinic 256 | 2,162.4 ms | 1,274.5 ms | 1.707× |
| Molecular motif 128 | 1,104.9 ms | 651.3 ms | 1.679× |

On these ordinary workloads, captured observations, incidence outputs,
occurrence maps and metric summaries were identical, with **different
input-origin guarantees**. The complete native-origin route reduced elapsed time
by approximately 41–43%. When reciprocal evidence was already available,
assembly from captured lineage and geometry required 18–26% more incremental
time than reusing it. Both routes refused the difficult near-FCC case; faster
refusal is not a usable-complex speedup. Finite/planar native-origin timings were
not measured. Do not extrapolate NL-D0's approximately tenfold graph-only
acceleration to global assembly or treat these results as cross-platform guarantees.

These results support established-input G1b first while retaining the useful
native-provider option and the sequencing preference above. They do not select
another optimization campaign or qualify production native safety.

### Production disposition and deferred forward API

On 2026-12-13 the maintainer selected the [G1b production contract](../g1b-observed-complex.md)
under [ADR 0029](../decisions/0029-image-qualified-geometry-and-optional-global-complex.md#g1b-production-disposition-2026-12-13).
It resolves the public result, metric, property and failure decisions. D0's
separate attempt wrapper, original-representative audit and prototype pairing
checks remain historical. Use the contract's single result type, mean and
two checks, and explicit admission restrictions for future implementation.
No archived v0.9 timing comparison or new performance campaign is required.

[Backlog #188](https://github.com/DeloneCommons/pyvoro2/issues/188) records the
preference for typed local cell, face and edge access, further property
consolidation, possible normalization simplification and a more convenient
aggregate result status. Keep G1b's observation keys and product boundaries
usable by future local objects. Preserve the differences between finite
normalization, established incidence and metric realization. After G1b
acceptance, reassess these needs against concrete workflows and decide priority
relative to #182 and inverse work. These preferences authorize no implementation
and add no G1b prerequisite or release gate.

### I1 graph-constraint work and later I-P

Use the existing I1/R-I01–R-I03 track for scalar/exact-row-vector bounds,
strengths, applicability masks, independent term spaces and selected row-wise
shape parameters. Current NumPy vectorization and an observation multigraph do
not implement all those public parameter semantics. Preserve source-row IDs,
duplicate observations, orientations and image references through reordering,
subsetting, removal/re-entry and refitting. Define units, scalar broadcast,
allowed shapes, zero-confidence/zero-strength and inactive-row behavior; compare
batched behavior with independent scalar/analytic cases. Review relevant I0
correctness witnesses before broadening model/result semantics.

This algebraic work is independent of G1b. A future graph descriptor that
actually consumes global incidence would depend on G1b; an observation-row or
contact-key consumer would not. Queue priority is not a new dependency.

I-P is a separate, later optimization scope over repeated inverse realization.
Candidate targets include unrequested raw projections/measures, scoped queries,
safe reuse and an explicitly approximate intermediate policy if useful. Keep
the current complete-effective-coverage behavior until a different contract is
selected. A negative query needs enough coverage to exclude all eligible
observations; an unknown cannot remove an active row. Candidate/native views
must be explicit rather than weakening established identities globally.

**I-P exit:** representative end-to-end fitting improvement, coherent returned
weights/active rows/components/final diagnostics and a documented status policy.
An approximate trajectory needs final verification and defined continuation or
refusal when it disagrees; a successful final check does not prove the same
trajectory or solution as strict checking at every iteration. I-P is not a
prerequisite for G1b or I1; I2 still requires G1a and validated inverse state,
not G1b. No convergence or small-weight-error guarantee follows from rare
contact disagreements.

## G0 — required research deliverable before choosing geometry implementation

**Completed research.** The brief required a focused comparison of at least:

- **Incidence-first:** establish boundary identity/correspondence and periodic
  image transport before merging nearby vertex coordinates. Explain how
  positive native facets missing from returned local data would be detected or
  explicitly left unresolved.
- **Direct semantic construction:** derive relevant contacts from Voronoi/
  Laguerre halfspaces and sufficiently complete periodic images. Specify image
  search bounds, computational cost, degeneracy/empty and lower-dimensional
  cases, and the independent evidence needed for completeness.
- **Hybrid or restricted-domain alternatives** when neither can satisfy a
  useful general contract at acceptable cost.

The brief also required representative finite/orthorhombic/triclinic geometries,
ordinary/power cases, multiple images, self-images, ambiguous point
correspondence, nearly degenerate edges/faces and nonzero winding. Historical
[requirements R-O01](../reboot/requirements-inventory.md#r-o01) and
[evidence E06, E09 and E10](../reboot/evidence-index.md) were research inputs,
not pre-accepted proofs. The brief required distinguishing exact,
tolerance-dependent, incomplete, unavailable and unsupported results, while
preserving local geometry.

The **G0 exit gate** was met by independently reviewed research and the
[archived evidence in issue #149](https://github.com/DeloneCommons/pyvoro2/issues/149#issuecomment-7079961449).
[ADR 0029](../decisions/0029-image-qualified-geometry-and-optional-global-complex.md) selects the restricted layered
direction: local cells, independent image-qualified observed contacts (G1a),
optional face-first observed-complex assembly (G1b), and separate source
checks. This does not authorize new public classes, global certification on
every `compute()`, or removal of baseline diagnostics.

## F1-A/B/C foundation and review boundaries

These reviewable units define a bounded foundation, not a legacy port or
blanket implementation authorization. P0 was delivered through
[#153](https://github.com/DeloneCommons/pyvoro2/issues/153) and
[PR #154](https://github.com/DeloneCommons/pyvoro2/pull/154): its
[baseline observations and candidate contracts](https://github.com/DeloneCommons/pyvoro2/blob/dev/notes/maintainer-review/contracts/f1-periodic-foundation.md)
are historical evidence, not the current implementation or collectively
approved policy. A1/A2/R/S/P subsequently landed under ADRs 0030–0034.
The 18 discrepancy records remaining after A2 were historical observations,
not 18 independent tasks; accepted F1-A preserves all 48 P0 records unchanged
and passing.

### Three lattice representations and coordinate evidence

Use the **row-basis** convention $x=o+fA$:

1. **User/source $A$:** preserve supplied vector order, handedness,
   fractional/wrapping conventions, original binary64 operands and public
   image coefficients. Mathematical source validity is distinct from backend
   feasibility.
2. **Candidate private computational $B=UA$:** exact unimodular integer $U$,
   with $s_{\mathrm{user}}=s_{\mathrm{reduced}}U$. If selected, this preconditions
   complete exact periodic search; it is neither a canonical/Niggli
   representation nor automatically the Voro++ basis.
3. **Native Voro++ frame:** separately prepared numerical lower-triangular
   representation, submitted/stored coordinates and output-to-Cartesian
   reporting transform, with independent numerical errors and admissibility.

Distinguish original source, prepared/primary, submitted native, actually
stored native and reported coordinates, and mathematical weights from actual
stored backend radii. A known integer change of representatives alone does
not certify source/native geometry equivalence. If insertion changes a chart,
source-reference coefficient transport needs a justified insertion transition;
missing evidence means unavailable, never guessed arithmetic or a zero image.

### F1-A — user lattice, source coordinates and native frame

- **A1 — exact user basis (accepted):** [ADR 0030](../decisions/0030-exact-user-lattice-and-native-admission.md),
  [#155](https://github.com/DeloneCommons/pyvoro2/issues/155) /
  [PR #156](https://github.com/DeloneCommons/pyvoro2/pull/156). Original finite
  binary64 rows/order, exactly nonzero determinant of either sign, exact
  user-coordinate decisions with rounded views and separate native admission.
- **A2 — qualified native frame (accepted):** [ADR 0031](../decisions/0031-qualified-native-periodic-qr-frame.md),
  [#159](https://github.com/DeloneCommons/pyvoro2/issues/159) /
  [PR #160](https://github.com/DeloneCommons/pyvoro2/pull/160). Shared qualified
  QR, signed fully periodic 3D support and reflection-safe reporting. Its
  narrow R1 remap correction resolved seven of the 25 pre-remediation A2
  discrepancy records; neither general remapping nor source/preparation
  integration was accepted by A2.
- **A3-R — shared numerical remapping (accepted):** [ADR 0032](../decisions/0032-native-primary-remapping.md),
  [PR #163](https://github.com/DeloneCommons/pyvoro2/pull/163). Shared exact
  numerical reduction with full-row translations, half-open views, bounded
  snapping, final checked shifts and one frame per composite remap.
- **A3-S — source connectors and realization reference (accepted):** [ADR 0033](../decisions/0033-source-connectors-and-realization-reference.md),
  [PR #165](https://github.com/DeloneCommons/pyvoro2/pull/165). Inferred and
  explicit connectors use original source operands, with complete fixed-shift
  affine expressions evaluated before rounding. The existing matcher transports
  same-operation numerical image labels and measure keys consistently, including
  reverse labels; unavailable correspondence refuses rather than producing a
  positive/negative match or driving an incorrect active-set change. No new
  inverse model or full contact certification is implied.
- **A3-P — stable inserted-point preparation (accepted):** [ADR 0034](../decisions/0034-stable-source-lifting.md),
  [#166](https://github.com/DeloneCommons/pyvoro2/issues/166) /
  [PR #167](https://github.com/DeloneCommons/pyvoro2/pull/167). Exact source
  lifting precedes projection through the accepted QR frame, reusing A1
  arithmetic and R's remap with final preparation shifts in the original row
  basis. This covers persistent generators, temporarily inserted ghosts and the
  corresponding Cartesian remap helpers. Uninserted locate-query handling
  is separate F2 work.

**Historical design rationale.** The post-A2 reassessment
(2026-11-27, baseline `5649e1b8`) confirmed the remaining P0 mechanisms and
identified three additional constraints on a proportionate solution:

- A double period-model agreement check is unnecessarily restrictive for
  ordinary rectangular input: for bounds `[-0.1, 0.2]` and x = 0.4,
  the rounded period and exact endpoint difference produce respectively
  `0.09999999999999998` and `0.1`, both contained and with shift 1.
  This motivated R's represented period `float(hi-lo)` with explicit
  containment/refusal rules. Rounded-upper endpoint chart selection (including
  zero epsilon), nonoverlapping snap bands and final integer range checks
  were subsequently accepted in ADR 0032.
  A nonoverlapping-band rule can refuse strongly anisotropic cells even
  when the frame passes A2 admission; make that compatibility effect explicit.
  A1's literal exact floors and rounded views remain unchanged.
- For unit-period source sites x = (1/8, 3 + 3/8), the nearest source image
  uses shift -3 whereas the corresponding raw contact has shift 0 after
  preparation. The existing preparation shifts and same-operation native
  anchors suffice for a bounded effective-model label bridge where
  correspondence is established. This is not source-facet certification;
  correcting the resolver alone is unsafe, but full P is not a prerequisite.
  See [connector construction](https://github.com/DeloneCommons/pyvoro2/blob/5649e1b8ac770d809014d7e963f5e05b3e7bd19b/src/pyvoro2/inverse/separator/constraints.py)
  and [realization matching](https://github.com/DeloneCommons/pyvoro2/blob/5649e1b8ac770d809014d7e963f5e05b3e7bd19b/src/pyvoro2/inverse/separator/realize.py).
- On the ordinary unimodular R1 basis with rows `(0,-1,-1)`, `(1,0,0)`,
  `(-1,-1,0)`, origin `(1.25,-0.5,0.125)` and source points at that origin
  plus `(x,1/2,1/2)` for x = 1/4, 1/2, 3/4, an exactly represented
  translation of only the middle generator by $2^{50}$ copies of the first
  row corrupted the geometry. Expected ID-associated standard volumes
  `(3/8,1/4,3/8)` became approximately `(0.265639,0.336407,0.397953)` in
  the native control. Exact reduction of the already rounded native input
  cannot undo the pre-remap loss of local phase. P addresses this mechanism without changing QR or
  requiring B1. Compact integer prototypes showed modest additional
  preparation cost relative to complete compute on two 4,000-point
  workloads; this is bounded research evidence, not a speed promise.
  Measure the actual pipeline before introducing optimization branches.

Those pre-implementation native research controls used then-current Python
with a preserved donor binary and matching native source, not a fresh build.
They are distinct from the later independent acceptance evidence. Future issues
must specify exact reproducers, their mathematical oracles, and the selected
public numerical contract. Fix serious wrong results or justify refusal or
mitigation; neither universal execution of finite inputs nor a new standing
qualification framework is a goal. Preserve existing native safety and
A1/A2 contracts. The draft itself does not approve any algorithm,
epsilon-policy change or new public guarantee; the accepted ADRs above govern
the implemented scope.

**F1-A closure (2026-11-28).** Independent review of PR #167 found no Blocking
or Important production finding, confirmed the R1 correction and S composition,
and reproduced all 48 P0 records unchanged and passing. The selected A1/A2/R/S/P
scope is accepted, with the local-projection rounding limitation explicitly
recorded in ADR 0034. Retaining exact projected operands through the reducer
is a potential future numerical refinement, not a selected implementation or
B1 prerequisite. F2 uninserted-query safety and ghost batch correctness, B/C
consumer prerequisites and G1 contact/topology work remain separate.

### F1-B — deterministic internal computational basis

**B1** first profiles named workloads and consumers of the existing complete
exact search. If the measured cost or resource refusal warrants reduction,
compare bounded alternatives and select a private *good deterministic* exact
rank-3 reducer with exact $B$, $U$, $U^{-1}$ and independent postconditions.
Exact LLL with $\delta=3/4$ remains a candidate, supported by historical
experiments and a rank-three counterexample to simplistic pairwise reduction,
**not an approved or mandatory algorithm**. Current R-L02b remains pending. Historical
[WP2 #54](https://github.com/DeloneCommons/pyvoro2/issues/54),
[WP3 #56](https://github.com/DeloneCommons/pyvoro2/issues/56),
[WP4 #58](https://github.com/DeloneCommons/pyvoro2/issues/58) and
[E02–E04](../reboot/evidence-index.md#e02) are evidence, not adopted contracts.

Do not require canonical/optimal reduction, expose a public reducer, replace
the full closest-vector algorithm or feed $B$ to the native container. Use
arbitrary-precision integer transport; check requested public fixed-width
materialization only after exact decisions. Preserve rectangular fast paths
where appropriate. Complete unreduced exact search after a reducer resource
limit is permissible only if that fallback policy, remaining resource budget
and correctness are separately approved; never mask invariant failures.

### F1-C — integration, evidence and G1-ready foundation

The dispositions are selected in [ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md). C1 remains a separate physical
nearest-image tie decision, with B1 integration only if warranted. C2/C3
require only the actual insertion/operand/occurrence evidence and ownership
needed by the selected product, including ordinary insertion correctness;
do not infer universal native qualification or complete insertion histories.
C4's mandatory analysis and G1a-specific exact Cartesian-box translation
enumerator are complete in package 2. There is no standalone public search
primitive or general source-certification claim.

### Stage reviews and G1 admission

F1→G1a design admission, native capture/insertion review and integrated G1a
acceptance are complete. The integrated acceptance covered the
selected directed and reciprocal predicates, candidate completeness and
explicit exhaustion, both references and partial-result consumer behavior
across the entire 2D/3D matrix. Reuse the G0-P1 star and omitted-source-facet
negative controls. No extra historical qualification framework.

The **G1a→G1b admission research (G1b-D0) is complete** and establishes the
feasibility and necessary stronger local/attachment/transport checks described
above. Contact labels alone do not prove global equivalence. The selected
contract requires whole-complex refusal for unsupported structure and
preserves incidence on metric disagreement. G1b and source diagnostics
remain optional.

### F2 — bounded query corrections before API extensions

F2's weight-first `locate` and `ghost_cells` are valuable public API
improvements but do not mathematically define the global complex. The bounded
F2-A1/A2 corrections address concrete query and insertion safety and independent
ghost computation. Query weights and richer metadata remain separate.

**F2-A1 acceptance review (2026-11-28):** [#169](https://github.com/DeloneCommons/pyvoro2/issues/169) /
[PR #171](https://github.com/DeloneCommons/pyvoro2/pull/171), audited production
revision `c056c9b37cbe8794c45294e77377f5c88eadf078`. Independent Pro review
found no Blocking or Important production defect; documentation-only follow-up
closed M1/M2. Fresh ordinary and sanitized native builds each passed 951 focused
tests (10 inapplicable skips), with no sanitizer findings. Integrated at
`3fc478e0c7a796e7bdbd3bf455a5997585d160f2` after required CI.

All six planar/spatial standard/power routes conservatively establish the
selected query-dependent remapping, quotient products, worklist/search indices
and integer owner corrections before native execution. Admitted queries retain
the existing numerical path and are not snapped or insertion-checked.
An inconclusive interval can refuse an extreme later coordinate even when the
native path would have exited outside on an earlier axis (M2). This conservative
limitation is accepted; no exactness detector is required. Measured query-batch
overhead (O1) is retained in the PR acceptance record; optimization is optional
and workload-driven, not a gate. See the
[operation guide](../../guide/operations.md#current-locate-query-restriction).

Remote-query recovery and owner-position transport remain conditional on a
separate useful contract, not part of inserted-point A3-P or F2-A1. No universal
ownership accuracy, inherited lazy image creation, extreme-power or full native
qualification is implied. Other F2 API work remains independent of G1a/G1b.

**Deferred F2 correctness follow-up — contained rectangular locate queries
near an inactive-axis upper boundary.** The independent G1a package 1 audit
of [PR #174](https://github.com/DeloneCommons/pyvoro2/pull/174) reproduced
the existing false not-found result on the baseline, the insertion-corrected
candidate and pinned modern upstream (`61099f682`). For bounds `[-1,1)`
and one block, a query at `nextafter(1,0)` can produce the excluded upper
block index despite strict containment. See the
[operation guide](../../guide/operations.md#current-locate-query-restriction).
This is distinct from the repaired generator insertion defect and from
remote-query recovery. Prefer a focused correction before v0.9.0, without
making it a prerequisite for G1a package 2 or reopening package 1.
Under ADR 0028, assess a narrow containment-aware adjustment of the
rectangular query block index in both dimensions, preserving the query
coordinate and existing periodic/outside semantics. Review and update
F2-A1 query-admission reasoning, including `LocateAxisAdmission::remap`
and early-return/worklist bounds, to cover the changed execution path.
Use independent owner oracles and regressions for standard/power modes,
inactive axes in mixed-periodic domains, nearby interior and outside
queries, and existing native-safety controls. Exact implementation and
issue scope remain subject to focused review; this is not a new release
gate or a broader remapping redesign.

**F2-A2 acceptance review (2026-11-29):** [#170](https://github.com/DeloneCommons/pyvoro2/issues/170) /
[PR #172](https://github.com/DeloneCommons/pyvoro2/pull/172). The independent
scientific/native-safety audit of `0e076d98e75b195129ea28b38b7548de881b75e9`
confirmed both original defects and their correction, including R1. Fresh
candidate tests: 1,196 focused passes, 4,141 default passes (11 notebook-tool
tests unavailable locally), and 1,190 sanitized passes without findings;
independent analytic checks covered 896 cells and numerical controls 29,196
pairs, predominantly near the duplicate threshold. Audit finding I1 required
extending the existing R1 unchanged-coordinate guard to persistent insertion
in fully periodic compute and locate, including empty-query locate. Targeted
closure review at `d68bf2ca6897d56e0e2b68e83abd07ccc23b26ec` confirmed unchanged
numerical criterion/scanner/lifecycle, correct activation and passing required
CI. The acceptance evidence and timing samples are retained in PR #172.

Both dimensions now use fresh per-query containers with initialized native
identity; the spatial missing-insertion path raises separately from geometric
emptiness. Shared insertion admission checks all relevant persistent/ghost rows
before construction; no additional remapping of those coordinates is admitted.
Conservative endpoint/subnormal refusal, repeated setup cost, legacy labels,
and inherited planar insertion/zero-measure degeneracy limits remain. See the
[operation guide](../../guide/operations.md#fully-periodic-spatial-insertion-admission).
This closes the scoped fatal duplicate path, not all native hazards, full F1-C2
insertion history, or source/image completeness. The subsequent G1a-D0 study established the
rectangular dropped-insertion defect and selected the bounded correction in
ADR 0035; this does not reopen the accepted F2 scopes.

## Inverse correctness and expressivity in the post-G1a queue

I0/I1 remain technically independent of geometric globalization. The proposed
functional priority for G1b and I1 over I-P is revisitable, not a reason to
ignore a newly confirmed serious inverse defect or a claim that historical
problems have been fixed. I0 review can proceed alongside geometry research;
its relevant findings govern any I1 expansion.

Separate **algebraic inverse contracts** (observation graph, row policies,
penalties and final fitted state) from **geometric realization** (actual
image-qualified contacts). Reproduce R-I05/R-I06 counterexamples on the
current source before importing historical fixes or broadening the model.
Design R-I01–R-I03 with explicit units, row identity, coefficient/measurement
transforms, zero-confidence and zero-strength behavior, and transparent solver
limitations. The realization-aware facade may become a stable callable
interface only after its final-state and contact-status semantics are reliable;
a stable API does **not** promise universal active-set convergence.

### Separator validation backlog

**Deferred · Low priority.** Revisit these checks during the separator API
and report review. Both cases were reproduced on
[`f6a233ab`](https://github.com/DeloneCommons/pyvoro2/commit/f6a233abacec4d89e09c89b65f4314aa863daa1d).
In both examples the original problem supplies a consistent operator and
the solver exports the correct graph.

- **Operator reconstruction** ([#249](https://github.com/DeloneCommons/pyvoro2/issues/249)).
  A view built from individual fields can pair a new L2 reference with the
  old `regularized_normal_rhs`. An external solver can then use the wrong
  right-hand side. A `deepcopy` or pickle round trip can also leave both
  right-hand-side arrays writable. After changing the model, rebuild the
  problem and use its [`quadratic_operator`](../../reference/inverse/separator.md#problem-owned-graph-and-quadratic-views).
- **Edited v5 reports** ([#250](https://github.com/DeloneCommons/pyvoro2/issues/250)).
  Both [JSON writers](../../reference/inverse/separator.md#report-schema-and-source-provenance)
  recheck the offset-identification flags but can accept inconsistent
  `fully_connected` or `n_components` values. For example, an edited
  `effective_graph` can claim connectivity while listing an isolated site
  and a separate pair. Regenerate the report from the original result
  before relying on its connectivity summary.

## Validation, compatibility and stop conditions

- Preserve scientific correctness and scope; before v0.9.0 publication use
  the explicit ADR 0035 freedom for justified API changes without mandatory
  compatibility layers. Require independent analytic, geometric or fault-
  injection oracles where feasible, including relevant historical controls.
- Preserve the existing structured result and dimensional support with the
  selected G1a migration; revise affected normalized-output semantics only
  where required by the accepted contract. Unknown identity is not shift zero.
- Require independent frame/source and composition evidence for A3; validate
  search and insertion-chart claims actually selected for B/C and F1→G1a.
  Native safety remains mandatory; mathematical lattice validity is not native
  admission. Reducer comparison, resource/failure policy and any fallback need
  their own approval if selected. Reuse existing required CI and relevant
  evidence; no new permanent qualification or timing gate is implied.
- C4 disposition is recorded in ADR 0035; G1a→G1b has a separate
  polygon/transport/attachment gate. Preserve the star and omitted
  source-facet negative controls; observed consistency is not source
  completeness, and an exact box result does not certify its producer's bound.
- No requirement that ordinary `compute()` run a global topology algorithm
  or the historical N/E/S proof-admission framework. A global result must
  distinguish established incidence, metric agreement and unavailable
  information under the selected contract.
- A G0 research dead end must **not** block F2, I0, I1, baseline maintenance
  or an independently approved release scope.
- Any vendored/native change follows the per-defect policy of
  [ADR 0028](../decisions/0028-upstream-voro-vendor-policy.md).
- Stop for maintainer input if an accepted ADR conflicts with a proposed
  statement, current `dev` has revised the plan differently, or an implementation
  would materially exceed approved scope. ADR 0035 authorizes the selected
  design; the plan records dependencies, not additional API or release approval.
- Implementation PRs must update affected API/Guide/Theory pages and examples
  as their semantics change. Save a full documentation content/consistency pass
  for the eventual DOC-W99, after the functional contract stabilizes.

## Next explicit decisions

1. Independently review the #190 implementation against the selected
   contract and its focused acceptance matrix.
2. After G1b acceptance, revisit [#188 and relative priority](#production-disposition-and-deferred-forward-api).
3. Consider separately scoped native-lineage implementation after G1b and before
   realization-heavy inverse development. Keep #182 open until its production
   scope, API, producer families and native-safety requirements are approved.
   Concrete I0 correctness and algebraic I1 work remain independent; do not
   delay urgent repairs. Select I1 row-vector semantics with relevant I0 review,
   preserve I2's independence from G1b and every inverse track's independence
   from native lineage, and keep I-P separately scoped.
4. Keep B1, C1, local-projection refinement, broader F2 metadata/queries,
   and other per-defect upstream work independent. Reprioritize confirmed
   correctness defects when needed.
5. Only after feasibility and downstream needs are clearer, choose actual
   v0.9 release scope, milestone and deferred work.

## Non-goals

Outside the approved #190 package, no implementation approval for certified
native clipping, solver rewrites, new inverse observation families, persistent
trajectory engine, new domain/backend families, wholesale upstream-`dev`
migration, unconditional Voro++ vendor patching or renewed release promises.
Prescribed cell-measure and mixed separator/measure inversion remain
post-1.0 research possibilities, not gates for this plan.

## Record

Entries preserve the decisions at each historical revision. Revision 0.12 above
records the current disposition.

| Date | Change |
|---|---|
| 2026-11-19 | Agreed research-first geometry ordering, parallel independent forward/inverse tracks, and the separate transitional Voro++ decision. |
| 2026-11-22 | G0 research audited and archived in issue #149; ADR 0029 selects the layer boundary, preserving separate F1/G1a/G1b implementation gates. |
| 2026-11-22 | Draft revision 0.2 ([#151](https://github.com/DeloneCommons/pyvoro2/issues/151)): post-G0 foundation-first refinement adds future P0, tentative F1-A/B/C units, mandatory C4 analysis/disposition and separate G1 admission reviews; preserves parallel tracks and all implementation/release approval boundaries. |
| 2026-11-27 | Draft revision 0.3: record P0/A1/A2 completion, propose bounded R/S/P work and independent F2 query safety, condition reducer integration on demonstrated need, and scope C2–C4 around the selected G1a contract. Existing ADRs, safety requirements and issue-level approval remain in force; no release scope selected. |
| 2026-11-28 | Draft revision 0.4: reconcile accepted F1-A status; prioritize bounded locate safety and ghost independence/initialized identity before G1a contract selection; retain conditional B/C implementation and mandatory C4 disposition; queue inverse work after G1a with reprioritization allowed. Clarify required local boundary evidence versus optional global assembly. Individual implementation scopes and release commitments remain separate. |
| 2026-11-28 | F2-A1 independent acceptance review at `c056c9b3` (PR #171): no Blocking or Important production finding, documentation-only closure; retain conservative early-exit refusal and measured overhead as accepted limits. F2-A2 (#170) follows integration. No change to Draft 0.4 sequencing, other capability decisions or release scope. |
| 2026-11-29 | F2-A2 independent audit at `0e076d9` and targeted I1 closure review at `d68bf2c` (PR #172): independent ghost lifecycle and initialized identity, R1/I1 shared insertion admission, documented limits; G1a-D0 follows integration. No new ADR, change to Draft 0.4 sequencing or release scope. |
| 2026-11-29 | Draft revision 0.5: G1a-D0 completed, ADR 0035 selects unified partial attribution and both references; two implementation packages, including the narrow upstream insertion correction; pre-v0.9.0 API freedom and no legacy-only attribution layer. No production implementation or release commitment. |
| 2026-12-02 | Proposed revision 0.6: record G1a acceptance/integration through PR #175; propose ADR 0036, bounded G1p research and conditional selectable-work/shared optimization, prioritize G1b and I1 expressivity ahead of separate inverse performance I-P, preserve actual dependencies and release boundaries. Clarify deferred native lineage and common 2D/3D architecture assessment at G1b admission. |
| 2026-12-09 | Revision 0.7: issue #177 selects Python-only P2 and the practical order P2 → acceptance → P1 → acceptance → further shared-contact performance research → G1b admission/design. Preserve all G1a semantics; no P1 API, compiled kernel, native lineage, new G1b mathematical dependency, release scope or acceptance is authorized. |
| 2026-12-09 | Revision 0.8: #179 selects P1 after accepted P2: products, derivation, immutable lifetime, consumer migration and bounded finite specialization. P1 acceptance and further shared periodic acceleration remain separate; no release scope/milestone or G1b implementation is activated. |
| 2026-12-09 | Revision 0.9: record P1 independent acceptance at `9a111307`, final compatibility/test delta at `e2352632` and integration at `5b34f8f0`; preserve historical measurement pins. D1/NL-D0 research is complete and published in #181/#182. Select only P3 exact preparation/reuse under #181, then independent acceptance, stop this performance campaign, and proceed to G1b admission/design and an explicit maintainer sequencing decision. Native-lineage production scope and earlier/later placement remain open; no new unconditional dependency, release scope or milestone. |
| 2026-12-10 | Revision 0.10: record P3 independent acceptance at `9fd17c19`, tree `fa7bd6b6`, integration at `3cfbb945` through #184 and closure of #181 and the selected shared-contact performance campaign. G1b-D0 admission research is complete; select established-input G1b first with a common initial 2D/3D architecture and a clean future native-provider boundary. Prefer separately scoped native lineage after G1b and before realization-heavy inverse development, preserving I0/I1 independence. Public result, metric and failure-policy choices and both production implementation scopes remain unapproved; no release scope or milestone. |
| 2026-12-10 | Revision 0.11 recorded approval of the bounded result lifecycle/public API and consumer correction under #186 before G1b. Independent acceptance was pending at that revision. G1b, native lineage, performance and release boundaries were unchanged. |
| 2026-12-13 | Revision 0.12 records lifecycle acceptance and integration through #187, the published G1b-D0 evidence, the established-input G1b contract under ADR 0029 and deferred #188 reassessment after G1b acceptance. Preserve #182 sequencing and inverse independence. No implementation or release scope is activated. |
| 2027-01-01 | Recorded two [deferred separator checks](#separator-validation-backlog) from the review of [#247](https://github.com/DeloneCommons/pyvoro2/pull/247). Revision 0.12 sequencing and release scope remain unchanged. |

Package 2 closure: [PR #175](https://github.com/DeloneCommons/pyvoro2/pull/175)
received independent acceptance at `9029ac86` and was integrated into `dev` as
`b73c0bd`. Its scoped G1a acceptance does not approve G1b, new inverse semantics
or a release. The post-G1a dispositions above retain separate scope and review
boundaries.
