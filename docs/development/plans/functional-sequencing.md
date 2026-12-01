# Functional research and implementation sequencing

- **Status:** Draft — G0/P0 and G1a-D0 research complete; F1-A and bounded F2-A1/A2 accepted and integrated;
  G1a design accepted in [ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md), package 1 accepted; package 2 implemented pending independent integrated acceptance.
  Release scope and other implementation gates remain separate
- **Plan revision:** 0.5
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
remain technically independent. The current queue below prioritizes bounded
query corrections and G1a before inverse work, without reconstructing the historical v0.9
qualification machinery or forcing a premature public API.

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
| **G1a — derived image-qualified adjacency** | G1a-D0 completed; one optional reciprocal-first + complete one-sided partial attribution product across all current compute families, both references. | [ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md); package 1 native evidence/insertion correctness, package 2 common engine/API/consumer migration and integrated acceptance. |
| **G1b — optional global periodic complex** | Candidate restricted face-first observed-complex assembly with oriented incidence/winding; no invented missing facets or zero shifts. | Requires a separate G1a→G1b admission review and explicit implementation approval; assess face cycles, reciprocal polygons, transport and V/E/F/C attachments. Contacts alone do not establish these. |
| **I0 — inverse correctness first** (R-I05, R-I06) | Reproduce historical final-state, hard-feasibility, affine-residual and numeric-diagnostic failures on the *current* v0.8-based source, repair only confirmed defects with independent oracles. | Currently queued after G1a, with reprioritization allowed. Technically independent; necessary before expanding unstable result semantics. |
| **I1 — algebraic inverse model/API** (R-I01–R-I03) | Independently review observation, mismatch, hard-bound and penalty spaces; row bounds/applicability and shape-parameter candidates, with source-row identity and zero-strength semantics. | Can design independently after relevant I0 baseline review. Each model/API change needs a separate contract and tests. |
| **I2 — realization-aware facade** (R-I04) | Design a normal high-level workflow over fitting, actual contacts/images, final-state and outer termination while retaining appropriate advanced/experimental controls. | Requires reliable G1a contact semantics and validated inverse state; does **not** require full G1b. |
| **U — upstream Voro++ triage** (R-O02a/b, R-O03) | Per-defect comparison against pinned upstream dev; selected upper-block insertion fix in package 1. A separate review of small upstream corrections is a candidate, not required work. | ADR 0028; no blanket backport or vendor migration. Other changes need concrete evidence and approval. |

**Completed A3 integration:** R → S → P, followed by the accepted F1-A
composition review. S did not mathematically require P, and no A3 unit
required B1.

**Dependencies toward G1a:** F1-A and bounded F2 corrections are integrated.
G1a-D0 has selected the concrete contract in [ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md).
B1 is deferred, C1 independent, C2/C3 required in package 1, and C4's required
disposition is the G1a-specific private complete box enumerator in package 2.
G1b is optional and has a separate admission review.

F2 API work, I0/I1 and per-defect upstream triage remain independent; I2 needs
G1a and validated inverse state, not G1b.

### Current implementation priority

1. **Completed:** G0/P0, F1-A, bounded F2-A1/A2 (#171/#172; integrated at
   0c67d025), and G1a-D0 design reassessment. See ADR 0035 and its linked
   research record.
2. **Package 1 — accepted:** native evidence, ordinary insertion correction
   and mandatory population checks are integrated at `a0865791` (PR #174).
   The independent audit accepted the native evidence needed by G1a.
3. **Package 2 — implemented, acceptance pending:** the common reciprocal-first
   and complete one-sided engine, exact transport, immutable public table and
   consumer migration replace obsolete attribution paths. Independent integrated
   review of `680bd6b` concluded "ready after targeted corrections" and confirmed
   the core engine. PR #175 addresses stable consumer association, structured
   in-place normalization, coherent finite mappings, exact reciprocal reuse,
   duplicate issue information and realization tolerance forwarding. Focused
   independent closure acceptance remains pending; implementation does not
   announce a release commitment. Near-symmetric tolerance failures, exact planar
   degeneracy and material exact-arithmetic cost remain documented limits.
4. Queue I0/I1 and subsequent I2; reprioritize for concrete correctness or
   consumer needs. G1b remains separately selected optional work, including
   partial assembly as its eventual contract permits.

The research note linked by ADR 0035 preserves mathematical and empirical
justification and acceptance groups. Issue-level scopes and review track
implementation; no intermediate public feature per container, separate
compatibility engine or new release gate is required. No optional G1a
geometry capture for plain compute. Preserve the observed/source-completeness
distinction. Existing F2 admission, remote-query recovery and richer query
metadata remain distinct responsibilities.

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
C4's mandatory analysis is complete: implement the G1a-specific exact
Cartesian-box translation enumerator in package 2, not a standalone public
search primitive.

### Stage reviews and G1 admission

F1→G1a design admission is complete; review actual native capture and
insertion correctness before the engine. Integrated acceptance tests the
selected directed and reciprocal predicates, candidate completeness and
explicit exhaustion, both references and partial-result consumer behavior
across the entire 2D/3D matrix. Reuse the G0-P1 star and omitted-source-facet
negative controls. No extra historical qualification framework.

The separate **G1a→G1b admission review** must establish the stronger
vertex/edge/face attachment, unique slot correspondence where required,
coherent integer transport, incidence and winding conditions. Future
partial unification should preserve verified unrelated correspondences;
contact labels alone do not prove global equivalence. G1b remains
optional and separately approved. Source diagnostics remain optional.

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

## Inverse development after G1a in the current queue

I0/I1 remain technically independent of G1a. Their placement after G1a is a
revisitable priority choice, not a reason to ignore a newly confirmed serious
inverse defect or a claim that the historical problems have been fixed.

Separate **algebraic inverse contracts** (observation graph, row policies,
penalties and final fitted state) from **geometric realization** (actual
image-qualified contacts). Reproduce R-I05/R-I06 counterexamples on the
current source before importing historical fixes or broadening the model.
Design R-I01–R-I03 with explicit units, row identity, coefficient/measurement
transforms, zero-confidence and zero-strength behavior, and transparent solver
limitations. The realization-aware facade may become a stable callable
interface only after its final-state and contact-status semantics are reliable;
a stable API does **not** promise universal active-set convergence.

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
  explicitly distinguish verified, estimated/approximate and unavailable
  information as its eventual contract specifies.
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

1. Implement and independently review package 1, including the narrow upstream
   insertion backport and mandatory primary presence. Preserve ADRs 0030–0034
   and accepted F2 safety; no general native hardening prerequisite.
2. Complete independent integrated acceptance of package 2 under [ADR 0035](../decisions/0035-unified-observed-boundary-attribution.md) without treating implementation as acceptance.
3. Keep B1, C1, local-projection refinement, broader F2 metadata/queries,
   and other per-defect upstream work independently scoped. Revisit only
   for justified need; G1b requires its own scientific contract.
4. Queue I0/I1 and I2 after G1a; allow reprioritization for concrete defects.
5. Only after feasibility and downstream needs are clearer, choose actual
   v0.9 release scope, milestone and deferred work.

## Non-goals

No immediate implementation approval for a global periodic complex, certified
native clipping, solver rewrites, new inverse observation families, persistent
trajectory engine, new domain/backend families, wholesale upstream-`dev`
migration, unconditional Voro++ vendor patching or renewed release promises.
Prescribed cell-measure and mixed separator/measure inversion remain
post-1.0 research possibilities, not gates for this plan.

## Record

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

Package 2 correction status (2026-12-01): the integrated audit confirmed the
mathematical engine and selected targeted acceptance corrections. Those changes
are implemented, pending focused independent closure review. G1b and I0/I1 scopes
are unchanged; no release acceptance follows from implementation.
