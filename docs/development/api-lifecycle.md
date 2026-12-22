# API lifecycle and compatibility

This policy defines what pyvoro2 means by a stable, provisional, experimental,
compatibility-only, deprecated, or internal interface. It applies not only to
Python imports and signatures, but also to defaults, result schemas, documented
record keys,
units, orientation conventions, and scientifically meaningful semantics.

The policy is intentionally stronger than “the name still imports.” Numerical
and geometric meaning are part of the API.

## Lifecycle categories

| Category | Intended use | Compatibility expectation |
|---|---|---|
| Stable | Recommended public API | Normal caller behavior is preserved or changed through deprecation |
| Provisional | Public API undergoing downstream validation | Deliberate pre-1.0 refinement is possible with migration guidance |
| Experimental | Opt-in research functionality | Scope and limitations are explicit; schemas and algorithms may evolve |
| Compatibility-only | Older public paths retained during migration | Kept working and tested, but not presented as the preferred entry point |
| Deprecated | Transition marker applied to a public surface with a replacement | Removal or incompatible change follows the documented horizon |
| Internal | Implementation details | No compatibility guarantee |

### Stable

A stable surface is documented, tested, and covered by compatibility policy.
Changes should preserve normal caller behavior or follow the deprecation process.

Stable does not mean that every implementation detail is fixed. Backend,
algorithm, and performance changes are allowed when documented numerical
semantics and result contracts are preserved.

### Provisional

A provisional surface is public and documented because downstream testing is
needed, but refinement before 1.0 remains possible. Breaking changes require an
issue, changelog entry, migration notes, and a deliberate release decision.

### Experimental

An experimental surface supports active research. It may have limited domain
coverage, weaker convergence guarantees, or a changing result schema. It must be
explicitly labelled in documentation and should normally require an opt-in
namespace, flag, or class.

Experimental functionality must still fail honestly and return structured
diagnostics where practical.

### Compatibility-only

A compatibility surface exists to keep older callers working while new code is
directed to a preferred API. It is tested, but documentation may contain only a
migration summary rather than full new-user guidance.

### Deprecated

Deprecation is a transition state that can accompany a stable, provisional, or
compatibility-only surface. A deprecated surface must have a replacement, a
migration path, and a removal or review horizon. In v0.7 the deprecated routes
are also compatibility-only.

### Internal

Internal modules and names are not covered by compatibility promises. A leading
underscore is one signal, but the decisive criterion is whether a name is
included in public documentation or exports.


## The v0.7 stabilization and v0.8 cleanup boundary

v0.7.0 established the stable/provisional boundary for:

- forward domain and site input;
- forward standard and power computation;
- direct weight-first power computation;
- one common `TessellationResult` contract for spatial and planar compute;
- explicit raw output through `output='cells'`;
- the canonical separator-observation workflow under `pyvoro2.inverse`;
- global gauge and disconnected-component-offset reporting;
- a bounded v0.7 compatibility period for `pyvoro2.powerfit`, broad top-level
  separator exports, and historical result switches.

The [v0.8 API inventory](api-inventory.md) assigns these categories to concrete
names, return routes, record schemas, defaults, and scientific semantics in the
current tree. The v0.8 cleanup removes the bounded compatibility layer and
retains the v0.7 stable/provisional boundary for canonical APIs. No
compatibility-only or deprecated route remains in the current v0.8 public
namespace.

The reboot retains the implemented v0.8 lifecycle categories.
[ADR 0027](decisions/0027-v0.9-reboot-from-v0.8.md) supersedes ADR 0017's
future release sequence without reviving ADR 0006's earlier sequence.
`0.9.0.dev0` alone does not promote any API or approve numerical changes.
Future stabilization scope and release targets require separate approval.

## A1 user-coordinate surface (accepted contract; provisional API)

Issue [#155](https://github.com/DeloneCommons/pyvoro2/issues/155) and reviewed
[PR #156](https://github.com/DeloneCommons/pyvoro2/pull/156) established the
accepted F1-A1 contract. The four 3D `PeriodicCell` methods remain
**Provisional** under the API lifecycle policy:
`cart_to_fractional(points)`, `fractional_to_cart(fractional)`,
`wrap_fractional(fractional, *, return_shifts=False)` and
`wrap_cart(points, *, return_shifts=False)`.

Their exact user-basis decisions, rounded owned views and operation-level range
failures are specified in the [domain reference](../reference/domains.md) and
[accepted ADR 0030](decisions/0030-exact-user-lattice-and-native-admission.md).
Construction now admits exactly nonsingular finite binary64 rows of either
handedness; the old numerical rejection/warning policy moves to native use.
This deliberate compatibility change does not broaden native or private
periodic-image admission. The v0.8 inventory remains a historical baseline;
this section records the added surface without rewriting that inventory.

## A2 native frame and signed 3D admission

Issue [#159](https://github.com/DeloneCommons/pyvoro2/issues/159) extends the
native `PeriodicCell` adapter and the fully periodic 3D exact image kernel to
both handedness signs. It replaces the frame with qualified QR and preserves
directed Cartesian face/adjacency reporting under reflections. Existing public
signatures, image coefficients and the exact A1 methods retain their meaning;
planar and partial-periodic admission is unchanged. Numerical/native refusal
conditions remain independent of exact user-lattice validity. The narrow
[ADR 0031](decisions/0031-qualified-native-periodic-qr-frame.md) is Accepted
following independent Pro review and R1 closure; ADR 0030 remains the accepted
historical A1 contract.

## A3 remapping, source references and stable preparation

The accepted R/S/P units deliberately refine numerical behavior while retaining
existing public signatures and result forms:

| Decision | Implemented compatibility boundary |
|---|---|
| [ADR 0032](decisions/0032-native-primary-remapping.md) | Exact decisions on represented native-remap operands, rounded-upper endpoint handling, nonoverlapping snap bands and checked final int64 shifts, including when shifts are not returned. Some previously admitted numerical inputs now refuse. A1 exact user wrapping keeps its separate contract. |
| [ADR 0033](decisions/0033-source-connectors-and-realization-reference.md) | Separator connectors refer to original source points and source-row shifts. Re-resolve cached observations made under the former remapped reference. Realization diagnostics transport labels through a checked same-operation numerical reference; raw cell labels retain their anchor-relative meaning. |
| [ADR 0034](decisions/0034-stable-source-lifting.md) | Inserted `PeriodicCell` generators and Cartesian remap helpers remove exact source lifts before projection. The composite need not equal separately rounded helper calls. Exact-translation covariance is conditional on the same frame/epsilon and admission; projection, snapping and reporting limits remain. |

F1-A acceptance does not promote provisional helpers, certify exact
source/native equivalence, or qualify arbitrary uninserted `locate` queries.
The [domain guide](../guide/domains.md#backend-primary-remapping-helpers),
[duplicate reference](../reference/duplicates.md) and
[operation restrictions](../guide/operations.md#current-locate-query-restriction)
describe the current caller consequences. ADR 0035 selects G1a reference,
evidence and failure semantics; package 2 implements them with independent
acceptance through PR #175. Algorithms may change while those semantics are kept.

## Bounded F2 query and insertion corrections

F2-A1 ([PR #171](https://github.com/DeloneCommons/pyvoro2/pull/171)) adds
conservative native arithmetic admission for uninserted locate queries.
Admitted queries retain their existing numerical path and reporting; inputs
that cannot establish safety can now raise instead of reaching native search.

F2-A2 ([PR #172](https://github.com/DeloneCommons/pyvoro2/pull/172)) makes
spatial ghost queries independent through ordinary initialized insertion in
fresh containers. Both dimensions reserve native `INT_MAX` for the ghost;
public record IDs and result schemas remain unchanged. The reserved marker,
seed labels and legal external IDs do not establish complete typed boundary
identities. Spatial missing insertion raises rather than reporting geometric
emptiness. The shared R1/I1 insertion correction also conservatively refuses
uncertain further native remapping when fully periodic spatial insertion has
possible duplicate partners, including persistent-only compute and locate.
The duplicate floor, preparation, public signatures and accepted F1 reference
conventions are unchanged.

See the [shared insertion admission](../guide/operations.md#fully-periodic-spatial-insertion-admission),
[locate restrictions](../guide/operations.md#current-locate-query-restriction)
and [ghost semantics](../guide/operations.md#independent-queries-empty-cells-and-legacy-labels).
These are intentional bounded correctness/safety changes, not universal
native qualification, complete insertion history, or approval of a new contact
contract or weight-first query API.

## Pre-v0.9.0 development interval

The maintainer-approved policy in [ADR 0035](decisions/0035-unified-observed-boundary-attribution.md)
allows materially justified, issue-scoped API changes on the unpublished
v0.9 development line without mandatory compatibility aliases, warning
periods, adapters or duplicate algorithms. This is a bounded exception to
the normal transition presumption of ADR 0003, not permission for gratuitous
breakage. Existing scientific contracts, input/native safety and scope
approval still apply unless specifically revised. Document the reason,
actual changed signatures and semantics, migration or replacement (where
available), tests, examples and release notes with each implemented change.
Do not preserve old behavior solely to maintain legacy compatibility when
that adds complexity or compromises the selected product.

The exception ends at publication of v0.9.0. Thereafter use normal
compatibility and deprecation policy; later deliberate correctness changes
still require explicit justification. Lifecycle categories continue to
describe actual supported surfaces throughout development. No v0.9 release
date or scope follows from this policy.

G1a package 2 implements unified attribution and partial-result semantics on
this branch. The integrated audit and independent closure reviews accepted the
engine, consumer, normalization, exact-reuse and final validator corrections
through PR #175. `return_contacts` and
`contact_tol` replace all former face/edge shift request, fixed-search, bypass,
repair and shift-tolerance options without aliases. Explicit contacts require
structured output. Planar ghost shift options and normalization identity
bypasses are removed. Diagnostics no longer expose a second plane/line matching
tolerance policy; edge properties no longer discard tiny lengths. See the
[complete migration and reference meanings](../guide/periodic-contacts.md).

`match_realized_pairs` and `solve_self_consistent_power_weights` now expose the
keyword-only `contact_tol=None` override used by compute. The active-set wrapper
forwards it to every intermediate and final realization. Default, exact-zero and
explicit finite nonnegative distance semantics remain identical to compute, and
complete effective observed identity coverage remains mandatory. Raw attributed
consumers support boundary reordering but reject stale consumed geometry or
foreign evidence. Normalization may retain reciprocal occurrences separately
when their vertex IDs or lattice shifts differ, and refuses finite-coordinate
reconstructions beyond its own tolerance; it does not certify G1b topology.
Ordinary normalization validation accepts those separate representations.
The existing shared vertex-set/shift and incidence options now default to
`False`; callers needing those checks must select them explicitly. Their counts
and descriptive statuses are `None` when unchecked or inapplicable. Strict
validation raises on errors under the selected checks, without automatically
requiring shared correspondence. This intentional pre-publication change removes
the inherited unconditional shared-representation requirement; no compatibility
mode is added. See the normalization validation reference for diagnostics.

## G1p-P1 selected product migration

[Issue #179](https://github.com/DeloneCommons/pyvoro2/issues/179) selects the direct
replacement of `return_contacts` with `contacts=None | "retain" | "identity" |
"reciprocal"` and independent `boundary_measures=False` in both compute APIs.
The former full request is `contacts="reciprocal", boundary_measures=True`.
Result/table `derive_contacts(product=None, *, measures=False)` explicitly adds
products on immutable same-operation evidence. Table `products` and `slots=`
coverage gates make requested information explicit. Normalization helpers accept
an optional authoritative `contacts=` derivative. No compatibility alias is kept.
These provisional development APIs follow the same bounded policy as G1a.
[ADR 0036](decisions/0036-selectable-contact-evidence-and-verification.md) records
the accepted contract, independently accepted and integrated through
[PR #180](https://github.com/DeloneCommons/pyvoro2/pull/180). This does not promote
the provisional APIs to stable or activate a release.

## Result lifecycle consolidation (#186)

The approved pre-release correction makes result derivation publish cumulative
immutable products; table derivation remains detached. `has_contact_evidence`
distinguishes omitted capture from retained-only evidence. Captured structured
raw records replace projected adjacency with `native_label` and `occurrence`.
Pass the result to consumers, or an explicit same-capture table with extracted
lists. Normalized wrappers own selection, and attached planar views are replaced
without rebuilding geometry during publication. Plain low-level labels, raw-only
implicit diagnostic projections and inverse returned-cell anchor projections
remain supported. See [migration](../guide/periodic-contacts.md) and
[ADR 0036](decisions/0036-selectable-contact-evidence-and-verification.md#lifecycleprojection-supersession-2026-12-10).
The maintainer accepted this correction and integrated it through
[PR #187](https://github.com/DeloneCommons/pyvoro2/pull/187). The development
APIs remain provisional.

## Observed complex (#190)

The [observed complex](../reference/complex.md), its views and records,
`ComplexError`, compute's keyword-only `complex` request, and the result's
`complex` field and `derive_complex` method are provisional. The implementation
follows the [selected contract](g1b-observed-complex.md) and awaits independent
acceptance. Native lineage and release scope remain separate decisions.

Under [#195](https://github.com/DeloneCommons/pyvoro2/issues/195), the
provisional cell sequence and top boundary rows align with all input sites.
`g.cells.by_id(k)` replaces `g.cell_for_site(k)`. `g.site_ids` and
`g.empty_mask` replace the active-only `g.cell_site_ids` export. See the
[migration example](../guide/observed-complex.md#find-a-cell-by-input-row-or-external-id).
Lower representatives and metric witness ties also use input rows. This
can change lower IDs, orientations, zero images and rounded reporting
outcomes relative to the earlier development convention. The public
occurrence keys retain their external IDs.

[#205](https://github.com/DeloneCommons/pyvoro2/issues/205) replaces the
provisional face summaries with measurements of the shared ring and
distinguishes shared cell moments from original local measurements. The
[retired names](../guide/observed-complex.md#migrate-earlier-development-code)
have no compatibility aliases. Directed observations and contact product
selection retain their original semantics.

## Typed local cells (#198)

The [scoped pre-0.9 change](https://github.com/DeloneCommons/pyvoro2/issues/198)
replaces mutable structured cells with input-aligned local views, retires
direct result construction and reserves the individual geometry flags and
`include_empty` for `output="cells"`. The raw route keeps its existing
contract. Use `return_geometry=False` for reduced structured results and
`to_cells()` for editing. Local views and the checked observed-complex
walks remain provisional. See the [migration guide](../guide/forward/local-cells.md).
The earlier lifecycle descriptions document their respective revisions.

## What counts as a breaking change

Examples include:

- removing or moving a documented import without a compatibility path;
- adding a required argument;
- changing a default in a way that changes common results;
- changing accepted units, coordinate conventions, orientation, or periodic
  shift meaning;
- changing return type, field name, record key, or field interpretation;
- changing whether empty cells are omitted or represented;
- reordering outputs when order is documented or carries ID association;
- changing exception/status behavior on a scientifically meaningful failure;
- relabelling unidentified component offsets as uniquely determined values;
- silently switching between requested and nearest periodic images;
- changing numerical normalization in a reported metric without a new name or
  explicit migration note.

Performance improvements, internal refactors, and additional optional fields are
not breaking when documented behavior remains compatible.

## Deprecation process

Outside the bounded pre-v0.9.0 development exception above, for a normal stable API change:

1. document the preferred replacement;
2. keep an alias, adapter, or compatibility facade where practical;
3. add a warning when it is useful and not excessively noisy;
4. test the old and new paths;
5. add migration notes and a changelog entry;
6. retain the compatibility path for at least one minor release when feasible.

Correctness, security, or native-crash fixes may require faster action. Such
exceptions must be explicit in release notes.

Before 1.0, pyvoro2 may make a breaking change without a long deprecation period,
but it should still be issue-driven, documented, and accompanied by a usable
migration path whenever possible.

## Renaming and namespace evolution

ADR 0004 establishes `pyvoro2.inverse` as the canonical namespace and
`pyvoro2.inverse.separator` as the owner of separator implementation.
`pyvoro2.powerfit`, broad top-level separator exports, historical separator
aliases, `PlanarComputeResult`, and planar `return_result=` are
compatibility-only and deprecated for v0.7. ADR 0006 schedules—and issue #28
completes—their removal in v0.8.

Required practice:

- new guides use the canonical namespace and mathematical terminology;
- every removed historical name has a documented canonical replacement;
- v0.8 code and examples use only canonical imports;
- the explicit `output='cells'` route remains supported because it is current
  low-level API rather than a compatibility shim.

The five accepted canonical core names remain the primary class and function
definitions. The small `pyvoro2.inverse` surface is the preferred normal
workflow; advanced and experimental separator objects remain explicit under
`pyvoro2.inverse.separator`. The removed package, aliases, and planar selector
fail through ordinary import, attribute, or argument errors.

## Result schemas

Result objects and exported record dictionaries are scientific interfaces.
Their stability includes:

- field names and types;
- units and orientation;
- missing/empty representation;
- relationship to site IDs and periodic shifts;
- definitions of residuals, objective values, and summary metrics;
- whether a value is measured, fitted, derived, or selected by policy.

New optional diagnostic fields may be added compatibly. Removing a field,
changing its meaning, or changing a normalized metric requires migration
handling.

Where possible, results should expose plain-record export separately from rich
NumPy objects. This gives downstream packages a stable serialization boundary
without forcing internal storage details to remain fixed.

ADR 0005 establishes one common `TessellationResult` as the preferred default
forward return. Its outer structure should be immutable when straightforward,
but nested raw cell records are not promised to be deeply immutable. Mutability,
copying, and optional-data costs must be documented rather than hidden behind an
expensive wrapper.

## Numerical behavior and tolerances

Exact floating-point identity is usually not an API promise. Tests and docs
should instead specify stable invariants and tolerances appropriate to the
operation.

However, the following are semantic and require explicit review:

- gauge/component alignment policy;
- objective scaling and confidence interpretation;
- periodic image selection;
- empty-cell policy;
- connectivity and feasibility classification;
- residual and measure definitions;
- active-set termination/status vocabulary.

## Empirical algorithms and later inverse methods

An algorithm may be part of a stable public API without carrying a universal
convergence theorem. Stability promises supported inputs, meanings, return
schemas, status/failure semantics, and compatibility; it does not promise that
an iterative empirical method succeeds for every admissible problem.

The current realization-aware separator active-set workflow remains
**experimental**, as in the published v0.8 baseline. Any future promotion
requires separate approval backed by representative use, regression/benchmark
coverage, clear provenance, consistent final-state semantics, and structured
termination. Cycles, iteration limits, infeasibility, or numerical failure may
remain normal reported outcomes; promotion is not a convergence theorem.

Prescribed-cell-measure and mixed separator-plus-measure inversion are possible
research candidates only. Neither implementation, public API, architectural
relationship, release target, nor pre-1.0 inclusion is approved. Separate
mathematical analysis, representative use cases, validation strategy, and
maintainer approval must precede implementation. Lifecycle categories cannot
be assigned to nonexistent candidate APIs merely from historical plans.

## Downstream validation

chemvoro is an intended early downstream consumer. Evidence for any separately approved
stabilization effort should assess whether a
chemistry-facing package can:

- preserve atom IDs through forward and inverse workflows;
- compute directly from weights across the forward/query operations it needs;
- consume cells, measures, boundaries, and periodic shifts without private
  imports or representation-dependent correctness tuning;
- use ordinary nonperiodic, orthorhombic, and triclinic periodic geometries,
  including the accepted final orientation convention;
- interpret gauge and disconnected-component ambiguity correctly;
- run the supported realization-aware separator inverse workflow and interpret
  all structured termination outcomes;
- serialize fit and realization diagnostics;
- process repeated independent frames without relying on undocumented native
  state, while not implying a persistent trajectory API.

A downstream workaround based on private fields, manual backend-radius shifts,
or correctness-sensitive search tuning is evidence that the core API is not yet
stable.

## Reproducibility of archived research

The inverse-separator manuscript and archived experiments remain tied to
pyvoro2 v0.6.3. Later API changes do not require those experiments to be rerun
unless a change reveals a numerical or scientific issue affecting the reported
results.

Documentation may show a newer equivalent API, but the archived version and
paper-side environment remain the authoritative executable record for the
published numbers.

## Release audit

Before a stabilization or 1.0 release, follow the
[development workflow](development-workflow.md) and:

- inventory public exports and documented record schemas;
- label each surface by lifecycle category;
- verify migration aliases and warnings;
- run downstream integration examples;
- update guides, reference, changelog, and release notes;
- ensure experimental features are visibly marked;
- verify generated documentation and distributions.
