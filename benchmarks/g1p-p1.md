# G1p-P1: selectable immutable contact evidence

Implementation under [issue #179](https://github.com/DeloneCommons/pyvoro2/issues/179).
Independent Pro acceptance is pending. This report does not claim integration,
release approval, a new periodic identity algorithm or source-diagram completeness.

## Revision and provenance

- Live remote `dev` was verified through both GitHub and `git ls-remote` as
  `27d4b7a01d092d2a8c47b534ff1a16c826a553cd`, the accepted P2 integration. No
  intervening changes. The supplied checkout and cached `origin/dev` were older;
  the feature branch was explicitly reset to the fetched accepted SHA before edits.
- Production implementation: `c5159eb0d1d85ca873eac94c5ace3fd875316a59`.
  Measurement/audit tooling and status alignment: `475193c8fef493387f1d106bdcde7630c0930bd6`.
  Private P2 package-initialization correction: `e36679e` (final differential audit).
  Subsequent commits record evidence/documentation only; the PR identifies final
  HEAD. Raw evidence pins every changed production module's SHA-256, native/build
  sources, interpreter, NumPy, CPU, affinity and environment.
- Fresh standard editable Release installation using GCC/G++ 14.2.0,
  `CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install -e ".[all]"`.
  No native/vendor/build/dependency changes, source transformation or donor binary.
  P1 and privately loaded, verified P2 Python use the same loaded extensions:
  `_core`: `526037667f008d4f542de379043ed758635f6799c631a67204fde2f7662ed6a1`;
  `_core2d`: `65eda67ee0e694bd6b91efbe6524fa91262a1aaaf1f91aceffec4ec63e35aae6`.
  These equal the hashes in the accepted P2 report.
- Supporting D0 archive SHA-256:
  `e2ed3a3e6e9e389927c8fc5f6cb8889e8e2620ce9c36dd8cd751735b88394be6`.
  D0 is mathematical/empirical evidence; #179 selects implementation scope.

## API and consumers

Both dimensions replace `return_contacts` directly with `contacts=None | "retain"
| "identity" | "reciprocal"` and independent `boundary_measures=False`. The full
replacement is `contacts="reciprocal", boundary_measures=True`. No alias, second
engine, new dependency or public configuration object. Existing `contact_tol`
meaning, unrelated flags/defaults and raw/structured return shapes are preserved.
Explicit contact/measure requests require structured output; implicit diagnostics
preserve raw output shapes. Raw geometry flags do not limit required private capture.

| Consumer/request | Actual information and execution |
| --- | --- |
| Plain local cells, cell volume/area, visualization | No optional capture, attribution or boundary scalars. |
| Retain only | Immutable evidence and policy; no table, owner preparation, search or scalars. |
| Measures only | Directed local exact measure kernel; no owner predicates, candidates, walls, reference transport or correspondence. |
| Identity | Established images/walls in both references; exact zero classification without scalar rounding. Finite singleton proof; periodic accepted shared schedule. |
| Reciprocal | Identity plus mutual whole-boundary correspondence and unique slots where established; measures remain independent. |
| Compute diagnostics | Identity+reciprocal, without measures unless explicitly requested. Existing severity is unchanged. |
| Normalization | Finite vertices need none; periodic vertices/topology need consumed anchor/wall classification. Optional shared checks require available reciprocity and never derive it. |
| Local properties | Reuse requested scalars, otherwise compute the local exact scalar on capture; identity only for adjacent-site/connector descriptors. |
| Inverse Boolean realization | Complete effective identity accounting before absence, other-image or unaccounted conclusions. Scalars only when consumed; diagnostics promote reciprocity. No-cells internal calls suppress unused raw geometry. |

`derive_contacts(product=None, *, measures=False)` on a result/table explicitly
returns an immutable `BoundaryAttribution` with unioned `products`. An already
satisfied request may return self. `require_contacts` only checks table availability
and fails on pure retain. `has_contacts` includes measures-only and says nothing
about coverage; `has_periodic_shifts` still needs complete periodic anchor attribution.
Keys/coverage require the selected product; unrequested raises except `is_complete`
returns False. Empty tables follow the same gate. `slots=True` implies reciprocity;
verified walls are exempt, and a unique mate may have no unique slot map.

Intentional incidental-field changes: implicit diagnostics no longer materialize
boundary measures; planar normalization does not materialize reciprocity by default;
retain/measures-only raw projections expose no established native-label identity.
Unknown/unrequested identity-dependent property descriptors remain None. Full
explicit requests preserve P2 row fields, measures, issues and work counts.

## Semantics, implementation and association

One `ContactCapture` holds existing immutable `NativeEvidence` and the validated
original tolerance. Results, derivatives and raw associations share it; no whole
raw-cell snapshot, persistent proof cache or global registry. Captured raw boundaries
retain original occurrence IDs. A selected derivative is accepted only with the
same handle, original membership, owner/domain, consistent original annotations
and unchanged geometry actually consumed. Reordering/subsetting is harmless;
foreign equal-ID/equal-array captures and stale geometry/projections refuse.
Normalization output views remember their selected derivative without replacing
earlier projected annotations. Explicit annotation helpers retain their mutation
contract. Deliberately detached raw rows cannot acquire identity from a derivative.

Derivation never runs native compute, generator preparation or insertion, and
never reads mutable raw geometry or backfills annotations. Earlier result/table
state is unchanged. New work cannot silently replace an established identity:
conflicts raise an invariant error, while unavailable stronger proof preserves
weaker established fields. Measures are reused. Deepcopy/same-version pickle
preserve shared capture relationships. A capture survives deletion of its result
while a derivative owns it, and becomes collectible after its last owner is gone.

The exact measure kernel now exposes its integer squared numerator/denominator
before binary64 rounding. Identity classifies exact zero without materializing
and discarding a scalar. Positive underflow/overflow remains positive geometry
with an unavailable requested measure, distinct from zero and unrequested None.
P2's rounded measure formula, predicate arithmetic, orientation, eligible labels,
wall rules, tolerances, transport and full search accounting are unchanged.

For finite identity the only permitted lattice coefficient is c=0. Each eligible
owner costs one logical probe; zero-self is excluded and the full directed predicate
still checks rank, slab, support, strict witness and projected validity. Walls and
reference transport retain their exact rules. There are no mate probes or lattice
prefixes. Budget exhaustion remains incomplete, never an identity or absence claim.
These work counts describe the cheaper proof, not P2's reciprocal-first schedule.
Periodic identity retains that accepted schedule, including complete independent
endpoint alternatives, joint two-root resolution and full one-sided fallback.
Unrequested public mates/slots and missing-correspondence reasons are omitted;
actual exhaustion and unresolved identity reasons remain inspectable.

## Reproducible validation

The full local suite passed **4,903 tests, 13 skipped**. The subsequently expanded
P1 module passed **87 tests**, including six additional lifetime/inverse/local-scalar
controls. Skips are optional independent-wrapper or explicitly inapplicable
container/dimension cases. Four changed notebooks were executed; all eight passed
clean-kernel validation, and committed exports are synchronized. Lint and the
strict Zensical build passed. Local logs and commands are retained with the evidence.
Remote CI is recorded in the PR; local checks do not imply a remote pass or acceptance.

`validate_contact_products.py` loads the actual unmodified P2 package privately,
requires its exact accepted SHA and clean tracked sources, checks shared
production/native/build inputs, and verifies candidate source imports. Both versions
consume each identical evidence object and tolerance/budget. Full comparisons
serialize every old dataclass row field in original occurrence order (including
local pools), indexed/cell views, both graphs, reciprocal graph selections,
incomplete order, strict-check messages and completeness. Evidence ownership and
pickled bytes are checked before/after. Product checks compare every established
anchor/effective identity and wall; omitted mates/scalars are not regressions.
The extra identity pass is omitted only inside the test counting precisely one
engine call; its full comparison remains and its square capture is covered elsewhere.
Work-elimination tests run separately without a differential wrapper deliberately
adding work.

The final differential run passed **4,692 tests, 13 skipped**, recording **1,084
attribution calls and 49,377 occurrence comparisons**. Of these, **822 full fresh
calls / 35,988 occurrences** received complete row/view/error/work signatures;
selected products and two upgrades received the product-specific comparisons.
Every fresh full call except the explicitly isolated call-counter test also
received the additional identity-preservation pass. Raw records include the test
node, requested products, tolerance, budget and full signature where applicable.
No mismatch remains. The initial counter-instrumentation failure was a harness
extra-pass interaction, corrected without changing production semantics.

Coverage includes both dimensions and all current domain/mask families, standard,
weights/radii, translated/reflected/triclinic frames, empty/hidden sites, actual
walls, multiple/nonnearest/self images, seed-zero ambiguity, two power roots,
independent endpoint alternatives, duplicate mates, subdivisions, exact invalid/zero
geometry, nonunique slots, tolerance boundaries, out-of-range measures, incomplete
search, failed effective transport and missing source facets. Independent analytic
and exact rational controls from P2 remain; P1 adds selection/union, empty product
gates, eager/deferred parity, strict flags, capture/policy lifetime, copy/pickle,
raw reorder/subsets/staleness/foreign captures, disabled raw output, implicit
consumers and actual Boolean inverse work. A translated property control confirms
local scalar equality even where recomputing from rounded world coordinates differs.
Inverse tests retain near-FCC refusal, zero-row refusal, scalar uniqueness and
forward-preferred reverse fallback. Solver/active-set behavior is unchanged.

## Paired performance and memory

Five measured rounds after one warm-up, shuffled paired order with seed 179,
one CPU (affinity 3), one BLAS/OpenMP thread, Python 3.12.14, NumPy 2.5.5,
Intel Xeon Platinum 8573C. GC runs before each call outside the timer and stays
enabled during it. No concurrent tests/builds; instrumentation and tracemalloc
run separately. Times below are medians in **milliseconds**. Every raw sample
and order is retained. The source loader verifies the exact accepted P2 checkout;
the same native binaries are used for both implementations.

All forward timings disable raw vertices/adjacency/faces/edges equally. Plain
includes preparation/native/structured result; retain adds capture/policy;
selected calls include capture, requested attribution and the structured result.
Deferred times begin with an already retained capture and include the sequence
identity → reciprocal → measures; add retain time for an end-to-end deferred
workflow. They deliberately expose repeated Python work rather than imply caching.

| Case | P2 full | P1 plain | Retain | Measures | Identity | Reciprocal, no measures | P1 full | Deferred |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Finite spatial 64 | 205.55 | 3.90 | 5.99 | 24.79 | 149.81 | 204.99 | 222.91 | 365.48 |
| Finite planar 64 | 52.81 | 1.50 | 2.39 | 6.17 | 39.70 | 50.07 | 50.93 | 91.99 |
| Periodic planar power 96 | 48.53 | 3.38 | 4.61 | 7.28 | 47.07 | 47.14 | 47.18 | 90.72 |
| Triclinic cloud 64 | 315.46 | 8.87 | 10.89 | 36.31 | 322.12 | 311.69 | 314.85 | 663.62 |
| Molecular 128 | 660.49 | 13.64 | 18.78 | 73.03 | 662.69 | 669.83 | 666.40 | 1398.43 |
| Near-FCC 32 (partial) | 178.83 | 5.76 | 6.35 | 18.64 | 177.64 | 178.46 | 176.54 | 357.18 |

Finite identity is 27.1% (spatial) and 24.8% (planar) faster than accepted P2 full
in this run. Isolating scalar policy, identity versus reciprocal **both without
measures** saves 26.9% and 20.7%, respectively. With measures enabled on both,
planar identity is 20.3% faster than full. Spatial full-call variance is discussed
below. Periodic identity is approximately tied with correspondence and sometimes
slower: this implementation makes no periodic identity speed claim. Measures-only
requests avoid almost all attribution cost.

Capture and attribution-only boundaries, on the same captured observation:

| Case | P2 capture-only call | P2 full attribution | P1 measure attribution | P1 identity attribution | P1 full attribution |
| --- | --- | --- | --- | --- | --- |
| Finite spatial 64 | 5.31 | 199.89 | 20.00 | 143.14 | 199.87 |
| Finite planar 64 | 2.23 | 48.70 | 4.00 | 37.12 | 49.63 |
| Periodic planar power 96 | 4.13 | 40.42 | 3.08 | 43.79 | 42.34 |
| Triclinic cloud 64 | 11.24 | 304.08 | 27.18 | 303.56 | 302.26 |
| Molecular 128 | 18.58 | 661.09 | 55.06 | 658.66 | 649.79 |
| Near-FCC 32 (partial) | 6.22 | 170.05 | 12.70 | 170.54 | 167.81 |

P2 capture-only is its existing private capture route; P1 retain also owns the
new public deferred policy handle. These are capture-inclusive calls, not native
execution alone; nested instrumentation supplies preparation/native/capture times
without mixing them into the quiet measurements.

The first spatial full-call median was 8.4% above P2 despite essentially identical
attribution medians, and the 5 ms near-FCC ordinary call differed by 0.67 ms.
A single focused recheck used nine measured rounds on these two fixtures, without
changing implementation. Both runs are retained, not replaced:

| Case | P2 plain | P1 plain | P2 full | P1 full | P2 attribution | P1 full attribution |
| --- | --- | --- | --- | --- | --- | --- |
| Finite spatial 64 | 3.65 | 3.68 | 208.17 | 208.78 | 204.54 | 200.22 |
| Near-FCC 32 | 5.34 | 5.09 | 180.91 | 177.37 | 177.71 | 172.08 |

The recheck found +0.3% for spatial full and -4.6% for near-FCC plain; the apparent
regressions did not reproduce. Other primary full-call differences ranged from
-3.5% to +0.9%; ordinary differences apart from near-FCC were at most 4.2%
(0.06 ms on planar finite). This supports no substantial ordinary/full regression
on these fixtures, not a platform-independent bound.

The recheck process completed both requested fixture measurements and comparisons,
then exposed an import-order error in its subsequent inverse step: the private
P2 loader had created an empty package instead of executing its real initializer.
Commit `e36679e` fixes only the audit loader to execute the unmodified P2 initializer,
including its normal planar initialization. The final differential audit and a
fresh direct inverse import/comparison with no preceding fixture pass using that
loader. The failed-process log and successful direct control are both retained;
its two complete nine-sample records remain valid. No production change or broad
optimization followed this timing investigation.

The actual Boolean inverse check consumes all 343 positive observed graph pairs
of the finite spatial fixture, requests no scalar/diagnostic/raw-cell output and
compares every public realization record to P2. Its five-round medians were
**152.90 ms P1 versus 209.58 ms P2 (27.0% lower)**. Instrumentation records one
native power computation, one capture, 64 owner preparations and 686 directed
checks, with zero scalar materializations, candidate enumeration or mate matches.
No solver/active-set change is involved.

Actual logical work and whole-boundary matching calls:

| Case | Occurrences | Identity work [reciprocal, local] | Full work [reciprocal, local] | Identity mate matches | Full mate matches |
| --- | --- | --- | --- | --- | --- |
| Finite spatial 64 | 765 | [0, 686] | [2744, 0] | 0 | 343 |
| Finite planar 64 | 362 | [0, 338] | [1014, 0] | 0 | 169 |
| Periodic planar power 96 | 276 | [828, 0] | [828, 0] | 138 | 138 |
| Triclinic cloud 64 | 990 | [3968, 0] | [3968, 0] | 495 | 495 |
| Molecular 128 | 2070 | [8280, 0] | [8280, 0] | 1035 | 1035 |
| Near-FCC 32 (partial) | 443 | [1286, 896] | [1286, 896] | 146 | 146 |

Across all six fixtures, plain has zero captures/attribution, retain has one
capture and zero attribution, and measures-only has zero owner/eligible/wall,
image-enumeration, identity-transport or mate calls. Identity and reciprocal
without measures have zero scalar materializations and zero `ldexp` rounding
calls; exact squared geometry is still classified. Full computes one scalar per
occurrence. Deferred has three Python attribution calls, zero native/capture/
generator-preparation calls, and one scalar per occurrence in its final step.
Adding measures to existing identity never repeats owner or candidate work.
Finite identity removes all mate matches and image enumeration. Periodic identity
retains actual joint work even though public mates/slots are unrequested.

Near-FCC remains partial: the full product preserves P2's 214
`incompatible_counterpart`, 44 `no_compatible_identity` and one
`missing_counterpart` reasons, with the same per-row search work and identities.
Omitting correspondence does not turn its unknown identities into absence.

Representative Python **live-at-return / peak KiB** (one separate tracemalloc
call per product; not deep object sizes or native heap allocation):

| Case | Plain | Retain | Measures | Identity | Full | P2 full | Deferred additional |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Finite planar 64 | 39.4 / 52.7 | 175.3 / 189.9 | 371.6 / 409.5 | 521.3 / 1040.1 | 587.8 / 1089.1 | 591.5 / 1088.6 | 519.6 / 1137.3 |
| Finite spatial 64 | 43.3 / 58.6 | 412.1 / 435.6 | 918.5 / 950.2 | 1423.0 / 3637.5 | 1667.2 / 3961.5 | 1670.7 / 3961.2 | 1490.4 / 4050.6 |
| Molecular 128 | 129.7 / 166.0 | 1069.7 / 1150.7 | 2177.9 / 2270.2 | 2903.4 / 9813.0 | 3003.8 / 9716.2 | 3008.3 / 9715.8 | 2551.5 / 9870.9 |

GC is enabled; live allocation is sampled immediately on return, before any
additional collection. Deferred columns exclude the already-owned retained
capture and describe additional allocations, so are not directly comparable to
whole-call total memory. Original serialized evidence sizes are 20.1 KiB (finite
planar), 64.4 KiB (finite spatial), 21.5 KiB (periodic planar), 84.9 KiB (triclinic),
175.6 KiB (molecular) and 38.2 KiB (near-FCC); pickle size is not resident memory.
Full memory is essentially unchanged from P2. Capture has a real intentional
retention cost, while pure retain avoids table/predicate storage. GC lifetime tests
in both dimensions verify that a derivative alone keeps its capture alive after
the result is deleted, and deletion of the last owner makes the capture collectible.


## Reproduce

From this PR's checkout, with a C++17 toolchain:

```sh
git worktree add --detach ../g1p-p2-base 27d4b7a01d092d2a8c47b534ff1a16c826a553cd
CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install -e ".[all]"
python -m pytest -q
flake8 src tests tools benchmarks examples
python tools/check_notebooks.py
python tools/export_notebooks.py --check
zensical build --clean --strict
python benchmarks/validate_contact_products.py --baseline ../g1p-p2-base \
  --output ../g1p-p1-validation/differential.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
# Select a permitted CPU on your host; 3 was used for the recorded run.
taskset -c 3 python benchmarks/benchmark_contact_products.py \
  --baseline ../g1p-p2-base --output ../g1p-p1-validation/timings --repeat 5
# Focused recheck used for the two initial timing outliers:
taskset -c 3 python benchmarks/benchmark_contact_products.py \
  --baseline ../g1p-p2-base --output ../g1p-p1-validation/recheck \
  --repeat 9 --case spatial-box --case nearfcc
```

[Raw evidence](results/g1p-p1/) contains every timing sample and execution order,
per-product work/call instrumentation, Python allocation figures, verified source
manifests, same-capture full rows, original captures and validation logs. Check
`SHA256SUMS` from that directory. The scripts regenerate captures from deterministic
fixtures; inspect only trusted archived pickles. A different native compiler or
platform may change captured observations and should be reported separately from
paired Python equivalence on one capture. Historical [P2 evidence](g1p-p2.md) and
its measurements remain unchanged; its old harness is runnable from that source.

## Limits and deferred work

Periodic identity still performs useful joint work internally and has no mandatory
speed target. Explicit later reciprocal derivation can repeat Python search, trading
latency for smaller upfront work/storage; it is not a persistent proof cache.
Capture has a lifetime/memory cost when deliberately retained, including references
from raw records. Tracemalloc excludes native heap allocations. Timings use disabled
raw geometry flags equally for ordinary/full forward comparisons; they are local
engineering evidence, not universal promises or CI timing gates.

No approximate identity semantics, unchecked label mode, new periodic identity
schedule, identity-quick public mode, native lineage, compiled kernel, new dependency,
source reconstruction, global complex or inverse convergence redesign. Future shared
periodic acceleration requires the next separately scoped investigation after
independent P1 acceptance. Partial observed accounting and source-completeness limits
remain; this implementation does not repair or relabel difficult near-symmetric cases.
