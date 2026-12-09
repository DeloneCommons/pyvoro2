# G1p-P3: exact operation-local contact preparation

Implementation evidence for [#181](https://github.com/DeloneCommons/pyvoro2/issues/181).
No public API, numerical policy, native code, search schedule, release scope or
milestone changes.

**Acceptance disposition (2026-12-10):** independently accepted at
`9fd17c197532b7958b9681f744a0dbe8b61c90c0`, tree
`fa7bd6b6d03ae514bf65642c07051d0bf59125e3`, and integrated through PR #184 as
`3cfbb945879427945c24edaa2a53fa69f579abff`. The
[published independent report and evidence](https://github.com/DeloneCommons/pyvoro2/pull/184#issuecomment-7562745932)
record no Blocking, Important or Minor production findings. Issue #181 is closed
and the selected shared-contact performance campaign is complete. Measurements
below retain their original implementation provenance; they are distinct from
D1 research and the later independent acceptance measurements.

## Source and runtime

- Implementation base: `ed744b4e41fdbe68e62020cf3f3f3896ac90a0ff`.
- Actual differential reference: accepted P1 integration
  `5b34f8f0cb53c8caf22cffaee7492de3ef26a3dc`.
- Published production/harness revision: `46bbeb3768886ae597359cf1a82ceaa148b7d401`.
  Published confirmation driver/test revision: `13d6cca17a96a177db4bd994103c93e1b4f70af4`.
  The latter adds adjacent-pair timing and a stronger encounter-order assertion
  only; subsequent commits retain the same production bytes.
- Raw measurements retain their original local commit IDs `a6e6501a30875b378e1ec422ae461a50aa7b94b5`
  and `a3ec47edd53799b3749f469ee311dd8b27bece43`. GitHub email privacy protection
  required replacing commit email metadata before publication. Each published
  tree is byte-identical to its measured local tree; `verification.json` records
  the mapping. No source, build, samples or comparison results were altered.
- The base is the direct child of P1; its eleven changed files are documentation.
  All relevant Python, native, vendor and build inputs were verified unchanged
  before implementation. The initial local checkout/tracking ref was stale;
  fetching `dev` and checking GitHub confirmed the requested base.
- All 139 entries in the D1 publication `SHA256SUMS` passed before using its
  artifacts. The published prototype, controls, raw samples and publication notes
  informed this implementation; its excluded filters/localizers were not adopted.
- A fresh Release C++17 build used the standard scikit-build-core editable setup,
  GCC/G++ 14.2, CMake 4.5.1, scikit-build-core 1.1.2, pybind11 3.1.0,
  CPython 3.12.14 and NumPy 2.5.5 on an Intel Xeon Platinum 8573C. Loaded extensions
  exactly match the fresh build outputs and the historical recorded native hashes:
  `_core` `526037667f008d4f542de379043ed758635f6799c631a67204fde2f7662ed6a1`,
  `_core2d` `65eda67ee0e694bd6b91efbe6524fa91262a1aaaf1f91aceffec4ec63e35aae6`.
  No archived binary was used. The environment's absent default `clang++` was
  overridden explicitly with `CC=gcc CXX=g++`.

The reference loader imports the complete unmodified pinned P1 package under a
private namespace, with independent module globals and classes. Only the freshly
built, source-identical native extensions are shared. Source paths and hashes,
all native/build inputs, Python/package versions, CPU affinity, thread settings
and actual work limits are recorded. Whole-call comparisons require identical
captured observations; attribution comparisons consume the same immutable object.
On test-driven upgrades, immutable previous rows are translated between package
dataclass types without reconstructing the reference algorithm or retaining them.

## Implementation and equivalence

Production changes are confined to `contact_geometry.py` and
`boundary_attribution.py` (109 added / 26 removed lines):

1. `PreparedBoundary` indexes the owner's existing arbitrary-precision integer
   coordinates through the original vertex slots. Directed plane/support and
   projected-validity predicates consume this exact view.
2. Exact rational owner coordinates are constructed at most once, lazily when
   one-sided bounds actually need them. Reciprocal extents are also lazy and
   cached only on the operation-local boundary record.
3. Whole matching removes the GCD of the owner scale and boundary integer
   components, then aligns both boundary scales and the connector by LCM. This
   gives the boundary-only denominator, avoiding exponent growth from unrelated
   owner vertices. No dyadic-only or fixed-width assumption is introduced.
4. The counterpart index contains every *raw native eligible* occurrence in
   encounter order, including invalid observations. The existing self skip,
   probe charge, invalid-geometry exclusion, independent endpoint searches,
   ambiguity handling and successful-relation reuse remain in their order.

Positive common-denominator clearing preserves exact coordinates. Integer
min/max divided by a positive scale gives the same rational extents. GCD
reduction and LCM alignment are exact for arbitrary rational denominators.
Squared residual/distance comparisons still use the floor of the exact rational
bound, preserving inclusive tolerance equality; strict negative witnesses,
projected orientation/distinctness and every-edge validity are unchanged.
The scalar/zero kernels are unchanged, including binary64 rounding and positive
unrepresentability. The counterpart index omits exactly the rows previously
skipped without charging, so logical work and exhaustion remain identical.

Plain and retain calls never enter preparation. Measures-only keeps its original
early path. Finite identity builds no reciprocal index, extents or whole-match
alignment; it also needs no rational vertex pool. Identity never rounds an
unrequested scalar. Prepared records remain local variables, with no fields
added to the capture, public table or returned cells. Derivation still consumes
the original immutable capture and tolerance without native computation.

The differences from the research prototype are deliberate and bounded: a small
ordinary private record replaces tuple-subclass/source-patching machinery;
rational views are lazy; and exact boundary denominator reduction avoids the
prototype's mixed-exponent whole-matching cost. There is one attribution engine.

## Scientific validation

- 531 focused tests passed with the differential wrapper: 1,141 attribution
  calls / 33,903 original occurrence comparisons. This includes the P1 product,
  eager/deferred, capture-association, implicit-consumer and final closure tests.
- The manifest-verified D1 fixtures were regenerated using the fresh native
  runtime: 35 analytic cases × all five product selections, 1,145 occurrence
  comparisons. All independently asserted propositions and complete records agree.
- All seven deterministic performance fixtures compare all five products,
  upgrades to the complete product, whole-call native observations and complete
  whole-call products. Original rows, order, labels, pools, both references,
  walls, unavailable/unresolved values, measures, mate/slot maps, issue order,
  work, lookup, graph and all coverage/strict views agree.
- New regressions use independent rational projection/plane/slot-map oracles,
  non-dyadic scales, exact equality and strict witnesses; mixed exponents down to
  `2**-1074`; invalid-counterpart charges/order under tight allowances; unused
  preparation refusal; and weak-reference cleanup on success and exception.
- D1/existing controls also cover two positive power roots, duplicate/missing
  alternatives, seed-zero ambiguity, self/multiple/nonnearest images, all domain
  masks and standard/weight/radius families, unrepresentable-positive/zero/invalid
  geometry, failed effective transport and observed/source-completeness distinctions.

No production correctness defect or unexplained scientific difference was found.
Early comparison-harness errors (retaining tables across lifetime assertions and
comparing independent dataclass wall types directly) were fixed before the
recorded passing run; neither required a production change.

## Performance and memory

Five-round broad series, whole-call wall medians in milliseconds. All samples,
including the noisy initial cloud64 round series, are retained.

| Workload | P1 identity | P3 identity | P1 full | P3 full |
| --- | ---: | ---: | ---: | ---: |
| Finite planar 64 | 36.79 | 33.86 | 48.18 | 45.04 |
| Finite spatial 64 | 136.96 | 118.42 | 193.19 | 161.72 |
| Periodic planar 96 | 44.17 | 42.64 | 43.87 | 41.19 |
| Triclinic 64 | 405.99 | 383.65 | 413.85 | 320.98 |
| Triclinic 256 | 1240.56 | 1038.51 | 1221.86 | 1035.18 |
| Molecular motif 128 | 620.67 | 520.40 | 619.33 | 518.68 |
| Near-FCC partial 32 | 166.71 | 151.37 | 168.09 | 147.79 |

The broad cloud64 identity and unchanged measures/retain paths showed substantial
host variation. One bounded seven-round confirmation kept each P1/P3 pair
adjacent, randomizing pair order and which variant ran first. No production
code changed. It confirms the requested material spatial benefit:

| Workload | Identity P1 → P3, ms | Saving | Full P1 → P3, ms | Saving |
| --- | ---: | ---: | ---: | ---: |
| Triclinic 64 | 310.35 → 252.01 | 18.8% | 301.93 → 254.40 | 15.7% |
| Triclinic 256 | 1228.13 → 1051.80 | 14.4% | 1235.93 → 1033.89 | 16.3% |
| Molecular motif 128 | 633.79 → 521.31 | 17.7% | 623.61 → 519.85 | 16.6% |

Reciprocal without measures improves 15.5–16.1% in that confirmation.
The actual Boolean inverse call improves **299.68 → 251.91 ms (15.9%)**;
the broad series independently measured 300.82 → 253.73 ms (15.7%).
The finite planar confirmation improves identity 7.6% and full 4.6%.
Confirmed plain/retain/measures medians vary within approximately ±4.3%
(largest slower absolute difference 1.24 ms for cloud64 measures). Those
paths execute unchanged code and instrumentation confirms no new preparation.
The broad apparent cloud64 measures and planar retain regressions do not
reproduce materially. No substantial unexplained regression remains.

Near-FCC remains partial: the same 44 unresolved identities and the same
ordered issues/work, without converting difficult observations to successes.
Its broad identity/full savings are 9.2%/12.1%; planar periodic gains are
smaller (3.4%/6.1%). This does not promise a uniform speedup.

Mixed-scale controls include both directed predicates, fresh preparation and
whole matching. For unrelated owner exponents 0, −80, −600 and −1074,
P1/P3 median microseconds per operation are respectively 69.84/66.29,
75.16/73.26, 78.84/71.90 and 77.10/77.55 (100 fresh operations/sample).
Whole matching always uses the necessary non-dyadic scale 15. The final
0.6% difference is small; there is no disproportionate exponent cost.

| Workload/product | P1 peak MB | P3 peak MB | Retained MB, both |
| --- | ---: | ---: | ---: |
| Triclinic 64, identity | 5.366 | 4.804 | 0.884 |
| Triclinic 64, full | 5.321 | 4.759 | 0.989 |
| Triclinic 256, identity | 18.570 | 16.751 | 3.525 |
| Triclinic 256, full | 18.395 | 16.577 | 3.944 |

Peak traced Python allocation decreases approximately 10%; retained bytes
are identical for every measured product. Plain, retain and measures-only
also have identical peaks. After result release and GC, every measurement
returns to the same 486-byte tracing remainder. Weak-reference controls
independently establish prepared-record cleanup, including exceptions.


Timing uses one untimed warmup and five recorded seeded rounds, CPU affinity 3,
one BLAS/OpenMP thread and `PYTHONHASHSEED=0`. GC is collected outside each clock
and remains enabled inside. Both wall and process-CPU samples and execution order
are retained. Raw vertices/faces/edges/adjacency are suppressed equally. No test,
build, instrumentation or allocation tracing runs alongside quiet timing.

The Boolean inverse control uses the actual triclinic-64 weights and 63 resolved
separator observations, complete effective accounting, no tessellation diagnostics,
no boundary scalars and no returned cells. All realization records agree.

Separate instrumentation establishes elimination rather than renamed work. On
triclinic-64, `_eligible` calls fall 17,438 → 990, `vector` calls 6,229 → 1,057,
and coordinates submitted to `integral_vectors` fall 57,165 → 26,133.
Directed calls remain 990, whole matches 495 and logical work `(3968, 0)`.
Plain has no capture; retain has no attribution; measures has no owner preparation;
identity has no scalar rounding; deferred work has no native call.

Allocation measurements are separate from timing, after warmup and GC. Retained
bytes are measured while the result lives and again after release; peaks include
temporary Python preparation but not C++ allocations. Native allocation behavior
is unchanged. These are bounded runtime measurements, not universal timing or
memory guarantees and not a CI performance gate. Historical P1/P2/D1 evidence
and its original revision attribution remain unchanged.

## Checks and reproduction

Local checks: full `pytest -q` **5,074 passed, 13 skipped**, flake8,
notebook export synchronization, all eight notebook validations and strict
Zensical build passed. The six IPython warnings concern an unwritable default
profile directory and temporary-directory fallback. Required routine CI is
reported on the implementation PR for its final head; local checks do not imply
remote success or independent acceptance.

Use a fresh editable candidate environment and a clean pinned P1 worktree.
The D1 argument is the extracted publication directory containing `SHA256SUMS`;
it is optional for the repository test differential and required for the 35
published analytic controls. Pick an available CPU on your machine.

```bash
git worktree add --detach ../p1-reference 5b34f8f0cb53c8caf22cffaee7492de3ef26a3dc
python -m venv ../p3-venv
. ../p3-venv/bin/activate
CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install -e ".[all]" \
  -Cbuild-dir=../p3-build cmake ninja pybind11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python benchmarks/validate_contact_preparation.py --baseline ../p1-reference \
  --research /path/to/pyvoro2-G1p-D1-evidence --output ../p3-validation
python benchmarks/benchmark_contact_preparation.py --baseline ../p1-reference \
  --output ../p3-timing --cpu 3 --repeat 5 --inverse --mixed-scales
python benchmarks/benchmark_contact_preparation.py --baseline ../p1-reference \
  --output ../p3-confirmation --confirm --cpu 3 --repeat 7 --inverse \
  --case cloud64 --case cloud256 --case molecular128 --case planar-box-64
python benchmarks/benchmark_contact_preparation.py --baseline ../p1-reference \
  --output ../p3-instrument --phase instrument --case cloud64 --case spatial-box --inverse
python benchmarks/benchmark_contact_preparation.py --baseline ../p1-reference \
  --output ../p3-memory --phase memory --cpu 3 --case cloud64 --case cloud256
flake8 src tests tools benchmarks examples
python -m pytest -q
python tools/export_notebooks.py --check
python tools/check_notebooks.py
zensical build --clean --strict
```

Run the timing, instrumentation and memory commands sequentially. Every timing
includes preparation and operation-local cleanup; identical-capture measurements
reuse only immutable capture, never prepared geometry. Fixture definitions remain
in `benchmark_contact_acceleration.fixture` and `benchmark_contact_reuse.workload`
(seed 351; the near-FCC perturbation uses seed 0). The motif is synthetic.
The newer confirmation switch does not change the broad-series algorithm.

[Evidence directory](results/g1p-p3/) contains:

- `verification.json`, `packages.txt`, `build/`, `build.log.gz`: source-to-revision
  bridge, archive integrity, loaded/built module equality, build flags/commands.
- `differential.json.gz`, `analytic.rows.json.gz`, `final-focused.json.gz` and
  check logs: complete comparison signatures, raw analytic products and limits.
- `timing/`: all seven raw sample/order files, mixed-scale samples, complete
  product records and newly generated captures; `confirmation/`: all adjacent
  samples and inverse outputs; `instrument/`: separate call counts;
  `memory/`: separate peak/retained/release measurements.
- `SHA256SUMS`: every delivered evidence file, except the manifest itself.
  Verify with `cd benchmarks/results/g1p-p3 && sha256sum -c SHA256SUMS`.

The capture pickles are optional generated research evidence, not safe arbitrary
input files; fixtures can regenerate them. No archived pickle is loaded by the
comparison drivers. Complete row values are also recorded as compressed JSON.


The original implementation delivery covered only P3's preparation/reuse package
and did not itself perform independent acceptance or integration. The later
acceptance disposition is recorded above. G1b/native-lineage implementation and
release scope remain separate.
