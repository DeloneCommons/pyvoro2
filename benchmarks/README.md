# Numerical algorithm benchmarks

## Operation-local exact contact preparation (G1p-P3)

[Implementation report and reproducible evidence](g1p-p3.md) records the bounded
preparation/reuse package under [#181](https://github.com/DeloneCommons/pyvoro2/issues/181).
`validate_contact_preparation.py` compares complete selected products against the
actual pinned P1 source and optionally regenerates the manifest-verified D1
analytic controls. `benchmark_contact_preparation.py` records quiet paired
timings, separate work instrumentation and allocation/lifetime measurements.
P3 is independently accepted and integrated through PR #184; #181 is closed and
the selected shared-contact performance campaign is complete. The
[independent acceptance report and evidence](https://github.com/DeloneCommons/pyvoro2/pull/184#issuecomment-7562745932)
are separate from these implementation measurements. Historical P1/P2/D1 pins
and measurements remain unchanged; use the P3 scripts for the current implementation.

## Selectable contact evidence (G1p-P1)

[Implementation report and reproducible evidence](g1p-p1.md) records the
selected product API, immutable deferred derivation, consumer migration and
validation under [#179](https://github.com/DeloneCommons/pyvoro2/issues/179).
`validate_contact_products.py` compares full and selected products with the
actual accepted P2 source on identical captures. `benchmark_contact_products.py`
records paired product/consumer timings, separate work instrumentation and
Python allocation measurements. P1's independent acceptance and integration
through PR #180 are recorded in [ADR 0036](../docs/development/decisions/0036-selectable-contact-evidence-and-verification.md).

The P2 report and measurements below are historical and unchanged. Run its
original acceleration scripts from the accepted P2 checkout; use the product
scripts for the current API.

## Exact observed-attribution acceleration (G1p-P2)

[Implementation report and reproducible evidence](g1p-p2.md) describes the
Python exact-kernel change under [#177](https://github.com/DeloneCommons/pyvoro2/issues/177).
`validate_contact_acceleration.py` compares all fields, original occurrence
order, graph/coverage views and work counts on identical captures while running
the existing regressions. `benchmark_contact_acceleration.py` measures paired
ordinary, capture-only, retained-capture attribution and complete public
full/graph calls using the D0 fixtures. Both load the actual baseline checkout
in a private test namespace; no reference engine is shipped in production.
Timing is local engineering evidence, not a standing CI gate.

## Certified periodic-image benchmark

`benchmark_periodic_images.py` reports deterministic exact candidate counts,
seed counts, basis-cache activity, and median local timings for batches of 1,
10, 100, 1000, and 10000 pairs. It covers the exact orthogonal fast path and a
representative triclinic proof-box path. The former bounded
`image_search=1` cube is reimplemented in the benchmark only to provide timing
context; it is not a correctness oracle or a production fallback.

```bash
python benchmarks/benchmark_periodic_images.py --repeats 3
```

The report has no wall-clock pass/fail threshold. Exact and seed candidate
counts are the portable performance qualification; correctness is covered by
independent analytic and fixed-cube exact oracles in the test suite.

The R4 implementation report was recorded on 2026-08-09 under WSL2, Python
3.13.14, and NumPy 2.5.1 with three repeats. Timings are local context, not CI
requirements. The two exact basis preparations produced two cache misses and
38 hits across warm-up and measured calls; cache size remained two of 128.

| Pairs | Orth exact candidates | Orth time | Triclinic exact candidates | Triclinic seed candidates | Triclinic time | Former cube time (context) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.12 ms | 2 | 27 | 0.31 ms | 0.06 ms |
| 10 | 80 | 0.57 ms | 20 | 270 | 2.05 ms | 0.05 ms |
| 100 | 800 | 4.86 ms | 200 | 2,700 | 19.98 ms | 0.14 ms |
| 1,000 | 8,000 | 47.42 ms | 2,000 | 27,000 | 200.05 ms | 0.89 ms |
| 10,000 | 80,000 | 486.39 ms | 20,000 | 270,000 | 2.03 s | 8.44 ms |

The representative triclinic case used two proof-box candidates per pair;
neither family approached the 1,000,000 per-pair or 5,000,000 per-batch exact
candidate limits.

## Certified scalar proximal benchmark

`benchmark_scalar_prox.py` is the deterministic performance gate for the
ordinary positive-penalty coordinate path. It precompiles the canonical
models, performs one warm-up, and reports median timings for 1, 10, 100, and
1000 identical and heterogeneous rows. Routing counters instrument the actual
batch and scalar functions: each size records its coordinate-key count,
batch-eligible and batch-certified rows, scalar dispatches, high-precision
fallback decisions, structured failures, and branches observed at the returned
coordinates:

```bash
python benchmarks/benchmark_scalar_prox.py --repeats 5
```

The command exits nonzero if a frozen absolute or scaling limit is exceeded.
It also requires one cached scalar dispatch for every identical case and, for
the 10/100/1000 heterogeneous cases, complete batch certification with no
scalar dispatch, high-precision fallback, or structured failure.

## Static quadratic separator benchmark

`benchmark_sparse_separator.py` characterizes the optional sparse-direct path
on deterministic, molecular-shaped k-nearest-neighbor graphs. It measures
matrix assembly, direct solve time, complete public-fit time, matrix storage,
and gauge-invariant dense/sparse agreement.

The generated coordinates, external IDs, locality rows, and compatible target
weights come from `examples/static_separator_cases.py`. The same generator
drives the 32-site CI-scale downstream regression in
`examples/paper_regressions.py`, so correctness and optional scaling runs use
one deterministic input definition without making tests depend on timing.

Install the optional backend and run the complete suite from the repository
root:

```bash
python -m pip install -e ".[sparse]"
python benchmarks/benchmark_sparse_separator.py --repeat 3
```

Use repeated `--case` options for a subset. The small, medium, and disconnected
cases execute both backends. The large case deliberately avoids allocating the
dense matrix; its output still reports the full dense operator's
`8 * n_sites**2` byte storage estimate and the sparse normal-equation residual.

For the larger optional static-only workflow case without the other timings:

```bash
python benchmarks/benchmark_sparse_separator.py --case large_knn --repeat 1
```

## Recorded issue-#17 evidence

The complete harness was run with `--repeat 3` on 2026-07-21 under WSL2 on an
AMD Ryzen 7 7730U (8 cores/16 threads), Python 3.11.7, NumPy 1.26.4, and SciPy
1.11.4. Each timing is the best of three runs. Times are evidence for this
machine, not cross-platform performance guarantees.

| Case | Sites | Rows | Components | Dense assembly | Sparse assembly | Dense solve | Sparse solve | Dense fit | Sparse fit | Dense matrix | Sparse matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small kNN | 64 | 272 | 1 | 0.07 ms | 0.87 ms | 0.14 ms | 0.17 ms | 1.92 ms | 2.47 ms | 0.031 MiB | 0.007 MiB |
| medium kNN | 384 | 1,587 | 1 | 1.62 ms | 0.96 ms | 1.29 ms | 0.57 ms | 13.47 ms | 6.77 ms | 1.125 MiB | 0.042 MiB |
| large kNN | 4,096 | 16,863 | 1 | not allocated | 3.71 ms | not run | 5.15 ms | not run | 66.00 ms | 128 MiB estimated | 0.448 MiB |
| disconnected kNN | 1,024 | 4,244 | 4 | 1.72 ms | 1.34 ms | 8.50 ms | 1.15 ms | 30.94 ms | 16.34 ms | 8 MiB | 0.113 MiB |

The small complete fit favored dense execution. Sparse became faster in the
medium case and reduced matrix storage by about 27 times there. At 4,096 sites,
the sparse matrix used about 0.45 MiB while the dense matrix alone would use
128 MiB; dense allocation and solving were intentionally omitted. Dense and
sparse edge differences agreed to `7.4e-16` or better in compared cases,
objective totals agreed to `3.1e-18` or better, and sparse infinity-norm normal
residuals were below `5.1e-15` across all four cases.

## Scope

These are fixed-site, fixed-observation, static fits. The harness does not
provide or measure trajectory processing, reuse across molecular-dynamics
frames, parallel tessellation, GPU/distributed execution, or scalable all-pairs
observation construction.

## Observed-boundary attribution (G1a)

```bash
python benchmarks/benchmark_contacts.py > contacts.json
```

This optional report measures three-run medians for plain and attributed compute
on 64-site 2D/3D clouds, boxes/periodic domains, standard/asymmetric weight-first
power, and BCC/FCC. It records occurrence/work counts, issues, serialized table
size and a traced Python memory peak. It is not a permanent benchmark gate.

A Linux x86_64 Python 3.12 run on 2026-11-30 measured 40–70 ms for attributed
planar clouds (plain 1.4–2.2 ms), 404–424 ms for spatial boxes (plain 4.0 ms),
and 694–726 ms for periodic spatial clouds (plain 9.3–9.4 ms). All ten ordinary
cases had complete anchor/reciprocal coverage and no issues or local fallback.
Reciprocal work ranged from 642 to 3,952 units on the clouds; maximum per row
was three in 2D and four in 3D. BCC/FCC took about 34/41 ms with 520/512 work
units (maximum 32/18 per row). These are local timings, not throughput promises.

The 988-row periodic spatial table serialized to about 170 kB. Traced Python
allocations for attributed compute peaked at 6.66 MB with 2.94 MB retained,
including raw output and immutable evidence. Native allocations are not traced.
Positive-denominator clearing reduced a separate same-input 64-site profile
from 2.51 s to 0.71 s without changing predicates; exact polygon checks were the
demonstrated hot path.

For rows `(M,0,0),(M-1,1/M,0),(0,0,1)`, `M=524288`, native frame preparation
admits the basis with an ill-conditioning warning. The exact translation-box
stress exhausts 100,000 prefix extensions in about 0.67 s before any leaf. It
reports incomplete search, not an empty candidate set. No native tessellation
is executed on that stress basis. Independent reciprocal/local allowances and
bounded ambiguity behavior are tested separately in the scientific regressions.

## G1a acceptance correction: successful reciprocal reuse

`benchmark_contact_reuse.py` compares deterministic periodic spatial power
clouds (64, 256, 1,024 generators) and a synthetic 128-site molecular motif: 64
heteronuclear diatomics with a 1.13 bond length, radii 1.7/1.52, in a periodic
16-unit cube. It does not claim an experimental molecular structure. All cases
use seed 351, one untimed warmup, three timed attributed and bare-compute calls,
and a separate instrumented call for predicate counts and cache storage.
Raw vertices, faces and adjacency are disabled; the attributed call retains the
common immutable evidence needed by `return_contacts=True`.

```bash
python benchmarks/benchmark_contact_reuse.py cloud64
python benchmarks/benchmark_contact_reuse.py cloud256
python benchmarks/benchmark_contact_reuse.py cloud1024
python benchmarks/benchmark_contact_reuse.py molecular128
```

A quiet sequential paired run on 2026-12-01 used Linux x86_64, CPython 3.12.14
and NumPy 2.5.5. The audited environment's 63 Python files were byte-checked
against `680bd6b836a572d7d567a0dc573667aaf9d17704`; the corrected production
attribution code was `e0e3497`; the later face-property reset correction does
not execute in these compute workloads. Both loaded
an identical native extension, SHA-256
`526037667f008d4f542de379043ed758635f6799c631a67204fde2f7662ed6a1`.
There was no concurrent build, notebook execution or test run. These are local
measurements with no wall-clock gate or universal speed guarantee.

| Workload | Audited samples (s) | Corrected samples (s) | Median before → after (s) | Reduction |
|---|---|---|---|---:|
| cloud64 | 0.758572, 0.746012, 0.755523 | 0.477927, 0.475886, 0.491443 | 0.755523 → 0.477927 | 36.7% |
| cloud256 | 2.935457, 2.946214, 2.996380 | 1.964395, 2.058308, 2.085047 | 2.946214 → 2.058308 | 30.1% |
| cloud1024 | 11.628617, 12.456883, 12.562978 | 8.939666, 9.159733, 8.975066 | 12.456883 → 8.975066 | 28.0% |
| molecular128 | 1.486603, 1.610897, 1.560044 | 1.046309, 1.172964, 1.084014 | 1.560044 → 1.084014 | 30.5% |

| Workload | Rows | Directed before → after | Whole-match before → after | Reciprocal/local work | Cache entries / bytes | Peak RSS before → after (KiB) | Bare-compute median after (s) |
|---|---:|---|---|---|---|---|---:|
| cloud64 | 990 | 1,980 → 990 | 990 → 495 | 3,968 / 0 | 495 / 122,360 | 42,076 → 42,228 | 0.007308 |
| cloud256 | 3,960 | 7,920 → 3,960 | 3,960 → 1,980 | 15,840 / 0 | 1,980 / 489,200 | 63,168 → 62,840 | 0.023241 |
| cloud1024 | 15,886 | 31,772 → 15,886 | 15,886 → 7,943 | 63,544 / 0 | 7,943 / 1,961,528 | 141,616 → 144,452 | 0.085656 |
| molecular128 | 2,070 | 4,140 → 2,070 | 2,070 → 1,035 | 8,280 / 0 | 1,035 / 254,368 | 49,584 → 49,892 | 0.011040 |

Every public row field, both reference graphs, completeness outcomes and all
search-work counts matched in each pair. The directed and whole-match counts
halved; independent endpoint enumeration and accounting were retained. All four
workloads had complete reciprocal coverage and no issues or local fallback.
Cache bytes count dictionary, key, shift and slot-map tuple containers, excluding
shared occurrence tuples and integer objects; process peak RSS includes native
allocations and interpreter state and is a coarser measurement. The cache exists
only during attribution and holds at most twice the occurrence count.

Even after reuse, attributed compute remains substantially more expensive than
bare compute. Repeated inverse realization is not universally inexpensive;
broader throughput work remains workload-driven future work. Near-symmetric
support-distance failures and exact planar degeneracies remain documented
limitations, separate from search completeness and source completeness.


## G1p-P1 selectable products

[Issue #179](https://github.com/DeloneCommons/pyvoro2/issues/179) selects the
product/lifetime/consumer API. See [g1p-p1.md](g1p-p1.md) for implementation,
per-occurrence validation, quiet samples, work instrumentation and memory.
Use `validate_contact_products.py` and `benchmark_contact_products.py` with a
clean accepted P2 checkout at `27d4b7a01d092d2a8c47b534ff1a16c826a553cd`.
The older acceleration harness/report describes the P2 change and must be run
from that historical source; its archived measurements are unchanged.


The maintained P1/P3 deferred drivers now shallow-copy pristine retained results
for each sample after #186; the measured interval includes that fork. This avoids
measuring publication reuse as fresh derivation. Historical reports/results keep
their original revision pins and timings; this migration runs no new study.
