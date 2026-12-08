# G1p-P2: exact Python attribution acceleration

Implementation and local validation under [issue #177](https://github.com/DeloneCommons/pyvoro2/issues/177).
Independent acceptance and integration remain pending. ADR 0035 governs the
scientific contract; the supplied G1p-D0 report/archive are supporting research.
ADR 0036 and the P1 API remain proposed.

## Revision and native provenance

- Verified remote `dev` and base: `db9ff1dfbcb0166910b5895c951d69997a474e80`,
  tree `05140afd4154d7b5c87291e19fca0c2dfbc82ee1`. This is also the D0 revision;
  there are no intervening changes to reconcile. The provided checkout and
  cached `origin/dev` were older; the issue branch was explicitly based on the
  fetched SHA, not that stale remote-tracking ref.
- Implementation, independent tests and audit scripts:
  `95024bb780b8c9df40a66dff4fb7bf0127bc080a`. Subsequent changes only record
  documentation and validation evidence. The PR identifies its final HEAD;
  raw evidence also pins SHA-256 values of both changed production modules.
  The raw runs retain the original local validation HEAD
  `211784d2c62b5b158f335621bf92d7d71bf07be8`: GitHub rejected its private
  commit email, so publication uses the verified no-reply address. Both
  implementation commits have the identical tree
  `cf1e5a1c98f70e33ecea04dbc3f26199519e9c61`; no code or measurement changed.
- Fresh standard editable Release build on Linux x86-64, CPython 3.12,
  GCC/G++ 14.2.0, using `CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=2` and
  `python -m pip install -e ".[dev]"`, then `.[all]` for documentation checks.
  The inherited `CXX=clang++` initially failed because that executable was
  unavailable; selecting the installed GCC toolchain resolved setup.
- Both Python implementations use the **same loaded native extensions**:
  `_core`: `526037667f008d4f542de379043ed758635f6799c631a67204fde2f7662ed6a1`;
  `_core2d`: `65eda67ee0e694bd6b91efbe6524fa91262a1aaaf1f91aceffec4ec63e35aae6`.
  These also match the D0 recorded hashes. No archived donor binary was used.
  Native/build source manifests, interpreter, NumPy, CPU, affinity and thread
  settings are recorded in each raw JSON report. Native sources are unchanged.

## Implementation and mathematical equivalence

Only `contact_geometry.py` and `_whole_match` in `boundary_attribution.py`
change production behavior at the implementation level. Public signatures,
types, defaults and `return_contacts` remain unchanged. No new dependency,
native change, persistent cache, product selection or alternate schedule is
introduced. The existing enumerator, effective-reference transport, eligible
owner/wall rules and successful-relation reuse are unchanged.

### Exact preparation, rank and tolerance

`as_integer_ratio()` aligns finite operands to a common positive denominator
without constructing a Fraction for every binary64 coordinate. LCM also
supports non-dyadic rational inputs; no derived rational is assumed dyadic.
Each owner retains one integer vertex pool instead of retaining an additional
Fraction pool. A first nonzero displacement and a nonzero 2D determinant
establish rank two. In 3D a nonzero cross product establishes rank two and a
nonzero scalar triple product establishes rank three. These are precisely the
affine-rank conditions, with no division, rounded pivots or dimension cutoff.

Integer bounding-box widths divided by the common scale give the same exact
squared diagonal as before. It is reduced to a Fraction before the unchanged
80-guard-bit outward `sqrt_upper` construction. Consequently the default
`Fraction(1e-10) * sqrt_upper(diagonal_squared)` and explicit override policy
are identical, including their exact denominator.

### Directed support and oriented projected validity

For `n.u-h`, clear the plane denominators and align vertices with the owner
scale `s`. Every residual is an integer. If the rational squared bound is
`B = |n|² (s*tau_num)² / tau_den²`, an integer residual square is at most
`B` exactly when it is at most `floor(B)`. Flooring the bound once therefore
preserves equality, signs and zero. Boundary vertices retain the two-sided
slab test; owner vertices retain the positive-side test and a strictly negative
witness. With `n=D` and `h=(|D|²+Delta)/2`, this is the accepted directed power
predicate, including off-site owners and exact stored-radius squares.

For integer `n=(a,b,c)` with `a` or `b` nonzero, use coordinates
`(b*x-a*y, c*(a*x+b*y)-(a²+b²)*z)`. Their basis vectors are `u=(b,-a,0)` and
`v=n cross u`, so `u cross v=(a²+b²)n`. The chart's kernel is the normal
direction and its determinant signs equal the original normal triple-product
signs times a positive factor. Thus equality after orthogonal projection,
signed area and every-edge support are preserved. For a z-directed normal,
`(x,c*y)` gives the corresponding oriented chart.

The spatial native cycle is still reversed, never reoriented to fit a
candidate. Distinct projected vertices, positive signed area and **every edge
against every vertex** remain mandatory. Ordered collinear subdivisions pass;
stars, backtracking and repeated projections fail. The planar ordered
right-normal test is unchanged.

### Correspondence and correctly rounded measures

Whole-boundary matching aligns both cycles and the connector, translates the
opposite integer vertices once, and compares squared distances with the floor
of the exact scaled tolerance square. It retains all cyclic starts, reversed
slots/swapped endpoints and the distinction between an identified mate and
a unique slot map. It changes no candidate enumeration or work charge.

A segment vector is an integer vector divided by `s`; a spatial vector area
is the integer triangle-cross sum divided by `2*s²`. For its squared norm
`N/D`, choose binary64 spacing from the exact base-two exponent, clamped to
`2^-1074`. `isqrt(N//D)` gives the lower grid index after scaling. Compare
`4*N` with `(2*k+1)²*D` and increment on greater-than, or on equality when
`k` is odd. This is the exact nearest-even midpoint decision. The final index
is exactly representable (at most 53 bits, or the carry `2^53`), so `ldexp`
materializes the selected binary64 value without additional rounding.
Exact zero returns zero; positive values rounding to zero or infinity remain
unavailable. The unchanged vector-area helper still serves outward-normal
consumers. No directed values are averaged, snapped or repaired.

## Differential and independent evidence

The audit loader reads the actual baseline checkout into a private test-only
namespace. It first verifies that every other tracked production/native/build
input is byte-identical. Public callers and native binaries are shared.
Nothing is source-transformed and no reference implementation is installed in
the production package.

`validate_contact_acceleration.py` wraps attribution before test collection,
including both compute APIs and direct test imports. Each successful call
runs both engines on the **same evidence object**, with the same tolerance and
test-selected work allowance. It compares all dataclass fields as serialized
records in original occurrence order (including the complete local pool),
indexed/cell views, both reference graphs, reciprocal selections, incomplete
row order, strict-check errors and completeness. It also checks evidence object
ownership and byte-identical pickling before/after both calls.

The regression run passed **4,692 tests, 13 skipped**, with **1,076 attribution
comparisons / 49,281 occurrence comparisons**, zero differences. The default
normal suite passed **4,817 tests, 13 skipped**. Skips are two optional `pyvoro`
cross-checks and eleven explicitly inapplicable dimension/container parameter
combinations. Six default-suite warnings concern IPython's unwritable default
directory; notebook validation used a workspace-local directory.

Coverage includes the existing matrix of both dimensions, Box/all rectangular
periodicity masks, triclinic frames of both handedness signs and standard,
weights and radii conventions. Existing analytic/scientific tests retain
multiple/nonnearest/self images, ambiguous seeds, walls, hidden/empty cells,
off-site power owners, unequal subdivisions, two locally compatible power
roots resolved jointly, duplicate mates, wide shifts, exhausted searches,
failed effective transport and the weighted-cross missing-source-facet
negative control. Consumer, property, diagnostic, normalization, inverse
realization and seeded fuzz regressions run through the same comparisons.

New normal-suite tests add rational Gaussian-elimination rank oracles, actual
rational orthogonal projection and support oracles, all-start rational
correspondence checks and a binary search of the ordered binary64 grid for
measure rounding. The measure oracle uses neither integer square root nor the
production exponent selection. Fixed seeds cover 300 rank, 500 projection/
plane/directed, 240 correspondence and 180 measure cases, plus analytic
tolerance boundaries, strict-witness controls, invalid cycles, midpoint ties,
subnormal/overflow boundaries and malformed/nonfinite operands. Controlled
captures distinguish nonunique slots from unique mates and positive
unrepresentable measures from zero geometry, and exercise rank failure and
the reflected triclinic seed-zero alternative.

Eight notebooks passed clean-kernel validation; committed notebook exports
are synchronized. Lint and the strict documentation build passed. See the saved logs for actual commands and
outcomes; local execution does not establish remote CI or acceptance.

## Paired performance and memory

The seven fixture definitions reproduce D0: triclinic weight-first clouds of
64/256 sites, a periodic 128-site synthetic diatomic motif, finite spatial 64,
finite planar 64, periodic planar power 96 and the bounded near-FCC case with
seed 0 perturbations of `1e-8`. The motif is not an experimental molecular
structure. Raw vertices/faces/edges/adjacency are disabled equally, while full
attribution retains measures, correspondence, slots and all checks. Tolerance
is the unchanged default throughout.

Measurements use one shuffled warmup round and five seeded shuffled paired
rounds, CPU affinity 3, one BLAS/OpenMP thread, GC collected outside and enabled
inside each timed call. There are no concurrent tests, notebooks, builds or
profiles. Patching the public attribution binding is outside the clock.
Ordinary compute, private capture-only compute, attribution on a single shared
capture, full public compute and full public compute plus graph/coverage are
timed separately. `tracemalloc` runs separately afterward and reports retained
and peak Python bytes, excluding the native heap. Serialized captures and
complete baseline rows/views are retained alongside the raw timings.

Recorded on 2026-12-09 (Europe/Stockholm), Intel Xeon Platinum 8573C,
CPython 3.12.14 and NumPy 2.5.5. All times below are five-sample medians in
milliseconds, **base → candidate**. This fresh-build run reproduces the D0
fixtures and comparison method, rather than claiming to reproduce its host's
absolute timings.

| Workload | Attribution on same capture | Full public compute | Full public graph | Full reduction |
| --- | ---: | ---: | ---: | ---: |
| Triclinic power 64 | 582.84 → 289.11 | 595.78 → 302.91 | 596.01 → 302.97 | 49.2% |
| Triclinic power 256 | 2458.09 → 1251.31 | 2480.21 → 1279.75 | 2515.63 → 1277.53 | 48.4% |
| Molecular motif 128 | 1252.54 → 627.43 | 1267.03 → 643.89 | 1271.58 → 650.99 | 49.2% |
| Finite spatial 64 | 399.97 → 193.19 | 407.12 → 198.49 | 405.01 → 198.47 | 51.2% |
| Finite planar 64 | 59.16 → 45.91 | 60.89 → 48.10 | 62.81 → 50.07 | 21.0% |
| Periodic planar power 96 | 50.64 → 40.67 | 53.64 → 45.27 | 52.88 → 45.01 | 15.6% |
| Near-FCC 32 | 297.17 → 164.73 | 305.82 → 170.62 | 307.52 → 169.38 | 44.2% |

| Workload | Ordinary compute | Capture-only compute |
| --- | ---: | ---: |
| Triclinic power 64 | 8.50 → 8.26 | 10.75 → 10.62 |
| Triclinic power 256 | 27.01 → 27.96 | 35.89 → 36.19 |
| Molecular motif 128 | 12.79 → 12.53 | 17.71 → 17.09 |
| Finite spatial 64 | 3.73 → 3.90 | 5.41 → 5.21 |
| Finite planar 64 | 1.45 → 1.45 | 2.27 → 2.06 |
| Periodic planar power 96 | 3.18 → 3.11 | 3.84 → 3.82 |
| Near-FCC 32 | 5.04 → 4.68 | 6.21 → 6.06 |

The three target workloads exceed the approximately 25% full-call reduction
target. Ordinary planar changes are +0.2% and -2.1%; ordinary/capture paths
execute unchanged code, and these small differences are sample variability.
The finite spatial plain median increases by 0.16 ms (4.3%), without a changed
execution path. No full-attribution workload regresses. The smaller planar
gain does not justify expanding this bounded implementation.

| Workload | Peak traced Python MB, base → candidate | Retained traced Python MB, base → candidate |
| --- | ---: | ---: |
| Triclinic power 64 | 6.028 → 5.321 | 2.097 → 2.112 |
| Triclinic power 256 | 21.979 → 18.395 | 5.578 → 5.061 |
| Molecular motif 128 | 11.840 → 9.949 | 3.404 → 3.081 |

Peak Python allocation decreases 12–16% on these representative cases. The
retained public structure is unchanged; live allocator/GC observations are
not a claim of a new compact persistent representation (the 64-site live
measurement increases by 15 kB). Integer owner preparation is operation-local;
no integer pool is added to the retained evidence. All seven allocation
measurements, including the planar cases, are in the raw reports.

The benchmark compares another **8,866 original occurrences** with zero full
product differences. The six ordinary workloads have no issues or local
fallback. Near-FCC retains exactly 214 `incompatible_counterpart`, 44
`no_compatible_identity` and one `missing_counterpart` issue; reciprocal/local
work remains `(1286, 896)`. Its partial result is preserved, not repaired or
relabelled as complete.

Raw samples, exact execution order, all medians, memory, full rows/views and
immutable captures are in [results/g1p-p2](results/g1p-p2/). The
[differential record](results/g1p-p2/differential.json.gz) lists each test/call,
occurrence count, tolerance, budget and full-product digest. Build, pytest,
notebook and documentation logs are retained there. Verify the archive files
with `sha256sum -c SHA256SUMS` from that directory.

## Reproduce

From the PR checkout, with a C++17 toolchain and Python environment:

```sh
git worktree add --detach ../g1p-base db9ff1dfbcb0166910b5895c951d69997a474e80
python -m pip install -e ".[dev]"
python -m pytest -q
flake8 src tests tools benchmarks examples
python benchmarks/validate_contact_acceleration.py --baseline ../g1p-base \
  --output ../g1p-validation/differential.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
# Select an available CPU on your host; 3 was used for the recorded run.
taskset -c 3 python benchmarks/benchmark_contact_acceleration.py \
  --baseline ../g1p-base --output ../g1p-validation/timings --repeat 5 --memory
python -m pip install -e ".[all]"
python tools/export_notebooks.py --check
python tools/check_notebooks.py
zensical build --clean --strict
```

Use only trusted capture pickles. The scripts regenerate captures from the
deterministic fixtures; archived capture bytes also allow exact operand
inspection without another native computation. Fixture differences caused by
another compiler/platform must be reported separately from this paired result.

## Scope and remaining limits

This is the full existing product. No finite identity shortcut, omitted scalar,
deferred product, search-order change, C++ kernel, float filter, lineage or
inverse-specific optimization is included. Per-boundary rational data for
search boxes and exact connector construction remain; further preparation or
cache changes were not needed to meet the bounded scope. Existing per-phase
limits and near-symmetric/degenerate partial results remain intentional.
Complete observed accounting still cannot reconstruct or certify a missing
source facet. Local timings are engineering evidence, not universal promises
or permanent CI timing gates. Independent Pro acceptance precedes integration;
this report makes no acceptance, merge or release claim.
