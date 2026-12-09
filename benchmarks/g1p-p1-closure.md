# G1p-P1 targeted acceptance corrections

Closure implementation for [issue #179](https://github.com/DeloneCommons/pyvoro2/issues/179)
and [PR #180](https://github.com/DeloneCommons/pyvoro2/pull/180). The independent
audit verdict on `8f76941` was **Ready after targeted corrections**. This report
records the implementation response, not independent acceptance or integration.

## Revisions and evidence

- Audited original HEAD: `8f76941fe345a01fae1cf7878745b077c8667555`;
  tree: `f2692d3dfc464f65f9a63b2197f81a1dbab656c7`.
- Corrected implementation: `a7bbe5c671226b718b697b9b8f52f970860eea9f`.
  The subsequent report/evidence commit changes no implementation. PR #180
  records the exact delivered HEAD and its required CI run.
- Accepted P2 base and verified live `dev`:
  `27d4b7a01d092d2a8c47b534ff1a16c826a553cd`.
- Supplied report SHA-256:
  `151e9b2baa176335b73c793e0c89e2e662fa1d2fc8a725d03f49e4279a193f98`.
  Supplied archive SHA-256:
  `d0a1139ba4f73cb6475556eb59493817bd135240659d88dd4561c0e1dc2e29ea`.
  All **53** manifest entries verified; the extracted report equals the separate
  upload. Inspected the actual association probes, P2 cleared-list control,
  consumer probes and analytic probe. Historical failing expectations were
  adapted into maintained tests, not treated as post-correction expectations.
- New evidence is in [results/g1p-p1-closure](results/g1p-p1-closure).
  The original P1 report and measurements at `7f7e1b3` and the independent
  audit at `8f76941` remain historically attributable and unchanged.

## Finding-by-finding changes

| Finding | Root cause and correction | Discriminating controls |
| --- | --- | --- |
| I1 | An editable occurrence tag did not bind a retained boundary to its native observation. Projection now retains the existing immutable `NativeBoundary` reference; resolution requires object identity with the indexed original occurrence. Historical eager tables must independently own the cell's capture. | Whole foreign boundaries, including different generators with an identical separator; periodic occurrence-tag swaps; foreign historical eager rows with a genuine derivative. Both properties and geometry-free diagnostic marking refuse them. Existing reorder/subset, joint deepcopy/pickle, same-capture upgrades and detached local-property controls pass. |
| I2 | Source checks depended on truthy raw geometry and a materialized table. Every captured cell now retains its capture reference, including stripped outputs; structured result origins, selected contact origins and diagnostic domains are validated independently of boundary lists. Public diagnostic options are validated before cell inspection. | Suppressed, absent and cleared lists; triangular versus collinear contacts; foreign cells in retained structured results; unknown provenance; equal-volume domain mismatch; legitimate lightweight compute-time and standalone diagnostics in both dimensions. Empty property subsets remain valid. |
| I3 | Wall flags read historical annotations, which intentionally remain empty after deferred derivation. Shared record validation now reports wall classification from the selected authoritative identity rows; both validators use it. | Eager/deferred parity for direct/staged normalization in finite and mixed-periodic 2D/3D domains, including wall-dependent incidence policy. Six/ten finite wall observations and four/eight mixed-periodic observations; plain finite vertex-only behavior retained. Raw projections are unchanged. |
| I4 | Table identity incorrectly separated derivatives of the same capture. Duplicate and reciprocal indexes now use capture identity plus original occurrence; both selected tables must contain reciprocity and the selected rows must have mutual pointers. | Mixed derivatives expose the actual shared-mapping mismatch; duplicates across derivatives refuse; separate captures, missing mates and absent reciprocal products remain unavailable. Internally coherent separate representations still pass without the optional shared check. |
| I5 | Multiplicity was computed before preserved identities were restored, and an applicable transport reason was lost. Reconcile established fields and only the still-applicable `effective_unavailable` reason before grouping final directed identities. Reject wall/intercell contradictions. | Analytic 2D/3D duplicates at the same per-phase budget of one: identity work `(0, 1)`, upgrade work `(1, 1)`, preserved anchors/measures, truthful reciprocal/local exhaustion and unavailable correspondence, exact transport failure and duplicate reasons. Both conflict directions refuse. |
| M3 | Dispatch discarded the canonical validated string. It now uses the returned string. | Both compute families and result/table derivation, discriminating string subclasses, ordinary strings and NumPy strings; invalid retain derivations still refuse. Existing strict invalid-input tests pass. |

The `require_boundaries` docstring now distinguishes table availability from
`require_contacts().require_complete(reference=...)` identity coverage.

## Validation

The maintained three-module selection contains **108 added parameterized cases**.
Against unmodified audited Python source it gives **71 failed, 250 passed**;
with the corrections all **321 pass** within the final focused run. Failure counts are
I1 **13**, I2 **18**, I3 **8**, I4 **4**, I5 **8**, M3 **20**. The remaining added
cases are positive/preservation controls or cases already refused at the audited
revision. Exact failing node IDs are retained in `red-summary.json`.

The RED run copied only the three current test modules into a detached `8f76941`
worktree. A disposable launcher explicitly loaded that worktree's unmodified
Python package and verified the attribution/association import paths, reusing
the existing unchanged native extensions. A source/native/build diff against
`8f76941` was empty. GREEN uses the normal editable installation.

- Requested product/lifetime/association/property/diagnostic/normalization and
  inverse regression selection: **596 passed**.
- Final focused integration checks: **880 passed**, including the three closure
  modules, strict-input validation order, planar dispatch/native smoke and planar
  fuzz controls.
- Full suite on corrected implementation `a7bbe5c`: **5,058 passed, 13 skipped,
  6 warnings**. Eleven skips concern dimension-specific witnesses; two require
  the unavailable optional `pyvoro` cross-check dependency.
- Representative verified-source P2 comparison on clean `a7bbe5c`: **227 passed**;
  **332 calls / 15,391 occurrences**, including **330 fresh full calls / 15,381
  occurrences** with equal complete row/view/error/work signatures. Existing
  ordinary eager/deferred product-order parity and inverse-realization checks
  pass in the focused/full suites. Required remote CI is recorded on PR #180
  for the exact delivered HEAD.
- Repository flake8, notebook export synchronization, strict documentation build
  and `git diff --check` passed.

The first full local run found 40 diagnostic option-order failures and three
planar assertions that excluded the newly required private capture reference.
The final implementation restores validation order and updates those exact
private-key expectations; the final focused/full runs include these controls.

The existing M1 exact-integer controls and M2 operation-count controls are
retained. Owner lookup still reuses the table index or one consumer-local map;
original ordinals are indexed once per consumed owner. The new association
test is one object-identity comparison per occurrence. Aggregate source checks
need no vertex reconstruction. No new timing or broad performance campaign
was run; the independent performance verdict remains the P1 evidence.

## Reproduction

Use the standard editable native-enabled setup (`python -m pip install -e
".[all]"`) and the corrected source revision above. The observed local runtime
is Linux x86_64, CPython 3.12.14, NumPy 2.5.5. The final differential JSON records
source hashes, clean source revision, interpreter, native hashes and every
comparison. Both native hashes still equal the accepted P2 measurement hashes.

```bash
python -m pytest -q \
  tests/forward/common/test_contact_association.py \
  tests/forward/common/test_normalization_validation_policy.py \
  tests/forward/common/test_contact_products.py
# The recorded 880-case final focused run adds these four files to that command:
# tests/forward/common/test_r3b_strict_inputs.py
# tests/forward/planar/test_api_dispatch.py
# tests/forward/planar/test_native_smoke.py
# tests/fuzz/test_planar_compute.py
python -m pytest -q -rs
flake8 src tests tools benchmarks examples
python tools/export_notebooks.py --check
zensical build --clean --strict

git worktree add --detach ../p2 27d4b7a01d092d2a8c47b534ff1a16c826a553cd
python benchmarks/validate_contact_products.py --baseline ../p2 \
  --output /tmp/g1p-p1-closure-differential.json -- -q \
  tests/forward/common/test_contacts.py \
  tests/forward/common/test_contact_science.py \
  tests/forward/common/test_contact_integer_controls.py \
  tests/forward/common/test_contact_reuse.py \
  tests/forward/common/test_realization_capture.py \
  tests/forward/common/test_realization_reference.py
```

For RED, create a detached `8f76941` worktree, copy the three closure test files
from the corrected revision without changing `src`, install that worktree in a
separate editable environment, and run the first pytest command there. The
maintained tests are the reproducible controls; there is no new acceptance
framework. To verify the supplied archive, run `sha256sum -c SHA256SUMS` from
its extracted root before running any historical reproductions.

## Changed files and bounds

Implementation/test commit `a7bbe5c` changes exactly these files:

```text
benchmarks/contact_product_comparison.py
src/pyvoro2/_internal/boundary_association.py
src/pyvoro2/_internal/boundary_attribution.py
src/pyvoro2/_internal/normalization.py
src/pyvoro2/contacts.py
src/pyvoro2/diagnostics.py
src/pyvoro2/edge_properties.py
src/pyvoro2/face_properties.py
src/pyvoro2/planar/api.py
src/pyvoro2/planar/diagnostics.py
src/pyvoro2/planar/validation.py
src/pyvoro2/result.py
src/pyvoro2/validation.py
tests/forward/common/test_contact_association.py
tests/forward/common/test_contact_products.py
tests/forward/common/test_normalization_validation_policy.py
tests/forward/planar/test_api_dispatch.py
tests/forward/planar/test_diagnostics.py
tests/forward/planar/test_native_smoke.py
tests/fuzz/test_planar_compute.py
```

The comparison-loader change permits the four affected public diagnostic and
validator modules while continuing to verify every other shared P2 source.
The synthetic duplicate-occurrence test fixture now attaches its deliberately
created native occurrence as well as its ordinal. The follow-up evidence commit
adds only this report and `benchmarks/results/g1p-p1-closure/*`.

No unresolved I1–I5/M3 issue is known from these controls; independent closure
review remains pending. Mutable dictionaries are not tamper-proof. Provenance
is operation-local, with no global registry; deepcopy/pickle support is joint
and same-version. A provenance-free raw input cannot authorize a same-operation
aggregate join. Constrained stronger requests can still exhaust and report
unavailable reciprocity while preserving established identities. No default-
budget graph corruption is claimed. Product API, tolerances, attribution/search
policy, native geometry, inverse algorithms and P2 arithmetic are unchanged.
Faster periodic identity and G1b remain outside this correction.
