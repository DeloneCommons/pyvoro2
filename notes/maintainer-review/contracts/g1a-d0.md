# G1a-D0 — Observed boundary attribution: research record

**Research completed; selected contract in
[ADR 0035](../../../docs/development/decisions/0035-unified-observed-boundary-attribution.md).
Not a production implementation or release qualification.**

- Baseline: [0c67d025a2bf4492a9bfdb4268306517a1579371](https://github.com/DeloneCommons/pyvoro2/commit/0c67d025a2bf4492a9bfdb4268306517a1579371),
  tree 7d895806081a2e959d1bdd71fe0b1582b04a80fa; integrated F1-A and F2-A1/A2.
- Predecessor: [G0 public frozen evidence and closure](https://github.com/DeloneCommons/pyvoro2/issues/149#issuecomment-7079961449);
  ADRs 0029–0034.
- Initial investigation and focused reassessment, 29 November 2026.
  The initial study built both native extensions from the pinned source.
  The follow-up reused retained observations and ran targeted mathematical
  and native controls.

This note preserves the useful arguments and bounded observations from both
studies and records subsequent maintainer decisions. All experimental counts
below are reported research results, not tests run by this documentation
change. The accepted contract is maintained in the linked ADR, not a second
normative document here.

## 1. Why the product changed

G0 separates local cells, image-qualified observed identities, global
incidence/winding and independent source diagnostics. The original D0
recommendation used only reciprocal observed contacts. Maintainer discussion
required maximal useful attribution without repairing geometry, both image
references (including original molecule-preserving indexing), and later
partial G1b assembly. Reassessment demonstrated a complete one-sided
candidate bound and selected a reciprocal-first common operation.

This serves cell-oriented analysis, periodic neighbor graphs (including
pbcgraph), molecular-crystal contact and geometry analysis, and inverse
realization. Inspected downstream evidence included pbcgraph at 13955dc8,
molcryst at b96feb85 and chemvoro-research at 05d48d9d; the production
chemvoro repository was unavailable to the initial study. The graph requires
exact image coefficients, not global vertex IDs. A complete observed graph
does not establish mathematical or physical completeness.

Considered alternatives:

- Fixed stencils or nearest-only search miss nonnearest interfaces and
  distinct images of the same owner. A one-site periodic cell requires
  nonzero self-image keys.
- Plane/centroid/area agreement alone is insufficient: different convex
  hexagons can have equal plane, centroid, area and extrema yet disagree as
  whole boundaries.
- Broad point/power search in coefficient space is complete for a declared
  residual model, but severe shear can make a coefficient box huge.
- Direct outward-normal recovery has multiple-root and conditioning
  problems. Not selected as a search contract.
- Full source reconstruction, automatic repairs and polygon union would
  change the product; keep separately scoped source diagnostics.
- Two public attribution modes, separate solvers, global fixed work budget
  and mandatory reduced basis are not justified by the selected workload.

## 2. Mathematical foundations

### 2.1 Coordinate/reference conventions

For row-basis A and origin o, accepted F1-A preparation removes the exact
source lift k=floor((p-o)A^{-1}), projects the local residual through
qualified Q, remaps using represented native lower-triangular L, and stores
K=k+n. v is submitted native position; a is actual stored anchor.
A is preserved; L is the numerical QR-derived representation, not a
unimodular reduction. A future B=UA would be an optional computational
search basis, not an automatic native basis.

The effective numerical family E_i=v_i+K_i L is symbolic. For raw image c,
if (v_j-v_i)-(a_j-a_i)=hL with exact allowed integer h, then

    s = c-K_j+K_i-h,
    a_j-a_i+cL = E_j-E_i+sL.

Reversal negates c, h and s. Self pairs have h=0 and s=c. Exactly represented
source translation p_i'=p_i+t_i A under the same admitted preparation gives
K_i'=K_i+t_i and s'=s+t_i-t_j. Rounded attempted translations or a different
native frame need not satisfy that precondition. Abstract basis change
A'=UA transports coefficients by s'=s U^{-1}; it is not a native
recomputation-invariance claim. Preparation and reporting may lose local
phase (ADR 0034). Do not equate p_j-p_i+sA with the native connector after
reporting. Failed exact relative membership withholds effective shift only.

### 2.2 Directed power compatibility

On captured represented operands, set rho_i=0 for Voronoi, or the exact
square of the stored radius for power. Let D=a_j-a_i+cL, Delta=rho_i-rho_j.
Equality of the pair's powers at owner-local u is

    2D·u = ||D||² + Delta.

The owner side has residual R(u)=2D·u-||D||²-Delta <= 0. For nonzero D the
signed distance is R(u)/(2||D||). Test every boundary vertex with
|R(u)| <= 2||D|| tau_i; test every owner vertex on the owner side within
tau_i. Use exact squared comparisons and signs; require full owner affine
rank and at least one strictly negative residual. A full-dimensional hull
has an interior point (e.g. mean of its vertices), and a sufficiently small
positive blend of that point with a strictly negative vertex gives a
strictly interior negative point. Requiring the generator or the mean
itself to lie strictly on the negative side rejects legitimate power/thin
cells.

Projection onto the candidate plane preserves D-normal triple products.
In the fixed outward cycle order require distinct projected vertices,
nonzero projected edges, positive projected signed area and

    D·[(u_(k+1)-u_k) × (u_l-u_k)] >= 0

for every edge k and vertex l. Each edge supports the convex hull.
Positive dimension, distinct vertices and the supporting orientation
exclude backtracking, repeated winding and self-intersection, without
discarding correctly ordered collinear vertices. Consecutive turns alone
are insufficient (G0 pentagram). In 2D independently require nonzero
projection and positive D dot the fixed-order right normal (owner interior
on the left). In 3D reverse the documented inward native cycle for outward
tests. Projection is a validity witness only, not replacement geometry.
For verified inactive-axis walls use their supporting plane and side
instead. Do not orient a power face by the direction from generator to face.

### 2.3 Compact reciprocal translation region

For two captured occurrences with anchors a_i,a_j and local vertex lists
U_i,U_j, a matched reversed cyclic slot (or reversed segment endpoint)
must satisfy ||a_i+u_k-a_j-v_phi(k)-cL|| <= tau_ij. For each coordinate q
define

    b_min=(a_i-a_j)_q + min(U_i,q)-min(U_j,q),
    b_max=(a_i-a_j)_q + max(U_i,q)-max(U_j,q).

Each coordinate error is bounded by the Euclidean threshold, so both
extrema require the same translation within tau_ij. Necessarily

    max(b_min,b_max)-tau_ij <= (cL)_q <= min(b_min,b_max)+tau_ij.

An empty interval excludes the pair; otherwise width <= 2 tau_ij.
Compute anchor differences and extrema from represented local operands,
not rounded absolute reporting coordinates. This is a necessary region;
check whole correspondence and both directed predicates. Equal extrema or
a unique translation in this box does not establish reciprocity.

### 2.4 Complete one-sided power ball

Let q be the exact mean of the owner-local boundary vertices. The average
signed residual has absolute value <= 2||D|| tau_i. Set t=||D-q||;
expanding the square gives

    t² <= ||q||² - Delta + 2||D|| tau_i
       <= ||q||² - Delta + 2(t+||q||) tau_i,
    (t-tau_i)² <= (||q||+tau_i)² - Delta.

Hence every compatible image lies in a ball centered on q in connector
space with radius tau_i+sqrt((||q||+tau_i)²-Delta). A certified negative
radicand excludes that eligible owner. For cL, subtract a_j-a_i from
the center; enclose the ball in a Cartesian box using sound outward
bounds. Complete enumeration and independent directed predicates are
required. Fallback does not prune owner/image alternatives based on
occupied mates or create a reciprocal pointer.

For an exact plane n·u=h, ||n||=1, D=lambda n, lambda>0, the alternative
equation is lambda=h +/- sqrt(h²+rho_j-rho_i). Both roots can be positive,
a double root is ill-conditioned and a thin observed face can have a poor
fitted normal. Rounding reconstructed coefficients does not establish
uniqueness. The ball bound does not require estimating a normal.

### 2.5 Exact triangular enumeration

Let the represented native rows be (a,0,0), (b_x,b_y,0), (c_x,c_y,c_z)
with positive diagonal. Given the necessary Cartesian intervals for
t=cL, enumerate integers z from exact ceil/floor bounds of t_z/c_z.
For each prefix enumerate y from bounds of (t_y-z c_y)/b_y, then x
from (t_x-y b_x-z c_x)/a. In rectangular geometry fix inactive axes
to zero; nonperiodic geometry has only zero shift. This enumerates every
coefficient in the supplied box. Use wide integers and exact/outward
endpoints. Sound filters may discard impossible candidates, never rank
a winner.

A shear of 100 in two dimensions can make translation (0,1) have
coefficients (-100,1); the triangular search need not walk all those
x-coefficients. Small diagonals can nevertheless cause many empty prefixes.
Cap pathological search work per occurrence/phase, not the number of
ordinary cells. Count eligible mate/owner probes and prefix extensions
(including direct zero-shift tests), share one allowance across alternatives,
and keep an independent fallback allowance. Both reciprocal endpoints
must complete their alternative universe; exact search does not certify
native producer error. B1 deferred, C1 independent, C4 within G1a.

### 2.6 Tolerance and measure details

Use owner-local bounding-box diagonal S_i, tau_i=atol+rtol S_i,
tau_ij=max(tau_i,tau_j). The reassessment's deterministic scale is an
outward dyadic square-root enclosure: X is the exact sum of squared side
lengths; for X=n/d>0 in lowest terms, e=(bit_length(n)-bit_length(d))//2-80,
b=2^e, S_i=b times the least integer k with k²>=X/b². X=0 gives zero.
Use the represented binary64 coefficients exactly (rtol=1e-10, atol=0).
This specifies the threshold; efficient equivalent implementations are
delegable. Generation-only square-root bounds may be any sound enclosing
bounds. A finite nonnegative absolute override replaces this policy.
Origin, common radius, lattice norm and image coefficient do not enter
the scale. Thin tolerated faces may have appreciable angular uncertainty.
No universal error theorem follows.

The existing face-property measure is the norm of the oriented vector
area A_vec=1/2 sum[(u_k-u_0) × (u_(k+1)-u_0)], not the sum of magnitudes
of triangles used for centroid weighting. Reuse it safely from local
operands; nonplanar vector-area magnitude is not a uniquely defined surface
area. A whole matching with endpoint discrepancies <= tau implies
|ell_i-ell_j|<=2 tau in 2D and after orientation alignment
||A_i-A_j|| <= tau(P_i+P_j)/2 in 3D (express the area difference in terms
of midpoint vertices and bounded difference vectors). No independent
arbitrary area epsilon or automatic averaging. Retain both directional
measures, including small positive faces. Invalid/zero observed rows remain
evidence and block strict coverage.

## 3. Bounded experiments

The initial report's fresh builds passed 20 same-operation capture tests.
It surveyed 102 returned controls across 17 domain variants and three
input conventions, and 131 main native calls (129 returned, 2 standard
dropped-insertion errors). Analytic BCC/FCC, nonnearest-image and source
translation covariance controls agreed with their expected sets. A research
reciprocal spike processed 6,174 occurrences (372 wall-labelled, 5,802
nonwall), pairing 2,901 reciprocal pairs. It tested 8,472 eligible pairs,
17,082 coefficient prefixes and 5,802 candidate translations; maximum
whole-boundary discrepancy / local span was about 1.74e-14. Exact search
prototype passed 240 independent inverse/corner-oracle comparisons and
36 analytic pair instances across dimensions/masks. Synthetic shear 2^70
yielded three reciprocal prefixes for one candidate vs a very large broad
coefficient region; not a claim that native admission covers that case.

The follow-up forced fallback on all 4,300 nonwall occurrences in 16
selected retained cases (seven 48-site clouds, masks, skew/reflected frames,
BCC/FCC, nonnearest and hidden-site contexts, off-site power generator).
All had complete locally unique identity under the probe's predicates:
4,340 owner searches, 12,558 prefixes, 4,392 box candidates; maximum six
prefixes and two box candidates per boundary, about 8.92 s in unoptimized
Python exact-rational research. Exact weak-convexity controls accepted
ordered collinearity and rejected backtracking, bow tie, pentagram, repeated
vertex and zero area. A thin-cell control confirmed that strict interior
existence need not require a negative owner mean.

An admitted small-diagonal arithmetic stress basis with rows (M,0,0),
(M-1,1/M,0),(0,0,1), M=524288, exhausted 10,000 prefixes before any
candidate leaf; no native tessellation was executed on that basis.
This is a remaining enumeration limitation, not universal cheapness.

These were selected research workloads, not a production benchmark or
qualification. Retained native vertices were exported globally then
differenced; prepared radii were used based on source storage paths.
Neither proves direct-local capture or actual stored-operand association.
The initial spike did not verify every wall or all final local predicates.
Representative molecular/atomic workloads, cross-platform producer behavior
and large-system costs remain acceptance measurements. The follow-up's
resolved independent builder-readiness review applies to the proposed
design, not production implementation.

## 4. Insertion defect and upstream correction

### Reproduced baseline

For [-1,1)^d with one block per axis, equal-weight sites at zero and
(t,0,...), t=nextafter(1,0)=1-2^-53, the second is strictly interior.
The rounded subtraction t-(-1) becomes 2; nonperiodic block index is nx,
and native put returns without insertion. Standard compute notices a
missing output ID; power compute falsely supplies an empty record.
The exact equal-weight bisector is at t/2 and the second cell is positive.
A one-cell result can still pass total-volume checks.

The reassessment reproduced the problem across compute, locate and ghost
routes: locate at x=0.75 returns the wrong owner; a ghost at x=0.75 has
expected measure t*2^(d-2), but faulty outputs were 1.25 in 2D and 2.5 in
3D. A dropped planar ghost can look empty, whereas the spatial selected-ghost
check raises. The supplement records 80 isolated route observations, 12
vendor population probes and 24 exact analytic checks. This is one shared
defect demonstrated across routes, not an estimate of occurrence frequency.

Source: pinned [3D vendor put_remap](https://github.com/DeloneCommons/pyvoro2/blob/0c67d025a2bf4492a9bfdb4268306517a1579371/vendor/voro%2B%2B/src/container.cc#L174-L190),
[2D vendor put_remap](https://github.com/DeloneCommons/pyvoro2/blob/0c67d025a2bf4492a9bfdb4268306517a1579371/vendor/voro%2B%2B/2d/src/container_2d.cc#L169-L181).
Both use rounded (x-ax)*xsp; nonperiodic invalid indices return false.
Failure to detect lost sites in other operations belongs to pyvoro2.

### Maintainer follow-up, after both studies

Source inspection of upstream dev at
[61099f682c6672a275b6be7de5923f2a1a7bf05e](https://github.com/chr1shr/voro/commit/61099f682c6672a275b6be7de5923f2a1a7bf05e)
found a correction in the reorganized
[3D](https://github.com/chr1shr/voro/blob/61099f682c6672a275b6be7de5923f2a1a7bf05e/src/container_3d.cc#L439-L462)
and [2D](https://github.com/chr1shr/voro/blob/61099f682c6672a275b6be7de5923f2a1a7bf05e/src/container_2d.cc#L438-L456)
source: on a nonperiodic axis, if the rounded upper index is outside
the block array but x<=upper bound, place it in the last block without
moving x. The older upstream 2d/src copy still has the old branch.
The modern source's closed-wall convention differs from pyvoro2's half-open
input contract. This is a source-level finding, not an executed upstream
regression result. The separate locate remap routine does not contain
this same upper-index correction; do not infer general query-admission
closure or active-axis safety from the insertion patch.

The maintainer requires the known insertion cause to be corrected under
ADR 0028, with a minimal equivalent backport after pinned upstream and
vendored reproductions, preserving strict containment and all existing
F1/F2 guards. Mandatory primary population validation remains necessary
even after patching. Preserve genuine empty power cells, independent
ghost queries, no-op empty ghost batches and empty-query locate insertion
checks. If upstream execution disagrees with source reasoning, investigate
the narrow discrepancy before choosing a different fix. Document the patch
inventory and review it on future upstream migration.

A separate review of other small upstream fixes may be useful; investigate
concrete defects and benefit individually under ADR 0028, not a blanket
backport or G1a prerequisite.

## 5. Acceptance material for the two implementation issues

Package 1: native evidence and ordinary insertion correctness.

- Reproduce baseline failure and pinned upstream correction in the
  actual modern 2D/3D paths; independently verify expected positive
  equal-weight measures and correct owners. Cover axes, inactive axes
  in partial masks, ordinary nearby and genuinely out-of-bounds inputs,
  standard/power compute/locate/ghost and empty query lifecycle. Verify
  unchanged stored coordinates for corrected admitted cases; retain
  half-open policy. A remaining uninserted primary record must raise,
  not pretend to be geometric emptiness (use an independent insertion-
  failure control, not the now-corrected witness).
- Check primary population before search/cell evaluation in all 18 native
  routes; primary-only counts versus periodic images, distinct IDs, sentinel
  identity, genuine hidden/dominated cells, retained F2 pre-put controls
  and exemptions. Count suffices for presence but not unchanged coordinates
  or pair separation.
- Capture actual stored ID/anchor/radius and compute disposition before
  synthetic empties and ID remapping; exercise permuted IDs/block order,
  inserted native-empty sites and direct local geometry at large origin.
  No reconstructed local offsets or added optional geometry cost on plain
  calls. Verify owned immutable data and later mutation isolation.
- Native checks and independent review per existing workflow and ADR 0028;
  no general vendor qualification project.

Package 2: one attribution kernel, public access and integration.

- Complete matrix (3D Box, 8 orthorhombic masks, both admitted PeriodicCell
  handedness signs; planar Box and 4 rectangular masks; each standard,
  weights and radii). Independent wall/self-image and inactive-axis controls.
- Exact box enumeration against independent bounded lattice oracles, whole
  reversed cycles/endpoints, mutual uniqueness independent of search order,
  known seed alternatives, nonnearest/multiple/self-images, same-plane
  distinct polygons. Complete one-sided bound, two positive roots,
  complete-zero/one/many/incomplete, missing/native-empty and incompatible
  mates, no pruning by used mates or normal guesses. Unrelated results
  survive exhaustion; no invented reciprocal pointer.
- Accept ordered collinear slots unchanged, reject stars/bow ties/backtracking/
  repeated/zero geometry as invalid or degenerate; keep tiny positive
  boundaries, off-site generators, thin cells and reflected orientation.
  Directed measures and exact reference transport, reversal, translated
  source indexing, failed effective transport retaining anchor identity,
  wide integer tuples, mutation/copy/pickle consistency.
- Cell and graph views share one authoritative table; deduplication does
  not merge geometry. Explicit partial and strict coverage in both
  references. Boolean realization tests include one-sided positives,
  unknown unrequested keys, complete-not-observed negative, ambiguous
  scalar measure. Include implicit planar diagnostics, normalization
  requirements, property behavior for unavailable image, and actual API
  removals (including planar ghost shift options); update documentation,
  examples and release/migration notes without a legacy engine.
- Named BCC/FCC, asymmetric power cells and representative ordinary scientific
  systems; evaluate actual refusal reasons, prefixes and useful runtime
  overhead. Tune private cap without changing predicates. No benchmark or
  extra standing CI framework required.

Retain the weighted-cross G0 negative control: points (+/-1,0,1/2),
(0,+/-1,1/2) in [-2,2]^2 × [0,1], weights (epsilon,epsilon,0,0)
implemented with direct radii. On x=0 the exact positive face extends
over -epsilon/2<=y<=epsilon/2 and 0<=z<=1, area epsilon. For epsilon=2^-20
native returns the facet; at epsilon=2^-52 its payload is identical to
epsilon=0 without that facet, even though radius 2^-26 is exactly
represented. The initial study reproduced this. Successful observed
attribution cannot distinguish identical payloads or certify source
completeness. This control is not a requirement to reconstruct a missing facet.

## 6. Evidence catalogue and publication

Complete research artifacts generated during the investigations:

- Initial: pyvoro2-G1a-D0-design.pdf and
  pyvoro2-G1a-D0-reproducibility.zip (report source, exact translation probe,
  retained native observations and analytic results, source provenance and
  manifest).
- Follow-up: pyvoro2-G1a-D0-revised-contract.pdf and
  pyvoro2-G1a-D0-followup-evidence.zip (targeted power-ball/geometry/resource
  probes, isolated insertion-route observations, vendor population probes,
  analytic controls, resolved independent review, report source and
  reproducibility instructions). It references the earlier archive rather
  than duplicating it.

The maintainer published both ZIP archives in the
[PR #173 archival comment](https://github.com/DeloneCommons/pyvoro2/pull/173#issuecomment-7263848824).

| Published attachment | SHA-256 of original research archive | Size (bytes) |
| --- | --- | ---: |
| [Initial reproducibility archive](https://github.com/user-attachments/files/35585126/pyvoro2-G1a-D0-reproducibility.zip) | `46a33f4661e14015bc8494243cdce4b1bc8bfae19b0a05a96ccfc932aa2e663f` | 1088672 |
| [Focused follow-up evidence](https://github.com/user-attachments/files/35585125/pyvoro2-G1a-D0-followup-evidence.zip) | `2f98359e77129859e50ebb086f003d9cf02792ab547c5c8343bf8f1614e216a4` | 129414 |

Hashes were computed from the original research ZIP bytes during PR #173
review, not from a fresh download of the GitHub attachments (binary
attachment retrieval was unavailable). ZIP CRC checks and all 25 initial
and 33 follow-up listed SHA-256 checks passed; the follow-up manifest
matches the initial archive's SHA-256 and all 32 listed file sizes/hashes.
The initial ZIP includes its compiled PDF. The follow-up ZIP includes
the revised report's Markdown/TeX sources and build instructions, not
the separate compiled PDF. The table provides expected hashes for
verification after downloading the public copies.

The earlier public G0 archive remains linked above. Preserve archival
research separately from the governing ADR; later implementation results
belong in their own tests/PR review records.
