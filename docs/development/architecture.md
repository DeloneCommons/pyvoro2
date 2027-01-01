# Architecture

This document has three roles. It describes the **factual v0.6.3
implementation**, which is the software baseline used by the separator-inverse
manuscript, records the **v0.7.0 release architecture**, and explains
the **v0.8 implementation retained by the reboot** and its accepted successor
contracts.

!!! note "Current and historical documentation"
    The v0.6.3 section remains a historical manuscript baseline. The v0.7
    sections explain the architecture established by the released v0.7.0
    contract. Current sections describe the feature-free v0.8 cleanup fixed by
    ADR 0006. Lifecycle status is finalized in the
    [v0.8 API inventory](api-inventory.md).

## Reboot authority

[ADR 0027](decisions/0027-v0.9-reboot-from-v0.8.md) governs the operational
transition from published v0.8.0. The factual implementation below remains the
baseline. Historical v0.9 designs and ADRs 0018–0026 are not adopted, and
the geometry-layering direction is selected by
[ADR 0029](decisions/0029-image-qualified-geometry-and-optional-global-complex.md).
ADR 0035 selects unified observed attribution; both packages are independently
accepted and integrated through PRs #174/#175. Selectable evidence under
[ADR 0036](decisions/0036-selectable-contact-evidence-and-verification.md) is
independently accepted and integrated through PR #180. The
[sequencing plan](plans/functional-sequencing.md) records P3's independent acceptance
and integration through #184, closure of #181 and completion of the selected
shared-contact performance campaign. The result lifecycle was accepted and
integrated through [PR #187](https://github.com/DeloneCommons/pyvoro2/pull/187).
The independently reviewed F1-A1 user-lattice contract was accepted
in [ADR 0030](decisions/0030-exact-user-lattice-and-native-admission.md).
PR2 owns the curated historical inventory. Earlier future-facing prescriptions
do not fix the architecture of possible new inverse models.

### Observed complex

The provisional [observed complex](../guide/observed-complex.md) implements
[ADR 0029's selected contract](g1b-observed-complex.md) under
[#190](https://github.com/DeloneCommons/pyvoro2/issues/190). Independent
acceptance remains pending. One 2D/3D engine assembles an
oriented periodic incidence quotient from admitted local charts and translated
attachment occurrences. Established reciprocal correspondence supplies the
first input, subject to complete catalogue, local and global consistency checks.
Abstract incidence, metric agreement, globally injective embedding and source
completeness remain distinct claims.

The result publishes reciprocal contacts before the independent complex
attempt. `_internal/complex_input.py` checks the partition and owner charts.
`_internal/complex_assembly.py` solves integer transports and checks signed
translated attachments. Top rows use the captured input order, including empty
slots for generators without charts. Only the lower ranks need occurrence
classes. `_internal/complex_geometry.py` handles exact means, reporting,
original descriptors and signed moments of lifted shared boundaries.
`complex.py` exposes immutable image views and compact exports. It reads
the ordered attachments on demand for geometry. Traversal skips the moment
calculations. The assembly engine consumes checked charts
without depending on contact search. Prefer considering separately scoped native lineage
after G1b and before realization-heavy inverse development; #182 remains open.
Concrete I0 correctness and algebraic I1 work remain independent. See the
[admission evidence and sequencing](plans/functional-sequencing.md#g1b-d0-completed-admission-research-and-selected-direction).

## Architectural principles

1. **Forward tessellation is a first-class core.** pyvoro2 remains useful
   without inverse fitting.
2. **Power weights are mathematical; radii are a backend representation.**
3. **Two and three dimensions are explicit.** Common concepts should align,
   but unsupported parity must not be implied.
4. **Observation data and realized geometry are separate layers.**
5. **Exact inner problems and realization-aware outer algorithms are separate.**
6. **Diagnostics are part of the scientific result.** Non-identifiability,
   infeasibility, empty cells, and wrong periodic images should be inspectable.
7. **API evolution is explicit and time-bounded.** v0.7 provides one documented
   transition release; ADR 0006 removes compatibility-only routes in v0.8.
8. **Real downstream use validates stability.** The chemvoro-shaped integration
   workflow tests the current canonical contract.

## Architecture at a glance

| Layer | Historical v0.6.3 state | Current v0.8 contract |
|---|---|---|
| Native backends | Separate 3D and legacy planar Voro++ extensions | Preserve explicit dimensional capabilities and backend isolation |
| Forward Python API | Mature domain and operation layers, but asymmetric result containers | Return one dimension-neutral `TessellationResult` by default, with explicit supported raw output |
| Inverse API | Separator fitting under `pyvoro2.powerfit` with broad top-level re-exports | Stable high-level workflow at `pyvoro2.inverse`, advanced ownership at `pyvoro2.inverse.separator`, and no compatibility shim |
| Downstream boundary | Rich records and reports exist, but some callers still need implementation knowledge | Support chemvoro through documented weights, IDs, geometry, and diagnostic contracts |

## Historical implementation baseline: v0.6.3

### Native backend and build layer

The build is defined by `CMakeLists.txt` and scikit-build-core.

- `cpp/bindings.cpp` builds the 3D `_core` pybind11 extension against the
  vendored Voro++ 3D sources.
- `cpp/bindings2d.cpp` builds the planar `_core2d` extension against the
  vendored legacy Voro++ 2D sources.
- `vendor/voro++/` contains the backend snapshot and its upstream licenses.

The Python layer imports the native modules lazily. Importing pyvoro2 and
building its documentation can therefore work without an extension present,
while geometry operations raise an informative error if no compiled backend is
available.

### Spatial forward layer (3D)

The top-level `pyvoro2` namespace is the 3D public surface.

- `domains.py` defines `Box`, partially periodic `OrthorhombicCell`, and fully
  periodic triclinic `PeriodicCell`.
- `api.py` implements `compute`, `locate`, and `ghost_cells`.
- `_inputs.py` centralizes public coercion and validation.
- `_domain_geometry.py` resolves domain geometry for internal consumers.
- `_face_shifts3d.py` reconstructs periodic image labels on realized faces.
- `_cell_output.py` and related helpers shape backend output.

In the v0.6.3 baseline, the ordinary 3D compute path returned a list of Python
cell records. Diagnostics, normalization, and annotations were requested
through separate functions or compute options; that release had no universal
result object. The current v0.8 behavior is described separately below.

### Planar forward layer (2D)

`pyvoro2.planar` is an explicit namespace with its own backend-specific domain
and operation code.

- `planar/domains.py` defines planar `Box` and rectangular periodic
  `RectangularCell`.
- `planar/api.py` implements planar `compute`, `locate`, and `ghost_cells`.
- `planar/_edge_shifts2d.py` reconstructs periodic image labels on edges.
- `planar/result.py` defined `PlanarComputeResult`, a separate optional
  structured wrapper for raw cells, diagnostics, and normalized output.
- planar diagnostics, normalization, validation, and duplicate checks live in
  their corresponding modules.

The v0.6.3 planar API therefore had a structured result path that the 3D API
did not. The current v0.8 tree described below aligns the common result concept
without pretending that every backend capability is identical.

### Shared post-processing and scientific utilities

The top-level Python package adds behavior that is not merely a direct binding:

- duplicate detection and pre-backend safety checks;
- tessellation diagnostics and strict validation;
- vertex and topology normalization;
- face/edge geometric annotations;
- periodic graph-ready neighbor image labels;
- optional 2D and 3D visualization helpers.

These utilities depend on public cell records and domain semantics. They are
part of the forward scientific interface and must remain usable by downstream
packages independently of inverse fitting.

### Separator-based inverse layer

The v0.6.3 inverse implementation lived in `pyvoro2.powerfit`.

| Module | v0.6.3 responsibility |
|---|---|
| `constraints.py` | Resolve pair indices, periodic shifts, connector geometry, target values, and confidence weights. |
| `model.py` | Define mismatch losses, hard feasible sets, soft penalties, and regularization. |
| `problem.py` | Centralize prediction formulas, algebraic diagnostics, bounds, gauge canonicalization, objective evaluation, and public problem export. |
| `solver.py` | Solve the fixed-observation inverse problem and package low-level results. |
| `realize.py` | Compute a power tessellation and match requested pairs/images to realized boundaries. |
| `active.py` | Run the realization-aware hysteretic active-set outer loop. |
| `report.py` | Convert structured numerical results into JSON-friendly records and reports. |
| `transforms.py` | Convert between weights and backend-compatible radii. |
| `types.py` | Shared public dataclasses. |

That package exposed much of this surface both through
`pyvoro2.powerfit` and by top-level re-export from `pyvoro2`. That is convenient
for existing users, but it creates a large accidental top-level stability
surface.

### Core data flows

The inverse flows use the current canonical names for clarity. The v0.6.3
implementation exposed the same roles through the historical names recorded in
the [advanced separator API inventory](api-inventory.md#advanced-separator-api).

#### 3D forward computation

```text
points + IDs + domain + mode + radii/options
    -> Python validation and domain resolution
    -> _core Voro++ execution
    -> Python cell records
    -> optional face shifts / diagnostics / normalization / annotations
```

#### Planar forward computation

```text
points + IDs + planar domain + mode + radii/options
    -> planar validation and domain resolution
    -> _core2d execution
    -> planar cell records
    -> optional edge shifts / diagnostics / normalization
    -> raw records or PlanarComputeResult
```

#### Fixed-observation separator fit

```text
raw pair observations
    -> resolved SeparatorObservations
    -> FitModel + SeparatorFitProblem
    -> graph/connectivity and hard-feasibility analysis
    -> quadratic or iterative solver
    -> SeparatorFitResult
    -> optional conversion to radii
```

#### Realization-aware fit

```text
fitted weights/radii
    -> forward power tessellation
    -> requested pair/image matching
    -> RealizedPairDiagnostics
    -> optional active-mask update and refit
    -> SelfConsistentPowerFitResult
```

The fixed-observation fit and the realization-aware outer loop are intentionally
separate computations.

## Current v0.8 implementation status

### Private pure-Python helper ownership

Private pure-Python implementation helpers now have one explicit package,
`pyvoro2._internal`. The package initializers contain no convenience imports:
internal callers import the concrete module that owns the behavior. The current
ownership is:

| Ownership | Modules | Reason |
|---|---|---|
| Dimension-neutral | `_internal.cell_output`, `_internal.inputs`, `_internal.power_input`, `_internal.validation`, `_internal.weight_transforms` | Raw-record post-processing is parameterized by measure and boundary keys; strict scalar/array validation and input coercion are parameterized by dimension; power-input resolution and weight/radius conversion have no dimension-specific geometry. |
| Spatial/3D | `_internal.spatial.domain_geometry`, `_internal.spatial.domain_utils` | These helpers use the 3D domain classes, three-component lattice operations, or realized face geometry. |
| Planar/2D | `_internal.planar.domain_geometry` | These helpers use the planar domain classes, two-component lattice operations, or realized edge geometry. |

The obsolete root helper modules and private modules under `pyvoro2.planar`
are absent rather than retained as forwarding shims. `_internal` is not public
API, and implementation-module metadata such as a public function's
`__module__` value does not make an internal path stable. Stable public
weight/radius functions continue to be exported from `pyvoro2` and
`pyvoro2.inverse`.

`pyvoro2.__about__` remains root-owned package metadata because the build
backend reads the version assignment from that file; it is not an
implementation-helper namespace. The compiled extension modules
`pyvoro2._core` and `pyvoro2._core2d` also remain at the package root and keep
their existing lazy loading paths.

### Lazy import boundaries

Plain `import pyvoro2` loads the public pure-Python forward/result surface and
the `pyvoro2.planar` namespace, but it does not import `pyvoro2.inverse`,
`pyvoro2._core`, or `pyvoro2._core2d`. Importing `pyvoro2.inverse` or
`pyvoro2.inverse.separator` also does not load either native extension.

The spatial wrapper imports `_core` only when `compute`, `locate`, or
`ghost_cells` first needs the 3D backend. The planar wrapper does the same for
`_core2d`. Documentation builds and inverse-only work can therefore import the
package without a compiled extension; a forward geometry operation raises an
informative `ImportError` when its required native module is unavailable. Lazy
loading does not change ownership: `_core` and `_core2d` remain root-owned
internal native extensions, while `_internal` owns only pure-Python helpers.

### Native construction safety boundary

The public spatial and planar wrappers apply strict source-type, shape,
finiteness, and range validation before native dispatch. Exact integer policy
lives in `_internal.validation`, shared forward coercion lives in
`_internal.inputs`, and dimension-specific geometry adapters provide validated
native bounds or an owned periodic snapshot.

Every function in the 12-route spatial and 6-route planar native construction
matrix then calls the common C++ preflight before constructing Voro++. The
preflight validates converted arrays and controls, checks every derived C++
`int` and byte-count operation, proves the finite constructor arithmetic used
by the current vendored sources, and enforces the aggregate 1-GiB cap on known
eager construction allocations. The direct `_core` and `_core2d` routes are
therefore defensive even when the public wrapper is bypassed. Their preflight
also requires primary half-open coordinates for every inserted generator and
uses local complete candidate scans to reject persistent and temporary-ghost
pairs within the fixed backend-safety floor before any `put()`. Locate queries
are not insertion-checked. Exact original
Python type semantics remain the wrapper's responsibility because pybind11
conversion may already have erased that information. ADR 0010 fixes the
ordering, resource policy, source-trace requirement, and R3-A scope.

### Strict public values and pragmatic ownership

Public exact integers use non-Boolean index-protocol semantics, and public
Boolean flags accept only Python or NumPy Boolean scalars. Arrays are checked
for their original numerical category, shape, and finiteness before dtype
conversion. Boolean masks are likewise checked before conversion. The shared
rules live in `_internal.validation` and `_internal.inputs`; public forward,
domain, duplicate, normalization, diagnostic, and separator entry points apply
them before reductions, integer casts, linear algebra, solver loops, or native
dispatch.

Domain structure is canonical Python data: bounds, triclinic vectors, and
origins are owned nested tuples of built-in floats, while periodic flags are
owned tuples of built-in Booleans. Retained numerical inputs are owned
C-contiguous read-only arrays. This protects a frozen/value object from caller
mutation without deep-freezing raw nested tessellation records or
solver-created result graphs. In the published v0.8 baseline, `PeriodicCell` additionally required a
right-handed basis at construction. Remapping proves every returned lattice
shift representable as signed int64 before conversion. Normalization treats
mutable raw cell records as a fresh public boundary, validates all consumed
integer metadata before topology-key construction, and rejects an
unrepresentable coordinate/tolerance quantization relationship before
constructing topology or applying annotations. This keeps normalization
independent of NumPy warning and floating-point error settings while leaving
the raw records themselves mutable. ADR 0011 fixes this R3-B contract and its
boundary from R4–R9.

For the current `dev` implementation, [ADR 0030](decisions/0030-exact-user-lattice-and-native-admission.md)
narrowly supersedes the constructor-level handedness and numerical admission:
`PeriodicCell` now accepts both handedness signs for finite binary64 rows with
exactly nonzero determinant, and exposes four provisional exact user-coordinate
helpers. A2 (#159) extends native use to both signs without relaxing the other
numerical admission checks; the historical v0.8 account remains unchanged.

`_internal.native_periodic_frame` owns one sign-normalized nonpivoted QR of
`A.T`, qualified for finite positive triangular parameters, exact-source parity,
orthogonality and row-relative backward consistency. Public backend helpers
and detached spatial snapshots share it. Each forward operation reuses its
snapshot for native parameters, coordinate conversion and reporting. The common
reporting helper reverses present face and vertex-adjacency cycles under a
reflection, after native-coordinate face-shift inference, preserving the native
inward winding convention. Locate transforms owner positions without cycles.
See [accepted ADR 0031](decisions/0031-qualified-native-periodic-qr-frame.md) for
formulas, gates and review status. Neither the approximate frame relation nor
preserved integer image labels establishes exact source/native equivalence.

`_internal.native_remap` shares exact dyadic scalar reduction across rectangular
2D/3D and one-pass triangular z/y/x remapping. Public and detached wrappers use
the same arithmetic; the snapshot is no longer passed as a public method's
`self`. Wide Python coefficients are checked only at final int64 materialization,
including unreturned legacy shifts. Public composite Cartesian remapping also
reuses one qualified frame. [Accepted ADR 0032](decisions/0032-native-primary-remapping.md)
records the numerical chart, represented rectangular period, nonoverlapping
epsilon neighborhoods and narrow supersession of ADR 0011's intermediate range
checks. A1 exact user operations, A2 QR and internal NaN reporting remain distinct.

`_internal.native_periodic_preparation` coordinates stable source lifting for
Cartesian remap and inserted triclinic generators. A narrow iterator in
`exact_user_basis` shares A1's bounded immutable integer basis/cofactor data and
returns `k=floor((p-o)@inverse(A))` and exact dyadic residual `r=p-o-k@A`.
The coordinator evaluates each complete dot with the operation's represented
Q using integers, rounds once, calls the unchanged R reducer, then checks
combined `K=k+n` at the int64 destination. It introduces no second frame,
source rebasing, persistent operation state or magnitude-dependent fast path.
The stable remap differs from composing separately rounded public helpers;
its Cartesian view uses the existing reporting transform. Fractional locality
need not make the Cartesian residual small: projection rounding can discard
local phase before reduction and change prepared duplicate decisions. See
[Accepted ADR 0034](decisions/0034-stable-source-lifting.md).

### Certified periodic minimum-image geometry

The dimension-neutral private module `_internal.periodic_images` is the one
mathematical source for inferred periodic nearest images and for the distance
of periodic duplicate pairs that the current scanners evaluate when wrapping
is enabled (`wrap=True`, or `duplicate_wrap=True` in forward operations).
Spatial and planar domain adapters provide canonical row-oriented lattice
vectors and periodic-axis masks; they do not implement separate image
algorithms.

Rectangular 2D and orthorhombic 3D domains use exact per-axis floor/ceiling
choices. Fully periodic non-orthogonal 3D cells align the supplied binary64
coordinates and basis to exact dyadic integers, prepare an exact rational
basis inverse, derive a finite coefficient box from an incumbent norm bound,
and exact-compare every integer candidate in that box. Successful private
results include exact distance keys and deterministic work metadata. A bounded
seed can tighten the box, but it has no correctness authority. Fully periodic
3D source bases admit either exact nonzero determinant sign and all eight signed
nonzero diagonal patterns. Planar and partially periodic diagonal validation
still requires positive lengths. Coefficient-space tie semantics are unchanged.

Separator inference derives an orientation token from the resolved internal
site indices within the fixed resolved problem. External ID values remain
metadata and do not participate in geometric tie selection. This makes exact
ties respect lattice translation and pair reversal without introducing a
point-array permutation invariant or public tie mode. Explicit observation
shifts remain authoritative and bypass inference. The public `image_search`
parameter keeps its default and exact non-negative-integer contract but is only
a capped incumbent-seeding hint. If exact certification would exceed the
frozen private candidate budget or signed-int64 shift contract, the operation
raises a structured private runtime error without an approximate fallback.

Periodic duplicate distance evaluation consumes the same primitive. Mandatory
forward safety always wraps; `duplicate_wrap=False` selects the established
unwrapped Cartesian distance only for optional user-threshold diagnostics.
ADR 0012 fixes the exact problem, proof box, tie rule, and resource/cache
policy.

Separator connector construction passes original source endpoints to the exact
image kernel and evaluates explicit fixed-shift affine differences once before
rounding. Native preparation is not a source-geometry prerequisite. Canonical
separator distances continue to derive from the rounded connector.

Spatial and planar `compute` share private workers and the accepted
`_internal.realization_reference` transport. G1a replaces the former private
matching entry with ordinary compute plus `contacts="identity"`. The common
evidence retains submitted coordinates, nominal preparation coefficients,
represented native lattice, stored native anchors and their presence mask.
Exact relative lattice membership and wide coefficient transport establish
effective identities. Unavailable effective identities prevent Boolean inverse
realization decisions; they do not erase valid anchor identities. See
[Accepted ADR 0033](decisions/0033-source-connectors-and-realization-reference.md).

G1a package 1 provides the private `_compute_with_native_evidence` entry
in both APIs, sharing those workers, preparation and the single native call.
It returns `(ordinary_result, NativeEvidence)` without changing public compute.
The optional native sink reads each actual inserted ID, anchor and power radius
independently of `compute_cell` success, including inserted native-empty sites.
Successful cells contribute direct native-local vertex tuples and original
boundary-index tuples, labels and ordinals. No global-coordinate subtraction,
attribution, cleanup, normalization or second tessellation occurs during capture.
The original 3D cycles remain native even when Cartesian reporting reverses them
for an improper frame. Malformed capture raises an operation error.

`_internal.native_evidence` owns immutable generator/boundary tuples and a
`RealizationReference` with submitted coordinates, nominal preparation shifts,
actual lattice, anchors/presence and periodic mask. Records associate by actual
internal ID, with external IDs and original source/domain association retained.
The same frame supplies reporting matrix, origin and parity; resolved power
metadata is snapshotted. Numeric arrays retain immutable bytes, shape and dtype; readers get fresh
array headers and disposable reference/power views. Neither re-enabled data
writes nor dtype/shape changes can alter authoritative evidence. Raw output
and input mutation cannot change it. A local vertex pool is shared by each cell's boundary indices;
there are no per-occurrence polygon or raw-dictionary copies. Compute without
an explicit or derived attribution request allocates no sink/snapshot and
performs no extra local-geometry extraction.

### Unified observed attribution (G1a package 2)

Explicit retained/materialized products and implicit consumers capture evidence
once. `ContactCapture` binds the immutable evidence and tolerance policy to all
raw occurrence associations and table derivatives. Pure retain stops there;
`_internal.boundary_attribution` materializes the requested `BoundaryAttribution`
products. Measures-only bypasses owner preparation/search; finite identity tests
image zero directly; periodic identity shares the accepted reciprocal-first
schedule. Availability/coverage checks never launch computation.
`_internal.lattice_box` performs exact bounded triangular enumeration with
independent per-occurrence phase allowances. `_internal.contact_geometry`
provides the shared directed predicate, owner tolerance and directed measures.
Aligned integer owner coordinates support incremental affine rank and an exact
oriented projection chart. Directed residuals and translated whole-boundary
distances compare integer squares with the floor of the exact rational bound;
this preserves inclusive thresholds. Segment/vector-area magnitudes use exact
integer square-root and midpoint decisions for binary64 nearest-even rounding,
retaining unavailable positive measures separately from zero. The owner-scale
outward tolerance construction is unchanged. See the
[G1p-P2 implementation and validation evidence](https://github.com/DeloneCommons/pyvoro2/blob/dev/benchmarks/g1p-p2.md).
P3 reuses original-index boundary views of the integer owner coordinates,
with lazy rational owner coordinates, exact extents and reduced boundary scales.
Whole matching aligns only the necessary boundary/connector denominators.
A raw-eligibility counterpart index preserves encounter order and every charged
invalid probe. These records are operation-local and never retained by captures
or products. See the [P3 implementation evidence](https://github.com/DeloneCommons/pyvoro2/blob/9fd17c197532b7958b9681f744a0dbe8b61c90c0/benchmarks/g1p-p3.md)
and [independent acceptance and integration](https://github.com/DeloneCommons/pyvoro2/pull/184#issuecomment-7562745932).
Reciprocal mutual uniqueness precedes complete one-sided fallback. No occupied
mate removes a local alternative. The table owns original occurrence rows,
shared local pools, both references, correspondence and compact issues.
An operation-local cache retains only successful combined directed/whole-match
evaluations, keyed by canonical original occurrences and anchor coefficient.
Reversal negates the coefficient and inverts a unique slot map. Retention is
bounded by twice the occurrence count. Both endpoint searches still enumerate
and charge all their own probes/prefixes; a hit establishes no completeness.
Same-direction multiplicity adds `duplicate_directed_identity` without merging
rows or invalidating an otherwise established Boolean identity.

`TessellationResult` progressively publishes cumulative immutable contact tables
through one private publication method; table derivation remains detached. It
stages owner selections and any attached planar wrapper replacements before
publication. Shallow copies share immutable operation evidence and publish
independently. A saved local view retains only one owner's data and selection,
resolved indices and a small operation token.

The raw binder attaches original occurrences and native labels to captured
exports after ID and reporting transforms. The exported records carry no
selected table or derived adjacency. Pass an explicit same-operation table
when marking or annotating editable records. Normalized wrappers
hold selection without writing it into cells. `_internal.boundary_association`
checks capture, domain, original membership/labels and consumed reporting
geometry, including reflection. Diagnostic marking does not validate unused
vertices. Only raw-only implicit diagnostics and inverse outgoing cells use the
fixed terminal projector, joined by original occurrence. Realization retains
complete effective coverage; normalization needs consumed anchor identity.
See [ADR 0036's approved supersession](decisions/0036-selectable-contact-evidence-and-verification.md#lifecycleprojection-supersession-2026-12-10).

Normalization merges only identical canonical vertex-ID/shift representations.
It retains separate boundaries when existing mappings differ, and exactly checks
finite coordinate reconstruction against normalization tolerance. Reciprocal
contact proof alone cannot replace another occurrence's normalized polygon.
This is a local representation check, not global equivalence or G1b assembly.
Realization and its existing active-set wrapper forward `contact_tol` to all
relevant compute calls while retaining strict effective coverage. Obsolete
face/edge matchers and private realization capture routes
are removed. Typed ghost attribution, global assembly and source completeness
remain outside G1a. The integrated audit and focused correction reviews
completed G1a acceptance, including I3-V validation policy, through PR #175.

### Central generator preparation and duplicate safety

The private shared module `_internal.generator_preparation` is the single
native-facing boundary for persistent generators in `compute`, `locate`, and
`ghost_cells`, and for temporary ghost generators. It builds a frozen owned
snapshot of input and primary Cartesian coordinates, primary native
coordinates, remap shifts, internal and external IDs, radii, and operation/domain
metadata. Box points are not wrapped; rectangular/orthorhombic periodic axes
use their domain remapper; a triclinic operation reuses one validated periodic
snapshot for exact local source lifting, once-rounded projection and shared
native remapping. Original coordinates, IDs, radii and snapshot fields remain;
`remap_shifts` stores the final nominal K. S captures the resulting v/K with
that same operation's L and actual anchors, without changing its inverse model.

Non-periodic inserted coordinates satisfy `lo <= x < hi`; triclinic native
coordinates satisfy `[0, bx) × [0, by) × [0, bz)`. Locate queries are not
inserted and remain outside this containment rule. Mandatory pair safety uses
the fixed squared floor `1e-10` inclusively and the R4 exact key for periodic
classification. Public duplicate modes and thresholds control only strict
safe-above-floor diagnostics. External IDs remain Python provenance; native
storage uses `0..n-1`. Ghost operations reserve positive `INT_MAX` in both
dimensions and guard the augmented `n+1` count for nonempty query batches.
Each query gets a fresh container, unchanged prepared persistent insertions,
one ordinary ghost insertion, and only that cell's computation. A scan selects
the reserved ID without an ordering allocation. Missing selection in either dimension
raises an invariant error; only a selected cell's failed computation yields
an empty record. All geometry is copied before native destruction. Legacy
labels retain the limitations in the [operation guide](../guide/operations.md#independent-queries-empty-cells-and-legacy-labels).

Every native compute/locate route checks actual primary population N after
insertion, before cell evaluation or owner search; each independent ghost query
checks N+1 after the sentinel put. The common bounded primary-only iterator
excludes lazy periodic images. Mismatches raise RuntimeError, independently of
optional evidence capture and output-ID validation. Empty locate queries still
check persistent insertion; empty ghost batches construct no container. This
is an insertion-presence guarantee under existing fresh-container/unique-ID
preconditions, not coordinate or separation certification. The narrow
[upper-block vendor patch](https://github.com/DeloneCommons/pyvoro2/blob/dev/vendor/voro%2B%2B/PATCHES.md)
corrects the known inactive-axis rectangular insertion cause in both dimensions
without changing coordinates or half-open admission.

For fully periodic spatial insertion with possible duplicate partners,
the shared native preflight also encloses `coordinate * (1 / (period / n))`
in source operation order. Requiring every possible step to remain primary on
z, y and x excludes further native shear/remapping of all inserted coordinates.
The existing submitted-coordinate pair certificate then covers ordinary
insertion's zero-shift fatal duplicate predicate. Internal block ambiguity is
allowed; uncertain upper endpoints and underflowing subnormal scales can refuse.
`require_periodic_insertion_safety` distinguishes a null inserted-query pointer
(compute/locate: check every persistent row when there are at least two sites)
from a present empty array (ghosts: no query container and no insertion).
Nonempty ghosts with persistent sites check both roles. Zero/one-site
compute/locate and sole-ghost configurations have no duplicate partner and are
exempt. Locate's uninserted queries never enter this insertion guard, including
when its empty query array still requires persistent insertion. This adds no
per-site native storage or new rectangular/planar policy; it is not universal
insertion certification.

Prepared primary Cartesian safety and the compiled insertion backstop are both
required. A large reporting origin can collapse distinct local residuals and
cause conservative prepared-view refusal; conversely, distinct reports can
conceal an unsafe native pair, which the compiled check still refuses.
Uninserted locate queries retain direct projection and, when admitted, native
dispatch and reporting, including missing-owner NaNs. F2-A1 adds a locate-only
C++ preflight to all six bindings: before native construction, outward binary64
intervals and checked integer arithmetic bound query remapping, worklist/search
indices and integer owner-image corrections for the complete batch. It reuses
the existing constructor/extent admission and does not change generator or ghost
preparation. Inconclusive bounds may refuse, including when a nonperiodic early
exit cannot be established. See the
[operation guide](../guide/operations.md#current-locate-query-restriction).
Remote-query recovery remains separate; neither the generator translation
guarantee nor query admission establishes universal source/native equivalence
or accuracy, or certifies inherited lazy triclinic image creation.

Candidate generation is separate from distance classification. Rectangular
domains use primary-coordinate spatial buckets with neighbor wrapping only on
periodic axes. Triclinic cells bucket primary fractional coordinates using
exact source-binary64 keys and inverse-basis column bounds. Both feed R4 for
final periodic classification and avoid unconditional all-pairs work for
ordinary well-separated inputs. Raw standard compute output must contain every
internal ID exactly once; raw power output may contain a unique subset for
hidden cells. ADR 0013 fixes this preparation, policy, provenance, ghost,
native-backstop, and R5/R8 boundary.

### Neutral weight/radius transforms

The sole implementations of `weights_to_radii` and `radii_to_weights` now live
in the private shared module `pyvoro2._internal.weight_transforms`. The top-level
`pyvoro2` helpers import from that module directly. Separator problem and
active-set code also import the neutral implementation directly, without going
through a separator-owned module.

The v0.8 removal leaves the top-level, high-level inverse, and advanced
separator exports bound to the same neutral functions. The transforms reject
non-finite inputs and any arithmetic that would produce non-finite weights,
radii, or representation shifts. Import arrows point toward the implementation
provider:

```text
top-level pyvoro2 exports -----------------+
separator problem and active-set code -----+--> pyvoro2._internal.weight_transforms
pyvoro2.inverse exports -------------------+
forward power-input resolution ------------+
```

### Canonical separator implementation ownership

The current tree physically owns every separator-fitting implementation
module under `pyvoro2.inverse.separator`: observation resolution, objective
models, problem construction, fixed-observation solving, realization matching,
active-set refinement, reports, and result dataclasses. Those modules import
only canonical siblings or neutral/shared `pyvoro2` providers. In particular,
no module under `pyvoro2.inverse` imports the removed compatibility package.
The neutral transform implementation remains in
`pyvoro2._internal.weight_transforms`.

`pyvoro2.inverse` exposes only the normal fixed-observation workflow and
neutral transforms; advanced separator objects remain in
`pyvoro2.inverse.separator`. Issue #28 removed the v0.7-only facade, broad
top-level separator exports, and five historical core aliases without changing
the canonical implementation.

### Direct weight-first forward input

The spatial and planar `compute(...)` functions now accept direct mathematical
`weights=` in power mode. The dimension-neutral private module
`pyvoro2._internal.power_input` validates the input contract once and carries
three values together: supplied mathematical weights, resolved backend radii,
and the common representation shift. It delegates the conversion itself to
`pyvoro2._internal.weight_transforms` and has no separator or native-extension
dependency.

Both forward wrappers pass the resolved backend radii to every native power
call; G1a attribution reads the actual stored radii from native evidence. Issue #8 completed
the forward-input part of WP-02 without adding weights to `locate(...)` or
`ghost_cells(...)` and without changing raw returns. It also left the common
result object to issue #9. Issue #11 subsequently completed the physical
separator-ownership move without changing solver behavior.

### Common forward result data contract

The published v0.8 result held raw dictionaries. Under
[#198](https://github.com/DeloneCommons/pyvoro2/issues/198) both compute
functions use a single native pass for structured output. Each row reports its
internal index, stored generator anchor, disposition and measure. Full output
also captures offsets before absolute rounding, connectivity and original
boundary ordinals and labels. The producer validates all inserted rows and
places them by internal index independently of block iteration and external ID.
The raw route keeps its earlier ordering and projection rules.

`_internal.native_evidence` owns the snapshots for the shared
`TessellationResult`. Optional contact evidence shares the owner pools.
Plain reduced results need no vertex or boundary payload. The private builder
uses validated local data, preserving power representation checks and
read-only numerical arrays. `pyvoro2.local` creates owner views lazily.
Side metrics reuse the directed observed conventions. Only an explicit
request or a selected consumer starts attribution or complex assembly.

Diagnostics on structured output count every input slot. Planar normalization
uses its own records, including when local geometry is disabled. Geometry
availability, captured evidence, table selection and identity coverage are
independent. `to_cells()` detaches editable data in input order, including
hidden sites, with immutable references for captured occurrence joins.

### Responsibility-based test ownership

The test tree follows the same responsibility boundaries as the implementation.
Dimension-neutral forward result, weight-input, and API contracts live in
`tests/forward/common`; explicitly 3D and 2D behavior lives in
`tests/forward/spatial` and `tests/forward/planar`, respectively. Canonical
separator tests live in `tests/inverse/separator`. End-to-end and genuine
cross-subsystem contracts, developer tooling, and randomized or independent
cross-wrapper checks live in `tests/integration`, `tests/tooling`, and
`tests/fuzz`.

Root `tests/conftest.py` contains only cross-suite pytest configuration and
fixtures. Ordinary imported support has an explicit subsystem owner, currently
`tests/fuzz/_support.py`. No compatibility directory is needed after issue #28;
the surviving raw-output contract is current forward behavior and is tested
under common forward ownership.

## Why v0.7 stabilization was needed

The v0.6.3 implementation is functional, but several details should be stabilized
before new inverse families are added.

### Result asymmetry

The v0.6.3 3D API normally returned raw records, while the planar API could
return a separate `PlanarComputeResult`. The current v0.8 tree resolves this
asymmetry through the common default result while retaining explicit supported raw
output.

### Radius-first v0.6.3 forward input

The mathematical inverse variable is a power weight, but the v0.6.3 forward API
accepted only `radii=` because Voro++ represents weights as squared radii. The
v0.7.0 resolves that baseline limitation for both
`compute(...)` functions.

### Separator-specific public organization

The v0.6.3 `powerfit` surface grew around one observation family. The current
v0.8 tree resolves separator ownership under `pyvoro2.inverse.separator`.
Possible future inverse families require a separate architectural decision
under ADR 0027; this historical motivation does not settle their relationship.

### Ambiguous gauge language for disconnected observations

A common shift of every site weight leaves the complete power diagram unchanged.
If the informative separator graph is disconnected, additional independent
component offsets are not determined by those observations, but changing them
can alter competition between components and therefore the realized global
diagram. The API must report the distinction rather than call every component
shift harmless gauge.

### Broad top-level exports

The v0.6.3 top-level namespace re-exported many inverse implementation types.
v0.7 provided a bounded transition, and v0.8 removes those exports.

## Current public architecture

### Dependency direction

The implemented dependency direction is:

```text
Domains and site configuration
        |
        v
Forward tessellation core ------> common result concepts
        |                               |
        |                               v
        |                      diagnostics / topology / measures
        |
        v
Inverse weighted-tessellation layer
    - separator observations (implemented)
        |
        v
Observation-specific + common inverse results
        |
        v
Downstream adapters
```

Dependencies should point downward. The forward core must not depend on inverse
solvers. The separator layer uses forward computation and common result concepts.
The architectural relationship of future observation families is undecided. Neutral
weight/radius transforms are a shared provider for forward and inverse callers
and must not depend on `pyvoro2.powerfit` or either native extension.

### Shared geometry input contract

All forward and inverse workflows need a consistent association among:

- site coordinates;
- dimension;
- domain;
- optional external IDs;
- periodic image convention;
- backend-independent weights.

The exact Python object used to group these values is provisional. The stable
requirement is that inverse methods and downstream packages do not repeatedly
re-parse or reorder the same geometry independently.

### Weight-first forward route

The current forward power API accepts mathematical weights directly in
addition to the existing `radii=` route. Power mode requires exactly one
representation. Standard mode rejects both representations rather than silently
ignoring unused weighted inputs.

At the backend boundary, a single global shift can be chosen so that

\[
r_i = \sqrt{w_i + c}
\]

is real and non-negative. The implementation uses the established
`weights_to_radii(weights)` default, and the chosen shift is representation
metadata that does not change the diagram. Supplying both weights and radii is
rejected before native computation. The private resolution carrier keeps the
validated weights, backend radii, and shift available for the later common
result implementation without exposing a new public weights object.

### Shared forward result contract

The current API provides one inspectable conceptual contract across 2D and 3D.
It does not erase backend differences, but users can obtain:

- raw or structured cell records;
- dimension and domain metadata;
- site/ID association;
- computation mode and weight/radius representation metadata;
- cell area in 2D or volume in 3D through a common **cell measure** vocabulary;
- boundary records and boundary measure where requested;
- periodic neighbor image labels;
- empty-cell information;
- tessellation and normalization diagnostics.

[ADR 0005](decisions/0005-tessellation-result-contract.md) selects one public
`pyvoro2.TessellationResult` for both dimensions. The common class, private
construction path, structured default, and explicit `output='cells'` raw-output
route now exist. The result keeps dimension-specific geometry explicit and
does not compute unrequested expensive data merely to fill optional fields.

The outer result, local views and owned aligned arrays are read-only.
Raw output, exported records and normalization records support edits.
See the [result reference](../reference/result.md) for copy and publication
semantics.

### Preferred inverse organization

[ADR 0004](decisions/0004-canonical-inverse-namespace.md) selects
`pyvoro2.inverse` as the canonical home of math-aligned
inverse concepts and `pyvoro2.inverse.separator` as the implementation owner for
the first observation family. The v0.7-only `pyvoro2.powerfit` facade, broad
separator-specific top-level exports, historical core aliases, and deprecated
planar selectors were removed in v0.8 under ADR 0006.

The physical ownership, canonical core names, and high-level convenience
surface are implemented in the current tree. Canonical code has no dependency
on the removed facade.

The separator workflow should be described using the following concepts:

- separator observations;
- observation/effective multigraph;
- implied weight differences;
- global gauge and unidentified component offsets;
- algebraic fit diagnostics;
- realized-boundary diagnostics;
- optional realization-aware refinement.

New documentation prefers `SeparatorObservations`, `SeparatorFitResult`, and
`fit_weights_from_separators`. The v0.7 historical aliases no longer resolve in
v0.8.

### Inspectable algebraic operators

The separator quadratic problem has incidence and weighted-Laplacian structure.
Issue #14 implements the public inspection contract through two provisional,
problem-owned views:

- `SeparatorFitProblem.observation_graph` exposes the oriented observation
  multigraph, row identity and periodic shifts, loss-space affine coefficients,
  implied difference targets, effective edge weights, positive-confidence informative
  mask, and existing connectivity/identification diagnostics;
- `SeparatorFitProblem.quadratic_operator` exposes observation and
  L2-regularized right-hand sides, matrix-free products, dense NumPy matrices,
  optional lazy SciPy conversions, and component/nullspace metadata.

The incidence shape is `(n_sites, n_observations)`, with `+1` at the first
endpoint and `-1` at the second endpoint of each observation column. Repeated
rows and periodic parallel observations are not collapsed. Zero-confidence
rows remain columns but have zero effective weight and do not connect the
informative graph.

For [#242](https://github.com/DeloneCommons/pyvoro2/issues/242), the
public `L2Regularization` term owns the scalar or site strength and the
optional reference. Squared-loss fits support both strength forms. Validate
the full site axis before taking a scalar path for a uniform block. The
problem and operator share immutable site storage. Check projections and
array layouts on reconstruction. Exclude zero strengths before evaluating
displacements. Add each positive diagonal inside the complete site sum for
a product and before rounding a matrix entry. The right-hand side retains
its separate row, incidence and reference rounding stages.

Count free modes on the positive-confidence graph. Each component with no
positive anchor contributes one, including an isolated site. The rounded
matrix can lose an anchor. Gauge shifts and anchor suggestions instead use
the full coupling graph so a hard restriction or an enabled penalty can
keep two blocks together without proving uniqueness.

Direct generation and ADMM use each component's site strengths and
references in the same local order. A positive strength protects the whole
coupled component from optional alignment. With partial anchoring the
smallest positive strength need not bound curvature from below. Certify
each pure quadratic component on the final weights using the source
operands, independently of the rounded matrix and right-hand side.

The quadratic view is conservative: it is available for `SquaredLoss` with
optional L2 regularization and no enabled positive-strength penalties.
Zero-strength penalties are mathematically absent and do not hide the view.
Hard bounds remain separate and the view explicitly distinguishes an
unconstrained normal equation from a constrained optimum. Huber mismatch and
models with positive-strength penalties retain graph inspection but do not
expose a misleading fixed normal system.

[ADR 0007](decisions/0007-separator-objective-contract.md) fixes the common
objective semantics used by direct evaluation, quadratic solves, ADMM,
packaging, and reports: squared/Huber quadratic mismatch and L2 use the
conventional half factors; reciprocal penalties use a finite tangent
continuation; zero-strength penalties are absent; hard bounds use one shared
scale-aware float64 tolerance. Result packaging checks each hard row and
soft-objective finiteness on the outgoing weights before accepting success.
The fixed solver maps a failed final check to numerical failure. The active
wrapper can discard an optional alignment and keep the same valid refit.

SciPy is imported only when sparse conversion or
`linear_backend='sparse'` is explicitly requested and is not a runtime
dependency. The public solver method and linear backend are independent:
`solver='direct'` performs the certified quadratic solve, while
`solver='admm'` executes ADMM and uses the selected backend for its weight
system and optional warm start. Dense means NumPy and never imports SciPy;
sparse means SciPy. There is no automatic or site-count-based backend switch,
and the active-set outer loop forwards both selections without changing its
own semantics.

[ADR 0009](decisions/0009-certified-scalar-proximal-solver.md) defines the
private scalar update used by ADMM. Ordinary mismatch-only squared and Huber
rows remain vectorized. Rows that need positive-strength scalar-penalty work
use a compiled coordinate specification, exact structural breakpoints,
one-sided derivative enclosures, scaled binary64 accumulation, and a certified
sign bracket backed by one compiled term kernel. A coordinate succeeds only
through proved exact point signs or localization between adjacent numeric
binary64 values; exhaustion and unresolved evaluation become the existing
structured `numerical_failure`. Adjacent endpoints are selected by a direct
termwise objective difference, and high precision is a bounded ambiguity
fallback rather than an iteration path: algebraic signs are exact dyadic
decisions and transcendental signs require an outward interval excluding zero.
Adjacent private certificates retain both endpoint enclosures and resolved
signs. Solver and
linear-backend APIs, ADMM decomposition/stopping options, result schemas, and
active-set semantics are unchanged.

### Layered inverse result contract

The current result vocabulary keeps these concerns distinct:

- **state**: fitted weights, representation shift/radii, and identification
  metadata;
- **objective**: total and observation-specific contributions;
- **observations**: targets, predictions, residuals, and confidence;
- **algebraic diagnostics**: graph, incidence, cycle/projection, and
  identifiability information where meaningful;
- **geometry**: cells, measures, empty-cell flags, and realized boundaries when
  computed;
- **realization diagnostics**: requested shift, other shift, visibility,
  clearance, and active-set path where applicable;
- **solver diagnostics**: termination, iterations, warnings, and convergence
  metrics.

Not every inverse method has every layer. Missing concepts should be absent or
explicitly unsupported rather than filled with misleading placeholders.

ADR 0014 fixes the two-layer observation model used by those results: every row
and ordered observation set has stable source-independent identity, while exact
points/domain/ID source binding is optional, monotonic provenance. The v5
`pyvoro2.inverse.separator.report` schema preserves v1 observation identity
for `power_weight_fit`, `realized_pair_diagnostics` and
`self_consistent_power_fit`, including nested reports. Each numerical null
has a local JSON Pointer reason. Structural absence has no numerical reason.

A bound `FitModel` keeps row parameters in observation order and both
site vectors in point order, even when the axis lengths coincide. The
active loop projects every mask from the full model and uses the same
fixed solver for each selection and the final refit. The selected
problem supplies its loss map to the operator and its per-row maps
to the hard checks. Source
measurements remain the basis of raw and algebraic diagnostics. Result
ownership ties the exact model to the fit even on failure. Both observation
and site axes survive in reports, including the candidate model and
verified nested selection on active reports. A structural null in
`model.sites.regularization.scalar_strength` preserves vector input even
when it is constant. The v5 writers reconstruct the public model, verify
its fingerprint and check identification on the actual fitted rows.

ADR 0015 makes active-set final state atomic. Outer termination and final-inner-
fit status are distinct. Final realization/diagnostic layers are present only
when they belong to the accepted final weighted state; otherwise availability,
reason, final-refit convergence, and JSON nulls make their absence explicit.

### Severity-complete forward diagnostics

ADR 0016 defines overall tessellation and normalized-topology `ok` from the
complete issue severities plus required invariants. Standard missing IDs are
errors, hidden power IDs are informational empty cells, and missing IDs with
undeclared mode are warnings. Malformed, non-finite, negative, missing, and
nonzero-empty cell measures have explicit error codes. Required reciprocity
fails while optional inspection remains nonfatal; annotation flags are reset on
each marked analysis. Strict validation and compute warn/raise paths consume the
final diagnostic `ok`, while warning-only normalized-topology findings remain
nonfatal.

### Current compatibility boundary

The v0.8 implementation does the following:

- remove the documented v0.6.3 inverse imports after the bounded v0.7 shim;
- keep raw forward returns available through `output='cells'`;
- make `TessellationResult` and `pyvoro2.inverse` the normal new-user paths;
- retain aliases, changed defaults, warnings, and removals only in migration
  documentation and historical records;
- avoid encouraging new code to import separator-specific types from top-level
  `pyvoro2`;
- keep the paper's archived v0.6.3 environment independent of later internal
  refactors.

See [API lifecycle](api-lifecycle.md) for the compatibility policy.
The user-facing [capabilities and limitations](../guide/capabilities.md) page
separates supported contracts, removable wrapper restrictions, backend/binary64
limits, unsupported geometry, and open architecture policy.

## Downstream contract for chemvoro

chemvoro is intended to be a thin chemistry-facing layer. It supplies atomic
information and proposed interatomic separator positions; pyvoro2 supplies the
weighted geometry and inverse mathematics.

The current v0.8 architecture already provides most of the intended boundary:

1. stable association of coordinates, external atom IDs, and output cells;
2. direct forward computation from power weights;
3. structured access to cell measures, boundaries, and periodic image labels;
4. a preferred fixed-observation separator-fitting entry point independent of
   chemistry;
5. explicit global gauge and disconnected-component-offset metadata;
6. separate algebraic-fit and realized-geometry diagnostics;
7. JSON-/record-friendly outputs for caching and reporting;
8. no dependency on private backend radius shifts, solver internals, or record
   ordering accidents.

Further downstream qualification and the lifecycle of the realization-aware
separator workflow require separately approved work. PR1 makes no API
promotion or downstream-readiness claim. The current experimental status is
retained; empirical convergence and supported public semantics remain separate
questions.

A repository-owned chemvoro-shaped integration suite provides useful downstream
evidence while keeping chemistry-specific models out of pyvoro2. Independent
analytic or mathematical oracles are preferred for numerical correctness.

## Reboot and future scope

[ADR 0027](decisions/0027-v0.9-reboot-from-v0.8.md) supersedes ADR 0017's
future release sequence without reactivating ADR 0006's earlier sequence.
The completed feature-free v0.8 cleanup remains the source baseline; PR1
changes operations, policy, and development metadata, not geometry or APIs.

Prescribed-cell-measure inversion and mixed separator-plus-measure inversion
are possible research candidates. Implementation, public API, architectural
relationship, release targets, and pre-1.0 inclusion are unapproved. Either
candidate needs separate mathematical analysis, representative use cases,
validation strategy, and maintainer approval. No generic composition protocol
or solver relationship is selected here.

The current one-repository/one-distribution and vendored-backend arrangement
remains factual v0.8 behavior, not a new permanent policy. Geometry architecture
and release scope will be chosen separately after the operational transition
and curated knowledge migration.

## Dependency rules

- Native/backend modules do not depend on high-level inverse code.
- Forward domain and result concepts do not depend on observation families.
- Private pure-Python helpers live under `pyvoro2._internal`; its package
  initializers do not re-export helper objects.
- Neutral weight/radius transforms do not depend on separator or native-backend
  modules.
- Inverse observation implementations may depend on forward computation and
  common diagnostics.
- The canonical implementation lives under `inverse.separator`; the v0.7
  compatibility package is absent in v0.8.
- Visualization remains optional and outside solver requirements.
- Chemistry-specific data and models remain downstream.
- Optional performance backends must not define the only public data format.

## Near-term non-goals

The current release line does not commit to:

- moving-site optimization;
- arbitrary user-defined objective callbacks;
- anisotropic, spherical, or non-Euclidean tessellations;
- GPU acceleration;
- a general computational-geometry framework competing with CGAL;
- guaranteed convergence of the realization-aware active-set loop;
- planar oblique-periodic support solely for symmetry with 3D;
- prescribed-measure or mixed-observation implementation;
- site motion as part of the current inverse workflow.

## Keeping this document current

When implementation resolves a provisional choice under the active release
plan:

1. record the resolution in the linked issue and plan revision log;
2. add or update a decision record if the choice is durable;
3. change the relevant target description into factual current-architecture
   text;
4. update user guides and API reference;
5. add completed user-visible behavior to the changelog;
6. retain historical context in the decision record and archived plan rather
   than maintaining parallel obsolete descriptions.

The [development workflow](development-workflow.md) defines how architecture,
plans, issues, documentation, changelog entries, and release review move
together.
