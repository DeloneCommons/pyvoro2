# Advanced separator fitting

`pyvoro2.inverse.separator` owns the separator implementation and exposes the
canonical core names alongside advanced model, problem, realization, report,
and diagnostic objects.

The fixed-observation fit is distinct from realization-aware active-set
refinement. The active-set API is experimental and separator-specific; it is a
practical outer algorithm without a universal convergence guarantee.

Most advanced model, problem, operator, report, realization, and layered-view
objects on this page are **provisional**. Active-set refinement is
**experimental**. The optional explicit sparse quadratic backend is
**provisional** and is limited to the static squared-loss branch documented
below.

Separator external IDs are unique non-negative integers aligned with input-site
order. Python integers and NumPy integer scalars are accepted consistently by
the resolver, fixed fit, and active-set entry points. Raw endpoints are strict
integers in both index and ID modes; lossy float conversion, numeric-string
parsing, and booleans are not accepted. Record and report conversion preserves
the integer IDs.

Direct observation indices, periodic shifts, provenance indices, search and
iteration counts, flags, and masks use the package-wide exact integer/Boolean
contract. Numerical model, confidence, and solver inputs must be finite and
respect their documented positive or non-negative ranges. Resolved
observations, site strengths and site references own C-contiguous storage.
Caller mutation after construction cannot change them. Resolved arrays and
their observation views also reject `setflags(write=True)`. The original
buffers remain independent and keep their write permissions.

[Missing NumPy entries](../index.md#missing-numpy-entries) raise `ValueError`
even on disabled rows or in redundant columns. This covers observations,
confidence, `active0`, subset masks, model parameters (including hard units
and `applicable`), both site vectors, bounds, candidate weights, operators and
result fields. A failed first fit or realization with missing inputs leaves
unbound observations available for a later call.

Report writers check for missing entries before converting arrays to lists
or opening the destination file. A masked entry cannot stand in for a valid
JSON `null`, such as an unrequested boundary measure, an absent final state
or a diagnostic with a documented numerical range reason.

The public direct `SeparatorObservations` constructor accepts only dimensions
two or three and requires exact point counts; aligned row shapes; in-range
integer endpoints with `i != j`; dimension-aligned integer shifts; unique
non-negative integer `input_index`; exact Boolean explicit-shift flags; finite
non-negative confidence; finite, nonzero connector geometry; and valid IDs and
warnings. It recomputes squared distance and distance from `delta`, then both
measurement forms from the canonical target and distance. Finite redundant
values are accepted only when
`np.allclose(supplied, derived,
rtol=8*np.finfo(np.float64).eps, atol=0.0)` and are replaced by the recomputed
binary64 values. This is constructor consistency tolerance, not source
equivalence.

## Source connectors and realized image labels

Explicit and inferred shifts use original source coordinates and original user
row-basis coefficients. For periodic rows, `delta` is the nearest-even binary64
view of the complete exact-operand expression `p_j - p_i + s @ A`. Explicit
nonnearest images are retained; inferred rows consume the existing certified
nearest-image choice and displacement. Neither path remaps sources or requires
native admission. Nonperiodic/domain-free zero-shift rows use ordinary source
subtraction. `distance2` derives from rounded `delta`, not the exact search
distance key; distance and target conversions then follow the direct-constructor
contract above.

`match_realized_pairs` compares the existing numerical contacts in an effective
source-indexed reference. For the same native operation, let `v_i` be submitted
coordinates, `K_i` preparation coefficients, `L` the represented native lattice,
and `a_i` genuine stored anchors. Define `E_i = v_i + K_i @ L` algebraically.
If exact relative correspondence establishes
`(v_j-v_i)-(a_j-a_i) = h @ L`, a raw contact label becomes
`s_effective = c_raw - K_j + K_i - h`. Coefficients remain Python integers in
diagnostic tuples; no additional int64 restriction is imposed there.

Transport precedes forward/reverse unions, requested/other-image classification,
measure selection and unaccounted-pair reporting. Returned raw cell dictionaries
retain their anchor-relative `adjacent_shift`, so their labels can differ from
`realized_shifts`. Unavailable anchors, missing required periodic labels,
nonintegral relative correspondence and inactive-axis mismatches raise controlled
`ValueError` with pair/reason detail; they do not produce a negative or other-image
classification. The complete non-wall boundary maps after existing attribution
are validated and transported before requested-row selection, even with
`unaccounted_pair_check='none'`. An incompatible unrequested pair can therefore
refuse the call. Nonperiodic contacts retain legitimate zero labels. A pair
absent from the maps needs no anchor evidence.

With `return_cells=True`, `realized.cells` and `realized.geometry.cells` share
the same list of mutable raw cell dictionaries. Later analyses of those cells
see your edits. Editing or replacing the cells does not revalidate them against
the fit or update the matched boundary measures, stored diagnostics or v5 report.
Make a deep copy before editing if you need to keep the original geometry.

If only another image is realized, `boundary_measure` (when requested) uses the
first sorted realized shift's measure; it is not the measure of the absent
requested image.

This exact coefficient transport does not certify native insertion history,
source/native Cartesian or weight equivalence, face/edge attribution, or contact
completeness. Existing attribution and wall/unknown-label limitations remain.
Public compute signatures, raw schemas, diagnostic/report fields and source
association rules are unchanged. Ordinary compute does not capture this evidence.

Previously cached observations derived from remapped coordinates may be rejected.
Re-resolve original points and raw observations, interpreting explicit shifts in
the documented source reference. There is no automatic reinterpretation or
cross-version migration of old coefficients or geometry.

## Observation and source identity

Every valid observation set has deterministic source-independent row IDs and
an ordered observation-set fingerprint. Row IDs have the exact form

```text
pyvoro2-separator-row-v1:<namespace_sha256_hex>:<input_index>:<row_sha256_hex>
```

and appear in every observation-aligned record. The namespace contains
dimension, point count, measurement, and IDs. A row includes its endpoints,
shift, measurement, target, confidence, distance values, connector, both
measurement forms, and explicit-shift flag; warnings do not affect identity.
Subsets retain row IDs and input indices, duplicate input rows remain distinct,
and reordering changes the observation-set fingerprint. Source binding never
changes these identities.

Canonical fingerprints normalize finite signed zero, encode floats with
`float.hex()`, convert arrays to row-major nested lists, and serialize with
sorted compact ASCII JSON that rejects non-finite values before SHA-256. Their
public form is `sha256:<64 lowercase hex>`. Runtime association compares exact
canonical values after fingerprint agreement rather than relying on the hash.

Resolver-created observations are bound to exact caller-order points, exact
domain representation, dimension/count, and ID provenance. Valid directly
constructed observations are source-unbound. A first source-aware operation
may bind them only after independently recomputing all row geometry. Binding is
monotonic and private: it survives subsets, shallow/deep copy,
`dataclasses.replace`, `copy.replace` where available, and same-version pickle;
an inconsistent replacement or attempted rebind raises.

Bound domain records use exactly `none`, `planar_box`,
`planar_rectangular_cell`, `spatial_box`, `spatial_orthorhombic_cell`, or
`spatial_periodic_cell`. Their fields are respectively `kind`; `kind,bounds`;
`kind,bounds,periodic`; `kind,bounds`; `kind,bounds,periodic`; and
`kind,vectors,origin`. Translated, periodically shifted, lattice-equivalent,
and differently represented domains are not exact source equality.

When points and an already resolved observation object are passed to a fitting
function, the points establish or verify exact source points. Omitted/default
`domain=None` makes no extra domain assertion and does not erase an existing
bound domain. For an unbound object it binds an exact `{"kind": "none"}`
domain; an explicit non-`None` domain establishes or verifies that exact
domain. The observation object's IDs remain authoritative. Realization and
active-set operations establish or verify the complete source they use.

## Binding model terms

`FitModel.bind(obs)` returns a frozen `FitModel` associated with exactly
those observations under the source and ordered row identity rules above.
Copies, `dataclasses.replace` and same-version pickle round trips retain
the association. A different source or row order requires a new binding
from the original specification. Repeated pairs and periodic images keep
their separate rows. No model term changes the source targets, confidence
or residuals at fixed weights.

Each bind, problem build, fixed fit or active solve checks the
observations afresh.
If the model belongs to a distinct but equivalent observation set, both
sets are checked. The fit uses the supplied observations, including their
warnings and any first source binding.

The provisional constructors accept these keyword-only options.

| Constructor | Scalar or exact `(m,)` parameters | Unit |
|---|---|---|
| `SquaredLoss(*, space=None)` | None | One loss space |
| `Interval(lower, upper, *, space=None, applicable=True)` | `lower`, `upper`, `applicable` | One space or `(m,)`, shared by both endpoints |
| `FixedValue(value, *, space=None, applicable=True)` | `value`, `applicable` | One space or `(m,)` |
| `SoftIntervalPenalty(lower, upper, strength, *, space=None)` | `lower`, `upper`, `strength` | One space per term |
| `ExponentialBoundaryPenalty(lower=0.0, upper=1.0, margin=0.02, strength=1.0, tau=0.01, *, space=None)` | `lower`, `upper`, `strength` | One space per term |
| `ReciprocalBoundaryPenalty(lower=0.0, upper=1.0, margin=0.05, strength=1.0, epsilon=1e-6, *, space=None)` | `lower`, `upper`, `strength` | One space per term |

`measurement` and `space` accept exactly `"fraction"`, `"f"`, `"position"`
or `"p"`. Input aliases normalize before comparison and identity creation.
Only `space` accepts scalar `None`, which inherits the source measurement
independently of the loss unit.
Every element of a space vector must name a unit. Reports and records
require canonical spellings.

Bind observation vectors explicitly in row order, including for one or zero
rows. Only a scalar broadcasts. Numerical values must be finite real
numbers. Hard bounds may coincide. Soft intervals require positive
width and nonnegative strength. `applicable` accepts only Booleans.
Checks include disabled rows. Binding owns immutable vectors and preserves
penalty order without rescaling.

For each penalty, `lower`, `upper` and `strength` can mix scalar and
vector forms. Supply one unit for all rows of a penalty.

For exponential and reciprocal penalties, vector lengths must agree at
construction and equal the observation count at binding. Keep `margin`
and `tau` or `epsilon` scalar, even at one row. Use the penalty's unit
for all locations and distances. Require
`lower < upper` and `2 * margin <= upper - lower` on every row. The
comparison uses the exact values of the validated binary64 operands.
Scalar endpoints must pass even with `strength=[]`. The exponential
requires `margin >= 0` and `tau > 0`. The reciprocal requires
`0 < epsilon < margin`. Use zero strengths to skip rows.

Zero `confidence` disables the row's mismatch. Zero `strength` disables
the corresponding contribution from `L2Regularization`, `SoftIntervalPenalty`,
`ExponentialBoundaryPenalty` or `ReciprocalBoundaryPenalty`. These coefficients
must be finite and nonnegative. Before selection, a nonzero input that rounds
to `0.0` or `-0.0` in binary64 raises `ValueError`. Both signs of exact zero
are valid, including zeros already rounded by the caller. A positive input
that rounds to a finite nonzero value stays enabled, even at the smallest
positive binary64 value (`2**-1074`).

`L2Regularization(strength=0.0, reference=None)` takes a finite nonnegative
real scalar or a finite nonnegative vector of shape `(n_points,)`. The
optional reference is a finite real vector of that same shape. Both vectors
follow **point order** and need no explicit `bind(obs)` on their own.
The constructor checks all entries, including disabled references, before
any constant-vector optimization. It rejects Boolean, string, complex and
masked entries, zero-dimensional arrays and row or column matrices.

The first available site count determines the exact required length, even
for an empty observation set or selection. Only a scalar broadcasts.
`SeparatorFitProblem` and `SeparatorQuadraticOperatorView` retain
`regularization_strength` as a float or immutable float64 vector. A
constant vector follows the corresponding scalar numerical path after
validation. Both views share a full immutable `regularization_reference`
vector, filled with zeros if the model retains `reference=None`.

The problem builder, fixed and active fits, trial results and v5 reports
support one `SquaredLoss`, at most one `Interval` or `FixedValue` and an
ordered sequence of any of the three penalties, including repeats.
`HuberLoss` requires scalar source-space terms, full hard applicability
and scalar L2 strength. Constant or disabled vectors still count as
vectors. A site reference vector remains valid.

`SeparatorFitProblem.loss_space` selects the working map and `loss_target`
the corresponding canonical observation column. `alpha`, `beta`, `z_obs`
and `edge_weight` on the problem refer to this loss. The normal operator,
right-hand side, warm start and objective use the loss unit. See
`predict_loss(weights)`. For the source use `measurement_target`,
`predict_measurement(weights)` and `edge_diagnostics(weights)`.
The graph keeps its original incidence columns and confidence. Its
coefficients and implied differences describe the loss. Raw residuals,
RMS and active history use the source measurement.

Each `SeparatorFitResult.model` is bound to the rows of that fit,
including on empty selections, conflicts or numerical failures.
`SelfConsistentPowerFitResult.model` is bound to every candidate.
`result.active_mask` selects observations and all row vectors together
for `result.fit.model`. The site axis stays in caller order throughout.

ADMM shares one auxiliary value across enabled
terms on the same row in the same unit. For two images measured in fractions,
a position loss and hard bounds in fractions on the first image and in
positions on the second give three coordinates. Each site still has a single
L2 term. The solver checks primal convergence separately in each unit,
combines dual contributions at the sites and rechecks every hard condition
on the returned weights. ADMM stopping on a constrained component gives
no quadratic gap certificate. Unconstrained squared-plus-L2 components
retain their own final objective-gap check.

### Hard conditions on selected rows

After validation, only applicable rows enter hard
arithmetic. Each row uses both endpoints in the same unit. For
`z = w[i] - w[j]` the working map is `beta + alpha * z`, evaluated
with the affine safeguards on the two weights.

| Unit | Working slope | Offset |
|---|---|---|
| Fraction | `0.5 / distance2` | `0.5` |
| Position | `0.5 / distance` | `distance / 2` |

Both distances are stored operands. Multiplying a rounded fraction by
`distance` can change whether a position equality passes. Recheck each
row against its original endpoints and its own tolerance on the outgoing
weights, even after a common shift.

Projection uses finite binary64 endpoints that pass the rounded row test.
The next value outward from each endpoint fails. Rounding can admit another
value farther out. The C2 contradiction precheck independently encloses
the rounded test using the original bounds. It combines the necessary
difference bounds in one graph. An empty hard selection contributes no
bounds or edges.

`problem.bounds` is a compact `PowerFitBounds`. For compact entry `k`,
`constraint_indices[k]` is the fit-local row, `spaces[k]` its unit and
`row_ids[k]` the stable original row ID. `measurement_lower` and
`measurement_upper` give the original bounds in that unit.
`difference_lower` and `difference_upper` are nominal translations of
accepted endpoints. They need not enclose every contrast accepted after
rounding. A conflict uses separate conservative bounds and identifies
the participating local rows. Its report terms include `row_id` and
`space`. A missing witness leaves feasibility undecided.

`problem.objective_breakdown(weights)` and `fit.objective` on a weighted
result expose `hard_constraints_satisfied` and two additional diagnostics.

- `hard_by_space` contains one `HardConstraintSummary` per present unit,
  fraction first, with `space`, `satisfied`, `max_violation` and
  `max_tolerance`. With one unit, `hard_max_violation` and
  `hard_max_tolerance` retain those values. With two units they are `None`.
  With no applicable rows both are zero and the tuple is empty.
- `hard_worst_row` is a `HardConstraintWorstRow` with `constraint_index`,
  `row_id`, `space`, `violation` and `tolerance`. It maximizes the ratio
  of each raw gap to that row's own tolerance, comparing without forming
  an overflowing binary64 quotient. An exact tie, even all zero gaps,
  selects the first applicable row in fit order. No applicable row gives
  `None`. The original rounded predicate decides acceptance.

With no weights the entire objective is absent. See the
[worked trial](../../guide/inverse/separator-fitting.md#reading-a-hard-constraint-result).

## Layered result access

The provisional view types below organize existing result data without adding
fields to the established result dataclasses or copying their arrays.

| Owning result | Access | View or reused object |
|---|---|---|
| `SeparatorFitResult` | `.state` | `SeparatorFitStateView` |
| `SeparatorFitResult` | `.identification` | `SeparatorIdentificationView` |
| `SeparatorFitResult` | `.observation_view(observations)` | `SeparatorObservationView` |
| `SeparatorFitResult` | `.objective` | existing `PowerFitObjectiveBreakdown` or `None` |
| `SeparatorFitResult` | `.algebraic` | `SeparatorAlgebraicView` containing existing edge and connectivity diagnostics |
| `SeparatorFitResult` | `.solver_termination` | `SeparatorSolverTerminationView` |
| `RealizedPairDiagnostics` | `.requested_image_matching` | `RequestedImageMatchView` |
| `RealizedPairDiagnostics` | `.geometry` | `RealizedGeometryView` |
| `SelfConsistentPowerFitResult` | `.inner_fit`, `.final_realization`, `.candidate_diagnostics` | final fit and optional weights-dependent final objects |
| `SelfConsistentPowerFitResult` | `.outer_termination`, `.path` | `ActiveSetTerminationView`, `ActiveSetPathView` |

The experimental active result keeps its existing stored field names.
`realized`, `diagnostics`, `rms_residual_all`, and `max_residual_all` are
optional and are simultaneously unavailable when the final fit has no usable
weights. In that state `final_realization`, `candidate_diagnostics`, and
`to_records()` also return `None`. The computed properties
`final_state_available`, `final_state_unavailable_reason`, and
`final_refit_converged` distinguish coherent final-layer availability, the
existing final fit status, and final inner-fit convergence. Outer `converged`
continues to mean `termination == 'self_consistent'`.

A strict NumPy error policy is supported at binary64 range boundaries.
The separator arithmetic checks products and partial sums before evaluating
them. A large intermediate can cancel in the full expression. Redundant
geometry checks retain their relative tolerance of eight binary64 epsilons
with zero absolute tolerance, including for subnormal squared distances.

Before evaluating the objective or packaging external weights, the
problem checks both working coefficients against its resolved geometry.
For description, each slope is the once-rounded binary64 quotient
`0.5 / distance2` or `0.5 / distance`. A subnormal slope can differ from
the scaled working value used by the solver and hard-row checks.

Measurement residuals use the complete affine expression evaluated from the
weights. A separately rounded prediction can equal its target while the
residual is nonzero. Active result validation and report construction check
the candidate residuals, the nested fit's active subset and both sets of
summaries against the final weights. History retains the all-candidate
summaries computed at each evaluated iterate, including relaxed iterates.
See [measurement diagnostics](../../guide/inverse/separator-fitting.md#measurement-space-and-difference-space-diagnostics).

For a `SeparatorFitResult`, `diagnostic_masks` maps `predicted`,
`predicted_fraction`, `predicted_position` and `residuals` to immutable
Boolean arrays. `SeparatorObservationView` uses its own name `predictions`
for the first column. `AlgebraicEdgeDiagnostics` exposes masks for `alpha`,
`beta`, `z_obs`, `edge_weight`, `z_fit` and `residual`. The same interface
applies to `problem.edge_diagnostics(weights)`. `SeparatorAlgebraicView`
delegates both mappings to its edge diagnostics.

A true element means available at that zero-based local row. A false one
marks a signed infinity in the corresponding `float64` array. An unavailable
scalar is `None`. The read-only `unavailable_diagnostics` mapping gives
`out_of_binary64_range` at each affected field path, including the index
for array entries. Absent state has no markers or dependent masks. Empty
fits with weights have six zero summaries. Copies and reconstructions retain
the association with source, order and evaluated weights. Caller-owned
buffers remain independent.

`PairConstraintDiagnostics` exposes the same four masks as the fit in
full candidate order. `SelfConsistentPowerFitResult.unavailable_diagnostics`
and `ActiveSetIteration.unavailable_diagnostics` cover `/rms_residual_all`
and `/max_residual_all` independently. A range exit on a candidate row or
summary leaves `final_state_available` true if the final fit state is usable.
An absent final state has neither final diagnostic masks nor numerical
reasons for missing final summaries. Retained history still describes
each actual evaluation. Its order, masks and counters remain bound to
the accepted terminal state. The final realization uses the recorded
backend radii. Substituting results from a different evaluation can raise
`ValueError` even when the observed pairs have identical lengths.

`observation_view(...)` uses the shared exact origin policy before combining
observation-owned arrays with fit-owned predictions. Two unbound objects match
only when they have the exact same observation model; two bound objects match
only when they have the exact same source. A bound/unbound pair and two bound
objects from different sources are rejected. The private authoritative origin
is retained by shallow copies, deep copies, pickle round trips, and
`dataclasses.replace(...)`. Directly constructed results without authoritative
origin observations fail closed when this accessor is called.
`inspect.signature(SeparatorFitResult)` consequently includes the private
optional keyword-only parameter `_originating_observations_init=None`; it is an
init-only reconstruction channel, not a public result field or user input.

`SeparatorIdentificationView.unconstrained_sites` contains sites isolated in
the informative observation graph, which contains only positive-confidence
separator rows. Zero-confidence rows remain excluded even when hard
restrictions or positive-strength penalties affect them: those terms may
constrain or bound component offsets, but they are not observational
identification. `connectivity.offsets_identified_in_objective` is true
if the informative graph is connected or **each** informative component
has at least one site with positive L2 strength. Count isolated sites as
components. For an active result, use the final selection to compute this
flag. `component_offsets_selected_by_objective` on a fit requires more than
one informative component and an anchor in each. The compatibility
diagnostic `ConnectivityDiagnostics.unconstrained_points` retains its
candidate-graph meaning.

The historical `SeparatorFitProblem.offset_identifying_constraint_mask` name
is preserved for compatibility. That mask includes rows touched by hard
restrictions or positive-strength penalties because the numerical solver must
keep coupled variables in one subproblem. Zero-strength penalties are absent
and do not affect the mask. The mask does not define the informative
observation graph or claim unique offset selection. Exact hard equalities may
fix offsets, but the current identification view does not provide a general
constraint-identifiability classification.

Each positive strength protects its whole coupled block from optional
alignment. Hard rows and live soft penalties can keep sites together even
at zero current cost. For disconnected coupling graphs the standalone
solver aligns each free block to its reference mean or zero. An isolated
site receives its reference entry exactly or zero without a reference,
including at zero strength. Active alignment to a previous iterate is
restricted to currently free blocks and must preserve all differences.

`global_representation_shift` is a backend representation choice made by adding
one common constant, so it selects a representative within the global geometric
gauge. It is distinct from independent offsets between disconnected observation
components and is not inferred from observations.
`component_alignment_policy` is the canonical access to the policy string also
stored under the historical compatibility name `ConnectivityDiagnostics.gauge_policy`.

## Problem-owned graph and quadratic views

`SeparatorFitProblem` owns two additional provisional inspection views. They do
not change its dataclass fields. Its private authoritative observation origin
is retained when an external result is built from the problem.

| Problem access | Public view | Main contents |
|---|---|---|
| `.observation_graph` | `SeparatorObservationGraphView` | `n_sites`, `n_observations`, `site_i`, `site_j`, `observation_indices`, `requested_shifts`, `alpha`, `beta`, `z_obs`, `rho`, `informative_mask`, components/connectivity, and incidence conversion |
| `.quadratic_operator` | `SeparatorQuadraticOperatorView` | `observation_rhs`, `regularized_normal_rhs`, regularization/reference, hard-constraint metadata, matrix-free products, dense/optional-sparse matrices, and nullity/gauge metadata |

For `m` observation rows and `n` sites, `graph.incidence_dense()` returns
`B.shape == (n, m)`. Column `r` is `+1` at `site_i[r]` and `-1` at
`site_j[r]`, so `B.T @ weights` gives the oriented fitted differences. The
column order is the resolved observation row order;
`graph.observation_indices` retains the originating input indices. Repeated
rows and rows for different periodic images are never collapsed.
To change the row order, rebuild the problem from reordered observations.
Using `dataclasses.replace` to permute individual graph fields can separate
the public row arrays from the retained confidence values.

The informative mask is true only for positive-confidence separator rows.
Zero-confidence rows remain in every row array and in `B`, but have `rho == 0`,
contribute nothing to the operators or right-hand sides, and do not connect
informative components. Isolated sites are therefore singleton informative
components.

The following `alpha_r`, `beta_r` and `target_r` refer to the selected
loss unit. For the source mapping see `problem.edge_diagnostics(weights)`.
Let `s` be the vector of site strengths, expanding a scalar to every site.

```text
L_obs = B @ diag(rho) @ B.T
rho_r = confidence_r * alpha_r**2
q_r   = confidence_r * alpha_r * (target_r - beta_r)
b_obs = B @ q
A     = L_obs + diag(s)
b     = b_obs + s * regularization_reference
```

`rho_r` and `q_r` are constructed directly with scale-safe products.
`z_obs` is retained for diagnostics but is not used to reconstruct `q_r`,
because the normal system can be finite when the implied difference is not.

Use `observation_laplacian_matvec(...)` and
`regularized_normal_matvec(...)` for matrix-free application,
`observation_laplacian_dense()` and
`regularized_normal_matrix_dense()` for NumPy matrices, and the corresponding
`*_sparse(format=...)` methods for optional SciPy conversion. SciPy is imported
lazily; requesting sparse conversion without it raises an actionable
`ImportError`. Matrix conversion alone does not select a solver.

For a problem-owned operator, each matrix-free product uses the original
read-only confidence and the stored working `alpha`. An observation contributes
`confidence * alpha**2 * (v[i] - v[j])` at site `i` and its negative at `j`.
Zero confidence or equal entries give zero. The regularized product includes
`s[k] * v[k]` in the same site sum, even when the
unregularized coordinate would overflow. The reference enters only the
right-hand side.

Ordinary products use vectorized binary64 arithmetic. If a contrast or
product risks range loss, a partial sum could overflow, or cancellation or
underflow threatens a site result, the operator recomputes that coordinate
from **all** incident observations. For finite operands it sums these terms
exactly and rounds once. This rounding guarantee applies to recomputed
coordinates. Final overflow gives signed infinity and a small enough result
rounds to signed zero. An infinite working slope can give infinite contributions
whose opposite signs at the same site produce NaN.

### Explicit matrix conversion

Both backends return an `(n, n)` binary64 matrix. Sparse conversion defaults
to CSR and accepts a SciPy `format` such as `'csc'` or `'coo'`. Sparse assembly
uses storage proportional to the sites and observation rows before conversion
to the requested format. It needs no dense incidence or site matrix.

For each oriented column $b_r=e_i-e_j$, problem-owned views accumulate
$c_r\alpha_r^2 b_r b_r^\mathsf{T}$ from the original binary64 confidence
and stored working slope. Repeated, reversed and periodic observations
contribute to the same entries. Zero confidence and zero incidence contribute
nothing, even for an infinite slope. The stored `graph.rho` remains unchanged.
A standalone graph constructed without source confidence has only the
supplied `rho` for both conversions and products. Any range or precision
already lost in that coefficient cannot be recovered.

Each complete entry rounds once to nearest binary64, ties to even. For
`A`, the diagonal sum includes the L2 strength before rounding. Exact zeros
and nonzero subnormals are valid. A nonzero sum that rounds to zero or
infinity, or a nonfinite contribution that cannot be resolved, raises
`FloatingPointError` for the entire conversion under any NumPy error policy.
The message identifies `L` or `A`, the first failing zero-based `(i, j)` in
row-major order, the reason and the corresponding `observation_laplacian_matvec`
or `regularized_normal_matvec` method.

For example, one midpoint fraction observation at distance `2**511` and
unit confidence has curvature `2**-2046`. At zero L2, all four explicit
conversions fail. Applying either matrix-free method to
`[sys.float_info.max, 0.]` gives
`[sys.float_info.min, -sys.float_info.min]`. Even when conversion succeeds,
multiplying a matrix of rounded entries can differ from applying the
operator directly.

`observation_nullity` counts the informative components including isolates.
`regularized_normal_nullity` counts those without any positive strength.
`regularization_removes_observation_nullspace` requires a positive original
nullity and a zero regularized nullity. These are mathematical statements.
A weak diagonal may round away in a dense or sparse matrix, leaving it
singular despite zero mathematical nullity.

### Solver selection

`fit_weights_from_separators(...)` separates numerical method from linear
backend. `solver='direct'` is the default certified quadratic solve.
`solver='admm'` executes ADMM whenever a component solve is required and is
required for Huber mismatch, applicable hard restrictions or any
positive-strength penalty row. All three penalties use the actual row
count. On a genuinely empty squared-loss problem a positive scalar
strength and `[]` both enable zero rows and allow `direct`.
`linear_backend='dense'` uses NumPy without importing SciPy, while
`linear_backend='sparse'` explicitly requires SciPy. There is no site-count
backend switch. `SeparatorFitResult` and `solver_termination` report `solver`
and `linear_backend` separately. If no component solver or internal matrix
backend runs, a successful degenerate fit reports `solver='none'`,
`linear_backend=None`, and `n_iter=0`.

The experimental active-set solver forwards the `fit_*` options to every
inner fit, including the mandatory final refit. It checks `fit_solver`
against all candidates before the first fit. A temporarily empty active
mask can admit a row later, so any applicable hard row or enabled
penalty requires `fit_solver='admm'`. Feasibility is checked on each
selected subset.
A contradiction among all candidates can disappear when a row is inactive.

An empty candidate set or an empty standalone fixed fit has no hard rows.
With an otherwise quadratic model, `direct` remains valid even when the
model specifies a scalar interval.

For a structured ADMM numerical failure after completed iterations, `n_iter`
retains that completed count, including failure of final quadratic
certification. For squared loss with optional L2, the built-in solvers
certify the continuous gap on each component of the returned weights
that has no applicable hard bound or active penalty. This holds even
beside a constrained component. The gap must be at most
`max(1, p) * 2**-43` times that component's exact objective, with `p` equal
to the component's site count if it has an anchor and one less otherwise.
This also applies if the final selection drops the last hard row or live
penalty in a component. At zero energy every active term must vanish exactly.
The reported objective is rounded. A failed certificate gives
`numerical_failure` without weights or an objective breakdown.

For Huber components solved by ADMM, `optimal` indicates convergence and
successful final checks. There is no objective-gap bound, even in the
quadratic branch. On a free component without hard bounds or enabled
scalar penalties, the solver can retry a required mean shift if it
materially increases a positive cost shared by the last iterate and the
stored minimum. A replacement must preserve the stored weight differences
exactly and pass the terminal checks. The retry adds no iterations.
See [Huber loss after a component shift](../../theory/separator-inverse.md#huber-loss-after-a-component-shift).

Positive-strength scalar-penalty coordinates are solved by a private certified
bounded solver. Proved exact point signs and adjacent numeric-binary64 sign
brackets are the only successful scalar exits; expansion, iteration, or bounded
ambiguity exhaustion maps to the existing `numerical_failure` result. One
compiled term kernel supplies scalar, public objective, breakdown, report, and
JSON semantics. Failure detail includes original and component-local row
indices plus private scalar counts, last candidate and bracket, derivative or
localization evidence, and fallback count. Public solver options and
result/report fields are not extended.

`match_realized_pairs(...)` accepts exactly one of mathematical `weights=` or
backend-compatible `radii=`. The weight-first route is preferred and uses the
same global representation conversion as forward `compute(...)`; the selected
shift is not a scientific inverse result. Existing radius-based calls remain
compatible.

`quadratic_operator` is available only for `SquaredLoss` with no
positive-strength penalty rows. This includes an empty observation axis.
A positive strength on a flat, zero-cost reciprocal branch still couples
the sites and excludes the operator. Optional L2 regularization is represented
exactly. Hard interval or equality restrictions remain in
`problem.bounds`. When they are present,
`normal_equations_characterize_fit` is false because a constrained optimum
need not satisfy the unconstrained equation. Huber mismatch and models with
enabled penalties retain `observation_graph` but reject
`quadratic_operator`.

The exact `PowerFitObjectiveBreakdown` fields are `total`, `mismatch`,
`penalties_total`, `penalty_terms`, `regularization`,
`hard_constraints_satisfied`, `hard_max_violation`, `hard_max_tolerance`,
`hard_by_space` and `hard_worst_row`. Mismatch uses the documented
squared/Huber half-factor convention. L2 adds
`0.5 * s[i] * (weights[i] - reference[i])**2` once per site before
conversion to radii. Omit zero-strength sites before arithmetic.
Confidence scales only the mismatch. Each enabled penalty uses its own
complete affine expression with stored `distance2` for fractions or
`distance` for positions. A rounded prediction can lose distinctions
between penalty branches. The solver shares one auxiliary coordinate for
all contributions on a row in the same unit, with at most two per row. See
[hard conditions on selected rows](#hard-conditions-on-selected-rows)
for the per-unit maxima and worst-row rule.

The built-in precheck sets `hard_feasible=False` only with a verified
contradiction in `problem.hard_conflict` or `fit.conflict`. Each
`bound_value` is a finite conservative bound on `w_i - w_j`. Sum it
positively for `<=` (j to i) and negatively for `>=` (i to j). The
oriented cycle has a strictly negative exact sum. `hard_feasible=True`
leaves feasibility undecided, with no conflict or conflict indices. An
incomplete calculation due to range, an unsupported direction or failed
cycle recovery adds one warning when no contradiction is proved.

`PowerFitBounds.measurement_*` preserve the original hard endpoints.
`difference_*` preserve their nominal translation after allowing for
the row tolerance. These differences may differ from conflict terms.
Imposing them exactly in an external optimizer can exclude valid vectors.

For `status='optimal'` or `converged=True`, every positive-confidence
loss row must have a finite working slope, every applicable final prediction
must pass its hard bounds and the reported soft objective must be finite.
`build_power_fit_result` rejects invalid success claims with `ValueError`
for either value of `canonicalize_gauge`. Use a non-optimal status and
`converged=False` for inspection. If no permitted shift passes the required
component checks after a completed solve, the solver returns
`numerical_failure`. A rejected optional active alignment retains the
successful unaligned refit with a warning.
See the
[separator-fitting guide](../../guide/inverse/separator-fitting.md#step-2-define-the-fitting-model)
and
[ADR 0007](../../development/decisions/0007-separator-objective-contract.md)
for the complete formulas.

## Report schema and source provenance

The direct row-only chain from `SeparatorObservations` through
`build_power_fit_problem`, `build_power_fit_result`, and `build_fit_report`
remains supported without points or a domain. It reports an honest unbound
source rather than fabricating geometry provenance.

Fit, realized-pair, and active-set reports retain the kinds
`power_weight_fit`, `realized_pair_diagnostics`, and
`self_consistent_power_fit`. Every report also has this versioned envelope:

```json
{
  "schema": {
    "name": "pyvoro2.inverse.separator.report",
    "version": 5
  },
  "producer": {
    "name": "pyvoro2",
    "version": "<pyvoro2.__version__>"
  },
  "source": {
    "binding": "unbound",
    "fingerprint": null,
    "dimension": 2,
    "n_points": 3,
    "points": null,
    "domain": null,
    "ids": null
  },
  "observation_set": {
    "fingerprint": "sha256:<64 lowercase hex>",
    "measurement": "fraction",
    "n_rows": 1,
    "row_ids": ["pyvoro2-separator-row-v1:..."]
  }
}
```

A bound source has the same keys with `binding="bound"`, its exact source
fingerprint, caller-order point rows, exact domain record, and IDs.
Report provenance comes from the source retained by the result or diagnostic.
Only a standalone fixed fit may have an unbound source (`domain=null`)
or bind points without a domain (`{"kind": "none"}`).

Active and realized reports require a bound source with a valid box or
cell matching the dimension of the points. This includes an extracted
realization and an active failure without weights. The nested fit shares
the active source. Both writers check the domain kind and its exact
fields even when the source fingerprint matches.

Version 5 applies to ordinary, empty, failed and nested reports.
`use_ids` records the label mode. A geometry-only report has no model.
Fixed and active reports have `model` and `model_fingerprint`. The latter
is a consistency check on the canonical snapshot, separate from v1 row
identity. An active report adds the full Boolean `active_mask`. Its
nested fit reports the projection of all terms onto that selection,
including when final weights or history are absent. It keeps the candidate
measurement even for an empty selection. Its observation fingerprint
describes the selected rows.

| Model field | Meaning |
|---|---|
| `source_fingerprint`, `observation_fingerprint`, `measurement`, `row_ids` | Exact source binding or null, ordered set and canonical source unit |
| `site_i`, `site_j`, `delta`, `distance2`, `target`, `confidence` | Zero-based endpoint indices in both label modes, ordered connectors and source columns |
| `mismatch` | `kind`, resolved `space`, working `alpha`, `beta` and loss `target` arrays, plus Huber `delta` where applicable |
| `feasible` | Null, or `kind`, `space`, `applicable` and either `value` or `lower` and `upper` on the row axis |
| `penalties` | Ordered terms, including repeats and disabled terms. Each has one canonical `space`. Soft intervals carry row arrays for `lower`, `upper` and `strength`. Boundary penalties preserve each field's input form. |
| `sites` | `index` in caller order, `ids` in correspondence or null, and `regularization` |

`kind` uses the constructor name. Hard and soft interval records, including
fixed values, retain original scalar expansions in `broadcast`, even on an
empty row axis.

For `ExponentialBoundaryPenalty` and `ReciprocalBoundaryPenalty` only,
each of `lower`, `upper` and `strength` is a JSON number for scalar input
or an array in local observation order for vector input. A constant
vector stays an array. With zero selected rows the vector becomes `[]`
and the scalar remains a number. The `margin` and `tau` or `epsilon`
fields are numbers. Replay these terms with every field except `kind`,
including `space`. They have no `broadcast` field.

In `model.sites.regularization`, `kind` is
`"L2Regularization"`. The required `strength` array and any supplied
`reference` cover all `n_points` in input order. The required
`scalar_strength` records the input form.

| Original input for two sites | `scalar_strength` | `strength` |
|---|---|---|
| `0.0` | `0.0` | `[0.0, 0.0]` |
| `0.5` | `0.5` | `[0.5, 0.5]` |
| `[0.5, 0.5]` | `null` | `[0.5, 0.5]` |
| `[0.0, 0.5]` | `null` | `[0.0, 0.5]` |

A numeric marker requires exact expansion, including at one or zero sites.
JSON `null` means vector input, including a constant vector and `[]` at
zero sites. Independently, `reference` is `null` when omitted. Neither
structural null has a range reason. For replay test `scalar_strength is None`.
Recovering the marker from equal entries or treating scalar zero as absent
can change the model fingerprint.

This extends the development v5 contract. Earlier scalar reports retain
their snapshots and fingerprints. An earlier scalar-only v5 reader may
reject vector payloads. Changing only the model leaves source, observation
and row identities intact.

The schema name and v1 identity construction are unchanged. Existing files
are not rewritten. In reports and `to_records(...)` a numerical absence
becomes a JSON null with a local `unavailable_diagnostics` map. An owner
with no numerical absences omits the map. Every key is a JSON Pointer
from that owner to its own null. The only value is
`out_of_binary64_range`.

| Owner | Example local pointer |
|---|---|
| Model owner | `/model/mismatch/alpha/0` |
| Fit report, including a nested fit | `/edge_diagnostics/residual/1`, `/edge_diagnostics/mae`, `/summary/max_residual` |
| Fit record | `/algebraic_residual`, `/residual` |
| Active report | `/summary/rms_residual_all` |
| Candidate or marginal record | `/residual` |
| History entry | `/max_residual_all` |

Array indices use the owner's zero-based order. Nested fit indices are local
to the selected subset. Use `row_id` for joins. Independent records retain
their reasons when extracted. Parents omit child paths. A missing boundary
measure or a value dependent on absent weights is a structural null without
a range reason. See [the v5 example](../../guide/inverse/separator-fitting.md#migrating-a-reader-to-v5).

Bound results validate their scientific fields before projection. Both
writers check types, local paths and repeated values in the plain payload.
For models they reconstruct the ordered row identities, verify connectors
against bound points and domain, reconstruct the public terms and compare
the canonical typed snapshot and its fingerprint. The actual final mask
selects row terms only. Full and nested owners must agree on every site
parameter and input form, even with no rows, history or weights. When
connectivity is present, the writers recheck Boolean identification flags
with the selected graph and anchors. Each fixed fit uses its own rows.
They check the conflict witness and evaluate the objective and hard
predicates at any reported weights. This requires no optimization or
tessellation.

For a complete v5 fit, including a row-only fit without bound points, the
writers use the verified observations in local order. They check the source
slope, offset, implied weight difference and edge weight even when the fit
has no weights. With weights they also recompute both predictions, signed
measurement and algebraic residuals, fitted differences and all residual
summaries. Each value and its availability must agree in every copy.
The source measurement can differ from the loss unit. Subtracting rounded
predictions and targets can erase a small signed residual.

The writers convert the reported weights to backend radii with the saved
`weight_shift` and check every site in input order, including isolated
sites. An active report uses the nested fit's final weights twice. The
nested fit covers the selected rows. The parent covers all candidates,
including inactive rows, their marginal copies and the full-set summaries.

Without weights the fit must report `infeasible_hard_constraints` for a
verified contradiction and `numerical_failure` otherwise. These correspond
to early outer exits `infeasible_active_set` and `numerical_failure`,
respectively. A later refit preserves the established outer stop.
A weighted active fit has no proven conflict and reports either `optimal`
with inner convergence or `max_iter` without it. Standalone weighted trials
can use custom statuses to inspect even a contradictory model.

Plain JSON can establish internal consistency only. For example, reversing
the points can contradict retained connectors. A consistent translation
of the entire source may preserve them. Only the original source can
authenticate which points were used.
[Replay](../../guide/inverse/separator-fitting.md#replay-a-model-on-its-observations)
requires those matching data. Isolated records retain local type, sign
and shift checks. They lack the weights needed to verify displacement
direction. Standalone realization reports cannot establish which weights
produced the geometry. History entries can describe earlier weights, which
the writers cannot recover from the final fit. Conflict row numbers are
local indices, even in external ID mode.

For a single row, the algebraic residual, MAE and RMSE must agree in
availability. The same holds for the measurement residual, maximum
magnitude and RMS. At unit confidence the weighted norm and weighted
RMSE also share the measurement residual's availability. History summaries
cover all candidates. Only a full report gives the candidate count.
With multiple candidates a finite RMS can coexist with an unavailable
maximum, so the writers allow that combination in a standalone step.

The file writer validates before opening the destination. Report builders return
JSON-native values. `dumps_report_json(...)` rejects
NaN and infinity. Fit, realized, and active reports round-trip exactly through
JSON, including active no-weights failures. Active reports add an
`availability` block with `weights`, `realization`, `records`, and `reason`.
Unavailable weights-dependent sections and final realization/residual summary
values are JSON null, while the nested final fit and outer path/termination
metadata remain present.

::: pyvoro2.inverse.separator
:::
