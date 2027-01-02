# Fit power weights from separator observations

`pyvoro2` can solve a fixed-site inverse problem for **power/Laguerre
tessellations**: fit power weights so that selected pairwise separators land at
desired locations along the connector lines between sites. A normalized
connector fraction may be any finite real value; restricting it to the segment
between the two sites is a separate model constraint.

New code should begin with the concise fixed-observation surface in
`pyvoro2.inverse`. Advanced objective models, realization checks, reports, and
the experimental active-set outer loop live in
`pyvoro2.inverse.separator`.

The API is geometry-first and domain-agnostic. The same high-level functions
work with supported 3D domains and planar `pyvoro2.planar` domains. Downstream
code decides:

- which site pairs are observed or proposed;
- which periodic image shift belongs to each observation;
- the target separator location;
- and the confidence of each observation.

`pyvoro2` then provides the mathematical and geometric layers:

- resolve and validate separator observations;
- fit power weights under a configurable convex model;
- expose graph, connectivity, and hard-feasibility diagnostics;
- compute the resulting power tessellation;
- detect which requested pairs and periodic images are realized;
- and optionally run a realization-aware active-set outer loop.

The fixed-observation inverse fit and the geometric realization check answer
different questions. For the API-independent derivation, see
[Inverse fitting from separator observations](../../theory/separator-inverse.md).

For namespace selection and lifecycle status, begin with
[Choosing an API](../choosing-api.md). The [glossary](../glossary.md) defines gauge,
component offsets, representation shift, realized face, and active set. Users
migrating from v0.6.3 should also read the
[v0.6.3–v0.8 migration guide](../migration-v0.7.md).

The high-level resolver, observation container, fit result, fit entry
point, and neutral transforms are **stable**. Advanced models, problem and
operator views, report/realization helpers, and layered convenience views are
**provisional**. Active-set refinement is **experimental**. The optional
explicit sparse quadratic backend is **provisional** and supports large static
sparse observation graphs only.

## Canonical downstream integration

External IDs follow the same contract throughout separator resolution,
fitting, active-set refinement, realization records, and reports: provide one
unique non-negative integer per input site. Python integers and NumPy integer
scalars are accepted. With `index_mode='id'`, raw observation endpoints must be
those exact integer IDs; floats, numeric strings, and booleans are rejected
rather than converted.

The same exact policy applies to direct observation indices, periodic shift
components, search and iteration counts, and active-set hysteresis counts.
Public flags and masks accept only Python or NumPy Booleans. Confidence,
targets, model parameters, regularization references, solver tolerances,
`r_min`, and optional `weight_shift` must use finite real numeric values in
their documented positive, non-negative, or signed ranges. Validation happens
before casting or solver work.

Resolved observations own read-only C-contiguous copies of their numerical and
mask data. Model scalars are built-in floats. Site strengths and references
use immutable float64 storage, including disabled entries. `FitModel.penalties`
is an owned tuple. Mutating the original arrays or lists leaves the model
unchanged.

The repository-owned `examples/chemvoro_workflow.py` script is the canonical
chemistry-neutral downstream example. It uses only current canonical imports and
keeps application metadata outside pyvoro2 in an external-ID-keyed sidecar:

```python
import numpy as np
import pyvoro2 as pv
import pyvoro2.inverse as inverse
import pyvoro2.inverse.separator as separator

points = np.array([[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]])
site_ids = np.array([205, 101], dtype=int)
metadata_by_id = {
    205: {'label': 'left-site', 'source_row': 0},
    101: {'label': 'right-site', 'source_row': 1},
}
cell = pv.PeriodicCell(
    vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
)

observations = inverse.resolve_separator_observations(
    points,
    [(205, 101, 0.5, (-1, 0, 0))],
    ids=site_ids,
    index_mode='id',
    domain=cell,
    image='given_only',
)
fit = inverse.fit_weights_from_separators(
    points,
    observations,
    connectivity_check='diagnose',
)
weights = fit.state.mathematical_weights

result = pv.compute(points, domain=cell, ids=site_ids, mode='power',
                    weights=weights, contacts="reciprocal", boundary_measures=True)
boundaries_by_input = result.require_boundaries()

realized = separator.match_realized_pairs(
    points,
    domain=cell,
    weights=weights,
    constraints=observations,
)
fit_rows = fit.to_records(observations, use_ids=True)
fit_report = fit.to_report(observations, use_ids=True)
```

`result.ids`, `result.cell_measures`, `result.empty_mask`, and the collections
returned by `require_boundaries()` share input-site order. A downstream package
can therefore build its own ID-labelled rows with an explicit
`None if empty else measure` policy without reading raw backend order. A local
face exposes its selected row via `face.contact`. The anchor shift selects
the physical neighbor image. Inverse matching uses the source-relative
effective shift. Only `return_cells=True` exports and projects inverse cells.
The fit and realization records use external IDs when `use_ids=True`.

Inspect `fit.identification` before comparing fitted state across observation
components. `fit.state.global_representation_shift` records only the common
backend representation shift; it is not a fitted physical quantity. The
complete executable example also demonstrates same-image and wrong-image
realization reporting and JSON-friendly report export. The public deterministic
paper-style ladder is in `examples/paper_regressions.py`; both scripts and their
run instructions are described in `examples/README.md`.

## Geometry of one pair

For a pair of sites `i` and `j`, choose one specific image `q_j` of site `j`.
In a nonperiodic domain, `q_j = p_j`. Let

- `d = ||q_j - p_i||`,
- `z = w_i - w_j`,

where `w` are the fitted power weights.

Then the separator position along the connector is affine in `z`:

$$
 t(z) = \frac{1}{2} + \frac{z}{2 d^2}
$$

for normalized fraction, and

$$
 s(z) = \frac{d}{2} + \frac{z}{2 d}
$$

for absolute position measured from site `i`.

The connector line extends beyond both sites, so neither the geometry nor the
measurement type inherently restricts `t` to `[0, 1]`. Add an explicit
between-sites restriction when that is part of the observation model.

This is why `pyvoro2` exposes the measurement type explicitly: a loss in
fraction-space and a loss in position-space are **different optimization
problems**.

Use `measurement="f"` for `"fraction"` or `measurement="p"` for `"position"`.
These exact short spellings also work for model units. Observations, row
IDs and reports use the full spelling. Switching spellings preserves the
fit. Switching units changes the meaning of the numbers you supply.

## Step 1: resolve separator observations once

```python
import numpy as np
import pyvoro2 as pv
import pyvoro2.inverse as inverse
import pyvoro2.inverse.separator as separator

points = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
box = pv.Box(((-5, 5), (-5, 5), (-5, 5)))

observations = inverse.resolve_separator_observations(
    points,
    [(0, 1, 0.25)],
    measurement='fraction',
    domain=box,
)
```

Each raw tuple is `(i, j, value[, shift])`, where `shift=(na, nb, nc)` is the
integer lattice image applied to the **original source site** `j`, in the
original user row basis `A`. Planar shifts have two components. The connector
is `delta = RN(p_j - p_i + shift @ A)`: binary64 source operands are interpreted
exactly and the complete affine expression is rounded once per component.
Source points are not snapped or remapped for this calculation, and source-only
resolution does not require native-frame admission. Domain-free and nonperiodic
zero-shift rows retain ordinary source subtraction.

`distance2` is computed from this canonical rounded `delta`, `distance` from
`distance2`, and target conversions from `distance`. The exact squared-distance
key used to choose a nearest image is not substituted for `distance2`.

An explicit shift names that image and is used unchanged, even if another
image is nearer. If a periodic observation omits the shift and
`image='nearest'`, pyvoro2 certifies the minimum-image displacement for the
exact binary64 values supplied. Exact ties use stable endpoint orientation, so
reversing an ordered pair negates its shift and displacement. For separator
inference, the stable keys are the resolved internal site indices in the fixed
point ordering. External IDs remain metadata and do not participate in exact-
tie geometry; relabeling them cannot change the selected image. This does not
define a point-array permutation invariant or a public tie mode. The public
`image_search=1` default remains available as a performance hint: it seeds a
bounded incumbent search but cannot change a successful shift, displacement,
or distance. Certification that exceeds the private bounded resource contract
fails explicitly; increasing `image_search` is not a correctness remedy.

The resolved `SeparatorObservations` object stores the validated pair indices,
shifts, connector geometry, and targets in both fraction and position form.
Resolver-created observations are also bound to the exact caller-order points,
domain representation, dimension/count, and ID provenance used here. The
public direct constructor remains useful for already-resolved row data; a valid
directly constructed object is source-unbound rather than being assigned
fabricated points or a domain.

When such an already resolved object is passed to a fitting function with
points, those points establish or verify exact source points. Leaving
`domain=None` makes no additional domain assertion and does not erase a domain
already bound by the resolver. On an unbound object, the same call establishes
an exact no-domain source; supplying a non-`None` domain establishes or verifies
that exact representation. The observation object's owned IDs remain
authoritative. Realization and active-set operations always verify the full
source they use.

Observations resolved under the previous remapped-reference convention may
fail source verification. Resolve them again from their original points and raw
observations. Explicit coefficients must be interpreted in the source reference
above; old primary-relative coefficients are not silently translated. Copying,
replacement, subsetting and same-version pickle preserve inferred status and
exact source association, but do not migrate old geometry.

For example, with unit period and original x coordinates `(1/8, 3+3/8)`,
reusing an old primary-relative explicit shift `0` gives a connector of length
`3.25`, not the short connector of length `0.25`. Use source shift `-3` to
request the latter. If the exact relation `p_i = u_i + K_i @ A` between original
and primary sites is independently known, an old primary-relative shift `c`
converts as `s = c - K_j + K_i`. Nominal native preparation shifts alone do not
establish that relation when snapping or projection rounding changes coordinates.

Every valid object has source-independent row IDs and an ordered
observation-set fingerprint. Row identity includes the complete canonical row
model but not warnings. Subsetting retains row IDs and input indices, duplicate
rows remain distinct, and reordering changes the set fingerprint. A later
verified source binding never changes those identities.

## Step 2: define the fitting model

```python
model = separator.FitModel(
    mismatch=separator.SquaredLoss(),
    feasible=separator.Interval(0.0, 1.0),
    penalties=(
        separator.ExponentialBoundaryPenalty(
            lower=0.0,
            upper=1.0,
            margin=0.05,
            strength=1.0,
            tau=0.01,
        ),
    ),
)
```

The model separates three ideas:

- `mismatch=`: how target-vs-predicted separator locations are scored,
- `feasible=`: hard admissible sets such as an interval or fixed value,
- `penalties=`: soft penalties such as outside-interval or near-boundary
  repulsion.

Built-in pieces currently include:

- `SquaredLoss()`
- `HuberLoss(delta=...)`
- `Interval(lower, upper)`
- `FixedValue(value)`
- `SoftIntervalPenalty(lower, upper, strength=...)`
- `ExponentialBoundaryPenalty(...)`
- `ReciprocalBoundaryPenalty(...)`
- `L2Regularization(...)`

### Bind a model to a specific set of observations

For a model with scalar observation parameters you can pass the specification
straight to a fit. A vector of site strengths or references also works this
way. Use `bind` to check the source, exact site IDs and ordered rows up front.
The returned model belongs to those observations.

```python
from pyvoro2.inverse import separator as sep

sites = [[0., 0.], [2., 0.]]
obs = sep.resolve_separator_observations(sites, [(0, 1, .25)], measurement="f")
spec = sep.FitModel(
    mismatch=sep.SquaredLoss(space="fraction"),
    feasible=sep.Interval(0., 1.),
    regularization=sep.L2Regularization(.5, reference=[0., 1.]),
)
bound = spec.bind(obs)
result = sep.fit_weights_from_separators(sites, obs, model=bound, solver="admm")
```

Omitted units and `space=None` inherit the source measurement, even when
the loss uses another unit. Equal hard endpoints specify a fixed value.
Use `.bind(obs)` whenever a hard or penalty parameter is a row vector.
Its shape must be exactly `(m,)` in the local order of the `m` observations,
even with zero rows. For an active fit, bind to all candidates.

`L2Regularization(strength=0., reference=None)` accepts one nonnegative
strength for all sites. With squared loss you can supply a strength for each
site. Both site vectors have shape `(n_points,)` in **point order**, even
when `m == n_points`. Reorder them with the points. Selecting, dropping or
repeating observations leaves them intact. Use finite real entries, even
for a reference whose strength is zero. A one-element list never broadcasts.

Use one squared-loss unit for the fit, one unit per hard row and one unit
per penalty. Mix and repeat the three penalties in declaration order.
For each term, `lower`, `upper` and `strength` can independently be scalars
or row vectors. To apply a penalty in two units, declare two terms and
set the strength to zero on the rows each should skip. Supply the endpoints
and any `margin`, `tau` or `epsilon` in the term's unit. These three shape
parameters stay scalar. Changing `space` never rescales any parameter.
See the [binding reference](../../reference/inverse/separator.md#binding-model-terms)
for the accepted shapes and scalar families.

Each term has its own activation rule. Zero confidence removes the
observation's mismatch. A zero strength removes just that penalty on
that row. A positive strength still couples the two sites when the
prediction is inside the preferred interval and its penalty is zero.
An `applicable=False` entry skips only the hard condition. Binding still
checks its parameters.

### Fit two images of one pair

The points below lie eight units apart along a periodic axis of length five.
Relative to the original input coordinates, shifts `-2` and `-1` give oriented
connectors of lengths two and three. Both targets are fractions, but the
loss measures positions. The first hard condition restricts a fraction,
the second a position.

```python
import numpy as np
import pyvoro2 as pv
from pyvoro2.inverse import separator as sep

points = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
box = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
rows = [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))]
obs = sep.resolve_separator_observations(
    points, rows, domain=box, measurement="f", confidence=[1., 1.],
)
model = sep.FitModel(
    sep.SquaredLoss(space="p"),
    feasible=sep.Interval([.20, 1.05], [.30, 1.20], space=["f", "p"]),
).bind(obs)
fit = sep.fit_weights_from_separators(points, obs, model=model, solver="admm")
problem = sep.build_power_fit_problem(obs, model=model)
assert fit.is_optimal and fit.objective.hard_constraints_satisfied
np.testing.assert_allclose(fit.weights[0] - fit.weights[1], -12/5, atol=1e-8)
np.testing.assert_allclose(fit.objective.total, 53/800, atol=1e-8)
print(problem.measurement_target, problem.loss_target)  # [.25, .25] and [.5, .75]
print(fit.residuals)  # fraction residuals, approximately [-.05, .116667]
```

For `z = w[0] - w[1]` the two hard predictions are `0.5 + z/8` and
`1.5 + z/6`. The ideal intersection is `[-12/5, -9/5]`. Minimizing half
the sum of squared position errors gives `-36/13` without hard conditions
and `-12/5` with both. Adding only
`SoftIntervalPenalty(1.15, 1.25, strength=[0., 4.], space="p")` gives the
ideal `-172/75`. Adding only `L2Regularization(.05, [0., 0.])` to the
hard model gives weights `[-90/83, 90/83]`.

#### Trust the second site's reference more

Keep the same two images and hard bounds, without any extra penalty.
Give the second site three times the strength of the first.

```python
reg = sep.L2Regularization(strength=[1/30, 1/10], reference=[0., 0.])
site_model = sep.FitModel(
    sep.SquaredLoss(space="p"),
    feasible=sep.Interval([.20, 1.05], [.30, 1.20], space=["f", "p"]),
    regularization=reg,
).bind(obs)
settings = dict(admm_rho=4., admm_abs_tol=1.e-10, admm_rel_tol=1.e-10,
                admm_max_iter=500)
fit = sep.fit_weights_from_separators(
    points, obs, domain=box, model=site_model, solver="admm", **settings,
)
if fit.status != "optimal" or fit.objective is None:
    raise RuntimeError(f"fit stopped with {fit.status}")
assert fit.objective.hard_constraints_satisfied
a, b = fit.weights
np.testing.assert_allclose(
    [a, b, a - b, fit.objective.total],
    [-135/83, 45/83, -180/83, 359/2656], rtol=0., atol=1.e-8,
)
image_report = fit.to_report(obs)
image_obs = obs
image_source = image_report["source"]
```

For fixed `z` the least L2 cost occurs at `(3*z/4, -z/4)`. Add that
cost, `z**2 / 80`, once to the position loss
`((.5 + z/4)**2 + (.75 + z/6)**2)/2`. Counting it for both images
would move the optimum to `-9/5`. The `1e-8` comparison allows for
iteration errors of order `1e-10` amplified by inverse slopes up to eight.
Each hard condition still has to pass its own test at the returned weights,
in its original unit.

| Strengths | Reference | Ideal weights | Total | Example `admm_rho` |
|---|---|---|---|---|
| `[1, 0]` | `[3, -7]` | `(3, 27/5)` | `53/800` | `4.` |
| `[1, 3]` | `[0, 0]` | `(-27/20, 9/20)` | `527/400` | `16.` |
| `[3, 1]` | `[0, 0]` | `(-9/20, 27/20)` | `527/400` | `16.` |

**Choosing the iteration parameter for these examples.** The weaker pair
also works at the default settings. `admm_rho` controls the iterations.
Changing it leaves the model, graph edge weights `rho` and hard predicate
unchanged. The two stronger pairs can stall at the boundary with the
default or with `4.`. In one run at `4.` the second position stayed at
`1.2000000000010171`, about `1.33e-16` beyond the allowed tolerance.
Increasing the budget alone left `status="max_iter"`. With the example
tolerances, `16.` converged for both strong pairs but took 186 iterations
on the weaker pair versus 63 at `4.`. Counts can vary by build.

Check `fit.status` and, whenever an objective is available,
`fit.objective.hard_constraints_satisfied`. An exhausted fit may retain
an inspectable iterate. `hard_feasible` only reports the precheck.
For an active fit, pass `fit_admm_rho` and inspect `result.fit` separately
from `result.termination`.

#### Add both images to an empty selection

To disable only the first hard condition, pass `applicable=[False, True]`
to the interval before binding. Both rows still contribute loss. To choose
which observations enter an active fit, pass a Boolean `active0` mask.
The active solver projects all row parameters from the full model at each
step so a dropped image can re-enter with its original terms.

```python
options = sep.ActiveSetOptions(add_after=1, drop_after=1, relax=1., max_iter=1)

def from_empty(bound):
    return sep.solve_self_consistent_power_weights(
        points, obs, domain=box, model=bound, active0=np.zeros(2, dtype=bool),
        fit_solver="admm", options=options, return_history=True,
        fit_admm_rho=4., fit_admm_abs_tol=1.e-10, fit_admm_rel_tol=1.e-10,
        fit_admm_max_iter=500,
    )

active = from_empty(site_model)
step, = active.history
assert (step.n_active_fit, step.n_realized, step.n_active) == (0, 2, 2)
assert step.rms_residual_all == .25  # equal weights, measured in fractions
assert active.termination == "max_outer_iter" and active.fit.is_optimal
assert active.active_mask.tolist() == [True, True]
assert active.fit.objective.hard_constraints_satisfied
np.testing.assert_allclose(active.fit.weights, [-135/83, 45/83], rtol=0., atol=1.e-8)
assert active.rms_residual_all < .1  # fresh two-row refit

conflicting = sep.FitModel(
    sep.SquaredLoss(space="p"),
    feasible=sep.Interval([.20, 1.25], [.30, 1.30], space=["f", "p"]),
    regularization=reg,
).bind(obs)
failed = from_empty(conflicting)
failure_report = failed.to_report()
assert failed.termination == "max_outer_iter" and len(failed.history) == 1
assert failed.fit.status == "infeasible_hard_constraints"
assert failed.fit.weights is None and failed.realized is None
assert failure_report["fit"]["conflict"] is not None
assert failure_report["active_mask"] == [True, True]
```

Both images entered on the last update. The mandatory refit adds no
history row. Its failure preserves the outer stop, accepted mask, witness
and both models. It supplies no stale radii, geometry or final weighted
summaries. Starting the conflicting case with both rows selected instead
stops at `infeasible_active_set` before the first realization.

#### Give each image a different boundary penalty

Keep the two connectors and hard intervals above. Give the second target
slightly less confidence. Repel the first separator from the ends of a
fraction interval and the second from the ends of a length interval.
The first image needs both a fraction and a position coordinate. The
second shares one position coordinate across its loss, bound and penalty.

```python
boundary_obs = sep.resolve_separator_observations(
    points, rows, domain=box, measurement="f", confidence=[1., 27/32],
)
boundary_model = sep.FitModel(
    mismatch=sep.SquaredLoss(space="p"),
    feasible=sep.Interval([.20, 1.05], [.30, 1.20], space=["f", "p"]),
    penalties=(
        sep.ExponentialBoundaryPenalty(
            [0., 1.], [.5, 1.5], 1/8, [1/32, 0.], 1/8, space="f",
        ),
        sep.ReciprocalBoundaryPenalty(
            [0., .5], [1., 1.25], 1/4, [0., 3/2048], 1/16, space="p",
        ),
    ),
    regularization=sep.L2Regularization([1/16, 3/16]),
).bind(boundary_obs)
boundary_fit = sep.fit_weights_from_separators(
    points, boundary_obs, model=boundary_model, solver="admm",
    admm_abs_tol=1.e-10, admm_rel_tol=1.e-10, connectivity_check="diagnose",
)
assert boundary_fit.is_optimal and boundary_fit.objective.hard_constraints_satisfied
np.testing.assert_allclose(boundary_fit.weights, [-1.5, .5], rtol=0., atol=5.e-9)
print(boundary_fit.objective.penalty_terms)  # about 0.0229925 and 0.0117188
print(boundary_fit.residuals)  # source fractions, approximately [0, 5/36]
boundary_report = boundary_fit.to_report(boundary_obs)
```

The site anchors put the weights at `(3*z/4, -z/4)` for fixed difference
`z`. At `z = -2` both hard conditions are slack. The derivatives of the
position loss, exponential penalty, reciprocal penalty and site cost are
`15/256`, `0`, `9/256` and `-24/256`, respectively. They sum to zero.
The minimum cost is $183/1024 + 1/(16e)$, about `0.2017034`. The bounds
in each disabled row still have to describe a valid interval.

### Objective normalization

Use the slope, offset and target in the **loss** unit for the residual

$$
e_r(w)=\beta_r+\alpha_r(w_{i_r}-w_{j_r})-\mathrm{target}_r,
$$

the squared loss is $\frac12e_r^2$. Huber loss is

$$
\ell_\delta(e)=
\begin{cases}
\frac12e^2, & |e|\le\delta,\\
\delta\left(|e|-\frac12\delta\right), & |e|>\delta.
\end{cases}
$$

Row confidence multiplies only the mismatch loss. For site strengths
$\lambda_i$ and reference power weights $r_i$, `L2Regularization` adds

$$
R(w) = \frac{1}{2}\sum_{i:\lambda_i>0}\lambda_i(w_i-r_i)^2.
$$

A scalar supplies the same $\lambda_i$ everywhere. `reference=None`
means $r_i=0$ in the energy. Evaluate this term once per site on the
mathematical weights, before shifting them for conversion to radii.
Skip disabled terms before subtracting or squaring, even for an extreme
reference. A reference can still choose the representative of a free
component. With $\Lambda=\operatorname{diag}(\lambda_i)$, the gradient is
$\Lambda(w-r)$ and the Hessian is $\Lambda$.

Each enabled penalty uses its own complete affine expression $y$ for
that row. Fractions use the stored squared distance and positions use
the stored distance. Evaluating a penalty on a rounded prediction or
converting that prediction to another unit can change the branch or cost.

`SoftIntervalPenalty(a, b, s)` contributes

$$
s\left(\max(a-y,0)^2+\max(y-b,0)^2\right),
$$

while `ExponentialBoundaryPenalty(a, b, m, s, tau)` contributes

$$
s\left[
\exp\left(\frac{a+m-y}{\tau}\right)
+\exp\left(\frac{y-(b-m)}{\tau}\right)
\right].
$$

The exponential term requires `margin >= 0` and `tau > 0`. Both boundary
penalties require `upper > lower`, `strength >= 0` and
`2 * margin <= upper - lower`. The width comparison uses the exact values
of the validated binary64 operands, even if the inner endpoints round to
the same number. Penalties keep their full strength without a half-factor.
For one inward distance $d$, `ReciprocalBoundaryPenalty` uses

$$
q(d)=
\begin{cases}
0, & d\ge m,\\
s(1/d-1/m), & \epsilon<d<m,\\
s\left[(1/\epsilon-1/m)-(d-\epsilon)/\epsilon^2\right],
  & d\le\epsilon,
\end{cases}
$$

and contributes $q(y-a)+q(b-y)$. The linear branch is used at
$d=\epsilon$ and the inactive branch at $d=m$. Value and first derivative are
continuous at $\epsilon$; the derivative jumps at $m$, so no unique derivative
is claimed there. Require `0 < epsilon < margin`.

A penalty with `strength=0` on every row is mathematically absent. Its value and
derivatives are exactly zero without evaluating dangerous branch expressions;
it does not force ADMM, hide the quadratic operator, change graph coupling, or
change the fitted solution. An exactly zero named report component may remain.

For hard lower bound $a$, prediction $y$, and upper bound $b$, classification
uses

$$
v=\max(a-y,y-b,0),
\qquad
t=10^{-12}+64\epsilon_{64}\max(|a|,|y|,|b|),
$$

where $\epsilon_{64}$ is float64 machine epsilon. The row is satisfied exactly
when $v\le t$ and the three values are finite. The precheck allows for
rounding both the prediction and this comparison. ADMM projects between
the accepted endpoints in each hard unit and has separate stopping tolerances.
Even for a fixed value close to $10^{-12}$, problem construction and
ADMM find each endpoint in bounded work. The endpoint passes the row
test and the next float outward fails. The original bounds still
determine the reported violation and tolerance.

## Step 3: fit power weights

```python
fit = inverse.fit_weights_from_separators(
    points,
    observations,
    model=model,
)
```

The default is a certified direct solve with dense NumPy linear algebra.
Select sparse SciPy linear algebra explicitly when the fixed observation graph
is large and local:

```bash
python -m pip install "pyvoro2[sparse]"
```

```python
sparse_fit = inverse.fit_weights_from_separators(
    points,
    observations,
    solver='direct',
    linear_backend='sparse',
)
print(sparse_fit.solver_termination.solver)          # direct
print(sparse_fit.solver_termination.linear_backend)  # sparse
```

`solver='direct'` accepts a purely quadratic model. Huber mismatch,
applicable hard constraints and positive-strength penalty rows require
`solver='admm'`. With zero observations, any scalar penalty strength
broadcasts to zero rows, just like `strength=[]`. A squared-loss fit then
allows `direct` and `problem.quadratic_operator`. An empty starting mask
on a nonempty candidate set still requires `fit_solver="admm"` if any
candidate has an enabled penalty. Only selected rows enter each solve
and its feasibility check.
Whenever a component solve is required, explicit ADMM runs the
iterative method, including for a purely quadratic model.
`linear_backend='dense'` never imports SciPy;
`linear_backend='sparse'` explicitly requires it. Neither route changes backend
at a site-count threshold.

For squared loss, both solvers and both backends certify the **returned
weights** of every component with only mismatch and optional L2. This
applies after alignment and recovery, including beside constrained components
and when dropping a term restores a purely quadratic component. It does
not extend to general ADMM components. Let $F$ be the exact component
objective and $F^*$ its continuous minimum. Success requires
$0 \le F-F^* \le \max(1,p)\,2^{-43} F$. Here $p$ is the component's
site count if any site has positive strength, or one less otherwise.
The check uses stored binary64 coefficients, targets, confidences,
strengths and references as exact inputs.

Read `fit.objective_breakdown.total` as a rounded diagnostic. Even a normal
total can contain rounded subnormal terms, and a tiny positive energy can
round to zero. At exact zero, every positive-confidence residual must
vanish and every positive-strength site must match its reference. If the
solver cannot prove the bound after recovery, expect
`status='numerical_failure'`, `converged=False` and no weights or objective
breakdown. Rounding an exact minimizer can still leave too large a gap.

The linear backend changes only matrix storage and weight-system linear
algebra. Both backends use the same observation rows, periodic image labels,
effective graph, component anchors, final component-alignment policy, and
quadratic success certificate. The method and backend are inspectable through
`fit.solver`, `fit.linear_backend`, and the corresponding fields on
`fit.solver_termination`. A degenerate fit that needs no component solve, such
as an empty observation set or an all-zero-confidence model with only singleton
components, reports `solver='none'`, `linear_backend=None`, and `n_iter=0`.
For ADMM, `n_iter` is the maximum number of completed iterations over
components. It includes the last component even if its required gauge
shift produces nonfinite weights or final certification fails.
If a component runs out of iterations, its `max_iter` warning appears
once even when a later step fails.

ADMM scalar updates are themselves certified. Mismatch-only squared and Huber
rows keep their vectorized proximal path. A row that needs a positive-strength
scalar penalty uses a private bracketed solver with exact branch breakpoints,
rigorous one-sided derivative enclosures, scaled binary64 exponential
evaluation, and safeguarded Newton/ordered-float bisection. It returns a
coordinate only with proved exact point signs or an adjacent numeric-float sign
bracket. Adjacent endpoints are selected by a direct termwise objective
difference. A bracket, evaluation,
expansion, or iteration failure produces `status='numerical_failure'` with no
stale weights or objective breakdown; `status_detail` identifies the original
and component-local observation rows and retains scalar iteration, expansion,
candidate, bracket, derivative, localization, and fallback evidence. A failure
during ADMM attempt `k` normally records
only the `k - 1` iterations that completed.

The v0.8 migration is:

| Removed call | Current call |
|---|---|
| `solver='auto'` | `solver='direct', linear_backend='dense'` |
| `solver='analytic'` | `solver='direct', linear_backend='dense'` |
| `solver='sparse'` | `solver='direct', linear_backend='sparse'` |
| `solver='admm'` | `solver='admm', linear_backend='dense'` |

The removed ADMM keywords `max_iter`, `rho`, `tol_abs`, and `tol_rel` become
`admm_max_iter`, `admm_rho`, `admm_abs_tol`, and `admm_rel_tol`. The active-set
wrapper uses the same names with a `fit_` prefix.

The result contains:

- fitted `weights` and shifted `radii`,
- predicted separator locations in both fraction and position form,
- residuals in the chosen measurement space,
- `edge_diagnostics` with quantities such as `z_obs`, `z_fit`, and weighted
  difference-space inconsistency summaries,
- `objective_breakdown` with mismatch, penalty, and regularization totals for
  the packaged candidate weights, plus the hard status, per-unit maxima
  and worst applicable row,
- solver/termination metadata including optional `status_detail`,
- and explicit infeasibility reporting for contradictory hard constraints.

### Read a fit through its scientific layers

The layers are deliberately one-directional rather than one monolithic result:

```text
resolved observations + sites
            |
            v
fixed-observation fit
    |-- fitted state and identification
    |-- observation predictions and objective
    |-- graph and operator diagnostics
    `-- fixed-solver termination
            |
            v  (explicit forward realization request)
realized geometry and requested-image matching
            |
            v  (experimental outer loop only)
active-set path and outer termination
```

A small algebraic residual does not imply that the requested pair is a realized
face. Realization and the active-set path are therefore separate objects and
separate lifecycle layers.

`SeparatorFitResult` keeps all existing flat fields and adds lightweight
layered views. The views reference existing arrays; they do not copy fitted or
observation data.

```python
state = fit.state
print(state.mathematical_weights)
print(state.backend_radii, state.global_representation_shift)

observation_fit = fit.observation_view(observations)
print(observation_fit.targets, observation_fit.confidence)
print(observation_fit.predictions, observation_fit.residuals)

identification = fit.identification
print(identification.effective_observation_components)
print(identification.relative_component_offsets_identified_by_data)
print(identification.component_offsets_selected_by_objective)
print(identification.component_alignment_policy)

termination = fit.solver_termination
print(
    termination.status,
    termination.solver,
    termination.linear_backend,
    termination.converged,
)
```

The identification view always reports
`global_geometric_gauge_identified_by_data == False`: separator differences do
not identify one common additive constant. The informative observation graph
contains only positive-confidence separator rows. Its connected components are
reported by `effective_observation_components`, and
`relative_component_offsets_identified_by_data` is true exactly when this graph
is connected. For disconnected data, `component_offsets_selected_by_objective`
is true only if **every** informative component, including every isolate, has
at least one positive site strength. One anchor fixes the common offset of its
own component. Other supported penalties may have flat regions. The
connectivity field `offsets_identified_in_objective` is true for connected
data or when every informative component is anchored.

`identification.unconstrained_sites` reports sites isolated in that informative
graph. This can differ from the compatibility diagnostic
`fit.connectivity.unconstrained_points`, which retains its candidate-graph
meaning. A site mentioned only by zero-confidence rows is candidate-connected
but observationally unconstrained. Hard restrictions and penalties apply
independently of mismatch confidence and may constrain or bound offsets, but
they are not separator-observation data and never add informative graph edges.
An exact hard equality may fix an offset in a particular model; the current
identification view deliberately does not attempt to summarize that separate
constraint-identifiability question.

With `connectivity_check='none'`, connectivity-derived identification values
are `None`; accessing the view does not rebuild diagnostics that the caller
disabled.

The state view uses `global_representation_shift` for the common shift used to
form non-negative backend radii. This backend representation choice selects a
representative within the global geometric gauge; it is distinct from
independent component offsets and is not information recovered from separator
observations. The compatibility flat field `fit.weight_shift` has exactly this
meaning. Likewise, the compatibility field
`fit.connectivity.gauge_policy` contains the same string as the canonical
`component_alignment_policy`, despite its historical name.

The complete mapping is:

| Scientific layer | Canonical access | Existing flat fields or objects |
|---|---|---|
| Fitted state and backend representation | `fit.state` | `weights`, `radii`, `weight_shift` |
| Identification and component alignment | `fit.identification` | `connectivity` and its effective components, offset flags, effective-graph isolated sites, and `gauge_policy` |
| Observation-space fit | `fit.observation_view(observations)` | `measurement`, `target`, `predicted*`, `residuals`, residual summaries, `used_shifts`; confidence comes from `observations` |
| Objective contributions | `fit.objective` | `objective_breakdown` |
| Algebraic diagnostics | `fit.algebraic` | `edge_diagnostics`, `connectivity` |
| Fixed-solver termination | `fit.solver_termination` | `status`, `status_detail`, `solver`, `linear_backend`, `n_iter`, `converged`, `hard_feasible`, `conflict`, `warnings` |
| Requested-image matching and realized geometry | `realized.requested_image_matching`, `realized.geometry` | all `RealizedPairDiagnostics` fields |
| Experimental outer-loop termination and path | `result.outer_termination`, `result.path` | active-set termination fields, `active_mask`, `marginal_constraints`, `history`, `path_summary` |

The observation accessor applies one exact association rule before presenting
observation-owned arrays beside fit predictions:

- two source-unbound objects match only when they have the exact same
  observation model;
- two source-bound objects match only when they have the exact same canonical
  source;
- a bound/unbound pair and two differently bound sources are rejected.

Length alone is never enough. Private observation origins and source bindings
survive subsets, shallow and deep copies, same-version pickle round trips,
`dataclasses.replace(...)`, and `copy.replace(...)` where available. A
source-inconsistent replacement raises. Reports always use the authoritative
origin held by the result or diagnostic rather than borrowing provenance from
an arbitrary supplied object.

### Reading a hard-constraint result

The precheck is one-sided. **`hard_feasible=True` means no contradiction
was proved.** The fit proceeds with `conflict=None` and empty conflict
indices. The restrictions might still be infeasible. A technical limitation,
such as an unrepresentable bound or failed cycle recovery, adds one
nonfatal warning if no proof succeeds. The solver keeps all rows.
Ordinary uncertainty near a boundary leaves no warning from the precheck.
An external result keeps the warning once when you reconstruct an unchanged
problem with `dataclasses.replace(problem)` or, where available,
`copy.replace(problem)`. You can reuse the same observations with a
different model without carrying the warning over.

Only a certified contradiction gives `hard_feasible=False`. The built-in
fit returns `status='infeasible_hard_constraints'`, `solver='none'`,
zero iterations, no weights, a `conflict` and
`conflicting_constraint_indices` for the participating rows.
Each term records the conservative bound actually used for $w_i-w_j$.
A `<=` term runs from $j$ to $i$ and a `>=` term from $i$ to $j$.
Follow the terms in order to return to the start. Their signed costs
must sum to a strictly negative value, which you can check exactly.

```python
from fractions import Fraction

if fit.conflict is not None:
    costs = [
        Fraction(t.bound_value) * (1 if t.relation == '<=' else -1)
        for t in fit.conflict.terms
    ]
    assert costs and sum(costs) < 0
```

Each `constraint_index` is local to the observations of the fit that
reported the conflict. For an active-set result `active`, first look up
the row in the nested fit. Match its `row_id` or `input_index` to the full input.
For example, if only input rows 1 and 3 were active, their indices in the
refit are 0 and 1.

```python
report = active.to_report()
inner = report["fit"]
by_id = {row["row_id"]: row for row in report["constraints"]}
if inner["conflict"] is not None:
    for term in inner["conflict"]["terms"]:
        row = inner["constraints"][term["constraint_index"]]
        original = by_id[row["row_id"]]
        assert original["input_index"] == row["input_index"]
```

For a weighted candidate, read `fit.objective.hard_constraints_satisfied`.
Each applicable row is checked separately on the final prediction, including
zero-confidence rows. In `fit.objective.hard_by_space` each unit has its
own `satisfied`, `max_violation` and `max_tolerance`. The two maxima may
belong to different rows. `hard_max_violation` and `hard_max_tolerance`
remain available in a single unit, are zero without applicable rows and
are `None` for mixed units.

To find the **worst row**, compare each violation to its own tolerance.
For the two-image example, try zero weights and change the upper bounds.

```python
trial_model = sep.FitModel(
    sep.SquaredLoss(space="p"),
    feasible=sep.Interval([.20, 1.05], [.375, 1.374], space=["f", "p"]),
).bind(image_obs)
trial_problem = sep.build_power_fit_problem(image_obs, model=trial_model)
trial = sep.build_power_fit_result(
    trial_problem, np.zeros(2), status="trial", converged=False,
)
worst = trial.objective.hard_worst_row
assert worst.constraint_index == 0 and worst.space == "fraction"
assert worst.row_id == image_report["model"]["row_ids"][0]
print(worst.violation, worst.tolerance)
```

Here the fraction gap of 0.125 divided by its tolerance exceeds the
position gap of about 0.126 divided by its tolerance. Exact ties, including
zero violations throughout, select the first applicable row in fit order.
With no applicable rows there is no worst row. Without weights there is no
evaluated objective. A precheck conflict is separate from this ranking.

If ADMM runs out of iterations with a usable candidate, `max_iter` retains
the weights with `converged=False`. If ADMM completes but the required
component shift makes a row fail, the fit returns `numerical_failure` without
weights or a fitted objective. In that case `hard_feasible` remains true.
Another representative might satisfy the same restrictions.

Both low-level fits and active-set results also provide `to_records(...)` helpers
that turn per-constraint diagnostics into plain Python rows for downstream
packages, table exporters, or custom reporting. Every observation-aligned row
contains its stable `row_id` in addition to the existing fields.

### Measurement-space and difference-space diagnostics

`SeparatorFitResult` exposes two complementary diagnostic views.

The measurement-space fields `target`, `predicted`, and `residuals` use the
chosen fraction or position units. The fit evaluates the complete expression
\(\beta + \alpha (w_i - w_j) - y_{\mathrm{target}}\) from the weights.
It rounds the prediction separately.

**Migration for residual consumers.** Read `residuals` or the record's
`residual` field. Subtracting `target` from `predicted` can lose a small
discrepancy. For two sites one unit apart with fraction target 0.5 and
weights \((2^{-55}, -2^{-55})\), the prediction rounds to 0.5 and the
residual is \(2^{-55}\). Active-set summaries and reports now retain this
discrepancy. The hard-row test still uses the rounded measurement.

Difference-space quantities live in the implied weight-difference model

\[
 y = \beta + \alpha (w_i - w_j),
\]

with

\[
 z_{\mathrm{obs}} = \frac{y_{\mathrm{target}} - \beta}{\alpha},
 \qquad
 z_{\mathrm{fit}} = w_i - w_j.
\]

Read `edge_diagnostics.residual` for the difference-space error
\((y_{\mathrm{target}}-\beta)/\alpha-w_i+w_j\).
This value can survive even when the displayed `z_obs` and `z_fit`
round to the same number or both exceed binary64 range. Each row also
carries `alpha`, `beta` and `edge_weight` \(=c\alpha^2\), with the original
confidence \(c\). The diagnostic `alpha` rounds the quotient once from
the stored squared distance for fractions, or the stored distance for
positions. At subnormal scales this can differ from `problem.alpha`.
Keep the solver's working coefficients together with their original
observations when reconstructing a problem.

With measurement residuals \(r_k\), `weighted_l2` is
\(\sqrt{\sum_k c_k r_k^2}\) and `weighted_rmse` is
\(\sqrt{\sum_k c_k r_k^2/n}\). The denominator counts every row, including
zero-confidence repeats. The unweighted measurement summaries and algebraic
`rmse` and `mae` also include those rows.

#### Reading available values

Use the array's own mask on the object that exposes it. `True` means
available in that object's observation order.

```python
edge = fit.edge_diagnostics
available = edge.diagnostic_masks["residual"]
usable_errors = edge.residual[available]
reasons = edge.unavailable_diagnostics
```

An unavailable entry is a signed infinity in a read-only `float64` array.
A numerical scalar outside the range is `None`. Both carry the reason
`out_of_binary64_range`, for example at `/residual/1` or `/rmse`. Check
each field independently. One extreme row can still have a finite mean
over the full sample. A value absent because there are no weights has no
range reason. Its array has no mask.

The fit, its observation view and its algebraic diagnostics protect their
own arrays and masks. Make an explicit copy for editing. Use
`problem.predict(weights)` for operational predictions. Hard constraints
continue to use those rounded values, even when the descriptive copy of a
prediction falls just beyond the finite range.

For radii output, the API makes the **global representation shift** explicit:

- by default, `weights_to_radii(...)` uses the minimal common additive shift that
  makes all returned radii non-negative;
- `r_min=` remains available as a compatibility-oriented convenience when a
  specific minimum radius is required;
- `weight_shift=` lets downstream code request one explicit common shift.

Both conversion directions require finite inputs and finite representable
results. `weights_to_radii(...)` also requires a finite, non-negative `r_min`.
If squaring a radius or applying the common shift would overflow, the transform
raises `ValueError`; it does not clip or substitute a fallback value.

After a built-in solve, overflow of the default shift (`weight_shift=None`,
`r_min=0`) returns `numerical_failure` with the completed work count and
no fitted state. For example, shifting weights `[1e308, 1e308, -1e308]` by
`1e308` would overflow. An explicit shift or a positive minimum radius
that cannot represent the weights still raises `ValueError`, as does a
failed conversion in `build_power_fit_result`.

Adding the same number to every weight leaves the complete power diagram
unchanged in exact arithmetic. This common offset is called the geometric
gauge. In a disconnected observation graph, each informative component
can also move by its own offset without changing its observed separator
equations. Different offsets can change the complete realized tessellation.

For solving, connect sites through positive-confidence rows, applicable hard
conditions and enabled penalties, even at zero current cost. These coupled
blocks can be larger than the informative components. A positive strength
anywhere protects its whole block from optional alignment. For fixed
differences $w_i=u_i+t$, the optimal common shift of an anchored block is

$$
t^* = \frac{\sum_{i:\lambda_i>0}\lambda_i(r_i-u_i)}
           {\sum_{i:\lambda_i>0}\lambda_i}.
$$

With one anchor the solver can set that site's weight directly to its
reference. Several anchors can change the differences and the diagram.
If the coupling graph is disconnected, each free block uses the mean of
its own reference entries, or zero without a reference. This rule still
applies when exactly one block is free. `connectivity_check` controls
diagnostics about the informative graph.

In a standalone fit, a site isolated in the model-coupling graph gets its
reference entry exactly, or zero without a reference. This applies even at
zero strength and with no observations.

For disconnected components, the solver and `problem.canonicalize_gauge`
keep the usual NumPy mean when it is finite. If the sum overflows, they
recompute the mean safely. For example, two reference entries of `1e308`
have mean `1e308`. The shifted weights must still pass the final checks.

#### Why a Huber fit can lose precision

Renumbering the same sites can change the Huber loss even when both fits
report `optimal`. For a Huber fit solved by ADMM, this means the iterations
met the stopping tests and the returned weights passed the final checks.
It gives no bound on how close the loss is to its minimum.

The boundary between two sites depends on the difference between their
weights. To set a group's mean, the solver adds the same number to each
weight. Rounding can erase the difference. For example, adding `1e16` to
`0.` and `1.` gives `1e16` twice in binary64. Even a small change in
boundary position can be large compared with the separation of two
measurements. The loss can then grow sharply.

Without hard bounds or enabled scalar penalties, the solver tracks the
lowest cost it has seen. If the last cost ties that positive minimum
exactly and a required shift makes it materially worse, the solver can
sometimes preserve the differences by measuring the stored weights from
a different starting value. Tighter `admm_abs_tol` and `admm_rel_tol`
limit the allowed residual in the stopping test and can lead to
`numerical_failure`. They cannot add precision to the weights.

Compare `fit.residuals` with the precision of your measurements and inspect
`fit.objective.total`. The solver evaluates both on the returned weights
using the full boundary formula. They can reveal errors hidden by the
rounded `fit.predicted`. See
[how the solver checks a shift](../../theory/separator-inverse.md#huber-loss-after-a-component-shift).

#### Component offsets and active fits

The model-coupling mask is exposed under the historical problem-field name
`offset_identifying_constraint_mask`; despite that name, it is a solver
decomposition detail and is not an identifiability claim. Hard restrictions may
bound offsets, and penalties or numerical conventions may choose a returned
representative without guaranteeing a unique optimum. None of those values is
information identified by disconnected separator observations. Inspect
realization results when cross-component competition matters. If a previous
fit returned zero for an isolated site with a nonzero reference at zero
strength, recompute its geometry with the corrected offset.

The experimental active-set wrapper carries offsets from one iterate to the
next only for currently free coupled blocks. Alignment requires an exact
check that all within-block weight differences are unchanged. A hard
bridge therefore prevents the two sides from moving independently.

Each outer step converts the relaxed weights to radii. If an optional
alignment makes that conversion fail, the solver warns and repeats the
same relaxation from the previous iterate toward the unaligned fit. Only
the accepted step contributes to geometry, history and stopping decisions.

After the final refit, even an exact alignment can change the rounded
predictions or prevent radius conversion. If it would invalidate the refit,
the solver warns and retains the unaligned refit for all final outputs.
Both steps honor `weight_shift` and `r_min`. A conversion error on the
unaligned weights still raises `ValueError`.

Connectivity is computed on the graph of **site unknowns**, not on a graph of
periodic images. A periodic shift changes the geometry of one observation row
and of realized-boundary matching, but it does not create an additional fitted
unknown. Interpenetrating periodic nets therefore remain disconnected unless an
observation actually couples their site indices.

### Inspect the observation graph and quadratic normal operator

Advanced workflows can inspect the fixed-observation mathematics directly from
the public problem. The graph and operator views are provisional and are
exported only from `pyvoro2.inverse.separator`.

```python
import numpy as np
import pyvoro2.inverse as inverse
import pyvoro2.inverse.separator as separator

points = np.array(
    [[0.0, 0.0], [2.0, 0.0], [5.0, 0.0]],
    dtype=float,
)
observations = inverse.resolve_separator_observations(
    points,
    [(0, 1, 0.20), (1, 2, 0.70), (0, 2, 0.40)],
    confidence=[1.0, 0.5, 2.0],
)
model = separator.FitModel(
    regularization=separator.L2Regularization(
        strength=0.25,
        reference=np.array([1.0, -1.0, 2.0]),
    )
)
problem = separator.build_power_fit_problem(observations, model=model)

graph = problem.observation_graph
operator = problem.quadratic_operator
B = graph.incidence_dense()
L_obs = operator.observation_laplacian_dense()
A = operator.regularized_normal_matrix_dense()
b_obs = operator.observation_rhs
b = operator.regularized_normal_rhs

fit = inverse.fit_weights_from_separators(
    points,
    observations,
    model=model,
    connectivity_check='diagnose',
)
assert np.allclose(B.T @ fit.weights, problem.predict_difference(fit.weights))
assert np.allclose(
    graph.beta + graph.alpha * (B.T @ fit.weights),
    fit.predicted,
)
assert np.allclose(A @ fit.weights, b)

# Optional conversion; SciPy is also used by linear_backend='sparse'.
try:
    B_sparse = graph.incidence_sparse(format='csc')
    L_obs_sparse = operator.observation_laplacian_sparse(format='csr')
except ImportError:
    B_sparse = L_obs_sparse = None
```

For `n` sites and `m` observations, `B.shape == (n, m)`. Column `r` has
`+1` at `graph.site_i[r]` and `-1` at `graph.site_j[r]`, hence
`B.T @ weights == weights[site_i] - weights[site_j]`. Every observation remains
a column: repeated measurements and observations for different periodic images
of the same site pair are not deduplicated. `graph.observation_indices` maps
those columns back to the resolved input indices, while
`graph.requested_shifts` retains image identity. To reorder rows, rebuild
the problem from the reordered observations. Permuting fields of a derived
graph with `dataclasses.replace` can leave the retained confidence values
in the old order.

The operator uses `problem.alpha`, `problem.beta` and `problem.loss_target`
in `problem.loss_space`. Here the observed value in the normal system is
the loss target. For raw observations use `problem.measurement_target`,
`problem.predict_measurement(weights)` and `problem.edge_diagnostics(weights)`.
Compare with `problem.predict_loss(weights)` to inspect the two units.

$$
\rho_r=c_r\alpha_r^2,
\qquad
q_r=c_r\alpha_r(y_r^{\mathrm{obs}}-\beta_r),
$$

$$
L_{\mathrm{obs}}=B\operatorname{diag}(\rho)B^\mathsf{T},
\qquad
b_{\mathrm{obs}}=Bq,
$$

and, with the site diagonal $\Lambda=\operatorname{diag}(\lambda_i)$,

$$
A=L_{\mathrm{obs}}+\Lambda,
\qquad
b=b_{\mathrm{obs}}+\Lambda r.
$$

There is no extra factor of two. Zero-confidence rows stay in `B` and in all
row-facing arrays, but their informative mask is false and `rho` is zero, so
they add nothing to $L_{\mathrm{obs}}$ or $b_{\mathrm{obs}}$ and do not connect
informative components. The implementation constructs $q$ directly with
scale-safe products; `z_obs` remains diagnostic and is not required to be
representable for a finite normal system.

For a product, use `operator.observation_laplacian_matvec(v)` or
`operator.regularized_normal_matvec(v)`. These methods can return a finite
answer even when an entry of the corresponding matrix cannot fit in a
binary64 float. For example, the following observation has slope 2 and
curvature four times the largest finite float. A contrast of one eighth
brings the product back into range.

```python
import sys
from pyvoro2.inverse import separator as sep

maximum = sys.float_info.max
obs = sep.resolve_separator_observations(
    [(0., 0.), (.5, 0.)], [(0, 1, .5)], confidence=[maximum],
)
op = sep.build_power_fit_problem(obs).quadratic_operator
product = op.observation_laplacian_matvec([.125, 0.])
assert product.tolist() == [maximum / 2, -maximum / 2]
```

In this example, `op.observation_laplacian_dense()` and its sparse counterpart
raise `FloatingPointError` at entry `(0, 0)`. The message names the operator,
the first failing entry in row-major order and the matching matrix-free
method. Check the product for your particular vector. A different contrast
can still overflow, and opposite contributions from infinite working slopes
can give NaN at a site.

At the other end of the range, a positive-confidence observation can have
`graph.rho` rounded to zero. It still connects the sites. Both NumPy and
SciPy conversions use the original confidence and working slope to sum
each entry exactly, including L2 on the diagonal of `A`, then round once.
For example, let `U = math.ulp(0.0)`. A midpoint fraction observation at unit
distance with confidence `U` contributes `U/4` to each diagonal. A single
row causes conversion to fail because that nonzero entry rounds to zero.
Three such rows together give representable diagonal entries of `U` and
off-diagonal entries of `-U`.

If you only need a product, the matrix-free methods also avoid rounding each
matrix entry before multiplication. The [operator reference](../../reference/inverse/separator.md#explicit-matrix-conversion)
describes the range limits and the reduced guarantee for standalone graphs
that have only the supplied `rho`.

The observation-Laplacian nullity counts informative components, including
isolated sites. The nullity of `A` counts only those components without
a positive site strength. L2 adds no observation edges. Complete removal
of the observation nullspace means the original nullity was positive and
the new one is zero.

These null directions describe the mathematical operators. Rounding each
entry of a dense or sparse matrix can change its nullspace or definiteness.
For example, consider two sites joined by one observation with unit
curvature. With L2 strength `1e-17`, both diagonal entries of `A` round
to `1.0`. The exported matrix maps `[1, 1]` to zero, while
`regularized_normal_matvec([1, 1])` returns `[1e-17, 1e-17]`.

The repository benchmark harness
`benchmarks/benchmark_sparse_separator.py` covers small dense-favorable and
medium/large molecular-shaped locality graphs, including disconnected static
components. It records dense/sparse assembly, direct-solve and complete-fit
times, matrix storage, and numerical agreement. This scalability support is
for large **static** geometries. It does not provide trajectory processing, MD
frame reuse, prepared solvers across changing frames, parallel tessellation,
GPU/distributed execution, or scalable all-pairs observation construction.

The fixed normal system is available only for `SquaredLoss` with no
positive-strength penalty rows. Zero strengths and empty row axes leave
this view available. Huber mismatch and models with enabled penalties
still expose `problem.observation_graph`, but
`problem.quadratic_operator` raises `ValueError` rather than claiming to
represent their full objective. Hard interval or equality restrictions may
coexist with the quadratic view; they remain separately visible through
`problem.bounds`, and `operator.normal_equations_characterize_fit` is false
because a constrained optimum need not solve the unconstrained normal
equation.

## Step 4: check geometric realization

A requested pairwise separator is not automatically a realized face in the full
power tessellation. After fitting, you can ask which requested pairs became real
neighbors.

```python
realized = separator.match_realized_pairs(
    points,
    domain=box,
    weights=fit.state.mathematical_weights,
    constraints=observations,
    return_boundary_measure=True,
    return_tessellation_diagnostics=True,
    unaccounted_pair_check='warn',
)
```

`weights=` is the preferred realization input. `radii=` remains accepted as a
backend-compatible representation route; supply exactly one. The common shift
used to form radii is a geometric representation choice, not another fitted
scientific variable.

`match_realized_pairs(..., contact_tol=None)` exposes compute's existing contact
tolerance in both dimensions and input styles. `None` keeps the local relative
default; a finite nonnegative distance replaces it, and zero requests exact
compatibility. Near-symmetric native geometry can fail the default support
threshold even on ordinary-area faces. An explicit tolerance can restore
compatibility for a particular scale, but cannot resolve exact degeneracy or
authorize absence claims from incomplete effective attribution. Setting
`tessellation_check='none'` does not bypass that mandatory coverage gate.
See [practical contact limits](../periodic-contacts.md#practical-support-limits).

This returns purely geometric diagnostics:

- whether each pair is realized at all,
- whether it is realized with the **same** requested periodic shift,
- whether only some **other** image is realized,
- whether one of the endpoint cells is empty,
- an optional boundary measure of the matched boundary
  (**face area** in 3D, **edge length** in 2D); if the requested image is
  absent but another is realized, this is the measure of the first sorted
  realized shift, not the measure of the absent requested boundary,
- any realized unordered site pairs that were absent from the candidate set,
  exposed through `unaccounted_pairs`,
- and optional tessellation-wide diagnostics.

Realization remains an explicit, separate computation. Read periodic-image
matching and optional geometry independently:

```python
matching = realized.requested_image_matching
print(matching.any_realization, matching.same_requested_shift)
print(matching.another_periodic_shift, matching.realized_shifts)

geometry = realized.geometry
print(geometry.endpoint_i_empty, geometry.endpoint_j_empty)
print(geometry.boundary_measure, geometry.tessellation_diagnostics)
```

The fit result never computes or owns a tessellation automatically.

Periodic matching uses a source-indexed label convention for the **observed
numerical contact family**. With unit period and source x coordinates
`(1/8, 3 + 3/8)`, the requested forward nearest shift is `-3`. The prepared
sites are at `(1/8, 3/8)` and their corresponding raw contact has shift zero;
the matcher reports that contact as `-3`. Raw cells returned by `return_cells`
keep their existing anchor-relative `adjacent_shift` values. Diagnostic shifts,
including unaccounted-pair shifts, can therefore differ from raw cell labels.

The matcher requests the same immutable G1a table as public compute and calls
`require_complete(reference='effective', reciprocal=False)` before classifying
any observation. This includes unrequested observed boundaries, even with
`unaccounted_pair_check='none'`. Unknown identity, invalid/degenerate geometry,
incomplete search or unavailable exact relative transport therefore refuses
instead of producing a false negative. Native-empty sites with no boundaries
add no independent coverage requirement.

One-sided positive identities count as observed. Reciprocal correspondence is
not required for this Boolean report. Both directed observations contribute
image identities with exact reversal. Scalar measure requests refuse ambiguous
multiple same-direction occurrences; no silent overwrite, sum or average is
performed for those occurrences. Raw-cell mutation cannot rewrite the table.
The active-set consumer propagates refusal before a decision or final result.

Complete observed accounting means only that every necessary native observation
has an identity in the requested reference. A missing key then means not
observed, not mathematically absent from the source diagram. The common
[contact contract](../periodic-contacts.md) describes reference limits, partial
results and the omitted-facet negative control. G1b and inverse I0/I1 redesign
remain separate work.

## Optional: refine the active set

For sparse or noisy candidate sets, the useful high-level workflow is often:

1. fit on a current active set;
2. run the actual power tessellation;
3. keep or re-add observations according to realized support;
4. repeat until active and realized sets agree.

This is a practical realization-aware outer algorithm. It is not part of the
exact graph/Laplacian theory of the fixed-observation inner fit, and its
termination status and path diagnostics should be inspected explicitly.

The explicitly experimental separator API provides this as:

```python
result = separator.solve_self_consistent_power_weights(
    points,
    observations,
    domain=box,
    model=model,
    options=separator.ActiveSetOptions(
        add_after=1,
        drop_after=2,
        relax=0.5,
        max_iter=25,
        cycle_window=8,
    ),
    fit_solver='admm',
    fit_linear_backend='dense',
    return_history=True,
    return_boundary_measure=True,
    return_tessellation_diagnostics=True,
)
```

The solver is generic:

- it never invents candidate pairs,
- it never silently changes the user-supplied periodic image,
- it uses realized faces rather than any domain-specific contact logic,
- it supports hysteresis, under-relaxation, cycle detection, and marginal-pair
  reporting.

## Reading the final diagnostics

`solve_self_consistent_power_weights(...)` returns both a final low-level fit and
rich per-constraint diagnostics.

Its optional `contact_tol=None` has the same meaning as in `match_realized_pairs`
and reaches every intermediate path realization and final-state realization.
The default and solver semantics are unchanged. Repeated exact attribution can
remain a material part of active-set runtime.

Useful fields include:

- `result.constraints`: the resolved pair set used throughout the solve,
- `result.model` and `result.fit.model` hold the full candidate specification
  and the selected fit specification, both bound to their own observations,
- `result.active_mask`: final active-set membership,
- `result.realized`: optional realized-face matching diagnostics, including
  `unaccounted_pairs` when the final tessellation realizes candidate-absent
  pairs; it is `None` when the final fit has no usable weights,
- `result.connectivity`: final candidate-graph and active-graph connectivity
  diagnostics plus the component-alignment policy used for disconnected
  components,
- `result.path_summary`: compact optimization-path diagnostics that answer
  questions such as whether the fit-active graph was **ever** disconnected,
  whether active-component offsets were ever not identified by the pairwise
  data, and whether the tessellation ever realized pairs that were absent from
  the candidate set,
- `result.history`: optional per-iteration rows; each row distinguishes the
  fit-active mask (`n_active_fit`) from the post-toggle mask used for the next
  iteration (`n_active`), and also records fit-active component counts and the
  number of realized pairs absent from the candidate set on that iteration,
- `result.diagnostics`: optional per-constraint targets, predictions, residuals,
  endpoint-empty flags, boundary measure, toggle counts, and generic status
  labels,
- `result.rms_residual_all` / `result.max_residual_all`: summaries over **all**
  candidate constraints, each `None` if the value is outside the finite
  range or if final weights are absent,
- `result.tessellation_diagnostics`: final tessellation-wide checks,
- `result.marginal_constraints`: indices of toggling / cycle / wrong-shift
  pairs.

Each history row summarizes all candidates at the weights used to realize
that iteration, including any relaxation. Final candidate summaries use the
final refit weights, which can differ from the last relaxed iterate. The
nested fit summarizes only its active rows. Both RMS and maximum absolute
residual are unweighted and include zero-confidence rows in the relevant set.

Inspect `result.unavailable_diagnostics` for the two final summaries and
`result.history[k].unavailable_diagnostics` for that step. A missing final
state leaves the final mapping empty. A range exit leaves the state intact.
Use `result.diagnostics.diagnostic_masks["residuals"]` in full candidate
order and `result.fit.diagnostic_masks["residuals"]` in selected order.
Match rows across these orders by `row_id`, including duplicate pairs.

Keep the final fit, realization, candidate diagnostics and path from the
same run. Matching masks alone cannot establish that two relaxed steps
are consecutive. Matching observed lengths also leaves the other boundaries
undetermined. Copies and same-version pickle round trips retain the
associations with the actual step order and backend radii.

The layered aliases make the inner/outer boundary explicit:

```python
final_inner_fit = result.inner_fit
final_realization = result.final_realization
candidate_diagnostics = result.candidate_diagnostics
outer_termination = result.outer_termination
path = result.path
```

`path.active_mask`, `path.marginal_constraint_indices`, `path.history`, and
`path.summary` share the existing active-set result data. The outer termination
is experimental and does not change the exact fixed-observation meaning of
`final_inner_fit`. In particular, outer and inner convergence are distinct:

```python
assert result.converged == (result.termination == 'self_consistent')
final_state_available = result.final_state_available
unavailable_reason = result.final_state_unavailable_reason
final_inner_converged = result.final_refit_converged
```

A final `optimal` or `max_iter` fit with complete finite weights has an
available state; all final geometry, predictions, residuals, and candidate
records are recomputed from those exact weights. A weighted `max_iter` result
remains non-converged at the inner layer. If a final fit has no usable weights,
`final_realization`, `candidate_diagnostics`, the candidate residual summaries,
and optional tessellation diagnostics are `None`. Historical path data,
connectivity, warnings, cycle metadata, and path-derived marginal indices
remain inspectable. No preceding realization is presented as the final one.

Transient path diagnostics are intentionally **inspectable** rather than
noisy: final-state `connectivity_check=` / `unaccounted_pair_check=` policies
still control warnings or exceptions, while `result.path_summary` and
`result.history` expose optimization-path events without turning every transient
component split into a default warning.

Status labels are intentionally generic, for example:

- `stable_active`
- `stable_inactive`
- `toggled_active`
- `toggled_inactive`
- `realized_other_shift`
- `active_unrealized`
- `cycle_member`

## Exporting diagnostics as plain records

Downstream packages often want rows rather than structured NumPy-heavy result
objects. The power-fitting package now exposes lightweight record exporters:

```python
rows = result.to_records(use_ids=True)
selected = result.constraints.subset(result.active_mask)
fit_rows = result.fit.to_records(selected, use_ids=True)
realized_rows = (
    None
    if result.realized is None
    else result.realized.to_records(result.constraints, use_ids=True)
)
if result.fit.conflict is not None:
    conflict_rows = result.fit.conflict.to_records(ids=result.constraints.ids)
```

These helpers keep the core API numerical while making it straightforward to
feed results into custom logs, JSON encoders, or dataframe construction in a
downstream package.

### Migrating a reader to v5

Check `schema.version` on each report, including nested fits and
realizations. New reports always use integer version 5. The schema name,
report kinds and v1 observation identities stay the same. Keep saved v1
or v4 files with their matching reader. Versions 2 and 3 belong to the
archived development line. To obtain v5, rerun with the original observations
and model. Old diagnostics cannot recover a missing model. There is no
writer switch or implicit conversion.

Read the full candidate `model`, final `active_mask` and selected
`fit.model` even when there is no history or final geometry. Geometry-only
reports have no model. `use_ids` specifies how to read site labels in records.
The model always carries both the site index axis and its ID correspondence.
In `model.sites.regularization`, `strength` always lists every site.
The required `scalar_strength` is a number for scalar input, including
`0.0`, and JSON `null` for vector input, including constant vectors and
`[]`. The separate `reference` is either `null` or a full vector. Both
nulls are structural and carry no `unavailable_diagnostics` entry.

For `ExponentialBoundaryPenalty` and `ReciprocalBoundaryPenalty`, read
`lower`, `upper` and `strength` separately. A number means scalar input.
An array means row input, including a constant array or `[]` on an empty
selection. These terms have no `broadcast` field. Pass their resolved
`space` and scalar shape parameters through unchanged.

This extends the development v5 contract. Existing scalar snapshots and
fingerprints are unchanged. A scalar-only v5 reader may reject a vector
payload. Do not infer input form from equal entries. A scalar and a
constant vector can give the same weights but have different model
fingerprints. Their source, observation and row identities stay the same.
For mixed hard conditions read `hard_by_space` and `hard_worst_row`.
An aggregate without a common unit is structurally null.

The numerical availability rules from v4 still apply.
Consider two unit-separated sites with fraction targets \(0.5,M\) and
confidences \(1,0\), where \(M\) is the largest finite binary64 value.
The second algebraic residual \(2M-1\) is outside the range. Its measurement
residual remains finite and the two-row algebraic MAE rounds to \(M\).

```python
import sys
from pyvoro2.inverse import separator

M = sys.float_info.max
points = [(0., 0.), (1., 0.)]
observations = separator.resolve_separator_observations(
    points, [(0, 1, .5), (0, 1, M)], confidence=[1., 0.],
)
fit = separator.fit_weights_from_separators(points, observations)
mask = fit.edge_diagnostics.diagnostic_masks["residual"]
assert mask.tolist() == [True, False]
report = fit.to_report(observations)
second = report["fit_records"][1]
assert second["algebraic_residual"] is None
assert second["unavailable_diagnostics"]["/algebraic_residual"] == "out_of_binary64_range"
assert second["residual"] == -M
assert report["edge_diagnostics"]["mae"] == M
```

The corresponding JSON uses `null`. Each report, observation record and
history row owns its own `unavailable_diagnostics` map. Keys are local JSON
Pointers. The report above lists `/edge_diagnostics/z_obs/1`,
`/edge_diagnostics/residual/1` and `/edge_diagnostics/rmse`. The second
record lists `/z_obs` and `/algebraic_residual`. No parent repeats a child's
paths. Empty maps are omitted. Missing state and unrequested boundary
measures have no range reason. The [reports notebook](../../notebooks/06_powerfit_reports.md)
runs this example and shows the JSON.

When saving a report, keep the original numeric types and repeated fields
consistent. For example, the zero-confidence row above still has
`edge_weight == 0`. Adding a local reason for a missing edge weight would
contradict its confidence. Both writers reject that edit.
`write_report_json` checks the payload before opening the destination.

## Full report bundles

When downstream code wants a single nested object rather than several row sets,
use the report helpers or the corresponding result methods:

```python
fit_report = fit.to_report(observations, use_ids=True)
realized_report = realized.to_report(observations, use_ids=True)
solve_report = result.to_report(use_ids=True)
```

The standalone helpers are also exported:

```python
fit_report = separator.build_fit_report(fit, observations, use_ids=True)
solve_report = separator.build_active_set_report(result, use_ids=True)
```

These report bundles stay plain-Python and JSON-native. They are useful when a
downstream package wants a complete diagnostic payload for logging, caching, or
UI work without manually unpacking NumPy-heavy result objects. Every family
retains its existing `kind` and adds the same versioned envelope:

```python
assert fit_report['schema'] == {
    'name': 'pyvoro2.inverse.separator.report',
    'version': 5,
}
assert fit_report['producer'] == {
    'name': 'pyvoro2',
    'version': pv.__version__,
}

source = fit_report['source']
observation_set = fit_report['observation_set']
```

`observation_set` has exactly `fingerprint`, `measurement`, `n_rows`, and
`row_ids`. `source` has exactly `binding`, `fingerprint`, `dimension`,
`n_points`, `points`, `domain`, and `ids`. Resolver-backed reports use
`binding='bound'` and retain exact caller-order points, the exact domain record,
and ID provenance. A report produced by the valid public row-only chain uses:

```python
{
    'binding': 'unbound',
    'fingerprint': None,
    'dimension': 2,
    'n_points': 3,
    'points': None,
    'domain': None,
    'ids': None,
}
```

An unbound null domain is different from a bound source whose domain is
`{'kind': 'none'}`. Bound domains retain exactly one of `none`, `planar_box`,
`planar_rectangular_cell`, `spatial_box`, `spatial_orthorhombic_cell`, and
`spatial_periodic_cell`.

Report sections map to the same scientific layers:

| Report section | Layer |
|---|---|
| fit `weights`, `radii`, `weight_shift` | state |
| fit and active `model`, `model_fingerprint` | resolved terms, observations and sites |
| active `active_mask` | selection of rows for the nested fit |
| fit `connectivity` | identification and graph context for algebraic diagnostics |
| fit `constraints`, `fit_records`, and residual summaries in `summary` | observations |
| fit `objective_breakdown` | objective |
| fit `edge_diagnostics` | algebraic diagnostics |
| fit `summary`, `conflict`, and `warnings` | fixed solver termination |
| realized `records`, `unrealized` | requested-image matching |
| realized `unaccounted_pairs`, `tessellation_diagnostics`, and optional values in `records` | realized geometry |
| active-set `availability`, `fit`, `realized`, `diagnostics`, `summary`, `history`, and `path_summary` | final-layer availability, final inner fit, optional final realization/candidate diagnostics, outer termination, and active-set path |

The exact fit `objective_breakdown` fields are `total`, `mismatch`,
`penalties_total`, `penalty_terms`, `regularization`,
`hard_constraints_satisfied`, `hard_max_violation`, `hard_max_tolerance`,
`hard_by_space` and `hard_worst_row`.
See [reading a hard-constraint result](#reading-a-hard-constraint-result).

To serialize them directly:

```python
text = separator.dumps_report_json(solve_report, sort_keys=True)
separator.write_report_json(solve_report, 'solve_report.json', sort_keys=True)
```

`dumps_report_json(...)` and `write_report_json(...)` reject NaN, infinity,
inconsistent copies and mismatched numerical nulls and reasons. Fit, realized, and active
reports round-trip exactly through JSON, including active no-weights failures.
The active report's `availability` block records `weights`, `realization`,
`records`, and `reason`. When unavailable, all three flags are false, `reason`
is the final fit status, and weights-dependent report sections and summary
values are JSON null. The nested fit still reports its own status and
convergence while the active summary retains the outer stop reason.

### Replay a model on its observations

Keep the original ordered observations together with a trusted source record
from the [two-image fit](#fit-two-images-of-one-pair). All the examples below
share the same points, domain and site IDs. A translation can change the
source while preserving the row IDs.

The code covers squared loss, hard intervals or fixed values and all three
penalties. For hard conditions and soft intervals, `broadcast` restores scalar
parameters even on an empty selection. Boundary penalties have the input forms
their constructors expect. A null reference stays distinct from a
vector of zeros.

```python
import json

def replay_squared(report, observations, *, expected_source):
    sep.dumps_report_json(report)  # validate the v5 structure and repeated fields
    if report["source"] != expected_source:
        raise ValueError("unexpected source")
    data = report["model"]
    ids = None if observations.ids is None else observations.ids.tolist()
    if (observations.n_points != expected_source["n_points"]
            or observations.dim != expected_source["dimension"]
            or ids != data["sites"]["ids"]
            or observations.measurement != data["measurement"]):
        raise ValueError("mismatched sites or measurement")
    if [row["row_id"] for row in observations.to_records()] != data["row_ids"]:
        raise ValueError("mismatched ordered observations")
    if data["mismatch"]["kind"] != "SquaredLoss":
        raise ValueError("expected squared loss")

    def restore_term(term):
        if term is None:
            return None
        parameters = dict(term)
        constructor = {
            "Interval": sep.Interval,
            "FixedValue": sep.FixedValue,
            "SoftIntervalPenalty": sep.SoftIntervalPenalty,
            "ExponentialBoundaryPenalty": sep.ExponentialBoundaryPenalty,
            "ReciprocalBoundaryPenalty": sep.ReciprocalBoundaryPenalty,
        }[parameters.pop("kind")]
        parameters.update(parameters.pop("broadcast", {}))
        return constructor(**parameters)

    reg = data["sites"]["regularization"]
    scalar = reg["scalar_strength"]
    strength = reg["strength"] if scalar is None else scalar
    bound = sep.FitModel(
        sep.SquaredLoss(space=data["mismatch"]["space"]),
        feasible=restore_term(data["feasible"]),
        penalties=tuple(restore_term(term) for term in data["penalties"]),
        regularization=sep.L2Regularization(strength, reg["reference"]),
    ).bind(observations)
    problem = sep.build_power_fit_problem(observations, model=bound)
    weights = report.get("weights")
    if weights is None:
        return problem

    check = sep.build_power_fit_result(
        problem, weights,
        status="trial", converged=False, canonicalize_gauge=False,
        weight_shift=report["weight_shift"],
    ).to_report(observations, use_ids=report["use_ids"])
    for key in ("source", "observation_set", "model", "model_fingerprint",
                "weights", "weight_shift", "radii", "objective_breakdown",
                "fit_records", "edge_diagnostics"):
        if check[key] != report[key]:
            raise ValueError(f"mismatched {key}")
    return problem

saved = json.loads(sep.dumps_report_json(image_report))
restored = replay_squared(saved, image_obs, expected_source=image_source)
points_again = np.array(saved["source"]["points"])
repeat = sep.fit_weights_from_separators(
    points_again, image_obs, model=restored.model, solver="admm", **settings,
)
assert repeat.is_optimal
assert restored.objective_breakdown(repeat.weights) == repeat.objective

replayed = replay_squared(boundary_report, boundary_obs, expected_source=image_source)
assert replayed.objective_breakdown(boundary_fit.weights) == boundary_fit.objective

full = replay_squared(failure_report, image_obs, expected_source=image_source)
selected = image_obs.subset(failure_report["active_mask"])
nested = replay_squared(failure_report["fit"], selected, expected_source=image_source)
assert nested.bounds.row_ids == tuple(failure_report["fit"]["model"]["row_ids"])
```

The trial evaluates saved weights without realigning them or claiming
solver convergence. When a report has no weights of its own, stop after
rebuilding the problem. A penalty can overflow at zero weights even when
the fitted cost is finite. For active fits, the top level describes all
candidates. Check the final weights only against the nested `fit` on the
selected rows, if it has weights. The writers check consistency, but a
coherent alternative dictionary cannot authenticate its own origin.

For a Huber model, restore the mismatch with `HuberLoss(delta)` using
the saved `delta`. Keep the saved `space` on each penalty.
The [reference](../../reference/inverse/separator.md#report-schema-and-source-provenance)
lists the model fields. Save solver options separately if you want to
repeat a particular run. A snapshot identifies the model and observations,
without promising a bitwise replay of a solver trajectory.

## Native Huber fit on sparse outliers

A short robust-fitting example looks like this:

```python
model = separator.FitModel(mismatch=separator.HuberLoss(delta=0.03))
fit = inverse.fit_weights_from_separators(
    points,
    observations,
    model=model,
    solver='admm',
)

print(fit.status, fit.rms_residual)
print(fit.edge_diagnostics.weighted_rmse)
```

This is still the native `pyvoro2` solver path. The robust part comes from the
measurement-space Huber objective, while `edge_diagnostics` lets you inspect
the mathematical difference-space residuals directly.

## Advanced problem export and result packaging

For research workflows or external solvers, `pyvoro2` now exposes the resolved
inverse problem itself:

```python
import numpy as np
from pyvoro2.inverse import separator

points = np.array([[0.0, 0.0], [1.0, 0.0]])
observations = separator.resolve_separator_observations(points, [(0, 1, 0.8)])
model = separator.FitModel(feasible=separator.FixedValue(0.3))
problem = separator.build_power_fit_problem(observations, model=model)

weights = np.zeros(observations.n_points)  # example candidate from a failed solve
result = separator.build_power_fit_result(
    problem,
    weights,
    solver='external',
    status='external_failure',
    converged=False,
    status_detail='candidate iterate only',
)
assert not result.objective.hard_constraints_satisfied
```

This keeps `fit_weights_from_separators(...)` solver-owned while giving downstream
code a public export of the mathematics, prediction formulas, objective
evaluation, and result packaging.

`problem.bounds.measurement_lower` and `measurement_upper` hold the
original restrictions. `difference_lower` and `difference_upper` are
nominal translations of the accepted measurement endpoints. **Enforcing
those translated differences exactly can exclude valid weights.** The
rounded prediction depends on the individual weights. At unit separation
with reciprocal fraction rows fixed at `0.49999999999899286`, equal
weights of `1 + 2**-52` pass while two zeros fail. Both vectors have
zero exact difference. Test your outgoing representative with
`problem.objective_breakdown(weights).hard_constraints_satisfied`.
The conservative bounds in a contradiction witness may differ from
the public differences.

**Migration for external solvers.** The defaults remain `status='optimal'`
and `converged=True`. Set **both** a non-optimal status and `converged=False`
to inspect a failed candidate. Either success claim raises `ValueError` if
the precheck found a contradiction, the outgoing weights violate a hard
row, or a reported soft-objective component or total is non-finite.
`canonicalize_gauge=False` skips the shift and still checks the supplied
weights.

When aligning external weights, `problem.canonicalize_gauge` and the default
result builder retry an overflowing shift or addition using all three terms.
For example, shifting a component from two weights of `-1e308` to a mean of
`1e308` gives two finite weights of `1e308`. If an aligned weight itself
overflows, both entry points raise `ValueError` before prediction, even for
a non-optimal candidate.

Direct evaluation via `problem.evaluate_objective(...)` may still return
positive infinity for hard infeasibility or a genuine extended-real objective.
If the optional direct ADMM warm start fails, the solver initializes from
the reference or zero.

**Known limitation at extremely small separations.** You can supply
separator observations directly without passing the
[generator separation check](../operations.md#coordinate-scale-and-numerical-safety).
With `measurement="fraction"`, the working slope `alpha = 0.5 / distance2`
can overflow even when the squared distance is positive and finite.
For equal finite weights the contrast is exactly zero, so a fractional
midpoint still gives zero squared loss. For unequal weights with positive
confidence, `problem.evaluate_objective(...)`, `problem.objective_breakdown(...)`
and `build_power_fit_result(...)` can still raise `OverflowError`. If this
happens, check `problem.alpha` for infinite entries before judging the candidate.

## Current scope

The current implementation supports both **3D** domains through `pyvoro2` and
**2D planar** domains through `pyvoro2.planar`. The shared solver vocabulary is
intentionally dimension-safe: fitting is phrased in terms of separator
observations and generic boundary measure rather than chemistry-specific or
3D-only semantics.

The v0.7 compatibility package, broad top-level separator exports, and five
historical core aliases are absent in v0.8. See the
[migration guide](../migration-v0.7.md), [architecture](../../development/architecture.md),
and [API lifecycle](../../development/api-lifecycle.md).

The main current restriction is geometric, not algebraic:

- 3D supports `Box`, `OrthorhombicCell`, and triclinic `PeriodicCell`;
- 2D currently supports `Box` and rectangular `RectangularCell`;
- there is **no** planar oblique-periodic `PeriodicCell` yet.

### Current objective-model scope

The built-in objective family remains compact:

- mismatch terms: `SquaredLoss`, `HuberLoss`
- hard feasibility: `Interval`, `FixedValue`
- soft penalties: `SoftIntervalPenalty`, `ExponentialBoundaryPenalty`,
  `ReciprocalBoundaryPenalty`
- regularization: `L2Regularization`

Use squared loss for row parameters, disabled hard rows, site strength
vectors or units different from the source measurement. Huber requires
scalar source-space terms, full hard applicability and scalar L2 strength.
A site reference is always a separate site vector.

Additional mismatch or penalty families should wait until downstream packages
validate a concrete need for them. In particular, pyvoro2 does **not** try to
freeze an open-ended callback API for arbitrary user-defined objectives.

## Worked example notebooks

Four focused notebooks complement the guide:

- [`04_powerfit`](../../notebooks/04_powerfit.md) presents the canonical
  external-ID, weight-first periodic workflow and then introduces advanced
  objective and active-set features.

- [`06_powerfit_reports`](../../notebooks/06_powerfit_reports.md)
  shows how to export low-level fits, realized-pair diagnostics, and
  self-consistent active-set results as rows or JSON-friendly reports.
  It includes v5 model replay, failed refitting and numerical nulls.
- [`07_powerfit_infeasibility`](../../notebooks/07_powerfit_infeasibility.md)
  shows how contradictory hard restrictions are reported through
  `status`, `is_infeasible`, `conflict`, and report bundles.
- [`08_powerfit_active_path`](../../notebooks/08_powerfit_active_path.md)
  shows how to inspect transient active-set path diagnostics separately from
  the final-state report objects.

These examples are aimed at downstream packages that want to keep the solver
API numerical while still producing human-readable logs, cached payloads, or UI
views.
