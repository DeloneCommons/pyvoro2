<!-- This file is generated from the matching notebook. -->
<!-- Regenerate with: python tools/export_notebooks.py -->
[Open the original notebook on GitHub](https://github.com/DeloneCommons/pyvoro2/blob/main/notebooks/06_powerfit_reports.ipynb)
# Separator-fit reports and record exports

This notebook focuses on the plain-record and nested-report helpers
around low-level fits, realized-pair matching, and the self-consistent
active-set solver.
```python
import numpy as np

import pyvoro2 as pv
import pyvoro2.inverse as inverse
from pyvoro2.inverse import separator as sep
```
## 1) Resolve a small candidate set

We use explicit integer ids so that exported rows already carry the labels
that downstream code wants to show.
```python
points = np.array(
    [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ],
    dtype=float,
)
ids = np.array([100, 101, 102], dtype=int)
box = pv.Box(((-1.0, 5.0), (-2.0, 2.0), (-2.0, 2.0)))

observations = inverse.resolve_separator_observations(
    points,
    [(0, 1, 0.35), (1, 2, 0.55), (0, 2, 0.50)],
    measurement="fraction",
    domain=box,
    ids=ids,
)
observations.to_records(use_ids=True)
```
**Output**

```text
({'constraint_index': 0,
  'row_id': 'pyvoro2-separator-row-v1:d3c9bc941c7e7eed4ef2db983167722d42ea64acf690480f13035a09846e9b03:0:ed7855c29e7a07387dbf19bdee042c3ba16a35d6fba4e21ed82be26ff0dbdb45',
  'site_i': 100,
  'site_j': 101,
  'shift': (0, 0, 0),
  'target': 0.35,
  'confidence': 1.0,
  'measurement': 'fraction',
  'distance': 2.0,
  'target_fraction': 0.35,
  'target_position': 0.7,
  'input_index': 0,
  'explicit_shift': False},
 {'constraint_index': 1,
  'row_id': 'pyvoro2-separator-row-v1:d3c9bc941c7e7eed4ef2db983167722d42ea64acf690480f13035a09846e9b03:1:478c660a87df1ff03ec6a62c0817c4b1f4ee4dc23b23d39c545629974e46e61b',
  'site_i': 101,
  'site_j': 102,
  'shift': (0, 0, 0),
  'target': 0.55,
  'confidence': 1.0,
  'measurement': 'fraction',
  'distance': 2.0,
  'target_fraction': 0.55,
  'target_position': 1.1,
  'input_index': 1,
  'explicit_shift': False},
 {'constraint_index': 2,
  'row_id': 'pyvoro2-separator-row-v1:d3c9bc941c7e7eed4ef2db983167722d42ea64acf690480f13035a09846e9b03:2:2b43c457dc9ddf76d533c0ca6eb2a72c73ed1f4ed1b16685198f372e26537a47',
  'site_i': 100,
  'site_j': 102,
  'shift': (0, 0, 0),
  'target': 0.5,
  'confidence': 1.0,
  'measurement': 'fraction',
  'distance': 4.0,
  'target_fraction': 0.5,
  'target_position': 2.0,
  'input_index': 2,
  'explicit_shift': False})
```
## 2) Fit power weights and export low-level reports
```python
model = sep.FitModel(
    mismatch=sep.SquaredLoss(),
    feasible=sep.Interval(0.0, 1.0),
    penalties=(
        sep.ExponentialBoundaryPenalty(
            lower=0.0,
            upper=1.0,
            margin=0.05,
            strength=0.2,
            tau=0.02,
        ),
    ),
)

fit = inverse.fit_weights_from_separators(
    points,
    observations,
    model=model,
    solver="admm",
)

fit_rows = fit.to_records(observations, use_ids=True)
fit_report = fit.to_report(observations, use_ids=True)
fit_report["summary"]

fit_report["weight_shift"]
```
**Output**

```text
0.0
```
## 3) Check realized pairs against the actual power tessellation
```python
realized = sep.match_realized_pairs(
    points,
    domain=box,
    weights=fit.state.mathematical_weights,
    constraints=observations,
    return_boundary_measure=True,
    return_tessellation_diagnostics=True,
)

realized_rows = realized.to_records(observations, use_ids=True)
realized_report = realized.to_report(observations, use_ids=True)
realized_report["summary"]
```
**Output**

```text
{'n_constraints': 3,
 'n_realized': 2,
 'n_same_shift': 2,
 'n_other_shift': 0,
 'n_unrealized': 1,
 'n_unaccounted_pairs': 0}
```
## 4) Run the self-consistent active-set solver
## Final-state vs optimization-path reports

`solve_report["connectivity"]` and `solve_report["realized"]` describe the final returned solution. `solve_report["path_summary"]` and the optional `history` rows capture transient disconnectivity or candidate-absent realized pairs that occurred during the outer iterations.
```python
result = sep.solve_self_consistent_power_weights(
    points,
    observations,
    domain=box,
    model=model,
    fit_solver="admm",
    options=sep.ActiveSetOptions(
        add_after=1,
        drop_after=2,
        relax=0.5,
        max_iter=12,
        cycle_window=6,
    ),
    return_history=True,
    return_boundary_measure=True,
    return_tessellation_diagnostics=True,
)

result_rows = result.to_records(use_ids=True)
solve_report = result.to_report(use_ids=True)
solve_report["summary"]

solve_report["path_summary"]
```
**Output**

```text
{'n_iterations': 12,
 'ever_fit_active_graph_disconnected': False,
 'ever_fit_active_effective_graph_disconnected': False,
 'ever_fit_active_offsets_unidentified_by_data': False,
 'ever_unaccounted_pairs': False,
 'max_fit_active_graph_components': 1,
 'max_fit_active_effective_graph_components': 1,
 'max_n_unaccounted_pairs': 0,
 'first_fit_active_graph_disconnected_iter': None,
 'first_fit_active_effective_graph_disconnected_iter': None,
 'first_unaccounted_pairs_iter': None}
```
## 5) Serialize the report bundle
```python
for report in (fit_report, realized_report, solve_report,
               solve_report["fit"], solve_report["realized"]):
    assert report["schema"] == {"name": "pyvoro2.inverse.separator.report", "version": 5}

text = sep.dumps_report_json(solve_report, sort_keys=True)
text[:200]
```
**Output**

```text
'{\n  "active_mask": [\n    true,\n    true,\n    false\n  ],\n  "availability": {\n    "realization": true,\n    "reason": null,\n    "records": true,\n    "weights": true\n  },\n  "connectivity": {\n    "active_e'
```
The numerical API stays array-oriented, while the report helpers make it
easy to hand plain Python dictionaries or rows to downstream packages.
## 6) Migrate a reader to v5

Keep saved v4 files with their reader. To generate v5, rerun with the
original model and observations. Every nested report uses the same version.
The row IDs still use v1. A fixed report describes its fitted rows, an
active report retains all candidate terms and the final selection, and a
realization has no model.

Development v5 now preserves a scalar or vector of L2 strengths. A reader
written for scalar-only v5 may reject vector input. Older scalar snapshots
and model fingerprints are unchanged. The `strength` array always covers
every point. A required `scalar_strength` of JSON `null` means vector
input, even for equal entries or an empty array. A number, including
`0.0`, specifies a scalar. Independently, a null `reference` means the
caller omitted it. These nulls have no numerical range reason.

A repeated, zero-confidence observation can exceed the range of the
difference-space diagnostic while the two-row mean absolute error stays
finite. The array mask is true for available values. Each report and each
record gives its own paths to numerical nulls. Structural nulls, such as a
missing boundary measure, have no range reason.
```python
import json
import sys

limit = sys.float_info.max
pair = [(0., 0.), (1., 0.)]
rows = inverse.resolve_separator_observations(
    pair, [(0, 1, .5), (0, 1, limit)], confidence=[1., 0.],
)
example = inverse.fit_weights_from_separators(pair, rows, connectivity_check="none")
edge = example.edge_diagnostics
mask = edge.diagnostic_masks["residual"]
payload = json.loads(sep.dumps_report_json(example.to_report(rows)))
second = payload["fit_records"][1]

assert mask.tolist() == [True, False]
assert edge.residual[mask].tolist() == [0.]
assert second["algebraic_residual"] is None
assert second["residual"] == -limit
assert payload["edge_diagnostics"]["mae"] == limit
print(mask.tolist())
print(json.dumps({
    "algebraic_residual": second["algebraic_residual"],
    "reason": second["unavailable_diagnostics"]["/algebraic_residual"],
    "mae": payload["edge_diagnostics"]["mae"],
}, indent=2, allow_nan=False))
```
**Output**

```text
[True, False]
{
  "algebraic_residual": null,
  "reason": "out_of_binary64_range",
  "mae": 1.7976931348623157e+308
}
```
## 7) Fit two images and inspect their units

Shifts of −2 and −1 periods give connectors of lengths two and three.
The source targets are fractions. A single position loss uses targets
0.5 and 0.75. Bind the row parameters explicitly to keep each hard
interval with its own image and unit.

Give the second site three times as much trust in its reference power
weight as the first. The two site vectors follow point order and need
no explicit binding on their own. Each site contributes once, regardless
of the number of images. With `z = w[0] - w[1]`, the ideal hard interval
is `[-12/5, -9/5]`. The minimum site cost at fixed `z` is `z**2 / 80`.

The ordinary fit works with default settings. The explicit `admm_rho`
below controls iterations for this comparison. It leaves the model,
graph edge weights and hard tests unchanged. Check the returned status
and hard predicates separately from the `hard_feasible` precheck.
```python
sites = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
cell = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
obs = sep.resolve_separator_observations(
    sites, [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))],
    domain=cell, measurement="f", confidence=[1., 1.],
)

site_l2 = sep.L2Regularization(strength=[1/30, 1/10], reference=[0., 0.])

def image_model(lower, upper, regularization=site_l2):
    return sep.FitModel(
        sep.SquaredLoss(space="p"),
        feasible=sep.Interval(lower, upper, space=["f", "p"]),
        regularization=regularization,
    ).bind(obs)

mixed = image_model([.20, 1.05], [.30, 1.20])
settings = dict(admm_rho=4., admm_abs_tol=1.e-10, admm_rel_tol=1.e-10,
                admm_max_iter=500)
images = sep.fit_weights_from_separators(
    sites, obs, domain=cell, model=mixed, solver="admm", **settings,
)
assert images.status == "optimal" and images.objective is not None
assert images.objective.hard_constraints_satisfied
saved = json.loads(sep.dumps_report_json(images.to_report(obs)))
spec = saved["model"]
assert spec["measurement"] == "fraction"
assert spec["mismatch"]["space"] == "position"
reg = spec["sites"]["regularization"]
assert reg["scalar_strength"] is None and reg["strength"] == [1/30, 1/10]
a, b = images.weights
z = a - b
np.testing.assert_allclose(
    [a, b, z, images.objective.total],
    [-135/83, 45/83, -180/83, 359/2656], rtol=0., atol=1e-8,
)
print("Fraction targets", spec["target"], "and residuals", images.residuals)
print("Position targets", spec["mismatch"]["target"])
print("Weights", images.weights, "and contrast", round(float(z), 6))
print("Mismatch, L2, total", [round(saved["objective_breakdown"][key], 8)
                              for key in ("mismatch", "regularization", "total")])
print("Hard units", spec["feasible"]["space"])
```
**Output**

```text
Fraction targets [0.25, 0.25] and residuals [-0.02108434  0.12951807]
Position targets [0.5, 0.75]
Weights [-1.62650602  0.54216867] and contrast -2.168675
Mismatch, L2, total [0.07637629, 0.05878937, 0.13516566]
Hard units ['fraction', 'position']
```
At zero weights the predictions in the two hard units are 0.5 and 1.5.
For the trial below the position gap is about 0.126, slightly larger than
0.125. The fraction gap divided by its own tolerance is larger. The
first fit-local row wins exact ties, even when every gap is zero.
```python
trial_problem = sep.build_power_fit_problem(
    obs, model=image_model([.20, 1.05], [.375, 1.374]),
)
trial = sep.build_power_fit_result(
    trial_problem, np.zeros(2), status="trial", converged=False,
)
details = trial.to_report(obs)["objective_breakdown"]
worst = details["hard_worst_row"]
assert details["hard_max_violation"] is None
assert worst["row_id"] == spec["row_ids"][0]
for group in details["hard_by_space"]:
    print(group["space"], round(group["max_violation"], 6), group["satisfied"])
print("Worst row", worst["constraint_index"], worst["space"])
```
**Output**

```text
fraction 0.125 False
position 0.126 False
Worst row 0 fraction
```
## 8) Recover this model and repeat the fit

This example covers squared loss with one interval and no penalties.
Restore scalar broadcasts even when a selection has no rows. Use
`is None` for the L2 marker so that a scalar zero stays scalar. Recover
the exact source, ordered rows and model. When weights exist, evaluate
them as an external trial with the saved radius shift and no realignment.
A zero trial for a weightless record checks only the model and identities.

Save method and solver settings separately to repeat a particular solve.
A dictionary can demonstrate internal consistency. It cannot authenticate
a different, internally coherent model.
```python
def recover_interval(report, observations):
    sep.dumps_report_json(report)
    data = report["model"]
    assert data["mismatch"]["kind"] == "SquaredLoss" and not data["penalties"]
    hard = dict(data["feasible"])
    kind = hard.pop("kind")
    assert kind == "Interval"
    hard.update(hard.pop("broadcast"))
    reg = data["sites"]["regularization"]
    scalar = reg["scalar_strength"]
    strength = reg["strength"] if scalar is None else scalar
    bound = sep.FitModel(
        sep.SquaredLoss(space=data["mismatch"]["space"]),
        feasible=sep.Interval(**hard),
        regularization=sep.L2Regularization(strength, reg["reference"]),
    ).bind(observations)
    problem = sep.build_power_fit_problem(observations, model=bound)
    weights = report.get("weights")
    check = sep.build_power_fit_result(
        problem, np.zeros(observations.n_points) if weights is None else weights,
        status="trial", converged=False, canonicalize_gauge=False,
        weight_shift=report.get("weight_shift"),
    ).to_report(observations, use_ids=report["use_ids"])
    fields = ["model", "model_fingerprint", "source", "observation_set"]
    if weights is not None:
        fields += ["weights", "radii", "objective_breakdown", "fit_records",
                   "edge_diagnostics"]
    for field in fields:
        assert check[field] == report[field]
    return problem

recovered = recover_interval(saved, obs)
original = sep.build_power_fit_problem(obs, model=mixed)
for weights in [np.zeros(2), images.weights]:
    assert recovered.objective_breakdown(weights) == original.objective_breakdown(weights)
repeat = sep.fit_weights_from_separators(
    sites, obs, domain=cell, model=recovered.model, solver="admm", **settings,
)
assert repeat.is_optimal and repeat.objective.hard_constraints_satisfied
np.testing.assert_allclose(repeat.weights, images.weights)
print(repeat.status, repeat.objective.hard_constraints_satisfied)
```
**Output**

```text
optimal True
```
A scalar zero and a vector of zeros give the same objective here. The
model fingerprints differ. Both reports retain the original v1 source,
observation and row identities.
```python
def zero_trial(strength):
    model = image_model([.20, 1.05], [.30, 1.20], sep.L2Regularization(strength))
    problem = sep.build_power_fit_problem(obs, model=model)
    trial = sep.build_power_fit_result(
        problem, images.weights, status="trial", converged=False,
        canonicalize_gauge=False,
    )
    report = json.loads(sep.dumps_report_json(trial.to_report(obs)))
    recover_interval(report, obs)
    return report

scalar, vector = zero_trial(0.), zero_trial([0., 0.])
assert scalar["objective_breakdown"] == vector["objective_breakdown"]
assert scalar["model_fingerprint"] != vector["model_fingerprint"]
for key in ("source", "observation_set"):
    assert scalar[key] == vector[key] == saved[key]
for report in (scalar, vector):
    print(json.dumps(report["model"]["sites"]["regularization"]))
```
**Output**

```text
{"kind": "L2Regularization", "scalar_strength": 0.0, "strength": [0.0, 0.0], "reference": null}
{"kind": "L2Regularization", "scalar_strength": null, "strength": [0.0, 0.0], "reference": null}
```
## 9) Recover both models after a failed final fit

Start with neither row active. Equal weights realize both images. Both
enter on the last allowed update, but the tighter position interval
contradicts the fraction condition. The outer stop and evaluated history
survive. The mandatory refit has its own failure status and witness.
Its absent final weights and geometry have no range reason.

The two site parameters stay in complete point order in both models.
Use `fit_admm_rho` for the active solver and inspect `failed.fit`
separately from the outer termination.
```python
failed = sep.solve_self_consistent_power_weights(
    sites, obs, domain=cell, model=image_model([.20, 1.25], [.30, 1.30]),
    active0=np.zeros(2, dtype=bool), fit_solver="admm", return_history=True,
    fit_admm_rho=4., fit_admm_abs_tol=1.e-10, fit_admm_rel_tol=1.e-10,
    fit_admm_max_iter=500,
    options=sep.ActiveSetOptions(max_iter=1, add_after=1, drop_after=1, relax=1.),
)
record = json.loads(sep.dumps_report_json(failed.to_report()))
step, = failed.history
assert (step.n_active_fit, step.n_realized, step.n_active) == (0, 2, 2)
assert step.rms_residual_all == .25 and record["active_mask"] == [True, True]
assert record["fit"]["weights"] is record["realized"] is record["diagnostics"] is None
assert record["model"]["sites"] == record["fit"]["model"]["sites"] == spec["sites"]
assert failed.termination == "max_outer_iter"
assert failed.fit.status == "infeasible_hard_constraints"
candidate = recover_interval(record, obs)
selected_obs = obs.subset(record["active_mask"])
selected = recover_interval(record["fit"], selected_obs)
again = sep.fit_weights_from_separators(
    sites, selected_obs, model=selected.model, solver="admm",
)
assert again.conflict == failed.fit.conflict and again.conflict is not None
print(failed.termination, again.status)
print(sorted((term["constraint_index"], term["space"])
             for term in record["fit"]["conflict"]["terms"]))
```
**Output**

```text
max_outer_iter infeasible_hard_constraints
[(0, 'fraction'), (1, 'position')]
```
