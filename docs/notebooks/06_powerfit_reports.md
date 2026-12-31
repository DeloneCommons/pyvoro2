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
import pyvoro2.inverse.separator as separator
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
model = separator.FitModel(
    mismatch=separator.SquaredLoss(),
    feasible=separator.Interval(0.0, 1.0),
    penalties=(
        separator.ExponentialBoundaryPenalty(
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
realized = separator.match_realized_pairs(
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
result = separator.solve_self_consistent_power_weights(
    points,
    observations,
    domain=box,
    model=model,
    fit_solver="admm",
    options=separator.ActiveSetOptions(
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

text = separator.dumps_report_json(solve_report, sort_keys=True)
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
payload = json.loads(separator.dumps_report_json(example.to_report(rows)))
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
```python
sites = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
cell = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
obs = separator.resolve_separator_observations(
    sites, [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))],
    domain=cell, measurement="f", confidence=[1., 1.],
)

def image_model(lower, upper):
    return separator.FitModel(
        separator.SquaredLoss(space="p"),
        feasible=separator.Interval(lower, upper, space=["f", "p"]),
    ).bind(obs)

mixed = image_model([.20, 1.05], [.30, 1.20])
images = separator.fit_weights_from_separators(sites, obs, model=mixed, solver="admm")
saved = json.loads(separator.dumps_report_json(images.to_report(obs)))
spec = saved["model"]
assert spec["measurement"] == "fraction"
assert spec["mismatch"]["space"] == "position"
assert images.is_optimal and images.objective.hard_constraints_satisfied
z = images.weights[0] - images.weights[1]
np.testing.assert_allclose([z, images.objective.total], [-12/5, 53/800], atol=1e-8)
print("Fraction targets", spec["target"], "and residuals", images.residuals)
print("Position targets", spec["mismatch"]["target"])
print("Contrast and objective", round(float(z), 6), round(images.objective.total, 6))
print("Hard units", spec["feasible"]["space"])
```
**Output**

```text
Fraction targets [0.25, 0.25] and residuals [-0.05        0.11666667]
Position targets [0.5, 0.75]
Contrast and objective -2.4 0.06625
Hard units ['fraction', 'position']
```
At zero weights the predictions in the two hard units are 0.5 and 1.5.
For the trial below the position gap is about 0.126, slightly larger than
0.125. The fraction gap divided by its own tolerance is larger. The
first fit-local row wins exact ties, even when every gap is zero.
```python
trial_problem = separator.build_power_fit_problem(
    obs, model=image_model([.20, 1.05], [.375, 1.374]),
)
trial = separator.build_power_fit_result(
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
Restore scalar broadcasts even when a selection has no rows. Check both
the site axis and row order against the original observations, then compare
the resolved model and source at common trial weights. The model describes
the mathematical problem. Save method and solver options separately.
```python
def recover_interval(report, observations):
    separator.dumps_report_json(report)
    data = report["model"]
    assert data["mismatch"]["kind"] == "SquaredLoss" and not data["penalties"]
    hard = dict(data["feasible"])
    kind = hard.pop("kind")
    assert kind == "Interval"
    hard.update(hard.pop("broadcast"))
    reg = data["sites"]["regularization"]
    bound = separator.FitModel(
        separator.SquaredLoss(space=data["mismatch"]["space"]),
        feasible=separator.Interval(**hard),
        regularization=separator.L2Regularization(reg["scalar_strength"], reg["reference"]),
    ).bind(observations)
    problem = separator.build_power_fit_problem(observations, model=bound)
    check = separator.build_power_fit_result(
        problem, np.zeros(observations.n_points), status="trial", converged=False,
    ).to_report(observations)
    for field in ("model", "model_fingerprint", "source", "observation_set"):
        assert check[field] == report[field]
    return problem

recovered = recover_interval(saved, obs)
original = separator.build_power_fit_problem(obs, model=mixed)
for weights in [np.zeros(2), images.weights]:
    assert recovered.objective_breakdown(weights) == original.objective_breakdown(weights)
repeat = separator.fit_weights_from_separators(sites, obs, model=recovered.model, solver="admm")
np.testing.assert_allclose(repeat.weights, images.weights)
print(repeat.status, repeat.objective.hard_constraints_satisfied)
```
**Output**

```text
optimal True
```
## 9) Recover both models after a failed final fit

Start with neither row active. Equal weights realize both images. Both
enter on the last allowed update, but the tighter position interval
contradicts the fraction condition. The outer stop and evaluated history
survive. The mandatory refit has its own failure status and witness.
Its absent final weights and geometry have no range reason.
```python
failed = separator.solve_self_consistent_power_weights(
    sites, obs, domain=cell, model=image_model([.20, 1.25], [.30, 1.30]),
    active0=np.zeros(2, dtype=bool), fit_solver="admm", return_history=True,
    options=separator.ActiveSetOptions(max_iter=1, add_after=1, drop_after=1, relax=1.),
)
record = json.loads(separator.dumps_report_json(failed.to_report()))
step, = failed.history
assert (step.n_active_fit, step.n_realized, step.n_active) == (0, 2, 2)
assert step.rms_residual_all == .25 and record["active_mask"] == [True, True]
assert record["fit"]["weights"] is record["realized"] is record["diagnostics"] is None
candidate = recover_interval(record, obs)
selected_obs = obs.subset(record["active_mask"])
selected = recover_interval(record["fit"], selected_obs)
again = separator.fit_weights_from_separators(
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
