"""Model projection and final refits on real periodic power diagrams."""

import copy
from dataclasses import fields, replace
from fractions import Fraction
import json
import math
import pickle
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
import pyvoro2.planar
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import active
from pyvoro2.inverse.separator._identity import _row_ids


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        before = np.geterr()
        yield
        assert np.geterr() == before


@pytest.fixture(params=['dense', 'sparse'])
def backend(request):
    if request.param == 'sparse':
        pytest.importorskip('scipy.sparse.linalg')
    return request.param


def _images(dim=3, *, cycle=False, conflict=False):
    points = np.array([[.5, 1., 1.], [8.5, 1., 1.]])[:, :dim]
    cell = pv.OrthorhombicCell if dim == 3 else pv.planar.RectangularCell
    box = cell(((0., 5.), (0., 2.), (0., 2.))[:dim], periodic=(True,) * dim)
    rows = [(0, 1, .25, (shift, 0, 0)[:dim]) for shift in (-2, -1)]
    obs = sep.resolve_separator_observations(
        points, rows, domain=box, measurement='f', confidence=[0., 0.] if cycle
        else [1., 1.],
    )
    lo, hi = ([.20, 1.25], [.30, 1.30]) if conflict else ([.20, 1.05], [.30, 1.20])
    if cycle:
        lo, hi = [1.5, 2.7], [1.625, 3.]
    model = sep.FitModel(
        sep.SquaredLoss(space='p'), sep.Interval(lo, hi, space=['f', 'p']),
        regularization=sep.L2Regularization(.05, [0., 0.]) if cycle
        else sep.L2Regularization(),
    ).bind(obs)
    return points, box, obs, model


def _run(data, backend='dense', *, start=False, k=1, history=True, **kwargs):
    points, box, obs, model = data
    mask = np.full(obs.n_constraints, start, dtype=bool)
    return sep.solve_self_consistent_power_weights(
        points, obs, domain=box, model=model, active0=mask, fit_solver='admm',
        fit_linear_backend=backend, return_history=history,
        options=sep.ActiveSetOptions(add_after=1, drop_after=1, relax=1., max_iter=k),
        **kwargs,
    )


def _check_fit(data, result, ideal, tolerance):
    points, box, obs, model = data
    fit = result.fit
    assert fit.is_optimal and fit.solver == 'admm'
    z = float(fit.weights[0]) - float(fit.weights[1])
    assert z == pytest.approx(ideal, abs=tolerance, rel=0.)
    # Use the working slopes and the original endpoints, independently of
    # the ADMM error allowance above.
    for lo, y, hi in zip(model.feasible.lower, (.5 + z/8, 1.5 + z/6),
                         model.feasible.upper):
        assert max(lo-y, y-hi, 0.) <= 1.e-12 + 64 * 2.**-52 * max(
            abs(lo), abs(y), abs(hi),
        )
    expected = [.5 + z/8, .5 + z/18]
    np.testing.assert_allclose(result.diagnostics.predicted, expected, atol=1e-15)
    assert result.rms_residual_all == pytest.approx(
        math.hypot(*(x - .25 for x in expected)) / math.sqrt(2),
    )
    realized = sep.match_realized_pairs(
        points, constraints=obs, domain=box, radii=fit.radii,
    )
    np.testing.assert_array_equal(result.realized.realized_same_shift,
                                  realized.realized_same_shift)
    assert _row_ids(fit.model._observations) == _row_ids(obs)
    report = json.loads(sep.dumps_report_json(result.to_report()))
    assert report['model'] == report['fit']['model']
    assert report['model']['mismatch']['space'] == 'position'
    assert report['model']['measurement'] == 'fraction'
    assert report['summary']['rms_residual_all'] == result.rms_residual_all
    assert report['history'][-1]['rms_residual_all'] == .25
    assert [r['realized'] for r in report['diagnostics']] == list(realized.realized)
    assert 'model' not in report['realized']


@pytest.mark.parametrize('dim', [2, 3])
def test_last_step_addition_uses_selected_model_and_fresh_geometry(dim, backend):
    data = _images(dim)
    result = _run(data, backend)
    assert result.termination == 'max_outer_iter' and not result.converged
    assert result.final_refit_converged and result.active_mask.all()
    step, = result.history
    assert (step.n_active_fit, step.n_realized, step.n_active, step.n_added) == (
        0, 2, 2, 2,
    )
    assert step.rms_residual_all == .25 and step.weight_step_norm == 0.
    assert result.rms_residual_all != step.rms_residual_all
    _check_fit(data, result, -12/5, 1.e-10)
    assert result.fit.objective.total == pytest.approx(53/800, abs=1.e-10)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('start', [False, True])
def test_conflict_checked_only_on_selected_rows_and_never_reuses_geometry(
    dim, backend, start,
):
    data = _images(dim, conflict=True)
    result = _run(data, backend, start=start, return_cells=True,
                  return_boundary_measure=True, return_tessellation_diagnostics=True)
    state = active._accepted_state_from_result(result)
    expected = 'infeasible_active_set' if start else 'max_outer_iter'
    assert result.termination == expected
    assert state.origin.generation == ('outer_failure' if start else 'final_refit')
    assert result.n_outer_iter == 1 and not result.final_refit_converged
    assert result.path_summary.n_iterations == len(result.history) == int(not start)
    if not start:
        step, = result.history
        assert (step.n_active_fit, step.n_realized, step.n_added) == (0, 2, 2)
        assert result.marginal_constraints == (0, 1)
    fit = result.fit
    assert result.active_mask.tolist() == [True, True]
    assert fit.status == 'infeasible_hard_constraints' and not fit.hard_feasible
    assert fit.conflicting_constraint_indices == (0, 1)
    assert sum(Fraction(t.bound_value) * (1 if t.relation == '<=' else -1)
               for t in fit.conflict.terms) < 0
    assert _row_ids(fit.model._observations) == _row_ids(data[2])
    np.testing.assert_array_equal(state.origin.candidate_model.feasible.lower,
                                  [.20, 1.25])
    assert not result.final_state_available
    assert result.final_state_unavailable_reason == fit.status
    assert all(value is None for value in (
        fit.weights, fit.radii, fit.weight_shift, fit.objective, fit.residuals,
        fit.predicted, fit.rms_residual, result.realized, result.diagnostics,
        result.rms_residual_all, result.max_residual_all,
        result.tessellation_diagnostics,
    ))
    report = json.loads(sep.dumps_report_json(result.to_report()))
    assert report['summary']['termination'] == expected
    assert len(report['history']) == int(not start)
    assert report['active_mask'] == [True, True]
    nested = report['fit']
    assert report['model'] == nested['model']
    assert nested['model']['feasible']['lower'] == [.20, 1.25]
    assert nested['objective_breakdown'] is nested['weights'] is None
    assert report['diagnostics'] is report['realized'] is None
    assert report['tessellation_diagnostics'] is None
    assert 'unavailable_diagnostics' not in report
    assert 'unavailable_diagnostics' not in nested
    for term in nested['conflict']['terms']:
        k = term['constraint_index']
        assert term['space'] == ('fraction', 'position')[k]
        assert term['row_id'] == _row_ids(data[2])[k]


@pytest.mark.parametrize('dim', [2, 3])
def test_drop_and_reentry_from_the_owner(dim, backend):
    data = _images(dim, cycle=True)
    result = _run(data, backend, start=True, k=3)
    assert result.termination == 'cycle_detected' and result.cycle_length == 2
    assert result.n_outer_iter == 2
    first, second = result.history
    assert (first.n_active_fit, first.n_realized, first.n_active) == (2, 0, 0)
    assert (second.n_active_fit, second.n_realized, second.n_active) == (0, 2, 2)
    assert first.fit_active_graph_n_components == 1
    assert first.fit_active_effective_graph_n_components == 2
    assert second.fit_active_graph_n_components == 2
    assert second.rms_residual_all == .25
    assert result.active_mask.all() and not result.realized.realized.any()
    assert result.realized.endpoint_j_empty.all()
    assert result.diagnostics.toggle_count.tolist() == [2, 2]
    assert result.diagnostics.realized_toggle_count.tolist() == [1, 1]
    assert result.diagnostics.last_realized_iter.tolist() == [2, 2]
    assert result.rms_residual_all == first.rms_residual_all
    # The lower bounds give max(8, 7.2). Allow a default primal residual
    # of order 1e-5 times the inverse slope, independently of acceptance.
    _check_fit(data, result, 8., 1.e-4)
    assert result.fit.objective.mismatch == 0.
    assert result.fit.objective.regularization == pytest.approx(
        sum(float(x)**2 for x in result.fit.weights) / 40,
    )


def test_boundary_terms_return_from_full_owner_after_empty_fit(backend):
    points, box, obs, model = _images(cycle=True)
    owner = replace(
        model, regularization=sep.L2Regularization([1/30, 1/10]),
        penalties=(
            sep.ExponentialBoundaryPenalty([1., 0.], [2., 1.], 1/8, [1/32, 0.], 1/8),
            sep.ReciprocalBoundaryPenalty(
                [0., 2.25], [1., 3.25], .25, [0., 1.], .125, space='p',
            ),
        ),
    )
    result = _run((points, box, obs, owner), backend, start=True, k=3,
                  fit_admm_abs_tol=1.e-10, fit_admm_rel_tol=1.e-10)
    first, empty = result.history
    assert result.termination == 'cycle_detected' and result.cycle_length == 2
    assert (first.n_active_fit, first.n_removed) == (2, 2)
    assert (empty.n_active_fit, empty.n_added) == (0, 2)
    assert empty.rms_residual_all == .25 and result.active_mask.all()
    fit = result.fit
    assert fit.is_optimal and fit.model.regularization is owner.regularization
    assert result.diagnostics.toggle_count.tolist() == [2, 2]
    # z=8 is the hard lower limit. The exponential is centered there,
    # and the second position 17/6 is in the inactive reciprocal region.
    np.testing.assert_allclose(fit.weights, [6., -2.], atol=1.e-8, rtol=0.)
    assert fit.objective.regularization == pytest.approx(.8, abs=1.e-8)
    assert fit.objective.penalties_total == pytest.approx(math.exp(-3)/16, abs=1.e-14)
    assert [p.strength.tolist() for p in fit.model.penalties] == [[1/32, 0.], [0., 1.]]
    report = json.loads(sep.dumps_report_json(result.to_report()))
    assert report['model'] == report['fit']['model']
    assert report['fit'] == fit.to_report(obs)


def test_nonfinite_boundary_on_refit_discards_the_earlier_geometry():
    points, box, obs, model = _images()
    huge = float(np.finfo(float).max)
    owner = replace(model, penalties=(sep.ReciprocalBoundaryPenalty(
        [0., huge/2], [1., huge], .25, [0., 1.], .125, space='p',
    ),))
    result = _run((points, box, obs, owner), return_cells=True,
                  return_boundary_measure=True, return_tessellation_diagnostics=True)
    assert result.termination == 'max_outer_iter'
    step, = result.history
    assert step.n_active_fit == 0 and step.n_realized == step.n_added == 2
    assert result.active_mask.all() and not result.final_state_available
    assert result.final_state_unavailable_reason == 'numerical_failure'
    fit = result.fit
    assert fit.status == 'numerical_failure' and not result.final_refit_converged
    assert _row_ids(fit.model._observations) == _row_ids(obs)
    assert all(value is None for value in (
        fit.weights, fit.radii, fit.weight_shift, fit.predicted, fit.residuals,
        fit.objective, result.realized, result.diagnostics, result.to_records(),
        result.tessellation_diagnostics, result.rms_residual_all,
        result.max_residual_all,
    ))
    report = json.loads(sep.dumps_report_json(result.to_report()))
    assert report['fit'] == fit.to_report(obs)
    assert report['fit']['weights'] is report['fit']['radii'] is None
    assert report['diagnostics'] is report['realized'] is None
    assert report['tessellation_diagnostics'] is None


def _copies(value):
    yield replace(value)
    yield copy.copy(value)
    yield copy.deepcopy(value)
    yield pickle.loads(pickle.dumps(value))
    yield type(value)(**{f.name: pickle.loads(pickle.dumps(getattr(value, f.name)))
                         for f in fields(value)})


@pytest.mark.parametrize('conflict', [False, True])
@pytest.mark.parametrize('history', [False, True])
def test_equal_cost_model_substitution_and_replay(conflict, history):
    data = _images(conflict=conflict)
    points, box, obs, model = data
    a = sep.SoftIntervalPenalty(0., 2., [0., 0.], space='p')
    b = sep.SoftIntervalPenalty(-1., 1., [0., 0.], space='f')

    def run(terms):
        changed = replace(model, penalties=terms)
        return _run((points, box, obs, changed), history=history)

    result, other = run((a, b)), run((b, a))
    assert result.fit.status == other.fit.status
    assert result.fit.objective == other.fit.objective
    np.testing.assert_array_equal(result.fit.weights, other.fit.weights)
    assert (result.history is None) == (not history)
    for restored in _copies(result):
        owner = restored.model
        for saved in (owner, restored.fit.model):
            assert [p.space for p in saved.penalties] == ['position', 'fraction']
            with pytest.raises(ValueError):
                saved.feasible.lower.setflags(write=True)
        report = restored.to_report()
        assert report['fit'] == restored.fit.to_report(obs)
        assert report['model'] == report['fit']['model']
        assert report['active_mask'] == [True, True]
        assert (restored.to_records() is None) is conflict
        assert report['model_fingerprint'] != other.to_report()['model_fingerprint']
        with pytest.raises(ValueError, match='model|accepted path'):
            replace(restored, fit=other.fit)
        with pytest.raises(ValueError):
            replace(restored, fit=other.fit, path_summary=other.path_summary)
        if history:
            with pytest.raises(ValueError):
                replace(restored, history=other.history)


def _partial():
    points, box, _, _ = _images(2)
    a = (0, 1, .25, (-2, 0))
    rows = [a, a, a, (0, 1, .5, (0, 0)), (1, 0, .75, (2, 0)), a,
            (0, 1, .25, (-1, 0))]
    obs = sep.resolve_separator_observations(
        points, rows, domain=box, ids=[55, 11],
    ).subset([False, True, False, True, True, False, True])
    # The unrequested image at local index 1 would force z = -64.
    model = sep.FitModel(
        sep.SquaredLoss(space='p'),
        sep.Interval([.2, 0., 1.4, 1.05], [.3, 0., 1.6, 1.2],
                     space=['f', 'p', 'p', 'p']),
        penalties=(
            sep.SoftIntervalPenalty(
                [0., 1., .6, .2], [.7, 1.25, .75, .8], [.5, 3., .25, 0.],
            ),
            sep.SoftIntervalPenalty(
                [0., .5, 1.3, 1.15], [1., 2., 1.7, 1.25], [0., 0., 1., 4.], space='p',
            ),
        ),
        regularization=sep.L2Regularization(.125, [-.875, 1.125]),
    ).bind(obs)
    return points, box, obs, model


def test_partial_local_axes_with_reversed_duplicate_and_site_reference(backend):
    data = _partial()
    mask = [True, False, True, True]
    result = _run(data, backend, start=mask, history=False)
    assert result.termination == 'self_consistent'
    assert result.history is None and result.active_mask.tolist() == mask
    assert result.fit.is_optimal and result.fit.hard_feasible
    assert result.fit.conflict is None
    local = result.fit.model
    rows = local._observations
    assert rows.input_index.tolist() == [1, 4, 6]
    assert _row_ids(rows) == tuple(_row_ids(data[2])[i] for i in [0, 2, 3])
    assert rows.ids.tolist() == [55, 11]
    assert rows.i.tolist() == [0, 1, 0] and rows.j.tolist() == [1, 0, 1]
    assert rows.shifts.tolist() == [[-2, 0], [2, 0], [-1, 0]]
    assert local.feasible.lower.tolist() == [.2, 1.4, 1.05]
    assert local.penalties[0].strength.tolist() == [.5, .25, 0.]
    assert local.penalties[1].strength.tolist() == [0., 1., 4.]
    assert local.regularization.reference.tolist() == [-.875, 1.125]
    w, v = map(float, result.fit.weights)
    z = w - v
    assert -2.4 < z < -2.1
    assert w + v == pytest.approx(.25)
    objective = result.fit.objective
    # The two orientations give opposite position residuals. The reversed
    # row and the second image incur different penalties in different units.
    assert objective.mismatch == pytest.approx(
        (.5 + z/4)**2 + (.75 + z/6)**2 / 2,
    )
    assert [cost for name, cost in objective.penalty_terms] == pytest.approx(
        [.25 * (-.25-z/8)**2, 4 * (.35+z/6)**2],
    )
    assert objective.regularization == pytest.approx(
        ((w + .875)**2 + (v - 1.125)**2)/16,
    )
    failed = _run(data, backend, start=[False, True, True, True], history=False)
    assert failed.termination == 'infeasible_active_set'
    conflict = failed.fit.conflicting_constraint_indices
    assert 0 in conflict and len(conflict) == 2
    selected = failed.fit.model._observations
    assert selected.input_index.tolist() == [3, 4, 6]
    assert _row_ids(selected)[0] == _row_ids(data[2])[1]
    for outcome in (result, failed):
        for use_ids in (False, True):
            report = outcome.to_report(use_ids=use_ids)
            assert report['history'] is None
            owner, projected = report['model'], report['fit']['model']
            assert owner['sites'] == projected['sites']
            assert owner['sites']['ids'] == [55, 11]
            assert owner['sites']['regularization']['strength'] == [.125, .125]
            indices = np.flatnonzero(report['active_mask'])
            for name in ('row_ids', 'site_i', 'site_j', 'target', 'confidence'):
                assert projected[name] == [owner[name][k] for k in indices]
            for a, b in zip(owner['penalties'], projected['penalties']):
                for name in ('strength', 'lower', 'upper'):
                    assert b[name] == [a[name][k] for k in indices]
            assert json.loads(sep.dumps_report_json(report)) == report


@pytest.mark.parametrize('bridge', [
    sep.SoftIntervalPenalty(0., 2., [0., 3.], space='f'),
    sep.ReciprocalBoundaryPenalty(0., 2., .25, [0., 3.], .125, space='f'),
])
def test_zero_cost_bridge_drops_and_pure_component_is_certified(
    backend, monkeypatch, bridge,
):
    from pyvoro2.inverse.separator import solver

    points = [(0., 0.), (1., 0.), (2., 0.)]
    box = pv.planar.Box(((-2., 5.), (-1., 1.)))
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .5), (0, 2, .5)], domain=box, confidence=[1., 0.],
    )
    model = sep.FitModel(
        sep.SquaredLoss(space='p'),
        penalties=[bridge],
        regularization=sep.L2Regularization(0., [0., 0., .25]),
    ).bind(obs)
    checked = []
    certify = solver._certify_final_quadratic_weights

    def track(problem, weights, components, **kwargs):
        checked.append([c.sites.tolist() for c in components])
        return certify(problem, weights, components, **kwargs)

    monkeypatch.setattr(solver, '_certify_final_quadratic_weights', track)
    result = _run((points, box, obs, model), backend, start=True, k=3)
    assert result.termination == 'self_consistent'
    assert result.active_mask.tolist() == [True, False]
    a, b = result.history
    assert [a.fit_active_graph_n_components, b.fit_active_graph_n_components] == [1, 2]
    assert a.fit_active_effective_graph_n_components == 2
    assert b.fit_active_effective_graph_n_components == 2
    # The first fit joins all three sites. Only the next fit and the refit
    # are pure. The free third site stays aligned to its previous weight.
    assert checked == [[[0, 1]], [[0, 1]]]
    np.testing.assert_array_equal(result.fit.weights, np.zeros(3))
    assert result.fit.model.regularization.reference[2] == .25


@pytest.mark.parametrize('n', [2, 3])
def test_optional_shift_and_mandatory_shift_have_different_failure_modes(n, backend):
    # The same rounded boundary as #192, now with a bound equality vector.
    points = [(0., 0.), (1., 0.), (3., 0.)][:n]
    box = pv.planar.Box(((-2., 5.), (-1., 1.)))
    obs = sep.resolve_separator_observations(points, [(0, 1, .8)], domain=box)
    ref = [.25, .25] if n == 2 else [1., 1., 0.]
    model = sep.FitModel(
        feasible=sep.FixedValue([.3], space=['f']),
        regularization=sep.L2Regularization(0., ref),
    ).bind(obs)
    result = _run((points, box, obs, model), backend, fit_admm_max_iter=5,
                  fit_admm_abs_tol=1.e-11, fit_admm_rel_tol=1.e-11,
                  return_cells=True, return_boundary_measure=True,
                  return_tessellation_diagnostics=True)
    assert result.termination == 'max_outer_iter' and result.history[0].n_added == 1
    assert result.fit.n_iter == 1 and result.fit.model.feasible.value == [.3]
    assert result.fit.hard_feasible and result.fit.conflict is None
    if n == 2:
        assert result.fit.is_optimal and result.fit.objective.hard_constraints_satisfied
        assert any('alignment' in w and 'hard' in w for w in result.warnings)
        assert result.fit.weights[0] == 0.
        assert result.realized.cells and result.tessellation_diagnostics is not None
    else:
        assert result.fit.status == 'numerical_failure'
        assert result.fit.weights is result.realized is result.diagnostics is None
        assert result.tessellation_diagnostics is None
        report = result.to_report()
        assert report['model'] == report['fit']['model']
        assert report['fit']['conflict'] is report['fit']['objective_breakdown'] is None
        assert report['availability']['reason'] == 'numerical_failure'


def test_weighted_budget_exit_remains_inspectable(backend):
    result = _run(_images(), backend, fit_admm_max_iter=1)
    assert result.termination == 'max_outer_iter' and not result.final_refit_converged
    assert result.final_state_available
    assert result.fit.status == 'max_iter' and result.fit.n_iter == 1
    assert np.isfinite(result.fit.weights).all()
    assert result.fit.objective is not None
    assert result.realized is not None and result.diagnostics is not None
    np.testing.assert_array_equal(result.diagnostics.residuals, result.fit.residuals)
    report = result.to_report()
    assert report['availability']['weights']
    assert report['fit']['summary']['status'] == 'max_iter'
    assert not report['fit']['summary']['converged']
    assert report['fit']['objective_breakdown']['hard_worst_row'] is not None


def test_preflight_validates_the_complete_owner_before_any_selection(monkeypatch):
    points, box, obs, model = _images()
    moved = points + [0., .25, 0.]
    other = sep.resolve_separator_observations(
        moved, [(0, 1, .25, (k, 0, 0)) for k in (-2, -1)], domain=box,
    )
    reversed_rows = sep.resolve_separator_observations(
        points, [(0, 1, .25, (k, 0, 0)) for k in (-1, -2)], domain=box,
    )
    penalties = (
        sep.SoftIntervalPenalty(0., 1., [0., 1.]),
        sep.ExponentialBoundaryPenalty(strength=[0., 1.]),
        sep.ReciprocalBoundaryPenalty(strength=[0., 1.], space='p'),
    )

    def unexpected(*args, **kwargs):
        pytest.fail('preflight reached problem assembly, fitting or realization')

    monkeypatch.setattr(active, '_assemble_power_fit_problem', unexpected)
    monkeypatch.setattr(active, '_fit_power_weights_resolved', unexpected)
    monkeypatch.setattr(active, 'match_realized_pairs', unexpected)
    candidates = [sep.FitModel(penalties=[term]).bind(obs) for term in penalties]
    for candidate in (model, *candidates):
        with pytest.raises(ValueError, match="fit_solver='admm'"):
            sep.solve_self_consistent_power_weights(
                points, obs, model=candidate, domain=box, active0=[False, False],
            )
    for p, rows in ((points, reversed_rows), (moved, other)):
        with pytest.raises(ValueError, match='origin'):
            _run((p, box, rows, model))
    with pytest.raises(ValueError, match='bind'):
        _run((points, box, obs, sep.FitModel(feasible=model.feasible)))
    with pytest.raises(ValueError, match='Boolean'):
        sep.solve_self_consistent_power_weights(
            points, obs, domain=box, active0=[0, 0], model=model,
        )
    for candidate in candidates:
        for field, value in (
            ('strength', np.ma.array([1., 0.], mask=[False, True])),
            ('strength', np.array([1., -1.])), ('strength', np.array([1., math.inf])),
            ('lower', np.array([1., 0.])), ('upper', np.array([np.nan, 1.])),
        ):
            changed = copy.deepcopy(candidate)
            object.__setattr__(changed.penalties[0], field, value)
            with pytest.raises(ValueError):
                _run((points, box, obs, changed))


def test_disabled_terms_keep_direct_and_empty_selection_owns_sites(backend):
    points, box, obs, model = _images()
    model = replace(
        model, feasible=replace(model.feasible, applicable=False),
        penalties=(
            sep.SoftIntervalPenalty(0., 1., [0., 0.]),
            sep.ExponentialBoundaryPenalty([0., .5], 2., strength=0., space='p'),
            sep.ReciprocalBoundaryPenalty(strength=[0., -0.]),
        ),
        regularization=sep.L2Regularization(0., [.125, -.125]),
    )
    result = sep.solve_self_consistent_power_weights(
        points, obs, model=model, domain=box, active0=[False, False],
        fit_solver='direct', fit_linear_backend=backend,
        options=sep.ActiveSetOptions(max_iter=1, add_after=2),
    )
    assert not result.active_mask.any() and result.fit.solver == 'none'
    assert result.fit.is_optimal and result.fit.n_iter == 0
    np.testing.assert_array_equal(result.fit.weights, [.125, -.125])
    for restored in _copies(result):
        empty = restored.fit.model
        assert empty._observations.n_constraints == 0
        assert empty.penalties[0].strength.size == empty.feasible.space.size == 0
        assert empty.penalties[1].lower.size == empty.penalties[2].strength.size == 0
        assert empty.penalties[1].strength == 0.
        assert empty.regularization.reference.tolist() == [.125, -.125]
        report = restored.to_report()
        assert report['active_mask'] == [False, False]
        assert report['fit']['model']['row_ids'] == []
        assert report['fit']['model']['sites'] == report['model']['sites']


def test_row_and_site_values_stay_bound_when_counts_match():
    points, box, obs, model = _images()
    refs = np.array([-.125, .375])
    model = replace(
        model, regularization=sep.L2Regularization(.05, refs),
        feasible=replace(model.feasible, applicable=[False, True]),
    )
    refs[:] = -17.
    result = _run((points, box, obs, model), start=True, history=False)
    assert result.fit.is_optimal
    for restored in _copies(result):
        selected = restored.fit.model
        assert selected.regularization.reference.tolist() == [-.125, .375]
        assert selected.feasible.applicable.tolist() == [False, True]
        with pytest.raises(ValueError):
            selected.regularization.reference.setflags(write=True)
    # Bypassing frozen slots must not erase the association, even if the
    # changed endpoint was never applicable and cost and status are identical.
    damaged = copy.deepcopy(result)
    hard = damaged.fit.model.feasible
    object.__setattr__(hard, 'lower', np.array([.15, 1.05]))
    for read in (lambda: replace(damaged), lambda: copy.deepcopy(damaged),
                 lambda: pickle.loads(pickle.dumps(damaged)),
                 lambda: damaged.fit.observation_view(obs), damaged.to_report):
        with pytest.raises(ValueError, match='model'):
            read()
