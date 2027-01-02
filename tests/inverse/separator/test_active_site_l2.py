"""Selected site strengths, free gauges and mandatory active refits for #242."""

import copy
from dataclasses import replace
from fractions import Fraction as Q
import json
import math
import pickle
import sys
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import _quadratic as quad, active, solver
from pyvoro2.inverse.separator._identity import _row_ids, _vector_id


ETA = 2.**-1074
IDS = [2**53 + k for k in (3, 1, 7, 5)]
BOX = planar.Box(((-2., 7.), (-1., 1.)))


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['ordinary', 'strict'])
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


def _run(data, mask, backend='dense', *, method='admm', steps=1, drop=1, add=1,
         relax=1., **options):
    points, domain, obs, model = data
    defaults = dict(
        fit_admm_rho=4., fit_admm_max_iter=500,
        fit_admm_abs_tol=1.e-10, fit_admm_rel_tol=1.e-10,
        connectivity_check='diagnose', return_history=True, return_cells=True,
        return_boundary_measure=True, return_tessellation_diagnostics=True,
    )
    return sep.solve_self_consistent_power_weights(
        points, obs, domain=domain, model=model, active0=mask, fit_solver=method,
        fit_linear_backend=backend, **(defaults | options),
        options=sep.ActiveSetOptions(max_iter=steps, drop_after=drop, add_after=add,
                                     relax=relax),
    )


def _line(n, rows, strength, reference, confidence=None, **terms):
    points = [(k, 0.) for k in range(n)]
    obs = sep.resolve_separator_observations(
        points, rows, domain=BOX, confidence=confidence,
    )
    model = sep.FitModel(
        regularization=sep.L2Regularization(strength, reference), **terms,
    )
    return points, BOX, obs, model.bind(obs)


def _guide(monkeypatch, *masks):
    """Control only outer planar matching. Always realize the real final cells."""
    realize = active.match_realized_pairs
    radii = []

    def match(*args, **kwargs):
        if kwargs['return_cells']:
            assert len(radii) == len(masks)
            return realize(*args, **kwargs)
        same = np.asarray(masks[len(radii)], dtype=bool)
        radii.append(kwargs['radii'].copy())
        return sep.RealizedPairDiagnostics(
            realized=same, unrealized=tuple(np.flatnonzero(~same).tolist()),
            realized_same_shift=same, realized_other_shift=np.zeros_like(same),
            realized_shifts=tuple(((0, 0),) if v else () for v in same),
            endpoint_i_empty=np.zeros_like(same), endpoint_j_empty=np.zeros_like(same),
            boundary_measure=None, cells=None, tessellation_diagnostics=None,
        )

    monkeypatch.setattr(active, 'match_realized_pairs', match)
    return radii


def _masks(step, fitted, realized, following):
    evidence = step._evidence
    assert evidence.fitted_mask == _vector_id(fitted, dtype=bool)
    assert evidence.realized_mask == _vector_id(realized, dtype=bool)
    assert evidence.next_mask == _vector_id(following, dtype=bool)


def _bridge(hard):
    return _line(
        6, [(0, 1, 1.), (1, 2, 0.), (3, 4, .75)],
        [1.] + [0.]*5, [2., 0., -3., 8., 4., 11.], [1., float(not hard), 1.],
        feasible=sep.FixedValue(0., applicable=[False, True, False]) if hard else None,
    )


@pytest.mark.parametrize('method, hard', [
    ('direct', False), ('admm', False), ('admm', True),
])
@pytest.mark.parametrize('cycle', [False, True])
def test_bridge_addition_or_drop_and_reentry(monkeypatch, backend, method, hard, cycle):
    data = _bridge(hard)
    full, split = [True]*3, [True, False, True]
    if cycle:
        radii = _guide(monkeypatch, split, split, full)
        result = _run(data, full, backend, method=method, steps=4, drop=2)
        assert result.termination == 'cycle_detected' and result.cycle_length == 3
        first, second, third = result.history
        _masks(first, full, split, full)
        _masks(second, full, split, split)
        _masks(third, split, full, full)
        assert [x.fit_active_graph_n_components for x in result.history] == [3, 3, 4]
        assert [x.fit_active_effective_graph_n_components for x in result.history] == (
            [4, 4, 4] if hard else [3, 3, 4]
        )
        # Site 2 has detached. Its standalone reference is -3, but it can
        # keep its last evaluated gauge. Zero is the minimum squared radius.
        assert radii[2][2]**2 == pytest.approx(1., abs=1.e-9)
        assert third.weight_step_norm < 1.e-9
        assert result.diagnostics.toggle_count.tolist() == [0, 2, 0]
    else:
        _guide(monkeypatch, full)
        result = _run(data, split, backend, method=method)
        assert result.termination == 'max_outer_iter'
        first, = result.history
        _masks(first, split, full, full)
        assert first.max_residual_all == 2.5
        assert first._evidence.evaluated_weights == _vector_id(
            [2., 1., -3., 6.25, 5.75, 11.],
        )
    fit = result.fit
    assert fit.is_optimal and fit.solver == method and fit.n_iter >= 1
    assert result.active_mask.all() and result.n_outer_iter == len(result.history)
    assert fit.weights[0] == 2. and fit.objective.hard_constraints_satisfied
    np.testing.assert_array_equal(fit.weights[3:], [6.25, 5.75, 11.])
    np.testing.assert_allclose(fit.weights[:3], [2., 1., 2.], atol=1.e-9, rtol=0.)
    assert _row_ids(fit.model._observations) == _row_ids(data[2])
    if hard:
        y = float(fit.predicted_fraction[1])
        assert abs(y) <= 1.e-12 + 64 * 2.**-52 * abs(y)
    else:
        assert fit.objective.total == 0.
    assert result.realized.cells and result.tessellation_diagnostics is not None


@pytest.mark.parametrize('hard', [False, True])
@pytest.mark.parametrize('joining', [False, True])
@pytest.mark.parametrize('anchored', [False, True])
def test_blocks_move_together_across_a_live_zero_cost_bridge(
    monkeypatch, backend, hard, joining, anchored,
):
    bridge = [False, True, False]
    data = _line(
        5, [(0, 1, .5), (1, 2, .5), (2, 3, .5)], [float(anchored), 0., 0., 0., 1.],
        [5., 5., 1., 1., 5.5], [1., 0., 1.],
        feasible=sep.FixedValue(.5, applicable=bridge) if hard else None,
        penalties=() if hard else (sep.SoftIntervalPenalty(.25, .75, [0., 1., 0.]),),
    )
    _guide(monkeypatch, [True, joining, True])
    result = _run(data, [True, not joining, True], backend)
    assert result.fit.is_optimal and result.fit.objective.penalties_total == 0.
    assert result.fit.objective.hard_constraints_satisfied
    assert not result.connectivity.offsets_identified_in_objective
    # A sole free block starts at its standalone mean 3. With the anchor
    # the whole block follows 5. Neither half may move alone until a split.
    if anchored:
        assert result.fit.weights[0] == 5.
        np.testing.assert_allclose(result.fit.weights[:4], 5., atol=1.e-9, rtol=0.)
    else:
        assert result.fit.objective.total == 0.
        np.testing.assert_array_equal(result.fit.weights[:4], 3.)
    assert result.fit.weights[4] == 5.5
    assert not any('Skipped final' in w for w in result.warnings)
    expected = 2. if joining else 0.
    assert result.history[0].max_residual_all == pytest.approx(expected, abs=1.e-9)


@pytest.mark.parametrize('method', ['direct', 'admm'])
def test_new_free_block_alignment_precedes_relaxation_and_realization(
    monkeypatch, backend, method,
):
    data = _line(3, [(0, 1, .5), (1, 2, .75)], [1., 0., 0.], [1., 0., 0.])
    initial, final = [True, False], [False, True]
    radii = _guide(monkeypatch, final, final, final)
    result = _run(data, initial, backend, method=method, steps=3, relax=.5)
    # Standalone (1/4,-1/4) first moves to the previous mean 1/2.
    # The mandatory refit takes the full step, with no extra history.
    path = np.array([[1., 1., 0.], [1., .875, .125], [1., .8125, .1875]])
    assert result.termination == 'max_outer_iter' and result.fit.is_optimal
    assert result.path_summary.n_iterations == len(result.history) == 3
    for k, step in enumerate(result.history):
        _masks(step, initial if k == 0 else final, final, final)
        w = path[k]
        np.testing.assert_allclose(radii[k]**2, w-min(w), rtol=1.e-15, atol=0.)
        assert step._evidence.evaluated_weights == _vector_id(w)
        residual = [(w[0]-w[1])/2, (w[1]-w[2])/2-.25]
        rms = math.hypot(*residual)/math.sqrt(2)
        assert step.rms_residual_all == pytest.approx(rms)
        assert step.weight_step_norm == pytest.approx(
            math.dist(w, path[k-1]) if k else 0.,
        )
    np.testing.assert_array_equal(result.fit.weights, [1., .75, .25])
    assert result.fit.objective.total == 0. and result.max_residual_all == .125
    xs = [v[0] for c in result.realized.cells if c['id'] == 1 for v in c['vertices']]
    np.testing.assert_allclose([min(xs), max(xs)], [.625, 1.75], atol=1.e-14, rtol=0.)


@pytest.mark.parametrize('method', ['direct', 'admm'])
@pytest.mark.parametrize('pair', [False, True])
def test_new_free_block_keeps_previous_mean_even_with_extreme_reference(
    monkeypatch, backend, method, pair,
):
    disabled = -sys.float_info.max
    if pair:
        rows = [(0, 1, .5), (1, 2, .5)]
        data = _line(3, rows, [ETA, 0., 0.], [1., disabled, disabled])
        _guide(monkeypatch, [False, True])
    else:
        data = _line(3, [(0, 1, .75)], [ETA, 0., 1.], [1., disabled, 1.])
        _guide(monkeypatch, [False])
    result = _run(data, [True, True] if pair else [True], backend, method=method)
    assert result.fit.is_optimal and not result.active_mask[0]
    assert result.fit.solver == (method if pair else 'none')
    np.testing.assert_array_equal(result.fit.weights, [1., 1. if pair else .5, 1.])
    assert result.realized.realized_same_shift.all()
    assert result.max_residual_all == 0.
    xs = [v[0] for c in result.realized.cells if c['id'] == 1 for v in c['vertices']]
    assert min(xs) == pytest.approx(.5 if pair else .75, abs=1.e-14)


def _images(case='bounded', strength=(1/30, 1/10)):
    points = [(.5, 1., 1.), (8.5, 1., 1.)]
    box = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,)*3)
    obs = sep.resolve_separator_observations(
        points, [(IDS[0], IDS[1], .25, (s, 0, 0)) for s in (-2, -1)],
        domain=box, ids=IDS[:2], index_mode='id',
        confidence=[0., 0.] if case == 'cycle' else [1., 1.],
    )
    lo, hi = {
        'bounded': ([.20, 1.05], [.30, 1.20]),
        'conflict': ([.20, 1.25], [.30, 1.30]),
        'cycle': ([1.5, 2.7], [1.625, 3.]),
    }[case]
    model = sep.FitModel(
        sep.SquaredLoss(space='p'), sep.Interval(lo, hi, space=['f', 'p']),
        regularization=sep.L2Regularization(strength, [0., 0.]),
    ).bind(obs)
    return points, box, obs, model


def _check_report(result):
    rows = result.constraints.subset(result.active_mask)
    for use_ids in ([False, True] if rows.ids is not None else [False]):
        report = result.to_report(use_ids=use_ids)
        assert json.loads(sep.dumps_report_json(report)) == report
        assert report['active_mask'] == result.active_mask.tolist()
        assert report['fit'] == result.fit.to_report(rows, use_ids=use_ids)
        sites = report['model']['sites']
        assert sites == report['fit']['model']['sites']
        assert sites['regularization']['scalar_strength'] is None
        assert sites['regularization']['strength'] == (
            result.model.regularization.strength.tolist()
        )


def _unavailable(result, status, *, initial=False):
    state = active._accepted_state_from_result(result)
    assert state.origin.generation == ('outer_failure' if initial else 'final_refit')
    assert result.n_outer_iter == 1 and not result.final_refit_converged
    assert len(result.history) == result.path_summary.n_iterations == int(not initial)
    fit = result.fit
    assert result.final_state_unavailable_reason == fit.status == status
    assert all(v is None for v in (
        fit.weights, fit.radii, fit.weight_shift, fit.residuals, fit.objective,
        fit.predicted, fit.predicted_position, fit.predicted_fraction,
        fit.rms_residual, fit.max_residual, result.realized, result.diagnostics,
        result.to_records(), result.rms_residual_all, result.max_residual_all,
        result.tessellation_diagnostics,
    ))
    _check_report(result)


@pytest.mark.parametrize('cycle', [False, True])
def test_periodic_addition_and_real_cycle_keep_absolute_offsets(backend, cycle):
    data = _images('cycle' if cycle else 'bounded')
    result = _run(data, [cycle]*2, backend, steps=3 if cycle else 1)
    fit = result.fit
    assert fit.is_optimal and fit.solver == 'admm' and result.active_mask.all()
    assert result.model is data[3]
    assert fit.model.regularization is data[3].regularization
    assert result.connectivity.offsets_identified_in_objective
    assert result.realized.cells and result.tessellation_diagnostics is not None
    if cycle:
        assert result.termination == 'cycle_detected' and result.cycle_length == 2
        first, second = result.history
        _masks(first, [True]*2, [False]*2, [False]*2)
        _masks(second, [False]*2, [True]*2, [True]*2)
        assert not first.fit_active_offsets_identified_by_data
        assert second.rms_residual_all == .25
        assert second.weight_step_norm == pytest.approx(math.sqrt(40), abs=1.e-8)
        assert result.diagnostics.toggle_count.tolist() == [2, 2]
        assert result.diagnostics.realized_toggle_count.tolist() == [1, 1]
        assert result.realized.endpoint_j_empty.all()
        assert result.rms_residual_all == first.rms_residual_all
        # The lower bounds require z >= max(8, 7.2). L2 splits z in 3:1.
        ideal, cost = (6., -2.), .8
    else:
        assert result.termination == 'max_outer_iter'
        first, = result.history
        _masks(first, [False]*2, [True]*2, [True]*2)
        assert first.rms_residual_all == .25 and result.realized.realized.all()
        np.testing.assert_allclose(result.realized.boundary_measure, [4., 4.])
        ideal, cost = (-135/83, 45/83), 359/2656
    # Several 1e-10 residuals amplified by inverse slopes up to 8. Use
    # the original per-unit predicates separately, without this allowance.
    np.testing.assert_allclose(fit.weights, ideal, rtol=0., atol=1.e-8)
    assert abs(fit.objective.total-cost) < 1.e-8
    a, b = map(float, fit.weights)
    assert fit.objective.regularization == pytest.approx(a*a/60 + b*b/20, rel=1.e-14)
    hard = data[3].feasible
    for k, row in enumerate(result.to_records(use_ids=True)):
        assert [row['site_i'], row['site_j']] == IDS[:2]
        assert row['row_id'] == _row_ids(data[2])[k] and row['shift'] == (k-2, 0, 0)
        assert row['predicted'] == pytest.approx(.5+(a-b)/(2*(2+k)**2), abs=1.e-15)
        y = row['predicted_fraction' if k == 0 else 'predicted_position']
        lo, hi = hard.lower[k], hard.upper[k]
        tol = 1.e-12 + 64 * 2.**-52 * max(abs(lo), abs(hi), abs(y))
        assert max(lo-y, y-hi, 0.) <= tol
    _check_report(result)


@pytest.mark.parametrize('initial', [False, True])
def test_conflict_checked_only_on_selected_images(backend, initial):
    data = _images('conflict')
    result = _run(data, [initial]*2, backend)
    outer = 'infeasible_active_set' if initial else 'max_outer_iter'
    assert result.termination == outer
    _unavailable(result, 'infeasible_hard_constraints', initial=initial)
    assert result.active_mask.all() and result.fit.n_iter == 0
    assert result.fit.conflicting_constraint_indices == (0, 1)
    assert sum(Q(t.bound_value)*(1 if t.relation == '<=' else -1)
               for t in result.fit.conflict.terms) < 0
    assert _row_ids(result.fit.model._observations) == _row_ids(data[2])


@pytest.mark.parametrize('initial', [False, True])
def test_failed_required_weight_solve_retains_only_completed_work(
    monkeypatch, backend, initial,
):
    solve = quad.QuadraticWeightSystem.solve
    factors = []

    def step(system, target):
        factors.append(system.factor)
        if len(factors) == 2:
            raise quad.QuadraticNumericalError('required weight solve failed')
        return solve(system, target)

    monkeypatch.setattr(quad.QuadraticWeightSystem, 'solve', step)
    result = _run(_images(), [initial]*2, backend)
    assert result.termination == ('numerical_failure' if initial else 'max_outer_iter')
    _unavailable(result, 'numerical_failure', initial=initial)
    assert len(factors) == 2 and factors[0] is factors[1]
    assert result.fit.n_iter == 1 and result.fit.linear_backend == backend
    assert result.fit.status_detail == 'required weight solve failed'
    assert result.fit.model.regularization.strength.tolist() == [1/30, 1/10]


def test_optional_start_failure_and_inspectable_exhaustion(monkeypatch, backend):
    starts = []

    def unavailable(*args, **kwargs):
        starts.append(kwargs['backend'])
        raise np.linalg.LinAlgError('optional start failed')

    monkeypatch.setattr(solver, '_solve_component_direct', unavailable)
    data = _images()
    exhausted = _run(data, [False]*2, backend, fit_admm_max_iter=1)
    assert exhausted.termination == 'max_outer_iter' and exhausted.final_state_available
    assert not exhausted.final_refit_converged and exhausted.fit.status == 'max_iter'
    assert exhausted.fit.n_iter == 1 and np.isfinite(exhausted.fit.objective.total)
    assert exhausted.realized.cells and exhausted.to_records()
    np.testing.assert_array_equal(
        exhausted.fit.residuals, exhausted.diagnostics.residuals,
    )
    _check_report(exhausted)
    complete = _run(data, [False]*2, backend)
    assert starts == [backend, backend] and complete.fit.is_optimal
    np.testing.assert_allclose(
        complete.fit.weights, [-135/83, 45/83], atol=1.e-8, rtol=0.,
    )


def test_dropped_zero_cost_term_restores_pure_final_check(monkeypatch, backend):
    # The first block has a flat penalty. Once it drops the pure minimum is
    # zero, but w1 = 1 - .25 / (binary64 .32) is not dyadic.
    points = [(0., 0.), (1.25, 0.)]
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .75)]*2, domain=BOX, confidence=[1., 0.],
    )
    model = sep.FitModel(
        penalties=[sep.SoftIntervalPenalty(-1., 2., [0., 1.])],
        regularization=sep.L2Regularization([1., 0.], [1., 0.]),
    ).bind(obs)
    ideal = 1 - Q(1, 4)/Q(.32)
    assert Q(float(ideal)) != ideal
    _guide(monkeypatch, [True, False])
    result = _run((points, BOX, obs, model), [True]*2, backend)
    assert result.termination == 'max_outer_iter' and result.fit.n_iter > 0
    assert result.active_mask.tolist() == [True, False]
    assert result.fit.model.penalties[0].strength.tolist() == [0.]
    assert 'certif' in result.fit.status_detail
    _unavailable(result, 'numerical_failure')


@pytest.mark.parametrize('middle, isolate', [(1., ETA), (0., ETA), (1., 0.)])
def test_identification_uses_the_selected_informative_graph(middle, isolate):
    data = _line(
        5, [(0, 1, .5), (1, 2, .5), (2, 3, .5), (1, 2, .5), (3, 4, .5)],
        [1., 0., middle, 0., isolate], None, [1., 0., 1., 1., 1.],
        feasible=sep.FixedValue(.5, applicable=[False, True, False, False, False]),
    )
    mask = [True]*3 + [False]*2
    expected = middle > 0. and isolate > 0.
    result = _run(data, mask, add=2, connectivity_check='warn')
    graph = result.connectivity
    assert result.fit.is_optimal and result.active_mask.tolist() == mask
    assert graph.candidate_offsets_identified_by_data
    assert graph.active_graph.n_components == 2
    assert graph.active_effective_graph.connected_components == ((0, 1), (2, 3), (4,))
    assert not graph.active_offsets_identified_by_data
    assert graph.offsets_identified_in_objective is expected
    assert result.fit.connectivity.offsets_identified_in_objective is expected
    assert result.path_summary.ever_fit_active_offsets_unidentified_by_data
    assert result.path_summary.max_fit_active_effective_graph_components == 3
    assert set(graph.messages) <= set(result.warnings)
    assert any('selected by the objective' in w for w in result.warnings) is expected
    assert 'free' in graph.gauge_policy
    with pytest.raises(sep.ConnectivityDiagnosticsError) as exc:
        _run(data, mask, add=2, connectivity_check='raise')
    assert exc.value.diagnostics == graph
    quiet = _run(data, mask, add=2, connectivity_check='none')
    assert quiet.connectivity is None and quiet.path_summary == result.path_summary


def test_compressed_owner_with_repeats_reversals_and_noncontiguous_sites(backend):
    points = [(2., 0.), (0., 0.), (3., 0.), (1., 0.)]
    a, b, c = (1, 3, .75), (3, 1, .25), (0, 2, .75)
    obs = sep.resolve_separator_observations(
        points, [c, a, b, a, a, b, a, c], ids=IDS, domain=BOX,
    ).subset([False, True]*4)
    reg = sep.L2Regularization([1., 2., 0., 0.], [1.25, 1., .125, .25])
    model = sep.FitModel(
        feasible=sep.FixedValue(0., applicable=[False, True, False, False]),
        penalties=(
            sep.SoftIntervalPenalty(0., 1., [1., 2., 3., 4.]),
            sep.ExponentialBoundaryPenalty(
                [.25, 2., -.25, .25], [1.25, 3., .75, 1.25], .125,
                [1/32, 1., 1/16, 1/8], .125,
            ),
            sep.SoftIntervalPenalty(0., 1., [0., 1., 0., 2.], space='p'),
            sep.ReciprocalBoundaryPenalty(
                0., 1., .125, [0., 1., .125, .25], 1/16, space='p',
            ),
        ),
        regularization=reg,
    ).bind(obs)
    # Row 1 would conflict with the other copies. Its original input
    # index is 3, which also happens to be the last *local* row.
    mask = [True, False, True, True]
    result = _run((points, BOX, obs, model), mask, backend, add=2, drop=2)
    assert result.fit.is_optimal and result.active_mask.tolist() == mask
    local = result.fit.model
    rows = local._observations
    assert rows.input_index.tolist() == [1, 5, 7] and rows.ids.tolist() == IDS
    assert _row_ids(rows) == tuple(_row_ids(obs)[k] for k in [0, 2, 3])
    assert len(set(_row_ids(obs))) == 4
    assert not local.feasible.applicable.any()
    strengths = [p.strength.tolist() for p in local.penalties]
    assert strengths == [[1., 3., 4.], [1/32, 1/16, 1/8], [0., 0., 2.], [0., .125, .25]]
    assert local.penalties[1].lower.tolist() == [.25, -.25, .25]
    assert result.model.regularization is local.regularization is reg
    np.testing.assert_allclose(
        result.fit.weights, [1.25, 1., .75, .5], atol=1.e-9, rtol=0.,
    )
    for record, (i, j, _) in zip(result.to_records(use_ids=True), [a, a, b, c]):
        assert [record['site_i'], record['site_j']] == [IDS[i], IDS[j]]
    _check_report(result)


@pytest.mark.parametrize('failed', [False, True])
@pytest.mark.parametrize('history', [False, True])
def test_equal_outputs_cannot_exchange_site_parameters(failed, history):
    data = _images('conflict' if failed else 'bounded', (1., 1.))
    mask = [False, False]

    def solve(model):
        return _run((*data[:3], model), mask, add=1 if failed else 2,
                    return_history=history)

    result = solve(data[3])
    assert result.fit.status == ('infeasible_hard_constraints' if failed else 'optimal')
    assert result.fit.model._observations.n_constraints == (2 if failed else 0)
    others = [solve(replace(data[3], regularization=reg)) for reg in (
        sep.L2Regularization([1., 0.], [0., 0.]),
        sep.L2Regularization([1., 1.], None),
        sep.L2Regularization(1., [0., 0.]),
    )]
    for other in others:
        assert result.fit.objective == other.fit.objective
        np.testing.assert_array_equal(result.fit.weights, other.fit.weights)
    for restored in (copy.copy(result), copy.deepcopy(result), replace(result),
                     pickle.loads(pickle.dumps(result))):
        assert (restored.history is not None) is history
        assert (restored.to_records() is None) is failed
        for model in (restored.model, restored.fit.model):
            assert model.regularization.strength.tolist() == [1., 1.]
            assert model.regularization.reference.tolist() == [0., 0.]
            reg = model.regularization
            for values in (reg.strength, reg.reference):
                with pytest.raises(ValueError):
                    values.setflags(write=True)
        _check_report(restored)
        for other in others:
            with pytest.raises(ValueError, match='model|accepted path'):
                replace(restored, fit=other.fit)
            if history:
                with pytest.raises(ValueError):
                    replace(restored, history=other.history)


def test_empty_initial_mask_still_checks_full_source_and_method():
    points, domain, obs, model = _images()
    mask = [False]*2
    with pytest.raises(ValueError, match="fit_solver='admm'"):
        _run((points, domain, obs, model), mask, method='direct')
    with pytest.raises(ValueError, match='origin|source'):
        _run((points[::-1], domain, obs, model), mask)
    with pytest.raises(ValueError, match='bind'):
        _run((points, domain, obs, sep.FitModel(
            feasible=model.feasible, regularization=model.regularization,
        )), mask)
    for field in ('strength', 'reference'):
        broken = copy.deepcopy(model)
        bad = np.ma.array([1., 0.], mask=[False, True])
        object.__setattr__(broken.regularization, field, bad)
        with pytest.raises(ValueError, match='masked'):
            _run((points, domain, obs, broken), mask)
    for reg in (sep.L2Regularization([1.]), sep.L2Regularization([0., 0.], [1.])):
        with pytest.raises(ValueError, match='shape'):
            _run((points, domain, obs, sep.FitModel(regularization=reg)), mask)
    with pytest.raises(ValueError, match='masked'):
        _run((points, domain, obs, model), np.ma.array(mask, mask=[True, False]))
    wrong_ids = sep.resolve_separator_observations(
        points, [(0, 1, .25, (s, 0, 0)) for s in (-2, -1)],
        domain=domain, ids=IDS[:2][::-1],
    )
    with pytest.raises(ValueError, match='origin|source'):
        _run((points, domain, wrong_ids, model), mask)


@pytest.mark.parametrize('n', [2, 3])
def test_unsafe_optional_alignment_keeps_the_refit_but_required_mean_cannot(n, backend):
    # The equality from #192 passes in the site-zero gauge. The last bit
    # changes after translation, even with an unchanged exact contrast.
    data = _line(
        n, [(0, 1, .8)], [0., 0.] if n == 2 else [0., 0., 1.],
        [.25, .25] if n == 2 else [1., 1., 0.], feasible=sep.FixedValue([.3]),
    )
    result = _run(
        data, [False], backend, fit_admm_rho=1., fit_admm_max_iter=5,
        fit_admm_abs_tol=1.e-11, fit_admm_rel_tol=1.e-11,
    )
    assert result.termination == 'max_outer_iter' and result.fit.n_iter == 1
    assert result.fit.hard_feasible and result.active_mask.all()
    if n == 2:
        assert result.fit.is_optimal and result.fit.weights[0] == 0.
        assert result.fit.objective.hard_constraints_satisfied
        assert any('alignment' in w and 'hard' in w for w in result.warnings)
        assert result.diagnostics.predicted[0] == result.fit.predicted[0]
        _check_report(result)
    else:
        _unavailable(result, 'numerical_failure')
