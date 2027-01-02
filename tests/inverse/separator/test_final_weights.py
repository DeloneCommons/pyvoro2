"""Final separator checks after gauge changes and component assembly."""

from fractions import Fraction
import json
import math
import sys

import numpy as np
import pytest

from pyvoro2 import Box as Box3D
from pyvoro2.inverse import separator as sep
from pyvoro2.planar import Box as Box2D


POINTS = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
ROW = [(0, 1, 0.8)]
BOX = Box2D(((-2.0, 5.0), (-1.0, 1.0)))
ATOL = 1e-12
RTOL = 64 * 2.0**-52
HUBER_M, HUBER_H = .5 + 2.**-23, 2.**-33
TIGHT = dict(admm_abs_tol=1.e-8, admm_rel_tol=1.e-8, admm_max_iter=5)


@pytest.fixture(params=['dense', 'sparse'])
def backend(request):
    if request.param == 'sparse':
        pytest.importorskip('scipy.sparse.linalg')
    return request.param


def _fixed_model(reference=None):
    return sep.FitModel(
        feasible=sep.FixedValue(0.3),
        regularization=sep.L2Regularization(0.0, reference),
    )


def _unit_prediction(weights):
    """Exact dyadic diagnostic, separate from the public binary64 predicate."""
    left, right = (Fraction(float(x)) for x in weights[:2])
    return (1 + left - right) / 2


def _passes_fixed(predictions):
    return all(
        np.isfinite(y) and abs(y - 0.3) <= ATOL + RTOL * max(abs(y), 0.3)
        for y in predictions
    )


def _projected_second_weight():
    # The first projection reaches the upper endpoint y = .3 + atol + rtol*y.
    upper = (Fraction(0.3) + Fraction(ATOL)) / (1 - Fraction(RTOL))
    return 1 - 2 * float(upper)  # w1 for w0 = 0


def _assert_late_failure(fit, obs, backend, *, method='admm', steps=1):
    assert fit.status == 'numerical_failure' and not fit.converged
    assert (fit.solver, fit.linear_backend, fit.n_iter) == (method, backend, steps)
    assert fit.hard_feasible and fit.conflict is None
    assert fit.weights is fit.radii is fit.weight_shift is fit.objective is None
    assert fit.predicted is fit.predicted_fraction is fit.predicted_position is None
    assert fit.residuals is fit.rms_residual is fit.max_residual is None
    assert fit.edge_diagnostics.z_fit is fit.edge_diagnostics.residual is None
    assert any('connected components' in warning for warning in fit.warnings)
    report = fit.to_report(obs)
    assert report['schema']['version'] == 5
    assert report['summary']['n_iter'] == steps
    assert report['constraints'] == json.loads(json.dumps(obs.to_records()))
    assert report['warnings'] == list(fit.warnings)
    assert report['objective_breakdown'] is report['conflict'] is None
    for row in report['fit_records']:
        assert row['predicted'] is row['residual'] is None
    assert json.loads(sep.dumps_report_json(report)) == report


def _fit_pair(backend, target, *, mean=1.e308, distance=1., **terms):
    points = [(0., 0.), (distance, 0.), (2 * distance, 0.)]
    obs = sep.resolve_separator_observations(points, [(0, 1, target)])
    model = sep.FitModel(
        regularization=sep.L2Regularization(0., [mean, mean, 0.]), **terms,
    )
    with np.errstate(all='raise'):
        settings = np.geterr()
        fit = sep.fit_weights_from_separators(
            points, obs, model=model, solver='admm', linear_backend=backend,
        )
        assert np.geterr() == settings
    return fit, obs


@pytest.mark.parametrize('terms', [
    dict(mismatch=sep.HuberLoss(1.)),
    dict(feasible=sep.Interval(0., 1.)),
    dict(penalties=(sep.SoftIntervalPenalty(0., 1., 1.),)),
], ids=['huber', 'bounds', 'penalty'])
def test_required_mean_must_preserve_admm_success(backend, terms):
    # The unshifted optimum has w0 - w1 = 1/2. Rounding both entries to
    # 1e308 loses 1/4 in prediction, well beyond 1e-6 + 1e-5 * .75.
    failed, obs = _fit_pair(backend, .75, **terms)
    _assert_late_failure(failed, obs, backend)

    fit, obs = _fit_pair(backend, .5, **terms)
    assert fit.status == 'optimal' and fit.converged and fit.n_iter == 1
    np.testing.assert_array_equal(fit.weights, [1.e308, 1.e308, 0.])
    assert fit.predicted[0] == .5 and fit.residuals[0] == fit.objective.total == 0.
    assert np.isfinite(fit.radii).all()
    json.dumps(fit.to_report(obs), allow_nan=False)


def test_required_mean_cannot_lose_zero_huber_optimum_within_tolerance(backend):
    # The primal test alone accepts the lost 2**-30, but its Huber cost
    # is 2**-61 instead of the exact zero at [0, -2**-29].
    fit, obs = _fit_pair(backend, .5 + 2.**-30, mismatch=sep.HuberLoss(1.))
    _assert_late_failure(fit, obs, backend)


def _huber_case(
    d=2.**-16, reference=(-.5, -.5, 0.), *, edges=((0, 1),),
    m=HUBER_M, h=HUBER_H, c=1., delta=1., domain=None, **terms,
):
    points = [(k * d, 0.) for k in range(len(reference))]
    rows = [(i, j, t) for i, j in edges for t in (m - h, m + h)]
    obs = sep.resolve_separator_observations(
        points, rows, measurement='f', confidence=[c] * len(rows), domain=domain,
    )
    model = sep.FitModel(
        mismatch=sep.HuberLoss(delta),
        regularization=sep.L2Regularization(0., reference), **terms,
    )
    return points, obs, model


def _solve_huber(backend, case, **options):
    points, obs, model = case
    with np.errstate(all='raise'):
        settings = np.geterr()
        fit = sep.fit_weights_from_separators(
            points, obs, model=model, solver='admm', linear_backend=backend, **options,
        )
        assert np.geterr() == settings
    return fit


@pytest.mark.parametrize('d, a', [(2.**-16, -.5), (2.**496, -2.**1023)])
@pytest.mark.parametrize('c', [1., 2.**46])
@pytest.mark.parametrize('options', [{}, TIGHT], ids=['default', 'tight'])
def test_huber_tie_preserves_stored_difference_and_terminal_primal(
    backend, monkeypatch, d, a, c, options,
):
    from pyvoro2.inverse.separator import solver

    # Observe the actual auxiliary state without changing the solve or the prox.
    prox = solver._prox_measurement_objective
    updates = []

    def observe(*args, **kwargs):
        y = prox(*args, **kwargs)
        updates.append(y.copy())
        return y

    monkeypatch.setattr(solver, '_prox_measurement_objective', observe)
    m, h = HUBER_M, HUBER_H
    case = _huber_case(d, [a, a, 0.], c=c)
    _, obs, model = case
    problem = sep.build_power_fit_problem(obs, model=model)
    alt = [math.nextafter(a, 0.), a, 0.]
    trial = sep.build_power_fit_result(
        problem, alt, status='trial', converged=False, canonicalize_gauge=True,
    )
    assert trial.weights.tolist() == alt and trial.objective.total == c * h**2

    fit = _solve_huber(backend, case, connectivity_check='none', **options)
    assert fit.is_optimal and fit.converged and fit.n_iter == len(updates) == 1
    assert fit.weights.tolist() == alt and np.isfinite(fit.radii).all()
    left, right = map(Fraction, fit.weights[:2].tolist())
    gap = 2 * Fraction(d)**2 * (Fraction(m) - Fraction(1, 2))
    assert left - right == gap
    assert (left + right) / 2 == Fraction(a) + gap / 2
    assert float((left + right) / 2) == a
    p = Fraction(1, 2) + (left - right) / (2 * Fraction(d)**2)
    assert p == m and fit.predicted.tolist() == [m, m]
    assert fit.residuals.tolist() == [h, -h]
    assert fit.objective.mismatch == fit.objective.total == c * h**2
    assert fit.objective.penalties_total == fit.objective.regularization == 0.
    y = updates[-1].tolist()
    residual = [float(p - Fraction(v)) for v in y]
    limit = math.sqrt(2) * options.get('admm_abs_tol', 1.e-6)
    limit += options.get('admm_rel_tol', 1.e-5) * max(math.hypot(m, m), math.hypot(*y))
    assert math.hypot(*residual) <= limit
    report = fit.to_report(obs)
    assert report['weights'] == alt and report['radii'] == fit.radii.tolist()
    assert report['objective_breakdown']['total'] == c * h**2
    assert [r['residual'] for r in report['fit_records']] == [h, -h]
    assert json.loads(sep.dumps_report_json(report)) == report


@pytest.mark.parametrize('swap', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('delta, factor', [(1., 1.), (HUBER_H / 2, .75)])
def test_huber_tie_under_relabeling_and_reversal(backend, swap, reverse, delta, factor):
    m, h = HUBER_M, HUBER_H
    points, _, model = _huber_case(delta=delta)
    i, j = 0, 1
    if swap:
        points[0], points[1] = points[1], points[0]
        i, j = j, i
    rows = [(i, j, t) for t in (m - h, m + h)]
    if reverse:
        rows = [(j, i, 1 - t) for i, j, t in rows]
    fit = _solve_huber(backend, (points, rows, model))
    assert fit.is_optimal and fit.objective.total == factor * h**2
    assert fit.predicted.tolist() == [1 - m if reverse else m] * 2
    assert Fraction(float(fit.weights[i])) - Fraction(float(fit.weights[j])) == 2.**-54


@pytest.mark.parametrize('second', [(2, 3), (2, 1), (1, 2)])
def test_huber_tie_on_two_edges(backend, second):
    reference = [-.5] * 3 + [-.5 if second == (2, 3) else 0.]
    case = _huber_case(
        reference=reference, edges=((0, 1), second),
        penalties=(sep.SoftIntervalPenalty(0., 1., 0.),),
    )
    fit = _solve_huber(backend, case)
    assert fit.is_optimal and fit.n_iter == 1
    assert np.isfinite(fit.radii).all()
    if second == (1, 2):
        # Two pivots need not recover a chain. Allow a better placement.
        w = list(map(Fraction, fit.weights.tolist()))
        errors = [(w[k] - w[k + 1]) * 2**31 - Fraction(1, 2**23) for k in (0, 1)]
        cost = sum(e**2 + Fraction(HUBER_H)**2 for e in errors)
        assert fit.objective.total == cost <= 2 * (2.**-46 + HUBER_H**2)
    else:
        assert fit.objective.total == 2 * HUBER_H**2
        assert fit.predicted.tolist() == [HUBER_M] * 4


@pytest.mark.parametrize('h, recover', [(2.**-10, False), (2.**-11, True)])
def test_huber_tie_requires_material_loss_growth(backend, h, recover):
    a, m, c = -2.**21, .5 + 2.**-33, 2.**-18
    case = _huber_case(1., [a, a, 0.], m=m, h=h, c=c)
    fit = _solve_huber(backend, case, connectivity_check='none')

    # The ordinary shift moves the prediction from m to .5. At h = 2**-10
    # the increase is 64 eps times the smaller cost, below the threshold
    # computed from the larger cost. Halving h makes the increase material.
    best = c * h**2
    ordinary = best + c * (m - .5)**2
    assert (ordinary - best > 2.**-46 * ordinary) == recover
    assert fit.is_optimal
    assert fit.weights.tolist() == [math.nextafter(a, 0.) if recover else a, a, 0.]
    assert fit.objective.total == (best if recover else ordinary)


def test_huber_tie_stable_translation_can_miss_required_mean():
    from pyvoro2.inverse.separator import solver

    # Both pivots give [1, -1]. A shift of 2**-60 rounds away at both
    # entries, so repeated alignment is stable even with the wrong mean.
    goal = 2.**-60
    shifted = np.array([1., -1.])
    assert np.array_equal(shifted + goal, shifted)
    assert np.mean(shifted) != goal

    # Isolate mean admission with a synthetic cost and a passing primal check.
    def recover(mean):
        return solver._recover_huber_shift(
            np.full(2, mean), np.array([0., -2.]), 1., mean,
            lambda w: 1. + (w[0] - w[1] - 2.)**2, lambda _: None,
        )

    accepted = recover(0.)
    assert accepted is not None and np.array_equal(accepted.weights, shifted)
    assert recover(goal) is None


def test_huber_tie_requires_equal_positive_costs(backend, monkeypatch):
    from pyvoro2.inverse.separator import solver

    # Inject a terminal prediction m - 2**-58. The relative cost increase
    # is 2**-50 (four eps), too small for retention but not a tie.
    monkeypatch.setattr(
        solver.QuadraticWeightSystem, 'solve',
        lambda *_: np.array([0., -2.**-54 + 2.**-89]),
    )
    fit = _solve_huber(backend, _huber_case(), admm_max_iter=1)
    assert fit.is_optimal and fit.predicted.tolist() == [.5, .5]


def test_huber_tie_requires_exact_stored_differences(backend, monkeypatch):
    from pyvoro2.inverse.separator import solver

    # Inject a warm start whose rounded difference matches the alternative.
    x, y = 2.**-110, -2.**-54
    assert x - y == 2.**-54 < Fraction(x) - Fraction(y)
    monkeypatch.setattr(
        solver, '_admm_warm_start_weights', lambda *args, **kw: np.array([x, y]),
    )
    case = _huber_case()
    failed = _solve_huber(backend, case, **TIGHT)
    _assert_late_failure(failed, case[1], backend)
    assert 'primal' in failed.status_detail


def test_huber_tie_excludes_positive_loss_rounded_to_zero(backend):
    # The exact minimum c*h**2 is positive but both contributions
    # underflow. The ordinary shift makes the computed cost positive.
    c = 2.**-1022
    case = _huber_case(c=c)
    _, obs, model = case
    problem = sep.build_power_fit_problem(obs, model=model)
    assert Fraction(c) * Fraction(HUBER_H)**2 > 0
    assert problem.evaluate_objective([0., -2.**-54, 0.]) == 0.
    failed = _solve_huber(backend, case)
    _assert_late_failure(failed, obs, backend)
    assert 'retained Huber objective' in failed.status_detail


def test_huber_tie_without_an_admissible_alternative(backend):
    case = _huber_case(1., [1.e308, 1.e308, 0.])
    fit = _solve_huber(backend, case)
    assert fit.is_optimal and fit.weights.tolist() == [1.e308, 1.e308, 0.]
    assert fit.objective.total == 2.**-46 + HUBER_H**2
    failed = _solve_huber(backend, case, **TIGHT)
    _assert_late_failure(failed, case[1], backend)
    assert 'primal' in failed.status_detail


@pytest.mark.parametrize('probe', [True, False], ids=['ordinary', 'pivot'])
def test_huber_tie_optional_arithmetic_failure_keeps_ordinary_decision(
    monkeypatch, probe,
):
    from pyvoro2.inverse.separator import solver

    # Inject a failure only in the cost of the indicated aligned vector.
    objective = solver._mismatch_component_objective

    def unavailable(*args):
        x, y = args[4]
        if y == -.5 and bool(x == y) == probe:
            raise FloatingPointError('unavailable optional cost')
        return objective(*args)

    monkeypatch.setattr(solver, '_mismatch_component_objective', unavailable)
    case = _huber_case()
    fit = _solve_huber('dense', case)
    assert fit.is_optimal and fit.predicted.tolist() == [.5, .5]
    failed = _solve_huber('dense', case, **TIGHT)
    _assert_late_failure(failed, case[1], 'dense')
    assert 'primal' in failed.status_detail


def test_huber_tie_does_not_replace_an_exhausted_iterate(backend):
    fit = _solve_huber(
        backend, _huber_case(), admm_max_iter=1,
        admm_abs_tol=1.e-13, admm_rel_tol=1.e-13,
    )
    assert fit.status == 'max_iter' and not fit.converged and fit.n_iter == 1
    assert fit.weights.tolist() == [-.5, -.5, 0.]
    assert sum('max_iter' in w for w in fit.warnings) == 1


@pytest.mark.parametrize('tol', [1.e-10, 2.e-8])
def test_huber_tie_must_pass_primal_against_final_auxiliary(backend, monkeypatch, tol):
    from pyvoro2.inverse.separator import solver

    # Inject only the single weight update. Both costs are on the flat
    # minimum between linear branches. The real prox keeps y within 2**-47
    # of m - 2**-26, too far from the stored prediction m at the tighter stop.
    monkeypatch.setattr(
        solver.QuadraticWeightSystem, 'solve', lambda *_: np.array([0., -3 * 2.**-25]),
    )
    m, a = .5 + 2.**-24, -2.**30
    case = _huber_case(1., [a, a, 0.], m=m, h=2.**-25, c=2.**-40, delta=2.**-27)
    fit = _solve_huber(
        backend, case, admm_rho=2.**-20, admm_abs_tol=tol, admm_rel_tol=tol,
        admm_max_iter=1,
    )
    if tol == 1.e-10:
        _assert_late_failure(fit, case[1], backend)
        assert 'primal' in fit.status_detail
    else:
        assert fit.is_optimal and fit.n_iter == 1 and fit.predicted.tolist() == [m, m]


@pytest.mark.parametrize('blocks', [1, 2])
@pytest.mark.parametrize('options', [{}, TIGHT], ids=['default', 'tight'])
def test_huber_tie_radius_failure_rolls_back_only_to_admissible_weights(
    backend, monkeypatch, blocks, options,
):
    from pyvoro2.inverse.separator import solver

    # Only the first replacement would make a squared radius negative.
    a = 2.**15
    reference = [a, a, a] if blocks == 1 else [a, a, 4 * a, a, 4 * a]
    edges = [(0, 1), (2, 4)][:blocks]
    case = _huber_case(2.**-8, reference, edges=edges, m=1 - HUBER_M)
    _, obs, _ = case
    solve, build = solver.QuadraticWeightSystem.solve, solver._build_power_fit_result
    steps = 0
    proposals = []

    def count(*args, **kw):
        nonlocal steps
        steps += 1
        return solve(*args, **kw)

    def record(problem, weights, **kw):
        proposals.append(weights.copy())
        return build(problem, weights, **kw)

    monkeypatch.setattr(solver.QuadraticWeightSystem, 'solve', count)
    monkeypatch.setattr(solver, '_build_power_fit_result', record)
    fit = _solve_huber(backend, case, weight_shift=-a, **options)
    assert steps == blocks and fit.n_iter == 1
    assert proposals
    assert all(proposals[0][i] == math.nextafter(reference[i], 0.) for i, _ in edges)
    if options:
        assert len(proposals) == 1
        _assert_late_failure(fit, obs, backend)
        assert 'primal' in fit.status_detail
    else:
        assert len(proposals) == 2 and proposals[1].tolist() == reference
        assert fit.is_optimal and fit.weights.tolist() == reference
        assert fit.weight_shift == -a and fit.radii[0] == 0.
        assert fit.predicted.tolist() == [.5] * (2 * blocks)
        assert fit.objective.total == blocks * (2.**-46 + HUBER_H**2)
        assert fit.edge_diagnostics.z_fit.tolist() == [0.] * (2 * blocks)
        report = fit.to_report(obs)
        assert report['weights'] == reference
        assert json.loads(sep.dumps_report_json(report)) == report


def test_huber_tie_does_not_hide_unrelated_builder_errors(monkeypatch):
    from pyvoro2.inverse.separator import solver

    build = solver._build_power_fit_result

    def fail_replacement(problem, weights, **kw):
        if weights[0] != weights[1]:
            raise ValueError('unrelated builder error')
        return build(problem, weights, **kw)

    monkeypatch.setattr(solver, '_build_power_fit_result', fail_replacement)
    with pytest.raises(ValueError, match='unrelated builder error'):
        _solve_huber('dense', _huber_case())


@pytest.mark.parametrize('selected, shift', [
    (True, None), (False, None), (False, -2.**15),
])
def test_huber_tie_in_active_selection_and_final_refit(backend, selected, shift):
    d, a = 2.**-8, 2.**15
    domain = Box2D(((-d, 3 * d), (-d, d)))
    points, obs, model = _huber_case(d, [a] * 3, m=1 - HUBER_M, domain=domain)
    result = sep.solve_self_consistent_power_weights(
        points, obs, domain=domain, model=model, active0=[selected] * 2,
        options=sep.ActiveSetOptions(max_iter=1), fit_solver='admm',
        fit_linear_backend=backend, fit_admm_abs_tol=1.e-8, fit_admm_rel_tol=1.e-8,
        fit_admm_max_iter=5, return_history=True, weight_shift=shift,
    )
    assert result.termination == ('self_consistent' if selected else 'max_outer_iter')
    assert result.active_mask.tolist() == [True, True]
    assert result.history[0].n_added == (0 if selected else 2)
    if selected:
        assert result.history[0].rms_residual_all == HUBER_H
    if shift is None:
        assert result.fit.is_optimal and result.fit.objective.total == HUBER_H**2
        assert result.rms_residual_all == result.max_residual_all == HUBER_H
        assert result.diagnostics.predicted.tolist() == [1 - HUBER_M] * 2
    else:
        assert result.fit.status == 'numerical_failure'
        assert result.fit.weights is result.realized is result.diagnostics is None
        assert result.rms_residual_all is result.max_residual_all is None
    assert result.to_report()['availability']['weights'] is (shift is None)


@pytest.mark.parametrize('d, mean, target, other, terms', [
    (2.**-26, -1., .75, math.nextafter(-1., 0.), dict(mismatch=sep.HuberLoss(1.))),
    (2.**485, 2.**1023, 0., 2.**1023 - 2.**970, dict(mismatch=sep.HuberLoss(1.))),
    (2.**485, 2.**1023, 0., 2.**1023 - 2.**970, dict(feasible=sep.Interval(0., 1.))),
])
def test_required_mean_can_have_another_exact_representative(
    backend, d, mean, target, other, terms,
):
    def check_pair(x, y):
        x, y = Fraction(x), Fraction(y)
        assert float((x + y) / 2) == mean
        assert Fraction(1, 2) + (x - y) / (2 * Fraction(d)**2) == target

    check_pair(other, mean)
    fit, obs = _fit_pair(backend, target, mean=mean, distance=d, **terms)
    if fit.status == 'numerical_failure':
        _assert_late_failure(fit, obs, backend)
    else:
        assert fit.status == 'optimal' and fit.converged and fit.n_iter == 1
        check_pair(*map(float, fit.weights[:2]))
        assert fit.predicted[0] == target
        assert fit.residuals[0] == fit.objective.total == 0.


def test_required_mean_uses_full_affine_primal_residual(backend):
    mean = .125 + 2.**-55
    model = sep.FitModel(
        feasible=sep.Interval(0., 1.e308),
        regularization=sep.L2Regularization(0., [mean, mean, 0.]),
    )
    obs = sep.resolve_separator_observations(POINTS, [(0, 1, .75)])
    fit = sep.fit_weights_from_separators(
        POINTS, obs, model=model, solver='admm', linear_backend=backend,
    )
    # The public prediction rounds to the auxiliary value. The complete
    # affine residual survives and matters only at tighter tolerances.
    assert fit.is_optimal and fit.predicted[0] == .75
    assert _unit_prediction(fit.weights) - Fraction(3, 4) == -(2.**-55)
    tight = sep.fit_weights_from_separators(
        POINTS, obs, model=model, solver='admm', linear_backend=backend,
        admm_abs_tol=1.e-20, admm_rel_tol=1.e-20,
    )
    _assert_late_failure(tight, obs, backend)
    assert sum('precheck incomplete' in w for w in tight.warnings) == 1


@pytest.mark.parametrize('target', [.5 - 2.**-30, .5 + 2.**-30])
def test_required_mean_uses_larger_of_outgoing_and_auxiliary_norms(backend, target):
    # The outgoing prediction rounds to .5 and the auxiliary equals target.
    # Meet the exact threshold, then reduce it by 2**-60.
    mean = 2.**26
    model = sep.FitModel(
        feasible=sep.Interval(0., 1.),
        regularization=sep.L2Regularization(0., [mean, mean, 0.]),
    )
    obs = sep.resolve_separator_observations(POINTS, [(0, 1, target)])
    delta = abs(.5 - target)
    atol = delta * (1 - max(.5, target))

    def solve(tol):
        return sep.fit_weights_from_separators(
            POINTS, obs, model=model, solver='admm', linear_backend=backend,
            admm_abs_tol=tol, admm_rel_tol=delta,
        )

    fit = solve(atol)
    assert fit.is_optimal and fit.predicted[0] == .5
    _assert_late_failure(solve(atol - delta**2), obs, backend)


@pytest.mark.parametrize('targets, mean, expected', [
    ([.75], 1., .75),
    ([.75], 1.e308, None),
    # The objective increases by only 16 eps relative to the retained value.
    ([.625, .875], math.nextafter(2.**26, 0.), .75 + 2.**-27),
    ([.625, .875], 1.e308, None),
])
def test_required_mean_checks_retained_huber_candidate_on_its_own(
    backend, monkeypatch, targets, mean, expected,
):
    from pyvoro2.inverse.separator import solver

    # The warm start predicts .75. Force one worse update predicting .5.
    # With c/rho = 2**-20, the real prox leaves y within 4e-7 of .5 and
    # both stopping tests pass. That y cannot test the retained warm start.
    monkeypatch.setattr(solver.QuadraticWeightSystem, 'solve', lambda *_: np.zeros(2))
    c = 2.**-40
    obs = sep.resolve_separator_observations(
        POINTS, [(0, 1, t) for t in targets], confidence=[c] * len(targets),
    )
    model = sep.FitModel(
        mismatch=sep.HuberLoss(1.),
        regularization=sep.L2Regularization(0., [mean, mean, 0.]),
    )
    fit = sep.fit_weights_from_separators(
        POINTS, obs, model=model, solver='admm', linear_backend=backend,
        admm_rho=2.**-20, admm_max_iter=1,
    )
    if expected is None:
        _assert_late_failure(fit, obs, backend)
    else:
        assert fit.is_optimal and fit.n_iter == 1
        assert _unit_prediction(fit.weights) == expected
        assert fit.objective.total == c * sum((t - expected)**2 for t in targets) / 2


def test_required_mean_keeps_usable_exhausted_iterate(backend):
    model = sep.FitModel(
        feasible=sep.Interval(0., 1.),
        regularization=sep.L2Regularization(0., [1.e308, 1.e308, 0.]),
    )
    fit = sep.fit_weights_from_separators(
        POINTS, [(0, 1, .5), (0, 1, .75)], model=model, solver='admm',
        linear_backend=backend, admm_max_iter=3,
    )
    assert fit.status == 'max_iter' and not fit.converged and fit.n_iter == 3
    np.testing.assert_array_equal(fit.weights, [1.e308, 1.e308, 0.])
    assert np.isfinite(fit.radii).all() and fit.objective.total == .03125


def test_late_gauge_failure_keeps_earlier_component_exhaustion(backend):
    # Two components exhaust their budgets. The last converges in one
    # step but loses its contrast in the required gauge.
    points = [(i, 0.) for i in range(6)]
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .25), (0, 1, .75), (2, 3, .25), (2, 3, .75), (4, 5, .75)],
    )
    model = sep.FitModel(
        feasible=sep.Interval(0., 1.),
        regularization=sep.L2Regularization(0., [0.] * 4 + [1.e308, 1.e308]),
    )
    fit = sep.fit_weights_from_separators(
        points, obs, model=model, solver='admm', linear_backend=backend,
        admm_max_iter=7,
    )
    _assert_late_failure(fit, obs, backend, steps=7)
    assert sum('max_iter' in warning for warning in fit.warnings) == 1


@pytest.mark.parametrize('edges, targets, budget, expected', [
    ((0,), (.5, 1.), 3, 1),     # The first exhausted component fails its shift.
    ((0, 2), (.5, 1.), 3, 1),   # An earlier component already warned.
    ((0,), (.75,), 1, 0),       # Converged on the last allowed iteration.
])
def test_exhaustion_warning_when_own_gauge_shift_fails(
    backend, edges, targets, budget, expected,
):
    # The last pair needs a contrast large enough to overflow at float_max.
    reference = np.zeros(3 if len(edges) == 1 else 4)
    last = edges[-1]
    reference[last:last + 2] = sys.float_info.max
    points = [(i * 2.**490, 0.) for i in range(len(reference))]
    rows = [(i, i + 1, t) for i in edges for t in targets]
    obs = sep.resolve_separator_observations(points, rows)
    model = sep.FitModel(regularization=sep.L2Regularization(0., reference))
    fit = sep.fit_weights_from_separators(
        points, obs, model=model, solver='admm', linear_backend=backend,
        admm_max_iter=budget,
    )
    _assert_late_failure(fit, obs, backend, steps=budget)
    assert 'component gauge' in fit.status_detail
    assert sum('max_iter' in w for w in fit.warnings) == expected


@pytest.mark.parametrize('method', ['direct', 'admm'])
@pytest.mark.parametrize('a', [1.e307, 1.e308, -1.e308])
def test_finite_reference_mean_through_solve_and_result(backend, method, a):
    points = [(0., 0.), (1., 0.), (2., 0.)]
    obs = sep.resolve_separator_observations(points, [(0, 1, .5)])
    reference = [a, a, 0.]
    model = sep.FitModel(regularization=sep.L2Regularization(0., reference))
    with np.errstate(all='raise'):
        settings = np.geterr()
        fit = sep.fit_weights_from_separators(
            points, obs, model=model, solver=method, linear_backend=backend,
            connectivity_check='none',
        )
        assert fit.status == 'optimal' and fit.converged
        assert (fit.solver, fit.linear_backend, fit.n_iter) == (method, backend, 1)
        problem = sep.build_power_fit_problem(obs, model=model)
        np.testing.assert_array_equal(problem.canonicalize_gauge([0.] * 3), reference)
        external = sep.build_power_fit_result(problem, reference)
        assert np.geterr() == settings
    for result in (fit, external):
        np.testing.assert_array_equal(result.weights, reference)
        np.testing.assert_array_equal(result.predicted, [.5])
        np.testing.assert_array_equal(result.residuals, [0.])
        assert result.objective.total == 0.
        assert np.all(np.isfinite(result.radii))
        assert not result.warnings


@pytest.mark.parametrize('a', [1.e308, -1.e308])
@pytest.mark.parametrize('isolated', [False, True])
def test_external_gauge_recovers_finite_weights_across_overflow(a, isolated):
    obs = sep.resolve_separator_observations(POINTS, [(0, 1, .5)])
    reference = np.array([0., 0., a] if isolated else [a, a, 0.])
    weights = -reference
    expected = reference.copy()
    model = sep.FitModel(regularization=sep.L2Regularization(0., reference))
    problem = sep.build_power_fit_problem(obs, model=model)
    with np.errstate(all='raise'):
        settings = np.geterr()
        aligned = problem.canonicalize_gauge(weights)
        fit = sep.build_power_fit_result(problem, weights)
        raw = sep.build_power_fit_result(problem, weights, canonicalize_gauge=False)
        assert np.geterr() == settings
    np.testing.assert_array_equal(reference, expected)
    np.testing.assert_array_equal(weights, -expected)
    np.testing.assert_array_equal(raw.weights, -expected)
    np.testing.assert_array_equal(aligned, expected)
    np.testing.assert_array_equal(fit.weights, expected)
    assert fit.predicted[0] == .5 and fit.residuals[0] == fit.objective.total == 0.
    assert np.all(np.isfinite(fit.radii))
    report = fit.to_report(obs)
    assert report['schema']['version'] == 5
    json.dumps(report, allow_nan=False)


def test_external_gauge_retries_overflowing_shift_or_addition_with_contrast():
    obs = sep.resolve_separator_observations(POINTS, [(0, 1, .5)])
    a = 2.**1022
    u = math.ulp(a)
    for target, pair in (
        # The shift itself overflows. Both final weights are distinct.
        (2 * a, [-2 * a - 2 * u, -2 * a + 2 * u]),
        # The shift rounds to 3*a. Only the first addition overflows.
        (3 * a, [a - u, -a + 2 * u]),
    ):
        reference = [target, target, 0.]
        model = sep.FitModel(regularization=sep.L2Regularization(0., reference))
        problem = sep.build_power_fit_problem(obs, model=model)
        shift = Fraction(target) - sum(map(Fraction, pair)) / 2
        expected = [float(Fraction(x) + shift) for x in pair]
        with np.errstate(all='raise'):
            aligned = problem.canonicalize_gauge([*pair, 0.])
        np.testing.assert_array_equal(aligned, [*expected, 0.])


def test_external_gauge_keeps_ordinary_two_step_rounding():
    obs = sep.resolve_separator_observations(POINTS, [(0, 1, .5)])
    model = sep.FitModel(regularization=sep.L2Regularization(0., [.1, .1, 0.]))
    problem = sep.build_power_fit_problem(obs, model=model)
    shift = .1 - 1.5
    expected = [1. + shift, 2. + shift, 0.]
    assert expected != [-.4, .6, 0.]
    np.testing.assert_array_equal(problem.canonicalize_gauge([1., 2., 0.]), expected)


@pytest.mark.parametrize('a', [1.e308, -1.e308])
def test_external_gauge_rejects_unrepresentable_final_weight(a):
    obs = sep.resolve_separator_observations(POINTS, [(0, 1, .5)])
    model = sep.FitModel(regularization=sep.L2Regularization(0., [a, a, 0.]))
    problem = sep.build_power_fit_problem(obs, model=model)
    weights = np.array([a, -a, 0.])
    with np.errstate(all='raise'):
        settings = np.geterr()
        with pytest.raises(ValueError, match='component gauge'):
            problem.canonicalize_gauge(weights)
        with pytest.raises(ValueError, match='component gauge'):
            sep.build_power_fit_result(problem, weights)
        assert np.geterr() == settings
    np.testing.assert_array_equal(weights, [a, -a, 0.])


@pytest.mark.parametrize('method, bounds', [
    ('direct', None), ('admm', None), ('admm', sep.Interval(0., 1.e308)),
])
def test_default_radius_overflow_keeps_completed_solve(backend, method, bounds):
    obs = sep.resolve_separator_observations(POINTS, [(0, 1, .5)])

    def solve(last):
        model = sep.FitModel(
            feasible=bounds,
            regularization=sep.L2Regularization(0., [1.e308, 1.e308, last]),
        )
        return sep.fit_weights_from_separators(
            POINTS, obs, model=model, solver=method, linear_backend=backend,
        )

    with np.errstate(all='raise'):
        settings = np.geterr()
        # Shifting by -min(w) gives 1.7e308 here and overflows at 2e308.
        fit = solve(-7.e307)
        assert fit.is_optimal and fit.converged and fit.n_iter == 1
        np.testing.assert_array_equal(fit.weights, [1.e308, 1.e308, -7.e307])
        assert fit.weight_shift == 7.e307
        np.testing.assert_array_equal(fit.radii, [math.sqrt(1.7e308)] * 2 + [0.])
        assert fit.predicted[0] == .5 and fit.residuals[0] == fit.objective.total == 0.
        failed = solve(-1.e308)
        _assert_late_failure(failed, obs, backend, method=method)
        assert 'weight shift produced non-finite values' in failed.status_detail
        assert failed.warnings[:-1] == fit.warnings
        assert sum('precheck incomplete' in w for w in failed.warnings) == bool(bounds)
        assert np.geterr() == settings


@pytest.mark.parametrize('slow', [0, 2])
def test_default_radius_overflow_keeps_longest_component_run(backend, slow):
    points = [(i, 0.) for i in range(4)]
    rows = [(slow, slow + 1, .25), (slow, slow + 1, .75), (2 - slow, 3 - slow, .5)]
    obs = sep.resolve_separator_observations(points, rows)

    def solve(last):
        model = sep.FitModel(
            regularization=sep.L2Regularization(0., [1.e308, 1.e308, last, last]),
        )
        with np.errstate(all='raise'):
            return sep.fit_weights_from_separators(
                points, obs, model=model, solver='admm', linear_backend=backend,
                admm_max_iter=7,
            )

    # The conflicting soft targets use seven updates, the other edge one.
    fit = solve(-7.e307)
    assert fit.status == 'max_iter' and not fit.converged and fit.n_iter == 7
    assert np.isfinite(fit.radii).all()
    failed = solve(-1.e308)
    _assert_late_failure(failed, obs, backend, steps=7)
    assert failed.warnings[:-1] == fit.warnings


@pytest.mark.parametrize('method', ['direct', 'admm'])
def test_explicit_radius_controls_still_raise_after_solve(backend, method):
    model = sep.FitModel(
        regularization=sep.L2Regularization(0., [1.e308, 1.e308, -1.e308]),
    )
    for options, reason in [
        (dict(weight_shift=0.), 'negative values'),
        (dict(weight_shift=1.e308), 'non-finite values'),
        (dict(r_min=1.), 'non-finite values'),
        (dict(r_min=1.e308), 'r_min squared must be finite'),
    ]:
        with pytest.raises(ValueError, match=reason):
            sep.fit_weights_from_separators(
                POINTS, [(0, 1, .5)], model=model, solver=method,
                linear_backend=backend, **options,
            )


def test_default_radius_overflow_still_raises_without_a_completed_solve():
    weights = [1.e308, 1.e308, -1.e308]
    model = sep.FitModel(regularization=sep.L2Regularization(0., weights))
    obs = sep.resolve_separator_observations(POINTS, [(0, 1, .5)], confidence=[0.])
    problem = sep.build_power_fit_problem(obs, model=model)
    with pytest.raises(ValueError, match='non-finite values'):
        sep.weights_to_radii(weights)
    with pytest.raises(ValueError, match='non-finite values'):
        sep.build_power_fit_result(problem, weights)
    with pytest.raises(ValueError, match='non-finite values'):
        sep.fit_weights_from_separators(POINTS, obs, model=model)


def test_unrelated_result_error_propagates_after_solve(monkeypatch):
    from pyvoro2.inverse.separator import solver

    def fail(*args, **kwargs):
        raise ValueError('unrelated result error')

    monkeypatch.setattr(solver, '_build_power_fit_result', fail)
    with pytest.raises(ValueError, match='unrelated result error'):
        sep.fit_weights_from_separators(POINTS, [(0, 1, .5)])


def test_component_mean_at_rounded_sum_limit_and_after_cancellation():
    # max/3 rounds up. Its triple overflows even in a compensated sum.
    third = sys.float_info.max / 3
    obs = sep.resolve_separator_observations(
        [(i, 0.) for i in range(4)], [(0, 1, .5), (1, 2, .5)],
    )
    for values in ([third] * 3, [1.e308, 1.e308, -1.e308]):
        exact = sum(map(Fraction, values)) / 3
        model = sep.FitModel(regularization=sep.L2Regularization(0., [*values, 0.]))
        problem = sep.build_power_fit_problem(obs, model=model)
        with np.errstate(all='raise'):
            aligned = problem.canonicalize_gauge(np.zeros(4))
        np.testing.assert_array_equal(aligned, [float(exact)] * 3 + [0.])


@pytest.mark.parametrize('method', ['direct', 'admm'])
@pytest.mark.parametrize('a, target, steps', [
    (1.e308, 1., 1), (sys.float_info.max, 2.**1021, 5),
    (sys.float_info.max, -(2.**1021), 5),
])
def test_finite_mean_cannot_certify_unsupported_weights(
    backend, method, a, target, steps,
):
    # On a unit edge w0 - w1 must be 2*target - 1. In the first gauge
    # both weights round to the same float. At the range limit one overflows.
    model = sep.FitModel(regularization=sep.L2Regularization(0., [a, a, 0.]))
    with np.errstate(all='raise'):
        settings = np.geterr()
        fit = sep.fit_weights_from_separators(
            [(0., 0.), (1., 0.), (2., 0.)], [(0, 1, target)], model=model,
            solver=method, linear_backend=backend, connectivity_check='none',
            admm_max_iter=5,
        )
        assert np.geterr() == settings
    assert fit.status == 'numerical_failure' and not fit.converged
    assert (fit.solver, fit.linear_backend) == (method, backend)
    assert fit.n_iter == (steps if method == 'admm' else 0)
    assert fit.weights is fit.radii is fit.objective is None


@pytest.mark.parametrize('slow, expected', [(0, [7, 1]), (2, [1, 7])])
def test_nonfinite_last_shift_retains_longest_completed_admm_run(
    backend, monkeypatch, slow, expected,
):
    from pyvoro2.inverse.separator import solver

    # Conflicting soft targets use the full budget. The other edge fits
    # immediately. Count real weight updates independently of the result.
    solve = solver.QuadraticWeightSystem.solve
    shift = solver._shift_to_required_mean
    completed = []
    steps = 0

    def counted(*args, **kwargs):
        nonlocal steps
        w = solve(*args, **kwargs)
        steps += 1
        return w

    def fail_second_shift(*args, **kwargs):
        nonlocal steps
        w = shift(*args, **kwargs)
        completed.append(steps)
        steps = 0
        if len(completed) == 2:
            w[0] = np.inf
        return w

    monkeypatch.setattr(solver.QuadraticWeightSystem, 'solve', counted)
    monkeypatch.setattr(solver, '_shift_to_required_mean', fail_second_shift)
    points = [(i, 0.) for i in range(4)]
    rows = [(slow, slow + 1, .25), (slow, slow + 1, .75), (2 - slow, 3 - slow, .5)]
    obs = sep.resolve_separator_observations(points, rows)
    fit = sep.fit_weights_from_separators(
        points, obs, solver='admm', linear_backend=backend, admm_max_iter=7,
        connectivity_check='none',
    )
    assert completed == expected
    assert fit.status == 'numerical_failure' and not fit.converged
    assert 'non-finite' in fit.status_detail
    assert fit.weights is fit.radii is fit.objective is None
    assert fit.n_iter == fit.to_report(obs)['summary']['n_iter'] == max(completed)


def test_gauge_overflow_during_final_quadratic_check_keeps_completed_solve(monkeypatch):
    from pyvoro2.inverse.separator import solver

    monkeypatch.setattr(
        solver, '_solve_component_direct',
        lambda *args, **kw: np.array([1.e308, -1.e308]),
    )
    model = sep.FitModel(regularization=sep.L2Regularization(0., [1.e308, 1.e308, 0.]))
    fit = sep.fit_weights_from_separators(POINTS, ROW, model=model, solver='direct')
    assert (fit.status, fit.solver, fit.n_iter) == ('numerical_failure', 'direct', 1)
    assert 'component gauge' in fit.status_detail
    assert fit.weights is fit.radii is fit.objective is None


def test_nonfinite_direct_component_does_not_count_as_completed(monkeypatch):
    from pyvoro2.inverse.separator import solver

    monkeypatch.setattr(
        solver, '_solve_component_direct', lambda *args, **kw: np.array([0., np.inf]),
    )
    fit = sep.fit_weights_from_separators(POINTS[:2], ROW, solver='direct')
    assert (fit.status, fit.solver, fit.n_iter) == ('numerical_failure', 'direct', 0)
    assert fit.weights is fit.radii is fit.objective is None


@pytest.mark.parametrize('confidence', [0.0, 1.0])
@pytest.mark.parametrize('mean', [0.125, 1.0, 2.0**20])
def test_final_component_mean_must_preserve_hard_rows(backend, confidence, mean):
    observations = sep.resolve_separator_observations(
        POINTS, ROW, confidence=[confidence],
    )
    model = _fixed_model([mean, mean, 0.0])
    problem = sep.build_power_fit_problem(observations, model=model)
    candidate = np.array([0.0, _projected_second_weight(), 0.0])
    candidate[:2] += mean - candidate[1] / 2
    prediction = problem.predict_measurement(candidate)
    exact = _unit_prediction(candidate)
    expected = mean == 0.125
    assert _passes_fixed(prediction) is expected
    assert problem.objective_breakdown(candidate).hard_constraints_satisfied is expected
    assert Fraction(float(prediction[0])) - exact == (
        Fraction(1, 2**54) if mean == 1 else 0
    )
    tolerance = Fraction(ATOL) + Fraction(RTOL) * exact
    assert (abs(exact - Fraction(0.3)) <= tolerance) is expected

    fit = sep.fit_weights_from_separators(
        POINTS, observations, model=model, solver='admm', linear_backend=backend,
        admm_abs_tol=1e-11, admm_rel_tol=1e-11,
    )
    assert (fit.solver, fit.linear_backend, fit.n_iter) == ('admm', backend, 1)
    assert fit.hard_feasible and fit.conflict is None
    assert fit.converged is expected
    if expected:
        assert fit.status == 'optimal'
        np.testing.assert_array_equal(fit.weights, candidate)
        np.testing.assert_array_equal(fit.predicted, prediction)
        assert _passes_fixed(fit.predicted)
        assert np.isfinite(fit.objective.total)
        return

    assert fit.status == 'numerical_failure'
    assert 'hard measurement bounds' in fit.status_detail
    assert any('unconstrained points' in warning for warning in fit.warnings)
    assert fit.weights is fit.radii is fit.weight_shift is fit.objective is None
    assert fit.predicted is fit.predicted_fraction is fit.predicted_position is None
    assert fit.residuals is fit.rms_residual is fit.max_residual is None
    assert fit.edge_diagnostics.z_fit is fit.edge_diagnostics.residual is None
    report = fit.to_report(observations)
    assert report['source']['points'] == POINTS.tolist()
    assert report['fit_records'][0]['predicted'] is None
    assert report['fit_records'][0]['row_id'] == observations.to_records()[0]['row_id']
    assert report['objective_breakdown'] is report['conflict'] is None


def test_builder_checks_the_outgoing_representative_after_canonicalization():
    observations = sep.resolve_separator_observations(POINTS, ROW)
    problem = sep.build_power_fit_problem(observations, model=_fixed_model([1, 1, 0]))
    weights = np.array([0.0, _projected_second_weight(), 0.0])
    raw = sep.build_power_fit_result(problem, weights, canonicalize_gauge=False)
    assert _passes_fixed(raw.predicted)
    with pytest.raises(ValueError, match='hard measurement bounds'):
        sep.build_power_fit_result(problem, weights)
    # This failure says nothing about other representatives at the same mean.
    valid = sep.build_power_fit_result(problem, np.array([0.8, 1.2, 0.0]))
    assert _passes_fixed(valid.predicted)


@pytest.mark.parametrize('canonicalize', [True, False])
def test_only_explicit_non_success_can_package_a_violating_row(canonicalize):
    observations = sep.resolve_separator_observations(POINTS[:2], ROW)
    problem = sep.build_power_fit_problem(observations, model=_fixed_model())
    claims = [('optimal', False), ('max_iter', True), ('external', True)]
    for status, converged in claims:
        with pytest.raises(ValueError, match='hard measurement bounds'):
            sep.build_power_fit_result(
                problem, np.zeros(2), status=status, converged=converged,
                canonicalize_gauge=canonicalize,
            )
    valid = sep.build_power_fit_result(
        problem, np.array([0.0, 0.4]), canonicalize_gauge=canonicalize,
    )
    assert valid.converged and _passes_fixed(valid.predicted)
    invalid = sep.build_power_fit_result(
        problem, np.zeros(2), status='external_failure', converged=False,
        canonicalize_gauge=canonicalize,
    )
    assert invalid.hard_feasible and not invalid.objective.hard_constraints_satisfied
    assert not _passes_fixed(invalid.predicted)


def test_contradictory_precheck_is_distinct_from_a_bad_candidate():
    # Opposite fractions must add to one, so both cannot be .3.0
    observations = sep.resolve_separator_observations(
        POINTS[:2], ROW + [(1, 0, 0.8)],
    )
    problem = sep.build_power_fit_problem(observations, model=_fixed_model())
    assert not problem.hard_feasible
    candidate = sep.build_power_fit_result(
        problem, np.zeros(2), status='external_failure', converged=False,
    )
    assert not candidate.hard_feasible and candidate.conflict is not None
    with pytest.raises(ValueError, match='precheck'):
        sep.build_power_fit_result(problem, np.zeros(2))
    fit = sep.fit_weights_from_separators(
        POINTS[:2], observations, solver='admm', model=problem.model,
    )
    assert fit.status == 'infeasible_hard_constraints'
    assert fit.conflict is not None and not fit.hard_feasible
    assert fit.n_iter == 0 and fit.weights is None


def test_iteration_exhaustion_keeps_the_finite_violating_iterate(backend):
    fit = sep.fit_weights_from_separators(
        POINTS[:2], ROW, solver='admm', linear_backend=backend, admm_max_iter=1,
        model=sep.FitModel(
            feasible=sep.FixedValue(0.3),
            regularization=sep.L2Regularization(1.0),
        ),
    )
    assert fit.status == 'max_iter' and not fit.converged and fit.n_iter == 1
    assert np.isfinite(fit.weights).all() and np.isfinite(fit.objective.total)
    assert not _passes_fixed(fit.predicted)
    assert not fit.objective.hard_constraints_satisfied


@pytest.mark.parametrize('limit, stop', [(1, 'max_outer_iter'), (3, 'self_consistent')])
def test_active_alignment_keeps_valid_refit_if_rounding_breaks_a_row(
    backend, limit, stop,
):
    points = POINTS[:2]
    model = _fixed_model([0.25, 0.25])
    raw = sep.fit_weights_from_separators(
        points, ROW, model=model, solver='admm', linear_backend=backend,
        admm_max_iter=5, admm_abs_tol=1e-11, admm_rel_tol=1e-11,
    )
    aligned = raw.weights + (0.25 - raw.weights[1] / 2)
    assert _unit_prediction(raw.weights) == _unit_prediction(aligned)
    assert _passes_fixed(raw.predicted)
    problem = sep.build_power_fit_problem(
        sep.resolve_separator_observations(points, ROW), model=model,
    )
    proposed = problem.predict_measurement(aligned)
    assert proposed[0] == np.nextafter(raw.predicted[0], np.inf)
    assert not _passes_fixed(proposed)

    result = sep.solve_self_consistent_power_weights(
        points, ROW, domain=BOX, model=model, active0=[False],
        options=sep.ActiveSetOptions(max_iter=limit),
        fit_solver='admm', fit_linear_backend=backend, fit_admm_max_iter=5,
        fit_admm_abs_tol=1e-11, fit_admm_rel_tol=1e-11, return_history=True,
        return_cells=True, return_boundary_measure=True,
        return_tessellation_diagnostics=True,
    )
    assert result.termination == stop and result.n_outer_iter == limit
    assert result.converged is (stop == 'self_consistent')
    assert result.fit.status == 'optimal' and result.final_refit_converged
    assert result.fit.objective.hard_constraints_satisfied
    assert _passes_fixed(result.fit.predicted)
    assert any('alignment' in w and 'hard' in w for w in result.warnings)
    np.testing.assert_array_equal(result.fit.weights, raw.weights)
    np.testing.assert_array_equal(result.fit.radii, raw.radii)
    np.testing.assert_array_equal(result.diagnostics.predicted, raw.predicted)
    assert result.realized.realized_same_shift.tolist() == [True]
    assert result.realized.boundary_measure[0] == pytest.approx(2.0)
    cut = float(_unit_prediction(raw.weights))
    areas = [cell['area'] for cell in result.realized.cells]
    np.testing.assert_allclose(areas, [2 * (cut + 2), 2 * (5 - cut)], rtol=1e-14)
    assert result.tessellation_diagnostics is not None
    report = result.to_report()
    assert report['fit']['weights'] == raw.weights.tolist()
    assert report['diagnostics'][0]['predicted'] == raw.predicted[0]


def _shifted_active_fit(
    limit, shift, *, dim=2, backend='dense', relax=1.0, r_min=0.0, target=0.25,
):
    points = np.zeros((2, dim))
    points[1, 0] = 1.0
    bounds = ((-2.0, 5.0),) + ((-1.0, 1.0),) * (dim - 1)
    return sep.solve_self_consistent_power_weights(
        points, [(0, 1, target), (1, 0, 1 - target)],
        domain=(Box2D if dim == 2 else Box3D)(bounds),
        confidence=[1.0, 0.0], active0=[False, True],
        model=sep.FitModel(
            mismatch=sep.HuberLoss(),
            regularization=sep.L2Regularization(0.0, [-0.125, -0.125]),
        ),
        options=sep.ActiveSetOptions(max_iter=limit, relax=relax),
        weight_shift=shift, r_min=r_min, fit_solver='admm', fit_linear_backend=backend,
        return_history=True, return_cells=True, return_boundary_measure=True,
        return_tessellation_diagnostics=True,
    )


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('limit, stop', [(1, 'max_outer_iter'), (3, 'self_consistent')])
@pytest.mark.parametrize('shift', [0.25, 0.3125, 0.375, None])
def test_optional_alignment_respects_radius_conversion(
    backend, dim, limit, stop, shift,
):
    result = _shifted_active_fit(limit, shift, dim=dim, backend=backend)
    # The first fit has two singletons at -1/8. Centering the new contrast
    # of -1/2 there requires a shift of at least 3/8 for these cases.
    skip = shift in (0.25, 0.3125)
    weights = np.array([0.0, 0.5] if skip else [-0.375, 0.125])
    expected_shift = 0.375 if shift is None else shift
    assert result.termination == stop and result.n_outer_iter == limit
    assert result.converged is (limit == 3)
    assert result.fit.is_optimal and result.final_refit_converged
    assert result.fit.weight_shift == expected_shift
    np.testing.assert_array_equal(result.fit.weights, weights)
    np.testing.assert_allclose(
        result.fit.radii**2, weights + expected_shift, atol=0.0, rtol=1e-15,
    )
    np.testing.assert_array_equal(result.fit.predicted, [0.25, 0.75])
    np.testing.assert_array_equal(result.diagnostics.predicted, [0.25, 0.75])
    assert result.rms_residual_all == result.max_residual_all == 0.0
    assert result.active_mask.tolist() == [True, True]
    assert result.realized.realized_same_shift.tolist() == [True, True]
    assert result.diagnostics.toggle_count.tolist() == [1, 0]
    assert result.tessellation_diagnostics is not None
    # Equal power scores put the cut at x = 1/4, with transverse extent 2.
    left, right = result.realized.cells
    assert max(v[0] for v in left['vertices']) == pytest.approx(0.25, abs=1e-14)
    assert min(v[0] for v in right['vertices']) == pytest.approx(0.25, abs=1e-14)
    np.testing.assert_allclose(result.realized.boundary_measure, [2**(dim - 1)] * 2)

    warnings = [w for w in result.warnings if 'alignment' in w and 'radii' in w]
    assert bool(warnings) is skip
    if skip:
        assert ('final' if limit == 1 else 'iteration 2') in warnings[0]
    report = result.to_report()
    assert report['warnings'] == list(result.warnings)
    assert report['summary']['termination'] == stop
    assert report['fit']['weight_shift'] == expected_shift
    assert report['fit']['weights'] == weights.tolist()
    assert report['fit']['radii'] == result.fit.radii.tolist()
    assert [row['predicted'] for row in report['diagnostics']] == [0.25, 0.75]
    step = np.linalg.norm(weights + 0.125)
    assert [h.n_active_fit for h in result.history] == [1, 2, 2][:limit]
    assert [h.rms_residual_all for h in result.history] == [0.25, 0.0, 0.0][:limit]
    np.testing.assert_allclose(
        [h['weight_step_norm'] for h in report['history']],
        [0.0, step, 0.0][:limit], atol=0.0, rtol=1e-15,
    )


@pytest.mark.parametrize('shift, r_min', [(None, 0.5), (np.nextafter(0.375, 0.0), 0.0)])
def test_alignment_respects_minimum_radius_and_conversion_roundoff(
    shift, r_min,
):
    # A negative last bit in the squared radius is within the converter's
    # existing tolerance. A separate sign check would reject this alignment.
    result = _shifted_active_fit(3, shift, r_min=r_min)
    np.testing.assert_array_equal(result.fit.weights, [-0.375, 0.125])
    assert result.fit.weight_shift == (0.625 if shift is None else shift)
    assert result.fit.radii[0] == r_min
    assert not any('alignment' in w for w in result.warnings)


def test_radius_check_uses_relaxed_weights_and_retries_the_same_step(backend):
    result = _shifted_active_fit(3, 0.25, relax=0.5, backend=backend)
    # Step 2 can use half of the proposed alignment. Step 3 would put the
    # left weight at -5/16, so take half a step toward [0, 1/2] instead.
    path = np.array([[-0.125, -0.125], [-0.25, 0.0], [-0.125, 0.25]])
    assert result.termination == 'max_outer_iter'
    np.testing.assert_allclose(
        [h.weight_step_norm for h in result.history[1:]],
        np.linalg.norm(np.diff(path, axis=0), axis=1), atol=0.0, rtol=1e-15,
    )
    assert [h.max_residual_all for h in result.history] == [0.25, 0.125, 0.0625]
    warnings = [w for w in result.warnings if 'alignment' in w and 'radii' in w]
    assert len(warnings) == 1 and 'iteration 3' in warnings[0]
    # The final full contrast aligned to the accepted mean of 1/16 is valid.
    np.testing.assert_array_equal(result.fit.weights, [-0.1875, 0.3125])
    assert result.fit.weight_shift == 0.25
    assert result.to_report()['summary']['max_residual_all'] == 0.0


def test_alignment_does_not_rescue_invalid_inputs_or_unaligned_fits():
    with pytest.raises(ValueError, match='at most one'):
        _shifted_active_fit(1, 0.25, r_min=0.1)
    with pytest.raises(ValueError, match='negative values'):
        _shifted_active_fit(3, 0.0)  # The initial references cannot be represented.
    with pytest.raises(ValueError, match='negative values'):
        _shifted_active_fit(1, 0.25, target=0.75)  # The refit itself gives [0, -0.5].


def test_unrelated_rebuild_error_propagates_even_for_changed_alignment(monkeypatch):
    import pyvoro2.inverse.separator.active as active

    def fail_rebuild(*args, **kwargs):
        raise ValueError('unrelated rebuild error')

    monkeypatch.setattr(active, '_build_power_fit_result', fail_rebuild)
    with pytest.raises(ValueError, match='unrelated rebuild error'):
        _shifted_active_fit(1, 0.375)


def test_realization_failure_does_not_trigger_an_alignment_retry(monkeypatch):
    import pyvoro2.inverse.separator.active as active

    realize = active.match_realized_pairs

    def fail_on_aligned_radii(*args, **kwargs):
        if kwargs['radii'][0] == 0.0:
            raise ValueError('unrelated realization error')
        return realize(*args, **kwargs)

    monkeypatch.setattr(active, 'match_realized_pairs', fail_on_aligned_radii)
    with pytest.raises(ValueError, match='unrelated realization error'):
        _shifted_active_fit(3, 0.375)


def test_invalid_mandatory_final_refit_does_not_reuse_outer_geometry():
    result = sep.solve_self_consistent_power_weights(
        POINTS, ROW, domain=BOX, model=_fixed_model([1.0, 1.0, 0.0]), active0=[False],
        options=sep.ActiveSetOptions(max_iter=1), fit_solver='admm',
        fit_admm_abs_tol=1e-11, fit_admm_rel_tol=1e-11, return_history=True,
        return_cells=True, return_tessellation_diagnostics=True,
    )
    assert result.termination == 'max_outer_iter' and result.history[0].n_added == 1
    assert result.fit.status == 'numerical_failure' and result.fit.n_iter == 1
    assert result.fit.hard_feasible and result.fit.conflict is None
    assert not result.final_state_available
    assert result.fit.weights is result.realized is result.diagnostics is None
    assert result.tessellation_diagnostics is result.to_records() is None
    assert result.to_report()['availability']['reason'] == 'numerical_failure'


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('hard', [None, sep.FixedValue(0.25)])
def test_isolated_reference_controls_middle_cell_emptiness(backend, dim, hard):
    points = np.zeros((3, dim))
    points[:, 0] = [0.0, 1.0, 3.0]
    bounds = ((-1.0, 4.0),) + ((-1.0, 1.0),) * (dim - 1)
    domain = (Box2D if dim == 2 else Box3D)(bounds)
    observations = sep.resolve_separator_observations(
        points, [(0, 1, 0.25)], domain=domain,
    )
    model = sep.FitModel(
        feasible=hard, regularization=sep.L2Regularization(0.0, [0.0, 0.0, 9.0]),
    )
    fit = sep.fit_weights_from_separators(
        points, observations, solver='admm', linear_backend=backend, model=model,
    )
    assert fit.status == 'optimal'
    np.testing.assert_allclose(fit.weights[:2], [-0.25, 0.25], atol=1e-14, rtol=0.0)
    assert fit.weights[2] == 9.0
    # Comparing power scores, site 1 requires x >= cut01 and x <= cut12.
    a, b, c = fit.weights
    assert (1 + a - b) / 2 == pytest.approx(0.25)
    assert (8 + b - c) / 4 == pytest.approx(-0.1875)
    realized = sep.match_realized_pairs(
        points, domain=domain, constraints=observations, weights=fit.weights,
    )
    assert realized.endpoint_j_empty.tolist() == [True]
    assert realized.realized.tolist() == [False]


@pytest.mark.parametrize('loss', [sep.SquaredLoss(), sep.HuberLoss()])
@pytest.mark.parametrize('strength', [0.0, 1.0])
def test_uncoupled_sites_receive_exact_reference_without_solver(loss, strength):
    model = sep.FitModel(
        mismatch=loss, regularization=sep.L2Regularization(strength, [7.0, 9.0]),
    )
    fit = sep.fit_weights_from_separators(
        POINTS[:2], ROW, confidence=[0.0], model=model, solver='admm',
    )
    np.testing.assert_array_equal(fit.weights, [7.0, 9.0])
    assert fit.objective.total == 0.0 and fit.converged
    assert (fit.solver, fit.linear_backend, fit.n_iter) == ('none', None, 0)


@pytest.mark.parametrize('n', [0, 1, 3])
@pytest.mark.parametrize('strength', [0.0, 1.0])
@pytest.mark.parametrize('with_reference', [False, True])
def test_empty_fit_preserves_no_work_policy(n, strength, with_reference):
    ref = np.arange(n) + 7.0 if with_reference else None
    model = sep.FitModel(regularization=sep.L2Regularization(strength, ref))
    fit = sep.fit_weights_from_separators(POINTS[:n], [], model=model, solver='admm')
    np.testing.assert_array_equal(fit.weights, ref if with_reference else np.zeros(n))
    assert fit.status == 'optimal' and fit.objective.total == 0.0
    assert (fit.solver, fit.linear_backend, fit.n_iter) == ('none', None, 0)
