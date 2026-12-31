"""Exact-input range oracles for the descriptive separator quantities."""

import json
import math
import sys
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction as Q

import numpy as np
import pytest

from pyvoro2.inverse import separator as s


M = sys.float_info.max
LIMIT = Q.from_float(M)
REASON = 'out_of_binary64_range'


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    original = np.geterr()
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        expected = np.geterr()
        yield
        assert np.geterr() == expected
    assert np.geterr() == original


def _neighbors(value):
    return math.nextafter(value, 0.), value, math.nextafter(value, math.inf)


def _problem(d, targets, confidence, *, measurement='fraction', model=None):
    points = [(0., 0.), (d, 0.)]
    obs = s.resolve_separator_observations(
        points, [(0, 1, t) for t in targets], confidence=confidence,
        measurement=measurement,
    )
    return s.build_power_fit_problem(obs, model=model)


def _trial(problem, weights):
    return s.build_power_fit_result(
        problem, weights, status='trial', converged=False, canonicalize_gauge=False,
    )


def _coefficient(distance):
    exact = Q(1, 2) / Q.from_float(float(distance))
    return exact if exact > LIMIT else Q.from_float(float(exact))


def _oracle(obs, weights):
    """Use exact source operands. Never combine rounded diagnostic columns."""

    rows = []
    for k in range(obs.n_constraints):
        d = float(obs.distance[k])
        fraction = _coefficient(obs.distance2[k]), Q(1, 2)
        position = _coefficient(d), Q.from_float(.5 * d)
        alpha, beta = fraction if obs.measurement == 'fraction' else position
        t = Q.from_float(float(obs.target[k]))
        c = Q.from_float(float(obs.confidence[k]))
        z = (t - beta) / alpha
        row = dict(alpha=alpha, beta=beta, z_obs=z, edge_weight=c * alpha**2)
        if weights is not None:
            wi = Q.from_float(float(weights[obs.i[k]]))
            wj = Q.from_float(float(weights[obs.j[k]]))
            row.update(
                z_fit=wi - wj,
                residual=z - wi + wj,
                predicted=beta + alpha * wi - alpha * wj,
                predicted_fraction=fraction[1] + fraction[0] * (wi - wj),
                predicted_position=position[1] + position[0] * (wi - wj),
                residuals=beta + alpha * wi - alpha * wj - t,
            )
        rows.append(row)
    if weights is None:
        return rows, {}
    n = max(1, len(rows))
    r = [row['residuals'] for row in rows]
    q = [row['residual'] for row in rows]
    weighted = sum(
        (Q.from_float(float(c)) * x**2 for c, x in zip(obs.confidence, r)), Q()
    )
    # Each entry holds the exact numerator and the intended denominator.
    return rows, {
        'max_residual': (max(map(abs, r), default=Q()), 1, False),
        'rms_residual': (sum((x*x for x in r), Q()), n, True),
        'weighted_l2': (weighted, 1, True),
        'weighted_rmse': (weighted, n, True),
        'rmse': (sum((x*x for x in q), Q()), n, True),
        'mae': (sum(map(abs, q), Q()), n, False),
    }


def _check(owner, rows, sums, arrays, scalars):
    missing = {}
    for key in arrays:
        values = getattr(owner, key)
        if values is None:
            assert key not in owner.diagnostic_masks
            assert not rows or key not in rows[0]
            continue
        assert values.dtype == np.float64 and values.shape == (len(rows),)
        mask = owner.diagnostic_masks[key]
        assert mask.dtype == np.bool_ and mask.shape == values.shape
        assert not mask.flags.writeable
        for k, row in enumerate(rows):
            exact = row[key]
            if abs(exact) <= LIMIT:
                assert mask[k]
                assert values[k] == pytest.approx(float(exact), rel=2e-14, abs=0)
            else:
                assert not mask[k]
                assert values[k] == (math.inf if exact > 0 else -math.inf)
                missing[f'/{key}/{k}'] = REASON
    for key in scalars:
        value = getattr(owner, key)
        if key not in sums:
            assert value is None
            continue
        total, count, squared = sums[key]
        if total > count * (LIMIT**2 if squared else LIMIT):
            assert value is None
            missing[f'/{key}'] = REASON
        else:
            with localcontext() as context:
                context.prec = 100
                mean = Decimal(total.numerator) / Decimal(total.denominator * count)
                expected = float(mean.sqrt() if squared else mean)
            assert value == pytest.approx(expected, rel=2e-14, abs=0)
    assert owner.unavailable_diagnostics == missing


def _check_fit(problem, fit):
    rows, sums = _oracle(problem.constraints, fit.weights)
    _check(
        fit, rows, sums,
        ('predicted', 'predicted_fraction', 'predicted_position', 'residuals'),
        ('rms_residual', 'max_residual'),
    )
    edges = [fit.edge_diagnostics]
    if fit.weights is not None:
        edges.append(problem.edge_diagnostics(fit.weights))
    for edge in edges:
        _check(
            edge, rows, sums,
            ('alpha', 'beta', 'z_obs', 'z_fit', 'residual', 'edge_weight'),
            ('weighted_l2', 'weighted_rmse', 'rmse', 'mae'),
        )

    payload = fit.to_report(problem.constraints)
    assert payload['schema']['version'] == 5
    records = fit.to_records(problem.constraints)
    assert json.loads(json.dumps(records, allow_nan=False)) == payload['fit_records']
    assert json.loads(s.dumps_report_json(payload)) == payload
    expected = {
        '/edge_diagnostics' + key: REASON
        for key in fit.edge_diagnostics.unavailable_diagnostics
    }
    for k, slope in enumerate(problem.alpha):
        if math.isinf(slope):
            assert payload['model']['mismatch']['alpha'][k] is None
            expected[f'/model/mismatch/alpha/{k}'] = REASON
    for key in ('rms_residual', 'max_residual'):
        if '/' + key in fit.unavailable_diagnostics:
            expected['/summary/' + key] = REASON
    assert payload.get('unavailable_diagnostics', {}) == expected
    for row, record in zip(rows, records):
        absent = {}
        for name, value in row.items():
            key = {'residual': 'algebraic_residual', 'residuals': 'residual'}.get(
                name, name,
            )
            if abs(value) > LIMIT:
                assert record[key] is None
                absent['/' + key] = REASON
            else:
                assert record[key] == pytest.approx(float(value), rel=2e-14, abs=0)
        assert record.get('unavailable_diagnostics', {}) == absent


@pytest.mark.parametrize('confidence', [2., math.nextafter(1., math.inf), 1.])
def test_original_confidence_controls_each_weighted_threshold(confidence):
    targets, c = ([M, 0.], [2., 0.]) if confidence == 2. else ([M], [confidence])
    problem = _problem(.5, targets, c, model=s.FitModel(mismatch=s.HuberLoss(.125)))
    fit = _trial(problem, [.25, .5])
    assert fit.status == 'trial' and not fit.converged
    assert math.isfinite(fit.objective.total)
    if confidence == 2.:
        assert fit.edge_diagnostics.weighted_rmse == M
    _check_fit(problem, fit)


@pytest.mark.parametrize('tail', [0., 1., math.ulp(0.)])
def test_weighted_square_at_maximum_cannot_lose_a_positive_tail(tail):
    problem = _problem(
        .5, [M, tail], [1., 1.], model=s.FitModel(mismatch=s.HuberLoss(.125))
    )
    fit = _trial(problem, [.25, .5])
    assert fit.edge_diagnostics.weighted_l2 == (M if tail == 0 else None)
    _check_fit(problem, fit)


@pytest.mark.parametrize('d, target', [(1., M), (.5, M), (.5, -M)])
def test_direct_fit_distinguishes_row_and_aggregate_ranges(d, target):
    problem = _problem(d, [.5, target], [1., 0.])
    fit = s.fit_weights_from_separators(
        [(0., 0.), (d, 0.)], problem.constraints, connectivity_check='none'
    )
    assert fit.is_optimal and fit.objective.total == 0.
    np.testing.assert_array_equal(fit.weights, [0., 0.])
    if d == 1.:
        assert fit.edge_diagnostics.mae == M
        assert fit.edge_diagnostics.rmse is None
    if target < 0:
        assert fit.max_residual is None
    _check_fit(problem, fit)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_range_exit_hidden_by_rounding_and_finite_rms(sign):
    problem = _problem(.5, [-sign * M, .5, .5, .5], [0.] * 4)
    fit = _trial(problem, [sign * 2.**968, 0.])
    assert fit.residuals[0] == sign * math.inf
    assert fit.max_residual is None and math.isfinite(fit.rms_residual)
    _check_fit(problem, fit)


def test_algebraic_cancellation_uses_both_weights_and_the_original_target():
    problem = _problem(1., [1.], [1.])
    fit = _trial(problem, [1., 2.**-55])
    edge = fit.edge_diagnostics
    assert edge.z_obs[0] == edge.z_fit[0] == 1.
    assert edge.residual[0] == 2.**-55
    _check_fit(problem, fit)


@pytest.mark.parametrize('measurement', ['fraction', 'position'])
@pytest.mark.parametrize('sign', [-1., 1.])
def test_standalone_fitted_difference_precedes_rounding(sign, measurement):
    problem = _problem(1., [.5], [1.], measurement=measurement)
    weights = [sign * M, -sign]
    edge = problem.edge_diagnostics(weights)
    assert edge.z_fit[0] == sign * math.inf
    assert edge.residual[0] == -sign * math.inf
    rows, sums = _oracle(problem.constraints, weights)
    _check(
        edge, rows, sums, ('z_fit', 'residual'),
        ('rmse', 'mae', 'weighted_l2', 'weighted_rmse'),
    )


def test_two_out_of_range_differences_cancel_to_a_finite_result():
    obs = s.resolve_separator_observations([(0., 0.), (.5, .5)], [(0, 1, -M)])
    problem = s.build_power_fit_problem(obs)
    fit = _trial(problem, [-M, 1.])
    edge = fit.edge_diagnostics
    assert edge.z_obs[0] == edge.z_fit[0] == -math.inf
    assert edge.residual[0] == edge.mae == edge.rmse == .5
    assert fit.residuals[0] == -.5
    _check_fit(problem, fit)


@pytest.mark.parametrize('strength', [0., 1.])
def test_infinite_source_coefficient_uses_geometry_only_for_description(strength):
    d = 2.**-530
    model = s.FitModel(regularization=s.L2Regularization(0., [strength, strength]))
    problem = _problem(d, [.5], [0.], model=model)
    fit = s.fit_weights_from_separators(
        [(0., 0.), (d, 0.)], problem.constraints, model=model, connectivity_check='none'
    )
    assert fit.is_optimal and fit.solver == 'none'
    assert fit.predicted[0] == .5 and fit.residuals[0] == 0.
    assert fit.edge_diagnostics.edge_weight[0] == 0.
    _check_fit(problem, fit)


def test_unavailable_working_coefficient_does_not_authorize_a_solution():
    d = 2.**-530
    problem = _problem(d, [.5], [1.])
    fit = s.fit_weights_from_separators(
        [(0., 0.), (d, 0.)], problem.constraints, connectivity_check='none'
    )
    assert fit.status == 'numerical_failure'
    assert fit.weights is fit.objective is None
    _check_fit(problem, fit)
    with pytest.raises((ValueError, OverflowError)):
        s.build_power_fit_result(problem, [0., 0.])


@pytest.mark.parametrize('c', _neighbors(float.fromhex('0x1.76cf41f212d78p+226')))
def test_curvature_uses_canonical_alpha_and_original_confidence(c):
    d = float.fromhex('0x1.199999999999ap-200')
    problem = _problem(d, [.5], [c])
    assert problem.alpha[0] == float.fromhex('0x1.a723f789854a0p+398')
    fit = s.fit_weights_from_separators(
        [(0., 0.), (d, 0.)], problem.constraints, connectivity_check='none'
    )
    assert fit.is_optimal
    _check_fit(problem, fit)


@pytest.mark.parametrize('series', ['rmse', 'weighted_rmse', 'mae', 'rms_residual'])
@pytest.mark.parametrize('step', [0, 1, 2])
def test_position_series_at_adjacent_floats(series, step):
    if series == 'rms_residual':
        first = _neighbors(float.fromhex('0x1.eb97e455b9edap+1023'))[step]
        obs = s.resolve_separator_observations(
            [(x, 0.) for x in (0., .0625, 3., 4.)],
            [(0, 1, .03125)] + [(2, 3, .5)] * 58,
            confidence=[0.] * 59, measurement='position',
        )
        problem = s.build_power_fit_problem(obs)
        fit = _trial(problem, [first, 0., 0., 0.])
        value = fit.rms_residual
    else:
        if series == 'mae':
            d, n, h = 64., 105, '0x1.a3fffffffffffp+1023'
        else:
            d, n, h = 16., 59, '0x1.eb97e455b9edap+1021'
        targets = [_neighbors(float.fromhex(h))[step]] + [d / 2] * (n - 1)
        c = [0.] * n
        model = None
        if series == 'weighted_rmse':
            c[0] = 1024.
            model = s.FitModel(mismatch=s.HuberLoss(2.**-20))
        problem = _problem(d, targets, c, measurement='position', model=model)
        fit = _trial(problem, [0., 0.])
        value = getattr(fit.edge_diagnostics, series)
    assert value == (math.nextafter(M, 0.), M, None)[step]
    _check_fit(problem, fit)


def test_finite_source_coefficient_underflow_and_empty_control():
    for d, t in [(2.**511, .5), (1.3, .75)]:
        problem = _problem(d, [t], [1.])
        _check_fit(problem, _trial(problem, [1., 0.]))
    obs = s.resolve_separator_observations([(0., 0.)], [], allow_empty=True)
    problem = s.build_power_fit_problem(obs)
    _check_fit(problem, _trial(problem, [0.]))


def test_strict_model_success_cannot_be_forged_by_missing_diagnostics():
    problem = _problem(.5, [-M], [1.])
    with pytest.raises(ValueError, match='non-finite soft objective'):
        s.build_power_fit_result(problem, [0., 0.])


def test_rounded_hard_predicate_does_not_consume_a_diagnostic_infinity():
    problem = _problem(.5, [M], [0.], model=s.FitModel(feasible=s.FixedValue(M)))
    weights = [M / 2, 0.]
    assert problem.predict_measurement(weights)[0] == M
    fit = s.build_power_fit_result(problem, weights, canonicalize_gauge=False)
    assert fit.objective.hard_constraints_satisfied and fit.is_optimal
    assert fit.predicted[0] == math.inf
    assert fit.residuals[0] == .5
    _check_fit(problem, fit)


def test_periodic_direction_and_rounded_geometry_survive_in_both_spaces():
    from pyvoro2.planar import RectangularCell

    points = [(.15, .25), (.55, 1.)]
    cell = RectangularCell(((0., 2.), (0., 2.)), periodic=(True, False))
    for measurement in ('position', 'fraction'):
        obs = s.resolve_separator_observations(
            points, [(0, 1, .3, (0, 0)), (1, 0, -.2, (1, 0))], domain=cell,
            confidence=[.3, .7], measurement=measurement, ids=[99, 900],
        )
        problem = s.build_power_fit_problem(obs)
        fit = _trial(problem, [.125, -.5])
        _check_fit(problem, fit)
        rows = fit.to_records(obs, use_ids=True)
        assert [row['shift'] for row in rows] == [(0, 0), (1, 0)]
        assert [row['site_i'] for row in rows] == [99, 900]
        assert [row['z_fit'] for row in rows] == [.625, -.625]


def test_reference_optimum_preserves_both_finite_algebraic_means():
    x, y = math.nextafter(M, 0.), 3 * 2.**970
    points = [(0., 0.), (1., 0.), (-1., 0.)]
    obs = s.resolve_separator_observations(
        points, [(0, 1, x / 2), (0, 2, .5)], confidence=[0., 1.]
    )
    model = s.FitModel(regularization=s.L2Regularization(1., [0., y, 0.]))
    problem = s.build_power_fit_problem(obs, model=model)
    result = s.fit_weights_from_separators(
        points, obs, model=model, solver='direct', connectivity_check='none'
    )
    assert result.edge_diagnostics.residual[0] == math.inf
    assert math.isfinite(result.edge_diagnostics.rmse)
    assert math.isfinite(result.edge_diagnostics.mae)
    _check_fit(problem, result)


@pytest.mark.parametrize('distance, target, available', [
    ('0x1.428f5c28f5c29p+511', '0x1.c27fd6b857343p+0', True),
    ('0x1.6666666666666p+511', '0x1.85397829cbc14p+0', False),
])
def test_subnormal_slope_rounds_once_before_complete_expressions(
    distance, target, available,
):
    d0, t0 = float.fromhex(distance), float.fromhex(target)
    for d in _neighbors(d0):
        for t in _neighbors(t0):
            problem = _problem(d, [t], [0.])
            obs = problem.constraints
            alpha = float(Q(1, 2) / Q.from_float(float(obs.distance2[0])))
            q = (Q.from_float(t) - Q(1, 2)) / Q.from_float(alpha)
            fit = _trial(problem, [0., 0.])
            edge = fit.edge_diagnostics
            assert edge.alpha[0] == alpha
            for name in ('z_obs', 'residual'):
                assert edge.diagnostic_masks[name][0] == (q <= LIMIT)
            if q <= LIMIT:
                assert edge.z_obs[0] == edge.residual[0] == float(q)
                assert edge.mae == edge.rmse == float(q)
            else:
                assert edge.z_obs[0] == edge.residual[0] == math.inf
                assert edge.mae is edge.rmse is None
            if (d, t) == (d0, t0):
                assert (q <= LIMIT) is available
                working = ('0x0.509ff5ae15cd0p-1022' if available
                           else '0x0.414e5e0a72f06p-1022')
                assert problem.alpha[0] == float.fromhex(working)
                if available:
                    assert float(q) == math.nextafter(M, 0.)
            _check_fit(problem, fit)
