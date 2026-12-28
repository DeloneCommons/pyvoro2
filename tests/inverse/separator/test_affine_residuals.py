"""Measurement residuals on the weights evaluated by each separator layer."""

import json
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from pyvoro2 import Box as Box3D
from pyvoro2.inverse import separator as sep
from pyvoro2.planar import Box as Box2D, RectangularCell


SMALL = 2.0**-54
POINTS = np.array([[0.0, 0.0], [1.0, 0.0]])
BOX = Box2D(((-2.0, 5.0), (-1.0, 1.0)))


def _model(a, feasible=None):
    return sep.FitModel(
        regularization=sep.L2Regularization(1.0, [a, -a]),
        feasible=feasible,
    )


def _half_difference(weights):
    left, right = (Fraction(float(x)) for x in weights)
    return (left - right) / 2


def _assert_unit_fit(fit, observations, a):
    # For (t, -t) the objective is t**2 + (t - a)**2.
    assert fit.is_optimal
    np.testing.assert_array_equal(fit.weights, [a / 2, -a / 2])
    residual = _half_difference(fit.weights)
    prediction = float(Fraction(1, 2) + residual)
    assert float(residual) == a / 2
    if a == SMALL:
        assert prediction == 0.5
    np.testing.assert_array_equal(fit.predicted, [prediction])
    np.testing.assert_array_equal(fit.residuals, [a / 2])
    view = fit.observation_view(observations)
    np.testing.assert_array_equal(view.residuals, [a / 2])
    assert view.rms_residual == view.max_residual == a / 2
    assert fit.to_records(observations)[0]['residual'] == a / 2
    report = fit.to_report(observations)
    assert report['fit_records'][0]['predicted'] == prediction
    assert report['fit_records'][0]['residual'] == a / 2
    assert report['summary']['rms_residual'] == a / 2
    assert report['summary']['max_residual'] == a / 2


@pytest.mark.parametrize('backend', ['dense', 'sparse'])
@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('a', [SMALL, 0.125])
def test_rounded_prediction_and_complete_affine_residual(backend, dim, a):
    if backend == 'sparse':
        pytest.importorskip('scipy.sparse.linalg')
    points = np.zeros((2, dim))
    points[1, 0] = 1.0
    box = (Box2D if dim == 2 else Box3D)(
        ((-2.0, 5.0),) + ((-1.0, 1.0),) * (dim - 1)
    )
    observations = sep.resolve_separator_observations(
        points, [(0, 1, 0.5)], domain=box, confidence=[2.0],
    )
    fit = sep.fit_weights_from_separators(
        points, observations, model=_model(a), linear_backend=backend,
    )
    _assert_unit_fit(fit, observations, a)
    result = sep.solve_self_consistent_power_weights(
        points, observations, domain=box, model=_model(a), fit_linear_backend=backend,
        return_history=True, return_boundary_measure=True,
    )
    assert result.termination == 'self_consistent'
    assert result.active_mask.tolist() == [True]
    assert result.realized.boundary_measure.tolist() == [2.0**(dim - 1)]
    _assert_unit_fit(result.fit, observations, a)
    np.testing.assert_array_equal(result.diagnostics.predicted, fit.predicted)
    np.testing.assert_array_equal(result.diagnostics.residuals, [a / 2])
    assert result.rms_residual_all == result.max_residual_all == a / 2
    assert result.to_records()[0]['residual'] == a / 2
    report = json.loads(sep.dumps_report_json(result.to_report()))
    assert report['schema']['version'] == 4
    assert report['fit']['fit_records'][0]['residual'] == a / 2
    assert report['diagnostics'][0]['residual'] == a / 2
    assert report['diagnostics'][0]['predicted'] == fit.predicted[0]
    assert report['summary']['rms_residual_all'] == a / 2
    assert report['summary']['max_residual_all'] == a / 2


@pytest.mark.parametrize('a', [SMALL, 0.125])
def test_history_uses_each_relaxed_vector_before_the_final_refit(a):
    result = sep.solve_self_consistent_power_weights(
        POINTS, [(0, 1, 0.5)], domain=BOX, confidence=[2.0], model=_model(a),
        active0=[False], return_history=True,
        options=sep.ActiveSetOptions(max_iter=3, relax=0.5, weight_step_tol=0.0),
    )
    assert result.termination == 'max_outer_iter'
    assert [row.n_active_fit for row in result.history] == [0, 1, 1]
    report = result.to_report()
    # The empty fit starts at the reference. Each step halves the distance
    # to the active optimum. The unrelaxed final refit has its own vector.
    expected = [a, 3 * a / 4, 5 * a / 8]
    for k, value in enumerate(expected):
        row = result.history[k]
        assert row.rms_residual_all == row.max_residual_all == value
        assert report['history'][k]['rms_residual_all'] == value
        assert report['history'][k]['max_residual_all'] == value
    assert _half_difference(result.fit.weights) == a / 2
    assert result.rms_residual_all == result.max_residual_all == a / 2
    assert report['diagnostics'][0]['residual'] == a / 2


@pytest.mark.parametrize('active', [False, True])
def test_zero_confidence_row_uses_both_weights_before_rounding(active):
    # Even forming w_i - w_j first loses the contribution of the right site.
    reference = [1.0, 2.0**-55]
    result = sep.solve_self_consistent_power_weights(
        POINTS, [(0, 1, 1.0)], domain=BOX, confidence=[0.0], active0=[active],
        model=sep.FitModel(regularization=sep.L2Regularization(1.0, reference)),
        options=sep.ActiveSetOptions(max_iter=1, add_after=2), return_history=True,
    )
    assert result.active_mask.tolist() == [active]
    np.testing.assert_array_equal(result.fit.weights, reference)
    left, right = result.fit.weights
    assert left - right == 1.0
    residual = float(_half_difference(result.fit.weights) - Fraction(1, 2))
    assert residual == -(2.0**-56)
    assert result.diagnostics.predicted.tolist() == [1.0]
    assert result.diagnostics.residuals.tolist() == [residual]
    assert result.fit.residuals.tolist() == ([residual] if active else [])
    for row in (result, *result.history):
        assert row.rms_residual_all == row.max_residual_all == abs(residual)
    inner = result.to_report()['fit']['summary']
    assert inner['rms_residual'] == inner['max_residual'] == (
        abs(residual) if active else 0.0
    )


@pytest.mark.parametrize('measurement', ['fraction', 'position'])
def test_all_candidates_and_active_subset_preserve_periodic_rows(measurement):
    points = np.array([[0.5, 0.0], [1.5, 0.0]])
    domain = RectangularCell(((0.0, 2.0), (-1.0, 1.0)), periodic=(True, False))
    # The first image has distance 3. It dominates the all-row maximum even
    # though only the two unit-distance images participate in the final fit.
    beta, divisor = (0.5, 9) if measurement == 'fraction' else (1.5, 3)
    target = math.nextafter(beta, 0.0)
    rows = [(41, 7, target, (1, 0)), (7, 41, 0.5, (0, 0)), (41, 7, 0.5, (-1, 0))]
    observations = sep.resolve_separator_observations(
        points, rows, domain=domain, ids=[41, 7], index_mode='id',
        image='given_only', measurement=measurement, confidence=[0.0, 1.0, 1.0],
    )
    mask = [False, True, True]
    result = sep.solve_self_consistent_power_weights(
        points, observations, domain=domain, model=_model(SMALL), active0=mask,
        return_history=True, return_boundary_measure=True, contact_tol=1e-8,
    )
    assert result.termination == 'self_consistent'
    assert result.active_mask.tolist() == result.realized.realized_same_shift.tolist()
    assert result.active_mask.tolist() == mask
    assert result.realized.realized_other_shift.tolist() == [True, False, False]
    t = _half_difference(result.fit.weights)
    assert float(t) == pytest.approx(SMALL / 2, rel=1e-15, abs=0)
    alpha = Fraction(0.5 / divisor)
    other = float(Fraction(beta) - Fraction(target) + 2 * t * alpha)
    expected = [other, -float(t), float(t)]
    rms = math.sqrt(math.fsum(x * x for x in expected) / len(expected))
    np.testing.assert_array_equal(result.diagnostics.residuals, expected)
    np.testing.assert_array_equal(result.fit.residuals, expected[1:])
    assert result.fit.rms_residual == result.fit.max_residual == float(t)
    for evaluation in (result, *result.history):
        assert evaluation.max_residual_all == other
        assert evaluation.rms_residual_all == pytest.approx(rms, rel=1e-15, abs=0)

    report = result.to_report(use_ids=True)
    records = report['diagnostics']
    inner = report['fit']['fit_records']
    assert [row['residual'] for row in records] == expected
    assert [row['residual'] for row in inner] == expected[1:]
    assert report['marginal_records'][0]['residual'] == other
    assert [row['row_id'] for row in inner] == [row['row_id'] for row in records[1:]]
    for record, (i, j, _, shift) in zip(records, rows):
        assert (record['site_i'], record['site_j'], tuple(record['shift'])) == (
            i, j, shift,
        )


def test_failed_final_refit_retains_only_the_evaluated_history():
    # Both orientations become active after evaluating the empty fit. They
    # cannot both have fraction 0.3. The old geometry must stay unavailable.
    result = sep.solve_self_consistent_power_weights(
        POINTS, [(0, 1, 0.5), (1, 0, 0.5)], domain=BOX, confidence=[2.0, 0.0],
        model=_model(SMALL, sep.FixedValue(0.3)), fit_solver='admm',
        active0=[False, False], options=sep.ActiveSetOptions(max_iter=1),
        return_history=True, return_cells=True, return_tessellation_diagnostics=True,
    )
    assert result.termination == 'max_outer_iter'
    assert result.fit.status == 'infeasible_hard_constraints'
    row = result.history[0]
    assert row.rms_residual_all == row.max_residual_all == SMALL
    assert result.fit.weights is result.fit.residuals is result.fit.predicted is None
    assert result.diagnostics is result.realized is None
    assert result.tessellation_diagnostics is None
    assert result.rms_residual_all is result.max_residual_all is None
    report = result.to_report()
    assert report['history'][0]['rms_residual_all'] == SMALL
    assert report['history'][0]['max_residual_all'] == SMALL
    assert report['diagnostics'] is report['realized'] is None
    for row in report['fit']['fit_records']:
        assert row['predicted'] is row['residual'] is None
    with pytest.raises(ValueError, match='unavailable'):
        replace(result, fit=replace(result.fit, residuals=np.zeros(2)))


@pytest.fixture
def tiny_result():
    return sep.solve_self_consistent_power_weights(
        POINTS, [(0, 1, 0.5)], domain=BOX, confidence=[2.0], model=_model(SMALL),
    )


def test_matching_wrong_residuals_and_summaries_do_not_validate(tiny_result):
    result = tiny_result
    with pytest.raises(ValueError, match='residual'):
        replace(
            result,
            fit=replace(
                result.fit, residuals=np.zeros(1), rms_residual=0.0, max_residual=0.0,
            ),
            diagnostics=replace(result.diagnostics, residuals=np.zeros(1)),
            rms_residual_all=0.0,
            max_residual_all=0.0,
        )


@pytest.mark.parametrize('field', ['residuals', 'rms_residual', 'max_residual'])
def test_active_state_checks_each_nested_residual_field(tiny_result, field):
    value = np.zeros(1) if field == 'residuals' else 0.0
    with pytest.raises(ValueError, match='residual'):
        replace(tiny_result, fit=replace(tiny_result.fit, **{field: value}))


def test_report_rechecks_the_residuals_against_weights(tiny_result):
    with pytest.raises(ValueError):
        tiny_result.fit.residuals[:] = 0.0
    # Deliberately bypass frozen storage to exercise the report boundary too.
    for owner in (tiny_result.fit, tiny_result.diagnostics):
        object.__setattr__(owner, 'residuals', np.zeros(1))
    with pytest.raises(ValueError, match='residual'):
        tiny_result.to_report()
