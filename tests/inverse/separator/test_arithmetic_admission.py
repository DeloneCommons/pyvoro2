"""Finite separator operations at rounded binary64 admission thresholds."""

import math
import sys
import warnings
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from pyvoro2.inverse import separator as s
from pyvoro2.inverse.separator import _numerics as arithmetic


M = sys.float_info.max
X = math.nextafter(M, 0.0)
Y = 3 * 2.0**970
R2_DISTANCE = float.fromhex('0x1.6a09e667f3bd2p-513')
R2_WEIGHT = float.fromhex('0x1.0000000000008p+0')


@pytest.fixture(params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    original = np.geterr()
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        expected = np.geterr()
        yield expected
        assert np.geterr() == expected
    assert np.geterr() == original


def test_edge_subtraction_keeps_the_unique_l2_solution(policy):
    points = [(0., 0.), (1., 0.), (-1., 0.)]
    obs = s.resolve_separator_observations(
        points, [(0, 1, X / 2), (0, 2, .5)], confidence=[0., 1.]
    )
    reference = [0., Y, 0.]
    model = s.FitModel(regularization=s.L2Regularization(1., reference))
    fit = s.fit_weights_from_separators(
        points, obs, model=model, solver='direct', connectivity_check='none'
    )
    assert (fit.status, fit.solver, fit.n_iter) == ('optimal', 'direct', 1)
    problem = s.build_power_fit_problem(obs, model=model)
    external = s.build_power_fit_result(problem, reference)
    for result in (fit, external):
        assert result.converged and result.objective_breakdown.total == 0.
        np.testing.assert_array_equal(result.weights, reference)
        assert np.isfinite(result.radii).all()
        assert result.edge_diagnostics.residual[0] == math.inf
        report = result.to_report(obs)
        assert report['schema']['version'] == 4
        assert report['edge_diagnostics']['residual'][0] is None
        assert report['unavailable_diagnostics'] == {
            '/edge_diagnostics/residual/0': 'out_of_binary64_range',
        }
        assert math.isfinite(report['edge_diagnostics']['mae'])
        assert math.isfinite(report['edge_diagnostics']['rmse'])
        assert np.geterr() == policy


@pytest.mark.parametrize('sign', [-1, 1])
def test_rounded_sum_threshold_and_affine_prefix(policy, sign):
    left = sign * np.array([math.nextafter(X, 0.), X, M])
    right = sign * Y
    for a, b in ((left, right), (right, left)):
        for add in (
            arithmetic._stable_sum(a, b),
            arithmetic._stable_scaled_difference(a, -b, 1.),
        ):
            assert add[0] == sign * X
            assert np.all(add[1:] == sign * math.inf)
        value = arithmetic._stable_affine_residual(0., 1., a, -b, sign * M)
        expected = [
            float(Fraction(x) + Fraction(right) - sign * Fraction(M)) for x in left
        ]
        np.testing.assert_array_equal(value, expected)


def test_overflowing_prediction_has_finite_complete_residual(policy):
    obs = s.resolve_separator_observations(
        [(0., 0.), (.5, 0.)], [(0, 1, M)], confidence=[0.]
    )
    fit = s.build_power_fit_result(
        s.build_power_fit_problem(obs), [X / 2, -Y / 2],
        canonicalize_gauge=False, status='trial', converged=False,
    )
    assert fit.predicted[0] == math.inf
    expected = Fraction(1, 2) + Fraction(X) + Fraction(Y) - Fraction(M)
    assert fit.residuals[0] == float(expected)


@pytest.mark.parametrize(
    'distance, center, confidence',
    [(R2_DISTANCE, R2_WEIGHT, 0.), (.13, float.fromhex('0x1.14e3bcd35a859p+1019'), 1.)],
)
def test_equal_weight_products_cancel_before_evaluation(
    policy, distance, center, confidence,
):
    points = [(0., 0.), (distance, 0.)]
    obs = s.resolve_separator_observations(
        points, [(0, 1, .5)], confidence=[confidence]
    )
    neighbors = (math.nextafter(center, 0.), center, math.nextafter(center, math.inf))
    for weight in neighbors:
        model = s.FitModel(
            regularization=s.L2Regularization(confidence, [weight, weight])
        )
        problem = s.build_power_fit_problem(obs, model=model)
        fit = s.fit_weights_from_separators(
            points, obs, model=model, connectivity_check='none'
        )
        assert fit.status == 'optimal'
        np.testing.assert_array_equal(fit.weights, [weight, weight])
        assert fit.objective_breakdown.total == 0.
        assert fit.predicted[0] == .5
        assert fit.residuals[0] == fit.edge_diagnostics.residual[0] == 0.
        assert problem.predict_measurement([weight, weight])[0] == .5


def test_redundant_geometry_preserves_rounded_tolerance(policy):
    obs = s.resolve_separator_observations(
        [(0., 0.), (R2_DISTANCE, 0.)], [(0, 1, .5)], confidence=[0.]
    )
    distance2 = float(obs.distance2[0])
    close = math.nextafter(distance2, math.inf)
    far = math.nextafter(close, math.inf)
    # Eight epsilon times this subnormal rounds to one binary64 lattice step.
    assert 8 * sys.float_info.epsilon * distance2 == math.ulp(0.)
    assert replace(obs, distance2=[close]).distance2[0] == distance2
    with pytest.raises(ValueError, match='inconsistent'):
        replace(obs, distance2=[far])
    assert np.geterr() == policy
    huge = s.resolve_separator_observations([(0., 0.), (1., 0.)], [(0, 1, M)])
    with pytest.raises(ValueError, match='inconsistent'):
        replace(huge, target_fraction=[-M])
    assert np.geterr() == policy


def test_signed_product_prefixes_and_normal_boundary(policy):
    alpha = .5 / (R2_DISTANCE * R2_DISTANCE)
    a = np.array([alpha, -alpha, sys.float_info.min, .75])
    b = np.array([R2_WEIGHT, R2_WEIGHT, math.nextafter(1., 0.), 2.])
    # Both large prefixes overflow. Binary rescaling makes every result finite.
    expected = [float(Fraction(x) * Fraction(y) / 2) for x, y in zip(a, b)]
    for left, right in ((a, b), (b, a)):
        np.testing.assert_array_equal(
            arithmetic._stable_product(left, right, .5), expected
        )
        np.testing.assert_array_equal(
            arithmetic._stable_product(left, right),
            [math.inf, -math.inf, sys.float_info.min, 1.5],
        )
