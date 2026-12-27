"""Independent boundary and work checks for hard measurement projection."""

from fractions import Fraction
import math
import sys

import numpy as np
import pytest

from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import _objective as objective
from pyvoro2.inverse.separator import solver


A = 1e-12
R = 2.**-46
ETA = math.ulp(0.)
MAX = sys.float_info.max
SWITCH = float(Fraction(A) / (2 - Fraction(R)))
UNIT = [(0., 0.), (1., 0.)]
STALLS = [(A, A), (A, 2 * A), (A, 1e-10)]
CONTROLS = [(.4, .4), (0., 0.), (0., 1.)]


@pytest.fixture(autouse=True)
def calls(monkeypatch):
    """Stop a regressed walk before its 257th predicate evaluation."""
    original = objective._hard_row_satisfied_scalar
    probes = []

    def guarded(lower, y, upper):
        assert len(probes) < 256, 'hard endpoint search exceeded its work budget'
        probes.append(y)
        return original(lower, y, upper)

    monkeypatch.setattr(objective, '_hard_row_satisfied_scalar', guarded)
    return probes


def _passes(lo, y, hi):
    return math.isfinite(y) and max(lo - y, y - hi, 0.) <= (
        A + R * max(abs(lo), abs(y), abs(hi))
    )


def _at_fixed_scale(lo, hi):
    """First y for which the correctly rounded lo - y is at most t."""
    t = float(Fraction(A) + Fraction(R) * Fraction(hi))
    midpoint = (Fraction(t) + Fraction(math.nextafter(t, math.inf))) / 2
    threshold = Fraction(lo) - midpoint
    # A midpoint rounds up exactly when t's low significand bit is odd.
    odd = int(t / math.ulp(t)) % 2
    y = float(threshold)
    if Fraction(y) < threshold or (Fraction(y) == threshold and odd):
        y = math.nextafter(y, math.inf)
    assert abs(y) < hi
    return y


def _short_walk(lo, hi, sign):
    """Original real estimate and adjacent walk, only for nearby boundaries."""
    bound = Fraction(hi if sign > 0 else lo)
    scale = max(abs(lo), abs(hi))
    x = bound + sign * (Fraction(A) + Fraction(R) * Fraction(scale))
    if abs(x) > scale:
        x = (bound + sign * Fraction(A)) / (1 - Fraction(R))
    y = float(min(Fraction(MAX), max(-Fraction(MAX), x)))
    for _ in range(16):
        if not _passes(lo, y, hi):
            y = math.nextafter(y, -sign * math.inf)
        else:
            outside = math.nextafter(y, sign * math.inf)
            if not _passes(lo, outside, hi):
                return y
            y = outside
    pytest.fail('not a short-walk control')


def _check_boundaries(lo, hi, expected):
    with np.errstate(all='raise'):
        endpoints = objective._hard_accepted_measurement_bounds([lo], [hi])
        left, right = (float(x[0]) for x in endpoints)
        assert (left, right) == expected
        probes = [
            math.nextafter(left, -math.inf), left, right,
            math.nextafter(right, math.inf),
        ]
        status = objective._hard_row_status(lo, probes, hi)[0]
    want = [False, True, True, False]
    assert [_passes(lo, y, hi) for y in probes] == want
    assert [objective._hard_row_satisfied_scalar(lo, y, hi) for y in probes] == want
    np.testing.assert_array_equal(status, want)


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('lo,hi', STALLS + [
    (math.nextafter(A, 0.), A), (math.nextafter(A, math.inf), 2 * A),
    (A, math.nextafter(2 * A, math.inf)), (A, .125), (A + R, 1.),
])
def test_cancellation_plateau(lo, hi, sign, calls):
    left = _at_fixed_scale(lo, hi)
    if lo == hi == A:
        assert left.hex() == '-0x1.19fffffffffffp-86'
    right = _short_walk(lo, hi, 1)
    if sign < 0:
        lo, hi, left, right = -hi, -lo, -right, -left
    _check_boundaries(lo, hi, (left, right))
    assert len(calls) <= 2 * 82 + 4


@pytest.mark.parametrize('lo,hi', CONTROLS + [
    (-0., 0.), (-ETA, -ETA), (ETA, ETA), (-ETA, ETA),
    (-1., .25), (-.25, 1.), (-MAX, MAX), (MAX, MAX), (-MAX, -MAX),
    (math.nextafter(MAX, 0.), MAX), (-MAX, -math.nextafter(MAX, 0.)),
])
def test_short_walk_agreement(lo, hi):
    _check_boundaries(lo, hi, tuple(_short_walk(lo, hi, s) for s in (-1, 1)))


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('value', [
    math.nextafter(SWITCH, 0.), SWITCH, math.nextafter(SWITCH, math.inf),
])
def test_real_endpoint_crosses_scale_boundary(value, sign):
    # For a fixed value v > 0 the lower estimate reaches -v at 2v = A + Rv.
    bound = sign * value
    expected = tuple(_short_walk(bound, bound, s) for s in (-1, 1))
    _check_boundaries(bound, bound, expected)


@pytest.mark.parametrize('sign', [1, -1])
def test_changing_scale_can_accept_again_after_failure(sign):
    bound = sign * float.fromhex('-0x1.0ef33025bd46dp-41')
    jump = float.fromhex('0x1.24p-41')
    probes = [sign * (jump + i * math.ulp(jump)) for i in range(-3, 2)]
    # The rounded tolerance steps up just as the rounded gap stays flat.
    # A global bisection could jump over two rejected measurements.
    expected_status = [True, False, False, True, False]
    assert [_passes(bound, y, bound) for y in probes] == expected_status
    np.testing.assert_array_equal(
        objective._hard_row_status(bound, probes, bound)[0], expected_status,
    )
    expected = tuple(_short_walk(bound, bound, s) for s in (-1, 1))
    assert (expected[1] if sign > 0 else expected[0]) == probes[0]
    _check_boundaries(bound, bound, expected)


@pytest.mark.parametrize(
    'lo,hi', STALLS + [(-hi, -lo) for lo, hi in STALLS] + CONTROLS,
)
def test_problem_and_actual_admm_projection(lo, hi, monkeypatch, calls):
    obs = sep.resolve_separator_observations(UNIT, [(0, 1, .5)])
    model = sep.FitModel(feasible=(
        sep.FixedValue(lo) if lo == hi else sep.Interval(lo, hi)
    ))
    if (lo, hi) in CONTROLS:
        left, right = (_short_walk(lo, hi, s) for s in (-1, 1))
    elif lo > 0:
        left, right = _at_fixed_scale(lo, hi), _short_walk(lo, hi, 1)
    else:
        left, right = _short_walk(lo, hi, -1), -_at_fixed_scale(-hi, -lo)
    problem = sep.build_power_fit_problem(obs, model=model)
    assert len(calls) <= (6 if (lo, hi) in CONTROLS else 2 * 82)
    assert problem.hard_feasible and problem.hard_conflict is None
    np.testing.assert_array_equal(problem.bounds.measurement_lower, [lo])
    np.testing.assert_array_equal(problem.bounds.measurement_upper, [hi])
    # On a unit edge y = (1 + w0 - w1) / 2.
    np.testing.assert_array_equal(problem.bounds.difference_lower, [2 * left - 1])
    np.testing.assert_array_equal(problem.bounds.difference_upper, [2 * right - 1])

    original = solver._prox_measurement_objective
    projections = []

    def checked(*args, **kwargs):
        np.testing.assert_array_equal(kwargs['y_lo'], [left])
        np.testing.assert_array_equal(kwargs['y_hi'], [right])
        projected = original(*args, **kwargs)
        projections.append(float(projected[0]))
        return projected

    calls.clear()
    monkeypatch.setattr(solver, '_prox_measurement_objective', checked)
    fit = sep.fit_weights_from_separators(
        UNIT, obs, model=model, solver='admm', admm_max_iter=8,
    )
    assert fit.hard_feasible and fit.conflict is None
    assert fit.solver == 'admm' and len(projections) == fit.n_iter > 0
    assert projections == [min(.5, right)] * fit.n_iter
    assert fit.status == 'optimal' and fit.converged
    assert fit.objective.hard_constraints_satisfied
    assert _passes(lo, float(fit.predicted[0]), hi)
