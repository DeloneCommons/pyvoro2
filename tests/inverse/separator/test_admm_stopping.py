"""ADMM stopping on the original working inputs, including range boundaries."""

from fractions import Fraction as Q
import math
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import _admm_stopping, problem, solver


H = 2.**1023
Q_STEP = 2.**-22
CASES = ('dual_overflow', 'primal_overflow', 'cancellation')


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


def _squared(values):
    return sum(Q(v)**2 for v in values)


def _passes(x, scale, count, atol, rtol):
    # Isolate sqrt(x) - sqrt(a) before squaring. This keeps the oracle
    # independent of the production comparison of x - a - b with 2 sqrt(ab).
    a, b = count * Q(atol)**2, scale * Q(rtol)**2
    return x <= a or x + a <= b or (x + a - b)**2 <= 4*x*a


def _primal(g, y, r, atol, rtol):
    return _passes(_squared(r), max(_squared(g), _squared(y)), len(r), atol, rtol)


def _dual(c, n, rho, y, previous, u, atol, rtol):
    s, t = [Q(0)]*n, [Q(0)]*n
    for i, j, a, new, old, v in zip(c.i, c.j, c.alpha, y, previous, u):
        for k, sign in ((i, 1), (j, -1)):
            factor = sign * Q(rho) * Q(a)
            s[k] += factor * (Q(new) - Q(old))
            t[k] += factor * Q(v)
    assert sum(s) == sum(t) == 0
    return _passes(_squared(s), _squared(t), n, atol, rtol)


def _mixed(case, backend, budget=1, variant='both'):
    soft = sep.SoftIntervalPenalty
    h = H / 2 if variant == 'half' else H
    if case == 'dual_overflow':
        a = 262144.5
        d, count, rho, lam, w = .25, 1, h, h, 16384.
        terms = (soft(a + 13/64, a + 1, h/2, space='f'),
                 soft(a/4 + 13/16, a/4 + 1, h/2, space='p'))
    elif case == 'primal_overflow':
        rho = 2.**-1021
        d, count, lam, w = .75, 2, rho, h*(63/64)
        terms = (soft(0., h*(25/16), rho/2, space='f'),
                 soft(h*1.5, h*(13/8), rho, space='p'))
    else:
        d, count, rho, lam, w = 2.5, 1, 2.**80, 0., 0.
        terms = (soft(.5 + 5*Q_STEP*(1 + 2.**-11), .6, 1024*rho, space='f'),
                 soft(1., 1.25 - 4*Q_STEP, rho/2, space='p'))
    if variant in ('f', 'p'):
        terms = (terms[int(variant == 'p')],)
    obs = sep.resolve_separator_observations(
        [(0., 0.), (d, 0.)], [(0, 1, .5)]*count, confidence=[0.]*count,
    )
    model = sep.FitModel(
        penalties=terms, regularization=sep.L2Regularization(lam, [w, -w]),
    ).bind(obs)
    return solver._fit_power_weights_resolved(
        problem._assemble_power_fit_problem(model), solver='admm',
        linear_backend=backend, r_min=0.,
        weight_shift=None, connectivity_check='none', admm_rho=rho,
        admm_max_iter=budget, admm_abs_tol=1.e-6, admm_rel_tol=1.e-5,
    )


def _exhausted(result, backend, steps):
    assert result.status == 'max_iter' and not result.converged
    assert result.solver == 'admm' and result.linear_backend == backend
    assert result.n_iter == steps and result.hard_feasible and result.conflict is None
    assert np.isfinite(result.weights).all() and math.isfinite(result.objective.total)
    assert sum('max_iter' in note for note in result.warnings) == 1


@pytest.mark.parametrize('case', CASES)
def test_mixed_first_iterate_is_usable_but_not_converged(case, backend):
    result = _mixed(case, backend)
    _exhausted(result, backend, 1)
    w = dict(dual_overflow=16384., primal_overflow=H*(63/64), cancellation=0.)[case]
    np.testing.assert_allclose(result.weights, [w, -w], rtol=1.e-14, atol=0.)


@pytest.mark.parametrize('case', CASES[:2])
@pytest.mark.parametrize('variant', ['f', 'p', 'half'])
def test_one_unit_and_half_scale_controls(case, variant, backend):
    _exhausted(_mixed(case, backend, variant=variant), backend, 1)


@pytest.mark.parametrize('case', CASES)
def test_public_scalar_first_iterate(case, backend):
    domain = None
    regularization = sep.L2Regularization()
    if case == 'dual_overflow':
        rho, target = 1., 262144.5
        points = [(0., 0.), (2.**-512, 0.)]
        rows, confidence = [(0, 1, target)], [1.]
        term = sep.SoftIntervalPenalty(target + 39/8, target + 6, .5)
        expected = [0., -(target - .5)]
    elif case == 'primal_overflow':
        rho, w = 2.**-1060, 3.5e307
        points = [(0., 0.), (.5, 0.)]
        rows, confidence = [(0, 1, .5)]*2, [0., 0.]
        term = sep.SoftIntervalPenalty(0., 1., rho/2)
        regularization = sep.L2Regularization(rho, [w, -w])
        expected = [w, -w]
    else:
        rho = 2.**80
        domain = pv.OrthorhombicCell(
            ((0., 1.), (0., .5), (0., 1.)), periodic=(True,)*3,
        )
        points = [(0., 0., 0.), (2.5, 0., 0.)]
        rows = [(0, 1, .5, (0, 0, 0)), (1, 0, .5, (1, -1, 0))]
        confidence = [0., 3*rho]
        term = sep.SoftIntervalPenalty(.5 + 10*Q_STEP, .6, rho/2)
        expected = [0., 0.]
    obs = sep.resolve_separator_observations(
        points, rows, confidence=confidence, domain=domain,
    )
    if case == 'cancellation':
        np.testing.assert_array_equal(obs.distance2, [6.25, 2.5])
    model = sep.FitModel(penalties=(term,), regularization=regularization)
    result = sep.fit_weights_from_separators(
        points, obs, domain=domain, model=model.bind(obs), solver='admm',
        linear_backend=backend, admm_rho=rho, admm_max_iter=1,
    )
    if (
        case == 'primal_overflow' and backend == 'dense'
        and np.geterr()['under'] == 'raise' and result.status == 'numerical_failure'
    ):
        # Some dense QR builds fail before the first weight update.
        assert 'underflow' in result.status_detail and result.n_iter == 0
        assert not result.converged and result.weights is None
        return
    _exhausted(result, backend, 1)
    weights = result.weights * H if case == 'dual_overflow' else result.weights
    np.testing.assert_allclose(weights, expected, rtol=1.e-14, atol=0.)


@pytest.mark.parametrize('case', CASES)
def test_mixed_checks_use_actual_iterates_through_termination(
    case, backend, monkeypatch,
):
    # Observe the real weight and prox updates. Check both decisions against
    # rational arithmetic, including the final recheck after a gauge shift.
    primal, dual = solver._primal_converged, solver._dual_converged
    solve = solver.QuadraticWeightSystem.solve
    primal_checks, dual_checks = [], []
    first = {}
    if case == 'dual_overflow':
        start = np.array([262144.5, 65536.125])
        move = np.array([13/128, 13/32])
    elif case == 'primal_overflow':
        start = H * np.array([7/4, 21/16]*2)
        move = H * np.array([-3/32, 1/8]*2)
    else:
        start = np.array([.5, 1.25])
        move = Q_STEP * np.array([5., -2.])

    def observe_weights(system, target):
        weights = solve(system, target)
        if not first:
            first['weights'] = list(map(Q, weights))
        return weights

    def check_primal(blocks, g, y, r, atol, rtol):
        expected = [_primal(g[b], y[b], r[b], atol, rtol) for b in blocks]
        if not primal_checks:
            assert expected == [case != 'primal_overflow']*2
            np.testing.assert_allclose(g, start, atol=0., rtol=1.e-14)
            first['residual'] = r.copy()
            for block, passed in zip(blocks, expected):
                assert primal((block,), g, y, r, atol, rtol) == passed
        result = primal(blocks, g, y, r, atol, rtol)
        assert result == all(expected)
        primal_checks.append(result)
        return result

    def check_dual(c, n, rho, y, previous, u, atol, rtol):
        expected = _dual(c, n, rho, y, previous, u, atol, rtol)
        if not dual_checks:
            assert expected == (case == 'primal_overflow')
            np.testing.assert_allclose(previous, start, atol=0., rtol=1.e-14)
            np.testing.assert_allclose(y, start + move, atol=0., rtol=1.e-14)
            # A last-bit change in a weight can be large relative to the
            # residual. Use the actual weight update and the full affine map.
            w = first['weights']
            first['expected'] = [
                float(Q(b) + Q(a)*(w[i] - w[j]) - Q(v))
                for i, j, a, b, v in zip(c.i, c.j, c.alpha, c.beta, y)
            ]
            np.testing.assert_array_equal(u, first['expected'])
        result = dual(c, n, rho, y, previous, u, atol, rtol)
        assert result == expected
        dual_checks.append(result)
        return result

    monkeypatch.setattr(solver.QuadraticWeightSystem, 'solve', observe_weights)
    monkeypatch.setattr(solver, '_primal_converged', check_primal)
    monkeypatch.setattr(solver, '_dual_converged', check_dual)
    fit = _mixed(case, backend, budget=64)
    np.testing.assert_array_equal(first['residual'], first['expected'])
    assert 1 < fit.n_iter == len(dual_checks) <= 64
    assert len(primal_checks) >= fit.n_iter
    decisions = [p and d for p, d in zip(primal_checks, dual_checks)]
    assert not any(decisions[:-1])
    if fit.is_optimal:
        assert fit.converged and decisions[-1] and primal_checks[-1]
    elif fit.status == 'max_iter':
        assert not decisions[-1]
        _exhausted(fit, backend, 64)
    else:
        assert fit.status == 'numerical_failure' and not fit.converged
        assert fit.status_detail and fit.weights is fit.objective is None
        assert fit.hard_feasible and fit.conflict is None


def _graph(i, j, alpha):
    return SimpleNamespace(
        i=np.array(i), j=np.array(j), alpha=np.array(alpha, dtype=float),
    )


@pytest.mark.parametrize('scale', [1., 2.**1022, 2.**-1072])
def test_both_checks_on_either_side_of_exact_equality(scale):
    # sqrt(2)*2a = sqrt(2)*a + .5*sqrt(2)*2a. A rounded sum of
    # tolerances can spuriously accept the predecessor of a.
    g = np.full(2, 2*scale)
    zeros = np.zeros(2)
    c = _graph([0], [1], [1.])
    for atol, expected in ((math.nextafter(scale, 0.), False), (scale, True),
                           (math.nextafter(scale, math.inf), True)):
        assert _primal(g, zeros, g, atol, .5) == expected
        actual = solver._primal_converged((slice(None),), g, zeros, g, atol, .5)
        assert actual == expected
        args = c, 2, 1., g[:1], zeros[:1], g[:1], atol, .5
        assert _dual(*args) == expected
        assert solver._dual_converged(*args) == expected


@pytest.mark.parametrize('rtol, expected', [(.5, False), (1., True), (2., True)])
def test_primal_unrepresentable_norm_on_both_sides(rtol, expected):
    g = np.full(2, 1.5*H)
    y = np.zeros(2)
    assert _primal(g, y, g, 1., rtol) == expected
    assert solver._primal_converged((slice(None),), g, y, g, 1., rtol) == expected


def test_tiny_square_decides_an_apparent_tie():
    g = np.array([1., math.ulp(0.), 0., 0.])
    # The residual and the reference norm coincide. Only a norm <= 1 passes.
    for expected in (False, True):
        assert _primal(g, np.zeros(4), g, .25, .5) == expected
        actual = solver._primal_converged((slice(None),), g, np.zeros(4), g, .25, .5)
        assert actual == expected
        g[1] = 0.


def _check_dual(c, n, rho, y, previous, u, atol, rtol, expected):
    args = c, n, rho, np.array(y), np.array(previous), np.array(u), atol, rtol
    assert _dual(*args) == expected
    assert solver._dual_converged(*args) == expected


@pytest.mark.parametrize('alpha, rho, y, previous, u, atol, rtol, expected', [
    # Both norms exceed binary64. The large relative term can be decisive.
    (1., H, 1.625, 0., 4., 1., .5, True),
    (1., H, 1.625, 0., 2., 1., .5, False),
    # Even the absolute term can exceed binary64.
    (1., H, 1.75, 0., 0., 1.5*H, 1., False),
    (1., H, 1.25, 0., 0., 1.5*H, 1., True),
    # A raw difference, product or summand can leave range on the way to
    # a finite result. The smallest allowed tolerances matter too.
    (.5, 1/H, 1.5*H, -1.5*H, 1.5*H, .75, 1., True),
    (.5, 1/H, 1.5*H, -1.5*H, 1.5*H, .5, 1., False),
    (H, 2.**-1022, 4., 0., 0., 7., 1., False),
    (2.**-800, 2.**800, 2.**-500, 0., 0., 2.**-501, 1., False),
    (.75, math.ulp(0.), 2., 0., 1., math.ulp(0.), .5, False),
    (.75, math.ulp(0.), 2., 0., 1., math.ulp(0.), 1., True),
])
def test_dual_range_including_valid_large_scale_passes(
    alpha, rho, y, previous, u, atol, rtol, expected,
):
    c = _graph([0], [1], [alpha])
    _check_dual(c, 2, rho, [y], [previous], [u], atol, rtol, expected)


def test_lost_product_bits_in_each_dual_vector():
    c = _graph([0, 0], [1, 1], [.08, .2])
    rho = 2.**80
    step = [5*Q_STEP, -2*Q_STEP]
    zero = [0., 0.]
    assert 5*.08 - 2*.2 == 0.
    assert (5*Q(.08) - 2*Q(.2)) * Q(rho) * Q(Q_STEP) == -4
    _check_dual(c, 2, rho, step, zero, zero, 1., .5, False)
    # The same two products in t allow a step of 16*.08 < .5*4.
    _check_dual(c, 2, rho, [16/rho, 0.], zero, step, 1.e-6, .5, True)


def test_cancelled_scaled_dual_cannot_inflate_the_tolerance():
    c = _graph([0]*5, [1]*5, [1.]*5)
    # A running sum can lose both units and give a spurious |t_i| of 2.
    # In fact t vanishes and |s_i| = 1 exceeds the absolute allowance.
    u = [2.**53, 1., 1., -2.**53, -2.]
    assert math.fsum(u) == 0.
    _check_dual(c, 2, 1., [1., 0., 0., 0., 0.], np.zeros(5), u, .5, 1., False)


@pytest.mark.parametrize('order', [np.arange(5), np.array([3, 0, 4, 2, 1])])
@pytest.mark.parametrize('reverse', [False, True])
def test_signed_circulation_and_unrounded_auxiliary_difference(order, reverse):
    # A triangle and a repeated pair cancel exactly at all four sites.
    # Subtracting the tiny old y first erases a unit after scaling by rho.
    i, j = np.array([0, 1, 2, 2, 3]), np.array([1, 2, 0, 3, 2])
    y = np.array([1., 1., 1., 3., 3.])
    previous = np.array([2.**-60, 0., 0., 0., 0.])
    if reverse:
        i[0], j[0] = j[0], i[0]
        y[0], previous[0] = -y[0], -previous[0]
    c = _graph(i[order], j[order], np.array([1., 1., 1., .25, .25])[order])
    y, previous = y[order], previous[order]
    np.testing.assert_array_equal(y - previous, y)
    _check_dual(c, 4, 2.**60, y, np.zeros(5), y, .5, 1., True)
    _check_dual(c, 4, 2.**60, y, previous, y, .5, 1., False)
    _check_dual(c, 4, 2.**60, y, previous, y, 1., 1., True)


def test_range_repair_uses_all_incident_rows_and_original_differences(monkeypatch):
    # The first two products individually overflow. Their net effect on
    # sites 0 and 1 is (-1, 1). The third edge changes the first site again.
    c = _graph([0, 1, 0, 2], [1, 0, 2, 3], [H, H, 1., 1.])
    y = [4., 4., .5, 0.]
    previous = [1/H, 0., 0., 0.]
    original = _admm_stopping._exact_sites
    repaired = []

    def observe(c, selected, values, old):
        repaired.append(np.flatnonzero(selected).tolist())
        return original(c, selected, values, old)

    monkeypatch.setattr(_admm_stopping, '_exact_sites', observe)
    # ||(-.5, 1, -.5, 0)|| = sqrt(1.5) lies between the two tolerances.
    for atol, expected in ((.5, False), (.65, True)):
        _check_dual(c, 4, 1., y, previous, np.zeros(4), atol, 1., expected)
    assert repaired == [[0, 1], [0, 1]]


def test_ordinary_balanced_cycle_keeps_the_vectorized_path(monkeypatch):
    def unexpected(*args):
        pytest.fail('the stopping decision is well separated')

    monkeypatch.setattr(_admm_stopping, '_exact_sites', unexpected)
    monkeypatch.setattr(_admm_stopping, '_exact_compare', unexpected)
    n = 1000
    i = np.arange(n)
    c = _graph(i, (i + 1) % n, np.full(n, .25))
    y, u = np.ones(n), np.full(n, -.5)
    previous = np.full(n, .5)
    assert solver._dual_converged(c, n, 1., y, previous, u, 1.e-6, 1.e-5)
    previous[0] = .25
    assert not solver._dual_converged(c, n, 1., y, previous, u, 1.e-6, 1.e-5)
    assert solver._primal_converged((slice(None),), y, y, np.zeros(n), 1.e-6, 1.e-5)
