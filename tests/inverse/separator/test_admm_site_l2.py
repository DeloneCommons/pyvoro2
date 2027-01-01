"""Fixed-result and actual ADMM iterate checks for #242."""

import copy
from dataclasses import replace
from fractions import Fraction as Q
import math
import pickle
import sys
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import _quadratic as quad, solver
from pyvoro2.inverse.separator._identity import _row_ids, _source_identity


ETA = 2.**-1074
M = sys.float_info.max
IDS = [2**53 + 1, 2**53 + 3]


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


def _fit(p, backend='dense', *, solver='admm', **options):
    return sep.fit_weights_from_separators(
        _source_identity(p.constraints).points, p.constraints, model=p.model,
        solver=solver, linear_backend=backend, connectivity_check='diagnose', **options,
    )


def _build(obs, lam, ref=None, **terms):
    model = sep.FitModel(regularization=sep.L2Regularization(lam, ref), **terms)
    return sep.build_power_fit_problem(obs, model=model.bind(obs))


def _line(n, rows, **options):
    return sep.resolve_separator_observations(
        [(k, 0.) for k in range(n)], rows, allow_empty=True, **options,
    )


def _refused(fit):
    assert fit.status == 'numerical_failure' and not fit.converged
    assert fit.weights is fit.radii is fit.objective is fit.weight_shift is None


@pytest.mark.parametrize('lam', [ETA, 1.e-17])
def test_actual_weight_steps_remove_a_common_factor_bias(monkeypatch, lam):
    # The factor has the correct contrast but adds one to the centered unknowns.
    # This common bias alone would pass C1 at both weak strengths.
    make = solver._admm_weight_system
    steps = []
    solve = quad.QuadraticWeightSystem.solve

    def biased_system(*args):
        system = make(*args)
        p = system.prepared
        assert p.lambda_regularize == lam

        class BiasedFactor:
            def solve(self, rhs):
                return np.ldexp([1.125, .875], -p.variable_exponent)

        system.factor = BiasedFactor()
        return system

    def trace(system, target):
        weights = solve(system, target)
        steps.append(weights.copy())
        return weights

    monkeypatch.setattr(solver, '_admm_weight_system', biased_system)
    monkeypatch.setattr(quad.QuadraticWeightSystem, 'solve', trace)
    points = [(k, 0.) for k in range(3)]
    box = planar.Box(((-1., 3.), (-1., 1.)))
    obs = _line(3, [(0, 1, .5), (0, 1, .75)], confidence=[4., 4.])
    ref = [1., 3., 2.]
    for strengths in (None, [lam]*3, [lam, lam, 1.]):
        steps.clear()
        if strengths is None:
            model = sep.FitModel(regularization=sep.L2Regularization(lam, ref))
            fit = sep.fit_weights_from_separators(
                points, obs, model=model, solver='admm', admm_rho=4.,
                connectivity_check='none',
            )
        else:
            fit = _fit(_build(obs, strengths, ref), admm_rho=4.)
        assert fit.is_optimal and fit.n_iter == len(steps) > 1
        np.testing.assert_array_equal(steps, [[2.125, 1.875]]*len(steps))
        np.testing.assert_array_equal(fit.weights, [2.125, 1.875, 2.])
        cells = planar.compute(points, domain=box, mode='power', weights=fit.weights)
        xs = [v[0] for c in cells.to_cells() if c['id'] == 1 for v in c['vertices']]
        np.testing.assert_allclose([min(xs), max(xs)], [.625, 1.4375],
                                   rtol=0., atol=1.e-14)
    # The same operation can round away the entire contrast. Reject that output.
    steps.clear()
    fit = _fit(_build(obs, [lam]*3, [2.**55]*3), admm_rho=4.)
    assert fit.n_iter == len(steps) > 0
    np.testing.assert_array_equal(steps, 2.**55)
    _refused(fit)


@pytest.mark.parametrize('n, m', [(17, 16), (2, 257), (2, 4097)])
def test_attainable_zero_after_a_real_step(backend, n, m):
    for partial in (False, True):
        if partial and m > 4096:
            continue
        t = .1 if partial else .05
        rows = [(1, 0, t)]*(m-n+2) + [(k, k+1, .5) for k in range(1, n-1)]
        obs = _line(n, rows, confidence=[4.]*m)
        ref = [1.] + ([0.] if partial else [.1])*(n-1)
        if partial:
            fit = _fit(_build(obs, [1.] + [0.]*(n-1), ref), backend)
        else:
            model = sep.FitModel(regularization=sep.L2Regularization(1., ref))
            fit = sep.fit_weights_from_separators(
                [(k, 0.) for k in range(n)], obs, model=model, solver='admm',
                linear_backend=backend,
            )
        assert fit.is_optimal and fit.solver == 'admm' and fit.n_iter > 0
        assert fit.objective.total == 0.
        np.testing.assert_array_equal(fit.weights, [1.] + [2*t]*(n-1))
        assert Q(1, 2) + (Q(2*t)-1)/2 == Q(t)


def _images(lam, ref, *, variant='', confidence=(1., 1.), conflict=False,
            applicable=(True, True), penalties=()):
    box = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,)*3)
    points = [(.5, 1., 1.), (8.5, 1., 1.)]
    ids = IDS
    rows = [(IDS[0], IDS[1], .25, (s, 0, 0)) for s in (-2, -1)]
    lo, hi = (1.25, 1.30) if conflict else (1.05, 1.20)
    lower, upper, space = [.20, lo], [.30, hi], ['f', 'p']
    if variant == 'orientation':
        rows = [(j, i, 1.-t, (-s, 0, 0)) for i, j, t, (s, _, _) in rows]
        lower, upper = [1.-upper[0], 3.-upper[1]], [1.-lower[0], 3.-lower[1]]
    if variant in ('rows', 'sites_rows'):
        rows, space = rows[::-1], space[::-1]
        lower, upper = lower[::-1], upper[::-1]
        confidence, applicable = confidence[::-1], applicable[::-1]
    if variant in ('sites', 'sites_rows'):
        points, ids, lam, ref = points[::-1], ids[::-1], lam[::-1], ref[::-1]
    obs = sep.resolve_separator_observations(
        points, rows, domain=box, ids=ids, index_mode='id', confidence=confidence,
    )
    return _build(
        obs, lam, ref, mismatch=sep.SquaredLoss(space='p'), penalties=penalties,
        feasible=sep.Interval(lower, upper, space=space, applicable=applicable),
    )


def _hard_test(lo, y, hi):
    lo, y, hi = float(lo), float(y), float(hi)
    tol = 1.e-12 + 64 * 2.**-52 * max(abs(lo), abs(y), abs(hi))
    assert math.isfinite(y) and max(lo-y, y-hi, 0.) <= tol


CASES = [
    ((1., 0.), (0., 0.), (0., 12/5), 53/800),
    ((1., 0.), (3., -7.), (3., 27/5), 53/800),
    ((1., 3.), (0., 0.), (-27/20, 9/20), 527/400),
    ((3., 1.), (0., 0.), (-9/20, 27/20), 527/400),
    ((1/30, 1/10), (0., 0.), (-135/83, 45/83), 359/2656),
]


@pytest.mark.parametrize('lam, ref, ideal, cost', CASES)
def test_mixed_intervals_in_site_order(backend, lam, ref, ideal, cost):
    # For the two strong anchor pairs, rho=4 can stagnate one ulp outside
    # the hard predicate. Approach the active endpoint with rho=16 instead.
    rho = 16. if max(lam) == 3. else 4.
    for variant in ('', 'rows', 'orientation', 'sites', 'sites_rows'):
        p = _images(lam, ref, variant=variant)
        fit = _fit(p, backend, admm_rho=rho, admm_abs_tol=1.e-10,
                   admm_rel_tol=1.e-10, admm_max_iter=500)
        obs, hard = p.constraints, p.model.feasible
        assert fit.is_optimal and fit.solver == 'admm' and fit.n_iter > 0
        assert fit.model is p.model and fit.objective.hard_constraints_satisfied
        by_id = dict(zip(obs.ids.tolist(), fit.weights.tolist()))
        a, b = [by_id[k] for k in IDS]
        # Allow several 1e-10 residuals, amplified by inverse slopes up
        # to 8. This comparison never contributes slack to a hard test.
        np.testing.assert_allclose([a, b, a-b], [*ideal, ideal[0]-ideal[1]],
                                   atol=1.e-8, rtol=0.)
        z = Q(a) - Q(b)
        mismatch = ((Q(1, 2) + z/4)**2 + (Q(3, 4) + z*Q(1/6))**2)/2
        reg = sum(Q(l)*(Q(w)-Q(r))**2/2 for w, l, r in zip([a, b], lam, ref))
        assert abs(fit.objective.total-cost) < 1.e-8
        np.testing.assert_allclose(
            [fit.objective.mismatch, fit.objective.regularization,
             fit.objective.total, fit.objective.penalties_total],
            list(map(float, [mismatch, reg, mismatch+reg, 0.])),
            atol=2.e-15, rtol=0.,
        )
        records = fit.to_records(obs, use_ids=True)
        for k, row in enumerate(records):
            d = float(obs.distance[k])
            sign = 1 if row['site_i'] == IDS[0] else -1
            assert row['row_id'] == _row_ids(obs)[k]
            assert row['shift'] == tuple(obs.shifts[k])
            f = .5 + (.5/d**2)*sign*float(z)
            assert abs(fit.predicted[k]-f) < 1.e-15
            assert abs(fit.residuals[k]-(f-obs.target[k])) < 1.e-15
            pos = hard.space[k] == 'position'
            y = (fit.predicted_position if pos else fit.predicted_fraction)[k]
            _hard_test(hard.lower[k], y, hard.upper[k])
        assert fit.objective.hard_max_violation is None
        report = fit.to_report(obs, use_ids=True)
        assert report['weights'] == fit.weights.tolist()
        assert report['model']['sites']['ids'] == obs.ids.tolist()
        assert report['model']['sites']['regularization'] == {
            'kind': 'L2Regularization', 'scalar_strength': None,
            'strength': [lam[IDS.index(i)] for i in obs.ids.tolist()],
            'reference': [ref[IDS.index(i)] for i in obs.ids.tolist()],
        }
        assert [r['residual'] for r in report['fit_records']] == fit.residuals.tolist()


@pytest.mark.parametrize('lam, ref, expected', [
    ((1., 3.), (2., -1.), [[317/676, -331/676], [803/676, -493/676]]),
    ((1., 0.), (3., -7.), [[3., 345/61], [3., 3.]]),
])
def test_one_factor_and_first_two_iterates(monkeypatch, backend, lam, ref, expected):
    p = _images(lam, ref)
    block, = solver._fit_components(p)
    c = solver._admm_coordinates(p, block)
    slopes = np.array([1/8, 1/4, 1/6])
    beta = np.array([.5, 1., 1.5])
    np.testing.assert_array_equal(c.alpha, slopes)
    np.testing.assert_array_equal(c.beta, beta)
    np.testing.assert_array_equal(c.confidence, [0., 1., 1.])
    system = solver._admm_weight_system(
        c, p.regularization_reference, block.strength, 4., backend,
    )
    factor = system.factor
    for target, ideal in zip([beta/2, beta], expected):
        np.testing.assert_allclose(system.solve(target), ideal, rtol=0., atol=8.e-15)
        assert system.factor is factor

    # Eliminate translation. Each enabled coordinate contributes once,
    # including f0 without a mismatch. Only p0 and p1 enter the seed.
    def optimum(target, coeff):
        a, b = lam
        curvature = a*b/(a+b)
        z = (sum(coeff*slopes*(target-beta)) + curvature*(ref[0]-ref[1])) / (
            sum(coeff*slopes**2) + curvature
        )
        mean = (a*ref[0]+b*ref[1])/(a+b)
        return np.array([mean + b*z/(a+b), mean - a*z/(a+b)])

    steps = []
    solve = quad.QuadraticWeightSystem.solve

    def trace(self, target):
        weights = solve(self, target)
        steps.append((self.factor, target.copy(), weights.copy()))
        return weights

    monkeypatch.setattr(quad.QuadraticWeightSystem, 'solve', trace)
    fit = _fit(p, backend, admm_rho=4., admm_max_iter=2)
    assert fit.status == 'max_iter' and not fit.converged and fit.n_iter == 2
    assert len(steps) == 2 and steps[0][0] is steps[1][0]
    seed = optimum(beta/2, np.array([0., 1., 1.]))
    y = np.clip(beta + slopes*(seed[0]-seed[1]), *c.bounds.projection)
    u = np.zeros(3)
    for _, target, weights in steps:
        w = optimum(y-u, 4.)
        np.testing.assert_allclose(target, y-u, atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(weights, w, atol=2.e-14, rtol=0.)
        v = beta + slopes*(w[0]-w[1]) + u
        y = v.copy()
        y[1:] = (4*v[1:] + beta[1:]/2)/5
        y = np.clip(y, *c.bounds.projection)
        u = v-y
    np.testing.assert_array_equal(fit.weights, steps[-1][-1])


def test_disabled_and_shared_terms(backend):
    lam, ref = [1., 0.], [3., -M]
    soft = sep.SoftIntervalPenalty
    penalties = (
        soft(.1, .4, [1., 0.], space='f'), soft(.2, .4, [2., 0.], space='f'),
        soft(.1, .6, [1., 0.], space='p'), soft(-M, -M/2, 0., space='p'),
    )
    p = _images(lam, ref, confidence=(0., 1.), applicable=(False, True),
                penalties=penalties)
    component, = solver._fit_components(p)
    c = solver._admm_coordinates(p, component)
    # Two distinct units for row zero, with the two fraction terms sharing f0.
    np.testing.assert_array_equal(c.confidence, [0., 0., 1.])
    np.testing.assert_array_equal(c.alpha, [1/8, 1/4, 1/6])
    system = solver._admm_weight_system(
        c, p.regularization_reference, component.strength, 4., backend,
    )
    np.testing.assert_allclose(system.solve(c.beta/2), [3., 345/61],
                               atol=1.e-14, rtol=0.)
    fit = _fit(p, backend)
    assert fit.is_optimal and fit.weights[0] == 3.
    fraction = .5 + (3.-float(fit.weights[1]))/8
    assert .1 < fraction < .2
    np.testing.assert_allclose(
        [v for _, v in fit.objective.penalty_terms],
        [0., 2*(.2-fraction)**2, 0., 0.], atol=1.e-15, rtol=0.,
    )
    # No mismatch on the first row. Both hard rows still enter the same C2 graph.
    bad = _images(lam, ref, confidence=(0., 1.), conflict=True)
    conflict = _fit(bad, backend)
    assert conflict.status == 'infeasible_hard_constraints' and conflict.n_iter == 0
    assert conflict.conflict.constraint_indices == (0, 1)
    assert conflict.weights is None and conflict.model is bad.model
    report = conflict.to_report(bad.constraints)
    assert report['weights'] is report['objective_breakdown'] is None
    assert report['conflict']['constraint_indices'] == [0, 1]
    p = _images(lam, ref, confidence=(0., 1.), applicable=(False, False),
                penalties=penalties[-1:])
    block, = solver._fit_components(p)
    assert block.pure and block.rows.tolist() == [1]
    # The stored 1/6 is inexact and the ideal zero is not representable.
    for method in ('direct', 'admm'):
        _refused(_fit(p, backend, solver=method))


@pytest.mark.parametrize('hard', [False, True])
def test_bridge_removal_and_return_use_the_full_owner(backend, monkeypatch, hard):
    ref = [2., 0., -3., 8., 4., 11.]
    lam = [1.] + [0.]*5
    rows = [(0, 1, 1.), (1, 2, 0.), (3, 4, .75)]
    obs = _line(6, rows, confidence=[1., float(not hard), 1.])
    fixed = sep.FixedValue(0., applicable=[False, True, False]) if hard else None
    owner = _build(obs, lam, ref, feasible=fixed).model
    starts = []
    direct = solver._solve_component_direct

    def trace(*args, **kwargs):
        starts.append(len(args[6]))
        return direct(*args, **kwargs)

    monkeypatch.setattr(solver, '_solve_component_direct', trace)
    for bridge in (True, False, True):
        selected, model = owner._select([True, bridge, True])
        p = sep.build_power_fit_problem(selected, model=model)
        starts.clear()
        fit = _fit(p, backend, admm_rho=4., admm_abs_tol=1.e-11, admm_rel_tol=1.e-11)
        assert fit.is_optimal and fit.solver == 'admm' and fit.n_iter > 0
        assert starts == ([2] if hard and bridge else [2 + int(bridge), 2])
        assert not fit.connectivity.offsets_identified_in_objective
        assert fit.objective.hard_constraints_satisfied
        expected = [2., 1., 2. if bridge else -3., 6.25, 5.75, 11.]
        np.testing.assert_allclose(fit.weights, expected, rtol=0., atol=1.e-9)
        np.testing.assert_array_equal(fit.weights[3:], expected[3:])
        if hard and bridge:
            _hard_test(0., fit.predicted[1], 0.)
            assert .5 + (1.-ref[2])/2 == 2.5
        else:
            assert fit.objective.total == 0.
            np.testing.assert_array_equal(fit.weights, expected)
            np.testing.assert_array_equal(
                _fit(p, backend, solver='direct').weights, expected,
            )


def test_optional_failure_and_required_failure(backend, monkeypatch):
    obs = _line(2, [(0, 1, .5), (0, 1, .75)], confidence=[4., 4.])
    p = _build(obs, [ETA, 0.], [1., -M])

    def fail(*args, **kwargs):
        raise quad.QuadraticNumericalError('injected failure')

    monkeypatch.setattr(solver, '_solve_component_direct', fail)
    fit = _fit(p, backend, admm_rho=4.)
    assert fit.is_optimal and fit.n_iter > 1
    np.testing.assert_allclose(fit.weights, [1., .75], rtol=0., atol=1.e-7)
    solve = quad.QuadraticWeightSystem.solve
    calls = []

    def fail_second(self, target):
        if calls:
            fail()
        calls.append(self.factor)
        return solve(self, target)

    monkeypatch.setattr(quad.QuadraticWeightSystem, 'solve', fail_second)
    fit = _fit(p, backend, admm_rho=4.)
    _refused(fit)
    assert fit.status_detail == 'injected failure' and fit.n_iter == 1
    assert fit.model is p.model and fit.linear_backend == backend
    report = fit.to_report(obs)
    assert report['weights'] is report['radii'] is report['objective_breakdown'] is None
    assert report['summary']['status'] == 'numerical_failure'

    def unexpected(*args, **kwargs):
        raise TypeError('programming error')

    monkeypatch.setattr(solver, '_solve_component_direct', unexpected)
    with pytest.raises(TypeError, match='programming error'):
        _fit(p, backend)


@pytest.mark.parametrize('ref', [None, [0., 0.]])
def test_empty_result_and_trial_keep_input_form(ref):
    obs = _line(2, [])
    p = _build(obs, [1., 1.], ref)
    for method in ('direct', 'admm'):
        fit = _fit(p, solver=method)
        assert fit.is_optimal and fit.solver == 'none' and fit.linear_backend is None
        assert fit.n_iter == 0 and fit.model is p.model
        for other in (copy.copy(fit), copy.deepcopy(fit),
                      pickle.loads(pickle.dumps(fit)), replace(fit)):
            reg = other.model.regularization
            assert (reg.reference is None) == (ref is None)
            assert not reg.strength.flags.writeable
            assert other.to_records(obs) == ()
            assert other.to_report(obs) == fit.to_report(obs)
    trial = sep.build_power_fit_result(p, [0., 0.], status='trial', converged=False)
    assert trial.to_report(obs)['model'] == fit.to_report(obs)['model']
    assert trial.solver == 'external' and not trial.is_optimal


def test_pure_component_is_not_certified_by_its_neighbor(backend):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (1.25, 0.), (2., 0.), (3., 0.)],
        [(0, 1, .75), (2, 3, 2.**20+.5), (2, 3, -2.**20+.5)],
        confidence=[4., 1., 1.],
    )
    p = _build(obs, [1., 0., 1., 0.], [1., 0., 2., 0.],
               feasible=sep.FixedValue(.5, applicable=[False, True, True]))
    # The first block's zero requires an odd denominator. The other
    # block contributes 2**40 even at its exact constrained optimum.
    assert p.alpha[0] == .32
    assert (Q(1, 4)/Q(.32)).denominator % 2 == 1
    assert p.evaluate_objective([1., 1.-.25/.32, 2., 2.]) == 2.**40
    fit = _fit(p, backend)
    _refused(fit)
    assert fit.n_iter > 0 and fit.hard_feasible and fit.conflict is None


@pytest.mark.parametrize('lam, eligible', [
    ([1., 0., 0.], False), ([1., 0., 2.], True), ([0.]*3, False),
])
def test_soft_bridge_and_warm_start_rank(backend, monkeypatch, lam, eligible):
    obs = _line(3, [(0, 1, .75), (1, 2, .5)], confidence=[4., 0.])
    p = _build(obs, lam, [1., -M, 0.],
               penalties=(sep.SoftIntervalPenalty(-1., 1., [0., 1.]),))
    calls = []
    direct = solver._solve_component_direct

    def trace(*args, **kwargs):
        calls.append(args[0].tolist())
        return direct(*args, **kwargs)

    monkeypatch.setattr(solver, '_solve_component_direct', trace)
    fit = _fit(p, backend)
    assert fit.is_optimal and fit.objective.penalties_total == 0.
    assert calls == ([[0]] if eligible else [])
    assert fit.connectivity.offsets_identified_in_objective is eligible
    if eligible:
        # Two anchors select a weighted mean. Only a sole anchor is exact.
        assert abs(fit.weights[0] + 2*fit.weights[2] - 1.) < 1.e-14
    else:
        assert fit.weights[0] == lam[0]
    assert abs(fit.weights[0]-fit.weights[1]-.5) < 1.e-5
    assert abs(fit.weights[2] - (0. if eligible else fit.weights[1])) < 1.e-12


def test_recovery_requires_a_valid_completed_candidate(backend, monkeypatch):
    n = 17
    obs = _line(n, [(1, 0, .1)] + [(k, k+1, .5) for k in range(1, n-1)])
    p = _build(obs, [1.] + [0.]*(n-1), [1.] + [-M]*(n-1))
    args = (obs.i, obs.j, p.alpha, p.beta, p.loss_target, p.confidence,
            p.regularization_reference, p.regularization_strength)
    exact = np.array([1.] + [.2]*(n-1))
    one_bit = exact.copy()
    one_bit[-1] = math.nextafter(.2, 1.)
    certify = quad.certify_quadratic_component_candidate
    np.testing.assert_array_equal(certify(*args, one_bit, backend=backend), exact)
    with pytest.raises(quad.QuadraticNumericalError):
        certify(*args, one_bit, backend=backend, allow_recovery=False)
    for invalid in (exact[:-1], np.full(n, np.nan), np.full(n, M)):
        with pytest.raises(quad.QuadraticNumericalError):
            certify(*args, invalid, backend=backend)

    def fail(*args, **kwargs):
        raise quad.QuadraticNumericalError('failed factor')

    monkeypatch.setattr(solver, '_solve_component_direct', fail)
    exhausted = _fit(p, backend, admm_max_iter=1)
    assert exhausted.status == 'max_iter' and exhausted.n_iter == 1
    assert exhausted.objective.total > 0. and not exhausted.converged
    assert np.isfinite(exhausted.weights).all()
    monkeypatch.setattr(quad, '_make_factor', fail)
    failure = _fit(p, backend)
    _refused(failure)
    assert failure.n_iter == 0 and failure.status_detail == 'failed factor'


def test_sparse_weight_steps_do_not_build_a_dense_site_matrix(monkeypatch):
    sparse = pytest.importorskip('scipy.sparse')
    n = 1025
    obs = _line(n, [(k, k+1, .5) for k in range(n-1)])
    lam = np.arange(n) % 3
    p = _build(obs, lam, np.where(lam > 0, 1., -M))

    def no_dense(*args, **kwargs):
        pytest.fail('unexpected dense site matrix')

    monkeypatch.setattr(quad._PreparedQuadratic, 'dense_design', no_dense)
    monkeypatch.setattr(sparse.csc_matrix, 'toarray', no_dense)
    monkeypatch.setattr(sparse.csr_matrix, 'toarray', no_dense)
    monkeypatch.setattr(np.linalg, 'solve', no_dense)
    fit = _fit(p, 'sparse')
    assert fit.is_optimal and fit.n_iter == 1 and fit.solver == 'admm'
    np.testing.assert_array_equal(fit.weights, 1.)


def test_scalar_and_constant_vector_terminal_states(backend):
    obs = _line(3, [(0, 1, .5), (0, 1, .75)], confidence=[4., 4.])
    for lam, ref, budget, status in (
        (1., [1., 3., 7.], 200, 'optimal'),
        (1., [1., 3., 7.], 1, 'max_iter'),
        (0., [2.**55, 2.**55, 7.], 200, 'numerical_failure'),
    ):
        model = sep.FitModel(regularization=sep.L2Regularization(lam, ref))
        options = dict(admm_max_iter=budget, admm_rho=4.)
        scalar = sep.fit_weights_from_separators(
            [(k, 0.) for k in range(3)], obs, model=model, solver='admm',
            linear_backend=backend, connectivity_check='diagnose', **options,
        )
        vector = _fit(_build(obs, [lam]*3, ref), backend, **options)
        assert vector.status == scalar.status == status
        assert vector.solver_termination == scalar.solver_termination
        assert vector.objective == scalar.objective
        np.testing.assert_array_equal(vector.weights, scalar.weights)


def test_equal_working_maps_still_have_distinct_units(backend):
    obs = _line(2, [(0, 1, .5)], confidence=[0.])
    p = _build(obs, [1., 3.], feasible=sep.Interval(0., 1., space='f'),
               penalties=(sep.SoftIntervalPenalty(0., 1., 1., space='p'),))
    block, = solver._fit_components(p)
    c = solver._admm_coordinates(p, block)
    np.testing.assert_array_equal(c.alpha, [.5, .5])
    np.testing.assert_array_equal(c.beta, [.5, .5])
    np.testing.assert_array_equal(c.position, [False, True])
    assert len(c.unit_blocks) == 2
    system = solver._admm_weight_system(
        c, p.regularization_reference, block.strength, 4., backend,
    )
    # Two coordinates give contrast curvature 2, the site term gives 3/4.
    np.testing.assert_allclose(system.solve([.5, 1.]), [3/11, -1/11],
                               atol=1.e-15, rtol=0.)


def test_zero_proof_uses_source_operands_even_if_the_check_design_loses_l2():
    args = ([0], [1], [M], [.5], [.5], [M], [0., 0.], 1.)
    with pytest.raises(quad.QuadraticNumericalError, match='L2 curvature'):
        quad._prepare_quadratic(*args)
    certify = quad.certify_quadratic_component_candidate
    w = certify(*args, np.ones(2), backend='dense')
    np.testing.assert_array_equal(w, 0.)
    np.testing.assert_array_equal(
        certify(*args, w, backend='dense', allow_recovery=False), w,
    )
    with pytest.raises(quad.QuadraticNumericalError):
        certify(*args, np.ones(2), backend='dense', allow_recovery=False)
    with pytest.raises(ValueError, match='mask'):
        certify(*args, np.ma.array(w, mask=[True, False]), backend='dense')
