"""Fixed fits with multiple working coordinates on the same observation."""

from dataclasses import replace
from fractions import Fraction as Q
import math
import pickle
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import solver
from pyvoro2.inverse.separator._admm_stopping import _dual_norms
from pyvoro2.inverse.separator._identity import _row_ids, _source_identity


POINTS = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
BOX = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
ROWS = [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))]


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


def _build(model):
    return sep.build_power_fit_problem(model._observations, model=model)


def _solve(model, backend='dense', **options):
    defaults = dict(
        r_min=0., weight_shift=None, solver='admm', linear_backend=backend,
        admm_max_iter=2000, admm_rho=1., admm_abs_tol=1.e-6, admm_rel_tol=1.e-5,
        connectivity_check='warn',
    )
    obs = model._observations
    return sep.fit_weights_from_separators(
        _source_identity(obs).points, obs, model=model, **(defaults | options),
    )


def _images(
    variant='hard', reverse=False, *, confidence=(1., 1.), applicable=(True, True),
):
    def order(a, b):
        return [b, a] if reverse else [a, b]

    if variant == 'boundary':
        confidence = (1., 27/32)
    obs = sep.resolve_separator_observations(
        POINTS, order(*ROWS), domain=BOX, measurement='f',
        confidence=order(*confidence),
    )
    lo, hi = (1.25, 1.30) if variant == 'conflict' else (1.05, 1.20)
    penalties = ()
    strength = .05 if variant == 'l2' else 0.
    if variant == 'soft':
        penalties = (sep.SoftIntervalPenalty(1.15, 1.25, order(0., 4.), space='p'),)
    if variant == 'boundary':
        strength = [1/16, 3/16]  # Stays in site order, even with two observations.
        penalties = (
            sep.ExponentialBoundaryPenalty(
                order(0., 1.), order(.5, 1.5), 1/8, order(1/32, 0.), 1/8, space='f',
            ),
            sep.ReciprocalBoundaryPenalty(
                order(0., .5), order(1., 1.25), 1/4, order(0., 3/2048), 1/16, space='p',
            ),
        )
    model = sep.FitModel(
        mismatch=sep.SquaredLoss(space='p'),
        feasible=sep.Interval(
            order(.20, lo), order(.30, hi), space=order('f', 'p'),
            applicable=order(*applicable),
        ),
        penalties=penalties,
        regularization=sep.L2Regularization(strength),
    ).bind(obs)
    return obs, model


def _admitted(lo, y, hi):
    # Independent binary64 test on the rounded prediction, without extra slack.
    lo, y, hi = float(lo), float(y), float(hi)
    gap = max(lo - y, y - hi, 0.)
    tolerance = 1.e-12 + 64 * 2.**-52 * max(abs(lo), abs(y), abs(hi))
    return math.isfinite(y) and gap <= tolerance


def _coordinates(built):
    component, = solver._fit_components(built)
    return solver._admm_coordinates(built, component)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('variant, ideal', [
    ('hard', Q(-12, 5)), ('soft', Q(-172, 75)), ('l2', Q(-180, 83)),
])
def test_two_image_fixed_solve(backend, variant, ideal, reverse):
    obs, owner = _images(variant, reverse)
    row_ids = _row_ids(obs)
    original = obs.to_records()
    built = _build(owner)
    assert built.constraints is obs and built.hard_conflict is None
    fit = _solve(owner, backend)
    assert fit.is_optimal and fit.converged, (fit.status, fit.status_detail)
    assert fit.linear_backend == backend and fit.solver == 'admm' and fit.n_iter > 0
    assert fit.objective.hard_constraints_satisfied and fit.conflict is None
    z = float(fit.weights[0]) - float(fit.weights[1])
    # Minimize in the contrast. The first lower bound is active in the
    # hard-only variant. The soft optimum lies below the preferred interval.
    strength = 4 if variant == 'soft' else 0
    lam = Q(1, 20) if variant == 'l2' else Q(0)
    a = Q(13, 144) + 2*strength*Q(1, 36) + lam/2
    b = -Q(1, 4) + 2*strength*Q(1, 6)*(Q('1.15') - Q('1.5'))
    assert min(-Q(9, 5), max(-Q(12, 5), b/a)) == ideal
    # At the active bound the hard tolerance scales by 8. In the interior
    # allow for default primal errors of order 1e-5 in length, scaled by
    # the inverse working slopes (4 and 6) and the dual stopping tolerance.
    assert z == pytest.approx(float(ideal), abs=1.e-10 if variant == 'hard' else 1.e-4)
    if variant == 'hard':
        assert fit.objective.total == pytest.approx(53/800, abs=1.e-10)
    if variant == 'l2':
        np.testing.assert_allclose(fit.weights, [-90/83, 90/83], atol=5.e-5, rtol=0.)
    first, second = int(reverse), int(not reverse)
    assert _admitted(.20, built.predict_fraction(fit.weights)[first], .30)
    assert _admitted(1.05, built.predict_position(fit.weights)[second], 1.20)
    assert _admitted(.20, .5 + z/8, .30)
    assert _admitted(1.05, 1.5 + (1./6)*z, 1.20)
    mismatch = ((1. + z/4 - .5)**2 + (1.5 + z/6 - .75)**2)/2
    reg = sum(float(x)**2 for x in fit.weights)/40 if variant == 'l2' else 0.
    soft = 4 * (1.15 - (1.5 + z/6))**2 if variant == 'soft' else 0.
    assert fit.objective.mismatch == pytest.approx(mismatch, abs=1.e-15)
    assert fit.objective.penalties_total == pytest.approx(soft, abs=1.e-15)
    assert fit.objective.regularization == pytest.approx(reg, abs=1.e-15)
    assert fit.objective.total == pytest.approx(mismatch + soft + reg, abs=1.e-15)
    assert built.evaluate_objective(fit.weights) == fit.objective.total
    np.testing.assert_array_equal(fit.target, [.25, .25])
    np.testing.assert_array_equal(fit.predicted, fit.predicted_fraction)
    assert obs.to_records() == original and _row_ids(obs) == row_ids
    coords = _coordinates(built)
    assert sorted(zip(coords.fit_rows, coords.position)) == sorted([
        (first, False), (first, True), (second, True),
    ])
    np.testing.assert_array_equal(coords.confidence, coords.position.astype(float))
    np.testing.assert_array_equal(
        coords.target[coords.position], obs.target_position,
    )
    np.testing.assert_array_equal(coords.fit_rows[coords.bounds.coordinates], [0, 1])
    assert coords.bounds.projection[1][coords.bounds.coordinates[second]] == (
        1.200000000001017
    )
    assert fit.objective.hard_max_violation is None
    assert fit.objective.hard_max_tolerance is None
    assert {s.space for s in fit.objective.hard_by_space} == {'fraction', 'position'}
    report = sep.build_fit_report(fit, obs)
    assert report['model']['row_ids'] == list(row_ids)
    assert report['objective_breakdown']['hard_max_violation'] is None
    assert report['model']['mismatch']['target'] == obs.target_position.tolist()


TIGHT = dict(admm_abs_tol=1.e-10, admm_rel_tol=1.e-10, connectivity_check='diagnose')


def _check_boundary_costs(parts, expected, tolerance):
    assert parts.hard_constraints_satisfied
    assert [row.space for row in parts.hard_by_space] == ['fraction', 'position']
    assert all(row.satisfied and row.max_violation == 0. for row in parts.hard_by_space)
    names, costs = zip(*parts.penalty_terms)
    assert names == ('ExponentialBoundaryPenalty', 'ReciprocalBoundaryPenalty')
    np.testing.assert_allclose(
        [parts.mismatch, *costs, parts.regularization], expected,
        atol=tolerance, rtol=0.,
    )
    assert parts.total == pytest.approx(math.fsum(expected), abs=tolerance, rel=0.)


def test_boundary_minimum_and_trial_on_two_images(backend):
    obs, owner = _images('boundary')
    built = _build(owner)
    c = _coordinates(built)
    assert list(zip(c.fit_rows, c.position)) == [(0, False), (0, True), (1, True)]
    np.testing.assert_array_equal(c.alpha, [1/8, 1/4, 1/6])
    np.testing.assert_array_equal(c.confidence, [0., 1., 27/32])
    np.testing.assert_array_equal(c.target, [0., .5, .75])
    np.testing.assert_array_equal(c.bounds.coordinates, [0, 2])
    groups = [(rows.tolist(), [p.kind for p in spec.objective.penalties])
              for rows, spec in c.groups]
    assert groups == [([0], ['exponential']), ([2], ['reciprocal'])]
    # Eliminating the offset gives w=(3z/4,-z/4), R=3z^2/128. At z=-2
    # the four slopes are (15, 0, 9, -24)/256, with both bounds slack.
    optimum = [75/1024, 1/(16*math.e), 3/256, 3/32]
    weights = [-1.5, .5]
    _check_boundary_costs(built.objective_breakdown(weights), optimum, 2.e-15)
    fit = _solve(owner, backend, **TIGHT)
    assert fit.is_optimal and fit.linear_backend == backend
    # Allow for the 1e-10 residual tests, inverse slopes up to 8 and
    # contrast curvature >= 17/128 from mismatch and the reduced L2 alone.
    np.testing.assert_allclose(fit.weights, weights, rtol=0., atol=5.e-9)
    _check_boundary_costs(fit.objective, optimum, 1.e-9)
    assert fit.objective.total == pytest.approx(183/1024 + 1/(16*math.e), abs=2.e-15)
    assert fit.measurement == 'fraction' and fit.hard_feasible and fit.conflict is None
    np.testing.assert_array_equal(fit.target, [.25, .25])
    np.testing.assert_array_equal(fit.used_shifts, obs.shifts)
    np.testing.assert_array_equal(fit.observation_view(obs).confidence, [1., 27/32])
    np.testing.assert_allclose(fit.predicted, [.25, 7/18], rtol=0., atol=1.e-9)
    np.testing.assert_allclose(fit.residuals, [0., 5/36], rtol=0., atol=1.e-9)
    assert _row_ids(fit.model._observations) == _row_ids(obs)
    trial = sep.build_power_fit_result(
        built, [-27/16, 9/16], status='trial', converged=False,
        canonicalize_gauge=False,
    )
    _check_boundary_costs(trial.objective, [
        251/4096, (math.exp(-3/4) + math.exp(-5/4))/32, 3/512, 243/2048,
    ], 2.e-15)


def _bisect(derivative, lo, hi):
    assert derivative(lo) < 0. < derivative(hi)
    for _ in range(60):
        middle = (lo + hi)/2
        if derivative(middle) < 0.:
            lo = middle
        else:
            hi = middle
    return (lo + hi)/2


def test_each_boundary_moves_the_solution(backend):
    _, owner = _images('boundary')
    exponential, reciprocal = owner.penalties

    def derivative(z):
        # Throughout this bracket the B upper distance lies between
        # epsilon and margin. Only the A exponential interval moves.
        u = z + 2 + 1/4
        return (
            (.5 + z/4)/4 + (27/32)*(.75 + z/6)/6 + 3*z/64
            + (math.exp(u-1) - math.exp(-u-1))/32
            + (3/2048)/(6*(-1/4-z/6)**2)
        )

    root = _bisect(derivative, -2.1, -2.)
    assert root == pytest.approx(-2.020093976540578, rel=0., abs=1.e-15)
    moved = replace(exponential, lower=[-1/32, 1.], upper=[15/32, 1.5])
    disabled = replace(reciprocal, strength=[0., 0.])
    for terms, z in (((moved, reciprocal), root), ((exponential, disabled), -9/5)):
        fit = _solve(replace(owner, penalties=terms), backend, **TIGHT)
        assert fit.is_optimal and fit.objective.hard_constraints_satisfied
        np.testing.assert_allclose(fit.weights, [3*z/4, -z/4], rtol=0., atol=5.e-9)
        assert _admitted(1.05, fit.predicted_position[1], 1.20)


def test_permuting_boundary_rows_keeps_site_order():
    original = _solve(_images('boundary')[1], **TIGHT)
    permuted = _solve(_images('boundary', reverse=True)[1], **TIGHT)
    assert original.is_optimal and permuted.is_optimal
    np.testing.assert_array_equal(permuted.model.regularization.strength, [1/16, 3/16])
    np.testing.assert_allclose(permuted.weights, original.weights, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(permuted.residuals, original.residuals[::-1],
                               rtol=0., atol=1.e-12)
    np.testing.assert_array_equal(permuted.used_shifts, original.used_shifts[::-1])


def test_boundary_refit_when_both_images_enter_on_last_step(backend):
    obs, owner = _images('boundary')
    result = sep.solve_self_consistent_power_weights(
        POINTS, obs, model=owner, domain=BOX, active0=[False, False],
        options=sep.ActiveSetOptions(max_iter=1, add_after=1), return_history=True,
        fit_solver='admm', fit_linear_backend=backend, connectivity_check='diagnose',
        fit_admm_abs_tol=1.e-10, fit_admm_rel_tol=1.e-10,
    )
    assert result.termination == 'max_outer_iter' and not result.converged
    step, = result.history
    assert (step.n_active_fit, step.n_added, step.n_active) == (0, 2, 2)
    assert step.rms_residual_all == .25  # Both source fractions were .5.
    assert result.active_mask.all() and result.final_refit_converged
    fit = result.fit
    assert fit.is_optimal and fit.hard_feasible
    assert fit.objective.hard_constraints_satisfied
    np.testing.assert_allclose(fit.weights, [-1.5, .5], rtol=0., atol=5.e-9)
    np.testing.assert_array_equal(result.diagnostics.residuals, fit.residuals)
    assert fit.objective.total == pytest.approx(183/1024 + 1/(16*math.e), abs=2.e-15)
    assert _row_ids(fit.model._observations) == _row_ids(obs)
    report = result.to_report()
    assert report['fit'] == fit.to_report(obs)
    assert report['fit']['model'] == report['model']
    assert report['history'][0]['n_active_fit'] == 0
    assert report['active_mask'] == [True, True]


def test_weight_step_data_seed_and_one_site_regularizer(monkeypatch, backend):
    obs, owner = _images('soft', confidence=(2., 3.))
    reference = np.array([2., -1.])
    lam, rho = .125, 1.75
    owner = replace(owner, regularization=sep.L2Regularization(lam, reference))
    built = _build(owner)
    c = _coordinates(built)
    # Row-major coordinates are f0, p0, p1. Build G and the data-only
    # system independently, including the original site order (m == n).
    G = np.array([[1/8, -1/8], [1/4, -1/4], [1/6, -1/6]])
    beta = np.array([.5, 1., 1.5])
    np.testing.assert_array_equal(c.confidence, [0., 2., 3.])
    np.testing.assert_array_equal(c.target, [0., .5, .75])
    matrix = rho * G.T @ G + lam * np.eye(2)

    def expected(y, u):
        return np.linalg.solve(matrix, rho * G.T @ (y - beta - u) + lam*reference)

    y, u = np.array([.27, .33, 1.08]), np.array([.1, -.4, .21])
    system = solver._admm_weight_system(c, reference, lam, rho, backend)
    np.testing.assert_allclose(system.solve(y-u), expected(y, u), atol=1.e-14, rtol=0.)

    W = np.diag([2., 3.])
    data = G[1:]
    seed = np.linalg.solve(
        data.T @ W @ data + lam*np.eye(2),
        data.T @ W @ [-.5, -.75] + lam*reference,
    )
    direct, weight_step = solver._solve_component_direct, type(system).solve
    warm, steps = [], []

    def observe_seed(i, j, a, b, t, confidence, w0, strength, **kwargs):
        np.testing.assert_array_equal(a, [1/4, 1/6])
        np.testing.assert_array_equal(b, [1., 1.5])
        np.testing.assert_array_equal(t, obs.target_position)
        np.testing.assert_array_equal(confidence, [2., 3.])
        actual = direct(i, j, a, b, t, confidence, w0, strength, **kwargs)
        warm.append(actual)
        return actual

    def observe_step(self, target):
        weights = weight_step(self, target)
        steps.append((target.copy(), weights.copy()))
        return weights

    monkeypatch.setattr(solver, '_solve_component_direct', observe_seed)
    monkeypatch.setattr(type(system), 'solve', observe_step)
    fit = _solve(owner, backend, admm_rho=rho, admm_max_iter=2)
    assert fit.status == 'max_iter' and fit.n_iter == 2
    np.testing.assert_allclose(warm, [seed], atol=1.e-14, rtol=0.)
    initial = np.clip(beta + G @ seed, *c.bounds.projection)
    w1 = expected(initial, 0.)
    v = beta + G @ w1
    y1 = np.array([
        v[0], (2*.5 + rho*v[1])/(2+rho), (3*.75 + rho*v[2] + 8*1.15)/(3+rho+8),
    ])
    assert y1[2] < 1.15
    y1 = np.clip(y1, *c.bounds.projection)
    u1 = v - y1
    assert len(steps) == 2
    np.testing.assert_allclose(steps[0][0], initial, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(steps[0][1], w1, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(steps[1][0], y1 - u1, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(steps[1][1], expected(y1, u1), atol=1.e-14, rtol=0.)
    np.testing.assert_array_equal(fit.weights, steps[-1][1])
    cost = lam/2 * sum((float(w)-r)**2 for w, r in zip(fit.weights, reference))
    assert fit.objective.regularization == pytest.approx(cost, abs=1.e-14)


def test_primal_blocks_and_dual_sum_in_weight_space():
    obs, owner = _images()
    _, selected = owner._select([True, False])
    c = _coordinates(_build(selected))
    np.testing.assert_array_equal(c.position, [False, True])
    np.testing.assert_array_equal(c.alpha, [1/8, 1/4])
    g = np.array([.25, 1.2])
    r = np.array([7.e-6, 0.])
    y = g-r
    # The pooled test would accept the failing fraction block.
    assert np.linalg.norm(r) < math.sqrt(2)*1.e-6 + 1.e-5*np.linalg.norm(g)
    assert not solver._primal_converged(c.unit_blocks, g, y, r, 1.e-6, 1.e-5)
    assert solver._primal_converged(c.unit_blocks, g, g-r/4, r/4, 1.e-6, 1.e-5)
    g[1] = 2.**40
    assert not solver._primal_converged(c.unit_blocks, g, g-r, r, 1.e-6, 1.e-5)
    # Both terms act on the same pair. rho=2 gives [1, -1] when the
    # two contributions reinforce, and the zero vector when they cancel.
    previous = np.array([.5, 1.])
    plus, minus = np.array([2., 1.]), np.array([2., -1.])
    for step, dual, expected in (
        (plus, minus, [math.sqrt(2), 0.]), (minus, plus, [0., math.sqrt(2)]),
    ):
        norms = _dual_norms(c, 2, 2., previous+step, previous, dual)
        result = [math.ldexp(t.value, t.exponent) for t in norms]
        np.testing.assert_allclose(result, expected, rtol=1.e-15, atol=0.)


@pytest.mark.parametrize('distinct', [7, 8, 11])
def test_local_penalty_specs_and_repeated_dynamic_keys(distinct, monkeypatch):
    # Both strengths see the same inputs, including exact repetitions.
    inputs = [k/100 for k in range(distinct)] + [.0, .01, .0]
    strengths = [1., 2.]*len(inputs)
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.)], [(0, 1, 0.)]*len(strengths),
    )
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'), feasible=sep.Interval(-1., 1.),
        penalties=(sep.SoftIntervalPenalty(.3, .4, strengths, space='p'),),
    ).bind(obs)
    c = _coordinates(_build(owner))
    v = np.repeat(inputs, 4)
    batch, scalar = solver._solve_scalar_prox_batch_ordinary, (
        solver._solve_scalar_prox_coordinate
    )
    batches, singles = [], []

    def observed_batch(**kwargs):
        batches.append(len(set(kwargs['v'])))
        return batch(**kwargs)

    def observed_scalar(**kwargs):
        singles.append(kwargs['v'])
        return scalar(**kwargs)

    monkeypatch.setattr(solver, '_solve_scalar_prox_batch_ordinary', observed_batch)
    monkeypatch.setattr(solver, '_solve_scalar_prox_coordinate', observed_scalar)
    lo, hi = c.bounds.projection
    y = solver._prox_measurement_objective(
        v, c.target, c.confidence, model=owner, rho=1., y_lo=lo, y_hi=hi,
        coordinates=c,
    )
    np.testing.assert_array_equal(y[~c.position], v[~c.position])
    expected = [(x + 2*s*.3)/(2 + 2*s) for x in inputs for s in (1., 2.)]
    np.testing.assert_allclose(y[c.position], expected, atol=1.e-16, rtol=0.)
    np.testing.assert_allclose(y[c.position][:2], [.15, .20], atol=1.e-16, rtol=0.)
    if distinct < 8:
        assert not batches and len(singles) == 2*distinct
    else:
        assert batches == [distinct, distinct]


@pytest.mark.parametrize('distinct', [False, True])
def test_boundary_groups_use_ordered_terms_and_separate_caches(monkeypatch, distinct):
    # Repeat the same inputs with three shared parameter sets or one
    # distinct set per row. Every third row includes a reciprocal term.
    inputs = [k/100 for k in range(8)] + [0., .01]
    v = np.repeat(inputs, 3)
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.)], [(0, 1, 0.)]*len(v),
    )
    lower = [0., 1/16, 0.]*len(inputs)
    if distinct:
        lower = [a + (k//3)/1024 for k, a in enumerate(lower)]
    strength = [0., 0., 1/1024]*len(inputs)
    exp = sep.ExponentialBoundaryPenalty(lower, 1., 1/8, 1/16, 1/4, space='p')
    soft = sep.SoftIntervalPenalty(.25, .5, .5, space='position')
    rec = sep.ReciprocalBoundaryPenalty(0., 1., .25, strength, 1/16, space='p')
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'), penalties=(exp, soft, rec, exp),
    ).bind(obs)
    built = _build(owner)
    c = _coordinates(built)
    np.testing.assert_array_equal(c.fit_rows, np.arange(len(v)))
    assert c.position.all() and len(c.groups) == (len(v) if distinct else 3)
    for k, (indices, spec) in enumerate(c.groups):
        expected = [k] if distinct else np.arange(k, len(v), 3)
        np.testing.assert_array_equal(indices, expected)
        kinds = [p.kind for p in spec.objective.penalties]
        middle = ['soft', 'reciprocal'] if k % 3 == 2 else ['soft']
        assert kinds == ['exponential', *middle, 'exponential']
    # One common position on every row. Count the interleaved copies
    # independently of the group order and the row's unit conversion.
    t = 3/16
    parts = built.objective_breakdown([4*(t-1), 0.])
    e = sum(math.exp(4*(a+.125-t)) + math.exp(4*(t-.875)) for a in lower)/16
    np.testing.assert_allclose(
        [value for _, value in parts.penalty_terms],
        [e, len(v)*(.25-t)**2/2, sum(strength)*(1/t-4), e], rtol=2.e-15, atol=0.,
    )
    batch = solver._solve_scalar_prox_batch_ordinary
    scalar = solver._solve_scalar_prox_coordinate
    batches, reciprocal_calls = [], []

    def observe_batch(**kwargs):
        outcome = batch(**kwargs)
        batches.append(len(set(kwargs['v'][outcome.certified])))
        return outcome

    def observe_scalar(**kwargs):
        if any(p.kind == 'reciprocal' for p in kwargs['spec'].objective.penalties):
            reciprocal_calls.append(kwargs['v'])
        return scalar(**kwargs)

    monkeypatch.setattr(solver, '_solve_scalar_prox_batch_ordinary', observe_batch)
    monkeypatch.setattr(solver, '_solve_scalar_prox_coordinate', observe_scalar)
    y = solver._prox_measurement_objective(
        v, c.target, c.confidence, model=owner, rho=1., y_lo=None, y_hi=None,
        coordinates=c,
    )
    if distinct:
        assert not batches and reciprocal_calls == inputs
    else:
        assert batches == [8, 8] and reciprocal_calls == inputs[:8]
    for actual, x, a, s in zip(y, v, lower, strength):
        # All roots are strictly between epsilon and margin. The soft
        # lower bound is active and both copies of the exponential count.
        def slope(t):
            return (2*t - x + (t-.25) - s/t**2
                    + (math.exp(4*(t-.875)) - math.exp(4*(a+.125-t)))/2)

        assert actual == pytest.approx(_bisect(slope, 1/16, .25), rel=0., abs=1.e-15)


@pytest.mark.parametrize('confidence', [(0., 0.), (1., 1.)])
def test_one_graph_proves_conflict_only_with_both_hard_rows(backend, confidence):
    obs, owner = _images('conflict', confidence=confidence)
    fit = _solve(owner, backend)
    assert fit.status == 'infeasible_hard_constraints' and not fit.hard_feasible
    assert (fit.n_iter, fit.solver, fit.linear_backend) == (0, 'none', None)
    assert fit.weights is fit.objective is None
    assert {t.constraint_index for t in fit.conflict.terms} == {0, 1}
    report = fit.to_report(obs)
    assert report['weights'] is report['objective_breakdown'] is None
    for term in report['conflict']['terms']:
        k = term['constraint_index']
        assert term['row_id'] == _row_ids(obs)[k]
        assert term['space'] == owner.feasible.space[k]
    for applicable in ([False, True], [True, False]):
        model = replace(owner, feasible=replace(owner.feasible, applicable=applicable))
        result = _solve(model, backend)
        assert result.is_optimal and result.conflict is None
        assert result.hard_feasible and result.objective.hard_constraints_satisfied
        assert result.solver == 'admm' and result.n_iter > 0
        z = float(result.weights[0]) - float(result.weights[1])
        if applicable[0]:
            assert _admitted(.2, .5 + z/8, .3)
        else:
            assert _admitted(1.25, 1.5 + (1./6)*z, 1.30)


def test_conflict_after_nested_selection_and_reentry():
    reverse = (1, 0, .75, (2, 0, 0))
    rows = [reverse, ROWS[0], ROWS[0], reverse, ROWS[1], ROWS[1], reverse]
    obs = sep.resolve_separator_observations(
        POINTS, rows, domain=BOX, confidence=[0.]*7, ids=[41, 97],
    )
    keys = _row_ids(obs)
    assert len(set(keys)) == 7
    model = sep.FitModel(
        sep.SquaredLoss(space='p'),
        feasible=sep.Interval(
            [0., 0., .2, 0., 0., 1.25, 0.], [1., 1., .3, 1., 1., 1.30, 1.],
            space=['p', 'p', 'f', 'f', 'f', 'p', 'p'],
            applicable=[False, False, True, False, False, True, False],
        ),
    ).bind(obs)
    _, subset = model._select([False, True, True, True, False, True, True])
    _, removed = subset._select([True, False, True, True, True])
    assert _solve(removed).is_optimal
    for chosen, local in ((subset, [1, 3]), (model._select([True]*7)[1], [2, 5])):
        fit = _solve(chosen)
        assert fit.status == 'infeasible_hard_constraints'
        witness = {t.constraint_index: t for t in fit.conflict.terms}
        assert sorted(witness) == local
        assert witness[local[0]].relation == '<='
        assert witness[local[1]].relation == '>='
        assert Q(witness[local[0]].bound_value) < Q(witness[local[1]].bound_value)
        records = chosen._observations.to_records(use_ids=True)
        for k, original in zip(local, [2, 5]):
            assert records[k]['input_index'] == original
            assert records[k]['row_id'] == keys[original]
            assert records[k]['shift'] == rows[original][-1]
            assert (records[k]['site_i'], records[k]['site_j']) == (41, 97)


def test_noncontiguous_bounds_across_components_and_local_axes(backend):
    points = np.vstack([POINTS, [[.5, .5, 1.], [2.5, .5, 1.], [1., .5, .5],
                                 [3., .5, .5], [0., 1., .5], [1., 1., .5]]])
    zero = (0, 0, 0)
    rows = [
        (2, 3, .5, zero), ROWS[0], (2, 3, .5, zero), ROWS[0],
        (3, 2, .5, zero), (1, 0, .75, (2, 0, 0)), ROWS[0], (4, 5, .25, zero),
    ]
    obs = sep.resolve_separator_observations(
        points, rows, domain=BOX, ids=[51, 101, 9, 41, 7, 42, 18, 19],
        confidence=[1., 0., 0., 1., 1., 1., 1., 0.],
    )
    original = obs.to_records(use_ids=True)
    reference = np.array([1., 3., 4., 4., 7., 8., 9., 10.])
    lower = [0., .21, 1.e308, 0., .9, 1.45, .24, 1.e308]
    upper = [1., .26, 1.e308, 1., 1.1, 1.57, .27, 1.e308]
    applicable = [False, True, False, False, True, True, True, False]
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'),
        feasible=sep.Interval(
            lower, upper, space=['p', 'f', 'p', 'f', 'p', 'p', 'f', 'p'],
            applicable=applicable,
        ),
        penalties=(sep.SoftIntervalPenalty(
            [.1, .2, .3, .4, .45, .7, .2, .1], 1., [0., 1., 0., 0., 2., 3., 0., 0.],
        ),),
        regularization=sep.L2Regularization(1/16, reference),
    ).bind(obs)
    _, subset = owner._select([False, True, True, True, True, True, True, False])
    _, nested = subset._select([True, False, False, True, True, True])
    _, restored = owner._select([True]*8)
    for model in (owner, subset, nested, restored):
        selected = model._observations
        built = _build(model)
        np.testing.assert_array_equal(built.regularization_reference, reference)
        np.testing.assert_array_equal(
            built.observation_graph.observation_indices, selected.input_index,
        )
        np.testing.assert_array_equal(
            built.observation_graph.requested_shifts, selected.shifts,
        )
        keys = _row_ids(obs)
        assert _row_ids(selected) == tuple(keys[k] for k in selected.input_index)
        covered = []
        components = list(solver._fit_components(built))
        assert len(components) == 2
        for component in components:
            c = solver._admm_coordinates(built, component)
            np.testing.assert_array_equal(component.sites[c.i], selected.i[c.fit_rows])
            np.testing.assert_array_equal(component.sites[c.j], selected.j[c.fit_rows])
            np.testing.assert_array_equal(component.rows[c.local_rows], c.fit_rows)
            np.testing.assert_array_equal(
                c.confidence[c.position], selected.confidence[c.fit_rows[c.position]],
            )
            assert np.all(c.confidence[~c.position] == 0.)
            hard_coords = c.bounds.coordinates
            source = selected.input_index[c.fit_rows[hard_coords]]
            covered.extend(source)
            np.testing.assert_array_equal(c.bounds.lower, np.array(lower)[source])
            np.testing.assert_array_equal(c.bounds.upper, np.array(upper)[source])
            for endpoint, accepted in zip(
                c.bounds.projection, built._hard_rows.projection,
            ):
                np.testing.assert_array_equal(
                    endpoint[hard_coords], accepted[component.hard_indices],
                )
                assert np.all(np.isinf(np.delete(endpoint, hard_coords)))
        assert sorted(covered) == [1, 4, 5, 6]
        fit = _solve(model, backend, connectivity_check='diagnose')
        assert fit.is_optimal and fit.objective.hard_constraints_satisfied
        np.testing.assert_allclose(fit.weights, reference, rtol=0., atol=1.e-13)
        np.testing.assert_array_equal(fit.weights[4:], reference[4:])
        np.testing.assert_array_equal(fit.used_shifts, selected.shifts)
        np.testing.assert_array_equal(fit.target, selected.target)
        for local, record in enumerate(selected.to_records(use_ids=True)):
            expected = original[selected.input_index[local]]
            assert record == dict(expected, constraint_index=local)


@pytest.mark.parametrize('lam', [0., .125])
@pytest.mark.parametrize('kind', ['hard', 'soft', 'reciprocal'])
def test_nondata_bridge_joins_the_weight_system_only(backend, monkeypatch, lam, kind):
    points = [(0., 0.), (2., 0.), (4., 0.), (6., 0.)]
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .25), (1, 2, .25), (2, 3, .25)], confidence=[1., 0., 1.],
    )
    if kind == 'hard':
        extra = dict(feasible=sep.Interval(.4, .6, applicable=[False, True, False]))
    elif kind == 'reciprocal':
        extra = dict(penalties=(sep.ReciprocalBoundaryPenalty(
            0., 1., .25, [0., 1., 0.], 1/8,
        ),))
    else:
        extra = dict(penalties=(sep.SoftIntervalPenalty(.4, .6, [0., 1., 0.]),))
    reference = [0., 2., 2., 4.]
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'), regularization=sep.L2Regularization(lam, reference),
        **extra,
    ).bind(obs)
    built = _build(owner)
    assert built.connectivity.effective_graph.connected_components == ((0, 1), (2, 3))
    assert built._model_coupling_components() == [[0, 1, 2, 3]]
    c = _coordinates(built)
    np.testing.assert_array_equal(c.position, [True, False, True])
    np.testing.assert_array_equal(c.confidence, [1., 0., 1.])
    assert built.evaluate_objective(reference) == 0.
    if kind == 'reciprocal':
        with pytest.raises(ValueError, match='penalties'):
            _ = built.quadratic_operator
        with pytest.raises(ValueError, match="solver='admm'"):
            _solve(owner, backend, solver='direct')
    seeds = []
    solve = solver._solve_component_direct

    def trace(i, j, *args, **kwargs):
        seeds.append(list(zip(i, j)))
        return solve(i, j, *args, **kwargs)

    monkeypatch.setattr(solver, '_solve_component_direct', trace)
    fit = _solve(owner, backend)
    assert fit.is_optimal and fit.solver == 'admm' and fit.n_iter > 0
    assert fit.connectivity.offsets_identified_in_objective == bool(lam)
    assert seeds == ([[(0, 1), (2, 3)]] if lam else [])
    np.testing.assert_allclose(fit.weights, reference, rtol=0., atol=1.e-12)
    assert fit.objective.hard_constraints_satisfied


def test_penalty_only_coordinate_sums_terms_and_keeps_source_order(backend):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.)], [(0, 1, .6)], confidence=[0.],
    )
    model = sep.FitModel(
        sep.SquaredLoss(space='p'),
        penalties=(
            sep.SoftIntervalPenalty(.1, .5, 2., space='p'),
            sep.SoftIntervalPenalty(.4, .8, [8.]),
            sep.SoftIntervalPenalty(1.25, 1.3, 1., space='position'),
            sep.SoftIntervalPenalty(-1.e307, -1.e306, [0.]),
        ),
    ).bind(obs)
    built = _build(model)
    c = _coordinates(built)
    np.testing.assert_array_equal(c.position, [False, True])
    np.testing.assert_array_equal(c.confidence, 0.)
    assert built.observation_graph.n_observations == 1
    assert built.connectivity.effective_graph.n_edges == 0
    assert not built.connectivity.offsets_identified_in_objective
    with pytest.raises(ValueError, match='penalties'):
        _ = built.quadratic_operator
    fit = _solve(model, backend)
    assert fit.is_optimal and fit.objective.mismatch == 0.
    # With f = p/2 the derivative in this region is 10*p - 7.7.
    p = 1. + (float(fit.weights[0]) - float(fit.weights[1]))/4
    assert p == pytest.approx(.77, abs=1.e-5)
    expected = [2*(p-.5)**2, 8*(.4-p/2)**2, (1.25-p)**2, 0.]
    names, costs = zip(*fit.objective.penalty_terms)
    assert names == ('SoftIntervalPenalty',)*4
    np.testing.assert_allclose(costs, expected, rtol=0., atol=1.e-15)
    assert fit.objective.total == pytest.approx(sum(expected), abs=1.e-15)
    assert fit.objective.total == pytest.approx(.378, abs=1.e-9)


@pytest.mark.parametrize('term', [
    sep.SoftIntervalPenalty(0., 1., 1.), sep.ExponentialBoundaryPenalty(),
    sep.ReciprocalBoundaryPenalty(),
])
def test_positive_scalar_strength_expands_to_no_rows_only_on_empty_axis(term):
    full, _ = _images(confidence=(0., 0.))
    empty = full.subset([False, False])
    spec = sep.FitModel(
        penalties=(term,), regularization=sep.L2Regularization(.5, [7., 9.]),
    )
    vector = replace(spec, penalties=(replace(term, strength=[]),))
    for model in (spec, spec.bind(empty), vector.bind(empty)):
        built = sep.build_power_fit_problem(empty, model=model)
        assert built.model is model
        assert built.quadratic_operator.normal_equations_characterize_fit
        for method in ('direct', 'admm'):
            fit = sep.fit_weights_from_separators(
                POINTS, empty, model=model, solver=method, connectivity_check='none',
            )
            assert fit.is_optimal and fit.objective.total == 0.
            assert fit.objective.penalty_terms == ((type(term).__name__, 0.),)
            assert (fit.solver, fit.linear_backend, fit.n_iter) == ('none', None, 0)
            np.testing.assert_array_equal(fit.weights, [7., 9.])
    # The same reusable specification still couples nonempty rows at c=0.
    with pytest.raises(ValueError, match='penalties'):
        _ = sep.build_power_fit_problem(full, model=spec).quadratic_operator
    with pytest.raises(ValueError, match="solver='admm'"):
        sep.fit_weights_from_separators(POINTS, full, model=spec)
    with pytest.raises(ValueError, match="fit_solver='admm'"):
        sep.solve_self_consistent_power_weights(
            POINTS, full, domain=BOX, model=spec, active0=[False, False],
        )


@pytest.mark.parametrize('cls', [
    sep.ExponentialBoundaryPenalty, sep.ReciprocalBoundaryPenalty,
])
def test_extreme_boundary_is_omitted_before_arithmetic_or_fails_honestly(cls):
    obs, _ = _images(confidence=(1., 0.))
    maximum = float(np.finfo(float).max)
    term = cls([maximum/2, -1.], [maximum, 3.], .25, [0., 1/32], .125, space='p')
    owner = sep.FitModel(penalties=(term,)).bind(obs)
    built = _build(owner)
    c = _coordinates(built)
    np.testing.assert_array_equal(c.position, [False, True])
    assert _solve(owner).is_optimal
    expected = 0.
    if cls is sep.ExponentialBoundaryPenalty:
        expected = (math.exp(-18) + math.exp(-10))/32
    cost = built.objective_breakdown([0., 0.]).penalties_total
    assert cost == pytest.approx(expected, rel=2.e-15, abs=0.)
    enabled = replace(owner, penalties=(replace(term, strength=[1., 1/32]),))
    invalid = _build(enabled)
    assert invalid.evaluate_objective([0., 0.]) == math.inf
    with pytest.raises(ValueError, match='finite'):
        sep.build_power_fit_result(invalid, [0., 0.])
    failure = _solve(enabled)
    assert failure.status == 'numerical_failure'
    assert failure.weights is failure.radii is failure.objective is None


def test_disabled_boundaries_restore_the_operator_with_hard_rows_still_separate():
    _, owner = _images('boundary')
    disabled = tuple(replace(p, strength=[0., -0.]) for p in owner.penalties)
    constrained = replace(owner, penalties=disabled)
    problem = _build(constrained)
    assert problem.bounds.row_ids == _row_ids(owner._observations)
    assert not problem.quadratic_operator.normal_equations_characterize_fit
    with pytest.raises(ValueError, match="solver='admm'"):
        _solve(constrained, solver='direct')

    free = replace(constrained, feasible=None)
    assert _build(free).quadratic_operator.normal_equations_characterize_fit
    fit = _solve(free, solver='direct')
    control = _solve(replace(free, penalties=()), solver='direct')
    assert fit.is_optimal and control.is_optimal
    assert fit.solver == 'direct' and fit.objective.penalties_total == 0.
    np.testing.assert_array_equal(fit.weights, control.weights)
    assert fit.objective.total == control.objective.total


@pytest.mark.parametrize('lam', [0., .125])
def test_disabled_and_empty_fixed_fits_keep_exact_isolated_references(lam, backend):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2.**-530, 0.)], [(0, 1, .5)], confidence=[0.],
    )
    model = sep.FitModel(
        sep.SquaredLoss(space='f'),
        feasible=sep.FixedValue([1.e308], space=['p'], applicable=[False]),
        penalties=(
            sep.SoftIntervalPenalty(1.e307, 1.e308, [0.]),
            sep.ExponentialBoundaryPenalty([1.e307], 1.e308, strength=[0.]),
            sep.ReciprocalBoundaryPenalty(1.e307, [1.e308], strength=0., space='p'),
        ),
        regularization=sep.L2Regularization(lam, [7., 9.]),
    ).bind(obs)
    _, empty = model._select([False])
    for owner in (model, empty, empty._select([])[1]):
        built = _build(owner)
        assert not list(solver._fit_components(built))
        assert built._hard_rows is None and built.hard_conflict is None
        assert built.quadratic_operator.normal_equations_characterize_fit
        for method in ('direct', 'admm'):
            fit = _solve(owner, backend, solver=method)
            assert fit.is_optimal and fit.objective.total == 0.
            assert (fit.solver, fit.linear_backend, fit.n_iter) == ('none', None, 0)
            np.testing.assert_array_equal(fit.weights, [7., 9.])
            assert fit.objective.penalty_terms == tuple(
                (type(p).__name__, 0.) for p in model.penalties
            )
            saved = fit.to_report(owner._observations)['model']
            assert saved['sites']['regularization']['reference'] == [7., 9.]
            assert saved['feasible']['applicable'] == owner.feasible.applicable.tolist()


@pytest.mark.parametrize('kind', ['fixed', 'equality'])
@pytest.mark.parametrize('confidence', [(0., 0.), (1., 1.)])
def test_mixed_equality_and_all_hard_only(backend, kind, confidence):
    obs, owner = _images(confidence=confidence)
    values = [.25, 1.5 - 2/6]
    spaces = ['f', 'position']
    restriction = (
        sep.FixedValue(values, space=spaces) if kind == 'fixed'
        else sep.Interval(values, values, space=spaces)
    )
    model = replace(owner, feasible=restriction)
    c = _coordinates(_build(model))
    assert len(c.i) == (3 if confidence[0] else 2)
    if not confidence[0]:
        np.testing.assert_array_equal(c.position, [False, True])
        np.testing.assert_array_equal(c.confidence, 0.)
    fit = _solve(model, backend)
    assert fit.is_optimal and fit.objective.hard_constraints_satisfied
    assert fit.solver == 'admm' and fit.n_iter > 0
    z = float(fit.weights[0]) - float(fit.weights[1])
    assert z == pytest.approx(-2., abs=1.e-11)
    assert _admitted(.25, .5 + z/8, .25)
    assert _admitted(values[1], 1.5 + (1./6)*z, values[1])


@pytest.mark.parametrize('variant', ['hard', 'boundary'])
def test_last_accepted_position_and_its_successor_on_final_weights(variant):
    _, owner = _images(variant)
    built = _build(owner)
    c = _coordinates(built)
    accepted = 1.200000000001017
    rejected = math.nextafter(accepted, math.inf)
    assert rejected == 1.2000000000010171
    assert built.bounds.measurement_upper[1] == 1.20
    assert c.bounds.projection[1][c.bounds.coordinates[1]] == accepted
    assert _admitted(1.05, accepted, 1.20) and not _admitted(1.05, rejected, 1.20)
    for y, passes in ((accepted, True), (rejected, False)):
        w = [6*(y - 1.5), 0.]
        assert built.predict_position(w)[1] == y
        assert _admitted(.2, built.predict_fraction(w)[0], .3)
        info = built.objective_breakdown(w)
        assert info.hard_constraints_satisfied is passes
        fraction, position = info.hard_by_space
        assert fraction.satisfied and position.satisfied is passes
        assert position.max_violation == y - 1.20
        assert position.max_tolerance == 1.e-12 + 64 * 2.**-52 * y
        assert math.isfinite(built.evaluate_objective(w)) is passes
        if passes:
            assert sep.build_power_fit_result(built, w).is_optimal
        else:
            assert abs(y - accepted) < 1.e-15
            with pytest.raises(ValueError, match='hard measurement bounds'):
                sep.build_power_fit_result(built, w)


@pytest.mark.parametrize('d, z, accepted', [
    (16., -256. + 2.**-32, 'f'), (.125, -2.**-6 + 2.**-43, 'p'),
])
def test_zero_equality_stays_in_its_unit_through_result_construction(d, z, accepted):
    obs = sep.resolve_separator_observations([(0., 0.), (d, 0.)], [(0, 1, 0.)])
    for unit in ('f', 'p'):
        model = sep.FitModel(
            sep.SquaredLoss(space='p' if unit == 'f' else 'f'),
            feasible=sep.FixedValue(0., space=unit),
        ).bind(obs)
        built = _build(model)
        c = _coordinates(built)
        assert c.position[c.bounds.coordinates].tolist() == [unit == 'p']
        trial = sep.build_power_fit_result(
            built, [z, 0.], status='trial', converged=False, canonicalize_gauge=False,
        )
        expected = .5 + z/(2*d*d) if unit == 'f' else d/2 + z/(2*d)
        assert _admitted(0., expected, 0.) is (accepted == unit)
        assert trial.objective.hard_constraints_satisfied is (accepted == unit)
        assert math.isfinite(built.evaluate_objective([z, 0.])) is (accepted == unit)


def test_diagonal_position_rounding_is_visible_to_its_own_hard_and_soft_terms():
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2.**40, 2.**40)], [(0, 1, 0.)],
    )
    model = sep.FitModel(
        feasible=sep.FixedValue(0., space='p'),
        penalties=(
            sep.SoftIntervalPenalty(-1., 0., 2., space='p'),
            sep.ExponentialBoundaryPenalty(0., [1.], 2.**-13, 1., 2.**-13, space='p'),
            sep.ReciprocalBoundaryPenalty(0., 1., 2.**-12, [2.**-13], 2.**-13,
                                          space='p'),
        ),
    ).bind(obs)
    built = _build(model)
    c = _coordinates(built)
    np.testing.assert_array_equal(c.alpha, [2.**-82, .5/math.hypot(2.**40, 2.**40)])
    trial = sep.build_power_fit_result(
        built, [-2.**81, 0.], status='trial', converged=False, canonicalize_gauge=False,
    )
    assert trial.objective.mismatch == 0. and trial.predicted_fraction[0] == 0.
    assert trial.predicted_position[0] == 2.**-13
    assert [cost for _, cost in trial.objective.penalty_terms] == [2.**-25, 1., .5]
    assert not trial.objective.hard_constraints_satisfied


@pytest.mark.parametrize('length', [2., 3.])
@pytest.mark.parametrize('penalized', [False, True])
def test_pure_c1_beside_genuinely_mixed_component(length, penalized, backend):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (length, 0.), (0., 1.), (2., 1.)],
        [(0, 1, .25), (2, 3, .25)],
    )
    hard = sep.Interval(.2, .3, space=['p', 'f'], applicable=[False, True])
    penalty = sep.ReciprocalBoundaryPenalty(strength=[0., 1.])
    model = sep.FitModel(
        sep.SquaredLoss(space='p'),
        feasible=None if penalized else hard,
        penalties=(penalty,) if penalized else (),
    ).bind(obs)
    built = _build(model)
    pure, mixed = solver._fit_components(built)
    assert pure.pure and not mixed.pure
    c = solver._admm_coordinates(built, mixed)
    np.testing.assert_array_equal(c.position, [False, True])
    fit = _solve(model, backend)
    assert fit.solver == 'admm' and fit.n_iter > 0
    assert fit.hard_feasible and fit.conflict is None
    if length == 3.:
        assert fit.status == 'numerical_failure' and 'certif' in fit.status_detail
        assert fit.objective is fit.weights is None
    else:
        assert fit.is_optimal and fit.objective.hard_constraints_satisfied
        np.testing.assert_array_equal(fit.weights[:2], [-1., 1.])
        np.testing.assert_allclose(fit.weights[2:], [-1., 1.], rtol=0., atol=1.e-14)


@pytest.mark.parametrize('hard, reason', [
    (sep.Interval(0., 1.), 'ADMM primal convergence'),
    (sep.FixedValue(.75), 'hard measurement bounds'),
])
def test_required_shift_must_preserve_mixed_convergence_and_hard_rows(
    backend, hard, reason,
):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.), (0., 1.)], [(0, 1, .75)],
    )
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'), feasible=hard,
        regularization=sep.L2Regularization(0., [1.e308, 1.e308, 0.]),
    ).bind(obs)
    fit = _solve(owner, backend)
    assert fit.status == 'numerical_failure' and reason in fit.status_detail
    assert fit.n_iter == 1 and fit.hard_feasible and fit.conflict is None
    assert fit.objective is fit.weights is None
    assert any('connected components' in warning for warning in fit.warnings)
    control = replace(owner, regularization=sep.L2Regularization(0.))
    assert _solve(control, backend).is_optimal


def test_unproved_conflict_and_exhaustion_remain_undecided(backend):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (1., 0.)], [(0, 1, .5), (1, 0, .5)], confidence=[0., 0.],
    )
    model = sep.FitModel(
        feasible=sep.FixedValue([.499999999997975, .5], space=['f', 'p']),
    ).bind(obs)
    built = _build(model)
    # Disjoint projection bounds are insufficient for a C2 proof.
    assert built.bounds.difference_upper[0] < -built.bounds.difference_upper[1]
    assert built.hard_feasible and built.hard_conflict is None
    _, ordinary = _images()
    for owner, steps in ((model, 4), (ordinary, 1)):
        fit = _solve(owner, backend, admm_max_iter=steps)
        assert fit.status == 'max_iter' and not fit.converged
        assert fit.n_iter == steps and fit.hard_feasible and fit.conflict is None
        assert np.all(np.isfinite(fit.weights))
        assert not fit.objective.hard_constraints_satisfied
        assert any('max_iter' in note for note in fit.warnings)
        assert any('violate hard' in note for note in fit.warnings)


def test_unused_infinite_slope_never_enters_hard_only_weight_system(backend):
    d = 2.**-530
    obs = sep.resolve_separator_observations(
        [(0., 0.), (d, 0.)], [(0, 1, .5)], confidence=[0.],
    )
    owner = sep.FitModel(
        feasible=sep.FixedValue(d/2, space='p'),
        penalties=(sep.SoftIntervalPenalty(1.e307, 1.e308, [0.]),),
    ).bind(obs)
    built = _build(owner)
    assert math.isinf(built.alpha[0])
    c = _coordinates(built)
    np.testing.assert_array_equal(c.alpha, [.5/d])
    assert not c.groups
    fit = _solve(owner, backend)
    assert fit.is_optimal and fit.objective.total == 0. and fit.n_iter == 1
    assert not fit.edge_diagnostics.diagnostic_masks['alpha'][0]


def test_real_admm_step_rejects_fraction_hidden_by_pooled_residual(backend):
    obs = sep.resolve_separator_observations([(0., 0.), (4., 0.)], [(0, 1, .25)])
    model = sep.FitModel(
        sep.SquaredLoss(space='p'), feasible=sep.Interval(.5, 1.5, space='p'),
        penalties=(sep.SoftIntervalPenalty(.25 + 1.05e-5, .3, 1.),),
    ).bind(obs)
    # The exact data seed has f=.25, p=1. The first prox moves f by
    # (2/3)*1.05e-5. The hard and dual checks pass, as would a pooled test.
    assert 1.e-6 + .250007*1.e-5 < 7.e-6 < math.sqrt(2)*1.e-6 + 1.e-5
    assert math.sqrt(2)*7.e-6/32 < math.sqrt(2)*1.e-6
    first = _solve(model, backend, admm_max_iter=1)
    assert first.status == 'max_iter' and first.objective.hard_constraints_satisfied
    np.testing.assert_allclose(first.weights, [0., 8.], atol=1.e-14, rtol=0.)
    fit = _solve(model, backend)
    assert fit.is_optimal and fit.n_iter > 1
    assert fit.objective.total < first.objective.total


def test_position_source_fraction_loss_and_independent_inheritance(backend):
    outputs = []
    for source, loss in (('position', 'fraction'), ('p', 'f')):
        obs = sep.resolve_separator_observations(
            [(0., 0.), (2., 0.)], [(0, 1, .5)], measurement=source,
        )
        model = sep.FitModel(
            sep.SquaredLoss(space=loss), feasible=sep.Interval(.5, .8),
            penalties=(sep.SoftIntervalPenalty(.4, .6, .25, space=loss),
                       sep.SoftIntervalPenalty(.5, .55, .5)),
        ).bind(obs)
        assert [p.space for p in model.penalties] == ['fraction', 'position']
        assert model.feasible.space == 'position'
        fit = _solve(model, backend)
        assert fit.is_optimal and fit.objective.hard_constraints_satisfied
        # The derivative with respect to p is (11/8)*p - 31/40.
        p = 1. + float(fit.weights[0] - fit.weights[1])/4
        assert p == pytest.approx(31/55, abs=1.e-5)
        assert fit.measurement == 'position' and fit.target[0] == .5
        assert fit.predicted[0] == pytest.approx(p, abs=1.e-15)
        assert fit.residuals[0] == pytest.approx(p-.5, abs=1.e-15)
        assert fit.objective.mismatch == pytest.approx(.5*(p/2-.25)**2, abs=1.e-15)
        costs = [value for _, value in fit.objective.penalty_terms]
        np.testing.assert_allclose(
            costs, [.25*(p/2-.4)**2, .5*(p-.55)**2], atol=1.e-15, rtol=0.,
        )
        outputs.append((_row_ids(obs), obs.to_records(), fit.weights.tolist()))
    assert outputs[0] == outputs[1]


def test_shortcuts_and_cache_include_accepted_bounds_and_each_parameter():
    targets = [0., 0., .08, .08, 0., .5, 0.]
    confidence = [1., 1., 1., 3., 1., 0., 1.]
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.)], [(0, 1, t) for t in targets], confidence=confidence,
    )
    lo = [-.2]*4 + [.18, -.2, -.2]
    hi = [.11] + [.25]*6
    preferred = [.3]*6 + [.2]
    model = sep.FitModel(
        feasible=sep.Interval(lo, hi),
        penalties=(sep.SoftIntervalPenalty(preferred, .4, 1.),
                   sep.SoftIntervalPenalty(-.1, .1, 1., space='p')),
    ).bind(obs)
    c = _coordinates(_build(model))
    lower, upper = c.bounds.projection
    y = solver._prox_measurement_objective(
        np.zeros(c.i.size), c.target, c.confidence, model=model, rho=1.,
        y_lo=lower, y_hi=upper, coordinates=c,
    )
    # Each active f penalty has derivative 2*(y - preferred) in this region.
    expected = [(t*w + 2*l)/(3+w) for t, w, l in zip(targets, confidence, preferred)]
    expected[0], expected[4] = upper[0], lower[8]
    assert expected[0] > hi[0] and expected[4] < lo[4]
    np.testing.assert_allclose(y[~c.position], expected, atol=1.e-16, rtol=0.)
    np.testing.assert_array_equal(y[c.position], 0.)


@pytest.mark.parametrize('penalty', [
    sep.SoftIntervalPenalty(.2, .3, 1.),
    sep.ExponentialBoundaryPenalty(.2, .3),
    sep.ReciprocalBoundaryPenalty(.2, .3, margin=.025),
])
def test_late_prox_failure_identifies_coordinate_and_local_fit_row(
    monkeypatch, penalty,
):
    from pyvoro2.inverse.separator._scalar_prox import _ScalarProxFailure

    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.)], [(0, 1, .5)]*5, confidence=[0., 0., 1., 0., 1.],
    )
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'),
        feasible=sep.Interval(.1, .9, applicable=[False, False, True, False, True]),
        penalties=(replace(penalty, strength=[0., 0., 0., 0., 1.], space='p'),),
    ).bind(obs)
    _, selected = owner._select([False, True, True, False, True])
    original = solver._solve_scalar_prox_coordinate
    calls = []

    def interrupted(**kwargs):
        if calls:
            raise solver._ScalarProxError(_ScalarProxFailure(
                'test_localization', 3, 2, .25, (0., 1.),
            ))
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(solver, '_solve_scalar_prox_coordinate', interrupted)
    fit = _solve(selected)
    assert fit.status == 'numerical_failure' and fit.n_iter == 1
    assert fit.weights is fit.radii is fit.objective is None
    assert 'observation row 2' in fit.status_detail
    assert 'component-local row 1' in fit.status_detail
    assert 'position coordinate 3' in fit.status_detail
    assert 'reason=test_localization' in fit.status_detail
    assert 'scalar_iterations=3' in fit.status_detail


def test_mixed_owner_survives_copy_and_empty_active_start():
    obs, owner = _images('soft')
    model = pickle.loads(pickle.dumps(owner))
    built = sep.build_power_fit_problem(obs, model=model)
    with pytest.raises(ValueError, match='alpha'):
        replace(sep.build_power_fit_problem(obs), model=model)
    restored = pickle.loads(pickle.dumps(built))
    assert restored.bounds.spaces == ('fraction', 'position')
    trial = sep.build_power_fit_result(restored, [0., 2.])
    fit = sep.fit_weights_from_separators(POINTS, obs, model=model, solver='admm')
    active = sep.solve_self_consistent_power_weights(
        POINTS, obs, domain=BOX, model=model, active0=[False, False],
        fit_solver='admm', options=sep.ActiveSetOptions(max_iter=1, add_after=1),
    )
    assert fit.is_optimal and active.fit.is_optimal
    report = active.to_report()
    assert report['model'] == report['fit']['model'] == trial.to_report(obs)['model']
    for result in (fit, replace(fit), pickle.loads(pickle.dumps(fit))):
        assert len(result.objective.hard_by_space) == 2
        assert result.to_report(obs)['model'] == report['model']


@pytest.mark.parametrize('which', ['confidence', 'space', 'strength', 'applicable'])
def test_recovered_mask_checked_before_disabled_coordinate_is_removed(which):
    obs, model = _images('soft', confidence=(0., 1.), applicable=(False, True))
    term = {
        'confidence': obs, 'space': model.feasible,
        'strength': model.penalties[0], 'applicable': model.feasible,
    }[which]
    damaged = np.ma.array(getattr(term, which), mask=[True, False])
    object.__setattr__(term, which, damaged)
    with pytest.raises(ValueError, match=which + '.*masked'):
        _solve(model)


def test_iterations_and_component_dispatch_reuse_verified_owner(monkeypatch):
    from pyvoro2.inverse.separator import _identity

    obs, model = _images('soft')
    original = _identity._build_observation_identity
    calls = []

    def observe(source):
        calls.append(source)
        return original(source)

    monkeypatch.setattr(_identity, '_build_observation_identity', observe)
    # The public solve owns preflight, including the single identity check.
    fit = _solve(model)
    assert fit.is_optimal and fit.n_iter > 1
    assert len(calls) == 1 and calls[0] is obs


def test_empty_data_graph_uses_site_reference_and_all_enabled_units(
    backend, monkeypatch,
):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.)], [(0, 1, .5)], confidence=[0.],
    )
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'), feasible=sep.Interval(.15, .45),
        penalties=(sep.SoftIntervalPenalty(.7, .8, 1., space='p'),),
        regularization=sep.L2Regularization(.125, [1., 5.]),
    ).bind(obs)

    def unexpected(*args, **kwargs):
        pytest.fail('no mismatch rows should enter the direct data solve')

    monkeypatch.setattr(solver, '_solve_component_direct', unexpected)
    fit = _solve(owner, backend)
    assert fit.is_optimal and fit.solver == 'admm' and fit.n_iter > 0
    assert fit.objective.mismatch == 0. and fit.objective.hard_constraints_satisfied
    # At mean 3 the objective is (.7-p)^2 + p^2/2, with p = 1 + z/4.
    p = float(1. + (fit.weights[0] - fit.weights[1])/4)
    assert p == pytest.approx(7/15, abs=1.e-5)
    assert float(sum(fit.weights)) == pytest.approx(6., abs=1.e-13)
    assert fit.objective.regularization == pytest.approx(p*p/2, abs=1.e-15)
    assert fit.objective.total == pytest.approx((.7-p)**2 + p*p/2, abs=1.e-15)
