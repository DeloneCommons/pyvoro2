"""Independent working-input and source-space witnesses for #224, step 3."""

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
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import problem, solver
from pyvoro2.inverse.separator._identity import _row_ids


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


def _images(source='f', **kwargs):
    rows = ROWS if source == 'f' else [
        (i, j, t * d, shift) for (i, j, t, shift), d in zip(ROWS, (2, 3))
    ]
    return sep.resolve_separator_observations(
        POINTS, rows, domain=BOX, measurement=source, **kwargs,
    )


def _solve(model, method='admm', backend='dense', **options):
    defaults = dict(
        r_min=0., weight_shift=None, solver=method, linear_backend=backend,
        admm_max_iter=2000, admm_rho=1., admm_abs_tol=1.e-6, admm_rel_tol=1.e-5,
        connectivity_check='diagnose',
    )
    return solver._fit_power_weights_resolved(
        problem._assemble_power_fit_problem(model), **(defaults | options),
    )


def _trial(built, weights):
    return problem._build_power_fit_result(
        built, weights, status='trial', converged=False, canonicalize_gauge=False,
    )


def _assert_refused(fit, method, backend):
    assert (fit.solver, fit.linear_backend) == (method, backend)
    assert fit.status == 'numerical_failure' and not fit.converged
    assert fit.hard_feasible and fit.conflict is None
    assert fit.weights is fit.radii is fit.objective is None
    assert 'certif' in fit.status_detail
    if method == 'admm':
        assert fit.n_iter > 0


@pytest.mark.parametrize('power', [-530, -513, -512])
@pytest.mark.parametrize('confidence', [0., 1.])
@pytest.mark.parametrize('target', [.5, .25])
def test_extreme_fractional_midpoint_equal_weights(power, confidence, target):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2.**power, 0.)], [(0, 1, target)], confidence=[confidence],
    )
    built = sep.build_power_fit_problem(obs)
    assert math.isinf(built.alpha[0]) is (power < -512)
    expected = confidence * (.5 - target)**2 / 2
    for weights in ([0., 0.], [1., 1.]):
        assert built.evaluate_objective(weights) == expected
        assert built.objective_breakdown(weights).mismatch == expected
        trial = sep.build_power_fit_result(
            built, weights, status='trial', converged=False, canonicalize_gauge=False,
        )
        assert trial.objective.total == expected
        assert trial.predicted[0] == .5
        assert bool(trial.edge_diagnostics.diagnostic_masks['alpha'][0]) is (
            power == -512
        )
        if confidence and power < -512:
            for status, converged in (('optimal', False), ('trial', True)):
                with pytest.raises(ValueError, match='active loss slope'):
                    sep.build_power_fit_result(
                        built, weights, status=status, converged=converged,
                        canonicalize_gauge=False,
                    )


def test_finite_position_loss_does_not_use_overflowed_fractional_slope(backend):
    d = 2.**-530
    obs = sep.resolve_separator_observations([(0., 0.), (d, 0.)], [(0, 1, .5)])
    model = sep.FitModel(sep.SquaredLoss(space='p')).bind(obs)
    built = problem._assemble_power_fit_problem(model)
    assert built.alpha[0] == .5 / d
    weights = [d*d, 0.]
    assert built.evaluate_objective(weights) == d*d / 8
    fit = _trial(built, weights)
    assert fit.objective.total == d*d / 8
    assert fit.predicted[0] == 1.
    assert fit.residuals[0] == .5
    assert not fit.edge_diagnostics.diagnostic_masks['alpha'][0]
    for method in ('direct', 'admm'):
        solved = _solve(model, method, backend)
        assert solved.is_optimal and solved.objective.total == 0.
        assert solved.solver == method and solved.n_iter > 0
        assert not solved.edge_diagnostics.diagnostic_masks['alpha'][0]


@pytest.mark.parametrize('source', ['f', 'p'])
@pytest.mark.parametrize('loss, curvature, rhs, optimum, minimum', [
    ('p', Q(13, 144), Q(-1, 4), Q(-36, 13), Q(25, 416)),
    ('f', Q(97, 5184), Q(-13, 288), Q(-234, 97), Q(25, 3104)),
])
@pytest.mark.parametrize('method', ['direct', 'admm'])
def test_two_images_quadratic_system_and_final_c1(
    backend, source, loss, curvature, rhs, optimum, minimum, method,
):
    obs = _images(source, confidence=[1., 1.])
    model = sep.FitModel(sep.SquaredLoss(space=loss)).bind(obs)
    built = problem._assemble_power_fit_problem(model)
    a = (Q(1, 4), Q(1, 6)) if loss == 'p' else (Q(1, 8), Q(1, 18))
    b = (Q(1), Q(3, 2)) if loss == 'p' else (Q(1, 2),) * 2
    t = tuple(v / 2 for v in b)
    assert sum(x*x for x in a) == curvature
    assert sum(x*(y-v) for x, y, v in zip(a, t, b)) == rhs
    assert rhs / curvature == optimum

    def energy(slopes, z):
        return sum((v + x*z - y)**2 / 2 for x, v, y in zip(slopes, b, t))

    assert energy(a, optimum) == minimum
    # The continuous problem uses the stored slopes as exact dyadics.
    working = tuple(Q(float(x)) for x in a)
    coeff = sum(x*x for x in working)
    q = sum(x*(y-v) for x, y, v in zip(working, t, b))
    floor = energy(working, q / coeff)
    np.testing.assert_array_equal(built.alpha, list(map(float, working)))
    np.testing.assert_array_equal(built.beta, list(map(float, b)))
    np.testing.assert_array_equal(built.measurement_target, obs.target)
    np.testing.assert_array_equal(built.confidence, [1., 1.])
    op = built.quadratic_operator
    assert op.normal_equations_characterize_fit
    graph = op.observation_graph
    assert graph.n_observations == 2 and graph.alpha is built.alpha
    np.testing.assert_array_equal(graph.incidence_dense(), [[1, 1], [-1, -1]])
    np.testing.assert_array_equal(graph.requested_shifts, obs.shifts)
    np.testing.assert_array_equal(op.observation_rhs, [float(q), -float(q)])
    np.testing.assert_array_equal(op.regularized_normal_rhs, op.observation_rhs)
    matrix = (op.observation_laplacian_dense() if backend == 'dense'
              else op.observation_laplacian_sparse().toarray())
    np.testing.assert_array_equal(matrix, float(coeff) * np.array([[1, -1], [-1, 1]]))
    np.testing.assert_allclose(
        op.regularized_normal_matvec([2., -2.]), [4*float(coeff), -4*float(coeff)],
        rtol=2.e-15, atol=0.,
    )
    fit = _solve(model, method, backend)
    assert fit.is_optimal and fit.converged and fit.n_iter > 0
    assert (fit.solver, fit.linear_backend) == (method, backend)
    z = Q(float(fit.weights[0])) - Q(float(fit.weights[1]))
    value = energy(working, z)
    assert 0 <= (value - floor) * 2**43 <= value
    assert float(z) == pytest.approx(float(optimum), abs=1.e-13)
    assert fit.objective.total == pytest.approx(float(minimum), abs=1.e-15)
    assert fit.objective.total == built.evaluate_objective(fit.weights)


@pytest.mark.parametrize('source', ['f', 'p'])
def test_source_diagnostics_are_independent_of_loss_at_fixed_weights(source):
    obs = _images(source, ids=[51, 101])
    records = obs.to_records(use_ids=True)
    weights = [-.5, 1.5]
    source_problem = sep.build_power_fit_problem(obs)
    original = sep.build_power_fit_result(source_problem, weights)
    assert source_problem.predict_measurement(weights).shape == (2,)
    for space, expected in [('f', Q(25, 2592)), ('p', Q(25, 288))]:
        model = sep.FitModel(sep.SquaredLoss(space=space)).bind(obs)
        built = problem._assemble_power_fit_problem(model)
        assert built.constraints is obs
        fit = _trial(built, weights)
        assert fit.objective.mismatch == pytest.approx(float(expected), abs=1.e-16)
        assert fit.measurement == obs.measurement
        assert fit.rms_residual == original.rms_residual
        for field in ('target', 'predicted', 'predicted_position', 'predicted_fraction',
                      'residuals', 'used_shifts'):
            np.testing.assert_array_equal(getattr(fit, field), getattr(original, field))
        for field in ('alpha', 'beta', 'edge_weight', 'z_obs', 'z_fit', 'residual'):
            np.testing.assert_array_equal(
                getattr(fit.edge_diagnostics, field),
                getattr(original.edge_diagnostics, field),
            )
        assert obs.to_records(use_ids=True) == records


@pytest.mark.parametrize('method', ['direct', 'admm'])
def test_odd_denominator_precludes_zero_c1_even_if_prediction_rounds(backend, method):
    obs = _images()
    owner = sep.FitModel(sep.SquaredLoss(space='p')).bind(obs)
    selected, bad = owner._select([False, True])
    assert _row_ids(selected) == (_row_ids(obs)[1],)
    assert selected.input_index.tolist() == [1]
    slope = Q(1. / 6)
    exact = Q(-3, 4) / slope
    assert exact == Q(-9007199254740992, 2001599834386887)
    assert exact.denominator % 2 == 1 and exact.denominator > 1
    assert 1.5 + float(slope) * -4.5 == .75
    assert Q(3, 2) + slope * Q(-4.5) != Q(3, 4)
    _assert_refused(_solve(bad, method, backend), method, backend)
    _, good = owner._select([True, False])
    control = _solve(good, method, backend)
    assert control.is_optimal and control.objective.total == 0.
    assert Q(float(control.weights[0])) - Q(float(control.weights[1])) == -2


def test_private_loss_cannot_be_published_as_a_scalar_v4_fit():
    obs = _images()
    model = sep.FitModel(sep.SquaredLoss(space='p')).bind(obs)
    built = problem._assemble_power_fit_problem(model)
    copies = replace(built), copy.copy(built), pickle.loads(pickle.dumps(built))
    for restored in copies:
        assert restored.loss_space == 'position'
        with pytest.raises(ValueError, match='scalar'):
            sep.build_power_fit_result(restored, [0., 0.])
    for chosen in (model, model._select([False, True])[1], model._select([False]*2)[1]):
        fit = _solve(chosen)
        for result in (fit, replace(fit), pickle.loads(pickle.dumps(fit))):
            with pytest.raises(ValueError, match='scalar'):
                result.to_records(chosen._observations)
            with pytest.raises(ValueError, match='scalar'):
                sep.build_fit_report(result, chosen._observations)


@pytest.mark.parametrize('loss', ['p', 'f'])
def test_both_loss_coefficients_checked_in_their_own_unit(loss):
    obs = _images('f' if loss == 'p' else 'p')
    model = sep.FitModel(sep.SquaredLoss(space=loss)).bind(obs)
    source = sep.build_power_fit_problem(obs)
    for name in ('alpha', 'beta'):
        built = problem._assemble_power_fit_problem(model)
        object.__setattr__(built, name, getattr(source, name))
        for operation in (built.objective_breakdown, built.edge_diagnostics,
                          lambda w: _trial(built, w)):
            with pytest.raises(ValueError, match=name):
                operation([0., 0.])


def _restriction(kind, mask):
    if kind == 'hard':
        return dict(feasible=sep.Interval(.3, 1., applicable=mask, space='p'))
    return dict(penalties=(sep.SoftIntervalPenalty(
        .3, 1., [2. if active else 0. for active in mask], space='p',
    ),))


@pytest.mark.parametrize('kind', ['hard', 'soft'])
@pytest.mark.parametrize('length', [2., 3.])
def test_pure_neighbor_requires_its_own_c1(backend, kind, length):
    # The first site pair has no hard row and no active penalty. The
    # second has both zero current cost and an enabled restriction.
    obs = sep.resolve_separator_observations(
        [(0., 0.), (length, 0.), (0., 1.), (2., 1.)],
        [(0, 1, .25), (2, 3, .25)],
    )
    model = sep.FitModel(
        sep.SquaredLoss(space='p'), **_restriction(kind, [False, True]),
    ).bind(obs)
    fit = _solve(model, backend=backend)
    if length == 3.:
        _assert_refused(fit, 'admm', backend)
    else:
        assert fit.is_optimal and fit.objective.total == 0.
        np.testing.assert_array_equal(fit.weights, [-1., 1., -1., 1.])


@pytest.mark.parametrize('kind', ['hard', 'soft'])
def test_last_enabled_restriction_removed_and_restored(kind, backend):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (3., 0.)], [(0, 1, .25), (0, 1, .25)],
        confidence=[1., 0.],
    )
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'), **_restriction(kind, [False, True]),
    ).bind(obs)
    for enabled in (True, False, True):
        selected, model = owner._select([True, enabled])
        built = problem._assemble_power_fit_problem(model)
        assert built.offset_identifying_constraint_mask.all()
        assert _row_ids(selected) == _row_ids(obs)[:1 + int(enabled)]
        fit = _solve(model, backend=backend)
        if enabled:
            # General ADMM may stop at a feasible near-zero residual.
            assert fit.is_optimal and fit.objective.hard_constraints_satisfied
            assert fit.objective.penalties_total == 0.
            if kind == 'soft':
                with pytest.raises(ValueError, match='penalties'):
                    _ = built.quadratic_operator
            else:
                assert not built.quadratic_operator.normal_equations_characterize_fit
        else:
            assert built.quadratic_operator.normal_equations_characterize_fit
            _assert_refused(fit, 'admm', backend)


def test_pure_recovery_rechecks_replacement_without_moving_neighbor(
    monkeypatch, backend,
):
    # With a failed optional seed the first real weight step is zero.
    # Loose stopping admits it, then C1 must recover the exact contrast.
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.), (0., 1.), (4., 1.)],
        [(0, 1, .25), (2, 3, .25)],
    )
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'),
        feasible=sep.Interval(.75, 1.25, space='p', applicable=[False, True]),
        regularization=sep.L2Regularization(0., [7., 9., 10., 11.]),
    ).bind(obs)
    certify = solver.certify_quadratic_component_candidate
    solve = solver._solve_component_admm
    attempts, completed = [], []

    direct = solver._solve_component_direct

    def fail_seed(*args, **kwargs):
        if not completed:
            raise solver.QuadraticNumericalError('optional seed failed')
        return direct(*args, **kwargs)

    def observe_admm(*args, **kwargs):
        weights, count, converged = solve(*args, **kwargs)
        completed.append(weights.copy())
        return weights, count, converged

    def observe_proof(*args, **kwargs):
        attempts.append((kwargs['allow_recovery'], args[-1].copy()))
        return certify(*args, **kwargs)

    monkeypatch.setattr(solver, '_solve_component_direct', fail_seed)
    monkeypatch.setattr(solver, '_solve_component_admm', observe_admm)
    monkeypatch.setattr(solver, 'certify_quadratic_component_candidate', observe_proof)
    fit = _solve(owner, backend=backend, admm_abs_tol=1.)
    assert fit.is_optimal and fit.n_iter == 1
    assert len(completed) == 2
    assert [flag for flag, _ in attempts] == [True, False]
    np.testing.assert_array_equal(completed[0], [8., 8.])
    np.testing.assert_array_equal(attempts[0][1], completed[0])
    np.testing.assert_array_equal(attempts[1][1], [7., 9.])
    np.testing.assert_array_equal(fit.weights[:2], attempts[1][1])
    np.testing.assert_array_equal(fit.weights[2:], completed[1])
    assert fit.objective.hard_constraints_satisfied


@pytest.mark.parametrize('d, c, t, x, reason', [
    (.5, sys.float_info.max, .1875, .125, 'overflow'),
    (2.**511, 1., 2.**509, sys.float_info.max, 'underflow'),
])
def test_changed_loss_keeps_source_factors_even_when_curvature_is_lost(
    d, c, t, x, reason, backend,
):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (d, 0.)], [(0, 1, t)], measurement='p', confidence=[c],
    )
    model = sep.FitModel(sep.SquaredLoss(space='f')).bind(obs)
    built = problem._assemble_power_fit_problem(model)
    op = built.quadratic_operator
    assert built.edge_weight[0] == (math.inf if d == .5 else 0.)
    assert op.observation_graph.informative_components == ((0, 1),)
    a = Q(.5 / (d*d))
    rhs = float(Q(c) * a * (Q(t) / Q(d) - Q(1, 2)))
    assert math.isfinite(rhs) and rhs != 0.
    np.testing.assert_array_equal(op.observation_rhs, [rhs, -rhs])
    expected = float(Q(c) * a*a * Q(x))
    for apply in (op.observation_laplacian_matvec, op.regularized_normal_matvec):
        np.testing.assert_array_equal(apply([x, 0.]), [expected, -expected])
    for name in ('observation_laplacian', 'regularized_normal_matrix'):
        with pytest.raises(FloatingPointError, match=reason):
            getattr(op, name + '_' + backend)()
    for method in ('direct', 'admm'):
        fit = _solve(model, method, backend)
        assert fit.is_optimal and fit.objective.total == 0.
        assert Q(float(fit.weights[0])) - Q(float(fit.weights[1])) == (
            Q(t) / Q(d) - Q(1, 2)
        ) / a


def test_loss_rhs_and_affine_value_do_not_require_representable_contrasts():
    d = 2.**511
    obs = sep.resolve_separator_observations(
        [(0., 0.), (d, 0.)], [(0, 1, 3*d)], measurement='p',
    )
    model = sep.FitModel(sep.SquaredLoss(space='f')).bind(obs)
    built = problem._assemble_power_fit_problem(model)
    assert math.isinf(built.z_obs[0]) and built.edge_weight[0] == 0.
    q = 2.5 * 2.**-1023
    np.testing.assert_array_equal(built.quadratic_operator.observation_rhs, [q, -q])
    x = sys.float_info.max
    assert Q(x) * 2 > x
    residual = Q(.5) + Q(2.**-1023)*2*Q(x) - 3
    assert built.evaluate_objective([x, -x]) == pytest.approx(
        float(residual**2 / 2), abs=1.e-15,
    )


def test_once_rounded_entries_and_site_reference_have_separate_axes(backend):
    # Three repetitions give exact curvature 1.5 U. The regularized
    # diagonal is 2.5 U, which rounds to 2 U, just like the unregularized one.
    u = math.ulp(0.)
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.)], [(0, 1, .5), (1, 0, .5), (1, 0, .5)],
        confidence=[8*u]*3,
    )
    model = sep.FitModel(
        sep.SquaredLoss(space='p'), regularization=sep.L2Regularization(u, [4., -8.]),
    ).bind(obs)
    built = problem._assemble_power_fit_problem(model)
    np.testing.assert_array_equal(built.edge_weight, 0.)
    op = built.quadratic_operator
    for name in ('observation_laplacian', 'regularized_normal_matrix'):
        matrix = getattr(op, name + '_' + backend)()
        if backend == 'sparse':
            matrix = matrix.toarray()
        np.testing.assert_array_equal(matrix, [[2*u, -2*u], [-2*u, 2*u]])
    np.testing.assert_array_equal(op.regularized_normal_rhs, [4*u, -8*u])
    np.testing.assert_array_equal(op.regularized_normal_matvec([4., 0.]), [10*u, -6*u])
    # The matrix has lost rank. Its rounded entries cannot determine the mean.
    assert op.regularized_normal_nullity == 0
    _, subset = model._select([False, True, True])
    for selected, expected in ((model, [-.5, -3.5]), (subset, [0., -4.])):
        for method in ('direct', 'admm'):
            # Keep rho on the same scale as the subnormal model coefficients.
            fit = _solve(selected, method, backend, admm_rho=8*u)
            assert fit.is_optimal and fit.converged
            np.testing.assert_allclose(fit.weights, expected, atol=1.e-14, rtol=0.)
            np.testing.assert_array_equal(fit.target, .5)


def test_changed_loss_keeps_weak_reference_even_when_matrix_loses_rank(backend):
    obs = _images().subset([True, False])
    model = sep.FitModel(
        sep.SquaredLoss(space='p'),
        regularization=sep.L2Regularization(2.**-60, [1., 3.]),
    ).bind(obs)
    op = problem._assemble_power_fit_problem(model).quadratic_operator
    matrix = getattr(op, 'regularized_normal_matrix_' + backend)()
    if backend == 'sparse':
        matrix = matrix.toarray()
    np.testing.assert_array_equal(matrix @ [1., 1.], [0., 0.])
    assert op.regularized_normal_nullity == 0
    for method in ('direct', 'admm'):
        fit = _solve(model, method, backend)
        assert fit.is_optimal and fit.objective.total == 0.
        np.testing.assert_array_equal(fit.weights, [1., 3.])


def test_exact_matvec_cancellation_uses_both_original_loss_slopes():
    c = [0.8122821528136115, 1.515602483396167]
    obs = sep.resolve_separator_observations(
        [(0., 0.), (.5, 0.), (1., 0.)], [(0, 1, .25), (1, 2, .25)],
        confidence=c, measurement='p',
    )
    model = sep.FitModel(sep.SquaredLoss(space='f')).bind(obs)
    op = problem._assemble_power_fit_problem(model).quadratic_operator
    v = [0.23478916507397152, -0.052288531993703646, -0.20661448812522343]
    exact = sum(Q(c[k//2]) * 4 * (Q(v[1]) - Q(v[k])) for k in (0, 2))
    assert float(exact) == 0.002834850266057279
    assert op.regularized_normal_matvec(v)[1] == float(exact)


def test_diagonal_geometry_never_converts_rounded_predictions_or_squares_distance():
    points = [(0., 0.), (2.**40, 2.**40)]
    obs = sep.resolve_separator_observations(points, [(0, 1, 0.)], measurement='f')
    owner = sep.FitModel().bind(obs)
    position = replace(owner, mismatch=sep.SquaredLoss(space='p'))
    z = -2.**81
    assert obs.distance[0]**2 != obs.distance2[0]
    for model, expected in ((owner, 0.), (position, 2.**-27)):
        built = problem._assemble_power_fit_problem(model)
        assert built.predict_fraction([z, 0.])[0] == 0.
        assert built.predict_position([z, 0.])[0] == 2.**-13
        assert built.evaluate_objective([z, 0.]) == expected
        trial = _trial(built, [z, 0.])
        assert trial.rms_residual == 0. and trial.objective.total == expected


def test_shifted_regularized_reference_and_unequal_confidences(monkeypatch, backend):
    obs = _images(confidence=[2., 3.])
    owner = sep.FitModel(
        sep.SquaredLoss(space='p'),
        regularization=sep.L2Regularization(.125, [1., 5.]),
    ).bind(obs)
    op = problem._assemble_power_fit_problem(owner).quadratic_operator
    np.testing.assert_array_equal(op.observation_rhs, [-.625, .625])
    np.testing.assert_array_equal(op.regularized_normal_rhs, [-.5, 1.25])
    # At the reference mean, the L2 contribution is lambda*(z+4)^2/4.
    slopes = Q(.25), Q(1./6)
    curvature = 2*slopes[0]**2 + 3*slopes[1]**2
    rhs = -slopes[0] - Q(9, 4)*slopes[1]
    z = (rhs - Q(1, 4)) / (curvature + Q(1, 16))
    expected = [float(3 + z/2), float(3 - z/2)]

    def energy(x, y):
        r0, r1 = Q(1, 2) + slopes[0]*(x-y), Q(3, 4) + slopes[1]*(x-y)
        return r0*r0 + Q(3, 2)*r1*r1 + ((x-1)**2 + (y-5)**2)/16

    floor = energy(3 + z/2, 3 - z/2)
    solve = solver._solve_component_direct
    solved = []

    def observe(*args, **kwargs):
        result = solve(*args, **kwargs)
        solved.append(result.copy())
        return result

    monkeypatch.setattr(solver, '_solve_component_direct', observe)
    for method in ('direct', 'admm'):
        fit = _solve(owner, method, backend)
        assert fit.is_optimal and fit.solver == method and fit.n_iter > 0
        value = energy(*map(lambda x: Q(float(x)), fit.weights))
        assert 0 <= (value - floor) * 2**43 <= 2 * value
        assert fit.objective.total == pytest.approx(float(value), abs=1.e-15)
        np.testing.assert_allclose(fit.weights, expected, rtol=0., atol=1.e-13)
    # Both direct solution and actual optional seed used the same data and L2.
    np.testing.assert_allclose(solved, [expected]*2, rtol=0., atol=1.e-13)


def test_hard_only_row_omits_disabled_mismatch_before_admm_arithmetic(backend):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (2., 0.)], [(0, 1, 8.e307)], confidence=[0.],
    )
    model = sep.FitModel(
        sep.SquaredLoss(space='p'), feasible=sep.FixedValue(1., space='p'),
    ).bind(obs)
    fit = _solve(model, backend=backend)
    assert fit.is_optimal and fit.n_iter == 1
    assert fit.solver == 'admm' and fit.objective.total == 0.
    assert fit.objective.hard_constraints_satisfied
    np.testing.assert_array_equal(fit.weights, 0.)
    assert fit.target[0] == 8.e307 and fit.predicted[0] == .5
