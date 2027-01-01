"""Independent continuous-gap and representative checks for direct site fits (#242)."""

from fractions import Fraction as F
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
from pyvoro2.inverse.separator._identity import _source_identity


ETA = float.fromhex('0x1p-1074')
M = sys.float_info.max
ERROR = quad.QuadraticNumericalError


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


def _problem(strength, reference=None, rows=((0, 1, .5),), *, points=None,
             confidence=None, loss='fraction', model_terms=None, **options):
    if points is None:
        points = [(i, 0.) for i in range(len(strength))]
    obs = sep.resolve_separator_observations(
        points, rows, allow_empty=True, **options,
        confidence=[4.] * len(rows) if confidence is None else confidence,
    )
    model = sep.FitModel(
        sep.SquaredLoss(space=loss),
        regularization=sep.L2Regularization(strength, reference),
        **(model_terms or {}),
    )
    return sep.build_power_fit_problem(obs, model=model.bind(obs))


def _q(value):
    return F.from_float(float(value))


def _oracle(p, sites):
    """Build weighted equations independently. Fix a free origin only to solve."""
    n = len(sites)
    equations = []
    obs = p.constraints
    for i, j, a, b, y, c in zip(
        obs.i, obs.j, p.alpha, p.beta, p.loss_target, p.confidence,
    ):
        if not c or i not in sites:
            continue
        row = [F(0)] * n
        row[sites.index(i)], row[sites.index(j)] = _q(a), -_q(a)
        equations.append((row, _q(y) - _q(b), _q(c)))
    anchored = False
    for k, site in enumerate(sites):
        lam = p.regularization_strength[site]
        if lam:
            anchored = True
            row = [F(0)] * n
            row[k] = F(1)
            equations.append((row, _q(p.regularization_reference[site]), _q(lam)))

    def energy(w):
        return sum((c * (sum(x*v for x, v in zip(row, w)) - y)**2
                    for row, y, c in equations), F(0)) / 2

    matrix = [[F(0)] * (n + 1) for _ in sites]
    for row, y, c in equations:
        for i, x in enumerate(row):
            for j, v in enumerate([*row, y]):
                matrix[i][j] += c*x*v
    if not anchored:
        matrix[0][0] += 1
    for j in range(n):
        pivot = matrix[j][j]
        matrix[j] = [x / pivot for x in matrix[j]]
        for k in range(n):
            if k != j:
                matrix[k] = [a - matrix[k][j]*b
                             for a, b in zip(matrix[k], matrix[j])]
    optimum = [row[-1] for row in matrix]
    return energy, energy(optimum), optimum, n if anchored else n - 1


def _check(p, w, blocks=None):
    if blocks is None:
        blocks = [list(range(len(w)))]
    for sites in blocks:
        energy, minimum, optimum, dimension = _oracle(p, sites)
        value = energy([_q(w[i]) for i in sites])
        assert 0 <= (value - minimum) * 2**43 <= max(1, dimension) * value
        if dimension == len(sites):
            for i, expected in zip(sites, optimum):
                assert math.isclose(w[i], float(expected), abs_tol=1e-13, rel_tol=1e-13)
    return w


def _fit(p, backend):
    return sep.fit_weights_from_separators(
        _source_identity(p.constraints).points, p.constraints, model=p.model,
        solver='direct', linear_backend=backend, connectivity_check='diagnose',
    )


def _refused(p, backend):
    fit = _fit(p, backend)
    assert fit.status == 'numerical_failure' and not fit.converged
    assert fit.weights is fit.radii is fit.objective is fit.weight_shift is None
    assert fit.to_report(p.constraints)['weights'] is None


def _weights(p, backend):
    fit = _fit(p, backend)
    assert fit.is_optimal and fit.converged
    assert fit.objective == p.objective_breakdown(fit.weights)
    return fit.weights


def _solve(p, backend, blocks=None):
    return _check(p, _weights(p, backend), blocks)


def _args(p):
    return (p.constraints.i, p.constraints.j, p.alpha, p.beta, p.loss_target,
            p.confidence, p.regularization_reference, p.regularization_strength)


def _certify(p, w, backend, recover=False):
    return _check(p, quad.certify_quadratic_component_candidate(
        *_args(p), np.asarray(w), backend=backend, allow_recovery=recover,
    ))


def test_false_minimum_positive_curvature(backend):
    p = _problem([1., 0.], confidence=[2.**-48])
    energy, minimum, _, _ = _oracle(p, [0, 1])
    h = F(1, 2**50)
    assert minimum == 0 and energy([0, 1]) == h / 2
    assert h**2 / energy([0, 1]) == F(1, 2**49) < F(1, 2**42)
    with pytest.raises(ERROR):
        _certify(p, [0., 1.], backend)
    for result in (_certify(p, [0., 1.], backend, True), _solve(p, backend)):
        np.testing.assert_array_equal(result, [0., 0.])


@pytest.mark.parametrize('lam', [1e-17, ETA])
@pytest.mark.parametrize('a', [0, 1])
def test_weak_offset_and_full_proof_dimension(backend, lam, a):
    order = [a, 1 - a]
    p = _problem(np.array([lam, 0.])[order], np.array([1., 3.])[order],
                 [(a, 1-a, .5), (a, 1-a, .75)])
    assert _oracle(p, [0, 1])[1] == F(1, 16)
    np.testing.assert_array_equal(_solve(p, backend)[order], [1., .75])
    prepared = quad._prepare_quadratic(*_args(p))
    assert prepared.n_unknowns == 1 and prepared.anchor == a
    inside = np.array([1., .75 + 2.**-23])[order]
    outside = inside.copy()
    outside[1-a] = math.nextafter(outside[1-a], math.inf)
    for w, valid in ((inside, True), (outside, False)):
        gap, value, *_ = quad._tiny_exact_objective_gap(prepared, w, required_mean=None)
        assert gap == (_q(w[1-a]) - F(3, 4))**2
        assert gap * 2**43 > value
        assert (gap * 2**42 <= value) == valid
        if valid:
            candidate = quad.certify_quadratic_component_candidate(
                *_args(p), w, backend=backend, allow_recovery=False,
            )
            np.testing.assert_array_equal(candidate, w)
        else:
            with pytest.raises(ERROR):
                _certify(p, w, backend)
            np.testing.assert_array_equal(
                _certify(p, w, backend, True)[order], [1., .75],
            )


def test_staged_zero_and_unrepresentable_zero(backend):
    rows = [(0, 1, .75)]
    p = _problem([ETA, 0.], [.5, -M], rows, confidence=[4*ETA])
    np.testing.assert_array_equal(p.quadratic_operator.regularized_normal_rhs, [0., 0.])
    assert p.evaluate_objective([0., 0.]) == p.evaluate_objective([.5, 0.]) == 0.
    assert _oracle(p, [0, 1])[0]([0, 0]) == _q(ETA)/4
    with pytest.raises(ERROR):
        _certify(p, [0., 0.], backend)
    for w in (_solve(p, backend), _certify(p, [0., 0.], backend, True)):
        np.testing.assert_array_equal(w, [.5, 0.])

    p = _problem([1., 0.], [1., 3.], rows, points=[(0., 0.), (1.25, 0.)])
    _, minimum, optimum, _ = _oracle(p, [0, 1])
    assert p.alpha[0] == .32 and minimum == 0
    assert optimum[1] == F(1261007895663739, 5764607523034235)
    rounded = np.array(list(map(float, optimum)))
    assert p.predict_measurement(rounded)[0] == .75
    for recover in (False, True):
        with pytest.raises(ERROR):
            _certify(p, rounded, backend, recover)
    _refused(p, backend)


def _zero_chain(n, m, target):
    return ([(1, 0, target)] * (m-n+2)
            + [(k, k+1, .5) for k in range(1, n-1)])


def test_fully_anchored_reference_despite_rounded_residual(backend):
    rows = _zero_chain(17, 16, .05)
    ref = np.array([1.] + [.1]*16)
    assert F(1, 2) + (_q(.1) - 1) / 2 == _q(.05)
    assert .5 + .5*(.1-1.) - .05 == -2.**-56
    fit = sep.fit_weights_from_separators(
        [(k, 0.) for k in range(17)], rows, confidence=[4.]*16,
        solver='direct', linear_backend=backend,
        model=sep.FitModel(regularization=sep.L2Regularization(1., ref)),
    )
    assert fit.is_optimal and fit.objective_breakdown.total == 0.
    np.testing.assert_array_equal(fit.weights, ref)
    for strength in (np.ones(17), np.arange(1., 18.)):
        p = _problem(strength, ref, rows)
        np.testing.assert_array_equal(_solve(p, backend), fit.weights)


def test_full_reference_requires_exact_residual_sign():
    # The residual is ETA/2. Its interval contains zero and its square vanishes.
    source = quad._quadratic_source(
        [0], [1], [ETA], [.5], [.5], [4.], [.5, 0.], 1.,
    )
    assert quad._quadratic_objective(source, source.reference) == 0.
    assert quad._zero_objective_candidate(source) is None


@pytest.mark.parametrize('n, m', [(16, 15), (17, 16), (2, 256), (2, 257)])
def test_partial_zero_requires_complete_endpoint(backend, n, m):
    delta = (_q(.1) - _q(.5)) / _q(.5)
    assert 1 + delta == _q(.2) and 1 + float(delta) != .2
    assert .5 + .5*(.2-1.) - .1 == -2.**-55
    p = _problem([1.] + [0.]*(n-1), [1.] + [-M]*(n-1), _zero_chain(n, m, .1))
    expected = np.array([1.] + [.2]*(n-1))
    result = _weights(p, backend)
    np.testing.assert_array_equal(result, expected)
    supplied = expected.copy()
    supplied[1:] = 1 + float(delta)
    with pytest.raises(ERROR):
        quad.certify_quadratic_component_candidate(
            *_args(p), supplied, backend=backend, allow_recovery=False,
        )
    np.testing.assert_array_equal(supplied[1:], 1 + float(delta))


def test_zero_between_seeded_regions_and_on_cycles(backend):
    rows = _zero_chain(17, 16, .1) + [(16, 1, .5), (0, 1, -M)]
    ref = [1.] + [-M]*15 + [.2]
    lam = [1.] + [0.]*15 + [.5]
    for order in (np.arange(17), np.arange(16, -1, -1)):
        p = _problem(
            np.array(lam)[order], np.array(ref)[order], rows,
            points=[(k, 0.) for k in order], ids=order, index_mode='id',
            confidence=[4.]*17 + [0.],
        )
        result = _weights(p, backend)
        np.testing.assert_array_equal(result[order], [1.] + [.2]*16)
    # A spanning forest alone cannot prove agreement on the other edges.
    for bad in (
        _problem(lam, [*ref[:-1], math.nextafter(.2, 1.)], rows[:-1]),
        _problem(lam, ref, rows[:-1] + [(1, 0, math.nextafter(.1, 1.))]),
        _problem(lam, ref, rows[:-2] + [(16, 1, math.nextafter(.5, 1.))]),
    ):
        source = quad._quadratic_source(*_args(bad))
        assert quad._zero_objective_candidate(source, recover=True) is None


def test_inconsistent_rows_can_have_certified_positive_minimum(backend):
    rows = [(1, 0, math.nextafter(.1, y)) for y in (0., 1.)]
    p = _problem([1., 0.], [1., -M], rows)
    assert _oracle(p, [0, 1])[1] == 4*_q(math.ulp(.1))**2
    np.testing.assert_array_equal(_solve(p, backend), [1., .2])


@pytest.mark.parametrize('n, m', [(256, 4096), (257, 4096), (2, 4097)])
def test_known_reference_is_not_a_graph_search(n, m):
    i, j, y = zip(*_zero_chain(n, m, .05), (0, 1, -M))
    a = np.full(m+1, .5)
    ref = np.array([1.] + [.1]*(n-1))
    ref.setflags(write=False)
    args = (i, j, a, a, y, [4.]*m + [0.], ref)
    full = quad._quadratic_source(*args, 1.)
    candidate = quad._zero_objective_candidate(full)
    np.testing.assert_array_equal(candidate, ref)
    assert not np.shares_memory(candidate, ref)
    partial = quad._quadratic_source(*args, [1.] + [0.]*(n-1))
    recovered = quad._zero_objective_candidate(partial, recover=True)
    if n == 256 and m == 4096:
        np.testing.assert_array_equal(recovered, ref)
    else:
        assert recovered is None


def test_zero_propagation_checks_the_range_of_the_endpoint():
    def recover(target):
        source = quad._quadratic_source(
            [0], [1], [.5], [0.], [target], [1.], [M, 0.], [1., 0.],
        )
        return quad._zero_objective_candidate(source, recover=True)

    # Walk i to j. A difference of 2*M is valid, an endpoint of 3*M is not.
    np.testing.assert_array_equal(recover(M), [M, -M])
    assert recover(-M) is None


def test_exact_zero_after_design_loss(backend):
    # Force recovery independently of factorization. The active midpoints
    # have equal endpoints but their slopes cannot share a binary64 scale.
    i, j, y = zip(*_zero_chain(17, 16, .1))
    a = [.5, M, ETA] + [.5]*13
    args = (i, j, a, [.5]*16, y, [4.]*16, [1.] + [-M]*16, [1.] + [0.]*16)
    with pytest.raises(ERROR, match='coefficient range'):
        quad._prepare_quadratic(*args)
    result = quad.solve_quadratic_component(*args, backend=backend)
    np.testing.assert_array_equal(result, [1.] + [.2]*16)
    # The same failed design must stay failed for a nonrepresentable endpoint.
    a[0] = .32
    with pytest.raises(ERROR, match='coefficient range'):
        quad.solve_quadratic_component(*args, backend=backend)


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 0, 1], [1, 2, 0]])
@pytest.mark.parametrize('reverse', [True, False])
def test_partial_endpoints(backend, order, reverse):
    ids = np.array([2**53 + 1, 2**53, 11])
    rows = [(ids[0], ids[1], .5), (ids[1], ids[2], .5)]
    p = _problem(np.array([1., 0., 3.])[order], np.array([1., -M, 3.])[order],
                 rows[::-1] if reverse else rows, ids=ids[order], index_mode='id',
                 points=[(i, 0.) for i in order])
    assert _oracle(p, [0, 1, 2])[1] == F(3, 5)
    by_id = dict(zip(ids[order], _solve(p, backend)))
    np.testing.assert_allclose([by_id[i] for i in ids], [1.6, 2.2, 2.8], atol=1e-14)


@pytest.mark.parametrize('u, strengths, ref, expected', [
    (0., [M, M], [1., 1.], 1.), (0., [M, ETA], [0., M], ETA),
    (M, [1., 1.], [-M, -M], -M),
])
def test_offset_range(u, strengths, ref, expected):
    w = quad._recover_offset(np.full(2, u), np.array(strengths), np.array(ref))
    np.testing.assert_array_equal(w, [expected] * 2)


@pytest.mark.parametrize('lam, ref, ideal, cost', [
    ([1., 0.], [3., -7.], [3., 75/13], 25/416),
    ([1., 3.], [0., 0.], [-27/121, 9/121], 1429/3872),
    ([3., 1.], [0., 0.], [-9/121, 27/121], 1429/3872),
    ([1/30, 1/10], [0., 0.], [-135/83, 45/83], 359/2656),
    ([0., 0.], None, None, 25/416),
])
@pytest.mark.parametrize('swap, reverse, flip', [
    (False, False, False), (True, False, True),
    (False, True, True), (True, True, False),
])
def test_periodic_images(backend, lam, ref, ideal, cost, swap, reverse, flip):
    order = [1, 0] if swap else [0, 1]
    ids = np.array([2**53, 2**53 + 1])
    points = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
    cell = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
    rows = [(ids[1], ids[0], .75, (-k, 0, 0)) if flip else
            (ids[0], ids[1], .25, (k, 0, 0)) for k in (-2, -1)]
    if reverse:
        rows.reverse()
    for loss in ('position', 'fraction'):
        reference = None if ref is None else np.array(ref)[order]
        p = _problem(np.array(lam)[order], reference,
                     rows, confidence=[1., 1.], points=points[order], loss=loss,
                     ids=ids[order], index_mode='id', domain=cell)
        w = _solve(p, backend)
        by_id = dict(zip(ids[order], w))
        z = by_id[ids[0]] - by_id[ids[1]]
        if not any(lam):
            assert w[0] == 0.
            assert z == pytest.approx(-36/13 if loss == 'position' else -234/97)
        if loss == 'position':
            if ideal:
                np.testing.assert_allclose([by_id[i] for i in ids], ideal, atol=1e-14)
            assert p.evaluate_objective(w) == pytest.approx(cost, abs=1e-15)
        source = sep.build_power_fit_problem(p.constraints)
        np.testing.assert_array_equal(p.predict_measurement(w),
                                      source.predict_measurement(w))
        original = source.edge_diagnostics(w)
        actual = p.edge_diagnostics(w)
        for name in ('alpha', 'beta', 'edge_weight', 'z_obs', 'z_fit', 'residual'):
            np.testing.assert_array_equal(
                getattr(actual, name), getattr(original, name),
            )


def test_only_free_block_and_disabled_bridge(backend):
    rows = [(2, 3, .75), (0, 1, .5), (1, 2, .5), (0, 1, .75), (2, 3, .75)]
    p = _problem(
        [ETA, 0., 0., 0., 2.], [1., -M, 8., 10., 17.], rows,
        confidence=[4., 4., 0., 4., 4.],
        model_terms=dict(feasible=sep.Interval(.1, .2, applicable=False),
                         penalties=(sep.SoftIntervalPenalty(.1, .2, 0.),)),
    )
    for problem in (p, pickle.loads(pickle.dumps(p))):
        w = _solve(problem, backend, [[0, 1], [2, 3], [4]])
        np.testing.assert_array_equal(w, [1., .75, 9.25, 8.75, 17.])
    # Recovery of the second block must also satisfy the final gauge.
    bad = np.array([1., .75, 0., 0., 17.])
    repaired = solver._certify_final_quadratic_weights(
        p, bad, list(solver._fit_components(p)), backend=backend,
        components_already_certified=False,
    )
    _check(p, repaired, [[0, 1], [2, 3], [4]])
    np.testing.assert_array_equal(repaired, w)
    for name in ('regularization_strength', 'regularization_reference'):
        edited = pickle.loads(pickle.dumps(p))
        object.__setattr__(edited, name, np.ones(5))
        with pytest.raises(ValueError, match=name):
            sep.build_power_fit_result(edited, w, status='trial', converged=False)
        with pytest.raises(ValueError, match=name):
            solver._fit_power_weights_resolved(
                edited, solver='direct', linear_backend=backend, r_min=0.,
                weight_shift=None, connectivity_check='diagnose', admm_rho=1.,
                admm_max_iter=1, admm_abs_tol=1.e-6, admm_rel_tol=1.e-5,
            )


def test_alignment_cannot_destroy_contrast_or_hide_failure(backend):
    p = _problem([1., 0., 0., 0.], [1., 0., 2.**55, 2.**55],
                 [(0, 1, .5), (2, 3, .75)])
    _refused(p, backend)
    with pytest.raises(ERROR):
        solver._certify_final_quadratic_weights(
            p, np.array([1., 1., 0., -.5]), list(solver._fit_components(p)),
            backend=backend, components_already_certified=True,
        )
    for reverse in (False, True):
        # The large cost belongs to an unrelated component.
        points = [(0., 0.), (1.25, 0.), (2., 0.), (3., 0.)]
        rows = [(0, 1, .75), (2, 3, .25), (2, 3, .75)]
        p = _problem([1., 0., 1., 0.], [1., 3., 0., 0.],
                     rows[::-1] if reverse else rows, points=points,
                     confidence=[4., 2.**80, 2.**80][::-1 if reverse else 1])
        _refused(p, backend)


@pytest.mark.parametrize('lam', [0., 1., ETA])
@pytest.mark.parametrize('rows', [[], [(0, 1, .5), (0, 1, .75)]])
def test_constant_site_terms_use_scalar_path(backend, lam, rows):
    p = _problem([lam]*3, [1., 3., 7.], rows)
    scalar = sep.fit_weights_from_separators(
        [(i, 0.) for i in range(3)], p.constraints, linear_backend=backend,
        model=sep.FitModel(regularization=sep.L2Regularization(lam, [1., 3., 7.])),
    )
    if not scalar.is_optimal:
        # The scalar baseline can lose rank or hit strict matmul underflow.
        assert lam == ETA and rows
        assert scalar.status == 'numerical_failure'
        _refused(p, backend)
        return
    actual = _solve(p, backend, [[0, 1], [2]] if rows else [[0], [1], [2]])
    np.testing.assert_array_equal(actual, scalar.weights)


@pytest.mark.parametrize('lam', [1e-17, ETA])
def test_uniform_translation_before_direct_certification(lam):
    p = _problem([lam, lam], [1., 3.], [(0, 1, .5), (0, 1, .75)])
    prepared = quad._prepare_quadratic(*_args(p))
    # Exactly the right contrast, but a common bias of one. C1 alone
    # legitimately accepts that bias for either weak anchor strength.
    biased = np.array([3.125, 2.875])
    energy, minimum, _, _ = _oracle(p, [0, 1])
    cost = energy(list(map(_q, biased)))
    assert 0 < (cost - minimum)*2**42 < cost
    checked = quad.certify_quadratic_component_candidate(
        *_args(p), biased, backend='dense', allow_recovery=False,
    )
    np.testing.assert_array_equal(checked, [3.125, 2.875])

    class BiasedFactor(quad._CertificationFactor):
        def solve(self, rhs):
            return np.ldexp(biased - 2., -prepared.variable_exponent)

    assert not np.any(prepared.rhs_parts[1])
    w = quad._solve_prepared_quadratic(prepared, BiasedFactor(prepared))
    np.testing.assert_array_equal(_check(p, w), [2.125, 1.875])


@pytest.mark.parametrize('unknown, ref, exponent', [
    ([M, M], [-M, -M], 2),  # Both the unscaled values and the shift overflow.
    ([M, M], [1., 3.], 0),  # Rounding the shift first would erase the mean.
    ([1., 1., 1.], [M, 1., -M], 0),
    ([ETA, -ETA], [ETA, ETA], -1),  # Unscaling first loses half an ulp.
])
def test_uniform_offset_rounds_only_final_coordinates(unknown, ref, exponent):
    u = [_q(x) * F(2)**exponent for x in unknown]
    shift = (sum(map(_q, ref)) - sum(u)) / len(u)
    expected = [float(x + shift) for x in u]
    w = quad._recover_uniform_offset(np.array(unknown), np.array(ref), exponent)
    np.testing.assert_array_equal(w, expected)


def test_uniform_translation_must_recheck_rounded_contrast():
    p = _problem([ETA]*2, [2.**55]*2, [(0, 1, .5), (0, 1, .75)])
    prepared = quad._prepare_quadratic(*_args(p))
    before = np.array([.125, -.125])
    np.testing.assert_array_equal(quad.certify_quadratic_component_candidate(
        *_args(p), before, backend='dense', allow_recovery=False,
    ), before)

    class ContrastFactor(quad._CertificationFactor):
        def solve(self, rhs):
            return np.ldexp(before, -prepared.variable_exponent)

    # Translation to 2**55 rounds both coordinates to the same value.
    # The excellent proof for the input cannot cover the lost contrast.
    with pytest.raises(ERROR):
        quad._solve_prepared_quadratic(prepared, ContrastFactor(prepared))


@pytest.mark.parametrize('lam', [1e-17, ETA])
@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0]])
@pytest.mark.parametrize('reverse', [False, True])
def test_uniform_local_block_and_cell_boundary(backend, lam, order, reverse):
    points = [(i, 0.) for i in order]
    left, middle, isolate = map(order.index, range(3))
    rows = [(left, middle, y) for y in (.5, .75)]
    if reverse:
        rows.reverse()
    ref = np.array([1., 3., 2.])[order]
    scalar = sep.fit_weights_from_separators(
        points, rows, confidence=[4., 4.], solver='direct', linear_backend=backend,
        model=sep.FitModel(regularization=sep.L2Regularization(lam, ref)),
    )
    for strength in ([lam]*3, [lam, lam, 1.]):
        p = _problem(np.array(strength)[order], ref, rows, points=points)
        if not scalar.is_optimal:
            # Only the existing singular sparse KKT or strict dense projection
            # failures can prevent generation. Ordinary dense must succeed.
            assert scalar.status == 'numerical_failure'
            if backend == 'sparse':
                assert 'singular' in scalar.status_detail
            else:
                assert lam == ETA and np.geterr()['under'] == 'raise'
                assert 'underflow' in scalar.status_detail
            _refused(p, backend)
            continue
        w = _solve(p, backend, [[left, middle], [isolate]])
        np.testing.assert_array_equal(w, scalar.weights)
        np.testing.assert_allclose(w[[left, middle]], [2.125, 1.875],
                                   rtol=0., atol=1e-13)
        assert w[isolate] == 2.
    if scalar.is_optimal:
        box = planar.Box(((-1., 3.), (-1., 1.)))
        result = planar.compute(
            points, domain=box, mode='power', weights=scalar.weights,
        )
        cell = next(c for c in result.to_cells() if c['id'] == middle)
        xs = [v[0] for v in cell['vertices']]
        np.testing.assert_allclose([min(xs), max(xs)], [.625, 1.4375],
                                   rtol=0., atol=1e-13)


def test_terms_and_validation_precede_shortcuts(backend):
    p = _problem([0., 1.], [4., 5.], confidence=[0.])
    np.testing.assert_array_equal(_solve(p, backend, [[0], [1]]), [4., 5.])
    with pytest.raises(ValueError, match='shape'):
        quad.solve_quadratic_component(*_args(p)[:-1], np.ones(1), backend=backend)
    for options in (dict(feasible=sep.FixedValue(.5)),
                    dict(penalties=(sep.SoftIntervalPenalty(.1, .9, 1.),))):
        constrained = _problem([1., 0.], confidence=[0.], model_terms=options)
        with pytest.raises(ValueError, match="solver='direct'"):
            _fit(constrained, backend)
    for slope in (0., math.inf):
        with pytest.raises(ERROR):
            quad.solve_quadratic_component(
                [0], [1], [slope], [.5], [.5], [1.], np.zeros(2), [1., 0.],
                backend=backend,
            )


def _grid(n, cycle, several):
    # Two horizontal lines joined by vertical unit edges at their ends.
    if cycle:
        half = n // 2
        points = [(k, 0) for k in range(half)] + [(k, 1) for k in reversed(range(half))]
    else:
        points = [(k, 0) for k in range(n)]
    w = (np.arange(n) % 5) / 16.
    edges = [(i, (i+1) % n) for i in range(n if cycle else n-1)]
    rows = [(i, j, .5 + (w[i]-w[j])/2 + noise)
            for i, j in edges for noise in (-1/16, 1/16)]
    lam = np.zeros(n)
    if several:
        lam[::7] = 1.
    else:
        lam[-1] = ETA
    p = _problem(lam, np.where(lam > 0, w, -M), rows, points=points)
    return p, w, edges


@pytest.mark.parametrize('n, cycle, several', [
    (17, False, False), (20, True, True), (258, True, False), (258, False, True),
])
def test_beyond_tiny_oracle(backend, n, cycle, several, monkeypatch):
    p, exact, edges = _grid(n, cycle, several)
    np.testing.assert_array_equal(p.alpha, .5)
    assert not quad._can_use_tiny_exact_oracle(quad._prepare_quadratic(*_args(p)))
    if backend == 'sparse':
        def no_dense(*args, **kwargs):
            pytest.fail('sparse solve attempted dense site storage')

        monkeypatch.setattr(quad._PreparedQuadratic, 'dense_design', no_dense)
        monkeypatch.setattr(quad, '_exact_fraction_solve', no_dense)
        monkeypatch.setattr(np.linalg, 'solve', no_dense)
    # Opposite residuals cancel. Each edge contributes 1/64 at the minimum
    # and exactly the squared error in its contrast above that.
    floor = F(len(edges), 64)

    def gap(w):
        delta = [_q(a)-_q(b) for a, b in zip(w, exact)]
        return sum((delta[i]-delta[j])**2 for i, j in edges) + sum(
            _q(lam)*x*x/2 for lam, x in zip(p.regularization_strength, delta)
        )

    result = _weights(p, backend)
    error = gap(result)
    assert 0 <= error * 2**43 <= n * (floor + error)
    np.testing.assert_allclose(result, exact, atol=1e-10, rtol=0.)
    if not several:
        assert result[-1] == exact[-1]
    for d in (0., 2.**-10):
        w = exact.copy()
        w[1] += d
        assert gap(w) == 2 * _q(d)**2
        if d:
            assert gap(w)*2**43 > n*(floor + gap(w))
            with pytest.raises(ERROR):
                quad.certify_quadratic_component_candidate(
                    *_args(p), w, backend=backend, allow_recovery=False,
                )
        else:
            np.testing.assert_array_equal(quad.certify_quadratic_component_candidate(
                *_args(p), w, backend=backend, allow_recovery=False,
            ), w)


@pytest.mark.parametrize('n, m, tiny, zero', [
    (16, 256, True, True), (17, 256, False, True), (16, 257, False, True),
    (256, 4096, False, True), (257, 4096, False, False), (256, 4097, False, False),
])
def test_work_limits_do_not_change_exact_zero(n, m, tiny, zero):
    i = np.arange(m) % (n-1)
    lam = np.zeros(n)
    lam[1] = ETA
    rows = np.full(m, .5)
    args = (i, i+1, rows, rows, rows, np.ones(m), np.ones(n), lam)
    source = quad._quadratic_source(*args)
    assert quad._can_use_tiny_exact_oracle(source) == tiny
    assert (quad._zero_objective_candidate(source) is not None) == zero
    np.testing.assert_array_equal(
        quad.solve_quadratic_component(*args, backend='dense'), 1.,
    )
    w = quad.certify_quadratic_component_candidate(
        *args, np.ones(n), backend='dense', allow_recovery=False,
    )
    np.testing.assert_array_equal(w, 1.)


@pytest.mark.parametrize('n, m', [(8192, 65536), (8193, 65537)])
def test_linear_storage_certificate(n, m):
    i = (np.arange(m) // 2) % (n-1)
    lam = np.zeros(n)
    lam[0] = 1.
    rows = np.full(m, .5)
    targets = np.resize([.4375, .5625], m)
    if m % 2:
        targets[-1] = .5
    args = (i, i+1, rows, rows, targets, np.ones(m), np.zeros(n), lam)
    # No dense design or rational solve, including above the scalar work budget.
    np.testing.assert_array_equal(quad.certify_quadratic_component_candidate(
        *args, np.zeros(n), backend='dense', allow_recovery=False,
    ), 0.)
    bad = np.zeros(n)
    bad[-1] = 1.
    with pytest.raises(ERROR):
        quad.certify_quadratic_component_candidate(
            *args, bad, backend='dense', allow_recovery=False,
        )


def test_same_backend_augmented_recovery(backend, monkeypatch):
    p = _problem([1., 0., 3.], [1., -M, 3.], [(0, 1, .5), (1, 2, .5)])
    calls = []
    augmented = quad._make_factor

    def fail_normal(prepared, requested):
        calls.append(('normal', requested))
        raise ERROR('normal candidate unavailable')

    def observe(prepared, requested):
        calls.append(('augmented', requested))
        return augmented(prepared, requested)

    monkeypatch.setattr(quad, '_make_normal_factor', fail_normal)
    monkeypatch.setattr(quad, '_make_factor', observe)
    _solve(p, backend)
    assert calls == [('normal', backend), ('augmented', backend)]


def test_range_exit_is_not_a_free_mode():
    common = ([0, 1], [1, 2], [1., 1.], [0., 0.])
    with pytest.raises(ERROR, match='coefficient range'):
        quad._prepare_quadratic(
            [0, 1], [1, 2], [M, ETA], [0., 0.], [1., 1.], [1., 1.],
            np.zeros(3), [1., 0., 0.],
        )
    with pytest.raises(ERROR, match='right-hand-side range'):
        quad._prepare_quadratic(
            *common, [M, ETA], [1., 1.], np.zeros(3), [1., 0., 0.],
        )
    with pytest.raises(ERROR, match='L2 curvature'):
        quad._prepare_quadratic(
            [0, 1], [1, 2], [M, M], [0., 0.], [1., 1.], [1., 1.],
            np.zeros(3), [ETA, 0., 1.],
        )
    with pytest.raises(ERROR, match='L2 right-hand-side'):
        quad._prepare_quadratic(
            *common, [M, 0.], [1., 1.], np.array([ETA, M, -ETA]), [1., 0., 1.],
        )


def test_loose_tree_and_exact_gap_are_distinct(backend):
    # Alternating errors around a square make every spanning tree loose.
    # The exact gap is inside C1.
    rows = [(i, (i+1) % 4, y) for i in range(4) for y in (.4375, .5625)]
    p = _problem([1., 0., 0., 0.], rows=rows,
                 points=[(0, 0), (1, 0), (1, 1), (0, 1)])
    w = np.array([0., 5., 0., 5.]) * 2.**-26
    energy, floor, _, dim = _oracle(p, [0, 1, 2, 3])
    value = energy(list(map(_q, w)))
    assert floor == F(1, 16) and value - floor == F(25, 2**50)
    assert (value-floor)*2**43 < dim*value
    assert not quad._tree_gap_certified(quad._quadratic_source(*_args(p)), w)
    accepted = quad.certify_quadratic_component_candidate(
        *_args(p), w, backend=backend, allow_recovery=False,
    )
    np.testing.assert_array_equal(accepted, w)
    np.testing.assert_array_equal(_certify(p, w, backend, True), np.zeros(4))


def test_changed_replacement_on_sole_free_block(backend, monkeypatch):
    # The free block's exact replacement is (2**53, 1, -2**53). Its rounded
    # mean is zero, so enforcing 1/3 changes only the middle weight.
    p = _problem([0., 0., 0., 1.], [1., 0., 0., 0.],
                 [(0, 1, 2.**52), (2, 1, -2.**52)])
    attempts = []
    certify = solver.certify_quadratic_component_candidate

    def trace(*args, **kwargs):
        attempts.append((kwargs['allow_recovery'], args[-1].copy()))
        return certify(*args, **kwargs)

    monkeypatch.setattr(solver, 'certify_quadratic_component_candidate', trace)
    with pytest.raises(ERROR):
        solver._certify_final_quadratic_weights(
            p, np.zeros(4), list(solver._fit_components(p)), backend=backend,
            components_already_certified=False,
        )
    assert [flag for flag, _ in attempts] == [True, False]
    np.testing.assert_array_equal(attempts[1][1], [2.**53, 4/3, -2.**53])


def test_extreme_multiple_anchors_and_split_rhs(backend):
    p = _problem([M, ETA], [0., M], [(0, 1, .5), (0, 1, .75)])
    result = _solve(p, backend)
    assert result[0] == ETA
    p = _problem([ETA, 0., ETA], [1., -M, 3.],
                 [(i, i+1, y) for i in range(2) for y in (.5, .75)])
    np.testing.assert_allclose(_solve(p, backend), [2.25, 2., 1.75], atol=1e-14)
    p = _problem([2., 0., 3.], [.1, M, .7], [(0, 1, .3), (1, 2, .8)],
                 confidence=[2., 3.])
    prepared = quad._prepare_quadratic(*_args(p))
    assert np.any(prepared.observation_rhs_low)
    assert np.any(prepared.regularization_rhs_low)
    assert prepared.regularization_rhs.size == 2
    _solve(p, backend)


def test_tiny_recovery_after_design_loss(backend):
    # Both active data rows have residual +/-1 at zero. A positive anchor
    # disappears on scaling, so only a source proof can justify the result.
    args = ([0, 0, 1, 1], [1, 1, 2, 2], [M]*4, [0.]*4, [1., -1.]*2,
            [1.]*4, np.zeros(3), [ETA, 0., 1.])
    with pytest.raises(ERROR, match='L2 curvature'):
        quad._prepare_quadratic(*args)
    result = quad.solve_quadratic_component(*args, backend=backend)
    np.testing.assert_array_equal(result, 0.)
    np.testing.assert_array_equal(quad.certify_quadratic_component_candidate(
        *args, result, backend=backend, allow_recovery=False,
    ), result)


@pytest.mark.parametrize('bad_first', [True, False])
def test_direct_failure_preserves_completed_work(backend, bad_first):
    points = [(0, 0), (1.25 if bad_first else 1., 0),
              (2, 0), (3. if bad_first else 3.25, 0)]
    fit = sep.fit_weights_from_separators(
        points, [(0, 1, .75), (2, 3, .75)], linear_backend=backend,
        connectivity_check='none',
    )
    assert fit.status == 'numerical_failure' and not fit.converged
    assert (fit.solver, fit.linear_backend) == ('direct', backend)
    assert fit.n_iter == int(not bad_first)
    assert fit.weights is fit.radii is fit.objective_breakdown is None
