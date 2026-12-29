"""Public separator products against exact binary64-input site sums (#218)."""

import math
import sys
import warnings
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from pyvoro2.inverse import separator as sep


M = sys.float_info.max
U = math.ulp(0.0)
STAR = [(0., 0.), (.5, 0.), (-.5, 0.), (0., .5), (0., -.5)]


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        before = np.geterr()
        yield
        assert np.geterr() == before


def _problem(points, pairs, confidence, *, strength=0., reference=None):
    obs = sep.resolve_separator_observations(
        points, [(i, j, .5) for i, j in pairs],
        confidence=confidence, allow_empty=True,
    )
    model = sep.FitModel(regularization=sep.L2Regularization(strength, reference))
    return sep.build_power_fit_problem(obs, model=model)


def _exact(value):
    return Fraction.from_float(float(value))


def _products(problem, vector):
    """Sum oriented contributions, including L2, before rounding either result."""
    obs = problem.constraints
    v = list(map(_exact, vector))
    laplacian = [Fraction(0) for _ in v]
    for i, j, c, a in zip(obs.i, obs.j, obs.confidence, problem.alpha):
        q = _exact(c) * _exact(a)**2 * (v[i] - v[j])
        laplacian[i] += q
        laplacian[j] -= q
    strength = _exact(problem.regularization_strength)
    normal = [y + strength * x for x, y in zip(v, laplacian)]
    return laplacian, normal


def _round(value):
    try:
        return float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf


def _check(problem, vector, *, rtol=0.):
    op = problem.quadratic_operator
    expected = _products(problem, vector)
    actual = (
        op.observation_laplacian_matvec(vector),
        op.regularized_normal_matvec(vector),
    )
    for result, exact in zip(actual, expected):
        rounded = np.array(list(map(_round, exact)))
        assert result.shape == rounded.shape and result.dtype == np.float64
        np.testing.assert_array_equal(result != 0., rounded != 0.)
        np.testing.assert_array_equal(np.signbit(result), np.signbit(rounded))
        if rtol:
            np.testing.assert_allclose(result, rounded, rtol=rtol, atol=0.)
        else:
            np.testing.assert_array_equal(result, rounded)
    return expected


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('distance, confidence, x, expected', [
    (.5, M, .125, _exact(M) / 2),
    (2.**511, 1., M, _exact(M) / 2**2046),
    (1., 3 * U, M, 3 * _exact(U) * _exact(M) / 4),
])
def test_lossy_curvature(sign, distance, confidence, x, expected):
    p = _problem([(0., 0.), (distance, 0.)], [(0, 1)], [confidence])
    assert p.observation_graph.informative_components == ((0, 1),)
    assert p.quadratic_operator.observation_nullity == 1
    assert 0. < float(expected) <= M
    laplacian, normal = _check(p, [sign * x, 0.])
    assert laplacian == normal == [sign * expected, -sign * expected]


@pytest.mark.parametrize('measurement', ['fraction', 'position'])
def test_minimum_confidence_uses_the_working_slope(measurement):
    target = .5 if measurement == 'fraction' else math.hypot(.5, .5) / 2
    obs = sep.resolve_separator_observations(
        [(0., 0.), (.5, .5)], [(0, 1, target)], measurement=measurement, confidence=[U],
    )
    p = sep.build_power_fit_problem(obs)
    laplacian, normal = _check(p, [M, 0.])
    assert laplacian == normal and float(laplacian[0]) > 0.


def test_l2_can_bring_an_overflowing_laplacian_back_into_range():
    p = _problem(STAR, [(0, j) for j in range(1, 5)], [M / 4] * 4, strength=M)
    np.testing.assert_array_equal(p.edge_weight, [M] * 4)
    laplacian, normal = _check(p, [.25] + [9 / 16] * 4)
    # Each outward row contributes -5M/16 at the center. The diagonal adds
    # 4M/16 there and 9M/16 to each inward contribution of 5M/16.
    maximum = _exact(M)
    assert laplacian == [-5 * maximum / 4] + [5 * maximum / 16] * 4
    assert normal == [-maximum] + [7 * maximum / 8] * 4


@pytest.mark.parametrize('order', [(1, 2, 3, 4), (4, 3, 2, 1), (1, 3, 2, 4)])
def test_partial_sum_overflow_is_independent_of_row_order(order):
    p = _problem(STAR, [(0, j) for j in order], [M / 4] * 4)
    laplacian, normal = _check(p, [0., -.75, -.75, .75, .75])
    assert laplacian == normal and laplacian[0] == 0


def test_repeated_and_reversed_overflowing_rows_keep_the_small_incident_term():
    p = _problem(STAR[:4], [(0, 1), (1, 0), (2, 0), (0, 3)], [M / 4] * 3 + [1.])
    laplacian, normal = _check(p, [0., -2., 4., -.125])
    assert laplacian == normal and laplacian[0] == Fraction(1, 2)


def test_equal_stored_curvatures_can_have_unequal_source_products():
    # 450**2 * float(1/450)**2 is just below one. Rounding the curvature first
    # or reconstructing the slope from exact geometry erases the difference.
    p = _problem([(0., 0.), (15., 0.), (0., 1.)], [(0, 1), (2, 0)], [450.**2, 4.])
    np.testing.assert_array_equal(p.edge_weight, [1., 1.])
    laplacian, normal = _check(p, [0., -1., 1.])
    assert laplacian == normal and laplacian[0] < 0


def test_center_uses_both_unrounded_incident_products():
    p = _problem(
        [(0., 0.), (.5, 0.), (1., 0.)], [(0, 1), (1, 2)],
        [0.8122821528136115, 1.515602483396167],
    )
    # Only the center needs repair. Its two edges have opposite incidence
    # signs there. Summing rounded edge products misses the result by 109 ulp.
    vector = np.empty(6)[::-2]
    vector[:] = [
        0.23478916507397152, -0.052288531993703646, -0.20661448812522343,
    ]
    vector.flags.writeable = False
    expected = 0.002834850266057279
    assert float(_products(p, vector)[0][1]) == expected
    op = p.quadratic_operator
    for apply in (op.observation_laplacian_matvec, op.regularized_normal_matvec):
        assert apply(vector)[1] == expected


def test_cancellation_recovers_bits_lost_in_finite_contrasts_and_l2():
    p = _problem(STAR[:3], [(0, 1), (2, 0)], [.25, .25])
    laplacian, _ = _check(p, [1., -2.**60, 2.**60])
    assert laplacian[0] == 2

    p = _problem(STAR[:2], [(0, 1)], [.25], strength=2.**60)
    _, normal = _check(p, [1., 2.**60])
    assert normal[0] == 1


def test_overflowing_diagonal_and_edge_can_cancel():
    p = _problem(STAR[:2], [(0, 1)], [M / 4], strength=M)
    _, normal = _check(p, [2., 3.5])
    assert normal[0] == _exact(M) / 2


def test_normal_edge_products_can_leave_a_subnormal_coordinate():
    tiny = sys.float_info.min
    p = _problem(STAR[:3], [(0, 1), (0, 2)], [.3, .375])
    # The incident magnitudes are about 2.1 and 1.5 times the smallest
    # normal. Rounding them separately shifts the center by one subnormal.
    laplacian, _ = _check(p, [0., -1.75 * tiny, tiny])
    assert 0. < float(laplacian[0]) < tiny


@pytest.mark.parametrize('count, strength', [(2, .25), (3, 0.)])
def test_individually_vanishing_products_accumulate_before_rounding(count, strength):
    p = _problem(
        [(0., 0.), (1., 0.)], [(0, 1)] * count, [1.] * count, strength=strength,
    )
    _, normal = _check(p, [U, 0.])
    assert normal[0] == 3 * _exact(U) / 4 and float(normal[0]) == U


@pytest.mark.parametrize('confidence, vector, first', [
    (.0625, [M, -M], M / 2),             # The contrast overflows.
    (0., [M, -M], 0.),                   # Inactive even for that contrast.
    (M, [M, M], 0.),                     # Infinite curvature, zero contrast.
    (M / 4, [1., -2.**-54], M),          # Just below the overflow midpoint.
    (M / 4, [1., -2.**-53], math.inf),   # Contrast rounds to 1, product overflows.
    (M / 4, [-2., 0.], -math.inf),
    (.125, [U, 0.], 0.),                 # Half a subnormal rounds to even.
    (.125, [-U, 0.], -0.),
])
def test_range_boundaries_and_exact_zeros(confidence, vector, first):
    p = _problem(STAR[:2], [(0, 1)], [confidence])
    laplacian, normal = _check(p, vector)
    assert laplacian == normal and _round(laplacian[0]) == first


@pytest.mark.parametrize('n', [0, 2])
def test_empty_graph_leaves_only_the_diagonal(n):
    p = _problem(np.array(STAR[:2])[:n], [], [], strength=.25)
    _check(p, [M, -M][:n])


def test_vector_validation_is_shared_by_both_products():
    op = _problem(STAR[:2], [(0, 1)], [1.]).quadratic_operator
    for apply in (op.observation_laplacian_matvec, op.regularized_normal_matvec):
        for bad in ([1.], [[1.], [2.]], [math.inf, 0.], [0., math.nan],
                    [1j, 0.], [False, True]):
            with pytest.raises(ValueError, match='vector'):
                apply(bad)


def test_problem_owned_operands_survive_input_mutation_and_view_replacement():
    source = np.array([3 * U])
    p = _problem([(0., 0.), (1., 0.)], [(0, 1)], source)
    source[0] = 0.
    op = p.quadratic_operator
    graph = replace(op.observation_graph)
    assert graph.alpha is p.alpha and graph.rho is p.edge_weight
    assert not p.confidence.flags.writeable and p.confidence[0] == 3 * U
    assert not graph.alpha.flags.writeable and not graph.rho.flags.writeable
    rebuilt = replace(op, observation_graph=graph)
    vector = np.array([M, 0.])
    expected, _ = _products(p, vector)
    np.testing.assert_array_equal(
        rebuilt.observation_laplacian_matvec(vector), list(map(float, expected)),
    )
    np.testing.assert_array_equal(vector, [M, 0.])


def test_standalone_views_can_still_apply_the_supplied_coefficients():
    op = _problem(STAR[:2], [(0, 1)], [.5], strength=.25).quadratic_operator
    g = op.observation_graph
    graph = sep.SeparatorObservationGraphView(
        g.n_sites, g.site_i, g.site_j, g.observation_indices, g.requested_shifts,
        g.alpha, g.beta, g.z_obs, g.rho, g.informative_mask, g.connectivity,
    )
    standalone = sep.SeparatorQuadraticOperatorView(
        graph, op.observation_rhs, op.regularized_normal_rhs,
        op.regularization_strength, op.regularization_reference, op.bounds,
        op.has_hard_constraints,
    )
    np.testing.assert_array_equal(
        standalone.observation_laplacian_matvec([2., 1.]), [2., -2.],
    )
    np.testing.assert_array_equal(
        standalone.regularized_normal_matvec([2., 1.]), [2.5, -1.75],
    )
    # Force exact repair with an overflowing contrast, using only the
    # supplied rho. Standalone arrays need not have native buffer formats.
    swapped = np.dtype('f8').newbyteorder('S')
    graph = replace(
        graph, site_i=g.site_i.astype(np.int32), site_j=g.site_j.astype('q'),
        rho=np.array([.125], dtype=swapped),
    )
    standalone = replace(standalone, observation_graph=graph)
    np.testing.assert_array_equal(
        standalone.observation_laplacian_matvec([M, -M]), [M / 4, -M / 4],
    )
    np.testing.assert_array_equal(
        standalone.regularized_normal_matvec([M, -M]), [M / 2, -M / 2],
    )


def test_nonfinite_working_slope_preserves_exact_zero_cases():
    points = [(0., 0.), (2.**-530, 0.)]
    p = _problem(points, [(0, 1)], [1.])
    assert np.isposinf(p.alpha[0])
    op = p.quadratic_operator
    np.testing.assert_array_equal(op.observation_laplacian_matvec([M, M]), [0., 0.])
    np.testing.assert_array_equal(
        op.regularized_normal_matvec([2., 1.]), [math.inf, -math.inf],
    )
    inactive = _problem(points, [(0, 1)], [0.]).quadratic_operator
    np.testing.assert_array_equal(inactive.regularized_normal_matvec([M, -M]), [0., 0.])


def test_opposing_infinite_contributions_leave_other_sites_intact():
    d = 2.**-530
    p = _problem(
        [(0., 0.), (d, 0.), (-d, 0.), (1., 0.)],
        [(0, 1), (2, 0), (0, 3)], [1., 1., .5], strength=.25,
    )
    op = p.quadratic_operator
    vector = [0., -1., 1., .125]
    for apply, last in (
        (op.observation_laplacian_matvec, 1 / 64),
        (op.regularized_normal_matvec, 3 / 64),
    ):
        np.testing.assert_array_equal(
            apply(vector), [math.nan, -math.inf, math.inf, last],
        )


def _matrices(op, sparse):
    if sparse:
        pytest.importorskip('scipy.sparse')
        return op.observation_laplacian_sparse(), op.regularized_normal_matrix_sparse()
    return op.observation_laplacian_dense(), op.regularized_normal_matrix_dense()


@pytest.mark.parametrize('sparse', [False, True])
def test_explicit_and_matrix_free_products_on_ordinary_data(sparse):
    p = _problem(
        [(0., 0.), (1.25, 0.), (0., 2.), (3., 0.)],
        [(0, 1), (1, 0), (0, 1), (1, 2), (3, 0)], [.25, 1., 2., .75, 0.],
        strength=.375, reference=[1., -2., 3., 4.],
    )
    vector = [1.25, -.5, 2., -1.]
    # These short, well-conditioned sums allow ADR 0007's relative error.
    rtol = 64 * sys.float_info.epsilon
    products = _check(p, vector, rtol=rtol)
    columns = [_products(p, basis) for basis in np.eye(4)]
    for k, matrix in enumerate(_matrices(p.quadratic_operator, sparse)):
        expected = np.array([pair[k] for pair in columns], dtype=float).T
        entries = matrix.toarray() if sparse else matrix
        np.testing.assert_allclose(entries, expected, rtol=rtol, atol=0.)
        np.testing.assert_allclose(
            matrix @ vector, list(map(float, products[k])), rtol=rtol, atol=0.,
        )


@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('distance, confidence, count, x, entry', [
    (.5, M, 1, .125, math.inf),
    (2.**511, 1., 1, M, 0.),
    (1., U, 3, 1., 0.),  # Three lost U/4 rows would round to U together.
])
def test_explicit_entries_can_overflow_or_disappear(
    sparse, distance, confidence, count, x, entry,
):
    p = _problem([(0., 0.), (distance, 0.)], [(0, 1)] * count, [confidence] * count)
    for matrix in _matrices(p.quadratic_operator, sparse):
        entries = matrix.toarray() if sparse else matrix
        np.testing.assert_array_equal(entries, [[entry, -entry], [-entry, entry]])
    laplacian, _ = _check(p, [x, 0.])
    assert 0. < float(laplacian[0]) <= M
