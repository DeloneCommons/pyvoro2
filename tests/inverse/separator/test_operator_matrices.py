"""Entry-level binary64 contract for explicit separator matrices (#218)."""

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
PAIR = [(0., 0.), (1., 0.)]


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        before = np.geterr()
        yield
        assert np.geterr() == before


@pytest.fixture(params=['dense', 'csr', 'csc', 'coo'])
def backend(request):
    if request.param != 'dense':
        pytest.importorskip('scipy.sparse')
    return request.param


def _problem(points, rows, confidence, strength=0., **kwargs):
    obs = sep.resolve_separator_observations(
        points, rows, confidence=confidence, allow_empty=True, **kwargs,
    )
    model = sep.FitModel(regularization=sep.L2Regularization(strength))
    return sep.build_power_fit_problem(obs, model=model)


def _exact(problem, operator):
    """Independent rational outer products, rounded only at the end."""
    obs = problem.constraints
    n = obs.n_points
    result = np.full((n, n), Fraction(0), dtype=object)
    for i, j, c, a in zip(obs.i, obs.j, obs.confidence, problem.alpha):
        if not c:
            continue
        column = np.zeros(n, dtype=object)
        column[i], column[j] = 1, -1
        weight = Fraction(float(c)) * Fraction(float(a))**2
        result += weight * np.outer(column, column)
    if operator == 'A':
        for k in range(n):
            result[k, k] += Fraction(float(problem.regularization_strength))
    return result.astype(np.float64)


def _convert(op, operator, backend):
    if backend == 'dense':
        if operator == 'L':
            return op.observation_laplacian_dense()
        return op.regularized_normal_matrix_dense()
    if operator == 'L':
        matrix = op.observation_laplacian_sparse(format=backend)
    else:
        matrix = op.regularized_normal_matrix_sparse(format=backend)
    assert matrix.format == backend
    array = matrix.toarray()
    assert matrix.nnz == np.count_nonzero(array)
    return array


def _check(problem, backend):
    for operator in ('L', 'A'):
        actual = _convert(problem.quadratic_operator, operator, backend)
        expected = _exact(problem, operator)
        assert actual.dtype == np.float64 and actual.shape == expected.shape
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def _refusal(op, operator, backend, index, reason):
    alternative = (
        'observation_laplacian_matvec' if operator == 'L'
        else 'regularized_normal_matvec'
    )
    with pytest.raises(FloatingPointError) as exc:
        _convert(op, operator, backend)
    message = str(exc.value)
    assert f'{operator} entry {index}' in message
    assert reason in message and alternative in message
    return message


def test_finite_entry_uses_working_slope_and_original_confidence(backend):
    p = _problem([(0., 0.), (1.25, 0.)], [(0, 1, .5)], [.375])
    # The binary64 slope lies just above 8/25. Both exact geometry and
    # the stored row product would give the next smaller float.
    assert p.alpha[0] == .32 and p.edge_weight[0] == .0384
    assert _exact(p, 'L')[0, 0] == math.nextafter(.0384, math.inf)
    _check(p, backend)


@pytest.mark.parametrize('confidence, strength, expected', [
    (U, 0., U),                 # Three U/4 terms survive together.
    (2 * U, U, 2 * U),         # Both 1.5 U and 2.5 U round to even.
])
def test_subnormal_entries_round_after_repetition_and_l2(
    backend, confidence, strength, expected,
):
    p = _problem(PAIR, [(0, 1, .5)] * 3, [confidence] * 3, strength)
    np.testing.assert_array_equal(p.edge_weight, 0.)
    _check(p, backend)
    for operator in ('L', 'A'):
        np.testing.assert_array_equal(
            _exact(p, operator), [[expected, -expected], [-expected, expected]],
        )


def test_rounded_entries_and_direct_product_can_differ(backend):
    p = _problem(PAIR, [(0, 1, .5)] * 3, [U] * 3)
    op = p.quadratic_operator
    vector = [4., 0.]
    for operator, apply in (
        ('L', op.observation_laplacian_matvec), ('A', op.regularized_normal_matvec),
    ):
        matrix = _convert(op, operator, backend)
        np.testing.assert_array_equal(matrix @ vector, [4 * U, -4 * U])
        np.testing.assert_array_equal(apply(vector), [3 * U, -3 * U])


@pytest.mark.parametrize('distance, confidence, reason', [
    (1., U, 'underflow'), (1., 2 * U, 'underflow'),
    (.5, M, 'overflow'), (2.**511, 1., 'underflow'),
])
def test_unrepresentable_final_entries_refuse_conversion(
    backend, distance, confidence, reason,
):
    p = _problem([(0., 0.), (distance, 0.)], [(0, 1, .5)], [confidence])
    op = p.quadratic_operator
    for operator in ('L', 'A'):
        _refusal(op, operator, backend, (0, 0), reason)
    np.testing.assert_array_equal(op.observation_rhs, [0., 0.])
    np.testing.assert_array_equal(op.regularized_normal_rhs, [0., 0.])


def test_overflow_from_distinct_incident_edges_or_l2(backend):
    p = _problem(
        [(0., 0.), (.5, 0.), (-.5, 0.)], [(0, 1, .5), (2, 0, .5)], [M / 4] * 2,
    )
    np.testing.assert_array_equal(p.edge_weight, M)
    for operator in ('L', 'A'):
        _refusal(p.quadratic_operator, operator, backend, (0, 0), 'overflow')

    # Just below the overflow midpoint and then exactly at it.
    points = [(0., 0.), (.5, 0.)]
    _check(_problem(points, [(0, 1, .5)], [M / 4], 2.**969), backend)
    p = _problem(points, [(0, 1, .5)], [M / 4], 2.**970)
    op = p.quadratic_operator
    np.testing.assert_array_equal(_convert(op, 'L', backend), _exact(p, 'L'))
    _refusal(op, 'A', backend, (0, 0), 'overflow')


def test_first_failure_in_row_major_order_can_be_off_diagonal(backend):
    points = PAIR + [(0., 1.), (.5, 0.)]
    # (0, 0) is finite. Two off-diagonals vanish and a later diagonal overflows.
    rows = [(0, 2, .5), (3, 1, .5), (0, 3, .5), (1, 0, .5)]
    confidence = [U, M, 1., U]
    for operator in ('L', 'A'):
        messages = set()
        for order in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]):
            p = _problem(
                points, [rows[k] for k in order], [confidence[k] for k in order], .25,
            )
            messages.add(_refusal(
                p.quadratic_operator, operator, backend, (0, 1), 'underflow',
            ))
        assert len(messages) == 1


def test_l2_can_rescue_only_the_diagonal(backend):
    op = _problem(PAIR, [(0, 1, .5)], [U], U).quadratic_operator
    _refusal(op, 'L', backend, (0, 0), 'underflow')
    _refusal(op, 'A', backend, (0, 1), 'underflow')


def test_reversed_and_periodic_rows_share_entries_but_keep_identity(backend):
    from pyvoro2.planar import RectangularCell

    rows = [(0, 1, .5, (0, 0)), (1, 0, .5, (1, 0)), (1, 0, .5, (0, 0))]
    c = [1.25, 2., .75]
    results = []
    for order in ([0, 1, 2], [2, 0, 1]):
        p = _problem(
            [(.1, .5), (.9, .5), (.3, .25)], [rows[k] for k in order],
            [c[k] for k in order], .375,
            domain=RectangularCell(((0., 1.), (0., 1.))), image='given_only',
        )
        _check(p, backend)
        graph = p.observation_graph
        assert graph.n_observations == 3 and graph.rho is p.edge_weight
        np.testing.assert_array_equal(
            graph.requested_shifts, [rows[k][3] for k in order],
        )
        results.append(_convert(p.quadratic_operator, 'L', backend))
    np.testing.assert_array_equal(*results)


@pytest.mark.parametrize('n', [0, 3])
def test_empty_graph_and_isolated_sites(backend, n):
    _check(_problem(np.zeros((n, 2)), [], [], U), backend)


def test_infinite_slope_needs_a_nonzero_contribution(backend):
    points = [(0., 0.), (2.**-530, 0.)]
    inactive = _problem(points, [(0, 1, .5)], [0.], .25)
    assert math.isinf(inactive.alpha[0])
    _check(inactive, backend)
    op = _problem(points, [(0, 1, .5)], [1.]).quadratic_operator
    for operator in ('L', 'A'):
        _refusal(op, operator, backend, (0, 0), 'nonfinite')


def test_standalone_graph_uses_only_supplied_rho(backend):
    op = _problem(PAIR, [(0, 1, .5)] * 3, [1.] * 3, U).quadratic_operator
    g = op.observation_graph
    graph = sep.SeparatorObservationGraphView(
        g.n_sites, g.site_i, g.site_j, g.observation_indices, g.requested_shifts,
        np.full(3, math.inf), g.beta, g.z_obs, np.array([1., 2.**-53, 2.**-53]),
        g.informative_mask, g.connectivity,
    )
    standalone = replace(op, observation_graph=graph)
    expected = 1. + math.ulp(1.)
    for operator in ('L', 'A'):
        np.testing.assert_array_equal(
            _convert(standalone, operator, backend),
            [[expected, -expected], [-expected, expected]],
        )
        for bad in (math.inf, math.nan):
            invalid = replace(graph, rho=np.array([0., bad, 0.]))
            _refusal(
                replace(op, observation_graph=invalid), operator, backend,
                (0, 0), 'nonfinite',
            )
    # A standalone self-loop has a zero incidence column, even with infinite rho.
    loop = replace(graph, site_j=g.site_i, rho=np.full(3, math.inf))
    empty = replace(op, observation_graph=loop)
    np.testing.assert_array_equal(_convert(empty, 'L', backend), np.zeros((2, 2)))
    np.testing.assert_array_equal(_convert(empty, 'A', backend), np.diag([U, U]))


def test_large_sparse_chain_keeps_only_the_three_bands():
    pytest.importorskip('scipy.sparse')
    n = 10_001
    op = _problem(
        np.column_stack((np.arange(n), np.zeros(n))),
        [(k, k + 1, .5) for k in range(n - 1)], np.ones(n - 1), .25,
    ).quadratic_operator
    matrix = op.regularized_normal_matrix_sparse()
    assert matrix.shape == (n, n) and matrix.nnz == 3 * n - 2
    assert matrix.format == 'csr'
    assert matrix[0, 0] == matrix[-1, -1] == .5
    np.testing.assert_array_equal(matrix.diagonal()[1:-1], .75)
    np.testing.assert_array_equal(matrix.diagonal(-1), -.25)
    np.testing.assert_array_equal(matrix.diagonal(1), -.25)
