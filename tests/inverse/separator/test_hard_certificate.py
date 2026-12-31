"""Independent checks for one-sided hard separator certificates."""

import copy
from dataclasses import fields, replace
from fractions import Fraction
from itertools import permutations
import json
import math
import pickle
import sys

import numpy as np
import pytest

from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import _numerics as numerics
from pyvoro2.inverse.separator import problem as kernel
from pyvoro2.planar import Box


TRIANGLES = (
    (1.000000000020113, [-.20000000000201124, 0., .20000000000201124]),
    (1.0000000000201135, [.4999999999979887, .7, .9000000000020112]),
)
ROWS = [(0, 1, .4), (1, 2, .4), (0, 2, .4)]
UNIT = [(0., 0.), (1., 0.)]
NEAR = .49999999999899286
SHIFT = 1. + 2.**-52
ETA = 2.**-1074
MAX = sys.float_info.max
U = Fraction(1, 2**53)
A = Fraction(1e-12)
R = Fraction(1, 2**46)


def _q(value):
    return Fraction(float(value))


def _necessary_interval(lower, upper, alpha, beta):
    """Exact source bounds from the row and prediction error budgets."""
    l_bound, h_bound = _q(lower), _q(upper)
    size = max(abs(l_bound), abs(h_bound))
    # Solve d <= (1+8u)(A + R(size+d)) for the gap d.
    gap = (A + R * size) / (1 / (1 + 8 * U) - R)
    error = gap + 256 * U * (size + gap)
    return (
        (l_bound - _q(beta) - error) / _q(alpha),
        (h_bound - _q(beta) + error) / _q(alpha),
    )


def _check_upper(value, exact):
    assert math.isfinite(value) and _q(value) >= exact
    before = math.nextafter(value, -math.inf)
    assert before == -math.inf or _q(before) < exact


def _check_cycle(conflict, obs, bounds):
    """Walk the published terms in order and sum their signed costs exactly."""
    nodes = conflict.cycle_nodes
    assert 0 < len(nodes) == len(conflict.terms) <= obs.n_points
    assert len(set(nodes)) == len(nodes)
    assert set(nodes) <= set(conflict.component_nodes)
    total = Fraction()
    for k, term in enumerate(conflict.terms):
        row = term.constraint_index
        assert 0 <= row < obs.n_constraints
        i, j = int(obs.i[row]), int(obs.j[row])
        assert (term.site_i, term.site_j) == (i, j)
        assert term.relation in ('<=', '>=')
        lo, hi = bounds(row)
        if term.relation == '<=':
            edge = j, i
            cost, exact = term.bound_value, hi
        else:
            edge = i, j
            cost, exact = -term.bound_value, -lo
        assert (nodes[k], nodes[(k + 1) % len(nodes)]) == edge
        _check_upper(cost, exact)
        total += _q(cost)
    assert total < 0
    return total


def _fit(points, problem, backend='dense', **options):
    return sep.fit_weights_from_separators(
        points, problem.constraints, model=problem.model, solver='admm',
        measurement=problem.measurement, linear_backend=backend,
        connectivity_check='none', **options,
    )


def _check_rejection(points, problem, indices, component, backend='dense'):
    obs = problem.constraints
    fit = _fit(points, problem, backend)
    assert fit.status == 'infeasible_hard_constraints'
    assert (fit.solver, fit.n_iter, fit.converged) == ('none', 0, False)
    assert fit.weights is fit.radii is fit.objective is None
    assert fit.hard_feasible is problem.hard_feasible is False
    assert fit.conflict == problem.hard_conflict
    assert fit.conflicting_constraint_indices == indices
    assert fit.conflict.component_nodes == component
    assert not any('incomplete' in warning for warning in fit.warnings)

    def bounds(row):
        return _necessary_interval(
            problem.bounds.measurement_lower[row],
            problem.bounds.measurement_upper[row],
            problem.alpha[row], problem.beta[row],
        )

    signed_sum = _check_cycle(fit.conflict, obs, bounds)
    report = fit.to_report(obs, use_ids=True)
    assert json.loads(sep.dumps_report_json(report)) == json.loads(
        json.dumps(report, allow_nan=False)
    )
    assert report['schema']['version'] == 5
    record = report['conflict']
    assert record['constraint_indices'] == list(indices)
    assert report['summary']['conflicting_constraint_indices'] == list(indices)
    assert record['component_nodes'] == [obs.ids[i] for i in component]
    assert record['cycle_nodes'] == [obs.ids[i] for i in fit.conflict.cycle_nodes]
    for term, base in zip(record['terms'], fit.conflict.to_records(ids=obs.ids)):
        k = term['constraint_index']
        assert term == dict(base, row_id=report['observation_set']['row_ids'][k],
                            space=obs.measurement)
    exported = Fraction()
    for term in record['terms']:
        row = term['constraint_index']
        assert term['site_i'] == obs.ids[obs.i[row]]
        assert term['site_j'] == obs.ids[obs.j[row]]
        sign = 1 if term['relation'] == '<=' else -1
        exported += sign * _q(term['bound_value'])
    assert exported == signed_sum


@pytest.fixture(params=['dense', 'sparse'])
def backend(request):
    if request.param == 'sparse':
        pytest.importorskip('scipy.sparse.linalg')
    return request.param


@pytest.mark.parametrize('x, witness', TRIANGLES)
def test_passing_triangle_survives_precheck(backend, x, witness):
    points = UNIT + [(x, 1.)]
    obs = sep.resolve_separator_observations(points, ROWS)
    problem = sep.build_power_fit_problem(
        obs, model=sep.FitModel(feasible=sep.FixedValue(.4)),
    )
    assert problem.objective_breakdown(witness).hard_constraints_satisfied
    assert problem.hard_feasible and problem.hard_conflict is None
    result = sep.build_power_fit_result(problem, witness)
    np.testing.assert_array_equal(result.weights, witness)
    assert not result.warnings
    for row, (i, j, _) in enumerate(ROWS):
        lo, hi = _necessary_interval(.4, .4, problem.alpha[row], problem.beta[row])
        assert lo <= _q(witness[i]) - _q(witness[j]) <= hi
    fit = _fit(points, problem, backend, admm_max_iter=2)
    assert fit.hard_feasible and fit.conflict is None
    assert not fit.conflicting_constraint_indices
    assert not any('incomplete' in warning for warning in fit.warnings)
    assert (fit.solver, fit.linear_backend) == ('admm', backend)
    if fit.status == 'numerical_failure':
        assert not fit.converged and fit.weights is fit.objective is None
    else:
        assert fit.weights is not None and math.isfinite(fit.objective.total)
        if fit.converged:
            assert fit.status == 'optimal' and fit.objective.hard_constraints_satisfied
        else:
            assert fit.status == 'max_iter' and fit.n_iter == 2


def _reciprocal(points, value, confidence, **model_options):
    obs = sep.resolve_separator_observations(
        points, [(0, 1, value), (1, 0, value)], confidence=confidence,
        ids=[91, 13, 53][:len(points)],
    )
    model = sep.FitModel(feasible=sep.FixedValue(value), **model_options)
    return sep.build_power_fit_problem(obs, model=model)


def test_common_shift_changes_acceptance_with_same_exact_difference():
    problem = _reciprocal(UNIT, NEAR, [0., 1.])
    passing, failing = [SHIFT, SHIFT], [0., 0.]
    assert problem.objective_breakdown(passing).hard_constraints_satisfied
    assert not problem.objective_breakdown(failing).hard_constraints_satisfied
    assert problem.hard_feasible and problem.hard_conflict is None
    # The upper nominal difference excludes the valid zero difference.
    np.testing.assert_array_equal(problem.bounds.measurement_lower, [NEAR] * 2)
    np.testing.assert_array_equal(problem.bounds.measurement_upper, [NEAR] * 2)
    np.testing.assert_array_equal(
        problem.bounds.difference_lower, [float.fromhex('-0x1.1b7ap-38')] * 2,
    )
    np.testing.assert_array_equal(problem.bounds.difference_upper, [-2.**-53] * 2)
    good = sep.build_power_fit_result(problem, passing)
    assert good.conflict is None and not good.warnings
    np.testing.assert_array_equal(good.predicted, [.5 - 2.**-53] * 2)
    with pytest.raises(ValueError, match='hard measurement bounds'):
        sep.build_power_fit_result(problem, failing)
    bad = sep.build_power_fit_result(
        problem, failing, status='external_failure', converged=False,
    )
    assert bad.hard_feasible and bad.conflict is None
    assert not bad.objective.hard_constraints_satisfied
    # A separate isolated site activates the required component gauge.
    disconnected = _reciprocal(UNIT + [(3., 0.)], NEAR, [0., 1.])
    raw = sep.build_power_fit_result(
        disconnected, passing + [0.], canonicalize_gauge=False,
    )
    assert raw.objective.hard_constraints_satisfied
    with pytest.raises(ValueError, match='hard measurement bounds'):
        sep.build_power_fit_result(disconnected, raw.weights)


def test_precheck_cannot_authorize_nonfinite_soft_objective():
    problem = _reciprocal(
        UNIT, NEAR, [0., 1.],
        regularization=sep.L2Regularization(1., [1.e200, 1.e200]),
    )
    assert problem.hard_feasible
    with pytest.raises(ValueError, match='non-finite soft objective'):
        sep.build_power_fit_result(problem, [SHIFT, SHIFT])


def test_ambiguous_reciprocal_can_reach_iteration_limit(backend):
    problem = _reciprocal(UNIT, NEAR, [0., 1.])
    fit = _fit(UNIT, problem, backend, admm_max_iter=1)
    assert (fit.status, fit.converged, fit.n_iter) == ('max_iter', False, 1)
    assert fit.hard_feasible and fit.conflict is None
    assert fit.weights is not None and math.isfinite(fit.objective.total)
    assert not fit.conflicting_constraint_indices
    assert not any('incomplete' in warning for warning in fit.warnings)


@pytest.mark.parametrize('confidence', [[1., 1.], [1., 0.]])
def test_reciprocal_lower_or_upper_certificates(backend, confidence):
    for value in (.3, .7):
        problem = _reciprocal(UNIT, value, confidence)
        _check_rejection(UNIT, problem, (0, 1), (0, 1), backend)


def test_collinear_position_certificate(backend):
    points = [(0., 0., 0.), (2., 0., 0.), (4., 0., 0.)]
    obs = sep.resolve_separator_observations(
        points, [(i, j, 0.) for i, j, _ in ROWS], measurement='position',
        ids=[41, 5, 37],
    )
    problem = sep.build_power_fit_problem(
        obs, model=sep.FitModel(feasible=sep.FixedValue(0.)),
    )
    _check_rejection(points, problem, (0, 1, 2), (0, 1, 2), backend)


def test_independent_contradiction_wins_in_every_row_order():
    points = UNIT + [(TRIANGLES[1][0], 1.), (4., 2.), (5., 2.)]
    model = sep.FitModel(feasible=sep.FixedValue(.4))
    for rows in permutations(ROWS + [(3, 4, .4), (4, 3, .4)]):
        obs = sep.resolve_separator_observations(points, rows, ids=[99, 2, 8, 41, 3])
        problem = sep.build_power_fit_problem(obs, model=model)
        indices = tuple(k for k, (i, _, _) in enumerate(rows) if i >= 3)
        _check_rejection(points, problem, indices, (3, 4))


def test_rounding_a_path_cannot_create_a_negative_cycle():
    # (1+2^-52, 0, -2^-53) solves these equalities exactly.
    a, b = (0, 1, SHIFT), (1, 2, 2.**-53)
    for edges in ((a, b), (a, a, b), (a, b, b), (a, a, b, b)):
        for rows in set(permutations(edges)):
            i, j, z = map(np.array, zip(*rows))
            assert kernel._check_hard_feasibility(3, i, j, z, z) == (True, None)


@pytest.mark.parametrize('delta', [ETA, 0., -ETA])
@pytest.mark.parametrize('scale', [1., MAX])
def test_exact_sign_of_cycle_even_when_path_exceeds_binary64(delta, scale):
    costs = [scale, scale, -scale, -scale, delta]
    points = [(k, 0.) for k in range(5)]
    obs = sep.resolve_separator_observations(
        points, [(k, (k + 1) % 5, .5) for k in range(5)],
    )
    lo, hi = np.full(5, -MAX), np.array(costs)
    warnings = []
    feasible, conflict = kernel._check_hard_feasibility(
        5, obs.i, obs.j, lo, hi, warnings=warnings,
    )
    assert not warnings
    if delta >= 0:
        assert feasible and conflict is None
    else:
        assert not feasible
        total = _check_cycle(conflict, obs, lambda k: (_q(lo[k]), _q(hi[k])))
        assert total == -_q(ETA)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('magnitude', [
    Fraction(), _q(ETA) / 3, 5 * _q(ETA) / 2, _q(ETA),
    Fraction(1, 3), 1 + U, 1 + 3 * U, _q(MAX),
])
def test_upward_rounding_checked_by_exact_adjacent_floats(sign, magnitude):
    exact = sign * magnitude
    _check_upper(kernel._upper_edge_bound(exact), exact)


def test_unsupported_directions_are_absent_without_saturation():
    for outside in (_q(MAX) + 1, 2 * _q(MAX)):
        for sign in (-1, 1):
            assert kernel._upper_edge_bound(sign * outside) == math.inf
    alpha = np.array([MAX, ETA, 0., -1., math.inf, 1., 1.])
    beta = np.array([.5, .5, .5, .5, .5, math.inf, math.nan])
    with np.errstate(all='raise'):
        lo, hi = kernel._hard_certificate_bounds(0., 0., alpha, beta)
    assert -sys.float_info.min < lo[0] < hi[0] < 0.
    exact_lo, exact_hi = _necessary_interval(0., 0., MAX, .5)
    _check_upper(-lo[0], -exact_lo)
    _check_upper(hi[0], exact_hi)
    assert np.all(np.isneginf(lo[1:])) and np.all(np.isposinf(hi[1:]))


def _one_warning(result):
    found = [w for w in result.warnings if 'hard feasibility precheck incomplete' in w]
    assert len(found) == 1
    return found[0]


def test_range_loss_warns_once_and_only_omits_the_unsupported_direction():
    points = [(0., 0.), (2.**511, 0.)]
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .5), (1, 0, .5)], ids=[61, 97],
    )
    model = sep.FitModel(feasible=sep.Interval(0., 5.))
    problem = sep.build_power_fit_problem(obs, model=model)
    assert np.all(np.isposinf(problem.bounds.difference_upper))
    assert np.all(np.isfinite(problem.bounds.difference_lower))
    assert problem.hard_feasible and problem.hard_conflict is None
    # Neither the connectivity policy nor reuse of the observations may
    # suppress or propagate the model-specific warning.
    fit = _fit(points, problem)
    assert fit.status == 'optimal' and fit.objective.hard_constraints_satisfied
    assert len(fit.predicted) == 2 and fit.conflict is None
    warning = _one_warning(fit)
    assert fit.to_report(obs)['warnings'] == [warning]
    external = sep.build_power_fit_result(problem, fit.weights)
    assert _one_warning(external) == warning
    again = sep.build_power_fit_result(problem, fit.weights, warnings=fit.warnings)
    assert _one_warning(again) == warning
    assert not obs.warnings
    success = sep.build_power_fit_result(sep.build_power_fit_problem(obs), fit.weights)
    assert not success.warnings
    # The upper direction still overflows. Two finite lower edges now suffice.
    model = sep.FitModel(feasible=sep.Interval(.9, 5.))
    impossible = sep.build_power_fit_problem(obs, model=model)
    _check_rejection(points, impossible, (0, 1), (0, 1))
    assert all(t.relation == '>=' for t in impossible.hard_conflict.terms)


@pytest.mark.parametrize('upper, count', [(1., 0), (1.e308, 1)])
def test_external_result_keeps_precheck_warning_after_copy(upper, count):
    obs = sep.resolve_separator_observations(UNIT, [(0, 1, .5)])
    model = sep.FitModel(feasible=sep.Interval(0., upper))
    problem = sep.build_power_fit_problem(obs, model=model)
    baseline = sep.build_power_fit_result(problem, [0., 0.])
    assert len(baseline.warnings) == count
    if count:
        _one_warning(baseline)
    candidates = [
        problem, copy.copy(problem), copy.deepcopy(problem),
        pickle.loads(pickle.dumps(problem)), replace(problem),
        type(problem)(**{f.name: getattr(problem, f.name) for f in fields(problem)}),
        sep.build_power_fit_problem(obs, model=model),
    ]
    if hasattr(copy, 'replace'):
        candidates.append(copy.replace(problem))
    for candidate in candidates:
        for incoming in ((), baseline.warnings):
            result = sep.build_power_fit_result(candidate, [0., 0.], warnings=incoming)
            assert result.warnings == baseline.warnings
            np.testing.assert_array_equal(result.weights, [0., 0.])
            assert result.objective == baseline.objective
            assert result.hard_feasible and result.conflict is None
            payload = result.to_report(candidate.constraints)
            report = json.loads(sep.dumps_report_json(payload))
            assert report['warnings'] == list(baseline.warnings)
            assert report == baseline.to_report(obs)


def test_reconstruction_uses_current_precheck_inputs_without_rechecking_builder(
    monkeypatch,
):
    precheck = kernel._check_hard_feasibility
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return precheck(*args, **kwargs)

    monkeypatch.setattr(kernel, '_check_hard_feasibility', counted)
    obs = sep.resolve_separator_observations(UNIT, [(0, 1, .5)])
    wide = sep.build_power_fit_problem(
        obs, model=sep.FitModel(feasible=sep.Interval(0., 1.e308)),
    )
    ordinary = sep.build_power_fit_problem(
        obs, model=sep.FitModel(feasible=sep.Interval(0., 1.)),
    )

    def result(problem):
        return sep.build_power_fit_result(problem, [0., 0.])

    for _ in range(2):
        _one_warning(result(wide))
        assert not result(ordinary).warnings
    assert calls == 2 and not obs.warnings
    with pytest.raises(ValueError, match='alpha'):
        result(replace(wide, alpha=np.ones(1)))
    # A legitimate change to alpha also carries its new source geometry.
    diagonal = sep.resolve_separator_observations(
        [(0., 0.), (.5, .5)], [(0, 1, .5)],
    )
    other = sep.build_power_fit_problem(diagonal, model=wide.model)
    assert other.alpha[0] == 1.
    rebuilt = replace(
        wide, constraints=diagonal, alpha=other.alpha, bounds=other.bounds,
        edge_weight=other.edge_weight, z_obs=other.z_obs,
    )
    assert not result(rebuilt).warnings
    narrowed = replace(wide, model=ordinary.model, bounds=ordinary.bounds)
    assert not result(narrowed).warnings
    _one_warning(result(replace(ordinary, model=wide.model, bounds=wide.bounds)))
    _one_warning(result(pickle.loads(pickle.dumps(replace(wide)))))
    assert not result(ordinary).warnings and not obs.warnings


def test_technical_warning_is_independent_of_connectivity_and_active_refits():
    rows = [(0, 1, .5), (1, 0, .5)]
    model = sep.FitModel(feasible=sep.Interval(0., 1.e308))
    for policy in ('none', 'diagnose', 'warn', 'raise'):
        fit = sep.fit_weights_from_separators(
            UNIT, rows, model=model, solver='admm', connectivity_check=policy,
        )
        assert fit.is_optimal and fit.hard_feasible
        _one_warning(fit)
    active = sep.solve_self_consistent_power_weights(
        UNIT, rows, domain=Box(((-2., 5.), (-1., 1.))), model=model,
        fit_solver='admm', options=sep.ActiveSetOptions(max_iter=3),
    )
    assert active.fit.is_optimal and active.converged
    warning = _one_warning(active)
    assert _one_warning(active.fit) == warning
    assert active.to_report()['warnings'].count(warning) == 1


def test_nonfinite_derived_slope_keeps_row_and_other_certifiable_components():
    points = [(0., 0.), (2.**-535, 0.)]
    obs = sep.resolve_separator_observations(points, [(0, 1, .4)])
    model = sep.FitModel(feasible=sep.FixedValue(.4))
    problem = sep.build_power_fit_problem(obs, model=model)
    assert math.isinf(problem.alpha[0]) and problem.hard_feasible
    failure = _fit(points, problem)
    assert failure.status == 'numerical_failure' and not failure.converged
    assert failure.weights is failure.objective is failure.conflict is None
    assert failure.hard_feasible and not failure.conflicting_constraint_indices
    _one_warning(failure)

    points.extend([(4., 2.), (5., 2.)])
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .4), (2, 3, .4), (3, 2, .4)],
    )
    problem = sep.build_power_fit_problem(obs, model=model)
    rejected = _fit(points, problem)
    assert rejected.conflicting_constraint_indices == (1, 2)
    assert rejected.status == 'infeasible_hard_constraints'
    assert not any('incomplete' in warning for warning in rejected.warnings)
    _check_cycle(rejected.conflict, obs, lambda _: _necessary_interval(.4, .4, .5, .5))


def test_broken_predecessors_and_invalid_exports_cannot_certify():
    edge = kernel._DifferenceEdge
    a = edge(1, 0, -1, 0, '<=')
    b = edge(0, 1, 0, 1, '<=')
    for chain in (
        [None, b], [a, None], [b, a], [edge(-1, 0, -1, 0, '<='), b],
        [a, edge(2, 1, 0, 1, '<=')],
    ):
        assert not kernel._predecessor_cycle(0, chain)
    for start in (-1, 2):
        assert not kernel._predecessor_cycle(start, [a, b])
    i, j = np.array([0, 1]), np.array([1, 0])
    lo, hi = np.full(2, -1.), np.array([-ETA, 0.])
    for cycle in (
        (), (a,), (a, a), (a, edge(0, 1, 0, -1, '<=')),
        (a, edge(0, 1, 0, 2, '<=')), (a, edge(0, 1, 0, 1, '>=')),
        (a, edge(0, 1, 0, 0, '<=')), (a, edge(0, 1, -3, 1, '<=')),
    ):
        assert kernel._verified_hard_conflict(cycle, 2, i, j, lo, hi) is None
    for value, units in ((0., 1), (ETA, 1), (2 * ETA, 2), (math.inf, 1), (math.nan, 1)):
        other = edge(0, 1, units, 1, '<=')
        hi[1] = value
        assert kernel._verified_hard_conflict((a, other), 2, i, j, lo, hi) is None


def test_failed_recovery_is_inconclusive_and_warns_once(monkeypatch):
    monkeypatch.setattr(kernel, '_predecessor_cycle', lambda *_: ())
    problem = _reciprocal(UNIT, .3, [1., 0.])
    assert problem.hard_feasible and problem.hard_conflict is None
    fit = _fit(UNIT, problem, admm_max_iter=1)
    assert fit.solver == 'admm' and fit.status != 'infeasible_hard_constraints'
    assert fit.conflict is None and not fit.conflicting_constraint_indices
    external = sep.build_power_fit_result(
        replace(problem), [0., 0.], status='max_iter', converged=False,
    )
    assert _one_warning(external) == _one_warning(fit)


def test_failed_recovery_does_not_hide_an_independent_cycle(monkeypatch):
    original = kernel._predecessor_cycle

    def broken_second_component(start, predecessors):
        return () if start >= 2 else original(start, predecessors)

    monkeypatch.setattr(kernel, '_predecessor_cycle', broken_second_component)
    points = UNIT + [(4., 2.), (5., 2.)]
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .4), (1, 0, .4), (2, 3, .4), (3, 2, .4)],
        ids=[16, 4, 30, 2],
    )
    problem = sep.build_power_fit_problem(
        obs, model=sep.FitModel(feasible=sep.FixedValue(.4)),
    )
    _check_rejection(points, problem, (0, 1), (0, 1))


@pytest.mark.parametrize('branch,beta,alpha,left,right', [
    ('ordinary', .5, .5, SHIFT, SHIFT),
    ('ordinary', .5, .5, .25, -.25),
    ('ordinary', .5, ETA, 1., 0.),
    ('compensated', .5, .1, 300.1, 300.2),
    ('compensated', .5, .5, 2.**20, 2.**20),
    ('exact', .5, .5, 2.**50, 2.**50),
    ('exact', .5, 2., MAX, MAX),
    ('exact', .5, .5, ETA, 0.),
    ('exact', .5, 2.**-1000, 2.**1008, 2.**1008),
    ('exact', .5, 2.**1000, 2.**-992, 2.**-992),
    ('exact', 2.**-960, 2.**-961, 1., 2.8),
])
def test_affine_enclosure_for_actual_predictor_branches(
    monkeypatch, branch, beta, alpha, left, right,
):
    called = []
    original = numerics._compensated_affine_residual

    def trace(*args):
        called.append(True)
        return original(*args)

    monkeypatch.setattr(numerics, '_compensated_affine_residual', trace)
    y, exact = numerics._stable_affine_residual(
        beta, alpha, left, right, 0., return_exceptional=True,
    )
    assert bool(exact) == (branch == 'exact')
    assert bool(called) == (branch == 'compensated')
    value = _q(beta) + _q(alpha) * (_q(left) - _q(right))
    assert abs(value - _q(y)) <= 256 * U * max(A, abs(_q(y)))
    lo, hi = kernel._hard_certificate_bounds(
        float(y), float(y), np.array([alpha]), np.array([beta]),
    )
    difference = _q(left) - _q(right)
    assert lo[0] == -math.inf or _q(lo[0]) <= difference
    assert hi[0] == math.inf or _q(hi[0]) >= difference
