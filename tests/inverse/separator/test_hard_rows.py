"""Independent hard-row oracles for the public model path in #224."""

from dataclasses import replace
from fractions import Fraction as Q
import json
import math
import sys
from unittest.mock import Mock
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import problem, solver
from pyvoro2.inverse.separator._identity import _row_ids
from pyvoro2.planar import Box as Box2D


POINTS = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
BOX = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
ROWS = [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))]
MAX = sys.float_info.max
ATOL = 1.e-12
RTOL = 2.**-46


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    original = np.geterr()
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        expected = np.geterr()
        yield
        assert np.geterr() == expected
    assert np.geterr() == original


def _images(**kwargs):
    return sep.resolve_separator_observations(
        POINTS, ROWS, domain=BOX, measurement='f', **kwargs,
    )


def _model(obs, interval=(1.05, 1.20), enabled=(True, True)):
    lo, hi = interval
    return sep.FitModel(
        mismatch=sep.SquaredLoss(space='p'),
        feasible=sep.Interval(
            [.20, lo], [.30, hi], space=['f', 'p'], applicable=enabled,
        ),
    ).bind(obs)


def _coefficients(obs, row, unit):
    # Round each quotient from its own stored operand, never via another unit.
    distance = Q(float(obs.distance[row]))
    squared = Q(float(obs.distance2[row]))
    if unit == 'fraction':
        return float(Q(1, 2) / squared), .5
    assert unit == 'position'
    return float(Q(1, 2) / distance), float(distance / 2)


def _prediction(obs, row, unit, weights):
    a, b = _coefficients(obs, row, unit)
    left = Q(float(weights[obs.i[row]]))
    right = Q(float(weights[obs.j[row]]))
    return float(Q(b) + Q(a) * (left - right))


def _admission(lo, y, hi):
    # The predicate is binary64, even where an ideal real interval differs.
    y, lo, hi = float(y), float(lo), float(hi)
    gap = max(lo - y, y - hi, 0.)
    tolerance = ATOL + RTOL * max(abs(lo), abs(y), abs(hi))
    return math.isfinite(y) and gap <= tolerance, gap, tolerance


def _enclosure(lo, hi, alpha, beta):
    # Independent ADR 0007 rational outer enclosure, before directed rounding.
    u = Q(1, 2**53)
    left, right = Q(float(lo)), Q(float(hi))
    scale = max(abs(left), abs(right))
    distance = (Q(ATOL) + Q(RTOL) * scale) / (1 / (1 + 8*u) - Q(RTOL))
    outward = distance + 256*u*(scale + distance)
    return (
        (left - Q(beta) - outward) / Q(alpha),
        (right - Q(beta) + outward) / Q(alpha),
    )


def _check_upper(value, exact):
    assert Q(float(value)) >= exact
    assert Q(math.nextafter(float(value), -math.inf)) < exact


def _check_projection(hard, endpoints):
    lo, hi = hard.projection
    for side, expected in ((-MAX, lo), (MAX, hi)):
        values = np.full(len(endpoints), side)
        projected = problem._project_hard_bounds(values, lo, hi)
        np.testing.assert_array_equal(projected, expected)
    for k, (lower, upper) in enumerate(endpoints):
        assert hard.bounds.measurement_lower[k] == lower
        assert hard.bounds.measurement_upper[k] == upper
        for y, outward in ((lo[k], -math.inf), (hi[k], math.inf)):
            assert _admission(lower, y, upper)[0]
            assert not _admission(lower, math.nextafter(y, outward), upper)[0]
        a, b = float(hard.alpha[k]), float(hard.beta[k])
        assert hard.bounds.difference_lower[k] == (lo[k] - b) / a
        assert hard.bounds.difference_upper[k] == (hi[k] - b) / a
        proof_lo, proof_hi = _enclosure(lower, upper, a, b)
        assert proof_lo < Q(float(hard.bounds.difference_lower[k]))
        assert proof_hi > Q(float(hard.bounds.difference_upper[k]))


def test_two_image_intersection_and_separate_unit_controls():
    obs = _images(confidence=[1., 1.])
    original = obs.to_records()
    model = _model(obs)
    coupling, hard = problem._prepare_rows(model)
    assert hard.observations is obs
    assert model.mismatch.space == 'position' and obs.measurement == 'fraction'
    np.testing.assert_array_equal(coupling, [True, True])
    np.testing.assert_array_equal(hard.indices, [0, 1])
    np.testing.assert_array_equal(hard.alpha, [1./8, 1./6])
    np.testing.assert_array_equal(hard.beta, [.5, 1.5])
    endpoints = [(.20, .30), (1.05, 1.20)]
    _check_projection(hard, endpoints)
    # Exact decimal endpoints and the two ideal maps give independent limits.
    first = tuple((Q(y) - Q(1, 2)) * 8 for y in ('0.20', '0.30'))
    second = tuple((Q(y) - Q(3, 2)) * 6 for y in ('1.05', '1.20'))
    intersection = max(first[0], second[0]), min(first[1], second[1])
    assert intersection == (Q(-12, 5), Q(-9, 5))
    assert problem._hard_precheck(hard) == (True, None, ())
    controls = []
    for k, (unit, (lo, hi)) in enumerate(zip(('fraction', 'position'), endpoints)):
        # These stand-alone problems deliberately have separate origins.
        row = (0, 1, (.25, .75)[k], ROWS[k][-1])
        single = sep.resolve_separator_observations(
            POINTS, [row], domain=BOX, measurement=unit,
        )
        controls.append(sep.build_power_fit_problem(
            single, model=sep.FitModel(feasible=sep.Interval(lo, hi)),
        ))
    for weights, expected in (
        ((0., 2.4), [True, True]),
        ((-1.35, .45), [True, True]),
        ((-2.5, 0.), [False, True]),
        ((-1.7, 0.), [True, False]),
    ):
        prediction = hard.predict(weights)
        result = hard.status(weights)
        np.testing.assert_array_equal(result[0], expected)
        for k, control in enumerate(controls):
            unit = control.measurement
            reference = _prediction(obs, k, unit, weights)
            # Ordinary affine evaluation may round before the final sum.
            assert abs(prediction[k] - reference) <= 2 * math.ulp(reference)
            assert prediction[k] == control.predict_measurement(weights)[0]
            assert control.objective_breakdown(weights).hard_constraints_satisfied \
                is expected[k]
            lower, upper = endpoints[k]
            test = _admission(lower, prediction[k], upper)
            assert tuple(v[k] for v in result) == test
    assert obs.to_records() == original
    fit = sep.fit_weights_from_separators(POINTS, obs, model=model, solver='admm')
    built = sep.build_power_fit_problem(obs, model=model)
    assert fit.is_optimal and built.bounds.spaces == ('fraction', 'position')
    assert built.objective_breakdown(fit.weights) == fit.objective


def _check_conflict(hard, endpoints):
    possible, conflict, notes = problem._hard_precheck(hard)
    assert possible is False and not notes
    assert conflict.component_nodes == (0, 1)
    assert set(conflict.cycle_nodes) == {0, 1}
    assert len(conflict.terms) == 2
    assert {t.constraint_index for t in conflict.terms} == set(hard.indices)
    cost = Q()
    for k, term in enumerate(conflict.terms):
        row = term.constraint_index
        obs = hard.observations
        assert (term.site_i, term.site_j) == (int(obs.i[row]), int(obs.j[row]))
        unit, lower, upper = endpoints[row]
        a, b = _coefficients(obs, row, unit)
        lo, hi = _enclosure(lower, upper, a, b)
        if term.relation == '<=':
            direction = term.site_j, term.site_i
            signed, limit = term.bound_value, hi
        else:
            assert term.relation == '>='
            direction = term.site_i, term.site_j
            signed, limit = -term.bound_value, -lo
        assert direction == (conflict.cycle_nodes[k], conflict.cycle_nodes[1-k])
        _check_upper(signed, limit)
        cost += Q(signed)
    assert cost < 0
    return conflict


@pytest.mark.parametrize('confidence', [[1., 1.], [0., 1.], [1., 0.], [0., 0.]])
def test_genuine_mixed_conflict_requires_both_bounds(confidence):
    obs = _images(confidence=confidence)
    model = _model(obs, (1.25, 1.30))
    coupling, hard = problem._prepare_rows(model)
    np.testing.assert_array_equal(coupling, [True, True])
    # z <= -8/5 from row 0 and z >= -3/2 from row 1 cannot both hold.
    assert (Q('0.30') - Q('0.5')) * 8 < (Q('1.25') - Q('1.5')) * 6
    conflict = _check_conflict(hard, {
        0: ('fraction', .2, .3), 1: ('position', 1.25, 1.30),
    })
    assert {(t.constraint_index, t.relation) for t in conflict.terms} == {
        (0, '<='), (1, '>='),
    }
    for mask, witness in (([True, False], [-2., 0.]), ([False, True], [-1.4, 0.])):
        changed = replace(model, feasible=replace(model.feasible, applicable=mask))
        active, remaining = problem._prepare_rows(changed)
        assert problem._hard_precheck(remaining) == (True, None, ())
        np.testing.assert_array_equal(active, np.logical_or(confidence, mask))
        np.testing.assert_array_equal(remaining.indices, np.flatnonzero(mask))
        np.testing.assert_array_equal(remaining.status(witness)[0], [True])


@pytest.mark.parametrize('equality', [None, 'fixed', 'equal'])
def test_local_conflict_indices_survive_two_compactions_and_reentry(equality):
    filler = (1, 0, .75, (2, 0, 0))
    rows = [filler, ROWS[0], ROWS[0], filler, ROWS[1], ROWS[1], filler]
    obs = sep.resolve_separator_observations(
        POINTS, rows, domain=BOX, measurement='f', confidence=[0.] * 7,
        ids=[41, 97],
    )
    keys = _row_ids(obs)
    units = ['p', 'p', 'f', 'f', 'f', 'p', 'p']
    enabled = [False, False, True, False, False, True, False]
    lo = [MAX, -MAX, .2, -MAX, MAX, 1.25, MAX]
    hi = list(lo)
    if equality is None:
        hi[2], hi[5] = .3, 1.30
    options = dict(space=units, applicable=enabled)
    feasible = (sep.FixedValue(lo, **options) if equality == 'fixed'
                else sep.Interval(lo, hi, **options))
    full = sep.FitModel(feasible=feasible).bind(obs)
    _, selected = full._select([False, True, True, True, False, True, True])
    _, removed = selected._select([True, False, True, True, True])
    _, remaining = problem._prepare_rows(removed)
    assert problem._hard_precheck(remaining) == (True, None, ())
    _, restored = full._select([True] * 7)
    for model, local in ((full, (2, 5)), (selected, (1, 3)), (restored, (2, 5))):
        coupling, hard = problem._prepare_rows(model)
        np.testing.assert_array_equal(np.flatnonzero(coupling), local)
        np.testing.assert_array_equal(hard.indices, local)
        conflict = _check_conflict(hard, {
            local[0]: ('fraction', lo[2], hi[2]),
            local[1]: ('position', lo[5], hi[5]),
        })
        records = hard.observations.to_records(use_ids=True)
        for t in conflict.terms:
            record = records[t.constraint_index]
            original = 2 if t.constraint_index == local[0] else 5
            assert record['input_index'] == original
            assert record['row_id'] == keys[original]
            assert record['shift'] == rows[original][-1]
            assert (record['site_i'], record['site_j']) == (41, 97)
        assert f'rows {list(local)}' in conflict.message
    assert not obs.warnings


@pytest.mark.parametrize('delta,z,expected,passes', [
    ((16., 0.), -256. + 2.**-32, [2.**-41, 2.**-37], [True, False]),
    ((.125, 0.), -2.**-6 + 2.**-43, [2.**-38, 2.**-41], [False, True]),
    ((2.**40, 2.**40), -2.**81, [0., 2.**-13], [True, False]),
])
@pytest.mark.parametrize('fixed', [True, False])
def test_equality_uses_two_stored_operands_and_two_tolerances(
    delta, z, expected, passes, fixed,
):
    points = [(0., 0.), delta]
    rows = [(0, 1, 0.)] * 2
    obs = sep.resolve_separator_observations(
        points, rows, measurement='p', confidence=[0., 0.],
    )
    units = ['fraction', 'position']
    term = (sep.FixedValue(0., space=units) if fixed
            else sep.Interval(0., [0., 0.], space=units))
    model = sep.FitModel(feasible=term).bind(obs)
    coupling, hard = problem._prepare_rows(model)
    np.testing.assert_array_equal(coupling, [True, True])
    weights = (z, 0.)
    reference = [_prediction(obs, k, unit, weights) for k, unit in enumerate(units)]
    assert reference == expected
    np.testing.assert_array_equal(hard.predict(weights), reference)
    checks = hard.status(weights)
    np.testing.assert_array_equal(checks[0], passes)
    for k, unit in enumerate(units):
        assert tuple(v[k] for v in checks) == _admission(0., reference[k], 0.)
        single = sep.resolve_separator_observations(points, rows[:1], measurement=unit)
        control = sep.build_power_fit_problem(
            single, model=sep.FitModel(feasible=sep.FixedValue(0.)),
        )
        assert control.predict_measurement(weights)[0] == reference[k]
        assert control.objective_breakdown(weights).hard_constraints_satisfied \
            is passes[k]
    if delta[1]:
        assert obs.distance2[0] == 2.**81
        assert obs.distance[0] ** 2 != obs.distance2[0]
        assert reference[0] * obs.distance[0] != reference[1]
    # The two equalities on the diagonal need not admit the same weights.
    # An inconclusive enclosure must never override the final row check.
    assert problem._hard_precheck(hard) == (True, None, ())


def test_position_row_can_pass_beyond_the_first_projection_failure():
    d = 2.**-40
    bound = -4.813038028951343e-13
    obs = sep.resolve_separator_observations(
        [(0., 0.), (d, 0.)], [(0, 1, 0.)], measurement='position', confidence=[0.],
    )
    built = sep.build_power_fit_problem(
        obs, model=sep.FitModel(feasible=sep.FixedValue(bound)),
    )
    assert built.hard_feasible and built.hard_conflict is None
    _check_projection(built._hard_rows, [(bound, bound)])
    y = 5.186961971048729e-13
    assert built._hard_rows.projection[1][0] == y
    # The first outward neighbor fails. The tolerance then jumps while
    # the rounded gap stays constant, admitting two more positions.
    for passes in (True, False, True, True, False):
        weights = [2 * d * (y - d / 2), 0.]
        assert built.predict_measurement(weights)[0] == y
        admitted, gap, tolerance = _admission(bound, y, bound)
        assert admitted is passes
        status = built.objective_breakdown(weights)
        assert status.hard_constraints_satisfied is passes
        assert status.hard_max_violation == gap
        assert status.hard_max_tolerance == tolerance
        y = math.nextafter(y, math.inf)


def test_common_shift_requires_new_affine_check_even_at_equal_difference():
    obs = sep.resolve_separator_observations(
        [(0., 0.), (1., 0.)], [(0, 1, .5), (1, 0, .5)], confidence=[0., 0.],
    )
    near = .49999999999899286
    term = sep.FixedValue([near, .5], space=['fraction', 'position'])
    _, hard = problem._prepare_rows(sep.FitModel(feasible=term).bind(obs))
    assert problem._hard_precheck(hard) == (True, None, ())
    assert hard.bounds.difference_upper[0] < 0.
    shifted = 1. + 2.**-52
    for weight, passes in ((shifted, True), (0., False)):
        w = [weight, weight]
        # The ordinary branch rounds after the first sum at these scales.
        prediction = (.5 + .5 * weight) - .5 * weight
        assert _admission(near, prediction, near)[0] is passes
        np.testing.assert_array_equal(hard.predict(w), [prediction] * 2)
        np.testing.assert_array_equal(hard.status(w)[0], [passes, True])


def test_effective_terms_and_site_coupling_follow_local_selection():
    points = [(float(k), 0.) for k in range(6)]
    obs = sep.resolve_separator_observations(
        points, [(k, k+1, .5) for k in range(5)],
        confidence=[2., 0., 0., 0., 0.],
    )
    soft = (
        sep.SoftIntervalPenalty(.1, .9, [0., 3., 0., 0., 0.], space='p'),
        sep.SoftIntervalPenalty(.3, .7, [0., 0., 4., 0., 0.], space='f'),
    )
    hard = sep.FixedValue(.5, applicable=[False, False, False, True, False])
    model = sep.FitModel(feasible=hard, penalties=soft).bind(obs)
    # At zero weights both positive penalties have zero cost.
    assert np.all(obs.distance == 1.)
    for term in model.penalties:
        assert term.lower < .5 < term.upper
    selected, active = problem._prepare_rows(model)
    np.testing.assert_array_equal(selected, [True] * 4 + [False])
    np.testing.assert_array_equal(active.indices, [3])
    np.testing.assert_array_equal(active.status(np.zeros(6))[0], [True])
    graph = problem._build_fit_connectivity_diagnostics(
        obs, model=model, gauge_policy='test',
    )
    assert graph.candidate_graph.n_components == 1
    assert graph.effective_graph.n_components == 5
    assert not graph.offsets_identified_in_objective
    assert problem._connected_components(6, obs.i[selected], obs.j[selected]) == [
        [0, 1, 2, 3, 4], [5],
    ]
    for k in (0, 1):
        changed = replace(model, penalties=(soft[k],))
        mask, kept = problem._prepare_rows(changed)
        np.testing.assert_array_equal(mask, [True, k == 0, k == 1, True, False])
        np.testing.assert_array_equal(kept.indices, [3])
    for mask in (
        [True, False, True, False, True], [True, False, False, False, True],
        [False] * 5,
    ):
        _, subset = model._select(mask)
        actual, absent = problem._prepare_rows(subset)
        np.testing.assert_array_equal(actual, selected[mask])
        assert absent is None and problem._hard_precheck(absent) == (True, None, ())
        assert problem._requires_admm(subset, has_hard_constraints=False) is mask[2]
    np.testing.assert_array_equal(problem._prepare_rows(model)[0], selected)


def test_empty_hard_set_has_no_bounds_and_preserves_direct_fit():
    points = [(0., 0.), (1., 0.)]
    obs = sep.resolve_separator_observations(points, [(0, 1, .5)]).subset([False])
    reg = sep.L2Regularization(1., [2., 4.])
    model = sep.FitModel(feasible=sep.FixedValue(.1), regularization=reg)
    built = sep.build_power_fit_problem(obs, model=model)
    assert built._hard_rows is None and built.bounds.measurement_lower is None
    assert not built.quadratic_operator.has_hard_constraints
    assert built.quadratic_operator.normal_equations_characterize_fit
    fit = sep.fit_weights_from_separators(points, obs, model=model, solver='direct')
    plain = sep.fit_weights_from_separators(
        points, obs, model=replace(model, feasible=None), solver='direct',
    )
    assert fit.is_optimal and fit.objective == plain.objective
    np.testing.assert_array_equal(fit.weights, [2., 4.])
    constrained, unconstrained = fit.to_report(obs), plain.to_report(obs)
    term = constrained.pop('model')['feasible']
    assert term['kind'] == 'FixedValue' and term['value'] == []
    assert term['broadcast']['value'] == .1
    assert unconstrained.pop('model')['feasible'] is None
    fingerprint = constrained.pop('model_fingerprint')
    assert fingerprint != unconstrained.pop('model_fingerprint')
    assert constrained == unconstrained


def _collinear(n, dim=2):
    points = [(float(i),) + (0.,) * (dim - 1) for i in range(n)]
    box = Box2D if dim == 2 else pv.Box
    return points, box(((-1., 3.),) + ((-1., 1.),) * (dim - 1))


@pytest.mark.parametrize('n, dim', [(2, 2), (3, 2), (2, 3)])
@pytest.mark.parametrize('resolved', [False, True])
@pytest.mark.parametrize('kwargs', [
    pytest.param({}, id='default'),
    pytest.param({'fit_solver': 'direct'}, id='direct'),
    pytest.param({'fit_solver': 'direct', 'options': sep.ActiveSetOptions(max_iter=1)},
                 id='short-budget'),
])
def test_active_direct_rejects_hard_candidates_before_work(
    monkeypatch, n, dim, resolved, kwargs,
):
    from pyvoro2.inverse.separator import active

    points, box = _collinear(n, dim)
    rows = [(0, n - 1, .5)]
    if resolved:
        rows = sep.resolve_separator_observations(points, rows, domain=box)
    model = sep.FitModel(feasible=sep.Interval(.25, .75))
    build = Mock(wraps=active._assemble_power_fit_problem)
    fit = Mock(wraps=active._fit_power_weights_resolved)
    realize = Mock(wraps=active.match_realized_pairs)
    monkeypatch.setattr(active, '_assemble_power_fit_problem', build)
    monkeypatch.setattr(active, '_fit_power_weights_resolved', fit)
    monkeypatch.setattr(active, 'match_realized_pairs', realize)
    with pytest.raises(ValueError, match="solver='direct'.*solver='admm'"):
        sep.solve_self_consistent_power_weights(
            points, rows, domain=box, model=model, active0=[False], **kwargs,
        )
    build.assert_not_called()
    fit.assert_not_called()
    realize.assert_not_called()


@pytest.fixture(params=['dense', 'sparse'])
def backend(request):
    if request.param == 'sparse':
        pytest.importorskip('scipy.sparse.linalg')
    return request.param


def test_direct_interval_without_any_candidates_is_no_work(backend):
    points, box = _collinear(2)
    model = sep.FitModel(feasible=sep.Interval(.25, .75))
    fixed = sep.fit_weights_from_separators(
        points, [], domain=box, model=model, solver='direct', linear_backend=backend,
    )
    result = sep.solve_self_consistent_power_weights(
        points, [], domain=box, model=model, fit_solver='direct',
        fit_linear_backend=backend,
    )
    assert result.termination == 'self_consistent' and not result.active_mask.size
    for fit in (fixed, result.fit):
        assert fit.is_optimal
        assert (fit.solver, fit.linear_backend, fit.n_iter) == ('none', None, 0)


@pytest.mark.parametrize('n, dim, short', [
    (2, 2, False), (3, 2, False), (2, 2, True), (2, 3, False),
])
def test_active_admm_can_start_without_selected_hard_rows(backend, n, dim, short):
    points, box = _collinear(n, dim)
    obs = sep.resolve_separator_observations(points, [(0, n - 1, .5)], domain=box)
    result = sep.solve_self_consistent_power_weights(
        points, obs, domain=box, model=sep.FitModel(feasible=sep.Interval(.25, .75)),
        active0=[False], fit_solver='admm', fit_linear_backend=backend,
        options=sep.ActiveSetOptions(max_iter=1) if short else None,
        return_history=True,
    )
    assert result.termination == ('max_outer_iter' if short else 'self_consistent')
    assert result.active_mask.tolist() == [n == 2]
    assert result.history[0].n_active_fit == 0
    assert len(result.history) == (2 if n == 2 and not short else 1)
    assert result.fit.is_optimal
    if n == 2:
        # With one outer step only the mandatory refit sees the added row.
        assert result.fit.solver == 'admm' and result.fit.n_iter > 0
        assert result.fit.objective.hard_constraints_satisfied
    else:
        assert result.fit.solver == 'none' and result.fit.n_iter == 0
    report = result.to_report()
    assert report['schema']['version'] == 5
    expected_ids = list(_row_ids(obs)) if n == 2 else []
    assert report['fit']['observation_set']['row_ids'] == expected_ids
    assert json.loads(sep.dumps_report_json(report)) == report


def test_full_hard_conflict_does_not_veto_active_subset(backend):
    points, box = _collinear(3)
    rows = [(0, 1, .5), (1, 2, .5), (0, 2, .5)]
    obs = sep.resolve_separator_observations(points, rows, domain=box)
    model = sep.FitModel(feasible=sep.FixedValue(.75))
    full = sep.build_power_fit_problem(obs, model=model)
    assert not full.hard_feasible and full.hard_conflict is not None
    mask = [True, True, False]
    result = sep.solve_self_consistent_power_weights(
        points, rows, domain=box, model=model, active0=mask, fit_solver='admm',
        fit_linear_backend=backend,
    )
    assert result.termination == 'self_consistent'
    assert result.active_mask.tolist() == mask
    assert result.fit.is_optimal and result.fit.conflict is None
    assert result.fit.objective.hard_constraints_satisfied
    assert result.fit.predicted.shape == (2,)
    assert all(_admission(.75, y, .75)[0] for y in result.fit.predicted)


def test_disabled_rows_never_enter_hard_arithmetic(monkeypatch):
    tiny, huge = 2.**-530, 2.**511
    obs = sep.resolve_separator_observations(
        [(0., 0.), (tiny, 0.), (huge, 0.), (1., 0.)],
        [(0, 1, 0.), (0, 2, 0.), (0, 3, .5)],
        measurement='p', confidence=[0.] * 3,
    )
    feasible = sep.Interval(
        [0., 0., .4], [1., 5., .6], space=['f', 'f', 'p'],
        applicable=[False, False, True],
    )
    model = sep.FitModel(
        feasible=feasible,
        penalties=(sep.SoftIntervalPenalty(-MAX, MAX, [0.] * 3, space='f'),),
    ).bind(obs)
    # The first unused slope and the second upper edge are out of range.
    assert Q(1, 2) / Q(tiny)**2 > MAX
    assert (Q(5) - Q(1, 2)) * 2 * Q(huge)**2 > MAX
    with monkeypatch.context() as patch:
        calls = []

        def guard(name):
            original = getattr(problem, name)

            def checked(*args):
                for arg in args:
                    assert np.shape(arg) in ((), (1,))
                    assert np.all(np.isfinite(arg))
                calls.append(name)
                return original(*args)

            patch.setattr(problem, name, checked)

        operations = {
            '_stable_ratio_difference', '_hard_accepted_measurement_bounds',
            '_hard_certificate_bounds', '_stable_affine_difference', '_hard_row_status',
        }
        for name in operations:
            guard(name)
        coupling, hard = problem._prepare_rows(model)
        np.testing.assert_array_equal(coupling, [False, False, True])
        assert problem._hard_precheck(hard) == (True, None, ())
        assert hard.status([0., MAX, MAX, 0.])[0].all()
        assert set(calls) == operations
        calls.clear()
        off = replace(model, feasible=replace(feasible, applicable=False))
        mask, none = problem._prepare_rows(off)
        assert not mask.any() and none is None and not calls

    for mask in ([True, False, True], [False, True, True]):
        enabled = replace(model, feasible=replace(feasible, applicable=mask))
        _, hard = problem._prepare_rows(enabled)
        possible, conflict, notes = problem._hard_precheck(hard)
        assert possible and conflict is None
        assert len(notes) == 1 and 'incomplete' in notes[0]
        np.testing.assert_array_equal(hard.status(np.zeros(4))[0], [True, True])
    # Keeping the tiny connector in position units needs no fractional slope.
    enabled = replace(model, feasible=replace(feasible, applicable=True, space='p'))
    _, hard = problem._prepare_rows(enabled)
    assert np.all(np.isfinite(hard.alpha))
    assert problem._hard_precheck(hard) == (True, None, ())
    assert not obs.warnings


def test_incomplete_direction_does_not_hide_mixed_negative_cycle():
    d = 2.**511
    obs = sep.resolve_separator_observations(
        [(0., 0.), (d, 0.), (1., 0.)],
        [(1, 2, .5), (0, 1, .5), (0, 2, .5), (1, 0, .5)],
        confidence=[1., 0., 0., 0.],
    )
    term = sep.Interval(
        [0., .9, 0., .9*d], [1., 5., 1., d], space=['p', 'f', 'p', 'p'],
        applicable=[False, True, False, True],
    )
    model = sep.FitModel(feasible=term).bind(obs)
    coupling, hard = problem._prepare_rows(model)
    np.testing.assert_array_equal(coupling, [True, True, False, True])
    # Both lower directions remain finite. The upper fraction edge overflows.
    assert math.isinf(hard.bounds.difference_upper[0])
    conflict = _check_conflict(hard, {
        1: ('fraction', .9, 5.), 3: ('position', .9*d, d),
    })
    assert all(t.relation == '>=' for t in conflict.terms)
    assert not obs.warnings


@pytest.mark.parametrize('unit', ['fraction', 'position'])
def test_scalar_admm_uses_prepared_projection_and_checks_returned_weights(
    monkeypatch, unit,
):
    points = [(0., 0.), (2., 0.)]
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .25)], confidence=[0.], measurement=unit,
    )
    model = sep.FitModel(feasible=sep.Interval(.45, .55))
    endpoints = problem._hard_accepted_measurement_bounds
    project = solver._project_hard_bounds
    status = problem._HardRows.status
    accepted, projections, checked = [], [], []

    def prepare(lower, upper):
        assert not accepted
        np.testing.assert_array_equal(lower, [.45])
        np.testing.assert_array_equal(upper, [.55])
        accepted.append(endpoints(lower, upper))
        return accepted[0]

    def project_once(values, lower, upper):
        np.testing.assert_array_equal((lower, upper), accepted[0])
        projections.append(values)
        return project(values, lower, upper)

    def verify(hard, weights):
        checked.append(weights.copy())
        return status(hard, weights)

    monkeypatch.setattr(problem, '_hard_accepted_measurement_bounds', prepare)
    monkeypatch.setattr(solver, '_project_hard_bounds', project_once)
    monkeypatch.setattr(problem._HardRows, 'status', verify)
    result = sep.fit_weights_from_separators(
        points, obs, model=model, solver='admm', linear_backend='dense',
    )
    assert result.is_optimal and result.objective.mismatch == 0.
    assert len(accepted) == 1 and len(projections) >= 2
    np.testing.assert_array_equal(checked[-1], result.weights)
    y = _prediction(obs, 0, unit, result.weights)
    admitted, gap, tol = _admission(.45, y, .55)
    assert admitted and result.objective.hard_constraints_satisfied
    assert result.objective.hard_max_violation == gap
    assert result.objective.hard_max_tolerance == tol


def test_mixed_triangle_needs_all_three_conditions():
    # The cycle has distances 3, 4 and 5. Each midpoint forces z = 0.
    obs = sep.resolve_separator_observations(
        [(0., 0.), (3., 0.), (3., 4.)],
        [(0, 1, .5), (1, 2, .5), (2, 0, .5)], confidence=[0.] * 3,
    )
    term = sep.FixedValue([.5, 2., .5], space=['f', 'p', 'f'])
    owner = sep.FitModel(feasible=term).bind(obs)
    _, hard = problem._prepare_rows(owner)
    assert problem._hard_precheck(hard) == (True, None, ())
    assert hard.status([1., 1., 1.])[0].all()
    # Row 2 now requires w[2] - w[0] = 5, inconsistent with the other two.
    changed = replace(owner, feasible=replace(term, value=[.5, 2., .6]))
    _, hard = problem._prepare_rows(changed)
    possible, conflict, notes = problem._hard_precheck(hard)
    assert not possible and not notes
    assert {t.constraint_index for t in conflict.terms} == {0, 1, 2}
    assert all(t.relation == '>=' for t in conflict.terms)
    assert sum(-Q(t.bound_value) for t in conflict.terms) < 0
    for drop, candidate in enumerate(([0., 5., 5.], [0., 0., 5.], [0., 0., 0.])):
        _, model = changed._select(np.arange(3) != drop)
        _, hard = problem._prepare_rows(model)
        assert problem._hard_precheck(hard) == (True, None, ())
        assert hard.status(candidate)[0].all()


def test_large_position_tolerance_cannot_admit_another_rows_fraction():
    obs = sep.resolve_separator_observations(
        [(0., 0.), (.125, 0.), (2.**40, 0.)], [(1, 0, .5), (0, 2, .5)],
    )
    term = sep.FixedValue([0., 2.**39], space=['f', 'p'])
    model = sep.FitModel(feasible=term).bind(obs)
    _, hard = problem._prepare_rows(model)
    ok, violation, tolerance = hard.status([0., -2.**-6 + 2.**-43, 0.])
    assert tolerance[0] < violation[0] < tolerance[1]
    np.testing.assert_array_equal(ok, [False, True])
