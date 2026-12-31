"""Compact hard coordinates, unit summaries and reconstruction in fit order."""

import copy
from dataclasses import fields, replace
from fractions import Fraction
import math
import pickle
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2.inverse import separator as sep


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        before = np.geterr()
        yield
        assert np.geterr() == before


def _images(applicable=(True, True), *, reverse=False):
    points = [[.5, 1., 1.], [8.5, 1., 1.]]
    box = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
    order = [1, 0] if reverse else [0, 1]

    def rows(*values):
        return [values[k] for k in order]

    first, second = rows(-2, -1)
    # The fit-local indices differ from the original input indices.
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .25, (s, 0, 0)) for s in (-2, first, -1, second)],
        domain=box, measurement='f', ids=[91, 7],
    ).subset([False, True, False, True])
    term = sep.Interval(
        rows(.20, 1.05), rows(.375, 1.374), space=rows('f', 'p'),
        applicable=rows(*applicable),
    )
    model = sep.FitModel(sep.SquaredLoss(space='p'), term).bind(obs)
    return sep.build_power_fit_problem(obs, model=model)


def _restored(problem):
    yield problem
    yield copy.copy(problem)
    yield copy.deepcopy(problem)
    yield pickle.loads(pickle.dumps(problem))
    yield replace(problem)
    yield type(problem)(**{f.name: getattr(problem, f.name) for f in fields(problem)})


@pytest.mark.parametrize('applicable', [
    (True, True), (False, True), (True, False), (False, False),
])
def test_compact_maps_survive_reconstruction(applicable):
    original = _images(applicable)
    indices = tuple(i for i, enabled in enumerate(applicable) if enabled)
    ids = [row['row_id'] for row in original.constraints.to_records()]
    for p in _restored(original):
        assert p.measurement == 'fraction' and p.loss_space == 'position'
        np.testing.assert_array_equal(p.measurement_target, [.25, .25])
        np.testing.assert_array_equal(p.loss_target, [.5, .75])
        np.testing.assert_array_equal(p.predict_loss([0., 0.]), [1., 1.5])
        np.testing.assert_array_equal(p.predict_measurement([0., 0.]), [.5, .5])
        assert p.bounds.constraint_indices == indices
        assert p.bounds.spaces == tuple(('fraction', 'position')[i] for i in indices)
        assert p.bounds.row_ids == tuple(ids[i] for i in indices)
        assert p.quadratic_operator.bounds is p.bounds
        for array in (p.bounds.measurement_upper, p.bounds.difference_lower):
            if array is not None:
                with pytest.raises(ValueError):
                    array.setflags(write=True)
        for z in (-2., 0.):
            info = p.objective_breakdown([z, 0.])
            assert info == original.objective_breakdown([z, 0.])
            assert info.hard_constraints_satisfied is (not indices or z == -2.)
            assert len(info.hard_by_space) == len(indices)
            assert all(group.satisfied is (z == -2.) for group in info.hard_by_space)
            if indices:
                assert info.hard_worst_row.constraint_index == indices[0]
                assert info.hard_worst_row.row_id == ids[indices[0]]
            else:
                assert info.hard_worst_row is None
            if len(indices) == 1:
                assert info.hard_max_violation == info.hard_by_space[0].max_violation
                assert info.hard_max_tolerance == info.hard_by_space[0].max_tolerance
            elif indices:
                assert info.hard_max_violation is info.hard_max_tolerance is None
            else:
                assert info.hard_max_violation == info.hard_max_tolerance == 0.


def _tolerance(lo, y, hi):
    return 1.e-12 + 64 * 2.**-52 * max(abs(lo), abs(y), abs(hi))


@pytest.mark.parametrize('reverse', [False, True])
def test_worst_row_uses_its_own_tolerance(reverse):
    p = _images(reverse=reverse)
    info = p.objective_breakdown(np.zeros(2))
    t0, t1 = _tolerance(.2, .5, .375), _tolerance(1.05, 1.5, 1.374)
    assert 1.5 - 1.374 > .125 and .125 / t0 > (1.5 - 1.374) / t1
    fraction, position = info.hard_by_space
    assert (fraction.space, position.space) == ('fraction', 'position')
    assert not fraction.satisfied and not position.satisfied
    assert fraction.max_violation == .125 and fraction.max_tolerance == t0
    assert position.max_violation == 1.5 - 1.374 and position.max_tolerance == t1
    worst = info.hard_worst_row
    index = 1 if reverse else 0
    row = p.constraints.to_records()[index]
    assert row['shift'] == (-2, 0, 0)
    assert worst.constraint_index == index and worst.row_id == row['row_id']
    assert worst.space == 'fraction' and worst.violation == .125
    assert worst.tolerance == t0
    trial = sep.build_power_fit_result(
        p, np.zeros(2), status='trial', converged=False,
    )
    assert trial.objective == info
    assert trial.model is p.model
    report = trial.to_report(p.constraints, use_ids=True)
    assert report['objective_breakdown']['hard_worst_row'] == {
        'constraint_index': index, 'row_id': row['row_id'], 'space': 'fraction',
        'violation': .125, 'tolerance': t0,
    }


@pytest.mark.parametrize('value', [.5, .25])
def test_first_applicable_row_wins_exact_ties(value):
    obs = sep.resolve_separator_observations(
        [(0., 0.), (1., 0.)], [(0, 1, .5)] * 3,
    )
    model = sep.FitModel(feasible=sep.FixedValue(
        [40., value, value], space=['p', 'p', 'f'], applicable=[False, True, True],
    )).bind(obs)
    p = sep.build_power_fit_problem(obs, model=model)
    info = p.objective_breakdown([0., 0.])
    assert info.hard_worst_row.constraint_index == 1
    assert info.hard_worst_row.space == 'position'
    assert info.hard_worst_row.violation == .5 - value


def test_extreme_ratios_do_not_use_overflowing_products_or_rounded_quotients():
    # The relative part dominates both tolerances. The two quotients
    # round to the same float but differ as ratios of the rounded operands.
    a = 2.**1018
    b = math.nextafter(a, math.inf)
    obs = sep.resolve_separator_observations(
        [(0., 0.), (1., 0.)], [(0, 1, .5)] * 2, confidence=[0., 0.],
    )
    model = sep.FitModel(feasible=sep.FixedValue([a, b], space=['f', 'p'])).bind(obs)
    p = sep.build_power_fit_problem(obs, model=model)
    info = p.objective_breakdown([2.**1017, 0.])
    x, y = info.hard_by_space
    assert math.isinf(x.max_violation * y.max_tolerance)
    ratios = [Fraction(g.max_violation) / Fraction(g.max_tolerance) for g in (x, y)]
    assert ratios[0] < ratios[1] and float(ratios[0]) == float(ratios[1])
    assert info.hard_worst_row.constraint_index == 1


def test_inconsistent_columns_and_row_mappings_cannot_be_restored():
    p = _images((False, True))
    for changes in (
        dict(bounds=replace(p.bounds, constraint_indices=(0,))),
        dict(bounds=replace(p.bounds, spaces=('fraction',))),
        dict(bounds=replace(p.bounds, row_ids=('wrong',))),
        dict(bounds=replace(p.bounds, difference_upper=[9.])),
        dict(bounds=replace(p.bounds, measurement_lower=[1.])),
        dict(z_obs=[1., 2.]), dict(edge_weight=[1., 2.]),
        dict(offset_identifying_constraint_mask=[False, False]),
        dict(regularization_reference=[1., 2.]), dict(regularization_strength=1.),
        dict(hard_feasible=False),
    ):
        with pytest.raises(ValueError):
            replace(p, **changes)
        state = [changes.get(f.name, getattr(p, f.name)) for f in fields(p)]
        with pytest.raises(ValueError):
            object.__new__(type(p)).__setstate__(state)


def test_stale_specification_cannot_attach_the_wrong_model_to_a_trial():
    p = _images()
    other = replace(p.model, penalties=(sep.SoftIntervalPenalty(0., 1., 1.),))
    for victim in ('specification', 'resolved'):
        stale = copy.deepcopy(p)
        if victim == 'specification':
            object.__setattr__(stale, 'model', other)
        else:
            object.__setattr__(stale.model.feasible, 'lower', np.array([-.5, 1.05]))
        with pytest.raises(ValueError, match='model'):
            sep.build_power_fit_result(
                stale, [0., 0.], status='trial', converged=False,
            )
        with pytest.raises(ValueError, match='model'):
            stale.objective_breakdown([0., 0.])


@pytest.mark.parametrize('kind', ['Huber', 'exponential', 'reciprocal'])
def test_recovered_bound_model_rechecks_scalar_family_on_its_own_rows(kind):
    problem = _images()
    spec = problem.model
    if kind == 'Huber':
        object.__setattr__(spec, 'mismatch', sep.HuberLoss(.25))
    else:
        term = (sep.ExponentialBoundaryPenalty(0., 1., .25, 0., .1)
                if kind == 'exponential' else
                sep.ReciprocalBoundaryPenalty(0., 1., .25, 0., .1))
        object.__setattr__(spec, 'penalties', (term,))
    with pytest.raises(ValueError, match='scalar source-space'):
        sep.build_power_fit_problem(problem.constraints, model=spec)
