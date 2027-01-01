"""Observation ownership, unit normalization and public solve capabilities."""

import copy
from dataclasses import fields, replace
from itertools import product
import json
import math
import pickle
from unittest.mock import patch

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import _identity, problem, solver
from pyvoro2.inverse.separator._identity import _observation_identity, _row_ids


POINTS = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
BOX = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
ROWS = [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))]
BOUNDARIES = (sep.ExponentialBoundaryPenalty, sep.ReciprocalBoundaryPenalty)


def _observations(rows=ROWS, **kwargs):
    return sep.resolve_separator_observations(
        POINTS, rows, domain=BOX, allow_empty=True, **kwargs,
    )


def _pickle(obj):
    return pickle.loads(pickle.dumps(obj))


def _count_identities():
    return patch.object(
        _identity, '_build_observation_identity',
        wraps=_identity._build_observation_identity,
    )


@pytest.mark.parametrize('operation', ['bind', 'build', 'fit'])
@pytest.mark.parametrize('binding', ['unbound', 'same', 'distinct'])
def test_validate_once_per_owner_per_call(operation, binding):
    obs = _observations([ROWS[0], ROWS[0], ROWS[1]])
    other = replace(obs, warnings=('model owner',))
    model = sep.FitModel()
    if binding != 'unbound':
        model = model.bind(other if binding == 'distinct' else obs)
    for _ in range(2):
        # Count only the public operation, excluding setup and reporting.
        with _count_identities() as builds:
            if operation == 'bind':
                result = model.bind(obs)
            elif operation == 'build':
                result = sep.build_power_fit_problem(obs, model=model)
            else:
                result = sep.fit_weights_from_separators(POINTS, obs, model=model)
        checked = [call.args[0] for call in builds.call_args_list]
        assert sum(item is obs for item in checked) == 1
        assert sum(item is other for item in checked) == int(binding == 'distinct')
        assert len(checked) == (2 if binding == 'distinct' else 1)

    if operation == 'bind':
        assert result._observations is obs
    elif operation == 'build':
        assert result.constraints is obs and result.model is model
    else:
        assert result.is_optimal and result.solver == 'direct'
        assert 'model owner' not in result.warnings
        report = result.to_report(other)
        assert report['observation_set']['row_ids'] == list(_row_ids(obs))
        assert report['schema']['version'] == 5


@pytest.mark.parametrize('victim', ['same', 'supplied', 'owner'])
@pytest.mark.parametrize('corruption', ['rows', 'source'])
def test_next_call_rechecks_either_owner(victim, corruption):
    obs = _observations()
    owner = obs if victim == 'same' else replace(obs)
    model = sep.FitModel().bind(owner)
    fit = sep.fit_weights_from_separators(POINTS, obs, model=model)
    operations = (
        lambda: model.bind(obs),
        lambda: sep.build_power_fit_problem(obs, model=model),
        lambda: sep.fit_weights_from_separators(POINTS, obs, model=model),
        lambda: fit.to_report(owner),
    )
    for call in operations:
        call()
    damaged = owner if victim == 'owner' else obs
    if corruption == 'rows':
        object.__setattr__(damaged, 'input_index', damaged.input_index[::-1])
    else:
        source = _identity._source_identity(damaged)
        forged = replace(source, fingerprint='x')
        object.__setattr__(damaged, '_source_identity', forged)
    for call in operations:
        with pytest.raises(ValueError, match='identity|source'):
            call()


def test_equivalent_binding_follows_first_source_of_supplied_observations():
    resolved = _observations()
    data = {field.name: getattr(resolved, field.name) for field in fields(resolved)}
    original = sep.SeparatorObservations(**data)
    supplied = replace(original, warnings=('supplied warning',))
    model = sep.FitModel().bind(original)
    fit = sep.fit_weights_from_separators(POINTS, supplied, domain=BOX, model=model)
    assert 'supplied warning' in fit.warnings
    assert fit.to_report(supplied)['source']['binding'] == 'bound'
    assert _identity._source_identity(original) is None
    with pytest.raises(ValueError, match='source binding'):
        model.bind(supplied)
    with pytest.raises(ValueError, match='source binding'):
        fit.to_report(original)
    sep.fit_weights_from_separators(POINTS, original, domain=BOX, model=model)
    assert model.bind(supplied)._observations is supplied


def test_bound_fit_rejects_another_source_and_row_order_of_equal_length():
    obs = _observations()
    model = sep.FitModel().bind(obs)
    translated = POINTS + [0., .25, 0.]
    other = sep.resolve_separator_observations(translated, ROWS, domain=BOX)
    assert _row_ids(obs) == _row_ids(other)
    for points, supplied in ((translated, other), (POINTS, _observations(ROWS[::-1]))):
        with pytest.raises(ValueError, match='origin'):
            sep.build_power_fit_problem(supplied, model=model)
        with pytest.raises(ValueError, match='origin'):
            sep.fit_weights_from_separators(points, supplied, model=model)


def test_active_preflight_checks_existing_owner_once_per_call():
    obs = _observations()
    model = sep.FitModel(feasible=sep.Interval(.1, .9)).bind(obs)
    with _count_identities() as builds:
        with pytest.raises(ValueError, match="fit_solver='admm'"):
            sep.solve_self_consistent_power_weights(
                POINTS, obs, model=model, domain=BOX, active0=[False, False],
            )
    builds.assert_called_once_with(obs)


def test_selection_rechecks_existing_owner_and_creates_a_new_subset():
    owner = _observations()
    model = sep.FitModel(feasible=sep.FixedValue([.1, .2])).bind(owner)
    with _count_identities() as builds:
        subset, selected = model._select([False, True])
    checked = [call.args[0] for call in builds.call_args_list]
    assert sum(item is owner for item in checked) == 1
    # Construction of the new observation set has its own identity.
    assert any(item is subset for item in checked)
    assert selected._observations is subset
    assert _row_ids(subset) == _row_ids(owner)[1:]
    object.__setattr__(subset, 'input_index', np.array([4]))
    with pytest.raises(ValueError, match='identity'):
        selected._select([True])


@pytest.mark.parametrize('short, canonical', [('f', 'fraction'), ('p', 'position')])
def test_aliases_are_inputs_only(short, canonical):
    obs = _observations(measurement=np.str_(short))
    control = _observations(measurement=canonical)
    assert type(obs.measurement) is str and obs.measurement == canonical
    assert _observation_identity(obs) == _observation_identity(control)
    assert obs.to_records() == control.to_records()
    assert replace(control, measurement=short).to_records() == obs.to_records()

    def fit(unit):
        model = sep.FitModel(
            sep.SquaredLoss(space=unit),
            sep.Interval(0., 2., space=unit),
            [sep.SoftIntervalPenalty(0., 1., .125, space=unit)],
            sep.L2Regularization(.5, [.25, -.25]),
        )
        return sep.fit_weights_from_separators(
            POINTS, ROWS, domain=BOX, measurement=unit, model=model, solver='admm',
        )

    result = fit(short)
    expected = fit(canonical)
    assert result.status == 'optimal'
    for name in ('weights', 'predicted', 'predicted_fraction', 'predicted_position',
                 'residuals', 'target', 'used_shifts'):
        np.testing.assert_array_equal(getattr(result, name), getattr(expected, name))
    assert result.to_records(obs) == expected.to_records(control)
    report = sep.build_fit_report(result, control)
    assert report == sep.build_fit_report(expected, obs)
    assert json.loads(sep.dumps_report_json(report)) == report
    assert report['schema']['version'] == 5
    assert replace(result, measurement=short).measurement == canonical
    assert replace(result.observation_view(obs), measurement=short).measurement == (
        canonical
    )
    for row in (obs.to_records()[0], result.to_records(obs)[0]):
        with pytest.raises(ValueError, match='measurement'):
            sep.dumps_report_json(dict(row, measurement=short))
    report['observation_set']['measurement'] = short
    with pytest.raises(ValueError, match='measurement'):
        sep.dumps_report_json(report)


@pytest.mark.parametrize('short, canonical', [('f', 'fraction'), ('p', 'position')])
def test_active_alias_and_bound_scalar(short, canonical):
    points = [[0., 0., 0.], [2., 0., 0.]]
    box = pv.Box(((-1., 3.), (-1., 1.), (-1., 1.)))
    rows = [(0, 1, .5 if short == 'f' else 1.)]
    obs = sep.resolve_separator_observations(
        points, rows, domain=box, measurement=canonical,
    )
    result = sep.solve_self_consistent_power_weights(
        points, rows, measurement=short, domain=box,
        model=sep.FitModel(sep.SquaredLoss(space=short)).bind(obs),
        active0=[False], return_history=True,
    )
    control = sep.solve_self_consistent_power_weights(
        points, rows, measurement=canonical, domain=box,
        active0=[False], return_history=True,
    )
    assert result.fit.measurement == canonical
    assert result.fit.weights is not None
    assert sep.build_active_set_report(result) == sep.build_active_set_report(control)


@pytest.mark.parametrize('bad', [
    'F', 'P', 'fraction ', ' p', 'pos', 'frac', '', b'f', 1, True,
    np.array('p'), np.array(['f', 'bad']), ['f', None],
])
def test_strict_unit_ingress(bad):
    obs = _observations()
    for call in (
        lambda: _observations(measurement=bad),
        lambda: replace(obs, measurement=bad),
        lambda: sep.fit_weights_from_separators(POINTS, obs, measurement=bad),
        lambda: sep.solve_self_consistent_power_weights(
            POINTS, obs, domain=BOX, measurement=bad,
        ),
        lambda: sep.SquaredLoss(space=bad),
        lambda: sep.Interval(0., 1., space=bad),
        lambda: sep.FixedValue(.25, space=bad),
        lambda: sep.SoftIntervalPenalty(0., 1., 1., space=bad),
        lambda: sep.ExponentialBoundaryPenalty(space=bad),
        lambda: sep.ReciprocalBoundaryPenalty(space=bad),
    ):
        with pytest.raises(ValueError, match='measurement|space'):
            call()


def test_source_measurement_and_term_inheritance_are_independent():
    obs = _observations(measurement='p', confidence=[0., .125])
    before = obs.to_records()
    model = sep.FitModel(
        sep.SquaredLoss(space='f'),
        sep.Interval([.25, 1.], [.25, 2.], space=['f', 'position']),
        [sep.SoftIntervalPenalty(.1, .2, [2., 0.], space=None),
         sep.SoftIntervalPenalty([0., .25], 1., .125, space='f'),
         sep.ExponentialBoundaryPenalty(space=None),
         sep.ReciprocalBoundaryPenalty(space=np.str_('f'))],
    ).bind(obs)
    assert model.mismatch.space == 'fraction'
    np.testing.assert_array_equal(model.feasible.space, ['fraction', 'position'])
    assert [p.space for p in model.penalties] == ['position', 'fraction'] * 2
    np.testing.assert_array_equal(model.penalties[0].strength, [2., 0.])
    assert model.penalties[1].strength == .125
    changed = replace(model, mismatch=sep.SquaredLoss(), feasible=sep.FixedValue(2.))
    assert changed.mismatch.space == changed.feasible.space == 'position'
    assert obs.to_records() == before
    for target in (obs, changed._observations, model._observations):
        np.testing.assert_array_equal(target.target, [.25, .25])
        np.testing.assert_array_equal(target.confidence, [0., .125])
        np.testing.assert_array_equal(target.shifts, [[-2, 0, 0], [-1, 0, 0]])
        assert target.to_records() == before


def test_nested_local_selection_and_return_to_full_candidates():
    ids = [2**70, 31]
    first = (ids[0], ids[1], .25, (-2, 0, 0))
    reverse = (ids[1], ids[0], .75, (2, 0, 0))
    other = (ids[0], ids[1], .25, (-1, 0, 0))
    original = _observations(
        [first, first, reverse, other, first, other], ids=ids, index_mode='id',
    )
    obs = original.subset([False, True, True, True, True, True])
    assert len(set(_row_ids(obs))) == 5
    full = sep.FitModel(
        feasible=sep.Interval(
            [1., 2., 3., 4., 5.], [6., 7., 8., 9., 10.],
            space=['p', 'f', 'p', 'f', 'p'],
            applicable=[False, True, True, True, False],
        ),
        penalties=[
            sep.SoftIntervalPenalty([2., 3., 4., 5., 6.], 7., [0., 2., 1., 4., 5.]),
            sep.SoftIntervalPenalty(-5., [-4., -3., -2., -1., 0.], 20., space='p'),
            sep.ExponentialBoundaryPenalty([1., 2., 3., 4., 5.], 6., space='p'),
            sep.ReciprocalBoundaryPenalty(
                0., [6., 7., 8., 9., 10.], .25, [2., 0., 4., 5., 6.], .125,
            ),
        ],
        regularization=sep.L2Regularization([1., 0.], [101., 202.]),
    ).bind(obs)
    sub, local = full._select([True, True, True, True, False])
    nested, two = local._select([False, True, False, True])
    assert tuple(sub.input_index) == (1, 2, 3, 4)
    assert tuple(nested.input_index) == (2, 4)
    assert _row_ids(nested) == (_row_ids(obs)[1], _row_ids(obs)[3])
    records = nested.to_records(use_ids=True)
    assert [r['site_i'] for r in records] == ids[::-1]
    assert [r['shift'] for r in records] == [(2, 0, 0), (-2, 0, 0)]
    np.testing.assert_array_equal(two.feasible.lower, [2., 4.])
    np.testing.assert_array_equal(two.feasible.upper, [7., 9.])
    np.testing.assert_array_equal(two.feasible.space, ['fraction', 'fraction'])
    np.testing.assert_array_equal(two.feasible.applicable, [True, True])
    np.testing.assert_array_equal(two.penalties[0].lower, [3., 5.])
    np.testing.assert_array_equal(two.penalties[0].strength, [2., 4.])
    np.testing.assert_array_equal(two.penalties[1].upper, [-3., -1.])
    assert two.penalties[1].space == 'position'
    assert two.penalties[1].strength == 20.
    assert two.penalties[2].lower.tolist() == [2., 4.]
    assert two.penalties[3].strength.tolist() == [0., 5.]
    empty, none = two._select([False, False])
    assert empty.n_constraints == 0
    assert none.feasible.space.shape == none.penalties[1].upper.shape == (0,)
    assert none.penalties[2].lower.size == none.penalties[3].upper.size == 0
    restored, again = full._select([True, False, True, True, False])
    assert tuple(restored.input_index) == (1, 3, 4)
    np.testing.assert_array_equal(again.feasible.lower, [1., 3., 4.])
    np.testing.assert_array_equal(again.feasible.applicable, [False, True, True])
    np.testing.assert_array_equal(again.penalties[0].strength, [0., 1., 4.])
    assert again.penalties[2].lower.tolist() == [1., 3., 4.]
    assert again.penalties[3].upper.tolist() == [6., 8., 9.]
    assert again.penalties[3].strength.tolist() == [2., 4., 5.]
    for model in (full, local, two, none, again):
        np.testing.assert_array_equal(model.regularization.strength, [1., 0.])
        np.testing.assert_array_equal(model.regularization.reference, [101., 202.])
    for bad in ([True], [False] * 5, [0, 1], [[True, False]]):
        with pytest.raises(ValueError, match='mask'):
            two._select(bad)


@pytest.mark.parametrize('clone', [copy.copy, copy.deepcopy, replace, _pickle])
def test_bound_snapshot_reconstruction_and_wrong_sources(clone):
    obs = _observations()
    values = np.array([3., 5.])
    enabled = np.array([True, False])
    units = ['f', 'p']
    refs = np.array([-100., 400.])
    reg = sep.L2Regularization(.5, refs)
    penalties = [
        sep.SoftIntervalPenalty(-values, values, values),
        sep.ExponentialBoundaryPenalty(-values, values, .5, values, .25),
        sep.ReciprocalBoundaryPenalty(-values, values, .5, values, .25, space='p'),
    ]
    spec = sep.FitModel(
        feasible=sep.FixedValue(values, applicable=enabled, space=units),
        penalties=penalties, regularization=reg,
    )
    values[:] = refs[:] = -5.
    with pytest.raises(ValueError):
        reg.reference.setflags(write=True)
    enabled[:] = False
    units.reverse()
    penalties.clear()
    bound = spec.bind(obs)
    restored = clone(bound)
    assert restored.bind(restored._observations) is restored
    supplied = replace(clone(obs), warnings=('local warning',))
    associated = restored.bind(supplied)
    rows, _ = associated._select([True, False])
    assert rows.warnings == supplied.warnings
    _, selected = restored._select([False, True])
    assert selected.feasible.value.tolist() == [5.]
    assert selected.feasible.applicable.tolist() == [False]
    assert selected.feasible.space.tolist() == ['position']
    for penalty in selected.penalties:
        assert penalty.upper.tolist() == penalty.strength.tolist() == [5.]
    for model in (bound, restored):
        np.testing.assert_array_equal(model.feasible.value, [3., 5.])
        np.testing.assert_array_equal(model.regularization.reference, [-100., 400.])
        for penalty in model.penalties:
            np.testing.assert_array_equal(penalty.lower, [-3., -5.])
            np.testing.assert_array_equal(penalty.upper, [3., 5.])
            np.testing.assert_array_equal(penalty.strength, [3., 5.])
        for term in (model.regularization, model.feasible, *model.penalties):
            for field in fields(term):
                array = getattr(term, field.name)
                if isinstance(array, np.ndarray):
                    with pytest.raises(ValueError):
                        array.setflags(write=True)
        for wrong in (
            _observations(ROWS[::-1]),
            _observations(confidence=[0., 1.]),
            replace(obs, input_index=obs.input_index[::-1]),
            sep.resolve_separator_observations(
                POINTS + [0., .25, 0.], ROWS, domain=BOX,
            ),
            sep.SeparatorObservations(**{f.name: getattr(obs, f.name)
                                         for f in fields(obs)}),
        ):
            with pytest.raises(ValueError, match='origin'):
                model.bind(wrong)
        with pytest.raises(ValueError, match='shape'):
            replace(model, feasible=sep.FixedValue([1.]))
        with pytest.raises(ValueError, match='reference'):
            replace(model, regularization=sep.L2Regularization(1., [3.]))


@pytest.mark.parametrize('value', [
    True, '2', 1j, np.nan, np.inf, -np.inf, np.array(2.), [[1.]],
    [False, 1.], [0., 1j], [0., '1.'], [np.nan, 1.], [np.inf, 1.], [0., None],
    [0., np.ma.masked], np.ma.array([0., 1.], mask=[False, True]),
    np.array([0, 1], dtype='timedelta64[ns]'),
])
def test_finite_real_parameters_even_on_omitted_rows(value):
    for cls in BOUNDARIES:
        for name in ('lower', 'upper', 'strength'):
            with pytest.raises(ValueError, match=name):
                cls(**(dict(lower=-2., upper=3., strength=0.) | {name: value}))
    for call in (
        lambda: sep.FixedValue(value, applicable=False),
        lambda: sep.Interval(value, 3., applicable=False),
        lambda: sep.Interval(-2., value, applicable=False),
        lambda: sep.SoftIntervalPenalty(value, 3., 0.),
        lambda: sep.SoftIntervalPenalty(-2., value, 0.),
        lambda: sep.SoftIntervalPenalty(-2., 3., value),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize('bad', [1, 'true', None, [True, 1], [True, None],
                                 np.array(True), [0, 1], [[True], [False]]])
def test_applicable_always_boolean(bad):
    with pytest.raises(ValueError, match='applicable'):
        sep.Interval(.25, .25, applicable=bad)
    with pytest.raises(ValueError, match='applicable'):
        sep.FixedValue(.25, applicable=bad)


def test_validate_width_and_strength_before_omission():
    for call in (
        lambda: sep.Interval(.25, .125, applicable=False),
        lambda: sep.Interval([.25, .25], [.25, .125], applicable=[True, False]),
        lambda: sep.SoftIntervalPenalty([.25, .25], [.5, .25], [1., 0.]),
        lambda: sep.SoftIntervalPenalty(.25, .125, 0.),
        lambda: sep.SoftIntervalPenalty(.25, .5, [-.1, 1.]),
        lambda: sep.SoftIntervalPenalty(.25, .5, 0., space=['f']),
        lambda: sep.SquaredLoss(space=['p']),
        lambda: sep.L2Regularization([1., -2.]),
        lambda: sep.FitModel(feasible=[sep.Interval(0., 1.)]),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize('m', [0, 1, 2])
@pytest.mark.parametrize('parameter', [
    'value', 'lower', 'upper', 'space', 'applicable', 'soft_lower',
    'soft_upper', 'strength',
])
def test_only_a_scalar_broadcasts(m, parameter):
    obs = _observations(ROWS[:m])
    value = {'space': 'p', 'applicable': True}.get(parameter, .25)

    def bind(arg):
        opts = {parameter.removeprefix('soft_'): arg}
        if parameter == 'value':
            model = sep.FitModel(feasible=sep.FixedValue(**opts))
        elif parameter.startswith('soft_') or parameter == 'strength':
            kwargs = dict(lower=0., upper=1., strength=0.)
            model = sep.FitModel(penalties=[sep.SoftIntervalPenalty(**(kwargs | opts))])
        else:
            model = sep.FitModel(feasible=sep.Interval(**(
                dict(lower=0., upper=1.) | opts
            )))
        return model.bind(obs)

    bind(value)
    bind([value] * m)
    with pytest.raises(ValueError, match='shape'):
        bind([value] * (2 if m == 1 else 1))


@pytest.mark.parametrize('spec, vectors', [
    (sep.FitModel(sep.SquaredLoss(space='p')), False),
    (sep.FitModel(feasible=sep.FixedValue(.25, space='p')), False),
    (sep.FitModel(feasible=sep.Interval(.1, .2, applicable=False)), False),
    (sep.FitModel(penalties=[sep.SoftIntervalPenalty(0., 1., 0., space='p')]), False),
    (sep.FitModel(feasible=sep.FixedValue([.25, .25])), True),
    (sep.FitModel(feasible=sep.Interval(0., [.5, .5])), True),
    (sep.FitModel(feasible=sep.Interval(0., 1., space=['f', 'f'])), True),
    (sep.FitModel(feasible=sep.FixedValue(.5, applicable=[True, True])), True),
    (sep.FitModel(penalties=[sep.SoftIntervalPenalty(0., 1., [0., 0.])]), True),
    (sep.FitModel(penalties=[sep.SoftIntervalPenalty([0., 0.], 1., 1.)]), True),
    (sep.FitModel(penalties=[sep.SoftIntervalPenalty(0., [1., 1.], 1.)]), True),
    (sep.FitModel(penalties=[sep.ExponentialBoundaryPenalty(lower=[0., .1])]), True),
    (sep.FitModel(penalties=[sep.ReciprocalBoundaryPenalty(strength=[0., 0.])]), True),
])
def test_solve_and_explicit_vector_binding(spec, vectors, monkeypatch):
    from pyvoro2.inverse.separator import active

    obs = _observations()
    scalar = sep.build_power_fit_problem(obs)
    bound = spec.bind(obs)
    p = sep.build_power_fit_problem(obs, model=bound)
    trial = sep.build_power_fit_result(p, [0., 0.], status='trial', converged=False)
    assert trial.to_report(obs)['model']['measurement'] == 'fraction'
    for model in ((bound,) if vectors else (spec, bound)):
        fit = sep.fit_weights_from_separators(POINTS, obs, model=model, solver='admm')
        assert fit.to_report(obs)['model'] == trial.to_report(obs)['model']
        result = sep.solve_self_consistent_power_weights(
            POINTS, obs, model=model, domain=BOX, fit_solver='admm',
            active0=[False, False], options=sep.ActiveSetOptions(max_iter=1),
        )
        assert result.to_report()['model'] == trial.to_report(obs)['model']
    if not vectors:
        return

    def unexpected(*args, **kwargs):
        pytest.fail('unbound vectors reached numerical work')

    monkeypatch.setattr(solver, 'resolve_separator_observations', unexpected)
    monkeypatch.setattr(solver, '_fit_power_weights_resolved', unexpected)
    monkeypatch.setattr(active, 'resolve_separator_observations', unexpected)
    monkeypatch.setattr(active, '_assemble_power_fit_problem', unexpected)
    monkeypatch.setattr(problem, '_measurement_geometry', unexpected)
    with pytest.raises(ValueError, match='bind'):
        sep.build_power_fit_problem(obs, model=spec)
    with pytest.raises(ValueError, match='bind'):
        replace(scalar, model=spec)
    for rows in (obs, ROWS):
        with pytest.raises(ValueError, match='bind'):
            sep.fit_weights_from_separators(
                POINTS, rows, model=spec, domain=BOX, solver='admm',
            )
        with pytest.raises(ValueError, match='bind'):
            sep.solve_self_consistent_power_weights(
                POINTS, rows, model=spec, domain=BOX, fit_solver='admm',
                active0=[False, False],
            )


@pytest.mark.parametrize('loss, penalties', [
    (sep.SquaredLoss(), ()),
    (sep.HuberLoss(.25), (sep.SoftIntervalPenalty(.1, .8, .25),)),
    (sep.HuberLoss(.25), (sep.ExponentialBoundaryPenalty(),
                          sep.ReciprocalBoundaryPenalty())),
    (sep.SquaredLoss(), (sep.ExponentialBoundaryPenalty(),)),
    (sep.SquaredLoss(), (sep.ReciprocalBoundaryPenalty(),)),
])
def test_scalar_calls_with_site_reference_do_not_require_binding(loss, penalties):
    obs = _observations()
    spec = sep.FitModel(
        loss, sep.Interval(.1, .9), penalties, sep.L2Regularization(1., [1., 2.]),
    )
    bound = spec.bind(obs)
    implicit = sep.build_power_fit_problem(obs, model=spec)
    explicit = sep.build_power_fit_problem(obs, model=bound)
    assert implicit.model is spec and explicit.model is bound
    assert explicit.model.feasible.space == 'fraction'
    other = _observations(ROWS[:1], measurement='p')
    sep.build_power_fit_problem(other, model=implicit.model)
    with pytest.raises(ValueError):
        sep.build_power_fit_problem(other, model=explicit.model)
    for model in (spec, _pickle(bound)):
        fit = sep.fit_weights_from_separators(
            POINTS, obs, model=model, solver='admm',
        )
        assert fit.status == 'optimal'
        trial = sep.build_power_fit_result(
            explicit, fit.weights, canonicalize_gauge=False,
        )
        assert trial.objective == fit.objective
        assert trial.to_records(obs) == fit.to_records(obs)
        if model is spec:
            expected = sep.build_fit_report(fit, obs)
        else:
            assert sep.build_fit_report(fit, obs) == expected
    for model in (bound, replace(bound)):
        with pytest.raises(ValueError, match='origin'):
            sep.fit_weights_from_separators(
                POINTS, _observations(ROWS[::-1]), model=model, solver='admm',
            )


def test_row_parameters_do_not_extend_huber():
    obs = _observations()
    for model in (
        sep.FitModel(sep.HuberLoss(), sep.FixedValue([0., 1.])),
        sep.FitModel(sep.HuberLoss(), sep.Interval(0., 1., applicable=False)),
        sep.FitModel(sep.HuberLoss(), sep.Interval(0., 1., applicable=[True]*2)),
        sep.FitModel(sep.HuberLoss(), sep.FixedValue(.25, space='p')),
    ):
        with pytest.raises(ValueError, match='scalar'):
            model.bind(obs)


@pytest.mark.parametrize('cls', BOUNDARIES)
@pytest.mark.parametrize('m', [0, 1, 2])
def test_boundary_fields_broadcast_independently_only_from_scalars(cls, m):
    obs = _observations(ROWS[:m])
    fields = dict(lower=0., upper=1., strength=0.)
    for flags in product((False, True), repeat=3):
        args = {k: [v]*m if flag else v for (k, v), flag in zip(fields.items(), flags)}
        spec = sep.FitModel(penalties=(cls(**args),))
        if any(flags):
            with pytest.raises(ValueError, match='bind'):
                sep.build_power_fit_problem(obs, model=spec)
            with pytest.raises(ValueError, match='scalar'):
                replace(spec, mismatch=sep.HuberLoss()).bind(obs)
        term, = spec.bind(obs).penalties
        assert term.space == 'fraction'
        for name, value in args.items():
            saved = getattr(term, name)
            if isinstance(value, list):
                assert saved.shape == (m,) and saved.tolist() == value
            else:
                assert type(saved) is float and saved == value
    for name, value in fields.items():
        term = cls(**{name: [value] * (1 if m != 1 else 2)})
        with pytest.raises(ValueError, match='shape'):
            sep.FitModel(penalties=[term]).bind(obs)


@pytest.mark.parametrize('cls', BOUNDARIES)
def test_boundary_parameters_validate_before_binding_and_filtering(cls):
    for args in (
        dict(lower=[0., 0.], upper=[1.]), dict(upper=[1.], strength=[]),
        dict(lower=[0.], strength=[0., 0.]), dict(lower=[0., 1.], strength=0.),
        dict(lower=0., upper=0., strength=[]), dict(strength=[0., -1.]),
        dict(space=['p']), dict(margin=[.125]), dict(margin=np.array(.125)),
    ):
        with pytest.raises(ValueError):
            cls(**args)
    for shape in ([.01], np.array(.01), None, True, 0., -1.):
        with pytest.raises(ValueError):
            cls(0., 1., .125, [0.], shape)
    for space in ('p', 'position'):
        term = cls(strength=0., space=space)
        assert term.space == 'position'
        with pytest.raises(ValueError, match='scalar'):
            sep.FitModel(sep.HuberLoss(), penalties=[term]).bind(_observations())


@pytest.mark.parametrize('cls', BOUNDARIES)
@pytest.mark.parametrize('field, value', [
    ('lower', [.125]), ('upper', np.array([1., 1.])), ('strength', [0., 0.]),
    ('margin', [.125]), ('space', 'p'), ('space', None),
    ('lower', np.ma.array([0., .125], mask=[False, True])),
    ('upper', np.array([1., np.nan])), ('strength', np.array([0., True], object)),
])
def test_recovered_boundary_fields_checked_before_empty_selection(cls, field, value):
    obs = _observations()
    model = sep.FitModel(penalties=[cls(strength=0., space='p')]).bind(obs)
    # A recovered object can bypass the constructor. Even convertible inputs
    # like a raw list or alias cannot serve as stored values on a bound term.
    object.__setattr__(model.penalties[0], field, value)
    with pytest.raises(ValueError):
        model.bind(obs)
    with pytest.raises(ValueError):
        model._select([False, False])


@pytest.mark.parametrize('cls', BOUNDARIES)
def test_exact_boundary_width_even_for_disabled_rows(cls):
    lo, hi, margin = 1., 1. + 2.**-51, 2.**-52
    too_big = math.nextafter(margin, math.inf)
    assert lo + too_big == hi - too_big
    cls(lo, hi, margin, [], 2.**-54)
    cls([0., lo], hi, margin, [1., 0.], 2.**-54)
    with pytest.raises(ValueError, match='margin'):
        cls(lo, hi, too_big, [], 2.**-54)
    with pytest.raises(ValueError, match='margin'):
        cls([0., lo], [2., hi], too_big, [1., 0.], 2.**-54)
    maximum = float(np.finfo(float).max)
    cls([-maximum], maximum, maximum, 0., 1.)
    with pytest.raises(ValueError, match='margin'):
        cls(-maximum, [math.nextafter(maximum, 0.)], maximum, 0., 1.)


def test_same_source_residuals_at_fixed_weights_across_term_changes():
    from pyvoro2.inverse.separator._diagnostics import _Diagnostics

    obs = _observations(confidence=[0., .125])
    first = sep.FitModel().bind(obs)
    second = replace(
        first, mismatch=sep.SquaredLoss(space='p'),
        feasible=sep.Interval([.2, 1.05], [.3, 1.2], space=['f', 'p']),
        penalties=[sep.SoftIntervalPenalty(1.15, 1.25, [0., 4.], space='p')],
    )
    weights = np.array([-.5, 1.5])
    for model in (first, second):
        selected, _ = model._select([True, True])
        assert _row_ids(selected) == _row_ids(obs)
        assert selected.to_records() == obs.to_records()
        values = _Diagnostics(selected, weights).values
        np.testing.assert_array_equal(values['predicted'], [.25, .5 - 2. / 18])
        np.testing.assert_array_equal(values['residuals'], [0., .25 - 2. / 18])
    np.testing.assert_array_equal(second.penalties[0].strength, [0., 4.])


def test_empty_selection_and_empty_typed_inputs():
    obs = _observations([])
    spec = sep.FitModel(
        feasible=sep.FixedValue([], space=[], applicable=[]),
        penalties=[sep.SoftIntervalPenalty([], [], [])],
    )
    empty, selected = spec.bind(obs)._select([])
    assert empty.n_constraints == 0
    assert selected.feasible.value.shape == selected.penalties[0].strength.shape == (0,)
    built = sep.build_power_fit_problem(empty, model=selected)
    fit = sep.build_power_fit_result(built, [0., 0.])
    assert fit.objective.hard_worst_row is None
    assert fit.to_report(empty)['model']['feasible']['value'] == []
    for call in (
        lambda: sep.FixedValue(np.array([], dtype=bool)),
        lambda: sep.FixedValue(0., space=np.array([], dtype=int)),
        lambda: sep.FixedValue(0., applicable=np.array([], dtype=int)),
        lambda: sep.SoftIntervalPenalty(0., 0., []),
        lambda: sep.Interval(1., 0., applicable=[]),
    ):
        with pytest.raises(ValueError):
            call()


def test_source_and_order_are_rechecked_before_selection_or_reconstruction():
    obs = _observations()
    bound = sep.FitModel(feasible=sep.FixedValue([.2, .3])).bind(obs)
    # Even identity of the container cannot authorize stale row data.
    object.__setattr__(obs, 'input_index', np.array([3, 5]))
    for call in (
        lambda: bound.bind(obs),
        lambda: bound._select([False, True]),
        lambda: replace(bound),
        lambda: copy.copy(bound),
        lambda: _pickle(bound),
    ):
        with pytest.raises(ValueError, match='identity'):
            call()


def test_distinct_hard_and_soft_shapes_and_ordered_input():
    obs = _observations()
    with pytest.raises(ValueError, match='shape'):
        sep.Interval([.25], [.25, .5])
    with pytest.raises(ValueError, match='shape'):
        sep.SoftIntervalPenalty([0., .1], [1.], [0., 1.])
    with pytest.raises(ValueError, match='shape'):
        sep.FitModel(
            feasible=sep.Interval(0., 1., applicable=[True]),
            penalties=[sep.SoftIntervalPenalty(0., 1., [0., 1.])],
        ).bind(obs)
    with pytest.raises(ValueError, match='ordered'):
        sep.FitModel(penalties={sep.SoftIntervalPenalty(.1, .2, 1.)})
    with pytest.raises(ValueError, match='SeparatorObservations'):
        sep.FitModel().bind(ROWS)
    with pytest.raises(ValueError, match='bound'):
        sep.FitModel()._select([True, True])
