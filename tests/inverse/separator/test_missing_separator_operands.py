"""Missing rows, site values and operator operands must fail before use."""
import copy
from collections.abc import Sequence
from dataclasses import fields, replace
import pickle

import numpy as np
import pytest

from pyvoro2 import planar
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import realize


P = np.array([[.25, .5], [.75, .5]])
BOX = planar.Box(((0., 1.),) * 2)
ROWS = [(0, 1, .5)]
WIDE = [2**53 + 1, 2**80 + 3]


def observations():
    return sep.resolve_separator_observations(P, ROWS, domain=BOX)


def unbound():
    obs = observations()
    values = {f.name: getattr(obs, f.name) for f in fields(obs)}
    return sep.SeparatorObservations(**values)


def problem():
    return sep.build_power_fit_problem(
        observations(), model=sep.FitModel(feasible=sep.Interval(.25, .75)),
    )


def missing(value):
    array = np.ma.array(value, mask=False, copy=True)
    array.mask.flat[-1] = True
    return array


def complete(value):
    return np.asarray(value), np.ma.array(value), np.ma.array(value, mask=False)


class IndexedPoints:
    def __init__(self, first):
        self.first = first

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (self.first, P[1])[index]


class SequencePoints(IndexedPoints, Sequence):
    @property
    def __array_interface__(self):
        raise AttributeError('only row storage is available')


@pytest.mark.parametrize('rows', [IndexedPoints, SequencePoints])
@pytest.mark.parametrize('x', [.25, .375])
def test_indexed_points_cannot_hide_a_different_distance(rows, x):
    for row in complete([x, .5]):
        data = rows(row)
        obs = sep.resolve_separator_observations(data, ROWS, domain=BOX)
        assert obs.distance.tolist() == [.75-x]
    row.mask[0] = True
    with pytest.raises(ValueError, match='points.*masked'):
        sep.resolve_separator_observations(data, ROWS, domain=BOX)


@pytest.mark.parametrize('rows', [IndexedPoints, SequencePoints])
@pytest.mark.parametrize('x', [.25, .375])
@pytest.mark.parametrize('operation', [
    sep.fit_weights_from_separators, sep.solve_self_consistent_power_weights,
    sep.match_realized_pairs,
])
def test_missing_indexed_point_leaves_observations_unbound(operation, rows, x):
    obs = unbound()
    data = rows(np.ma.array([x, .5], mask=[True, False]))
    opts = {'weights': [0., 0.]} if operation is sep.match_realized_pairs else {}
    with pytest.raises(ValueError, match='points.*masked'):
        operation(data, constraints=obs, domain=BOX, **opts)
    fit = sep.fit_weights_from_separators(P + [0., .125], obs, domain=BOX)
    assert fit.is_optimal and fit.predicted.tolist() == [.5]


def test_complete_buffers_preserve_rows_and_exact_object_ids():
    ids = [2**53 + 7, 2**80 + 17]
    obs = sep.resolve_separator_observations(P, ROWS, domain=BOX, ids=ids)
    replay = sep.resolve_separator_observations(
        P.data, ROWS, domain=BOX, ids=obs.ids.data,
    )
    expected = obs.to_records(use_ids=True)
    assert replay.to_records(use_ids=True) == expected
    assert replace(obs, shifts=obs.shifts.data).to_records(use_ids=True) == expected
    pair = sep.UnaccountedRealizedPair(0, 1, ((0, 0),))
    record = pair.to_record(ids=obs.ids.data)
    assert record == pair.to_record(ids=obs.ids)
    assert [record['site_i'], record['site_j']] == ids

    bad = obs.ids.copy()
    bad[1] = missing(ids[1])
    with pytest.raises(ValueError, match='ids.*masked'):
        pair.to_record(ids=bad.data)
    with pytest.raises(ValueError, match='ids.*masked'):
        sep.resolve_separator_observations(P, ROWS, domain=BOX, ids=bad.data)


def test_row_unit_vector_is_consumed_only_once():
    class Spaces(Sequence):
        def __len__(self):
            return 2

        def __getitem__(self, k):
            assert k not in seen
            seen.add(k)
            return ['fraction', 'position'][k]

    seen = set()
    term = sep.FixedValue([.5, .25], space=Spaces())
    assert term.space.tolist() == ['fraction', 'position']


@pytest.mark.parametrize('operation,field', [
    (fn, name)
    for fn, names in [
        (sep.fit_weights_from_separators, ('points', 'ids', 'confidence')),
        (sep.solve_self_consistent_power_weights,
         ('points', 'ids', 'confidence', 'active0', 'contact_tol')),
        (sep.match_realized_pairs, ('points', 'weights', 'radii', 'contact_tol')),
    ]
    for name in names
])
@pytest.mark.parametrize('choice', [0, 1])
def test_rejection_precedes_first_source_binding(operation, field, choice, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('a missing operand reached Forward')

    obs = unbound()
    points = P + [0., choice / 16]
    args = dict(points=points, constraints=obs, domain=BOX)
    if operation is sep.match_realized_pairs and field != 'radii':
        args['weights'] = [0., 0.]
    data = dict(points=points, weights=[0., choice / 8], radii=[0., choice / 8],
                ids=[11, 22+choice], confidence=[float(choice)],
                contact_tol=choice / 32, active0=[bool(choice)])
    bad = missing(data[field])
    args[field] = bad
    monkeypatch.setattr(realize, 'compute2d', forbidden)
    with pytest.raises(ValueError, match=field):
        operation(**args)
    assert bad.mask.flat[-1]
    np.testing.assert_array_equal(bad.data, data[field])
    fit = sep.fit_weights_from_separators(P + [0., .125], obs, domain=BOX)
    assert fit.is_optimal and fit.predicted.tolist() == [.5]


@pytest.mark.parametrize('operation', [
    sep.resolve_separator_observations, sep.fit_weights_from_separators,
    sep.solve_self_consistent_power_weights,
])
@pytest.mark.parametrize('x', [.25, .375])
def test_raw_separator_inputs_and_ignored_complete_ids(operation, x):
    points = [[x, .5], [.75, .5]]
    args = dict(points=points, constraints=ROWS, domain=BOX, ids=WIDE)
    for name in ('points', 'ids'):
        with pytest.raises(ValueError, match=name + '.*masked'):
            operation(**{**args, name: missing(args[name])})
    with pytest.raises(ValueError, match='shift'):
        operation(points, [(0, 1, .5, (0, np.ma.masked))], domain=BOX)
    with pytest.raises(ValueError, match='value'):
        operation(points, [(0, 1, np.ma.masked)], domain=BOX)
    for ids, data in zip(complete(WIDE), complete(points)):
        obs = sep.resolve_separator_observations(
            data, [(*WIDE, .5)], domain=BOX, ids=ids, index_mode='id',
        )
        assert obs.ids.tolist() == WIDE
        assert obs.distance.tolist() == [.75-x]
        if operation is not sep.resolve_separator_observations:
            result = operation(data, obs, domain=BOX, ids=np.ma.array([-3]))
            fit = getattr(result, 'fit', result)
            assert fit.predicted.tolist() == [.5]


@pytest.mark.parametrize('shift', [0, 1])
def test_matching_backing_values_do_not_authenticate_observations(shift):
    cell = planar.RectangularCell(BOX.bounds)
    obs = sep.resolve_separator_observations(
        P, [(0, 1, .25, (shift, 0))], ids=WIDE, domain=cell, confidence=[0.],
    )
    obs = replace(obs, input_index=np.array([2**53+1]))
    for field in fields(obs):
        value = getattr(obs, field.name)
        if not isinstance(value, np.ndarray):
            continue
        with pytest.raises(ValueError, match=field.name + '.*masked'):
            replace(obs, **{field.name: missing(value)})
        for data in complete(value):
            new = replace(obs, **{field.name: data})
            assert new.to_records(use_ids=True) == obs.to_records(use_ids=True)
            assert not getattr(new, field.name).flags.writeable

    # A missing entry cannot disappear during a later selection or identity check.
    object.__setattr__(obs, 'target', missing(obs.target))
    for fn in (lambda: obs.subset([False]), lambda: copy.copy(obs),
               lambda: sep.FitModel().bind(obs), lambda: obs.to_records()):
        with pytest.raises(ValueError, match='target.*masked'):
            fn()


@pytest.mark.parametrize('w', [0., .0625])
def test_candidates_and_external_result_share_the_weight_guard(w):
    p = problem()
    operations = (
        p.predict, p.predict_difference, p.predict_fraction, p.predict_position,
        p.predict_measurement, p.edge_diagnostics, p.objective_breakdown,
        p.evaluate_objective, p.canonicalize_gauge,
        lambda weights: sep.build_power_fit_result(p, weights),
    )
    for operation in operations:
        with pytest.raises(ValueError, match='weights.*masked'):
            operation(missing([0., w]))
    for weights in complete([0., w]):
        target = .5 - 2*w
        assert p.predict_measurement(weights).tolist() == [target]
        assert p.evaluate_objective(weights) == 2*w*w
        fit = sep.build_power_fit_result(p, weights)
        assert fit.predicted.tolist() == [target]
        np.testing.assert_array_equal(weights, [0., w])


@pytest.mark.parametrize('c', [.25, .75])
@pytest.mark.parametrize('backend', ['dense', 'sparse'])
def test_standalone_graph_detaches_complete_masks_before_products(c, backend):
    if backend == 'sparse':
        pytest.importorskip('scipy.sparse')
    p = problem()
    op = p.quadratic_operator
    g = op.observation_graph
    assert g.rho is p.edge_weight and g.alpha is p.alpha
    with pytest.raises(ValueError, match='rho.*masked'):
        replace(g, rho=missing([c]), _confidence=None)
    for rho in complete([c]):
        graph = replace(g, rho=rho, _confidence=None)
        standalone = replace(op, observation_graph=graph)
        if isinstance(rho, np.ma.MaskedArray):
            rho.mask = True
        matrix = getattr(standalone, 'observation_laplacian_' + backend)()
        for v in complete([1., 0.]):
            np.testing.assert_array_equal(matrix @ v, [c, -c])
            for apply in (standalone.observation_laplacian_matvec,
                          standalone.regularized_normal_matvec):
                np.testing.assert_array_equal(apply(v), [c, -c])
                with pytest.raises(ValueError, match='vector.*masked'):
                    apply(missing(v))


@pytest.mark.parametrize('kind', ['problem', 'bounds', 'graph', 'operator'])
def test_direct_replacement_and_field_state_cannot_lose_masks(kind):
    p = problem()
    op = p.quadratic_operator
    owner = dict(problem=p, bounds=p.bounds, graph=op.observation_graph,
                 operator=op)[kind]
    values = [getattr(owner, f.name) for f in fields(owner)]
    for index, field in enumerate(fields(owner)):
        if not isinstance(values[index], np.ndarray):
            continue
        bad = missing(values[index])
        with pytest.raises(ValueError, match=field.name + '.*masked'):
            replace(owner, **{field.name: bad})
        state = values.copy()
        state[index] = bad
        with pytest.raises(ValueError, match=field.name + '.*masked'):
            object.__new__(type(owner)).__setstate__(state)

    for restored in (copy.copy(owner), copy.deepcopy(owner),
                     pickle.loads(pickle.dumps(owner))):
        for field in fields(owner):
            if isinstance(getattr(owner, field.name), np.ndarray):
                np.testing.assert_array_equal(getattr(restored, field.name),
                                              getattr(owner, field.name))
    if kind == 'graph':
        legacy = object.__new__(type(owner))
        legacy.__setstate__(values[:-1])
        np.testing.assert_array_equal(legacy.incidence_dense(), [[1.], [-1.]])


def test_restoration_does_not_apply_source_finiteness_to_derived_overflow():
    points = [(0., 0.), (2.**-530, 0.)]
    p = sep.build_power_fit_problem(sep.resolve_separator_observations(points, ROWS))
    for restored in (copy.copy(p), copy.deepcopy(p), pickle.loads(pickle.dumps(p))):
        assert np.isposinf(restored.alpha[0])
        graph = restored.observation_graph
        assert graph.alpha is restored.alpha


def test_recovery_checks_before_comparing_and_restoring_hard_rows():
    p = problem()
    object.__setattr__(p, 'alpha', missing(p.alpha))
    with pytest.raises(ValueError, match='alpha.*masked'):
        sep.build_power_fit_result(p, [0., 0.])

    p = problem()
    object.__setattr__(p.bounds, 'measurement_lower', missing([.25]))
    with pytest.raises(ValueError, match='measurement_lower.*masked'):
        copy.copy(p)

    obs = observations()
    state = obs.__getstate__()
    for name in ('i', 'shifts', 'input_index', 'target_position', 'explicit_shift'):
        values = state.copy()
        idx = next(i for i, f in enumerate(fields(obs)) if f.name == name)
        values[idx] = missing(values[idx])
        with pytest.raises(ValueError, match=name + '.*masked'):
            object.__new__(type(obs)).__setstate__(values)
    legacy = object.__new__(type(obs))
    legacy.__setstate__(state[:-1])
    assert legacy.to_records() == obs.to_records()


@pytest.mark.parametrize('name', ['reference', 'applicable', 'value'])
def test_model_recovery_checks_operands_before_row_selection(name):
    model = sep.FitModel(
        feasible=sep.FixedValue([.5], applicable=[False]),
        regularization=sep.L2Regularization(0., [0., .125]),
    ).bind(observations())
    part = model.regularization if name == 'reference' else model.feasible
    object.__setattr__(part, name, missing(getattr(part, name)))
    with pytest.raises(ValueError, match=name + '.*masked'):
        model._select([False])


def test_recovered_options_are_checked_before_the_first_active_fit():
    for field in fields(sep.ActiveSetOptions):
        obs = unbound()
        options = sep.ActiveSetOptions(max_iter=1)
        object.__setattr__(options, field.name, missing(getattr(options, field.name)))
        with pytest.raises(ValueError, match=field.name):
            sep.solve_self_consistent_power_weights(P, obs, domain=BOX, options=options)
        translated = sep.fit_weights_from_separators(P + [0., .125], obs, domain=BOX)
        assert translated.is_optimal


@pytest.mark.parametrize('which,field', [
    ('problem', 'regularization_strength'),
    ('problem', 'offset_identifying_constraint_mask'),
    ('bounds', 'measurement_lower'), ('bounds', 'difference_upper'),
    ('feasible', 'upper'), ('feasible', 'applicable'),
])
def test_recovered_problem_operands_are_checked_before_use(which, field):
    p = problem()
    owner = dict(problem=p, bounds=p.bounds, feasible=p.model.feasible)[which]
    object.__setattr__(owner, field, missing(getattr(owner, field)))
    for operation in (lambda: p.objective_breakdown([0., 0.]),
                      lambda: sep.build_power_fit_result(p, [0., 0.]),
                      lambda: p.quadratic_operator):
        with pytest.raises(ValueError, match=field):
            operation()
    if which == 'problem':
        with pytest.raises(ValueError, match=field):
            p.canonicalize_gauge([0., 0.])
        with pytest.raises(ValueError, match=field):
            _ = p.suggested_anchor_indices


@pytest.mark.parametrize('field', ['site_i', 'site_j', 'rho', 'alpha', '_confidence'])
def test_operator_cannot_recover_a_graph_with_a_live_missing_column(field):
    op = problem().quadratic_operator
    graph = op.observation_graph
    object.__setattr__(graph, field, missing(getattr(graph, field)))
    for operation in (
        lambda: replace(op, observation_graph=graph),
        lambda: copy.copy(op),
        op.observation_laplacian_dense,
        lambda: op.observation_laplacian_matvec([1., 0.]),
    ):
        with pytest.raises(ValueError, match=field):
            operation()


@pytest.mark.parametrize('field', ['target_fraction', 'confidence'])
def test_problem_accessors_do_not_return_missing_storage(field):
    p = problem()
    value = getattr(p.constraints, field)
    object.__setattr__(p.constraints, field, missing(value))
    with pytest.raises(ValueError, match=field):
        _ = p.confidence if field == 'confidence' else p.measurement_target


@pytest.mark.parametrize('name', ['n_points', 'measurement', 'confidence', 'distance'])
def test_recovered_observation_owner_cannot_supply_a_missing_witness(name):
    obs = observations()
    fit = sep.fit_weights_from_separators(P, obs, domain=BOX)
    realized = sep.match_realized_pairs(
        P, constraints=obs, domain=BOX, weights=fit.weights,
    )
    object.__setattr__(obs, name, missing(getattr(obs, name)))
    for result in (fit, realized):
        with pytest.raises(ValueError, match=name):
            copy.copy(result)
        with pytest.raises(ValueError, match=name):
            replace(result)


@pytest.mark.parametrize('name', ['bounds', 'periodic'])
def test_domain_recovery_rejection_leaves_the_observations_unbound(name):
    for operation in (
        sep.fit_weights_from_separators,
        sep.solve_self_consistent_power_weights,
        sep.match_realized_pairs,
    ):
        obs = unbound()
        domain = planar.RectangularCell(BOX.bounds, periodic=(False, False))
        object.__setattr__(domain, name, missing(getattr(domain, name)))
        options = {}
        if operation is sep.match_realized_pairs:
            options['weights'] = [0., 0.]
        with pytest.raises(ValueError, match=name):
            operation(P, constraints=obs, domain=domain, **options)
        translated = sep.fit_weights_from_separators(P + [0., .125], obs, domain=BOX)
        assert translated.is_optimal


@pytest.mark.parametrize('name', [
    'constraints', 'bounds', 'connectivity', 'hard_conflict',
])
def test_missing_problem_records_are_not_structural_absence(name):
    p = problem()
    assert p.hard_conflict is None
    with pytest.raises(ValueError, match=name):
        replace(p, **{name: np.ma.masked})
    state = p.__getstate__()
    index = next(k for k, f in enumerate(fields(p)) if f.name == name)
    state[index] = np.ma.masked
    with pytest.raises(ValueError, match=name):
        object.__new__(type(p)).__setstate__(state)
