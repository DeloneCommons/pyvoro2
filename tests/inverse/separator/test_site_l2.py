"""Site regularization through the public problem and operator views (#242)."""

import copy
from dataclasses import fields, replace
from fractions import Fraction as F
import math
import pickle
import sys
from typing import get_type_hints
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import _objective, operators
from pyvoro2.inverse.separator.model import _model_parameters


M = sys.float_info.max
U = float.fromhex('0x1p-1074')
PAIR = [(0., 0.), (1., 0.)]
ROW = [(0, 1, .5)]


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['ordinary', 'strict'])
def policy(request):
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        before = np.geterr()
        yield
        assert np.geterr() == before


def _problem(strength, reference=None, *, points=PAIR, rows=ROW, confidence=(4.,),
             loss=None, **terms):
    obs = sep.resolve_separator_observations(
        points, rows, confidence=confidence, allow_empty=True,
    )
    model = sep.FitModel(
        mismatch=sep.SquaredLoss(space=loss),
        regularization=sep.L2Regularization(strength, reference),
        **terms,
    )
    return sep.build_power_fit_problem(obs, model=model)


def _matrix(op, backend):
    if backend == 'dense':
        return op.regularized_normal_matrix_dense()
    pytest.importorskip('scipy.sparse')
    return op.regularized_normal_matrix_sparse().toarray()


def test_disabled_sites_never_reach_scaled_differences(monkeypatch):
    problem = _problem([0., 1.], [-M, 2.], rows=[], confidence=[])
    square = _objective._scaled_square_difference_value
    calls = []

    def record(left, right, *factors):
        calls.append((left.tolist(), right.tolist()))
        return square(left, right, *factors)

    monkeypatch.setattr(_objective, '_scaled_square_difference_value', record)
    assert problem.evaluate_objective([M, 1.]) == .5
    assert calls == [([1.], [2.])]


@pytest.mark.parametrize('x', [1., 2., M])
def test_tiny_strength_range(x):
    p = _problem([U, 0.], rows=[], confidence=[])
    exact = F(U) * F(x)**2 / 2
    assert exact > 0
    assert p.evaluate_objective([x, M]) == float(exact)
    assert math.isinf(_problem([1., 0.], rows=[], confidence=[]).evaluate_objective(
        [M, 0.],
    ))


@pytest.mark.parametrize('backend', ['dense', 'sparse'])
@pytest.mark.parametrize('reverse, anchor', [(False, 0), (True, 0), (False, 1)])
@pytest.mark.parametrize('isolate', [False, True])
def test_invisible_anchor(backend, reverse, anchor, isolate):
    points = PAIR + ([(2., 0.)] if isolate else [])
    strength = [0.] * len(points)
    strength[anchor] = 1e-17
    ref = [2., 3., 4.][:len(points)]
    rows = [(1, 0, .5)] if reverse else ROW
    p = _problem(strength, ref, points=points, rows=rows)
    op = p.quadratic_operator
    matrix = _matrix(op, backend)
    ones = np.ones(len(points))
    np.testing.assert_array_equal(matrix @ ones, np.zeros(len(points)))
    np.testing.assert_array_equal(op.regularized_normal_matvec(ones), strength)
    np.testing.assert_array_equal(op.regularized_normal_rhs, [
        float(F(a) * F(r)) for a, r in zip(strength, ref)
    ])
    assert (op.observation_nullity, op.regularized_normal_nullity) == (
        1 + isolate, int(isolate),
    )
    assert op.regularization_removes_observation_nullspace is not isolate
    assert p.suggested_anchor_indices == ((2,) if isolate else ())
    assert p.connectivity.offsets_identified_in_objective is not isolate


@pytest.mark.parametrize('backend', ['dense', 'sparse'])
def test_sum_diagonal_before_rounding(backend):
    p = _problem([U, 0.], rows=ROW * 3, confidence=[2*U] * 3)
    op = p.quadratic_operator
    a = 3 * F(2*U) / 4
    matrix = _matrix(op, backend)
    assert a + F(U) == 5 * F(U) / 2
    assert matrix[0, 0] == float(a + F(U)) == 2*U
    assert float(a) + U == 3*U
    np.testing.assert_array_equal(matrix @ [4., 0.], [8*U, -8*U])
    np.testing.assert_array_equal(op.regularized_normal_matvec([4., 0.]), [
        float(4 * (a + F(U))), float(-4 * a),
    ])


@pytest.mark.parametrize('backend', ['dense', 'sparse'])
def test_complete_signed_sum_repairs_overflow(backend, monkeypatch):
    points = [(0., 0.), (.5, 0.), (-.5, 0.), (0., .5), (0., -.5)]
    op = _problem(
        [M, 0., 0., 0., 0.], points=points, rows=[(0, j, .5) for j in range(1, 5)],
        confidence=[M/4] * 4,
    ).quadratic_operator
    error = r'A entry \(0, 0\).*regularized_normal_matvec'
    with pytest.raises(FloatingPointError, match=error):
        _matrix(op, backend)
    monkeypatch.setattr(operators, '_matrix_entries', lambda *args: pytest.fail())
    v = [.25] + [9/16] * 4
    edge = F(M/4) * 2**2 * (F(v[0]) - F(v[1]))
    assert 4*edge + F(M)*F(v[0]) == -F(M)
    assert op.observation_laplacian_matvec(v)[0] == -math.inf
    np.testing.assert_array_equal(
        op.regularized_normal_matvec(v), [-M] + [float(-edge)] * 4,
    )


@pytest.mark.parametrize('reverse', [False, True])
def test_loss_rhs_and_product_follow_exact_site_ids(reverse):
    ids = [2**53 + 1, 2**80 + 3]
    order = [1, 0] if reverse else [0, 1]
    obs = sep.resolve_separator_observations(
        np.array([(0., 0.), (2., 0.)])[order], [(*ids, .25)],
        ids=[ids[i] for i in order], index_mode='id', confidence=[4.],
    )
    reg = sep.L2Regularization(np.array([0., 3.])[order], np.array([7., -2.])[order])
    model = sep.FitModel(mismatch=sep.SquaredLoss(space='position'), regularization=reg)
    p = sep.build_power_fit_problem(obs, model=model)
    op = p.quadratic_operator
    w = np.array([2., 1.])[order]
    np.testing.assert_array_equal(op.observation_rhs[order], [-.5, .5])
    np.testing.assert_array_equal(op.regularized_normal_rhs[order], [-.5, -5.5])
    np.testing.assert_array_equal(op.regularized_normal_matvec(w)[order], [.25, 2.75])
    assert p.objective_breakdown(w).regularization == 13.5
    assert p.edge_diagnostics(w).alpha[0] == .125
    assert p.alpha[0] == .25


@pytest.mark.parametrize('c', [2*U, 5*U])
def test_rhs_keeps_staged_rounding(c):
    p = _problem([U, 0.], [.5, M], rows=[(0, 1, .75)], confidence=[c])
    op = p.quadratic_operator
    row = F(c) / 8
    rounded = float(row)
    assert op.observation_rhs[0] == rounded
    assert op.regularized_normal_rhs[0] == float(F(rounded) + F(U)/2)
    if c == 2*U:
        assert float(row + F(U)/2) == U and op.regularized_normal_rhs[0] == 0.
    else:
        assert float(F(float(F(c)/4)) / 2) == 0. and rounded == U


@pytest.mark.parametrize('strength', [0., U, 1.5])
@pytest.mark.parametrize('loss', ['fraction', 'position'])
def test_constant_site_and_scalar_parity(strength, loss):
    ref = [-3., .75]
    p = _problem([strength]*2, ref, points=[(0., 0.), (2., 0.)], loss=loss,
                 rows=[(0, 1, .25), (1, 0, .75)], confidence=[2*U, 3.])
    scalar = sep.build_power_fit_problem(p.constraints, model=sep.FitModel(
        mismatch=sep.SquaredLoss(space=loss),
        regularization=sep.L2Regularization(strength, ref),
    ))
    assert type(scalar.regularization_strength) is float
    w = [3., 1.]
    assert p.objective_breakdown(w) == scalar.objective_breakdown(w)
    assert p.connectivity == scalar.connectivity
    a, b = p.quadratic_operator, scalar.quadratic_operator
    assert type(b.regularization_strength) is float
    np.testing.assert_array_equal(a.regularized_normal_rhs, b.regularized_normal_rhs)
    np.testing.assert_array_equal(_matrix(a, 'dense'), _matrix(b, 'dense'))
    np.testing.assert_array_equal(
        a.regularized_normal_matvec(w), b.regularized_normal_matvec(w),
    )


def _pickle(obj):
    return pickle.loads(pickle.dumps(obj))


def _legacy(obj):
    restored = object.__new__(type(obj))
    restored.__setstate__([getattr(obj, f.name) for f in fields(obj)])
    return restored


@pytest.mark.parametrize('reference', [None, [0., 0.], [1., 3.]])
def test_direct_site_fields_preserve_model_and_source(reference):
    ids = [2**53, 2**53 + 1]
    obs = sep.resolve_separator_observations(PAIR, ROW, ids=ids)
    spec = sep.FitModel(regularization=sep.L2Regularization([U, 0.], reference))
    p = sep.build_power_fit_problem(obs, model=spec)
    swapped = sep.resolve_separator_observations(PAIR, ROW, ids=ids[::-1])
    moved = sep.resolve_separator_observations(np.asarray(PAIR) + 1., ROW, ids=ids)
    for owner in (p, p.quadratic_operator):
        cls = type(owner)
        assert get_type_hints(cls)['regularization_strength'] == (float | np.ndarray)
        public = {f.name: getattr(owner, f.name) for f in fields(owner)}
        strength = public['regularization_strength'].copy()
        ref = public['regularization_reference'].copy()
        rebuilt = cls(**dict(
            public, regularization_strength=strength, regularization_reference=ref,
        ))
        strength[:] = ref[:] = 7.
        for copy_of in (rebuilt, replace(rebuilt), copy.copy(rebuilt),
                        copy.deepcopy(rebuilt), _pickle(rebuilt)):
            for name in ('regularization_strength', 'regularization_reference'):
                actual = getattr(copy_of, name)
                np.testing.assert_array_equal(actual, getattr(owner, name))
                with pytest.raises(ValueError):
                    actual.setflags(write=True)
                with pytest.raises(ValueError, match=name):
                    replace(copy_of, **{name: [1., 2.]})
            if isinstance(copy_of, sep.SeparatorFitProblem):
                assert (copy_of.model.regularization.reference is None) == (
                    reference is None
                )
                for other in (swapped, moved):
                    with pytest.raises(ValueError, match='origin|source'):
                        replace(copy_of, constraints=other)
        for bad in ([U], [U, True], [[U, 0.]], [U, -U], [U, np.ma.masked]):
            with pytest.raises(ValueError):
                cls(**dict(public, regularization_strength=bad))
        for bad in ([1.], [1., False], [1., np.nan], [1., np.ma.masked]):
            with pytest.raises(ValueError):
                cls(**dict(public, regularization_reference=bad))


@pytest.mark.parametrize('term', [
    dict(mismatch=sep.HuberLoss(.25)),
    dict(penalties=[sep.ExponentialBoundaryPenalty(strength=0.)]),
    dict(penalties=[sep.ReciprocalBoundaryPenalty()]),
])
@pytest.mark.parametrize('strength', [[0., 0.], [1., 1.], [1., 0.]])
def test_site_vector_cannot_expand_the_scalar_only_families(term, strength):
    obs = sep.resolve_separator_observations(PAIR, ROW)
    model = sep.FitModel(**term, regularization=sep.L2Regularization(strength))
    for call in (
        lambda: model.bind(obs),
        lambda: sep.build_power_fit_problem(obs, model=model),
        lambda: sep.fit_weights_from_separators(PAIR, obs, model=model, solver='admm'),
        lambda: sep.solve_self_consistent_power_weights(
            PAIR, ROW, model=model, domain=pv.planar.Box(((-1., 2.),)*2),
            active0=[False], fit_solver='admm',
        ),
    ):
        with pytest.raises(ValueError, match='scalar L2 strength'):
            call()


@pytest.mark.parametrize('clone', [copy.copy, copy.deepcopy, replace, _pickle, _legacy])
@pytest.mark.parametrize('scalar', [True, False])
def test_owned_sites_and_reconstruction(clone, scalar):
    strength = np.array([1., 0.])
    reference = np.array([1., 3.])
    reg = sep.L2Regularization(1. if scalar else strength, reference)
    obs = sep.resolve_separator_observations(PAIR, ROW, confidence=[4.])
    p = sep.build_power_fit_problem(obs, model=sep.FitModel(regularization=reg))
    assert reference.flags.writeable and strength.flags.writeable
    reference[:] = strength[:] = 4.
    for problem in (p, clone(p)):
        op = problem.quadratic_operator
        assert op.regularization_reference is problem.regularization_reference
        if not scalar:
            assert op.regularization_strength is problem.regularization_strength
        for model in (problem.model, problem._resolved_model):
            assert model.regularization.reference.tolist() == [1., 3.]
            with pytest.raises(ValueError):
                model.regularization.reference.setflags(write=True)
            if not scalar:
                with pytest.raises(ValueError):
                    model.regularization.strength.setflags(write=True)
        for owner in (problem, op, clone(op)):
            with pytest.raises(ValueError):
                owner.regularization_reference.setflags(write=True)
            if not scalar:
                with pytest.raises(ValueError):
                    owner.regularization_strength.setflags(write=True)
        assert problem.evaluate_objective([0., 0.]) == (5. if scalar else .5)
        np.testing.assert_array_equal(
            problem.quadratic_operator.regularized_normal_rhs,
            [1., 3. if scalar else 0.],
        )


@pytest.mark.parametrize('field', [
    'regularization_strength', 'regularization_reference',
])
def test_tampering_is_rejected(field):
    p = _problem([1., 0.], [1., 3.])
    edited = np.array([1., 2.])
    op = p.quadratic_operator
    with pytest.raises(ValueError, match=field):
        replace(op, **{field: edited})
    saved = op.__getstate__()
    saved[next(i for i, f in enumerate(fields(op)) if f.name == field)] = edited
    with pytest.raises(ValueError, match=field):
        object.__new__(type(op)).__setstate__(saved)
    object.__setattr__(op, field, edited)
    with pytest.raises(ValueError, match=field):
        op.regularized_normal_matvec([0., 0.])
    with pytest.raises(ValueError, match=field):
        replace(p, **{field: edited})
    state = [edited if f.name == field else getattr(p, f.name) for f in fields(p)]
    with pytest.raises(ValueError, match=field):
        object.__new__(type(p)).__setstate__(state)
    object.__setattr__(p, field, edited)
    with pytest.raises(ValueError, match=field):
        p.evaluate_objective([0., 0.])
    with pytest.raises(ValueError, match=field):
        _ = p.quadratic_operator


@pytest.mark.parametrize('bad', [
    [1., True], [np.bool_(False), 1.], [1., np.nan], [1., math.inf], [1., 1j],
    ['2', 1.], [1., np.timedelta64(1, 'ns')], np.array([1, 2], dtype='datetime64[ns]'),
    np.ma.array([1., 2.], mask=[False, True]), [np.ma.masked, 0.], [0., [2.]],
    np.array(1.), [[1., 2.]], [1.], [1.]*3, [], [F(1, 2**1100), 0.],
    [0., -F(1, 2**1100)],
])
def test_original_entries_are_validated_even_when_disabled(bad):
    with pytest.raises(ValueError):
        _problem(bad)
    with pytest.raises(ValueError):
        _problem([0., 0.], bad)


def test_one_site_and_empty_axis():
    with pytest.raises(ValueError):
        _problem([-1., 0.])
    points = np.empty((0, 2))
    for dtype in (bool, complex, str, 'timedelta64[ns]'):
        with pytest.raises(ValueError):
            _problem(np.empty(0, dtype=dtype), points=points, rows=[], confidence=[])
    empty = _problem([], points=points, rows=[], confidence=[])
    op = empty.quadratic_operator
    assert empty.evaluate_objective([]) == 0.
    assert op.observation_nullity == op.regularized_normal_nullity == 0
    assert not op.regularization_removes_observation_nullspace
    assert op.regularized_normal_matvec([]).shape == (0,)
    assert op.regularized_normal_matrix_dense().shape == (0, 0)
    for bad in (-1., True, math.inf, np.array(1.)):
        with pytest.raises(ValueError):
            sep.L2Regularization(bad)
        with pytest.raises(ValueError):
            _objective._l2_value(np.empty(0), np.empty(0), bad)
    with pytest.raises(ValueError):
        _problem([1.], points=points, rows=[], confidence=[])
    one = _problem([U], points=PAIR[:1], rows=[], confidence=[])
    assert one.evaluate_objective([2.]) == 2*U
    assert one.quadratic_operator.regularized_normal_nullity == 0
    assert one.model.regularization.reference is None
    explicit = replace(one.model, regularization=sep.L2Regularization([U], [0.]))
    assert _model_parameters(one.model) != _model_parameters(explicit)


def test_unmasked_inputs_and_nonzero_conversion():
    source = np.ma.array([F(1, 4), U], mask=False, dtype=object)
    reg = sep.L2Regularization(source, source)
    source.mask = True
    assert reg.strength.tolist() == reg.reference.tolist() == [.25, U]
    if np.finfo(np.longdouble).minexp < -1074:
        tiny = np.longdouble(U) / 4
        for x in (tiny, -tiny):
            with pytest.raises(ValueError):
                sep.L2Regularization(np.array([x, 1.], dtype=np.longdouble))


def test_site_order_survives_images_row_selection_and_reentry():
    points = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
    box = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
    rows = [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))]
    ids = [2**53 + 1, 2**80 + 3]

    def resolve(x, pairs=rows, names=ids):
        return sep.resolve_separator_observations(x, pairs, domain=box, ids=names)

    reg = sep.L2Regularization([0., 3.], [7., -2.])
    spec = sep.FitModel(regularization=reg)
    obs = resolve(points)
    owner = spec.bind(obs)
    for other in (resolve(points + 5), resolve(points, names=ids[::-1]),
                  resolve(points, rows[::-1])):
        with pytest.raises(ValueError):
            sep.build_power_fit_problem(other, model=owner)
    partial = owner._select([False, True])[1]
    selections = [
        owner, partial, partial._select([False])[1], owner._select([True, True])[1],
        spec.bind(resolve(points, rows[::-1])), spec.bind(resolve(points, rows * 2)),
    ]
    for selected in selections:
        assert selected.regularization is reg
        p = sep.build_power_fit_problem(selected._observations, model=selected)
        assert p.objective_breakdown([2., 1.]).regularization == 13.5
        assert p.regularization_strength is reg.strength
        assert p.regularization_reference is reg.reference
    projected = _model_parameters(owner, np.array([False, True]))
    assert projected == _model_parameters(partial)


@pytest.mark.parametrize('bridge', ['hard', 'soft', 'data', 'none'])
def test_free_blocks_use_full_coupling_while_nullity_uses_data(bridge):
    terms = {}
    if bridge == 'hard':
        terms['feasible'] = sep.Interval(0., 1.)
    if bridge == 'soft':
        terms['penalties'] = (sep.SoftIntervalPenalty(0., 1., 1.),)
    p = _problem(
        [U, 0., 0.], [7., 8., 9.], points=PAIR + [(2., 0.)],
        confidence=[float(bridge == 'data')], **terms,
    )
    assert p.suggested_anchor_indices == ((1, 2) if bridge == 'none' else (2,))
    np.testing.assert_array_equal(
        p.canonicalize_gauge([2., 2., 1.]), [2., 8. if bridge == 'none' else 2., 9.],
    )
    assert not p.connectivity.offsets_identified_in_objective
    if bridge == 'soft':
        assert p.objective_breakdown([2., 2., 1.]).penalties_total == 0.
        with pytest.raises(ValueError, match='penalties'):
            _ = p.quadratic_operator
    else:
        op = p.quadratic_operator
        assert op.normal_equations_characterize_fit is (bridge != 'hard')
        assert op.observation_nullity == (2 if bridge == 'data' else 3)
        assert op.regularized_normal_nullity == op.observation_nullity - 1
    _, removed = p._resolved_model._select([False])
    empty = sep.build_power_fit_problem(removed._observations, model=removed)
    assert empty.suggested_anchor_indices == (1, 2)


def test_partial_anchor_trial_is_not_the_certified_solution():
    p = _problem([1., 0.], confidence=[2.**-48])
    b = F(1, 2**50)
    # #225: using the smallest positive strength as a lower bound would
    # accept this candidate even though the zero vector attains zero.
    assert p.evaluate_objective([0., 0.]) == 0.
    assert p.evaluate_objective([0., 1.]) == b/2
    gradient = p.quadratic_operator.regularized_normal_matvec([0., 1.])
    np.testing.assert_array_equal(gradient, [-float(b), float(b)])
    assert b*b / (b/2) == F(1, 2**49) < F(1, 2**42)
    trial = sep.build_power_fit_result(p, [0., 1.], status='trial', converged=False)
    assert trial.objective.total == b/2 and not trial.is_optimal
    saved = trial.to_report(p.constraints)
    assert saved['summary']['solver'] == 'external'
    assert saved['summary']['status'] == 'trial'
    for method in ('direct', 'admm'):
        fit = sep.fit_weights_from_separators(
            PAIR, p.constraints, model=p.model, solver=method,
        )
        assert fit.is_optimal and fit.solver == method and fit.objective.total == 0.
        np.testing.assert_array_equal(fit.weights, [0., 0.])
        assert saved['model'] == fit.to_report(p.constraints)['model']


@pytest.mark.parametrize('clone', [copy.deepcopy, _pickle])
@pytest.mark.parametrize('reference', [None, [1., 3.]])
def test_joint_recovery_reuses_immutable_arrays(clone, reference):
    for strength in (1., [U, 0.]):
        reg = sep.L2Regularization(strength, reference)
        p = sep.build_power_fit_problem(
            sep.resolve_separator_observations(PAIR, ROW),
            model=sep.FitModel(regularization=reg),
        )
        restored, op = clone((p, p.quadratic_operator))
        assert op.regularization_reference is restored.regularization_reference
        if reference is None:
            assert restored.model.regularization.reference is None
        if isinstance(reg.strength, np.ndarray):
            assert op.regularization_strength is restored.regularization_strength
        with pytest.raises(ValueError):
            op.regularization_reference.setflags(write=True)


def test_standalone_rho_and_nonuniform_diagonal():
    op = _problem([.25, 0.]).quadratic_operator
    graph = replace(op.observation_graph, rho=np.array([.125]), _confidence=None)
    standalone = replace(op, observation_graph=graph)
    np.testing.assert_array_equal(
        standalone.regularized_normal_matrix_dense(), [[.375, -.125], [-.125, .125]],
    )
    np.testing.assert_array_equal(
        standalone.regularized_normal_matvec([M, -M]), [M/2, -M/4],
    )


def test_constant_site_vector_retains_its_form_on_an_empty_selection():
    model = sep.FitModel(regularization=sep.L2Regularization([1., 1.]))
    result = sep.solve_self_consistent_power_weights(
        PAIR, ROW, model=model, domain=pv.planar.Box(((-1., 2.),)*2),
        active0=[False], options=sep.ActiveSetOptions(max_iter=1, add_after=2),
        connectivity_check='diagnose',
    )
    assert not result.active_mask.any()
    assert result.fit.model.regularization.strength.tolist() == [1., 1.]
    assert result.to_report()['fit']['model']['sites']['regularization'] == {
        'kind': 'L2Regularization', 'scalar_strength': None,
        'strength': [1., 1.], 'reference': None,
    }
    scalar = sep.build_power_fit_problem(sep.resolve_separator_observations(PAIR, ROW))
    for obj in (scalar, scalar.quadratic_operator):
        with pytest.raises(ValueError, match='regularization_strength'):
            replace(obj, regularization_strength=np.zeros(2))


def _edit_header(vector, edit):
    """NumPy versions differ in which in-place metadata setters they allow."""
    try:
        if edit == 'shape':
            vector.resize((vector.size, 1))
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=DeprecationWarning,
                                        message=r'.*(dtype|strides).*')
                if edit == 'dtype':
                    vector.dtype = np.int64
                else:
                    vector.strides = (0,)
    except (AttributeError, TypeError, ValueError):
        return False
    return True


def _check_invalid_sites(p, op, field, weights):
    for operation in (
        lambda: p.evaluate_objective(weights),
        lambda: p.objective_breakdown(weights),
        lambda: p.quadratic_operator,
        lambda: op.regularized_normal_matvec([1., 1.]),
        op.regularized_normal_matrix_dense,
        lambda: op.regularized_normal_nullity,
        lambda: op.regularization_removes_observation_nullspace,
    ):
        with pytest.raises(ValueError, match=field):
            operation()
    for owner in (p, op):
        for clone in (copy.copy, copy.deepcopy, replace, _pickle):
            with pytest.raises(ValueError, match=field):
                clone(owner)


@pytest.mark.parametrize('clone', [lambda x: x, copy.deepcopy, _pickle])
@pytest.mark.parametrize('through_op', [False, True])
@pytest.mark.parametrize('ref, weights, cost', [
    (None, [1., 1.], 1.), ([1., 3.], [0., 0.], 5.),
])
def test_reference_shape_cannot_broadcast_after_recovery(
    clone, through_op, ref, weights, cost,
):
    obs = sep.resolve_separator_observations(PAIR, ROW, confidence=[4.])
    model = sep.FitModel(regularization=sep.L2Regularization(1., ref))
    p = clone(sep.build_power_fit_problem(obs, model=model))
    op = p.quadratic_operator
    assert op.regularization_reference is p.regularization_reference
    r = (op if through_op else p).regularization_reference
    assert r.reshape(-1, 1).shape == (2, 1)
    assert p.evaluate_objective(weights) == cost
    assert sep.build_power_fit_result(p, weights).objective.total == cost
    if _edit_header(r, 'shape'):
        _check_invalid_sites(p, op, 'regularization_reference', weights)
        with pytest.raises(ValueError, match='regularization_reference'):
            sep.build_power_fit_result(p, weights)


@pytest.mark.parametrize('edit', ['dtype', 'strides', 'shape'])
@pytest.mark.parametrize('field', [
    'regularization_strength', 'regularization_reference',
])
@pytest.mark.parametrize('through_op', [False, True])
def test_shared_site_header_edits_cannot_change_operator(edit, field, through_op):
    p = _problem([0., 1.], [1., 3.])
    op = p.quadratic_operator
    vector = getattr(op if through_op else p, field)
    assert getattr(p, field) is getattr(op, field)
    assert op.regularized_normal_matvec([1., 1.]).tolist() == [0., 1.]
    assert op.regularized_normal_rhs.tolist() == [0., 3.]
    assert op.regularized_normal_nullity == 0
    if _edit_header(vector, edit):
        _check_invalid_sites(p, op, field, [0., 0.])
        for owner in (p.model, p.model.regularization):
            with pytest.raises(ValueError, match=field):
                pickle.dumps(owner)


@pytest.mark.parametrize('clone', [copy.deepcopy, _pickle])
def test_sparse_export_rejects_reinterpreted_strength(clone):
    pytest.importorskip('scipy.sparse')
    p = _problem([0., 1.], [1., 3.])
    p, op = clone((p, p.quadratic_operator))
    assert p.regularization_strength is op.regularization_strength
    if _edit_header(op.regularization_strength, 'dtype'):
        with pytest.raises(ValueError, match='regularization_strength'):
            op.regularized_normal_matrix_sparse()


@pytest.mark.parametrize('edit', ['dtype', 'strides'])
def test_zero_reference_cannot_hide_a_header_edit_on_reconstruction(edit):
    p = sep.build_power_fit_problem(sep.resolve_separator_observations(PAIR, ROW))
    for owner in (p, p.quadratic_operator):
        # A detached state has lost the original read-only buffer. Converting
        # these edited zeros to float64 would give the expected values again.
        state = copy.deepcopy(owner.__getstate__())
        index = [f.name for f in fields(owner)].index('regularization_reference')
        if _edit_header(state[index], edit):
            with pytest.raises(ValueError, match='regularization_reference'):
                object.__new__(type(owner)).__setstate__(state)
    if _edit_header(p.regularization_reference, edit):
        with pytest.raises(ValueError, match='regularization_reference'):
            replace(p)
