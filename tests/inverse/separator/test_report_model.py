"""Rebuild v5 terms independently, using only JSON and the verified source."""

import copy
from dataclasses import replace
import json
import math
import pickle
import sys
import warnings

import numpy as np
import pytest

import pyvoro2 as pv
import pyvoro2.planar
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator._identity import _fingerprint_payload


POINTS = np.array([[.5, 1.], [8.5, 1.]])
BOX = pv.planar.RectangularCell(((0., 5.), (0., 2.)), periodic=(True, True))
ROWS = [(0, 1, .25, (-2, 0)), (0, 1, .25, (-1, 0))]
IDS = [2**80 + 53, 7]
REASON = 'out_of_binary64_range'


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        before = np.geterr()
        yield
        assert np.geterr() == before


def _observations(rows=ROWS, **kwargs):
    return sep.resolve_separator_observations(
        POINTS, rows, domain=BOX, ids=IDS, measurement='f', **kwargs,
    )


def _term(saved):
    if saved is None:
        return None
    data = dict(saved)
    kind = data.pop('kind')
    if kind == 'HuberLoss':
        return sep.HuberLoss(data['delta'])
    if kind == 'SquaredLoss':
        return sep.SquaredLoss(space=data['space'])
    if kind in ('Interval', 'FixedValue', 'SoftIntervalPenalty'):
        data.update(data.pop('broadcast'))
        return {
            'Interval': sep.Interval, 'FixedValue': sep.FixedValue,
            'SoftIntervalPenalty': sep.SoftIntervalPenalty,
        }[kind](**data)
    return {
        'ExponentialBoundaryPenalty': sep.ExponentialBoundaryPenalty,
        'ReciprocalBoundaryPenalty': sep.ReciprocalBoundaryPenalty,
    }[kind](**data)


def _replay(report, obs):
    data = report['model']
    assert data['row_ids'] == [r['row_id'] for r in obs.to_records()]
    assert data['measurement'] == obs.measurement
    assert data['target'] == obs.target.tolist()
    assert data['confidence'] == obs.confidence.tolist()
    assert data['sites']['index'] == list(range(obs.n_points))
    assert data['sites']['ids'] == (None if obs.ids is None else obs.ids.tolist())
    reg = data['sites']['regularization']
    scalar = reg['scalar_strength']
    if scalar is not None:
        assert reg['strength'] == [scalar] * obs.n_points
    strength = reg['strength'] if scalar is None else scalar
    model = sep.FitModel(
        _term(data['mismatch']), feasible=_term(data['feasible']),
        penalties=[_term(term) for term in data['penalties']],
        regularization=sep.L2Regularization(strength, reg['reference']),
    ).bind(obs)
    problem = sep.build_power_fit_problem(obs, model=model)
    weights = report.get('weights')
    trial = sep.build_power_fit_result(
        problem, np.zeros(obs.n_points) if weights is None else weights,
        status='trial', converged=False, canonicalize_gauge=False,
        weight_shift=report.get('weight_shift'),
    ).to_report(obs, use_ids=report['use_ids'])
    assert trial['source'] == report['source']
    assert trial['observation_set'] == report['observation_set']
    assert trial['model'] == data and trial['model_fingerprint'] == (
        report['model_fingerprint']
    )
    if weights is not None:
        for field in ('weights', 'radii', 'weight_shift', 'fit_records',
                      'edge_diagnostics', 'objective_breakdown'):
            assert trial[field] == report[field]
    return problem


def _roundtrip(report, tmp_path):
    path = tmp_path / 'boundary.json'
    text = sep.dumps_report_json(report, sort_keys=True)
    sep.write_report_json(report, path, sort_keys=True)
    assert path.read_text(encoding='utf-8').rstrip('\n') == text
    decoded = json.loads(text)
    assert decoded == report
    return decoded


@pytest.mark.parametrize('cls, strength, shape, expected, fingerprint', [
    (sep.ExponentialBoundaryPenalty, 1., 2.**-53,
     [math.exp(1-k/2) for k in (-1, 0, 1, 2)],
     '6429727966395d045144e7791faf6a50c4fa3b1733c20de0430a814e21270ede'),
    (sep.ReciprocalBoundaryPenalty, 2.**-54, 2.**-54, [2.5, 1.5, .5, 0.],
     '3d519b817981b333d1e3603db5fd3753399d6025bf45b326bd7797002526a362'),
])
def test_distinct_boundary_energies_at_one_rounded_position(
    cls, strength, shape, expected, fingerprint, tmp_path,
):
    points = [(0., 0.), (2., 0.)]
    scalar = cls(1., 2., 2.**-53, strength, shape)
    vector = cls([1.], [2.], 2.**-53, [strength], shape, space='p')
    for measurement, target, term in (('p', 1., scalar), ('f', .5, vector)):
        obs = sep.resolve_separator_observations(
            points, [(0, 1, target)], measurement=measurement,
        )
        model = sep.FitModel(penalties=[term])
        if term is vector:
            model = model.bind(obs)
        problem = sep.build_power_fit_problem(obs, model=model)
        for k, cost in zip((-1, 0, 1, 2), expected):
            # Position is exactly 1 + k*2^-54, including hits at epsilon
            # and margin. Rounding the position first loses every difference.
            weights = [k*2.**-52, 0.]
            trial = sep.build_power_fit_result(
                problem, weights, status='trial', converged=False,
                canonicalize_gauge=False,
            )
            assert trial.predicted_position.tolist() == [1.]
            assert trial.residuals.tolist() == [target*k*2.**-54]
            assert trial.objective.penalties_total == pytest.approx(
                cost, rel=2.e-15, abs=0.,
            )
            report = _roundtrip(trial.to_report(obs), tmp_path)
            if term is scalar:
                # Scalar position snapshots from dev at bfab36f.
                assert report['model_fingerprint'] == 'sha256:' + fingerprint
            assert report['model']['penalties'][0]['space'] == 'position'
            row, = report['fit_records']
            assert row['predicted'] == target and row['residual'] == target*k*2.**-54
            saved, = report['objective_breakdown']['penalty_terms']
            assert saved['name'] == cls.__name__
            assert saved['value'] == trial.objective.penalties_total
            assert _replay(report, obs).objective_breakdown(weights) == trial.objective


@pytest.mark.parametrize('cls', [
    sep.ExponentialBoundaryPenalty, sep.ReciprocalBoundaryPenalty,
])
@pytest.mark.parametrize('m', [0, 1, 2])
def test_boundary_fields_keep_independent_forms_and_v1_identity(cls, m, tmp_path):
    obs = _observations(ROWS[:m], allow_empty=True)
    terms = [cls(0., 1., .25, 1/32, .125, space='position')]
    for name in ('lower', 'upper', 'strength'):
        terms.append(replace(terms[-1], **{name: [getattr(terms[0], name)] * m}))
    fingerprints = set()
    for k, term in enumerate(terms):
        bound = sep.FitModel(penalties=(term,)).bind(obs)
        built = sep.build_power_fit_problem(obs, model=bound)
        trial = sep.build_power_fit_result(
            built, [0., 0.], status='trial', converged=False, canonicalize_gauge=False,
        )
        report = _roundtrip(trial.to_report(obs, use_ids=True), tmp_path)
        record, = report['model']['penalties']
        shape = 'tau' if cls is sep.ExponentialBoundaryPenalty else 'epsilon'
        assert record == {
            'kind': cls.__name__, 'space': 'position', 'margin': .25, shape: .125,
            'lower': [0.]*m if k >= 1 else 0., 'upper': [1.]*m if k >= 2 else 1.,
            'strength': [1/32]*m if k >= 3 else 1/32,
        }
        fingerprints.add(report['model_fingerprint'])
        if k == 0:
            control = report
        assert report['source'] == control['source']
        assert report['observation_set'] == control['observation_set']
        assert report['objective_breakdown'] == control['objective_breakdown']
        _replay(report, obs)
    assert len(fingerprints) == 4
    # Scalar and constant vector fits agree too, including a no-work fit.
    fits = [sep.fit_weights_from_separators(
        POINTS, obs, model=sep.FitModel(penalties=[term]).bind(obs),
        solver='admm' if m else 'direct',
    ) for term in (terms[0], terms[-1])]
    assert all(f.is_optimal for f in fits)
    np.testing.assert_array_equal(fits[0].weights, fits[1].weights)
    assert fits[0].objective == fits[1].objective
    for fit in fits:
        _replay(_roundtrip(fit.to_report(obs), tmp_path), obs)


def _images(case, obs):
    lower, upper = ([.2, 1.25], [.3, 1.3]) if case == 'conflict' else (
        [.2, 1.05], [.3, 1.2],
    )
    hard = sep.Interval(lower, upper, space=['f', 'p'])
    soft = sep.SoftIntervalPenalty(1.15, 1.25, [0., 4.], space='p')
    regularization = sep.L2Regularization()
    if case in ('l2', 'sites'):
        strength = .05 if case == 'l2' else [1/30, 1/10]
        regularization = sep.L2Regularization(strength, [0., 0.])
    return sep.FitModel(
        sep.SquaredLoss(space='p'), feasible=None if case == 'loss' else hard,
        penalties=(soft,) if case == 'soft' else (),
        regularization=regularization,
    ).bind(obs)


@pytest.mark.parametrize('case', ['loss', 'hard', 'soft', 'l2', 'conflict', 'sites'])
def test_public_fit_and_replay_on_common_trials_and_repeat_solve(case):
    obs = _observations()
    model = _images(case, obs)
    original = sep.build_power_fit_problem(obs, model=model)
    method = 'direct' if case == 'loss' else 'admm'
    fit = sep.fit_weights_from_separators(POINTS, obs, model=model, solver=method)
    report = json.loads(sep.dumps_report_json(fit.to_report(obs, use_ids=True)))
    assert report['model'] == fit.to_report(obs)['model']
    assert report['model']['mismatch'] == {
        'kind': 'SquaredLoss', 'space': 'position', 'target': [.5, .75],
        'alpha': [.25, 1/6], 'beta': [1., 1.5],
    }
    assert report['model']['distance2'] == [4., 9.]
    assert report['model']['site_i'] == [0, 0]
    assert report['constraints'][0]['site_i'] == IDS[0]
    recovered = _replay(report, obs)
    for w in ([0., 0.], [-1., 1.], [-1.25, 1.25]):
        assert recovered.objective_breakdown(w) == original.objective_breakdown(w)
        assert recovered.evaluate_objective(w) == original.evaluate_objective(w)
    repeated = sep.fit_weights_from_separators(
        POINTS, obs, model=recovered.model, solver=method,
    )
    assert repeated.status == fit.status
    if case == 'conflict':
        assert repeated.weights is repeated.objective is None
        assert repeated.conflict == fit.conflict
    else:
        np.testing.assert_allclose(repeated.weights, fit.weights, rtol=0., atol=1e-10)
        assert repeated.objective.hard_constraints_satisfied


@pytest.mark.parametrize('conflict', [False, True])
def test_replay_final_and_full_models_without_history(conflict):
    obs = _observations()
    model = _images('conflict' if conflict else 'soft', obs)
    options = sep.ActiveSetOptions(max_iter=1, add_after=1, drop_after=1, relax=1.)

    def solve(bound):
        return sep.solve_self_consistent_power_weights(
            POINTS, obs, model=bound, domain=BOX, fit_solver='admm',
            active0=np.zeros(2, bool), options=options,
        )

    result = solve(model)
    report = json.loads(sep.dumps_report_json(result.to_report(use_ids=True)))
    assert report['history'] is None and report['active_mask'] == [True, True]
    full = _replay(report, obs)
    selected = obs.subset(report['active_mask'])
    nested = _replay(report['fit'], selected)
    repeat = solve(full.model)
    assert repeat.termination == result.termination == 'max_outer_iter'
    assert repeat.fit.status == result.fit.status
    assert repeat.active_mask.tolist() == report['active_mask']
    assert repeat.to_report()['fit']['model'] == report['fit']['model']
    for w in ([0., 0.], [-1., 1.]):
        assert full.objective_breakdown(w) == nested.objective_breakdown(w)
    assert (repeat.fit.weights is None) is conflict


@pytest.mark.parametrize('history', [False, True])
@pytest.mark.parametrize('case', ['add', 'cycle', 'empty', 'exhausted', 'conflict'])
def test_replay_final_site_model_on_the_actual_3d_selection(case, history):
    points = [(.5, 1., 1.), (8.5, 1., 1.)]
    cell = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,)*3)
    cycle = case == 'cycle'
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .25, (s, 0, 0)) for s in (-2, -1)], domain=cell,
        ids=IDS, confidence=[0., 0.] if cycle else [1., 1.], measurement='f',
    )
    lo, hi = {
        'cycle': ([1.5, 2.7], [1.625, 3.]),
        'conflict': ([.20, 1.25], [.30, 1.30]),
    }.get(case, ([.20, 1.05], [.30, 1.20]))
    model = sep.FitModel(
        sep.SquaredLoss(space='p'), sep.Interval(lo, hi, space=['f', 'p']),
        regularization=sep.L2Regularization([1/30, 1/10], [0., 0.]),
    ).bind(obs)
    result = sep.solve_self_consistent_power_weights(
        points, obs, model=model, domain=cell, active0=[cycle]*2,
        options=sep.ActiveSetOptions(
            max_iter=3 if cycle else 1, add_after=2 if case == 'empty' else 1,
            drop_after=1, relax=1.,
        ),
        return_history=history, fit_solver='admm', fit_admm_rho=4.,
        fit_admm_max_iter=1 if case == 'exhausted' else 500,
        fit_admm_abs_tol=1.e-10, fit_admm_rel_tol=1.e-10,
    )
    report = json.loads(sep.dumps_report_json(result.to_report(use_ids=True)))
    assert (report['history'] is not None) is history
    assert report['active_mask'] == [case != 'empty']*2
    assert report['model']['sites'] == report['fit']['model']['sites']
    full = _replay(report, obs)
    selected = _replay(report['fit'], obs.subset(report['active_mask']))
    fit = result.fit
    assert result.termination == ('cycle_detected' if cycle else 'max_outer_iter')
    if case == 'conflict':
        assert fit.status == 'infeasible_hard_constraints'
        assert report['fit']['weights'] is report['realized'] is None
        assert report['fit']['objective_breakdown'] is report['diagnostics'] is None
        return
    assert result.final_state_available and report['realized'] is not None
    assert fit.status == ('max_iter' if case == 'exhausted' else 'optimal')
    assert selected.objective_breakdown(fit.weights) == fit.objective
    if case == 'empty':
        assert selected.constraints.n_constraints == 0
        assert fit.objective.total == 0. and fit.objective.hard_constraints_satisfied
        assert not full.objective_breakdown(fit.weights).hard_constraints_satisfied
    elif case != 'exhausted':
        if cycle:
            assert result.cycle_length == 2
            if history:
                steps = [(s['n_active_fit'], s['n_active']) for s in report['history']]
                assert steps == [(2, 0), (0, 2)]
        ideal, cost = ((6., -2.), .8) if cycle else ((-135/83, 45/83), 359/2656)
        np.testing.assert_allclose(fit.weights, ideal, rtol=0., atol=1.e-8)
        assert abs(fit.objective.total - cost) < 1.e-8
        assert fit.objective.hard_constraints_satisfied


@pytest.mark.parametrize('strength', [.125, [0., .125]])
@pytest.mark.parametrize('use_ids', [False, True])
def test_replay_noncontiguous_mask_with_distinct_disabled_and_repeated_terms(
    strength, use_ids, tmp_path,
):
    a, b = ROWS
    obs = _observations(
        [a, a, b, (0, 1, .5, (0, 0)), (1, 0, .75, (2, 0)), b, b],
        confidence=[1., 1., 1., 0., 2., 1., 1.],
    ).subset([False, True, False, True, True, False, True])
    first = sep.SoftIntervalPenalty(0., [1., .8, .9, 1.], [.5, 1., 0., 0.])
    second = sep.SoftIntervalPenalty(1.15, 1.25, [0., 3., 0., 4.], space='p')
    exp = sep.ExponentialBoundaryPenalty(
        [0., 2., .5, 0.], [.5, 3., 1., 1.], .125, [1/32, 1., 1/64, 0.], .125,
    )
    rec = sep.ReciprocalBoundaryPenalty(
        0., [1., 2., 2., 1.25], .25, [0., 3., 0., 3/2048], 1/16, space='p',
    )
    model = sep.FitModel(
        sep.SquaredLoss(space='p'),
        sep.Interval(
            [.2, -8., 1.4, 1.05], [.3, 4., 1.6, 1.2], space=['f', 'p', 'p', 'p'],
            applicable=[True, False, True, True],
        ),
        penalties=[second, exp, first, rec, second],
        regularization=sep.L2Regularization(strength, [-.875, 1.125]),
    ).bind(obs)
    mask = [True, False, True, True]
    result = sep.solve_self_consistent_power_weights(
        POINTS, obs, domain=BOX, active0=mask, fit_solver='admm', model=model,
        options=sep.ActiveSetOptions(max_iter=1, add_after=1, drop_after=1, relax=1.),
    )
    assert result.fit.is_optimal
    report = _roundtrip(result.to_report(use_ids=use_ids), tmp_path)
    assert report['active_mask'] == mask
    assert report['model']['feasible']['applicable'] == [True, False, True, True]
    assert report['fit']['model']['feasible']['applicable'] == [True] * 3
    assert [r['input_index'] for r in report['fit']['constraints']] == [1, 4, 6]
    selected = report['fit']['model']['penalties']
    assert [p['space'] for p in selected] == [
        'position', 'fraction', 'fraction', 'position', 'position',
    ]
    assert selected[1]['lower'] == [0., .5, 0.]
    assert selected[1]['upper'] == [.5, 1., 1.]
    assert selected[1]['strength'] == [1/32, 1/64, 0.]
    assert selected[3]['lower'] == 0. and selected[3]['upper'] == [1., 2., 1.25]
    assert selected[3]['strength'] == [0., 0., 3/2048]
    assert report['model']['penalties'][1]['lower'] == [0., 2., .5, 0.]
    assert report['model']['sites'] == report['fit']['model']['sites']
    full, local = _replay(report, obs), _replay(report['fit'], obs.subset(mask))
    for original, rebuilt in ((result.model, full), (result.fit.model, local)):
        before = sep.build_power_fit_problem(rebuilt.constraints, model=original)
        for w in ([0., 0.], result.fit.weights):
            assert before.objective_breakdown(w) == rebuilt.objective_breakdown(w)
    assert local.objective_breakdown(result.fit.weights) == result.fit.objective
    selected[1]['upper'][-1] = 2.  # A disabled endpoint still belongs to the owner.
    _refresh(report['fit'])
    _roundtrip(report['fit'], tmp_path)
    _reject(report, tmp_path)


@pytest.mark.parametrize('measurement', ['f', 'p'])
def test_scalar_huber_and_boundary_parameters_survive_replay(measurement, tmp_path):
    obs = sep.resolve_separator_observations(
        POINTS, ROWS, measurement=measurement, domain=BOX,
    )
    model = sep.FitModel(
        sep.HuberLoss(.125), feasible=sep.FixedValue(.25),
        penalties=[
            sep.ExponentialBoundaryPenalty(-1., 2., .375, .25, .75),
            sep.SoftIntervalPenalty(.1, .9, .0625),
            sep.ReciprocalBoundaryPenalty(-1., 2., .5, 0., .125),
        ],
        regularization=sep.L2Regularization(0., [.75, -.25]),
    )
    problem = sep.build_power_fit_problem(obs, model=model)
    trial = sep.build_power_fit_result(
        problem, [0., 0.], status='trial', converged=False,
    )
    report = json.loads(sep.dumps_report_json(trial.to_report(obs)))
    recovered = _replay(report, obs)
    assert recovered.model.mismatch.delta == .125
    for term in report['model']['penalties']:
        assert term['space'] == obs.measurement
    assert recovered.model.penalties[0].tau == .75
    assert recovered.model.penalties[-1].epsilon == .125
    for weights in ([0., 0.], [1., 2.], [8., 0.]):
        assert recovered.objective_breakdown(weights) == problem.objective_breakdown(
            weights,
        )
    report['model']['sites']['regularization']['scalar_strength'] = None
    _refresh(report)
    _reject(report, tmp_path)


@pytest.mark.parametrize('reference', [None, []])
def test_empty_row_and_site_axes_keep_broadcasts_and_reference(reference):
    obs = sep.resolve_separator_observations(np.empty((0, 2)), [], allow_empty=True)
    spec = sep.FitModel(
        feasible=sep.FixedValue(42., space='p', applicable=False),
        penalties=[sep.SoftIntervalPenalty(-2., 3., 0., space='f')],
        regularization=sep.L2Regularization(.125, reference),
    )
    problem = sep.build_power_fit_problem(obs, model=spec)
    fit = sep.build_power_fit_result(problem, [])
    report = json.loads(sep.dumps_report_json(fit.to_report(obs)))
    data = report['model']
    assert data['sites']['regularization'] == {
        'kind': 'L2Regularization', 'scalar_strength': .125, 'strength': [],
        'reference': reference,
    }
    assert data['feasible']['value'] == data['penalties'][0]['strength'] == []
    assert data['feasible']['broadcast'] == {
        'space': 'position', 'applicable': False, 'value': 42.,
    }
    recovered = _replay(report, obs)
    assert recovered.model.penalties[0].lower == -2.
    assert recovered.model.regularization.strength == .125
    assert recovered.objective_breakdown([]) == fit.objective


def _disabled_pair(*, conflict=False, reverse=False):
    obs = _observations()
    owner = _images('conflict' if conflict else 'hard', obs)
    a = sep.SoftIntervalPenalty([-1., -2.], [1., 2.], [0., 0.], space='p')
    b = sep.SoftIntervalPenalty(-3., 3., 0., space='f')
    model = replace(
        owner, penalties=(b, a) if reverse else (a, b),
        regularization=sep.L2Regularization(0., [.125, -.125]),
    )
    return sep.solve_self_consistent_power_weights(
        POINTS, obs, domain=BOX, model=model, fit_solver='admm',
        active0=[True, True], return_history=False,
        options=sep.ActiveSetOptions(max_iter=1),
    )


def _reject(report, tmp_path):
    new = tmp_path / 'new.json'
    path = tmp_path / 'existing.json'
    path.write_text('leave intact', encoding='utf-8')
    with pytest.raises((ValueError, TypeError)):
        sep.dumps_report_json(report)
    with pytest.raises((ValueError, TypeError)):
        sep.write_report_json(report, new)
    assert not new.exists()
    with pytest.raises((ValueError, TypeError)):
        sep.write_report_json(report, path)
    assert path.read_text(encoding='utf-8') == 'leave intact'


def _refresh(report):
    # Exercise semantic checks independently of a stale model fingerprint.
    report['model_fingerprint'] = _fingerprint_payload({'model': report['model']})


@pytest.mark.parametrize('use_ids', [False, True])
def test_boundary_edits_checked_against_weights_even_when_rehashed(use_ids, tmp_path):
    obs = _observations()
    model = sep.FitModel(penalties=(
        sep.ExponentialBoundaryPenalty([0., 1.], [.5, 1.5], 1/8, [1/32, 0.], 1/8),
        sep.ReciprocalBoundaryPenalty(
            [0., .5], [1., 1.25], .25, [0., 3/2048], 1/16, space='p',
        ),
    )).bind(obs)
    trial = sep.build_power_fit_result(
        sep.build_power_fit_problem(obs, model=model), [-1.5, .5],
        status='trial', converged=False, canonicalize_gauge=False,
    )
    report = _roundtrip(trial.to_report(obs, use_ids=use_ids), tmp_path)
    _replay(report, obs)
    for k, name, value in (
        (0, 'space', 'position'), (1, 'space', 'fraction'), (0, 'space', 'f'),
        (1, 'space', ['position']*2), (0, 'lower', [0.]), (1, 'upper', [[1., 1.25]]),
        (1, 'strength', []), (0, 'margin', [.125]), (1, 'epsilon', [.0625]),
        (0, 'tau', 0.), (1, 'epsilon', .25), (0, 'broadcast', {}),
        (0, 'strength', [1/32, False]), (1, 'lower', [None, .5]),
        (0, 'upper', [.5, 1.125]), (1, 'upper', [.25, 1.25]),
        (0, 'lower', [-1/32, 1.]), (1, 'upper', [1., 1.375]),
        (0, 'strength', [1/16, 0.]), (1, 'strength', [0., 0.]),
    ):
        changed = copy.deepcopy(report)
        changed['model']['penalties'][k][name] = value
        _refresh(changed)
        _reject(changed, tmp_path)
    changed = copy.deepcopy(report)
    changed['model']['penalties'].reverse()
    _refresh(changed)
    _reject(changed, tmp_path)
    # A valid different snapshot can describe the same observable result.
    # Editing only a disabled endpoint leaves no contradiction after rehash.
    changed = copy.deepcopy(report)
    changed['model']['penalties'][0]['upper'][1] = 2.
    _reject(changed, tmp_path)
    _refresh(changed)
    _replay(_roundtrip(changed, tmp_path), obs)


@pytest.mark.parametrize('n', [0, 1, 2])
def test_site_form_and_reference_change_only_the_model_identity(n, tmp_path):
    points = POINTS if n == 2 else np.zeros((n, 2))
    obs = _observations() if n == 2 else sep.resolve_separator_observations(
        points, [], allow_empty=True,
    )
    forms = [0., .125, [0.]*n]
    if n:
        forms.append([.125]*n)
    identities = set()
    fingerprints = set()
    for reference in (None, [0.]*n):
        for strength in forms:
            reg = sep.L2Regularization(strength, reference)
            fit = sep.fit_weights_from_separators(
                points, obs, model=sep.FitModel(regularization=reg), solver='direct',
            )
            report = fit.to_report(obs)
            path = tmp_path / 'sites.json'
            sep.write_report_json(report, path)
            saved = json.loads(path.read_text(encoding='utf-8'))
            assert saved == json.loads(sep.dumps_report_json(report))
            assert saved['schema'] == {'name': 'pyvoro2.inverse.separator.report',
                                       'version': 5}
            identities.add((saved['source']['fingerprint'],
                            saved['observation_set']['fingerprint'],
                            tuple(saved['observation_set']['row_ids'])))
            fingerprints.add(saved['model_fingerprint'])
            scalar = strength if isinstance(strength, float) else None
            assert saved['model']['sites']['regularization'] == {
                'kind': 'L2Regularization', 'scalar_strength': scalar,
                'strength': strength if scalar is None else [scalar]*n,
                'reference': reference,
            }
            assert 'unavailable_diagnostics' not in saved
            _replay(saved, obs)
            if n == 0 and scalar == .125:
                # The same public inputs on the pinned scalar-only d577773.
                assert saved['model_fingerprint'] == 'sha256:' + (
                    'fe6b704ec6c9173c1a05112d9d5fa8088d8db428fd2c3a94cf6f5f56a3da66d2'
                    if reference is None else
                    '6203ea6d701de76199357fcdbc0e381dca02c47c90e38dd63dcf13ff2e612129'
                )
    assert len(identities) == 1
    assert len(fingerprints) == 2*len(forms)

    for key, bad in (
        ('strength', [0.]*(n+1)), ('reference', [0.]*(n+1)),
        ('scalar_strength', False), ('scalar_strength', [0.]*n),
        ('scalar_strength', 0), ('scalar_strength', '0'),
    ):
        damaged = copy.deepcopy(saved)
        damaged['model']['sites']['regularization'][key] = bad
        _refresh(damaged)
        _reject(damaged, tmp_path)
    damaged = copy.deepcopy(saved)
    del damaged['model']['sites']['regularization']['scalar_strength']
    _refresh(damaged)
    _reject(damaged, tmp_path)
    _reject(dict(saved, unavailable_diagnostics={
        '/model/sites/regularization/scalar_strength': REASON,
    }), tmp_path)


@pytest.mark.parametrize('use_ids', [False, True])
def test_rehashed_site_edits_must_agree_with_trial_and_source(use_ids, tmp_path):
    obs = _observations()
    model = sep.FitModel(regularization=sep.L2Regularization([0., .5], [2., 0.]))
    problem = sep.build_power_fit_problem(obs, model=model)
    trial = sep.build_power_fit_result(
        problem, [-1., 1.], status='trial', converged=False, canonicalize_gauge=False,
    )
    report = trial.to_report(obs, use_ids=use_ids)
    assert report['objective_breakdown']['regularization'] == .25
    _replay(report, obs)
    for key, value in (
        ('scalar_strength', .5), ('scalar_strength', 0.),
        ('strength', [0., .25]), ('strength', [.5, 0.]), ('strength', [-1., .5]),
        ('strength', [0, .5]), ('strength', [False, .5]), ('strength', [None, .5]),
        ('reference', [2., 1.]), ('reference', ['2', 0.]), ('reference', [None, 0.]),
    ):
        damaged = copy.deepcopy(report)
        damaged['model']['sites']['regularization'][key] = value
        _refresh(damaged)
        _reject(damaged, tmp_path)
    report['model']['sites']['ids'].reverse()
    _refresh(report)
    _reject(report, tmp_path)


@pytest.mark.parametrize('conflict', [False, True])
@pytest.mark.parametrize('use_ids', [False, True])
def test_active_owners_must_agree_even_at_zero_cost_or_without_weights(
    conflict, use_ids, tmp_path,
):
    obs = _observations()
    model = replace(
        _images('conflict' if conflict else 'hard', obs),
        penalties=(
            sep.ExponentialBoundaryPenalty([0., .25], 2., strength=.25),
            sep.ReciprocalBoundaryPenalty(0., [2., 3.], strength=[0., 1.], space='p'),
        ),
        regularization=sep.L2Regularization([1., 1.], [0., 0.]),
    )
    result = sep.solve_self_consistent_power_weights(
        POINTS, obs, domain=BOX, model=model, fit_solver='admm', active0=[False]*2,
        options=sep.ActiveSetOptions(max_iter=1, add_after=1 if conflict else 2),
    )
    report = _roundtrip(result.to_report(use_ids=use_ids), tmp_path)
    assert report['history'] is None and report['active_mask'] == [conflict]*2
    assert report['fit']['weights'] == (None if conflict else [0., 0.])
    _replay(report, obs)
    _replay(_roundtrip(report['fit'], tmp_path), obs.subset(report['active_mask']))
    first, second = report['fit']['model']['penalties']
    assert first['strength'] == .25 and first['upper'] == 2.
    assert first['lower'] == ([0., .25] if conflict else [])
    assert second['strength'] == ([0., 1.] if conflict else [])
    for k, field, value in (
        (0, 'space', 'position'), (1, 'lower', -1.), (1, 'strength', 0.),
        (0, 'strength', [.25, .25] if conflict else []),
    ):
        changed = copy.deepcopy(report)
        nested = changed['fit']
        nested['model']['penalties'][k][field] = value
        _refresh(nested)
        # Valid in isolation. Selection must still preserve form and order.
        _roundtrip(nested, tmp_path)
        _reject(changed, tmp_path)
    reordered = copy.deepcopy(report)
    nested = reordered['fit']
    nested['model']['penalties'].reverse()
    if not conflict:
        nested['objective_breakdown']['penalty_terms'].reverse()
    _refresh(nested)
    _roundtrip(nested, tmp_path)
    _reject(reordered, tmp_path)
    for nested in (False, True):
        for key, value in (('scalar_strength', 1.), ('reference', None),
                           ('strength', [.5, 1.])):
            damaged = copy.deepcopy(report)
            owner = damaged['fit'] if nested else damaged
            owner['model']['sites']['regularization'][key] = value
            _refresh(owner)
            if nested:
                # A coherent alternative fit cannot by itself prove its origin.
                sep.dumps_report_json(owner)
            _reject(damaged, tmp_path)
    report['active_mask'][0] = not conflict
    _reject(report, tmp_path)


@pytest.mark.parametrize('conflict', [False, True])
def test_equal_cost_model_substitution_preserves_neither_binding_nor_projection(
    conflict, tmp_path,
):
    a = _disabled_pair(conflict=conflict)
    b = _disabled_pair(conflict=conflict, reverse=True)
    assert a.fit.objective == b.fit.objective
    assert a.fit.status == b.fit.status
    np.testing.assert_array_equal(a.fit.weights, b.fit.weights)
    report, other = (r.to_report(use_ids=True) for r in (a, b))
    assert report['model_fingerprint'] != other['model_fingerprint']
    for restored in (copy.copy(a), copy.deepcopy(a), pickle.loads(pickle.dumps(a)),
                     replace(a, fit=replace(a.fit))):
        assert restored.to_report(use_ids=True) == report
        with pytest.raises(ValueError):
            replace(restored, fit=b.fit)
        damaged = copy.copy(restored.fit)
        object.__setattr__(damaged, '_model_state', b.fit._model_state)
        for call in (lambda: damaged.to_report(a.constraints), lambda: replace(damaged),
                     lambda: pickle.loads(pickle.dumps(damaged))):
            with pytest.raises(ValueError, match='model'):
                call()
    # Both files are individually valid with exactly the same observations.
    _reject(dict(report, fit=other['fit']), tmp_path)
    _reject(dict(report['fit'], model=other['model']), tmp_path)
    edited = copy.deepcopy(report)
    edited['fit']['model']['penalties'].reverse()
    _refresh(edited['fit'])
    _reject(edited, tmp_path)


@pytest.mark.parametrize('use_ids', [False, True])
@pytest.mark.parametrize('conflict', [False, True])
def test_writers_check_axes_kinds_and_disabled_values_even_without_weights(
    conflict, use_ids, tmp_path,
):
    report = _disabled_pair(conflict=conflict).to_report(use_ids=use_ids)
    assert report['history'] is None
    assert (report['fit']['weights'] is None) is conflict
    trials = [
        ('schema', 'version', 4),
        ('schema', 'version', 5.),
        ('use_ids', int(use_ids)),
        ('use_ids', not use_ids),
        ('active_mask', [1, 1]),
        ('active_mask', [True, False]),
        ('active_mask', [True]),
        ('source', 'points', 0, 0, 4.),
        ('source', 'ids', IDS[::-1]),
        ('model', 'source_fingerprint', None),
        ('model', 'measurement', 'f'),
        ('model', 'row_ids', report['model']['row_ids'][::-1]),
        ('model', 'confidence', [0., 1.]),
        ('model', 'target', [1., 0.]),
        ('model', 'site_i', [1, 1]),
        ('model', 'site_j', [True, True]),
        ('model', 'delta', 0, 0, 2.),
        ('model', 'distance2', [4., 4.]),
        ('model', 'sites', 'index', [1, 0]),
        ('model', 'sites', 'index', [False, True]),
        ('model', 'sites', 'ids', IDS[::-1]),
        ('model', 'sites', 'regularization', 'strength', [.0, 1.]),
        ('model', 'sites', 'regularization', 'strength', [0.]),
        ('model', 'sites', 'regularization', 'scalar_strength', 5.),
        ('model', 'sites', 'regularization', 'reference', [.5]),
        ('model', 'sites', 'regularization', 'reference', [True, 1.]),
        ('model', 'mismatch', 'kind', 'UnknownLoss'),
        ('model', 'mismatch', 'space', 'p'),
        ('model', 'mismatch', 'alpha', [1/8, 1/6]),
        ('model', 'mismatch', 'target', [.25, .25]),
        ('model', 'feasible', 'applicable', [1, 1]),
        ('model', 'feasible', 'space', ['fraction', None]),
        ('model', 'feasible', 'upper', [.2]),
        ('model', 'feasible', 'broadcast', 'applicable', 1),
        ('model', 'penalties', 0, 'upper', [-1., 1.]),
        ('model', 'penalties', 0, 'strength', [0., -.1]),
        ('model', 'penalties', 0, 'strength', []),
        ('model', 'penalties', 0, 'space', ['position', 'position']),
        ('model', 'penalties', 1, 'broadcast', 'upper', 4.),
        ('constraints', 0, 'confidence', 0.),
        ('constraints', 1, 'site_j', 1 if use_ids else IDS[1]),
    ]
    for path in trials:
        for location in ('outer', 'fit') if path[0] != 'active_mask' else ('outer',):
            altered = copy.deepcopy(report)
            owner = altered if location == 'outer' else altered['fit']
            node = owner
            for key in path[:-2]:
                node = node[key]
            node[path[-2]] = path[-1]
            _refresh(owner)
            if path[0] != 'active_mask':
                _reject(owner, tmp_path)
            if owner is not altered or path[0] == 'active_mask':
                _reject(altered, tmp_path)
    changed = copy.deepcopy(report)
    if conflict:
        for key, bad in (('space', 'wrong'), ('row_id', 'wrong'),
                         ('constraint_index', 2), ('bound_value', 0.)):
            changed = copy.deepcopy(report)
            changed['fit']['conflict']['terms'][0][key] = bad
            _reject(changed, tmp_path)
    else:
        for key, bad in (('space', 'wrong'), ('row_id', 'wrong'),
                         ('constraint_index', True), ('tolerance', .5),
                         ('violation', .25)):
            changed = copy.deepcopy(report)
            changed['fit']['objective_breakdown']['hard_worst_row'][key] = bad
            _reject(changed, tmp_path)
        for key, value in (('model', report['model']), ('schema', dict(
            report['schema'], version=4,
        ))):
            changed = copy.deepcopy(report)
            changed['realized'][key] = value
            _reject(changed, tmp_path)


def test_wrong_observation_order_and_source_are_rejected_after_copy(tmp_path):
    first = _observations()
    translated = POINTS + [.125, .125]
    other = sep.resolve_separator_observations(translated, ROWS, domain=BOX, ids=IDS)
    fit = sep.fit_weights_from_separators(
        POINTS, first, model=_images('hard', first), solver='admm',
    )
    for restored in (replace(fit), copy.copy(fit), copy.deepcopy(fit),
                     pickle.loads(pickle.dumps(fit))):
        for rows in (other, _observations(ROWS[::-1])):
            with pytest.raises(ValueError):
                restored.to_report(rows)
    new = sep.fit_weights_from_separators(translated, other)
    report, moved = fit.to_report(first), new.to_report(other)
    assert moved['observation_set'] == report['observation_set']
    _reject(dict(report, source=moved['source']), tmp_path)
    masked = copy.deepcopy(report)
    masked['model']['feasible']['upper'] = np.ma.array(
        [.30, 1.20], mask=[False, True],
    )
    _reject(masked, tmp_path)


def test_missing_hard_metrics_and_loss_map_have_precise_local_pointers(tmp_path):
    maximum = sys.float_info.max
    obs = sep.resolve_separator_observations(
        [[0., 0.], [1., 0.]], [(0, 1, .5)], confidence=[0.],
    )
    p = sep.build_power_fit_problem(obs, model=sep.FitModel(
        feasible=sep.FixedValue(maximum),
    ))
    trial = sep.build_power_fit_result(
        p, [-maximum, 0.], status='trial', converged=False, canonicalize_gauge=False,
    )
    report = trial.to_report(obs)
    assert report['unavailable_diagnostics'] == {
        '/objective_breakdown/hard_max_violation': REASON,
        '/objective_breakdown/hard_by_space/0/max_violation': REASON,
        '/objective_breakdown/hard_worst_row/violation': REASON,
    }
    assert report['objective_breakdown']['hard_max_tolerance'] is not None
    assert report['objective_breakdown']['total'] == 0.
    assert report['objective_breakdown']['hard_worst_row']['constraint_index'] == 0
    assert json.loads(sep.dumps_report_json(report)) == report
    del report['unavailable_diagnostics']['/objective_breakdown/hard_max_violation']
    _reject(report, tmp_path)

    points = [[0., 0.], [2.**-530, 0.]]
    obs = sep.resolve_separator_observations(points, [(0, 1, .5)], confidence=[0.])
    model = sep.FitModel(feasible=sep.FixedValue([.5], applicable=[False])).bind(obs)
    result = sep.fit_weights_from_separators(points, obs, model=model)
    report = result.to_report(obs)
    assert report['model']['mismatch']['alpha'] == [None]
    key = '/model/mismatch/alpha/0'
    assert report['unavailable_diagnostics'][key] == REASON
    assert report['objective_breakdown']['hard_worst_row'] is None
    assert _replay(report, obs).evaluate_objective([0., 0.]) == 0.
    del report['unavailable_diagnostics'][key]
    _reject(report, tmp_path)


def test_valid_replacement_snapshot_must_match_evaluated_cost_and_hard_state(tmp_path):
    obs = _observations()
    model = _images('hard', obs)
    penalty = sep.SoftIntervalPenalty(0., 2., strength=[0., 1.], space='p')

    def at(term):
        spec = replace(model, penalties=(term,))
        problem = sep.build_power_fit_problem(obs, model=spec)
        return sep.build_power_fit_result(problem, [-1., 1.]).to_report(obs)

    original = at(penalty)
    other = at(replace(penalty, lower=1.5))
    assert original['objective_breakdown']['penalties_total'] == 0.
    assert other['objective_breakdown']['penalties_total'] > 0.
    # Both snapshots and their fingerprints are valid in isolation.
    _reject(dict(original, model=other['model'],
                 model_fingerprint=other['model_fingerprint']), tmp_path)
    _reject(dict(original, objective_breakdown=other['objective_breakdown']), tmp_path)
    for name in ('total', 'penalties_total', 'mismatch', 'regularization'):
        objective = dict(original['objective_breakdown'], **{name: 42.})
        _reject(dict(original, objective_breakdown=objective), tmp_path)
    _reject(dict(original, summary=dict(original['summary'], hard_feasible=False)),
            tmp_path)
    conflict = _disabled_pair(conflict=True).to_report()['fit']
    for passed in (False, True):
        damaged = dict(conflict, conflict=None, summary=dict(
            conflict['summary'], hard_feasible=passed,
            conflicting_constraint_indices=[],
        ))
        _reject(damaged, tmp_path)


@pytest.mark.parametrize('strength', [0., [0., 1., 0.]])
def test_failed_subset_keeps_local_range_evidence_in_both_model_owners(
    strength, tmp_path,
):
    # A range exit in an unrelated disabled row survives the hard conflict.
    # There is no realization to supply an observation or a model.
    points = [[0., 0.], [2.**-530, 0.], [1., 0.]]
    domain = pv.planar.Box(((-2., 2.), (-2., 2.)))
    obs = sep.resolve_separator_observations(
        points, [(0, 2, .5), (0, 1, .5), (0, 2, .5), (2, 0, .5)],
        confidence=[1., 0., 1., 1.], domain=domain,
    )
    model = sep.FitModel(feasible=sep.FixedValue(
        [0., .5, .25, .25], applicable=[False, False, True, True],
        space=['p', 'f', 'f', 'p'],
    ), penalties=(
        sep.ExponentialBoundaryPenalty(strength=[1., 0., 0., 0.], space='p'),
        sep.ReciprocalBoundaryPenalty(strength=[0., 0., 1., 0.]),
    ), regularization=sep.L2Regularization(strength)).bind(obs)
    mask = [False, True, True, True]
    result = sep.solve_self_consistent_power_weights(
        points, obs, model=model, domain=domain, fit_solver='admm', active0=mask,
        connectivity_check='none',
    )
    assert result.fit.status == 'infeasible_hard_constraints'
    assert result.fit.weights is result.history is None
    report = json.loads(sep.dumps_report_json(result.to_report()))
    nested = report['fit']
    outer_key = '/model/mismatch/alpha/1'
    inner_key = '/model/mismatch/alpha/0'
    assert report['unavailable_diagnostics'] == {outer_key: REASON}
    assert nested['unavailable_diagnostics'][inner_key] == REASON
    assert nested['objective_breakdown'] is None
    assert nested['model']['feasible']['applicable'] == [False, True, True]
    assert nested['summary']['conflicting_constraint_indices'] == [1, 2]
    assert _replay(nested, obs.subset(mask)).hard_conflict == result.fit.conflict
    for target, key in [(report, outer_key), (nested, inner_key)]:
        target['unavailable_diagnostics'].pop(key)
        _reject(report, tmp_path)
        target['unavailable_diagnostics'][key] = REASON
    # Disabled hard conditions still have to contain valid values.
    nested['model']['feasible']['value'][0] = False
    _refresh(nested)
    _reject(nested, tmp_path)


def test_report_rechecks_connectors_with_a_different_valid_source(tmp_path):
    result = _disabled_pair(conflict=True)
    alternate = sep.resolve_separator_observations(
        POINTS[::-1], ROWS, domain=BOX, ids=IDS,
    )
    other = sep.fit_weights_from_separators(POINTS[::-1], alternate)
    source = other.to_report(alternate)['source']
    report = result.to_report(use_ids=True)
    # This source and both edited model references have valid fingerprints.
    # Reversing the sites changes the actual directed connectors.
    for owner in (report, report['fit']):
        owner['source'] = source
        owner['model']['source_fingerprint'] = source['fingerprint']
        _refresh(owner)
    _reject(report['fit'], tmp_path)
    _reject(report, tmp_path)


def test_empty_collections_and_metadata_keep_their_types(tmp_path):
    obs = _observations()
    fit = sep.fit_weights_from_separators(POINTS, obs)
    report = fit.to_report(obs)
    for name in ('solver', 'linear_backend', 'status', 'status_detail'):
        _reject(dict(report, summary=dict(report['summary'], **{name: False})),
                tmp_path)
    _reject(dict(report, producer={}), tmp_path)
    _reject(dict(report, warnings=''), tmp_path)
    for bad in ({}, ''):
        objective = dict(report['objective_breakdown'], penalty_terms=bad)
        _reject(dict(report, objective_breakdown=objective), tmp_path)

    active = _disabled_pair(conflict=True).to_report()
    _reject(dict(active, history={}), tmp_path)
    for name, value in (('termination', 0), ('marginal_constraint_indices', [2])):
        _reject(dict(active, summary=dict(active['summary'], **{name: value})),
                tmp_path)
