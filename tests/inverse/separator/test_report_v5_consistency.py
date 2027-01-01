"""V5 source, selection and fit claims shared by projections and JSON writers."""

from copy import deepcopy
import json
import warnings
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import pyvoro2 as pv
import pyvoro2.planar
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator._identity import _fingerprint_payload, _source_identity


POINTS = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
CELL = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
ROWS = [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))]
BOUNDS = ((-1., 3.), (-1., 1.), (-1., 1.))


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        expected = np.geterr()
        yield
        assert np.geterr() == expected


def _roundtrip(report, tmp_path):
    assert json.loads(sep.dumps_report_json(report)) == report
    path = tmp_path / 'out.json'
    sep.write_report_json(report, path)
    assert json.loads(path.read_text(encoding='utf-8')) == report


def _reject(report, tmp_path):
    json.dumps(report, allow_nan=False)
    path = tmp_path / 'existing.json'
    path.write_bytes(b'prior report')
    with patch.object(Path, 'open', autospec=True, side_effect=Path.open) as opened:
        with pytest.raises(ValueError):
            sep.write_report_json(report, path)
        opened.assert_not_called()
    assert path.read_bytes() == b'prior report'
    with pytest.raises(ValueError):
        sep.dumps_report_json(report)


def _active(term, *, full, limit=2000):
    return sep.solve_self_consistent_power_weights(
        POINTS, ROWS, domain=CELL, active0=[full, full], fit_solver='admm',
        model=sep.FitModel(feasible=term), fit_admm_max_iter=limit,
        options=sep.ActiveSetOptions(max_iter=1, add_after=1, drop_after=1),
        return_history=True,
    )


@pytest.mark.parametrize('anchored_strength, free_strength', [
    (1., 0.), ([1., 0., 1.], [1., 0., 0.]),
])
def test_identification_uses_the_model_even_at_zero_cost(
    anchored_strength, free_strength, tmp_path,
):
    points = [(0., 0.), (1., 0.), (2., 0.)]
    box = pv.planar.Box(((-1., 3.), (-1., 1.)))
    obs = sep.resolve_separator_observations(points, [(0, 1, .5)], domain=box)
    flag = 'offsets_identified_in_objective'

    def reports(strength, check='diagnose'):
        model = sep.FitModel(regularization=sep.L2Regularization(strength, [0.]*3))
        kwargs = dict(model=model, domain=box, connectivity_check=check)
        fit = sep.fit_weights_from_separators(points, obs, **kwargs)
        active = sep.solve_self_consistent_power_weights(
            points, obs, unaccounted_pair_check='none', **kwargs,
        )
        return fit.to_report(obs), active.to_report()

    for report in reports(free_strength, 'none'):
        assert report['connectivity'] is None
        _roundtrip(report, tmp_path)

    anchored, free = reports(anchored_strength), reports(free_strength)
    # Scalar controls generated on dev at d577773 (#246).
    if isinstance(anchored_strength, float):
        assert anchored[0]['model_fingerprint'] == (
            'sha256:355a5daa31afa36ffa4bb8a31ebca4d37f55256067f54db02e343e9d36275b9f'
        )
        assert free[0]['model_fingerprint'] == (
            'sha256:19de5ea484a8daf69350eb9dbc810597cc027cec53ea43fdb1727d2f84326016'
        )
    for first, second in zip(anchored, free):
        _roundtrip(first, tmp_path)
        _roundtrip(second, tmp_path)
        a, b = first.get('fit', first), second.get('fit', second)
        assert a['weights'] == b['weights'] == [0.]*3
        assert a['objective_breakdown'] == b['objective_breakdown']
        assert a['fit_records'] == b['fit_records']
        # Replace both snapshots, leaving only the identification stale.
        edited = deepcopy(first)
        owners = [(edited, second)]
        if 'fit' in edited:
            owners.append((edited['fit'], b))
        for owner, other in owners:
            assert owner['connectivity'][flag] is True
            assert other['connectivity'][flag] is False
            for name in ('model', 'model_fingerprint'):
                owner[name] = deepcopy(other[name])
        _reject(edited, tmp_path)
        for nested in ([False, True] if 'fit' in first else [False]):
            for wrong in (False, 1):
                edited = deepcopy(first)
                owner = edited['fit'] if nested else edited
                owner['connectivity'][flag] = wrong
                _reject(edited, tmp_path)


@pytest.mark.parametrize('mask', [[True, False], [False, False]])
def test_identification_uses_final_selection_without_history(mask, tmp_path):
    result = sep.solve_self_consistent_power_weights(
        [(0., 0.), (1., 0.), (2., 0.)], [(0, 1, .5), (1, 2, .5)],
        domain=pv.planar.Box(((-1., 3.), (-1., 1.))), active0=mask,
        connectivity_check='diagnose',
        options=sep.ActiveSetOptions(max_iter=1, add_after=2),
    )
    report = result.to_report()
    assert report['history'] is None and report['active_mask'] == mask
    connectivity = report['connectivity']
    assert connectivity['candidate_offsets_identified_by_data'] is True
    assert connectivity['active_offsets_identified_by_data'] is False
    assert connectivity['offsets_identified_in_objective'] is False
    _roundtrip(report, tmp_path)
    for key in ('candidate_offsets_identified_by_data',
                'active_offsets_identified_by_data', 'offsets_identified_in_objective'):
        edited = deepcopy(report)
        edited['connectivity'][key] = not connectivity[key]
        _reject(edited, tmp_path)


@pytest.mark.parametrize('use_ids', [False, True])
@pytest.mark.parametrize('mask', [(), (False, False), (False, True), (True, True)])
def test_selected_measurement_includes_the_empty_axis(mask, use_ids, tmp_path):
    def run(unit):
        obs = sep.resolve_separator_observations(
            POINTS, ROWS[:len(mask)], domain=CELL, measurement=unit,
            ids=[55, 11] if use_ids else None, allow_empty=True,
        )
        return sep.solve_self_consistent_power_weights(
            POINTS, obs, domain=CELL, active0=np.asarray(mask, dtype=bool),
            model=sep.FitModel(sep.SquaredLoss(space='p')),
            options=sep.ActiveSetOptions(max_iter=1, add_after=2, drop_after=2),
        )

    f, p = run('f'), run('p')
    outer, other = f.to_report(use_ids=use_ids), p.to_report(use_ids=use_ids)
    _roundtrip(outer, tmp_path)
    _roundtrip(other, tmp_path)
    assert outer['active_mask'] == list(mask)
    if not all(mask):
        assert (outer['observation_set']['fingerprint']
                != outer['fit']['observation_set']['fingerprint'])
    if not any(mask):
        for key in ('weights', 'objective_breakdown'):
            assert outer['fit'][key] == other['fit'][key]
        assert outer['fit']['model']['mismatch'] == other['fit']['model']['mismatch']
    _reject(dict(outer, fit=other['fit']), tmp_path)
    with pytest.raises(ValueError):
        replace(f, fit=p.fit).to_report(use_ids=use_ids)


@pytest.mark.parametrize('failure', [False, True])
def test_geometry_reports_cannot_lose_their_source(failure, tmp_path):
    report = _active(sep.FixedValue(.25) if failure else None, full=False).to_report()
    _roundtrip(report, tmp_path)
    assert (report['fit']['weights'] is None) is failure
    if not failure:
        _roundtrip(report['realized'], tmp_path)
    for part in (report, report['fit'], report['realized']):
        if part is None:
            continue
        part['source'].update(binding='unbound', points=None, domain=None, ids=None,
                              fingerprint=None)
        if 'model' in part:
            part['model']['source_fingerprint'] = None
            part['model_fingerprint'] = _fingerprint_payload({'model': part['model']})
    # Even the stripped nested fit is consistent as a standalone row-only fit.
    _roundtrip(report['fit'], tmp_path)
    _reject(report, tmp_path)
    if not failure:
        _reject(report['realized'], tmp_path)


def test_standalone_fit_distinguishes_unbound_and_bound_without_domain(tmp_path):
    bound = sep.resolve_separator_observations(POINTS, [(0, 1, .25)])
    unbound = type(bound)(**{f.name: getattr(bound, f.name) for f in fields(bound)})
    for obs, binding, domain in (
        (unbound, 'unbound', None), (bound, 'bound', {'kind': 'none'}),
    ):
        problem = sep.build_power_fit_problem(obs)
        report = sep.build_power_fit_result(problem, [0., 0.]).to_report(obs)
        assert report['source']['binding'] == binding
        assert report['source']['domain'] == domain
        _roundtrip(report, tmp_path)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('failure', [False, True])
def test_geometry_reports_reject_a_genuine_fit_source_without_domain(
    dim, failure, tmp_path,
):
    points = [[0.] * dim, [2.] + [0.] * (dim - 1)]
    box = pv.planar.Box(BOUNDS[:2]) if dim == 2 else pv.Box(BOUNDS)
    rows = [(0, 1, .5)] * (2 if failure else 1)
    obs = sep.resolve_separator_observations(points, rows)
    if failure:
        boxed = sep.resolve_separator_observations(points, rows, domain=box)
        model = sep.FitModel(feasible=sep.FixedValue([.5, .25]))
        fixed = sep.fit_weights_from_separators(
            points, obs, model=model.bind(obs), solver='admm',
        ).to_report(obs)
        active = sep.solve_self_consistent_power_weights(
            points, boxed, domain=box, model=model.bind(boxed), fit_solver='admm',
        ).to_report()
        assert active['summary']['termination'] == 'infeasible_active_set'
        assert active['fit']['weights'] is active['realized'] is None
        assert active['fit']['conflict'] == fixed['conflict']
        assert fixed['conflict']['constraint_indices'] == [0, 1]
    else:
        fixed = sep.fit_weights_from_separators(points, obs).to_report(obs)
        active = sep.solve_self_consistent_power_weights(
            points, rows, domain=box,
        ).to_report()
    assert fixed['source']['binding'] == 'bound'
    assert fixed['source']['domain'] == {'kind': 'none'}
    assert fixed['observation_set'] == active['observation_set']
    _roundtrip(fixed, tmp_path)
    _roundtrip(active, tmp_path)

    # All three replacement fields come from the same genuine fixed report.
    replacement = {k: fixed[k] for k in ('source', 'model', 'model_fingerprint')}
    nested = dict(active['fit'], **replacement)
    _roundtrip(nested, tmp_path)
    _reject(dict(active, fit=nested), tmp_path)
    mixed = dict(active, fit=nested, **replacement)
    if not failure:
        _roundtrip(active['realized'], tmp_path)
        mixed['realized'] = dict(active['realized'], source=fixed['source'])
        _reject(mixed['realized'], tmp_path)
    _reject(mixed, tmp_path)


@pytest.mark.parametrize('domain', [
    {'kind': 'unknown'},
    {'kind': 'planar_box', 'bounds': BOUNDS[:2]},
    {'kind': 'spatial_box'},
    {'kind': 'spatial_box', 'bounds': BOUNDS[:2]},
    {'kind': 'spatial_box', 'bounds': ((1., 1.),) + BOUNDS[1:]},
    {'kind': 'spatial_box', 'bounds': ((-1, 3),) + BOUNDS[1:]},
    {'kind': 'spatial_box', 'bounds': BOUNDS, 'periodic': [True] * 3},
    {'kind': 'spatial_box', 'bounds': BOUNDS, 'extra': 1},
    {'kind': 'spatial_orthorhombic_cell', 'bounds': BOUNDS},
    {'kind': 'spatial_orthorhombic_cell', 'bounds': BOUNDS, 'periodic': [1] * 3},
    {'kind': 'spatial_periodic_cell', 'vectors': np.eye(3).tolist()},
    {'kind': 'spatial_periodic_cell', 'vectors': [[1.] * 3] * 3, 'origin': [0.] * 3},
], ids=[
    'unknown', 'wrong-dimension', 'missing-bounds', 'short-bounds', 'flat-axis',
    'integer-bounds', 'flags-on-box', 'extra-key', 'missing-flags', 'integer-flags',
    'missing-origin', 'singular-cell',
])
def test_extracted_realization_requires_a_canonical_domain(domain, tmp_path):
    box = pv.Box(BOUNDS)
    points = [[0., 0., 0.], [2., 0., 0.]]
    obs = sep.resolve_separator_observations(points, [(0, 1, .5)], domain=box)
    realized = sep.solve_self_consistent_power_weights(
        points, obs, domain=box,
    ).to_report()['realized']
    _roundtrip(realized, tmp_path)
    payload = dict(_source_identity(obs).payload(), domain=domain)
    source = dict(realized['source'], domain=domain,
                  fingerprint=_fingerprint_payload(payload))
    _reject(dict(realized, source=source), tmp_path)


@pytest.mark.parametrize('dim,cell', [
    (2, pv.planar.RectangularCell(CELL.bounds[:2], periodic=(True, False))),
    (3, pv.OrthorhombicCell(CELL.bounds, periodic=(True, False, True))),
    (3, pv.PeriodicCell(((5., 0., 0.), (.25, 2., 0.), (0., 0., 2.)),
                        origin=(0., .125, 0.))),
])
def test_periodic_reports_preserve_domain_on_selection(dim, cell, tmp_path):
    points = POINTS[:, :dim]
    rows = [(i, j, f, shift[:dim]) for i, j, f, shift in ROWS]
    obs = sep.resolve_separator_observations(points, rows, domain=cell, ids=[55, 11])
    for mask in ([False, False], [True, False]):
        active = sep.solve_self_consistent_power_weights(
            points, obs, domain=cell, active0=mask,
            options=sep.ActiveSetOptions(max_iter=1, add_after=2, drop_after=2),
        ).to_report(use_ids=True)
        assert active['active_mask'] == mask
        assert active['fit']['source'] == active['source']
        assert active['realized']['source'] == active['source']
        _roundtrip(active, tmp_path)
        _roundtrip(active['realized'], tmp_path)


def _with_status(fit, status, converged=False):
    summary = dict(fit['summary'], status=status, converged=converged,
                   is_optimal=status == 'optimal',
                   is_infeasible=status == 'infeasible_hard_constraints')
    return dict(fit, summary=summary)


def _numerical_failure():
    # The fractional working slope overflows before any geometry is requested.
    return sep.solve_self_consistent_power_weights(
        [[0., 0.], [2.**-530, 0.]], [(0, 1, .5)],
        domain=pv.planar.Box(((-1., 1.), (-1., 1.))), return_history=True,
    )


@pytest.mark.parametrize('conflict', [False, True])
def test_weightless_fit_requires_the_verified_failure(conflict, tmp_path):
    if conflict:
        result = _active(sep.FixedValue(.25), full=False)
        assert result.termination == 'max_outer_iter' and len(result.history) == 1
        assert result.fit.status == 'infeasible_hard_constraints'
        # The two images require z = -2 and -4.5, up to the C2 outer bounds.
        terms = sorted(result.fit.conflict.terms, key=lambda t: t.constraint_index)
        assert [t.relation for t in terms] == ['>=', '<=']
        assert [t.bound_value for t in terms] == pytest.approx([-2., -4.5], abs=2e-11)
        wrong = 'numerical_failure'
    else:
        result = _numerical_failure()
        assert result.fit.status == 'numerical_failure' and result.fit.conflict is None
        wrong = 'infeasible_hard_constraints'
    assert result.fit.weights is None
    report = result.to_report()
    _roundtrip(report, tmp_path)
    _roundtrip(report['fit'], tmp_path)
    for status in (wrong, 'max_iter', 'optimal', 'held_out'):
        fit = _with_status(report['fit'], status)
        _reject(fit, tmp_path)
        availability = dict(report['availability'], reason=status)
        _reject(dict(report, fit=fit, availability=availability), tmp_path)
        with pytest.raises(ValueError):
            replace(result.fit, status=status).to_report(result.constraints)


def test_early_failure_must_match_the_inner_exit(tmp_path):
    conflict = _active(sep.FixedValue(.25), full=True)
    numerical = _numerical_failure()
    assert conflict.termination == 'infeasible_active_set'
    assert numerical.termination == 'numerical_failure'
    for result, other in ((conflict, numerical), (numerical, conflict)):
        report = result.to_report()
        assert report['history'] == []
        _roundtrip(report, tmp_path)
        changed = dict(report['summary'], termination=other.termination)
        _reject(dict(report, summary=changed), tmp_path)
        with pytest.raises(ValueError):
            replace(result, termination=other.termination).to_report()


def test_weighted_refit_validates_inner_convergence_independently(tmp_path):
    result = _active(None, full=True)
    optimal = result.to_report()
    assert result.fit.is_optimal and result.fit.converged
    _roundtrip(optimal, tmp_path)
    for status, converged in (
        ('optimal', False), ('max_iter', True), ('numerical_failure', False),
        ('infeasible_hard_constraints', False), ('held_out', False),
    ):
        fit = _with_status(optimal['fit'], status, converged)
        _reject(dict(optimal, fit=fit), tmp_path)
        with pytest.raises(ValueError):
            changed = replace(result.fit, status=status, converged=converged)
            replace(result, fit=changed).to_report()

    limited = _active(sep.Interval(.40, .48), full=True, limit=1)
    assert limited.termination == 'self_consistent' and limited.converged
    assert limited.fit.weights is not None
    assert limited.fit.status == 'max_iter' and not limited.fit.converged
    _roundtrip(limited.to_report(), tmp_path)


def test_external_weighted_trial_can_inspect_a_conflict_but_cannot_be_a_refit(
    tmp_path,
):
    result = _active(None, full=True)
    obs = result.constraints
    problem = sep.build_power_fit_problem(obs, model=sep.FitModel(
        feasible=sep.FixedValue(.25),
    ))
    trial = sep.build_power_fit_result(problem, [0., 0.], status='held_out',
                                       converged=False)
    assert trial.conflict is not None
    _roundtrip(trial.to_report(obs), tmp_path)

    # Keep all predictions and costs consistent with the outgoing weights.
    # Only the built-in refit cannot have weights after a C2 contradiction.
    fit = sep.build_power_fit_result(
        problem, result.fit.weights, status='max_iter', converged=False,
        canonicalize_gauge=False,
    ).to_report(obs)
    _roundtrip(fit, tmp_path)
    _reject(dict(result.to_report(), fit=fit, model=fit['model'],
                 model_fingerprint=fit['model_fingerprint']), tmp_path)


@pytest.mark.parametrize('unit,target', [('f', .5), ('p', 2.**-531)])
def test_zero_cost_trial_cannot_claim_success_on_an_infinite_loss_slope(
    unit, target, tmp_path,
):
    obs = sep.resolve_separator_observations(
        [[0., 0.], [2.**-530, 0.]], [(0, 1, target)], measurement=unit,
    )
    problem = sep.build_power_fit_problem(obs, model=sep.FitModel(
        sep.SquaredLoss(space='f'),
    ))
    trial = sep.build_power_fit_result(
        problem, [0., 0.], status='trial', converged=False,
    )
    report = trial.to_report(obs)
    assert report['objective_breakdown']['total'] == 0.
    assert report['model']['mismatch']['alpha'] == [None]
    key = '/model/mismatch/alpha/0'
    assert report['unavailable_diagnostics'][key] == 'out_of_binary64_range'
    _roundtrip(report, tmp_path)

    for status, converged in (('optimal', False), ('trial', True), ('held_out', True)):
        with pytest.raises(ValueError, match='active loss slope'):
            sep.build_power_fit_result(problem, [0., 0.], status=status,
                                       converged=converged)
        with pytest.raises(ValueError, match='active loss slope'):
            replace(trial, status=status, converged=converged).to_report(obs)
        _reject(_with_status(report, status, converged), tmp_path)


@pytest.mark.parametrize('loss,confidence', [('f', 0.), ('p', 1.)])
def test_success_uses_only_positive_confidence_working_slopes(
    loss, confidence, tmp_path,
):
    # Keep one ordinary active row beside the extreme midpoint.
    obs = sep.resolve_separator_observations(
        [[0., 0.], [2.**-530, 0.], [1., 0.]], [(0, 1, .5), (0, 2, .5)],
        confidence=[confidence, 1.],
    )
    problem = sep.build_power_fit_problem(obs, model=sep.FitModel(
        sep.SquaredLoss(space=loss),
    ))
    fit = sep.build_power_fit_result(problem, np.zeros(3))
    report = fit.to_report(obs)
    assert fit.is_optimal and fit.converged
    assert report['edge_diagnostics']['alpha'][0] is None
    missing = report['unavailable_diagnostics']
    assert missing['/edge_diagnostics/alpha/0'] == 'out_of_binary64_range'
    assert ('/model/mismatch/alpha/0' in missing) is (loss == 'f')
    expected = None if loss == 'f' else 2.**529
    assert report['model']['mismatch']['alpha'][0] == expected
    _roundtrip(report, tmp_path)
