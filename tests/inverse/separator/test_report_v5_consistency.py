"""V5 source, selection and fit claims shared by projections and JSON writers."""

import json
import warnings
from dataclasses import fields, replace

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator._identity import _fingerprint_payload


POINTS = np.array([[.5, 1., 1.], [8.5, 1., 1.]])
CELL = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
ROWS = [(0, 1, .25, (-2, 0, 0)), (0, 1, .25, (-1, 0, 0))]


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
    with pytest.raises(ValueError):
        sep.write_report_json(report, path)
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
