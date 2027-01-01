"""Replay v5 source diagnostics and backend radii on plain JSON values."""

import json
import math
import sys
import warnings
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import pyvoro2 as pv
import pyvoro2.planar
from pyvoro2.inverse import separator as sep


REASON = 'out_of_binary64_range'


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        yield


@pytest.fixture(params=['dumps', 'write'])
def check(request, tmp_path):
    path = tmp_path / 'report.json'
    sentinel = b'previous report\x00\xff'

    def verify(report, *, valid=True):
        payload = deepcopy(report)
        json.dumps(payload, allow_nan=False)
        if request.param == 'dumps':
            if valid:
                assert json.loads(sep.dumps_report_json(payload)) == report
            else:
                with pytest.raises(ValueError):
                    sep.dumps_report_json(payload)
        elif valid:
            sep.write_report_json(payload, path)
            assert json.loads(path.read_text(encoding='utf-8')) == report
        else:
            path.write_bytes(sentinel)
            with patch.object(Path, 'open', autospec=True, side_effect=Path.open) as op:
                with pytest.raises(ValueError):
                    sep.write_report_json(payload, path)
                op.assert_not_called()
            assert path.read_bytes() == sentinel
        assert payload == report

    return verify


def _trial(obs, weights, *, model=None, **options):
    problem = sep.build_power_fit_problem(obs, model=model)
    return sep.build_power_fit_result(
        problem, weights, status='trial', converged=False,
        canonicalize_gauge=False, **options,
    ).to_report(obs)


def _pair(distance=2., target=.25):
    return sep.resolve_separator_observations(
        [[0., 0.], [distance, 0.]], [(0, 1, target)], measurement='fraction',
    )


@pytest.mark.parametrize('edit', ['sign', 'radius', 'coordinated', 'prediction',
                                  'position', 'rms'])
@pytest.mark.parametrize('sites', [False, True])
def test_trial_edits_preserving_magnitudes_or_availability(check, edit, sites):
    model = sep.FitModel(regularization=sep.L2Regularization(
        [0., .5], [sys.float_info.max, 0.],
    )) if sites else None
    report = _trial(_pair(), [0., 0.], model=model)
    row = report['fit_records'][0]
    assert row['residual'] == .25
    assert row['algebraic_residual'] == report['edge_diagnostics']['residual'][0] == -2.
    check(report)
    if edit == 'sign':
        row['residual'] = -.25
    elif edit == 'radius':
        report['radii'][0] = 123.
    elif edit == 'coordinated':
        row['residual'] = -.25
        row['algebraic_residual'] = report['edge_diagnostics']['residual'][0] = 2.
    elif edit == 'prediction':
        row['predicted'] = row['predicted_fraction'] = .75
    elif edit == 'position':
        row['predicted_position'] = 1.5
    else:
        report['summary']['rms_residual'] = .125
    check(report, valid=False)


def test_residuals_precede_rounding_of_predictions_and_contrasts(check):
    tiny = 2.**-55
    report = _trial(_pair(1., .5), [tiny, -tiny])
    row = report['fit_records'][0]
    assert row['predicted'] == row['target'] == .5
    assert row['residual'] == tiny
    assert row['algebraic_residual'] == -2.**-54
    check(report)
    row['residual'] = -tiny
    check(report, valid=False)

    report = _trial(_pair(1., 1.), [1., tiny])
    row = report['fit_records'][0]
    assert row['z_obs'] == row['z_fit'] == 1.
    assert row['algebraic_residual'] == tiny
    check(report)
    row['algebraic_residual'] = report['edge_diagnostics']['residual'][0] = -tiny
    check(report, valid=False)


def test_saved_shift_and_full_site_order(check):
    report = _trial(_pair(), [0., 5.], weight_shift=4.)
    assert report['radii'] == [2., 3.]
    check(report)
    check(dict(report, radii=[2., 2.]), valid=False)
    check(dict(report, weight_shift=5.), valid=False)
    check(dict(report, weight_shift=-1.), valid=False)
    # A common translation preserves every observed contrast and the trial cost.
    translated = dict(report, weights=[1., 6.])
    check(translated, valid=False)
    check(dict(translated, weight_shift=3.))
    # Preserve the transform's guard for a slightly negative shifted weight.
    clipped = _trial(_pair(), [0., 1.], weight_shift=-1.e-15)
    assert clipped['radii'][0] == 0.
    check(clipped)

    obs = sep.resolve_separator_observations(
        [[0., 0.], [2., 0.], [3., 1.]], [(0, 1, .25)],
    )
    report = _trial(obs, [0., 5., -2.])
    assert report['weight_shift'] == 2.
    assert report['radii'] == [math.sqrt(2.), math.sqrt(7.), 0.]
    check(report)
    report['radii'][2] = 1.
    check(report, valid=False)


@pytest.mark.parametrize('use_ids', [False, True])
@pytest.mark.parametrize('selected', [False, True])
@pytest.mark.parametrize('strength', [0., [1., 0.]])
def test_periodic_candidates_use_the_full_axis(check, use_ids, selected, strength):
    points = [[.5, 1., 1.], [8.5, 1., 1.]]
    box = pv.OrthorhombicCell(((0., 5.), (0., 2.), (0., 2.)), periodic=(True,) * 3)
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .25, (-2, 0, 0)), (0, 1, .5, (-1, 0, 0))],
        domain=box, measurement='f', ids=[314, 159],
    )
    result = sep.solve_self_consistent_power_weights(
        points, obs, domain=box, active0=[False, selected],
        model=sep.FitModel(
            sep.SquaredLoss(space='p'), regularization=sep.L2Regularization(strength),
        ),
        options=sep.ActiveSetOptions(max_iter=1, add_after=2, drop_after=2),
    )
    report = result.to_report(use_ids=use_ids)
    assert report['active_mask'] == [False, selected]
    assert report['diagnostics'][0]['residual'] == .25
    assert report['summary']['rms_residual_all'] == math.sqrt(.25**2 / 2)
    assert report['fit']['summary']['rms_residual'] == 0.
    check(report)
    damaged = deepcopy(report)
    damaged['diagnostics'][0]['residual'] = -.25
    check(damaged['fit'])
    check(damaged, valid=False)
    damaged = deepcopy(report)
    damaged['diagnostics'][0]['predicted_position'] = 1.5
    check(damaged, valid=False)
    damaged = deepcopy(report)
    damaged['fit']['radii'][0] = 1.
    check(damaged['fit'], valid=False)
    check(damaged, valid=False)
    damaged = deepcopy(report)
    damaged['summary']['rms_residual_all'] = .25
    check(damaged, valid=False)
    if selected:
        fit = report['fit']
        assert fit['constraints'][0]['input_index'] == 1
        assert fit['fit_records'][0]['alpha'] == .5 / 9.
        assert fit['model']['mismatch']['alpha'] == [.5 / 3.]
        fit['fit_records'][0]['alpha'] = fit['edge_diagnostics']['alpha'][0] = .5 / 3.
        check(fit, valid=False)
        check(report, valid=False)


def test_row_only_source_columns_are_independent_of_loss(check):
    bound = sep.resolve_separator_observations(
        [[0., 0.], [1., 1.]], [(0, 1, .25), (1, 0, .25), (0, 1, .25)],
        confidence=[2., 0., 2.], ids=[99, 42],
    )
    obs = sep.SeparatorObservations(**{
        f.name: getattr(bound, f.name) for f in fields(bound)
    })
    assert obs.distance[0]**2 != obs.distance2[0] == 2.
    report = _trial(obs, [1., 0.], model=sep.FitModel(sep.SquaredLoss(space='p')))
    assert report['source']['binding'] == 'unbound'
    edge = report['edge_diagnostics']
    assert edge['alpha'] == [.25] * 3
    assert edge['edge_weight'] == [.125, 0., .125]
    assert edge['z_fit'] == [1., -1., 1.]
    assert edge['residual'] == [-2., 0., -2.]
    assert [r['residual'] for r in report['fit_records']] == [.5, 0., .5]
    check(report)
    for name in ('alpha', 'beta', 'edge_weight', 'z_obs', 'z_fit', 'residual'):
        damaged = deepcopy(report)
        key = 'algebraic_residual' if name == 'residual' else name
        damaged['fit_records'][2][key] = damaged['edge_diagnostics'][name][2] = .75
        check(damaged, valid=False)
    for name in ('weighted_l2', 'weighted_rmse', 'rmse', 'mae'):
        damaged = deepcopy(report)
        damaged['edge_diagnostics'][name] *= 2.
        check(damaged, valid=False)


def test_position_measurement_with_fraction_loss(check):
    obs = sep.resolve_separator_observations(
        [[0., 0.], [2., 0.]], [(1, 0, .5)], measurement='p',
    )
    report = _trial(obs, [0., 2.], model=sep.FitModel(sep.SquaredLoss(space='f')))
    row = report['fit_records'][0]
    assert row['predicted'] == row['predicted_position'] == 1.5
    assert row['predicted_fraction'] == .75
    assert row['residual'] == 1.
    assert row['algebraic_residual'] == -4.
    check(report)
    row['predicted'] = row['predicted_position'] = .75
    check(report, valid=False)


def test_prediction_can_overflow_with_a_finite_source_residual(check):
    limit = sys.float_info.max
    obs = sep.resolve_separator_observations(
        [[0., 0.], [.5, 0.]], [(0, 1, limit)], confidence=[0.],
    )
    report = _trial(obs, [limit / 2, 0.])
    row = report['fit_records'][0]
    assert row['predicted_position'] == limit / 2
    assert row['predicted'] is row['predicted_fraction'] is None
    assert row['residual'] == .5
    check(report)
    assert row.pop('unavailable_diagnostics') == {
        '/predicted': REASON, '/predicted_fraction': REASON,
    }
    row['predicted'] = row['predicted_fraction'] = limit
    check(report, valid=False)


def test_independent_range_exits_with_locally_consistent_edits(check):
    limit = sys.float_info.max
    obs = sep.resolve_separator_observations(
        [[0., 0.], [1., 0.]], [(0, 1, -limit)] + [(0, 1, .5)] * 3,
        confidence=[0., 1., 1., 1.],
    )
    report = _trial(obs, [0., 0.])
    # The first absolute errors are M + 1/2 and 2M + 1 before rounding.
    assert report['summary']['max_residual'] is None
    assert report['summary']['rms_residual'] == limit / 2
    edge = report['edge_diagnostics']
    assert edge['rmse'] is None and edge['mae'] == limit / 2
    assert edge['weighted_l2'] == edge['weighted_rmse'] == 0.
    assert report['unavailable_diagnostics'] == {
        '/summary/max_residual': REASON, '/edge_diagnostics/z_obs/0': REASON,
        '/edge_diagnostics/residual/0': REASON, '/edge_diagnostics/rmse': REASON,
    }
    check(report)
    damaged = deepcopy(report)
    damaged['edge_diagnostics']['rmse'] = limit
    del damaged['unavailable_diagnostics']['/edge_diagnostics/rmse']
    check(damaged, valid=False)
    damaged = deepcopy(report)
    damaged['summary']['rms_residual'] = None
    damaged['unavailable_diagnostics']['/summary/rms_residual'] = REASON
    check(damaged, valid=False)
    # Both copies and both reason maps agree but the implied contrast overflows.
    row = report['fit_records'][0]
    row['z_obs'] = edge['z_obs'][0] = -limit
    del row['unavailable_diagnostics']['/z_obs']
    del report['unavailable_diagnostics']['/edge_diagnostics/z_obs/0']
    check(report, valid=False)


def test_missing_weights_still_leave_source_evidence(check):
    result = sep.solve_self_consistent_power_weights(
        [[0., 0.], [2.**-530, 0.]], [(0, 1, .5)],
        domain=pv.planar.Box(((-1., 1.), (-1., 1.))), return_history=True,
    )
    report = result.to_report()
    fit = report['fit']
    row = fit['fit_records'][0]
    assert report['diagnostics'] is fit['weights'] is row['residual'] is None
    assert row['unavailable_diagnostics'] == {'/alpha': REASON, '/edge_weight': REASON}
    assert row['z_obs'] == 0.
    check(report)
    check(fit)
    row['z_obs'] = fit['edge_diagnostics']['z_obs'][0] = 1.
    check(fit, valid=False)
    check(report, valid=False)


def test_marginal_inactive_row_and_parent_have_separate_range_reasons(check):
    limit = sys.float_info.max
    result = sep.solve_self_consistent_power_weights(
        [(0., 0.), (.5, 0.), (1., 0.)],
        [(0, 2, -limit), (0, 1, .5), (1, 2, .5), (0, 1, limit),
         (0, 2, .25), (0, 2, .5)],
        domain=pv.planar.Box(((-3., 4.), (-1., 1.))),
        active0=[True, True, True, False, True, True],
        confidence=[0., 1., 1., 0., 0., 0.],
        options=sep.ActiveSetOptions(max_iter=4, drop_after=1), return_history=True,
        connectivity_check='none',
    )
    report = result.to_report()
    assert report['active_mask'] == [False, True, True, True, False, False]
    assert report['summary']['marginal_constraint_indices'] == [0, 3, 4, 5]
    assert report['unavailable_diagnostics'] == {'/summary/max_residual_all': REASON}
    assert report['fit']['summary']['max_residual'] == limit
    check(report)
    damaged = deepcopy(report)
    for row in (damaged['diagnostics'][4], damaged['marginal_records'][2]):
        assert row['residual'] == .25
        row['residual'] = -.25
    check(damaged, valid=False)
    damaged = deepcopy(report)
    assert damaged['marginal_records'][3]['residual'] == 0.
    damaged['marginal_records'][3]['residual'] = False
    check(damaged, valid=False)
    for row in (report['diagnostics'][0], report['marginal_records'][0]):
        assert row.pop('unavailable_diagnostics') == {'/residual': REASON}
        row['residual'] = limit
    report['summary']['max_residual_all'] = limit
    del report['unavailable_diagnostics']
    check(report, valid=False)
