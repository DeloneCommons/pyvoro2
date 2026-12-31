"""One strict v5 envelope and local range reasons for every report family."""

import copy
import json
import math
import sys

import numpy as np
import pytest

from pyvoro2.inverse import separator as s
from pyvoro2.planar import Box


M = sys.float_info.max
REASON = 'out_of_binary64_range'
SCHEMA = {'name': 'pyvoro2.inverse.separator.report', 'version': 5}
BOX = Box(((-3., 4.), (-1., 1.)))


def _fit(target=M, d=1.):
    points = [(0., 0.), (d, 0.)]
    obs = s.resolve_separator_observations(
        points, [(0, 1, .5), (0, 1, target)], confidence=[1., 0.],
    )
    fit = s.fit_weights_from_separators(points, obs, connectivity_check='none')
    return fit, obs


def _active():
    return s.solve_self_consistent_power_weights(
        [(0., 0.), (.5, 0.), (1., 0.)],
        [(0, 2, -M), (0, 1, .5), (1, 2, .5), (0, 1, M)],
        domain=BOX, active0=[True, True, True, False],
        confidence=[0., 1., 1., 0.], connectivity_check='none',
        options=s.ActiveSetOptions(max_iter=4, drop_after=1), return_history=True,
    )


def _roundtrip(report, tmp_path):
    assert report['schema'] == SCHEMA
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert json.loads(s.dumps_report_json(report, sort_keys=True)) == report
    output = tmp_path / 'fit.json'
    s.write_report_json(report, output)
    assert json.loads(output.read_text(encoding='utf-8')) == report


def test_v5_is_unconditional_and_row_identity_is_unchanged(tmp_path):
    fit, obs = _fit(.5)
    points = [(0., 0.), (1., 0.)]
    active = s.solve_self_consistent_power_weights(
        points, [(0, 1, .5)], domain=BOX, connectivity_check='none',
    )
    active_report = active.to_report()
    for payload in (
        fit.to_report(obs), active_report, active_report['fit'],
        active_report['realized'], active.realized.to_report(active.constraints),
    ):
        _roundtrip(payload, tmp_path)
        assert 'unavailable_diagnostics' not in s.dumps_report_json(payload)
        for row_id in payload['observation_set']['row_ids']:
            assert row_id.startswith('pyvoro2-separator-row-v1:')
    assert active_report['history'] is None
    assert active_report['diagnostics'][0]['boundary_measure'] is None


def test_fixed_v5_rows_can_be_used_independently(tmp_path):
    fit, obs = _fit()
    report = fit.to_report(obs)
    _roundtrip(report, tmp_path)
    rows = fit.to_records(obs)
    assert json.loads(json.dumps(rows, allow_nan=False)) == report['fit_records']
    assert json.loads(s.dumps_report_json(rows[1])) == report['fit_records'][1]
    assert rows[1]['residual'] == -M
    assert rows[1]['unavailable_diagnostics'] == {
        '/z_obs': REASON, '/algebraic_residual': REASON,
    }
    assert report['edge_diagnostics']['mae'] == M
    assert report['unavailable_diagnostics'] == {
        '/edge_diagnostics/residual/1': REASON, '/edge_diagnostics/z_obs/1': REASON,
        '/edge_diagnostics/rmse': REASON,
    }


@pytest.mark.parametrize('bad', [
    ('summary', 'rms_residual', None),
    ('summary', 'max_residual', '1'),
    ('weights', 0, '0'),
    ('radii', 0, None),
    ('objective_breakdown', 'total', None),
    ('edge_diagnostics', 'weighted_rmse', None),
    ('edge_diagnostics', 'rmse', 'Infinity'),
    ('fit_records', 1, 'predicted', None),
    ('fit_records', 1, 'alpha', '0.5'),
    ('fit_records', 1, 'residual', math.inf),
    ('fit_records', 1, 'z_fit', math.nan),
    ('fit_records', 1, 'z_obs', 1.),
    ('fit_records', 0, 'row_id', 'unrelated'),
    ('fit_records', 1, 'target', -1.),
    ('constraints', 1, 'target', '0.5'),
    ('constraints', 1, 'confidence', None),
    ('observation_set', 'row_ids', 1, 'forged'),
    ('schema', 'version', 1),
    ('unavailable_diagnostics', {}),
    ('fit_records', 1, 'unavailable_diagnostics', {'/residual': REASON}),
    ('edge_diagnostics', 'residual', 1, -1.),
    ('edge_diagnostics', 'z_obs', 0, None),
    ('edge_diagnostics', 'alpha', 1, -1.),
    ('summary', 'unavailable_diagnostics', {'/rms_residual': REASON}),
])
def test_writers_reject_unmarked_or_inconsistent_fields_before_writing(tmp_path, bad):
    fit, obs = _fit(.5)
    report = fit.to_report(obs)
    obj = report
    for part in bad[:-2]:
        obj = obj[part]
    obj[bad[-2]] = bad[-1]
    path = tmp_path / 'keep.json'
    path.write_text('keep', encoding='utf-8')
    with pytest.raises((ValueError, TypeError)):
        s.dumps_report_json(report)
    with pytest.raises((ValueError, TypeError)):
        s.write_report_json(report, path)
    assert path.read_text(encoding='utf-8') == 'keep'


def test_reasons_must_match_local_numerical_nulls_exactly():
    fit, obs = _fit()
    original = fit.to_report(obs)
    for path in (
        '/edge_diagnostics/rmse', '/edge_diagnostics/residual/1',
        '/edge_diagnostics/z_obs/1',
    ):
        for bad in (None, 'overflow', '', 1):
            report = copy.deepcopy(original)
            if bad is None:
                del report['unavailable_diagnostics'][path]
            else:
                report['unavailable_diagnostics'][path] = bad
            with pytest.raises(ValueError):
                s.dumps_report_json(report)
    for bad_path in (
        '/fit_records/1/z_obs', 'edge_diagnostics/z_obs/1',
        '/edge_diagnostics/z_obs/01', '/edge_diagnostics/z_obs/-1',
        '/edge_diagnostics/mae', '/summary/status_detail', '/conflict',
    ):
        report = copy.deepcopy(original)
        report['unavailable_diagnostics'][bad_path] = REASON
        with pytest.raises(ValueError):
            s.dumps_report_json(report)
    row = fit.to_records(obs)[1]
    del row['unavailable_diagnostics']['/z_obs']
    with pytest.raises(ValueError):
        s.dumps_report_json(row)


def test_rows_and_arrays_agree_even_when_both_local_maps_are_well_formed():
    fit, obs = _fit()
    report = fit.to_report(obs)
    row = report['fit_records'][1]
    row['z_obs'] = M
    del row['unavailable_diagnostics']['/z_obs']
    with pytest.raises(ValueError):
        s.dumps_report_json(report)
    report = fit.to_report(obs)
    report['edge_diagnostics']['residual'][0] = 3.
    with pytest.raises(ValueError):
        s.dumps_report_json(report)


def test_active_nesting_and_repeated_fields_are_checked_by_the_writer():
    original = _active().to_report()
    for bad in (
        ('history', 0, 'unavailable_diagnostics', {}),
        ('history', 0, 'weight_step_norm', None),
        ('history', 1, 'iteration', 1),
        ('history', 0, 'n_active_fit', 2),
        ('summary', 'max_residual_all', M),
        ('diagnostics', 0, 'residual', 0.),
        ('diagnostics', 1, 'active', False),
        ('diagnostics', 1, 'boundary_measure', '1'),
        ('marginal_records', 1, 'residual', 0.),
        ('marginal_records', 0, 'unavailable_diagnostics', {}),
        ('fit', 'fit_records', 2, 'residual', 0.),
        ('fit', 'source', 'n_points', 4),
        ('realized', 'schema', 'version', 1),
        ('realized', 'records', 0, 'row_id', 'wrong'),
        ('realized', 'records', 0, 'unavailable_diagnostics',
         {'/boundary_measure': REASON}),
        ('unavailable_diagnostics', {'/history/0/max_residual_all': REASON}),
    ):
        report = copy.deepcopy(original)
        obj = report
        for part in bad[:-2]:
            obj = obj[part]
        obj[bad[-2]] = bad[-1]
        with pytest.raises((ValueError, TypeError)):
            s.dumps_report_json(report)


def test_absent_weight_state_and_absent_boundary_have_no_range_reason():
    result = s.solve_self_consistent_power_weights(
        [(0., 0.), (1., 0.)], [(0, 1, .5), (1, 0, -M)], domain=BOX,
        confidence=[2., 0.], model=s.FitModel(feasible=s.FixedValue(.3)),
        fit_solver='admm', active0=[False, False], connectivity_check='none',
        options=s.ActiveSetOptions(max_iter=1), return_history=True,
    )
    original = result.to_report()
    for path in ('/summary/rms_residual_all', '/diagnostics', '/realized'):
        report = copy.deepcopy(original)
        report['unavailable_diagnostics'] = {path: REASON}
        with pytest.raises(ValueError):
            s.dumps_report_json(report)
    inner = original['fit']
    for path in ('/summary/rms_residual', '/edge_diagnostics/residual',
                 '/edge_diagnostics/weighted_l2', '/weights'):
        report = copy.deepcopy(inner)
        report['unavailable_diagnostics'][path] = REASON
        with pytest.raises(ValueError):
            s.dumps_report_json(report)


def test_strict_traversal_is_retained_for_generic_json():
    assert json.loads(s.dumps_report_json({'plain': [None, np.float64(1.)]})) == {
        'plain': [None, 1.],
    }
    for value in (math.inf, math.nan, -math.inf, np.array([0., math.nan])):
        with pytest.raises(ValueError):
            s.dumps_report_json({'nested': [{'other': value}]})


@pytest.mark.parametrize('path', [
    ('summary', 'n_iter'), ('source', 'points', 0, 1),
    ('observation_set', 'n_rows'), ('used_shifts', 0, 0),
    ('conflict', 'terms', 0, 'bound_value'),
    ('connectivity', 'candidate_graph', 'n_edges'),
    ('history', 0, 'fit_active_graph_n_components'),
    ('path_summary', 'n_iterations'), ('realized', 'summary', 'n_realized'),
    ('realized', 'records', 0, 'realized_shifts', 0, 0),
    ('tessellation_diagnostics', 'sum_cell_measure'),
])
@pytest.mark.parametrize('value', [None, '1'])
def test_numerical_fields_outside_range_maps_remain_strict(path, value):
    if path[0] in ('summary', 'source', 'observation_set', 'used_shifts'):
        fit, obs = _fit(.5)
        report = fit.to_report(obs)
    elif path[0] == 'conflict':
        points = [(0., 0.), (1., 0.)]
        obs = s.resolve_separator_observations(points, [(0, 1, .5), (1, 0, .5)])
        report = s.fit_weights_from_separators(
            points, obs, model=s.FitModel(feasible=s.FixedValue(.3)), solver='admm',
        ).to_report(obs)
    else:
        report = s.solve_self_consistent_power_weights(
            [(0., 0.), (1., 0.)], [(0, 1, .5)], domain=BOX,
            return_history=True, return_tessellation_diagnostics=True,
        ).to_report()
    obj = report
    for part in path[:-1]:
        obj = obj[part]
    assert obj[path[-1]] is not None
    obj[path[-1]] = value
    with pytest.raises(ValueError):
        s.dumps_report_json(report)


def test_weighted_fit_keeps_original_objective_types_before_projection():
    from dataclasses import replace

    fit, obs = _fit(.5)
    wrong = replace(fit.objective, total='0')
    with pytest.raises((TypeError, ValueError)):
        replace(fit, objective_breakdown=wrong).to_report(obs)


def test_bound_source_fingerprint_is_rechecked_before_row_projection():
    fit, obs = _fit(.5)
    object.__setattr__(obs._source_identity, 'fingerprint', 'sha256:' + '0'*64)
    with pytest.raises(ValueError):
        fit.to_records(obs)


def test_first_path_event_agrees_with_history_even_after_reconstruction():
    from dataclasses import replace

    result = s.solve_self_consistent_power_weights(
        [(0., 0.), (1., 0.)], [(0, 1, .5)], domain=BOX, active0=[False],
        return_history=True, connectivity_check='none',
    )
    original = result.to_report()
    assert original['path_summary']['first_fit_active_graph_disconnected_iter'] == 1
    for name in ('first_fit_active_graph_disconnected_iter',
                 'first_fit_active_effective_graph_disconnected_iter'):
        report = copy.deepcopy(original)
        report['path_summary'][name] = None
        with pytest.raises(ValueError):
            s.dumps_report_json(report)
        with pytest.raises(ValueError):
            replace(result, path_summary=replace(result.path_summary, **{name: None}))


def test_history_count_is_bound_even_when_rows_were_not_requested():
    from dataclasses import replace

    result = s.solve_self_consistent_power_weights(
        [(0., 0.), (1., 0.)], [(0, 1, .5)], domain=BOX, return_history=False,
    )
    assert result.history is None
    with pytest.raises(ValueError):
        replace(result, n_outer_iter=result.n_outer_iter + 1)
    report = result.to_report()
    report['path_summary']['n_iterations'] += 1
    with pytest.raises(ValueError):
        s.dumps_report_json(report)


def test_an_available_column_cannot_have_an_unavailable_unweighted_mean():
    fit, obs = _fit(.5)
    for name in ('rmse', 'mae', 'weighted_rmse'):
        report = fit.to_report(obs)
        report['edge_diagnostics'][name] = None
        report['unavailable_diagnostics'] = {'/edge_diagnostics/' + name: REASON}
        with pytest.raises(ValueError):
            s.dumps_report_json(report)


def test_realized_row_flags_agree_with_requested_shifts_and_summary():
    result = _active()
    original = result.realized.to_report(result.constraints)
    for key in ('realized', 'realized_same_shift', 'realized_other_shift'):
        report = copy.deepcopy(original)
        report['records'][0][key] = not report['records'][0][key]
        with pytest.raises(ValueError):
            s.dumps_report_json(report)
    report = copy.deepcopy(original)
    report['summary']['n_realized'] += 1
    with pytest.raises(ValueError):
        s.dumps_report_json(report)


def test_raw_numerical_arrays_do_not_avoid_strict_json_traversal():
    for value in (np.array(math.inf), np.array(-math.inf), np.array(math.nan)):
        with pytest.raises(ValueError):
            s.dumps_report_json({'nested': value})
    if type(np.longdouble(1.).item()) is not float:
        with pytest.raises((ValueError, TypeError)):
            s.dumps_report_json({'nested': np.longdouble(math.inf)})


def test_extracted_rows_retain_their_identity_and_local_reason_ownership():
    fit, obs = _fit()
    row = fit.to_records(obs)[1]
    with pytest.raises(ValueError):
        s.dumps_report_json(dict(row, row_id='stale'))
    report = fit.to_report(obs)
    # A field named "iteration" does not make the summary a history owner.
    report['summary'].update(iteration=1, unavailable_diagnostics={'/other': REASON})
    with pytest.raises(ValueError):
        s.dumps_report_json(report)


def test_summary_signs_and_path_flags_remain_consistent_in_plain_reports():
    original = _active().to_report()
    flag = 'ever_fit_active_offsets_unidentified_by_data'
    for section, key, wrong in (
        ('summary', 'rms_residual_all', -1.),
        ('summary', 'cycle_length', '1'),
        ('path_summary', flag, not original['path_summary'][flag]),
    ):
        report = copy.deepcopy(original)
        report[section][key] = wrong
        with pytest.raises(ValueError):
            s.dumps_report_json(report)
    for name in ('weighted_rmse', 'weighted_l2', 'rmse', 'mae'):
        report = copy.deepcopy(original)
        report['fit']['edge_diagnostics'][name] = -1.
        with pytest.raises(ValueError):
            s.dumps_report_json(report)
