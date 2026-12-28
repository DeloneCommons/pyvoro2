"""Implications that survive projection, including standalone row records."""

import copy
import json
import sys
import warnings
from dataclasses import replace

import numpy as np
import pytest

from pyvoro2.inverse import separator as s
from pyvoro2.planar import Box, RectangularCell


M = sys.float_info.max
REASON = 'out_of_binary64_range'
BOX = Box(((-3., 4.), (-1., 1.)))
POINTS = [(0., 0.), (.5, 0.)]
WIDE = [2**80 + 1, 2**65 + 7]


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    original = np.geterr()
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        expected = np.geterr()
        yield
        assert np.geterr() == expected
    assert np.geterr() == original


def _reject(tmp_path, value):
    # All mutations are valid finite JSON. Only the scientific contradiction
    # or the malformed local structure should cause the rejection.
    json.dumps(value, allow_nan=False)
    path = tmp_path / 'keep.json'
    path.write_bytes(b'keep this report\n')
    with pytest.raises(ValueError):
        s.write_report_json(value, path)
    assert path.read_bytes() == b'keep this report\n'
    with pytest.raises(ValueError):
        s.dumps_report_json(value)


def _accept(tmp_path, value):
    expected = json.loads(json.dumps(value, allow_nan=False))
    assert json.loads(s.dumps_report_json(value)) == expected
    path = tmp_path / 'out.json'
    s.write_report_json(value, path)
    assert json.loads(path.read_text(encoding='utf-8')) == expected


def _active(rows=((0, 1, .5),), *, points=POINTS, **kwargs):
    return s.solve_self_consistent_power_weights(
        points, rows, domain=BOX, return_history=True, return_boundary_measure=True,
        connectivity_check='none', **kwargs,
    )


def _fixed(points, rows, **kwargs):
    obs = s.resolve_separator_observations(points, rows, **kwargs)
    return s.fit_weights_from_separators(points, obs).to_report(obs)


def _set_column(payload, key, k, value):
    row = payload['fit_records'][k]
    row[key] = payload['edge_diagnostics'][key][k] = value
    if value is None:
        row.setdefault('unavailable_diagnostics', {})['/' + key] = REASON
        owner = payload.setdefault('unavailable_diagnostics', {})
        owner[f'/edge_diagnostics/{key}/{k}'] = REASON


@pytest.mark.parametrize('bad', [None, 1.])
def test_one_row_weighted_norm_and_mean_must_agree(tmp_path, bad):
    report = _fixed(POINTS, [(0, 1, .5)])
    assert report['edge_diagnostics']['weighted_rmse'] == 0.
    report['edge_diagnostics']['weighted_l2'] = bad
    if bad is None:
        report['unavailable_diagnostics'] = {'/edge_diagnostics/weighted_l2': REASON}
    _reject(tmp_path, report)


def test_one_unit_confidence_row_cannot_lose_both_weighted_summaries(tmp_path):
    report = _fixed(POINTS, [(0, 1, .5)], confidence=[1.])
    assert report['fit_records'][0]['residual'] == 0.
    report['unavailable_diagnostics'] = {}
    for key in ('weighted_l2', 'weighted_rmse'):
        report['edge_diagnostics'][key] = None
        report['unavailable_diagnostics']['/edge_diagnostics/' + key] = REASON
    _reject(tmp_path, report)


def test_one_missing_algebraic_residual_cannot_have_two_finite_means(tmp_path):
    report = _fixed(POINTS, [(0, 1, .5)])
    row = report['fit_records'][0]
    row['algebraic_residual'] = report['edge_diagnostics']['residual'][0] = None
    row['unavailable_diagnostics'] = {'/algebraic_residual': REASON}
    report['unavailable_diagnostics'] = {'/edge_diagnostics/residual/0': REASON}
    _reject(tmp_path, report)


@pytest.mark.parametrize('name', ['mae', 'rmse'])
def test_one_algebraic_error_outside_range_precludes_either_mean(tmp_path, name):
    # At unit spacing the algebraic error is 2*M - 1.
    report = _fixed([(0., 0.), (1., 0.)], [(0, 1, M)], confidence=[0.])
    _accept(tmp_path, report)
    edge = report['edge_diagnostics']
    assert edge['residual'] == [None] and edge[name] is None
    edge[name] = 0.
    del report['unavailable_diagnostics']['/edge_diagnostics/' + name]
    _reject(tmp_path, report)


def test_one_measurement_outside_range_precludes_finite_rms(tmp_path):
    # M + 1/2 is outside range even though the weighted norm is zero.
    report = _fixed(POINTS, [(0, 1, -M)], confidence=[0.])
    _accept(tmp_path, report)
    assert report['fit_records'][0]['residual'] is None
    assert report['edge_diagnostics']['weighted_l2'] == 0.
    report['summary']['rms_residual'] = 0.
    del report['unavailable_diagnostics']['/summary/rms_residual']
    _reject(tmp_path, report)


def test_history_rms_requires_maximum_only_for_one_known_candidate(tmp_path):
    report = _active().to_report()
    step = report['history'][0]
    assert step['rms_residual_all'] == 0.
    step['max_residual_all'] = None
    step['unavailable_diagnostics'] = {'/max_residual_all': REASON}
    _accept(tmp_path, step)  # A standalone step omits the candidate count.
    _reject(tmp_path, report)


def test_history_can_have_finite_rms_with_one_active_of_two_candidates(tmp_path):
    report = _active(
        [(0, 1, .5), (0, 1, -M)], confidence=[1., 0.], active0=[True, False],
    ).to_report()
    step = report['history'][0]
    assert step['n_active_fit'] == 1
    assert step['max_residual_all'] is None and step['rms_residual_all'] is not None
    _accept(tmp_path, report)
    _accept(tmp_path, step)


def test_finite_history_maximum_requires_an_available_rms(tmp_path):
    report = _active().to_report()
    step = report['history'][0]
    assert step['max_residual_all'] == 0.
    step['rms_residual_all'] = None
    step['unavailable_diagnostics'] = {'/rms_residual_all': REASON}
    _reject(tmp_path, report)
    _reject(tmp_path, step)


@pytest.mark.parametrize('bad', [None, 1.])
@pytest.mark.parametrize('overflow', [False, True])
def test_zero_confidence_requires_zero_edge_weight(tmp_path, overflow, bad):
    if overflow:
        report = _fixed([(0., 0.), (2.**-530, 0.)], [(0, 1, .5)], confidence=[0.])
        assert report['edge_diagnostics']['alpha'] == [None]
        k = 0
    else:
        report = _fixed(
            [(0., 0.), (1., 0.)], [(0, 1, .5), (0, 1, M)], confidence=[1., 0.],
        )
        k = 1
    _accept(tmp_path, report)
    assert report['edge_diagnostics']['edge_weight'][k] == 0.
    _set_column(report, 'edge_weight', k, bad)
    _reject(tmp_path, report)


@pytest.mark.parametrize('key, value', [
    ('alpha', -1.), ('alpha', 0.), ('beta', -1.), ('beta', 0.), ('edge_weight', -1.),
])
def test_signed_coefficients_are_checked_even_in_isolated_rows(tmp_path, key, value):
    report = _fixed(POINTS, [(0, 1, .5)])
    _set_column(report, key, 0, value)
    _reject(tmp_path, report)
    _reject(tmp_path, report['fit_records'][0])


@pytest.mark.parametrize('missing', [False, True])
def test_full_selection_repeats_the_fit_summaries(tmp_path, missing):
    report = _active(
        [(0, 1, .25), (0, 1, -M if missing else .75)],
        confidence=[1., 0. if missing else 1.],
    ).to_report()
    assert report['summary']['n_active_final'] == 2
    assert report['summary']['rms_residual_all'] == (
        report['fit']['summary']['rms_residual']
    )
    if missing:
        assert report['summary']['max_residual_all'] is None
        report['summary']['rms_residual_all'] = None
        report['unavailable_diagnostics']['/summary/rms_residual_all'] = REASON
    else:
        report['summary']['rms_residual_all'] /= 2.
    _reject(tmp_path, report)


@pytest.mark.parametrize('name', [
    'last_realized_iter', 'first_realized_iter',
    'toggle_count', 'realized_toggle_count',
])
def test_terminal_counters_cannot_exceed_evaluations(tmp_path, name):
    result = _active(active0=[False], options=s.ActiveSetOptions(max_iter=1))
    report = result.to_report()
    assert report['history'][0]['iteration'] == 1
    assert report['diagnostics'] == report['marginal_records']
    for section in ('diagnostics', 'marginal_records'):
        report[section][0][name] = 2
    _reject(tmp_path, report)


@pytest.mark.parametrize('change', [
    {'row_id': 'invented'}, {'site_j': '1'}, {'site_i': -1},
    {'constraint_index': -1}, {'shift': [0]}, {'shift': [False, 0]},
    {'realized_shifts': [[0, 0, 0]]}, {'realized_shifts': [['0', 0]]},
    {'realized': False}, {'realized_same_shift': False},
    {'realized_other_shift': True}, {'boundary_measure': -1.},
    {'boundary_measure': '1.25'},
    {'realized': False, 'realized_same_shift': False, 'realized_shifts': []},
])
def test_extracted_realized_rows_remain_checkable(tmp_path, change):
    result = _active()
    row = result.realized.to_records(result.constraints)[0]
    _accept(tmp_path, row)
    _reject(tmp_path, dict(row, **change))


def test_negative_measures_fail_on_each_owner(tmp_path):
    report = _active(points=POINTS + [(0., .5)]).to_report()
    realized = report['realized']
    observed = realized['records'][0]
    observed['boundary_measure'] = report['diagnostics'][0]['boundary_measure'] = -1.
    for payload in (report, realized, observed, report['diagnostics'][0]):
        _reject(tmp_path, payload)
    observed['boundary_measure'] = report['diagnostics'][0]['boundary_measure'] = 1.25
    _accept(tmp_path, report)
    unobserved = realized['unaccounted_pairs'][0]
    unobserved['boundary_measure'] = -1.
    for payload in (report, realized, unobserved):
        _reject(tmp_path, payload)


@pytest.mark.parametrize('owner', ['fit', 'realized', 'unaccounted', 'graph'])
def test_impossible_indices_fail_with_known_site_bounds(tmp_path, owner):
    if owner in ('realized', 'unaccounted'):
        report = _active(points=POINTS + [(0., .5)]).to_report()['realized']
        key = 'records' if owner == 'realized' else 'unaccounted_pairs'
        report[key][0]['site_j'] = 999
    else:
        report = _fixed(POINTS, [(0, 1, .5)])
        if owner == 'fit':
            for key in ('constraints', 'fit_records'):
                report[key][0]['site_j'] = 999
        else:
            graph = report['connectivity']['candidate_graph']
            graph['connected_components'][0][1] = 999
    _reject(tmp_path, report)


def test_conflict_rows_are_local_even_when_site_ids_are_wide(tmp_path):
    obs = s.resolve_separator_observations(
        POINTS, [(0, 1, .5), (1, 0, .5)], ids=WIDE,
    )
    fit = s.fit_weights_from_separators(
        POINTS, obs, model=s.FitModel(feasible=s.FixedValue(.3)), solver='admm',
    )
    for use_ids in (False, True):
        report = fit.to_report(obs, use_ids=use_ids)
        _accept(tmp_path, report)
        term = report['conflict']['terms'][1]
        term['constraint_index'] = 999
        for indices in (
            report['summary']['conflicting_constraint_indices'],
            report['conflict']['constraint_indices'],
        ):
            indices[1] = 999
        _reject(tmp_path, report)


def test_bound_numeric_strings_do_not_disappear_in_projection(tmp_path):
    result = _active(return_tessellation_diagnostics=True)
    obs, fit = result.constraints, result.fit
    with pytest.raises(ValueError):
        replace(fit, n_iter='1').to_report(obs)
    with pytest.raises(ValueError):
        replace(result, n_outer_iter='1').to_report()
    with pytest.raises(ValueError):
        altered = replace(result.tessellation_diagnostics, area_ratio='1')
        replace(result.realized, tessellation_diagnostics=altered).to_report(obs)
    report = result.to_report()
    report['fit']['summary']['n_iter'] = '1'
    _reject(tmp_path, report)


def test_isolated_periodic_rows_and_wide_external_ids_are_valid(tmp_path):
    domain = RectangularCell(((0., 2.), (0., 2.)), periodic=(True, False))
    points = [(.25, .25), (1.25, 1.25)]
    obs = s.resolve_separator_observations(
        points, [(1, 0, .5, (1, 0)), (0, 1, .5, (0, 0))], ids=WIDE, domain=domain,
    )
    result = s.solve_self_consistent_power_weights(
        points, obs, domain=domain, return_history=True,
    )
    for use_ids in (False, True):
        report = result.to_report(use_ids=use_ids)
        _accept(tmp_path, report)
        for group in (
            report['fit']['fit_records'], report['diagnostics'],
            report['realized']['records'], report['history'],
        ):
            for row in group:
                _accept(tmp_path, row)
        actual = report['realized']['records']
        assert actual[0]['shift'] == [1, 0]
        assert actual[0]['site_i'] == (WIDE[1] if use_ids else 1)
        assert actual[0]['boundary_measure'] is None
        _accept(tmp_path, list(reversed(copy.deepcopy(actual))))


def test_malformed_bound_measures_and_metadata_fail_before_coercion():
    result = _active(points=POINTS + [(0., .5)])
    realized = result.realized
    with pytest.raises(ValueError):
        replace(realized, boundary_measure=np.array(['1.25'])).to_records(
            result.constraints,
        )
    pair = realized.unaccounted_pairs[0]
    with pytest.raises(ValueError):
        replace(pair, boundary_measure=-1.).to_record()
    with pytest.raises(ValueError):
        replace(pair, site_i='0').to_record()
    with pytest.raises(ValueError):
        replace(pair, realized_shifts=(('0', 0),)).to_record()


@pytest.mark.parametrize('bad', [
    {'n_points': '2'}, {'isolated_points': ('0',)}, {'fully_connected': '1'},
])
def test_graph_metadata_rejects_numeric_strings_before_projection(bad):
    obs = s.resolve_separator_observations(POINTS, [(0, 1, .5)], ids=WIDE)
    fit = s.fit_weights_from_separators(POINTS, obs)
    graph = replace(fit.connectivity.candidate_graph, **bad)
    changed = replace(fit.connectivity, candidate_graph=graph)
    with pytest.raises(ValueError):
        replace(fit, connectivity=changed).to_report(obs, use_ids=True)


def test_unbound_reports_cannot_assume_a_namespace_for_site_labels(tmp_path):
    from dataclasses import fields

    obs = s.resolve_separator_observations(POINTS, [(0, 1, .5)], ids=WIDE)
    unbound = type(obs)(**{f.name: getattr(obs, f.name) for f in fields(obs)})
    fit = s.build_power_fit_result(s.build_power_fit_problem(unbound), [0., 0.])
    payload = fit.to_report(unbound, use_ids=True)
    assert payload['source']['binding'] == 'unbound'
    assert payload['constraints'][0]['site_i'] == WIDE[0]
    _accept(tmp_path, payload)


def test_extracted_source_and_conflict_rows_reject_numeric_strings(tmp_path):
    obs = s.resolve_separator_observations(
        POINTS, [(0, 1, .5), (1, 0, .5)], ids=WIDE,
    )
    fit = s.fit_weights_from_separators(
        POINTS, obs, model=s.FitModel(feasible=s.FixedValue(.3)), solver='admm',
    )
    source, term = obs.to_records(use_ids=True)[0], fit.conflict.to_records(ids=WIDE)[0]
    for row in (source, term):
        _accept(tmp_path, row)
        _reject(tmp_path, dict(row, site_i='0'))
        _reject(tmp_path, dict(row, constraint_index='0'))
    _reject(tmp_path, dict(source, target_fraction='.5'))
    _reject(tmp_path, dict(term, bound_value='0'))


def test_public_outer_counters_accept_numpy_scalars_and_keep_bool_distinct(tmp_path):
    result = _active()
    rebuilt = replace(
        result, n_outer_iter=np.int64(result.n_outer_iter),
        converged=np.bool_(result.converged),
    )
    assert rebuilt.to_report() == result.to_report()
    with pytest.raises(ValueError):
        replace(result, converged=int(result.converged))
    report = result.to_report()
    report['summary']['converged'] = '1'
    _reject(tmp_path, report)


@pytest.mark.parametrize('key', ['constraint_index', 'site_i', 'site_j', 'bound_value'])
def test_public_certificate_rows_validate_operands_before_conversion(key):
    term = s.HardConstraintConflictTerm(0, 0, 1, '>=', .5)
    assert term.to_record(ids=WIDE)['site_i'] == WIDE[0]
    with pytest.raises(ValueError):
        replace(term, **{key: str(getattr(term, key))}).to_record()


@pytest.mark.parametrize('key', ['empty_ids', 'missing_ids'])
def test_tessellation_uses_backend_indices_with_external_pair_labels(tmp_path, key):
    obs = s.resolve_separator_observations(POINTS, [(0, 1, .5)], ids=WIDE, domain=BOX)
    result = _active(obs, return_tessellation_diagnostics=True)
    report = result.realized.to_report(result.constraints, use_ids=True)
    assert report['records'][0]['site_i'] == WIDE[0]
    _accept(tmp_path, report)
    report['tessellation_diagnostics'][key] = [999]
    _reject(tmp_path, report)
