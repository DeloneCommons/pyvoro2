"""Report inputs must retain missingness until checked against their evidence."""
import copy
from dataclasses import fields, replace
import json
import pickle

import numpy as np
import pytest

from pyvoro2 import planar
from pyvoro2.inverse import separator as sep


P = [[.25, .5], [.75, .5]]
BOX = planar.Box(((0., 1.),) * 2)
IDS = [2**53 + 1, 2**80 + 3]


@pytest.fixture(params=[.25, .75])
def active(request):
    obs = sep.resolve_separator_observations(
        P, [(0, 1, request.param), (0, 1, .5)], domain=BOX,
        confidence=[1., 0.], ids=IDS,
    )
    result = sep.solve_self_consistent_power_weights(
        P, obs, domain=BOX, active0=[True, False], return_boundary_measure=True,
        return_history=True, return_tessellation_diagnostics=True,
        options=sep.ActiveSetOptions(max_iter=1, add_after=2),
    )
    assert result.active_mask.tolist() == [True, False]
    assert result.fit.predicted.tolist() == [request.param]
    return result


def missing(value):
    array = np.ma.array(value, mask=False, copy=True)
    array.mask.flat[-1] = True
    return array


def test_replacement_checks_matching_storage_including_inactive_rows(active):
    selected = active.constraints.subset(active.active_mask)
    fit = active.fit
    for owner in (fit, fit.edge_diagnostics, fit.state, fit.observation_view(selected),
                  active, active.path, active.realized, active.diagnostics,
                  active.realized.geometry, active.realized.requested_image_matching):
        columns = {f.name: getattr(owner, f.name) for f in fields(owner)
                   if isinstance(getattr(owner, f.name), np.ndarray)}
        assert columns
        for name, value in columns.items():
            bad = missing(value)
            with pytest.raises(ValueError, match=name + '.*masked'):
                replace(owner, **{name: bad})
            assert bad.mask.flat[-1]
            np.testing.assert_array_equal(bad.data, value)
        for mask in (np.ma.nomask, False):
            clean = replace(owner, **{
                name: np.ma.array(value, mask=mask)
                for name, value in columns.items()
            })
            for name, value in columns.items():
                np.testing.assert_array_equal(getattr(clean, name), value)


@pytest.mark.parametrize('which,field', [
    ('fit', 'weight_shift'), ('fit', 'converged'), ('fit', 'rms_residual'),
    ('edge', 'weighted_rmse'), ('breakdown', 'total'), ('step', 'iteration'),
    ('step', 'weight_step_norm'), ('step', 'rms_residual_all'),
    ('summary', 'ever_unaccounted_pairs'), ('summary', 'n_iterations'),
    ('active', 'max_residual_all'), ('connectivity', 'offsets_identified_in_objective'),
])
def test_named_scalars_before_history_or_witness_comparison(active, which, field):
    owner = dict(fit=active.fit, edge=active.fit.edge_diagnostics,
                 breakdown=active.fit.objective_breakdown, step=active.history[0],
                 summary=active.path_summary, active=active,
                 connectivity=active.connectivity)[which]
    bad = missing(getattr(owner, field))
    with pytest.raises(ValueError, match=field + '.*masked'):
        replace(owner, **{field: bad})
    object.__setattr__(owner, field, bad)
    with pytest.raises(ValueError, match=field + '.*masked'):
        active.to_report()


@pytest.mark.parametrize('which,name', [
    ('fit', 'weights'), ('fit', 'target'), ('fit', 'used_shifts'),
    ('edge', 'residual'), ('realized', 'boundary_measure'), ('realized', 'realized'),
    ('rows', 'active'), ('rows', 'toggle_count'), ('rows', 'site_i'),
    ('active', 'active_mask'),
])
def test_recovered_data_checked_before_records_copy_and_reconstruction(
    active, which, name,
):
    owner = dict(
        fit=active.fit, edge=active.fit.edge_diagnostics,
        realized=active.realized, rows=active.diagnostics, active=active,
    )[which]
    value = missing(getattr(owner, name))
    object.__setattr__(owner, name, value)
    for operation in (active.to_records, active.to_report,
                      lambda: copy.copy(owner), lambda: copy.deepcopy(owner),
                      lambda: pickle.loads(pickle.dumps(owner))):
        with pytest.raises(ValueError, match=name + '.*masked'):
            operation()


def test_nested_shifts_and_exported_ids_are_always_checked(active):
    pair = sep.UnaccountedRealizedPair(0, 1, ((0, 0),))
    for owner in (pair, active.realized, active.diagnostics):
        with pytest.raises(ValueError, match='realized_shifts.*masked'):
            replace(owner, realized_shifts=missing(owner.realized_shifts))
    with pytest.raises(ValueError, match='boundary_measure.*masked'):
        replace(pair, boundary_measure=np.ma.masked)
    term = sep.HardConstraintConflictTerm(0, 0, 1, '<=', .125)
    conflict = sep.HardConstraintConflict((0, 1), (0, 1, 0), (term,), 'cycle')
    for export in (pair.to_record, active.realized.unaccounted_records,
                   active.diagnostics.to_records, term.to_record, conflict.to_records):
        with pytest.raises(ValueError, match='ids.*masked'):
            export(ids=missing(IDS))
        for mask in (np.ma.nomask, False):
            assert export(ids=np.ma.array(IDS, mask=mask)) == export(ids=IDS)


@pytest.mark.parametrize('hidden', [0., 1., np.ma.masked])
def test_missing_boundary_is_not_json_null_or_a_file_write(tmp_path, hidden):
    obs = sep.resolve_separator_observations(P, [(0, 1, .5)], domain=BOX)
    realized = sep.match_realized_pairs(
        P, domain=BOX, constraints=obs, weights=[0., 0.],
    )
    report = realized.to_report(obs)
    record = report['records'][0]
    assert record['boundary_measure'] is None
    assert json.loads(sep.dumps_report_json(report)) == report
    path = tmp_path / 'report.json'
    path.write_bytes(b'keep me')
    record['boundary_measure'] = hidden if hidden is np.ma.masked else missing(hidden)
    with pytest.raises(ValueError, match=r'records\[0\].boundary_measure.*masked'):
        sep.write_report_json(report, path)
    assert path.read_bytes() == b'keep me'
    with pytest.raises(ValueError, match='boundary_measure.*masked'):
        sep.dumps_report_json(report)
    record['boundary_measure'] = None
    sep.write_report_json(report, path)
    assert json.loads(path.read_text(encoding='utf-8')) == report


def test_identical_clean_v5_reports_and_v1_identity_after_restoration(active):
    report = active.to_report(use_ids=True)
    assert report['schema']['version'] == 5
    assert report['diagnostics'][1]['site_i'] == IDS[0]
    assert report['diagnostics'][1]['site_j'] == IDS[1]
    assert report['diagnostics'][1]['row_id'].startswith('pyvoro2-separator-row-v1:')
    for other in (copy.copy(active), copy.deepcopy(active),
                  pickle.loads(pickle.dumps(active))):
        restored = other.to_report(use_ids=True)
        assert json.loads(sep.dumps_report_json(restored)) == report
    for mask in (np.ma.nomask, False):
        nested = copy.deepcopy(report)
        nested['fit']['weights'] = np.ma.array(report['fit']['weights'], mask=mask)
        assert json.loads(sep.dumps_report_json(nested)) == report
    report['fit']['weights'] = missing(report['fit']['weights'])
    with pytest.raises(ValueError, match='weights.*masked'):
        sep.dumps_report_json(report)


def test_unavailable_range_and_no_state_are_distinct_from_masked_values():
    points = [(0., 0.), (1., 0.)]
    limit = np.finfo(float).max
    obs = sep.resolve_separator_observations(
        points, [(0, 1, .5), (0, 1, limit)], confidence=[1., 0.],
    )
    fit = sep.fit_weights_from_separators(points, obs)
    report = fit.to_report(obs)
    unavailable = report['fit_records'][1]
    assert unavailable['z_obs'] is None
    assert unavailable['unavailable_diagnostics']['/z_obs'] == 'out_of_binary64_range'
    assert json.loads(sep.dumps_report_json(report)) == report
    unavailable['z_obs'] = np.ma.masked
    with pytest.raises(ValueError, match='z_obs.*masked'):
        sep.dumps_report_json(report)
    with pytest.raises(ValueError, match='z_obs.*masked'):
        replace(fit.edge_diagnostics, z_obs=missing(fit.edge_diagnostics.z_obs))

    impossible = sep.resolve_separator_observations(
        points, [(0, 1, .5), (1, 0, .5)],
    )
    failed = sep.fit_weights_from_separators(
        points, impossible, model=sep.FitModel(feasible=sep.FixedValue(.3)),
        solver='admm',
    )
    report = failed.to_report(impossible)
    assert failed.is_infeasible and report['weights'] is None
    assert json.loads(sep.dumps_report_json(report)) == report
    for name in ('weights', 'radii', 'weight_shift', 'predicted', 'residuals'):
        with pytest.raises(ValueError, match=name + '.*masked'):
            replace(failed, **{name: np.ma.masked})
    report['weights'] = np.ma.masked
    with pytest.raises(ValueError, match='weights.*masked'):
        sep.dumps_report_json(report)


def test_conflict_projection_checks_recovered_terms_and_references():
    term = sep.HardConstraintConflictTerm(0, 0, 1, '<=', .125)
    conflict = sep.HardConstraintConflict((0, 1), (0, 1, 0), (term,), 'cycle')
    for owner in (term, conflict):
        for field in fields(owner):
            name = field.name
            value = getattr(owner, name)
            object.__setattr__(owner, name, missing(value))
            for operation in (conflict.to_records, lambda: copy.copy(conflict),
                              lambda: replace(conflict)):
                with pytest.raises(ValueError, match=name + '.*masked'):
                    operation()
            if owner is term:
                with pytest.raises(ValueError, match=name + '.*masked'):
                    term.to_record()
            object.__setattr__(owner, name, value)


def test_restoring_a_result_checks_saved_diagnostics_before_reuse(active):
    for owner, name, parent in (
        (active.connectivity, 'offsets_identified_in_objective', active),
        (active.fit.connectivity, 'candidate_offsets_identified_by_data', active.fit),
        (active.fit.objective_breakdown, 'penalty_terms', active.fit),
    ):
        value = getattr(owner, name)
        bad = missing(value) if name != 'penalty_terms' else (('penalty', missing(0.)),)
        object.__setattr__(owner, name, bad)
        for operation in (copy.copy, replace):
            with pytest.raises(ValueError, match=name + '.*masked'):
                operation(parent)
        object.__setattr__(owner, name, value)
