"""Planar range regressions on real fit, relaxation and realization paths."""

import copy
import json
import math
import pickle
import sys
import warnings
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as Q

import numpy as np
import pytest

from pyvoro2.inverse import separator as s
from pyvoro2.planar import Box


M = sys.float_info.max
LIMIT = Q.from_float(M)
REASON = 'out_of_binary64_range'
BOX = Box(((-3., 4.), (-1., 1.)))
SCHEMA = {'name': 'pyvoro2.inverse.separator.report', 'version': 4}


@pytest.fixture(params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    original = np.geterr()
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        expected = np.geterr()
        yield
        assert np.geterr() == expected
    assert np.geterr() == original


def _solve(points, rows, confidence, mask, *, history=True, **kwargs):
    return s.solve_self_consistent_power_weights(
        points, rows, confidence=confidence, active0=[x == '1' for x in mask],
        domain=BOX, return_history=history, connectivity_check='none', **kwargs,
    )


def _summary(obs, weights):
    residuals = []
    for i, j, d2, t in zip(obs.i, obs.j, obs.distance2, obs.target):
        alpha = Q.from_float(.5 / float(d2))
        left = Q.from_float(float(weights[i]))
        right = Q.from_float(float(weights[j]))
        residuals.append(Q(1, 2) + alpha * (left - right) - Q.from_float(float(t)))
    n = len(residuals) or 1
    total = sum((r*r for r in residuals), Q())
    maximum = max(map(abs, residuals), default=Q())
    rms = None
    if total <= n * LIMIT**2:
        with localcontext() as ctx:
            ctx.prec = 100
            mean = Decimal(total.numerator) / Decimal(total.denominator * n)
            rms = float(mean.sqrt())
    return rms, float(maximum) if maximum <= LIMIT else None


def _check_final(result):
    fit = result.fit
    assert result.final_state_available
    assert result.realized is not None
    assert fit.status == 'optimal' and fit.converged
    assert (result.rms_residual_all, result.max_residual_all) == _summary(
        result.constraints, fit.weights,
    )
    selected = result.constraints.subset(result.active_mask)
    assert (fit.rms_residual, fit.max_residual) == _summary(selected, fit.weights)
    for name in ('predicted', 'predicted_fraction', 'predicted_position', 'residuals'):
        diag = result.diagnostics
        np.testing.assert_array_equal(
            getattr(diag, name)[result.active_mask], getattr(fit, name),
        )
        np.testing.assert_array_equal(
            diag.diagnostic_masks[name][result.active_mask], fit.diagnostic_masks[name],
        )


def _check_json(result, tmp_path):
    payload = result.to_report()
    assert payload['schema'] == payload['fit']['schema'] == SCHEMA
    if result.realized is not None:
        assert payload['realized']['schema'] == SCHEMA
        assert payload['realized'] == result.realized.to_report(result.constraints)
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert json.loads(s.dumps_report_json(payload)) == payload
    path = tmp_path / 'active.json'
    s.write_report_json(payload, path)
    assert json.loads(path.read_text(encoding='utf-8')) == payload
    if result.diagnostics is not None:
        rows = result.to_records()
        assert rows == result.diagnostics.to_records()
        assert json.loads(json.dumps(rows, allow_nan=False)) == payload['diagnostics']
    return payload


def _crossing(d=.5, order=(0, 1, 2, 3), *, history=True):
    rows = [(0, 2, -M if d == .5 else .5), (0, 1, .5), (1, 2, .5), (0, 1, M)]
    return _solve(
        [(0., 0.), (d, 0.), (2*d, 0.)],
        [rows[k] for k in order], [[0., 1., 1., 0.][k] for k in order],
        ''.join('1110'[k] for k in order), history=history,
        options=s.ActiveSetOptions(max_iter=4, drop_after=1),
        return_boundary_measure=True,
    )


@pytest.mark.parametrize('d', [.5, 1.])
def test_mask_change_selects_local_rows_and_preserves_marginals(policy, tmp_path, d):
    result = _crossing(d)
    assert result.active_mask.tolist() == [False, True, True, True]
    assert result.marginal_constraints == (0, 3)
    assert result.history[0].n_active_fit == result.history[0].n_active == 3
    assert result.history[0].n_added == result.history[0].n_removed == 1
    _check_final(result)
    assert result.fit.max_residual == M
    payload = _check_json(result, tmp_path)
    rows = payload['diagnostics']
    inner = payload['fit']
    row_ids = payload['observation_set']['row_ids']
    assert [row['row_id'] for row in rows] == row_ids
    assert inner['observation_set']['row_ids'] == row_ids[1:]
    assert inner['fit_records'][2]['row_id'] == row_ids[3]
    assert inner['fit_records'][2]['constraint_index'] == 2
    assert rows[3]['constraint_index'] == 3
    assert payload['marginal_records'] == [rows[0], rows[3]]
    assert rows[0]['boundary_measure'] is None
    assert rows[3]['boundary_measure'] == pytest.approx(2.)
    if d == .5:
        assert result.max_residual_all is None
        assert result.unavailable_diagnostics == {'/max_residual_all': REASON}
        assert result.diagnostics.residuals[0] == math.inf
        assert result.diagnostics.unavailable_diagnostics == {'/residuals/0': REASON}
        assert payload['unavailable_diagnostics'] == {
            '/summary/max_residual_all': REASON,
        }
        assert rows[0]['residual'] is None
        assert rows[0]['unavailable_diagnostics'] == {'/residual': REASON}
        assert 'unavailable_diagnostics' not in inner
    else:
        assert result.max_residual_all == M
        assert 'unavailable_diagnostics' not in payload
        assert inner['edge_diagnostics']['mae'] == float((2*LIMIT - 1) / 3)
        assert inner['edge_diagnostics']['rmse'] is None
        assert inner['unavailable_diagnostics'] == {
            '/edge_diagnostics/z_obs/2': REASON,
            '/edge_diagnostics/residual/2': REASON,
            '/edge_diagnostics/rmse': REASON,
        }
        assert inner['fit_records'][2]['unavailable_diagnostics'] == {
            '/z_obs': REASON, '/algebraic_residual': REASON,
        }
        assert rows[3]['residual'] == inner['fit_records'][2]['residual'] == -M


def _relaxed(relax=.25, history=True):
    return _solve(
        [(0., 0.), (.5, 0.)], [(0, 1, -M), (0, 1, -.5)], [0., 1.], '10',
        options=s.ActiveSetOptions(relax=relax, max_iter=2), history=history,
    )


def test_history_uses_each_relaxed_vector_before_the_final_refit(policy, tmp_path):
    result = _relaxed()
    _check_final(result)
    assert result.termination == 'max_outer_iter'
    assert result.fit.weights.tolist() == [-.25, .25]
    assert result.max_residual_all == M
    assert not result.unavailable_diagnostics
    payload = _check_json(result, tmp_path)
    assert 'unavailable_diagnostics' not in payload
    assert [h.n_active_fit for h in result.history] == [1, 2]
    assert [h.n_active for h in result.history] == [2, 2]
    for k, weights in enumerate(([0., 0.], [-.0625, .0625])):
        step = result.history[k]
        assert (step.rms_residual_all, step.max_residual_all) == _summary(
            result.constraints, weights,
        )
        assert step.unavailable_diagnostics == {'/max_residual_all': REASON}
        row = payload['history'][k]
        assert row['max_residual_all'] is None
        assert row['unavailable_diagnostics'] == step.unavailable_diagnostics
    assert result.history[1].weight_step_norm == pytest.approx(math.sqrt(2.) / 16.)
    assert _relaxed(1.).history[1].max_residual_all == M


def test_inactive_row_does_not_discard_real_geometry_or_weights(policy, tmp_path):
    result = _solve(
        [(0., 0.), (.5, 0.)], [(0, 1, -M)], [0.], '0',
        model=s.FitModel(regularization=s.L2Regularization(1., [2.**970, 0.])),
        options=s.ActiveSetOptions(max_iter=1), return_cells=True,
    )
    _check_final(result)
    assert result.fit.weights.tolist() == [2.**970, 0.]
    assert result.active_mask.tolist() == [False]
    assert result.realized.cells is not None
    assert result.fit.max_residual == result.fit.rms_residual == 0.
    assert result.rms_residual_all is result.max_residual_all is None
    assert result.unavailable_diagnostics == {
        '/rms_residual_all': REASON, '/max_residual_all': REASON,
    }
    payload = _check_json(result, tmp_path)
    assert payload['availability']['weights']
    assert payload['history'][0]['unavailable_diagnostics'] == (
        result.unavailable_diagnostics
    )
    assert payload['diagnostics'][0]['unavailable_diagnostics'] == {
        '/residual': REASON,
    }


@pytest.mark.parametrize('d', [.5, 1.])
def test_contradictory_mandatory_refit_remains_infeasible(policy, tmp_path, d):
    result = _solve(
        [(0., 0.), (d, 0.)], [(0, 1, .5), (1, 0, -M)], [2., 0.], '00',
        options=s.ActiveSetOptions(max_iter=1), fit_solver='admm',
        model=s.FitModel(feasible=s.FixedValue(.3)),
        return_cells=True, return_boundary_measure=True,
        return_tessellation_diagnostics=True,
    )
    assert result.termination == 'max_outer_iter'
    assert result.fit.status == 'infeasible_hard_constraints'
    assert result.active_mask.tolist() == [True, True]
    assert not result.final_state_available
    assert result.fit.weights is result.fit.radii is result.fit.objective is None
    assert result.realized is result.diagnostics is result.to_records() is None
    assert result.tessellation_diagnostics is None
    assert result.max_residual_all is result.rms_residual_all is None
    assert not result.unavailable_diagnostics
    assert result.history[0].n_active_fit == 0 and result.history[0].n_active == 2
    payload = _check_json(result, tmp_path)
    assert 'unavailable_diagnostics' not in payload
    assert payload['marginal_records'] is None
    step = payload['history'][0]
    assert step['unavailable_diagnostics'] == {'/max_residual_all': REASON}
    assert math.isfinite(step['rms_residual_all'])
    inner = payload['fit']
    assert inner['edge_diagnostics']['residual'] is None
    row = inner['fit_records'][1]
    assert row['predicted'] is row['residual'] is row['algebraic_residual'] is None
    if d == 1.:
        assert inner['unavailable_diagnostics'] == {'/edge_diagnostics/z_obs/1': REASON}
        assert row['unavailable_diagnostics'] == {'/z_obs': REASON}
    else:
        assert 'unavailable_diagnostics' not in inner
        assert 'unavailable_diagnostics' not in row


def test_reordered_crossing_and_absent_history(tmp_path):
    result = _crossing(order=(3, 0, 2, 1), history=False)
    assert result.history is None
    assert result.active_mask.tolist() == [True, False, True, True]
    payload = _check_json(result, tmp_path)
    assert payload['history'] is None
    assert result.diagnostics.unavailable_diagnostics == {'/residuals/1': REASON}
    assert payload['marginal_records'] == payload['diagnostics'][:2]
    assert payload['diagnostics'][1]['unavailable_diagnostics'] == {'/residual': REASON}


def test_copies_preserve_source_masks_steps_and_immutable_data():
    result = _crossing()
    for rebuilt in (replace(result), copy.copy(result), copy.deepcopy(result),
                    pickle.loads(pickle.dumps(result))):
        assert rebuilt.to_report() == result.to_report()
        for array in (
            rebuilt.active_mask, rebuilt.diagnostics.active,
            rebuilt.diagnostics.residuals, rebuilt.realized.realized,
            rebuilt.diagnostics.diagnostic_masks['residuals'],
        ):
            with pytest.raises(ValueError):
                array.setflags(write=True)
        with pytest.raises(TypeError):
            rebuilt.history[0].unavailable_diagnostics['/max_residual_all'] = 'fake'
        with pytest.raises(ValueError):
            replace(rebuilt, max_residual_all=M)
        with pytest.raises(ValueError):
            replace(rebuilt.diagnostics, residuals=-rebuilt.diagnostics.residuals)


def test_wrong_history_and_matching_counts_cannot_substitute_for_evaluation():
    result = _relaxed()
    first, second = result.history
    for changes in (
        {'max_residual_all': M}, {'rms_residual_all': None},
        {'iteration': 2}, {'n_active_fit': 2}, {'n_active': 1},
        {'weight_step_norm': 10.},
    ):
        with pytest.raises(ValueError):
            replace(result, history=(replace(first, **changes), second)).to_report()
    for history in ((second, first), (first,), _relaxed(.125).history):
        with pytest.raises(ValueError):
            replace(result, history=history).to_report()

    other = _crossing(order=(1, 0, 2, 3))
    with pytest.raises(ValueError):
        replace(_crossing(), history=other.history).to_report()


def test_bound_records_reject_stale_projections_even_if_the_fit_is_intact():
    for key in ('active', 'residuals', 'predicted'):
        result = _crossing()
        damaged = getattr(result.diagnostics, key).copy()
        damaged[0] = 1.
        object.__setattr__(result.diagnostics, key, damaged)
        with pytest.raises(ValueError):
            result.to_records()
        with pytest.raises(ValueError):
            result.to_report()

    result = _relaxed()
    object.__setattr__(result.history[0], 'max_residual_all', M)
    with pytest.raises(ValueError):
        result.to_report()


@pytest.mark.parametrize('name', ['active', 'marginal', 'toggle_count', 'status'])
def test_standalone_candidate_records_reject_substituted_row_roles(name):
    pair = _crossing().diagnostics
    wrong = getattr(pair, name)[::-1]
    if name == 'marginal':
        wrong = ~pair.marginal
    elif name == 'toggle_count':
        wrong = pair.toggle_count + 1
    with pytest.raises(ValueError):
        replace(pair, **{name: wrong}).to_records()
    object.__setattr__(pair, name, wrong)
    with pytest.raises(ValueError):
        pair.to_records()


def test_candidate_masks_are_owned_without_freezing_the_input():
    mask = np.array([True, False])
    result = s.solve_self_consistent_power_weights(
        [(0., 0.), (.5, 0.)], [(0, 1, -M), (0, 1, -.5)], domain=BOX,
        confidence=[0., 1.], active0=mask, connectivity_check='none',
        options=s.ActiveSetOptions(relax=.25, max_iter=2), return_history=True,
    )
    assert mask.flags.writeable and mask.tolist() == [True, False]
    mask[:] = False
    for value in (result.path, copy.deepcopy(result.path),
                  pickle.loads(pickle.dumps(result.path))):
        assert value.active_mask.tolist() == [True, True]
        with pytest.raises(ValueError):
            value.active_mask.setflags(write=True)
        with pytest.raises(ValueError):
            replace(value, active_mask=mask)


def test_reconstructed_history_owns_its_sequence_and_path_summary():
    result = _crossing()
    for owner in (result, result.path):
        rows = list(owner.history)
        rebuilt = replace(owner, history=rows)
        rows.pop()
        assert rebuilt.history == result.history
    field = 'ever_fit_active_offsets_unidentified_by_data'
    summary = result.path.summary
    wrong = replace(summary, **{field: not getattr(summary, field)})
    with pytest.raises(ValueError):
        replace(result.path, summary=wrong)
    with pytest.raises(ValueError):
        replace(result, path_summary=wrong)
    with pytest.raises(ValueError):
        replace(result, cycle_length=1)


@pytest.mark.parametrize('bad', [math.inf, -math.inf, math.nan])
def test_requested_realized_measure_cannot_be_lost_during_record_export(bad):
    result = _crossing()
    realized = result.realized
    values = realized.boundary_measure.copy()
    assert math.isnan(values[0]) and math.isfinite(values[1])
    values[1] = bad
    with pytest.raises(ValueError):
        replace(realized, boundary_measure=values).to_records(result.constraints)
