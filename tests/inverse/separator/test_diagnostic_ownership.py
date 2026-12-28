"""Diagnostic ownership, projection and association across reconstruction."""

import copy
import json
import math
import pickle
import sys
from dataclasses import replace

import numpy as np
import pytest

from pyvoro2.inverse import separator as s
from pyvoro2.inverse.separator import report


M = sys.float_info.max
REASON = 'out_of_binary64_range'


def _copies(value):
    yield copy.copy(value)
    yield copy.deepcopy(value)
    yield replace(value)
    yield pickle.loads(pickle.dumps(value))
    if hasattr(copy, 'replace'):
        yield copy.replace(value)


def _problem(d=1., targets=(.5, M), reverse=False):
    rows = [(0, 1, t) for t in targets]
    confidence = [1., 0.]
    if reverse:
        rows.reverse()
        confidence.reverse()
    obs = s.resolve_separator_observations(
        [(0., 0.), (d, 0.)], rows, confidence=confidence, ids=[48, 36]
    )
    return s.build_power_fit_problem(obs)


def _assert_locked(array):
    assert not array.flags.writeable
    with pytest.raises(ValueError):
        array.setflags(write=True)


def test_weights_and_projections_own_their_buffers_and_reject_edits():
    problem = _problem(.5, (.5, -M))
    candidate = np.zeros(2)
    result = s.build_power_fit_result(problem, candidate, canonicalize_gauge=False)
    view = result.observation_view(problem.constraints)
    assert candidate.flags.writeable
    candidate[0] = 4.
    for fit in _copies(result):
        assert fit.weights.tolist() == [0., 0.]
        assert fit.unavailable_diagnostics == {
            '/residuals/1': REASON, '/max_residual': REASON,
        }
        for field in ('weights', 'radii', 'target', 'used_shifts', 'predicted',
                      'predicted_fraction', 'predicted_position', 'residuals'):
            _assert_locked(getattr(fit, field))
        rebuilt = fit.observation_view(problem.constraints)
        assert rebuilt.predictions is fit.predicted
        assert rebuilt.residuals is fit.residuals
        assert rebuilt.diagnostic_masks['predictions'].tolist() == [True, True]
        assert rebuilt.diagnostic_masks['residuals'].tolist() == [True, False]
    for rebuilt in _copies(view):
        assert rebuilt.unavailable_diagnostics == view.unavailable_diagnostics
        _assert_locked(rebuilt.residuals)
        _assert_locked(rebuilt.diagnostic_masks['residuals'])
        with pytest.raises(TypeError):
            rebuilt.diagnostic_masks['residuals'] = np.ones(2, dtype=bool)
        with pytest.raises(TypeError):
            rebuilt.unavailable_diagnostics['/max_residual'] = 'fake'
        with pytest.raises(ValueError):
            replace(rebuilt, residuals=np.zeros(2))


def test_standalone_edges_and_algebraic_view_share_local_range_evidence():
    problem = _problem()
    fit = s.build_power_fit_result(problem, [0., 0.])
    edge = problem.edge_diagnostics([0., 0.])
    expected = {'/z_obs/1': REASON, '/residual/1': REASON, '/rmse': REASON}
    assert fit.algebraic.unavailable_diagnostics == expected
    assert fit.algebraic.diagnostic_masks['z_obs'].tolist() == [True, False]
    for value in (edge, fit.edge_diagnostics):
        for rebuilt in _copies(value):
            assert rebuilt.unavailable_diagnostics == expected
            for field, mask in rebuilt.diagnostic_masks.items():
                _assert_locked(mask)
                _assert_locked(getattr(rebuilt, field))
            assert rebuilt.diagnostic_masks['residual'].tolist() == [True, False]
            assert rebuilt.diagnostic_masks['z_fit'].tolist() == [True, True]
            with pytest.raises(ValueError):
                replace(rebuilt, z_obs=-rebuilt.z_obs)
            with pytest.raises(ValueError):
                replace(rebuilt, mae=None)


def test_stale_edges_rejected_even_for_equal_columns_and_equal_contrasts():
    problem = _problem()
    fit = s.build_power_fit_result(problem, [0., 0.])
    moved = s.resolve_separator_observations(
        [(1., 0.), (2., 0.)], [(0, 1, .5), (0, 1, M)], confidence=[1., 0.],
        ids=[48, 36],
    )
    wrong_edges = (
        problem.edge_diagnostics([1., 1.]),
        _problem(reverse=True).edge_diagnostics([0., 0.]),
        s.build_power_fit_problem(moved).edge_diagnostics([0., 0.]),
    )
    for edge in wrong_edges:
        with pytest.raises(ValueError):
            replace(fit, edge_diagnostics=edge).observation_view(problem.constraints)
    with pytest.raises(ValueError):
        replace(fit, weights=np.ones(2)).to_records(problem.constraints)
    with pytest.raises(ValueError):
        fit.to_records(_problem(reverse=True).constraints)


@pytest.mark.parametrize('bad', [0., -math.inf, math.nan])
def test_export_rechecks_field_values_and_signs_before_flattening(bad):
    problem = _problem()
    result = s.build_power_fit_result(problem, [0., 0.])
    edge = result.edge_diagnostics
    object.__setattr__(edge, 'residual', np.array([0., bad]))
    with pytest.raises(ValueError):
        result.to_records(problem.constraints)
    with pytest.raises(ValueError):
        report._fit_payload(result, problem.constraints, use_ids=False)


def test_fixed_projection_maps_rows_separately_and_v1_refuses_numerical_nulls():
    for reverse in (False, True):
        problem = _problem(reverse=reverse)
        obs = problem.constraints
        fit = s.build_power_fit_result(problem, [0., 0.])
        payload = report._fit_payload(fit, obs, use_ids=True)
        assert json.loads(json.dumps(payload, allow_nan=False)) == payload
        k = 0 if reverse else 1
        assert payload['unavailable_diagnostics'] == {
            f'/edge_diagnostics/z_obs/{k}': REASON,
            f'/edge_diagnostics/residual/{k}': REASON,
            '/edge_diagnostics/rmse': REASON,
        }
        assert payload['edge_diagnostics']['mae'] == M
        assert payload['edge_diagnostics']['rmse'] is None
        row = payload['fit_records'][k]
        assert row['row_id'] == obs.to_records()[k]['row_id']
        assert row['site_i'] == 48 and row['site_j'] == 36
        assert row['residual'] == -M
        assert row['algebraic_residual'] is row['z_obs'] is None
        assert row['unavailable_diagnostics'] == {
            '/z_obs': REASON, '/algebraic_residual': REASON,
        }
        assert 'unavailable_diagnostics' not in payload['fit_records'][1 - k]
        with pytest.raises(ValueError):
            fit.to_report(obs)


def test_v1_refuses_unavailable_scalar_even_with_finite_rows():
    obs = _problem(.5, (M, 0.)).constraints
    obs = replace(obs, confidence=[2., 0.])
    model = s.FitModel(mismatch=s.HuberLoss(.125))
    problem = s.build_power_fit_problem(obs, model=model)
    fit = s.build_power_fit_result(
        problem, [.25, .5], canonicalize_gauge=False, status='trial', converged=False,
    )
    payload = report._fit_payload(fit, obs, use_ids=False)
    assert payload['unavailable_diagnostics'] == {
        '/edge_diagnostics/weighted_l2': REASON,
    }
    assert payload['edge_diagnostics']['weighted_rmse'] == M
    with pytest.raises(ValueError):
        fit.to_report(obs)


def test_ordinary_batch_stays_vectorized(monkeypatch):
    from pyvoro2.inverse.separator import _diagnostics, _numerics

    obs = s.resolve_separator_observations(
        [(0., 0.), (1., 0.)], [(0, 1, t) for t in (.5, .25, .75, .125)] * 1024
    )
    problem = s.build_power_fit_problem(obs)

    def unexpected_exact_row(*args, **kwargs):
        pytest.fail('ordinary diagnostic batch reached per-row rational arithmetic')

    monkeypatch.setattr(_diagnostics, '_exact_row', unexpected_exact_row)
    monkeypatch.setattr(_numerics, '_exact_sum_products_scalar', unexpected_exact_row)
    edge = problem.edge_diagnostics([.25, -.25])
    assert edge.residual[2] == 0.
    assert edge.mae == (.5 + 1. + 0. + 1.25) / 4
    assert not edge.unavailable_diagnostics


def test_stale_source_identity_and_forged_numeric_metadata_do_not_export():
    for field in ('input_index', 'confidence'):
        obs = _problem().constraints
        fit = s.build_power_fit_result(s.build_power_fit_problem(obs), [0., 0.])
        object.__setattr__(obs, field, getattr(obs, field)[::-1])
        with pytest.raises(ValueError):
            report._fit_payload(fit, obs, use_ids=False)

    problem = _problem()
    fit = s.build_power_fit_result(problem, [0., 0.])
    edge = fit.edge_diagnostics
    with pytest.raises((ValueError, TypeError), match='init=False'):
        replace(edge._diagnostics, missing=())
    object.__setattr__(edge._diagnostics, 'missing', ())
    with pytest.raises(ValueError):
        report._fit_payload(fit, problem.constraints, use_ids=False)


def test_unsupported_infinity_is_not_evidence_for_geometry_fallback():
    problem = _problem(.5, (.5, .5))
    object.__setattr__(problem, 'alpha', np.array([2., math.inf]))
    with pytest.raises(ValueError):
        problem.edge_diagnostics([0., 0.])
    with pytest.raises(ValueError):
        s.build_power_fit_result(problem, [0., 0.])


@pytest.mark.parametrize('bad', [
    {'weights': np.array(['0', '0'])}, {'radii': np.ones(2)}, {'weight_shift': 1.},
])
def test_export_rejects_altered_weight_representation(bad):
    problem = _problem(.5, (.5, .5))
    fit = s.build_power_fit_result(problem, [0., 0.])
    for key, value in bad.items():
        object.__setattr__(fit, key, value)
    with pytest.raises(ValueError):
        fit.to_records(problem.constraints)


def test_state_view_copies_retain_immutable_representation():
    fit = s.build_power_fit_result(_problem(), [0., 0.])
    for state in _copies(fit.state):
        _assert_locked(state.mathematical_weights)
        _assert_locked(state.backend_radii)


def test_private_projection_rejects_erased_proof_before_null_conversion():
    problem = _problem(.5, (.5, .5))
    result = s.build_power_fit_result(problem, [0., 0.])
    object.__setattr__(result.edge_diagnostics, '_diagnostics', None)
    with pytest.raises(ValueError):
        report._fit_payload(result, problem.constraints, use_ids=False)


def test_stale_independent_observation_copy_cannot_override_report_origin():
    problem = _problem()
    fit = s.build_power_fit_result(problem, [0., 0.])
    other = copy.deepcopy(problem.constraints)
    object.__setattr__(other, 'input_index', other.input_index[::-1])
    with pytest.raises(ValueError):
        report._fit_payload(fit, other, use_ids=False)


def test_nearly_exact_repeated_fit_and_positive_tail_stay_vectorized(monkeypatch):
    from pyvoro2.inverse.separator import _diagnostics, _numerics

    near = s.resolve_separator_observations(
        [(0., 0.), (1., 0.)], [(0, 1, 1.)] * 2048,
    )
    mixed = s.resolve_separator_observations(
        [(0., 0.), (.5, 0.)], [(0, 1, M)] + [(0, 1, 1.)] * 2048,
    )
    p_near = s.build_power_fit_problem(near)
    p_mixed = s.build_power_fit_problem(mixed)
    original = _diagnostics._exact_row

    def only_one_exception(obs, weights, k, *args):
        assert obs is mixed and k == 0
        return original(obs, weights, k, *args)

    def unexpected_exact_row(*args):
        pytest.fail('ordinary cancellation used scalar rational arithmetic')

    monkeypatch.setattr(_diagnostics, '_exact_row', only_one_exception)
    monkeypatch.setattr(_numerics, '_exact_sum_products_scalar', unexpected_exact_row)
    assert p_mixed.edge_diagnostics([.25, .5]).weighted_l2 is None
    edge = p_near.edge_diagnostics([1., 2.**-55])
    assert np.all(edge.residual == 2.**-55)


def test_private_reconstruction_is_not_a_public_constructor_parameter():
    import inspect

    for cls in (s.AlgebraicEdgeDiagnostics, s.SeparatorObservationView,
                s.SeparatorFitResult):
        assert '_diagnostics_init' not in inspect.signature(cls).parameters


def test_readonly_inputs_to_replacement_do_not_alias_caller_buffers():
    problem = _problem()
    fit = s.build_power_fit_result(problem, [0., 0.])
    view = fit.observation_view(problem.constraints)
    confidence = view.confidence.copy()
    confidence.setflags(write=False)
    rebuilt = replace(view, confidence=confidence)
    confidence.setflags(write=True)
    confidence[1] = 4.
    assert rebuilt.confidence[1] == 0.
    _assert_locked(rebuilt.confidence)


def test_geometry_fallback_requires_the_original_validated_distance():
    problem = _problem(.5, (.5, .5))
    obs = problem.constraints
    object.__setattr__(obs, 'distance2', np.array([2.**-1060, .25]))
    object.__setattr__(problem, 'alpha', np.array([math.inf, 2.]))
    with pytest.raises(ValueError):
        problem.edge_diagnostics([0., 0.])


def test_altered_source_identity_does_not_transfer_to_a_view():
    problem = _problem()
    fit = s.build_power_fit_result(problem, [0., 0.])
    other = copy.deepcopy(problem.constraints)
    object.__setattr__(other, 'input_index', other.input_index[::-1])
    with pytest.raises(ValueError):
        fit.observation_view(other)
