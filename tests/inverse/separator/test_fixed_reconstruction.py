"""Reconstruction must preserve the exact source and its diagnostic evidence."""

import copy
import math
import pickle
import sys
import warnings
from dataclasses import fields, replace

import numpy as np
import pytest

from pyvoro2.inverse import separator as s


M = sys.float_info.max


@pytest.fixture(autouse=True, params=[{}, {'all': 'raise'}], ids=['default', 'strict'])
def policy(request):
    original = np.geterr()
    with warnings.catch_warnings(), np.errstate(**request.param):
        warnings.simplefilter('error', RuntimeWarning)
        expected = np.geterr()
        yield
        assert np.geterr() == expected
    assert np.geterr() == original


def _roundtrip(value):
    return pickle.loads(pickle.dumps(value))


def test_descriptive_rms_is_reproducible_without_a_blas_reduction(monkeypatch):
    # A short repeated batch exercises the same reductions on single-threaded
    # runners as the 12,000-row OpenBLAS witness. Change the backend only
    # after fitting, so working norms and linear algebra stay unrestricted.
    points = [(0., 0.), (1., 0.)]
    obs = s.resolve_separator_observations(
        points, [(0, 1, 7/32), (0, 1, 17/32)] * 64, confidence=[1., 9.] * 64,
    )
    fit = s.fit_weights_from_separators(
        points, obs, solver='direct', connectivity_check='none',
    )
    saved = pickle.dumps(fit)
    np.testing.assert_array_equal(fit.weights, [0., 0.])
    assert fit.objective.total == 64 * 45 / 1024

    def unexpected_dot(*args, **kwargs):
        pytest.fail('diagnostic replay delegated a reduction to BLAS')

    monkeypatch.setattr(np, 'dot', unexpected_dot)
    assert len(fit.to_records(obs)) == 128
    report = fit.to_report(obs)
    assert report['summary']['rms_residual'] == math.sqrt(41.) / 32
    assert report['edge_diagnostics']['rmse'] == math.sqrt(41.) / 16
    for other in (copy.deepcopy(fit), pickle.loads(saved)):
        assert other.to_report(obs) == report

    # A genuine one-ULP edit must still fail after reconstructing the evidence.
    with pytest.raises(ValueError):
        replace(fit, rms_residual=math.nextafter(fit.rms_residual, 0.))
    edge = fit.edge_diagnostics
    with pytest.raises(ValueError):
        replace(edge, rmse=math.nextafter(edge.rmse, math.inf))


def _problem(distance, target, measurement='fraction'):
    obs = s.resolve_separator_observations(
        [(0., 0.), (distance, 0.)], [(0, 1, target)], measurement=measurement,
    )
    return s.build_power_fit_problem(obs)


@pytest.mark.parametrize('d, target, weight', [(1., .75, .5), (2.**511, .5, M)])
def test_replacing_observations_cannot_certify_stale_working_rows(d, target, weight):
    original = _problem(d, target)
    current = _problem(.5, target)
    with pytest.raises(ValueError, match='alpha'):
        replace(original, constraints=current.constraints)
    # A bypassed constructor must still fail at each point of use.
    stale = copy.copy(original)
    object.__setattr__(stale, 'constraints', current.constraints)
    weights = [weight, 0.]
    with pytest.raises(ValueError, match='alpha'):
        s.build_power_fit_result(stale, weights, canonicalize_gauge=False)
    with pytest.raises(ValueError, match='alpha'):
        stale.objective_breakdown(weights)
    with pytest.raises(ValueError, match='alpha'):
        stale.edge_diagnostics(weights)
    trial = s.build_power_fit_result(
        current, weights, status='trial', converged=False, canonicalize_gauge=False,
    )
    assert trial.status == 'trial' and not trial.converged
    if weight == M:
        with pytest.raises(ValueError, match='non-finite soft objective'):
            s.build_power_fit_result(current, weights, canonicalize_gauge=False)
    else:
        fit = s.build_power_fit_result(
            replace(current), weights, canonicalize_gauge=False,
        )
        assert fit.residuals[0] == .75 and fit.objective.total == .28125
        assert trial.objective == fit.objective


@pytest.mark.parametrize('measurement', ['fraction', 'position'])
@pytest.mark.parametrize('name', ['alpha', 'beta'])
def test_either_inconsistent_working_coefficient_is_rejected(measurement, name):
    problem = _problem(.5, .75, measurement)
    weights = [.5, 0.]
    fit = s.build_power_fit_result(problem, weights, canonicalize_gauge=False)
    altered = np.nextafter(getattr(problem, name), math.inf)
    with pytest.raises(ValueError, match=name):
        s.build_power_fit_result(replace(problem, **{name: altered}), weights)
    rebuilt = s.build_power_fit_result(replace(problem), weights)
    assert rebuilt.objective == fit.objective
    for bad in (math.inf, -math.inf, math.nan):
        object.__setattr__(problem, name, np.array([bad]))
        with pytest.raises(ValueError, match=name):
            s.build_power_fit_result(problem, weights)


@pytest.mark.parametrize('target', [1., M])
@pytest.mark.parametrize('wide', [False, True])
def test_row_identity_and_view_buffers_survive_joint_reconstruction(target, wide):
    points = np.array([(0., 0.), (1., 0.)])
    ids = np.array([11, 2**80 + 1] if wide else [11, 22])
    confidence = np.array([1., 0.])
    obs = s.resolve_separator_observations(
        points, [(0, 1, .5), (0, 1, target)], confidence=confidence, ids=ids,
    )
    fit = s.fit_weights_from_separators(points, obs, connectivity_check='none')
    view = fit.observation_view(obs)
    assert view.target_fraction is obs.target_fraction
    original = obs.to_records(use_ids=True)
    for array in (points, ids, confidence):
        assert array.flags.writeable
        array[...] = 0
    with pytest.raises(ValueError):
        obs.input_index.setflags(write=True)
        obs.input_index[1] = 7
    for owner in (obs, view, copy.deepcopy(view), _roundtrip(view)):
        for f in fields(owner):
            array = getattr(owner, f.name)
            if isinstance(array, np.ndarray):
                with pytest.raises(ValueError):
                    array.setflags(write=True)
    for restored, rows in (
        (replace(fit), replace(obs)), copy.deepcopy((fit, obs)), _roundtrip((fit, obs)),
    ):
        assert rows.to_records(use_ids=True) == original
        rebuilt = restored.observation_view(rows)
        np.testing.assert_array_equal(rebuilt.target_fraction, [.5, target])
        if target != M:
            assert restored.to_report(rows, use_ids=True) == fit.to_report(
                obs, use_ids=True,
            )


def test_observation_records_reject_a_stale_row_identity():
    obs = s.resolve_separator_observations(
        [(0., 0.), (1., 0.)], [(0, 1, .5), (0, 1, .75)],
    )
    assert obs.to_records()[1]['input_index'] == 1
    object.__setattr__(obs, 'input_index', np.array([0, 7]))
    with pytest.raises(ValueError, match='identity'):
        obs.to_records()


@pytest.mark.parametrize('rebuild', [copy.deepcopy, _roundtrip])
def test_forced_source_edit_cannot_acquire_a_new_identity_in_a_copy(rebuild):
    p = _problem(1., .5)
    obs = p.constraints
    fit = s.build_power_fit_result(p, [0., 0.])
    object.__setattr__(obs, 'input_index', np.array([7]))
    with pytest.raises(ValueError):
        rebuild((fit, obs))


def test_iteration_count_is_validated_before_export_coercion():
    p = _problem(1., .5)
    fit = s.build_power_fit_result(p, [0., 0.])
    with pytest.raises(ValueError, match='n_iter'):
        replace(fit, n_iter='1')
    object.__setattr__(fit, 'n_iter', '1')
    with pytest.raises(ValueError, match='n_iter'):
        fit.to_report(p.constraints)


@pytest.mark.parametrize('bad', [
    {'constraint_index': 999}, {'site_i': 2}, {'site_j': 0},
    {'constraint_index': '0'}, {'bound_value': '0'},
])
def test_conflict_terms_must_belong_to_local_observations(bad):
    points = [(0., 0.), (1., 0.)]
    obs = s.resolve_separator_observations(
        points, [(0, 1, .5), (1, 0, .5)], ids=[2**80, 5],
    )
    fit = s.fit_weights_from_separators(
        points, obs, model=s.FitModel(feasible=s.FixedValue(.25)), solver='admm',
    )
    assert fit.to_report(obs, use_ids=True)['conflict']['constraint_indices'] == [0, 1]
    a, b = fit.conflict.terms
    with pytest.raises(ValueError):
        conflict = replace(fit.conflict, terms=(replace(a, **bad), b))
        replace(fit, conflict=conflict).to_report(obs, use_ids=True)
    for name, value in bad.items():
        object.__setattr__(a, name, value)
    with pytest.raises(ValueError):
        fit.to_report(obs)


def test_reconstruction_preserves_runtime_type_hints_for_public_fields():
    from typing import get_type_hints

    for cls in (
        s.AlgebraicEdgeDiagnostics, s.SeparatorObservationView,
        s.SeparatorFitResult, s.SeparatorObservations,
    ):
        hints = get_type_hints(cls)
        assert {f.name for f in fields(cls)} <= hints.keys()
        assert '_' not in hints and not any(k.endswith('_init') for k in hints)
