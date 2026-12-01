"""One existing contact tolerance reaches every realization of an inverse call."""
import importlib
from itertools import product

import numpy as np
import pytest

from pyvoro2.inverse.separator import (
    ActiveSetOptions, match_realized_pairs, resolve_separator_observations,
    solve_self_consistent_power_weights,
)
from pyvoro2.inverse.separator import realize, active


def simple_case(dim):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    domain = api.Box(((0., 1.),)*dim)
    points = np.array([[.25]+[.5]*(dim-1), [.75]+[.5]*(dim-1)])
    observations = resolve_separator_observations(points, [(0, 1, .5)], domain=domain)
    return points, domain, observations


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('representation', ['weights', 'radii'])
@pytest.mark.parametrize('tol', [None, 0., 1e-8])
def test_compute_receives_realization_tolerance(monkeypatch, dim, representation, tol):
    points, domain, observations = simple_case(dim)
    name = 'compute2d' if dim == 2 else 'compute3d'
    original = getattr(realize, name)
    seen = []

    def compute(*args, **kwargs):
        seen.append(kwargs['contact_tol'])
        return original(*args, **kwargs)

    monkeypatch.setattr(realize, name, compute)
    result = match_realized_pairs(points, domain=domain, constraints=observations,
                                  contact_tol=tol, **{representation: np.zeros(2)})
    assert seen == [tol]
    assert result.realized_same_shift.tolist() == [True]


@pytest.mark.parametrize('value', [-1., np.nan, np.inf, True, '1e-8', [1e-8]])
@pytest.mark.parametrize('dim', [2, 3])
def test_invalid_realization_tolerance_refuses(dim, value):
    points, domain, observations = simple_case(dim)
    with pytest.raises(ValueError, match='contact_tol'):
        match_realized_pairs(points, domain=domain, constraints=observations,
                             weights=np.zeros(2), contact_tol=value)
    with pytest.raises(ValueError, match='contact_tol'):
        solve_self_consistent_power_weights(points, observations, domain=domain,
                                            contact_tol=value)


@pytest.mark.parametrize('dim', [2, 3])
def test_active_path_and_final_state_forward_tolerance(monkeypatch, dim):
    points, domain, observations = simple_case(dim)
    seen = []
    original = active.match_realized_pairs

    def match(*args, **kwargs):
        seen.append(kwargs['contact_tol'])
        return original(*args, **kwargs)

    monkeypatch.setattr(active, 'match_realized_pairs', match)
    result = solve_self_consistent_power_weights(
        points, observations, domain=domain, contact_tol=1e-8,
        options=ActiveSetOptions(max_iter=3))
    assert result.realized.realized_same_shift.tolist() == [True]
    assert len(seen) >= 2 and all(value == 1e-8 for value in seen)


@pytest.mark.parametrize('representation', ['weights', 'radii'])
def test_near_fcc_override_recovers_real_effective_identity_coverage(representation):
    import pyvoro2 as pv
    motif = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    points = np.concatenate([motif+o for o in product((0, 1), repeat=3)])
    points += np.random.default_rng(0).normal(size=points.shape)*1e-8
    domain = pv.PeriodicCell(np.eye(3)*2)
    observations = resolve_separator_observations(points, [(0, 1, .5)], domain=domain)
    power = {representation: np.zeros(len(points))}
    with pytest.raises(ValueError, match='incomplete effective'):
        match_realized_pairs(points, domain=domain, constraints=observations,
                             tessellation_check='none', **power)
    result = match_realized_pairs(
        points, domain=domain, constraints=observations, contact_tol=1e-8,
        return_cells=True, tessellation_check='none', **power)
    rows = [b['attribution'] for c in result.cells for b in c['faces']]
    assert rows and any(r.reciprocal is None for r in rows)
    assert all(r.effective_shift is not None for r in rows)
    assert result.realized.tolist() == [True]


@pytest.mark.parametrize('tol', [None, 1e-3])
def test_tolerance_cannot_make_exact_degeneracy_complete(tol):
    import pyvoro2.planar as p2
    points = np.array([[.125, .125], [.625, .125], [.125, .625], [.625, .625]])
    points += [[1., 0.], [0., -2.], [3., 1.], [-1., 1.]]
    domain = p2.RectangularCell(((0., 1.),)*2, periodic=(True, True))
    observations = resolve_separator_observations(points, [(0, 1, .5)], domain=domain)
    with pytest.raises(ValueError, match='incomplete effective'):
        match_realized_pairs(points, domain=domain, constraints=observations,
                             weights=np.zeros(4), contact_tol=tol,
                             tessellation_check='none')
