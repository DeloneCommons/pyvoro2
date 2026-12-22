"""Compiled matching controls in the source-indexed numerical reference."""
from dataclasses import replace

import numpy as np
import pytest


from pyvoro2.result import _build_tessellation_result

from pyvoro2 import OrthorhombicCell, PeriodicCell
from pyvoro2.inverse.separator import (
    ActiveSetOptions, match_realized_pairs, resolve_separator_observations,
    solve_self_consistent_power_weights,
)
from pyvoro2.planar import RectangularCell


def _domain(kind):
    if kind == 'planar':
        return RectangularCell(((0., 1.),) * 2, periodic=(True, False)), 2
    if kind == 'orthorhombic':
        return OrthorhombicCell(
            ((0., 1.),) * 3, periodic=(True, False, False)), 3
    return PeriodicCell(np.eye(3)), 3


@pytest.mark.parametrize('kind', ['planar', 'orthorhombic', 'triclinic'])
@pytest.mark.parametrize('lift', [0, 3])
@pytest.mark.parametrize('explicit', [False, True])
def test_translated_compiled_matching_and_raw_labels(kind, lift, explicit):
    domain, dim = _domain(kind)
    points = np.full((2, dim), .25)
    points[:, 0] = [.125, lift + .375]
    forward = (-lift,) + (0,) * (dim - 1)
    reverse = tuple(-v for v in forward)
    other = (-lift - 1,) + (0,) * (dim - 1)
    absent = (-lift - 2,) + (0,) * (dim - 1)
    rows = ([(0, 1, .5, forward), (1, 0, .5, reverse)] if explicit else
            [(0, 1, .5), (1, 0, .5)])
    rows += [(0, 1, .5, other), (0, 1, .5, absent)]
    obs = resolve_separator_observations(points, rows, domain=domain)
    result = match_realized_pairs(
        points, domain=domain, constraints=obs, weights=np.zeros(2),
        return_cells=True, return_boundary_measure=True,
        return_tessellation_diagnostics=True)
    np.testing.assert_array_equal(result.realized_same_shift,
                                  [True, True, True, False])
    np.testing.assert_array_equal(result.realized_other_shift,
                                  [False, False, False, True])
    assert result.realized_shifts[0] == tuple(sorted([forward, other]))
    assert result.realized_shifts[1] == tuple(sorted(
        [tuple(-v for v in s) for s in [forward, other]]))
    np.testing.assert_allclose(result.boundary_measure, 1., atol=1e-14)
    assert result.unaccounted_pairs == ()
    assert result.tessellation_diagnostics is not None
    boundaries = 'edges' if dim == 2 else 'faces'
    cell = next(c for c in result.cells if c['id'] == 0)
    raw_labels = {tuple(b['adjacent_shift']) for b in cell[boundaries]
                  if b['adjacent_cell'] == 1}
    assert raw_labels == {(0,) * dim, (-1,) + (0,) * (dim - 1)}
    assert obs.shifts[0].tolist() == list(forward)


@pytest.mark.parametrize('kind', ['planar', 'orthorhombic', 'triclinic'])
def test_unaccounted_pair_labels_and_measures_are_transported(kind):
    domain, dim = _domain(kind)
    points = np.full((3, dim), .25)
    points[:, 0] = [.125, 3.375, 2.75]
    obs = resolve_separator_observations(points, [(0, 1, .5)], domain=domain)
    result = match_realized_pairs(
        points, domain=domain, constraints=obs, weights=np.zeros(3),
        return_boundary_measure=True)
    pairs = {(p.site_i, p.site_j): p for p in result.unaccounted_pairs}
    assert pairs[(0, 2)].realized_shifts == ((-3,) + (0,) * (dim - 1),)
    assert pairs[(1, 2)].realized_shifts == ((1,) + (0,) * (dim - 1),)
    assert pairs[(0, 2)].boundary_measure == pytest.approx(1.)
    assert pairs[(1, 2)].boundary_measure == pytest.approx(1.)


@pytest.mark.parametrize('kind', ['planar', 'orthorhombic', 'triclinic'])
def test_translated_compiled_active_state_retains_requested_image(kind):
    domain, dim = _domain(kind)
    points = np.full((2, dim), .25)
    points[:, 0] = [.125, 3.375]
    result = solve_self_consistent_power_weights(
        points, [(0, 1, .5, (-3,) + (0,) * (dim - 1))], domain=domain,
        options=ActiveSetOptions(max_iter=3), return_history=True,
        return_boundary_measure=True, return_cells=True)
    assert result.termination == 'self_consistent'
    assert result.active_mask.tolist() == [True]
    assert result.realized.realized_same_shift.tolist() == [True]
    assert result.constraints.shifts[0, 0] == -3
    assert result.realized.boundary_measure[0] == pytest.approx(1.)


def _corrupt_contacts(result, corruption):
    from pyvoro2._internal.native_evidence import _ArraySnapshot
    from pyvoro2._internal.boundary_attribution import attribute

    table = result.require_contacts()
    if corruption == 'missing_identity':
        rows = tuple(replace(r, adjacent_cell=None, anchor_shift=None,
                             effective_shift=None, reciprocal=None,
                             issues=('unknown_label',))
                     if r.adjacent_cell is not None else r for r in table)
        return _build_tessellation_result(result._data, replace(table, rows=rows))
    evidence = table._evidence
    arrays = list(evidence._reference_arrays)
    slot = 4 if corruption == 'missing_anchor' else 0
    values = arrays[slot].view().copy()
    if corruption == 'missing_anchor':
        values[1] = False
    else:
        values[1, 0] += .125
    arrays[slot] = _ArraySnapshot.capture(values)
    evidence = replace(evidence, _reference_arrays=tuple(arrays))
    table = attribute(evidence)
    return _build_tessellation_result(replace(result._data, capture=table._capture),
                                      table)


@pytest.mark.parametrize('kind', ['planar', 'orthorhombic'])
@pytest.mark.parametrize('corruption', [
    'nonintegral', 'missing_anchor', 'missing_identity',
])
@pytest.mark.parametrize('contact_tol', [None, 1e-6])
@pytest.mark.parametrize('policy', ['none', 'diagnose'])
def test_matching_fails_instead_of_classifying_incompatible_evidence(
    monkeypatch, kind, corruption, contact_tol, policy,
):
    import pyvoro2.inverse.separator.realize as realize

    domain, dim = _domain(kind)
    points = np.full((2, dim), .25)
    points[:, 0] = [.125, 3.375]
    obs = resolve_separator_observations(points, [(0, 1, .5)], domain=domain)
    name = 'compute2d' if dim == 2 else 'compute3d'
    actual = getattr(realize, name)

    def compute(*args, **kwargs):
        return _corrupt_contacts(actual(*args, **kwargs), corruption)

    monkeypatch.setattr(realize, name, compute)
    with pytest.raises(ValueError, match='incomplete effective'):
        match_realized_pairs(points, domain=domain, constraints=obs, weights=[0., 0.],
                             contact_tol=contact_tol, tessellation_check=policy)


@pytest.mark.parametrize('kind', ['planar', 'orthorhombic'])
@pytest.mark.parametrize('fail_on_call', [1, 2])
def test_active_correspondence_failure_precedes_history_or_final_publication(
    monkeypatch, kind, fail_on_call,
):
    import pyvoro2.inverse.separator.active as active
    import pyvoro2.inverse.separator.realize as realize

    domain, dim = _domain(kind)
    points = np.full((2, dim), .25)
    points[:, 0] = [.125, 3.375]
    name = 'compute2d' if dim == 2 else 'compute3d'
    actual = getattr(realize, name)
    count = 0
    recorded = []
    record = active._record_path_iteration

    def compute(*args, **kwargs):
        nonlocal count
        count += 1
        result = actual(*args, **kwargs)
        if count == fail_on_call:
            result = _corrupt_contacts(result, 'nonintegral')
        return result

    def record_iteration(*args, **kwargs):
        recorded.append(kwargs['iteration'])
        return record(*args, **kwargs)

    def forbidden_publication(self):
        pytest.fail('a correspondence failure cannot publish an active result')

    monkeypatch.setattr(realize, name, compute)
    monkeypatch.setattr(active, '_record_path_iteration', record_iteration)
    monkeypatch.setattr(
        active._AcceptedActiveSetState, 'to_result', forbidden_publication)
    initial = np.array([True])
    with pytest.raises(ValueError, match='incomplete effective'):
        solve_self_consistent_power_weights(
            points, [(0, 1, .5)], domain=domain, active0=initial,
            options=ActiveSetOptions(max_iter=3), return_history=True)
    assert initial.tolist() == [True]
    assert count == fail_on_call
    assert recorded == ([] if fail_on_call == 1 else [1])


def test_wide_matching_maps_preserve_measure_keys_and_reverse_union():
    from pyvoro2.planar import compute
    from pyvoro2._internal.native_evidence import _ArraySnapshot
    from pyvoro2._internal.boundary_attribution import attribute
    from pyvoro2.inverse.separator.realize import _collect_boundary_maps

    maximum = 2**63 - 1
    points = np.array([[.125, .25], [.375, .25]])
    result = compute(points, domain=_domain('planar')[
                     0], contacts='reciprocal', boundary_measures=True)
    evidence = result.require_contacts()._evidence
    arrays = list(evidence._reference_arrays)
    arrays[1] = _ArraySnapshot.capture(np.array(
        [[-maximum, 0], [maximum, 0]], dtype=np.int64))
    evidence = replace(evidence, _reference_arrays=tuple(arrays))
    table = attribute(evidence)
    data = replace(result._data, capture=table._capture, shifts=arrays[1])
    result = _build_tessellation_result(data, table)
    _, shifts, measures = _collect_boundary_maps(result, return_boundary_measure=True)
    assert shifts[(0, 1)] == {(-2 * maximum, 0), (-2 * maximum - 1, 0)}
    assert shifts[(1, 0)] == {(2 * maximum, 0), (2 * maximum + 1, 0)}
    assert measures[(0, 1, (-2 * maximum, 0))] == 1.
    assert measures[(1, 0, (2 * maximum, 0))] == 1.


def test_native_empty_site_has_no_independent_boundary_coverage_requirement():
    from pyvoro2.planar import Box, compute
    from pyvoro2.inverse.separator.realize import _collect_boundary_maps
    result = compute([[.25, .5], [.75, .5]], domain=Box(((0., 1.),) * 2),
                     mode='power', radii=[2., 0.], contacts='reciprocal',
                     boundary_measures=True)
    empty, shifts, measures = _collect_boundary_maps(
        result, return_boundary_measure=True)
    assert empty == {0: False, 1: True}
    assert shifts == measures == {}


def test_raw_projection_mutation_does_not_change_inverse_identity():
    from pyvoro2.planar import compute
    from pyvoro2.inverse.separator.realize import _collect_boundary_maps
    result = compute([[.25, .5], [.75, .5]], domain=_domain('planar')[0],
                     contacts='reciprocal', boundary_measures=True)
    expected = _collect_boundary_maps(result, return_boundary_measure=True)
    for cell in result.to_cells():
        for boundary in cell['edges']:
            boundary['adjacent_shift'] = (999, 999)
            boundary['adjacent_cell'] = None
    assert _collect_boundary_maps(result, return_boundary_measure=True) == expected


@pytest.mark.parametrize('kind', ['planar', 'orthorhombic'])
def test_realized_mixed_periodic_cells_keep_diagnostic_wall_flags(kind):
    import pyvoro2 as pv

    domain, dim = _domain(kind)
    points = np.full((2, dim), .5)
    points[:, 0] = [.25, .75]
    obs = resolve_separator_observations(points, [(0, 1, .5)], domain=domain)
    options = dict(domain=domain, constraints=obs, weights=np.zeros(2),
                   return_cells=True)
    diagnosed = match_realized_pairs(points, **options)
    plain = match_realized_pairs(points, **options, tessellation_check='none',
                                 return_tessellation_diagnostics=False)
    api, boundary = (pv.planar, 'edges') if dim == 2 else (pv, 'faces')
    raw, diag = api.compute(points, domain=domain, mode='power', weights=np.zeros(2),
                            output='cells', return_diagnostics=True)
    assert diag.ok and diagnosed.tessellation_diagnostics is None
    flags = ('orphan', 'reciprocal_missing', 'reciprocal_mismatch')
    for cells in (diagnosed.cells, raw):
        sides = [s for c in cells for s in c[boundary]]
        assert sum(s['attribution'].wall is not None for s in sides) == 4*(dim-1)
        assert sum(s['attribution'].adjacent_cell is not None for s in sides) == 4
        assert all(s[key] is False for s in sides for key in flags)
    assert all(key not in s for c in plain.cells for s in c[boundary] for key in flags)
    assert diagnosed.realized.tolist() == plain.realized.tolist() == [True]
    assert diagnosed.realized_shifts == plain.realized_shifts


@pytest.mark.parametrize('kind', ['planar', 'orthorhombic', 'triclinic'])
@pytest.mark.parametrize('diagnostics', [False, True])
def test_no_cells_matching_skips_terminal_projection(kind, diagnostics, monkeypatch):
    import importlib
    module = importlib.import_module('pyvoro2.inverse.separator.realize')
    from pyvoro2 import TessellationResult
    monkeypatch.setattr(TessellationResult, 'to_cells',
                        lambda *a, **k: pytest.fail('unrequested export'))
    monkeypatch.setattr(module, 'project_contacts',
                        lambda *a, **k: pytest.fail('unrequested projection'))
    domain, dim = _domain(kind)
    points = np.full((2, dim), .25)
    points[:, 0] = [.125, 3.375]
    obs = resolve_separator_observations(points, [(0, 1, .5)], domain=domain)
    result = match_realized_pairs(points, domain=domain, constraints=obs,
                                  weights=np.zeros(2), return_cells=False,
                                  return_tessellation_diagnostics=diagnostics)
    assert (result.tessellation_diagnostics is not None) is diagnostics
    assert result.cells is None and result.realized_same_shift.tolist() == [True]
