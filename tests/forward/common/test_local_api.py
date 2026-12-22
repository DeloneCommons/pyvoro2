"""Public route separation, operation-preserving exports and consumer behavior."""
from dataclasses import replace
from importlib import import_module
from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar
from pyvoro2._internal import boundary_attribution as engine
from pyvoro2.contacts import _derive_capture


@pytest.fixture(params=[(pv, 3, 'faces'), (planar, 2, 'edges')], ids=['3D', '2D'])
def case(request):
    return request.param


def slabs(api, d, *, hidden=False):
    domain = api.Box(((0., 1.),)*d)
    if hidden:
        options = dict(mode='power', ids=[91, 37, 4], radii=[.5, 0., .5])
        x = [.25, .5, .75]
    else:
        options = dict(ids=[1, 0], blocks=(2,)+(1,)*(d-1))
        x = [.75, .25]
    return [[v]+[.5]*(d-1) for v in x], dict(domain=domain, **options)


def test_wrong_route_including_defaults_precedes_native_work(case, monkeypatch):
    api, d, sides = case
    module = import_module(api.__name__+'.api')

    def unexpected(*args, **kwargs):
        pytest.fail('must validate output options before preparation and native work')

    monkeypatch.setattr(module, '_require_core2d' if d == 2 else '_require_core',
                        unexpected)
    monkeypatch.setattr(module, 'prepare_generators', unexpected)
    points, options = slabs(api, d)
    for value in (True, False, None):
        for name in ('include_empty', 'return_vertices', 'return_adjacency',
                     'return_'+sides):
            for route in ({}, {'output': 'result'}):
                with pytest.raises(ValueError, match=name+'.*cells.*return_geometry'):
                    api.compute(points, **options, **route, **{name: value})
        with pytest.raises(ValueError, match='return_geometry.*return_vertices'):
            api.compute(points, **options, output='cells', return_geometry=value)
    for invalid in (0, 1, None, np.array(True), [False], 'False'):
        with pytest.raises(ValueError, match='return_geometry.*Boolean'):
            api.compute(points, **options, return_geometry=invalid)


@pytest.mark.parametrize('flags', list(product((False, True), repeat=5)))
def test_raw_geometry_flags_hidden_ids_and_terminal_projection(case, flags):
    api, d, sides = case
    vertices, adjacency, boundaries, include, diagnostic = flags
    points, options = slabs(api, d, hidden=True)
    raw = api.compute(points, **options, output='cells', include_empty=include,
                      return_vertices=vertices, return_adjacency=adjacency,
                      return_diagnostics=diagnostic, **{'return_'+sides: boundaries})
    if diagnostic:
        raw, diag = raw
        assert diag.n_cells_returned == (3 if include else 2)
        assert diag.empty_ids == (37,)
        assert diag.missing_ids == (() if include else (37,))
        assert [issue.code for issue in diag.issues] == ([] if include
                                                         else ['HIDDEN_IDS'])
    assert isinstance(raw, list)
    assert [c['id'] for c in raw] == ([91, 37, 4] if include else [91, 4])
    for cell in raw:
        for name, enabled in zip(('vertices', 'adjacency', sides), flags[:3]):
            assert (name in cell) is enabled
            if enabled:
                assert isinstance(cell[name], list)
                assert bool(cell[name]) == (cell['id'] != 37)
        for boundary in cell.get(sides, []):
            assert 'adjacent_cell' in boundary
            assert ('attribution' in boundary) is diagnostic
            if diagnostic:
                assert boundary['occurrence'] == boundary['attribution'].occurrence


@pytest.mark.parametrize('geometry', [True, False])
def test_structured_diagnostics_count_inserted_rows_and_do_not_project(case, geometry):
    api, d, sides = case
    points, options = slabs(api, d, hidden=True)
    r = api.compute(points, **options, return_geometry=np.bool_(geometry),
                    return_diagnostics=True, complex='established')
    diag = r.tessellation_diagnostics
    assert diag.n_sites_expected == diag.n_cells_returned == 3
    assert diag.missing_ids == () and diag.empty_ids == (37,)
    assert diag.ok and not diag.issues
    assert r.cells.by_id(37).is_empty and r.complex.cells.by_id(37).is_empty
    assert api.analyze_tessellation(r, r.domain).n_cells_returned == 3
    assert api.validate_tessellation(r, r.domain).ok
    rows = r.to_cells()
    assert [c['id'] for c in rows] == [91, 37, 4]
    assert rows[1]['empty'] and rows[1][r.measure_kind] == 0.
    for cell in rows:
        for name in ('vertices', 'adjacency', sides):
            assert (name in cell) is geometry
        for side in cell.get(sides, []):
            assert side['occurrence'] in {b.occurrence for b in r.contacts}
            assert {'attribution', 'adjacent_cell', 'adjacent_shift'}.isdisjoint(side)


def test_plain_export_has_raw_labels_and_detaches_every_container(case):
    api, d, sides = case
    points, options = slabs(api, d)
    raw = api.compute(points, **options, output='cells', include_empty=True)
    assert [row['id'] for row in raw] == [0, 1]  # native block order
    r = api.compute(points, **options)
    assert [c.site_id for c in r.cells] == [1, 0]
    rows = r.to_cells()
    assert rows == raw[::-1]
    owner = r.cells[0]
    interface, = (s for s in getattr(owner, sides) if s.native_label == 1)
    assert interface.neighbor_status == 'not_requested'
    assert rows[0][sides][interface.occurrence[1]]['adjacent_cell'] == 0
    rows[0]['site'][0] = 5.
    rows[0]['vertices'][0][0] = 9.
    rows[0]['adjacency'][0].clear()
    rows[0][sides][0]['vertices'].clear()
    rows[0][sides].reverse()
    rows.pop()
    assert r.to_cells() == raw[::-1]
    assert owner.site == (.75,)+(.5,)*(d-1)
    assert not r.has_contact_evidence


def test_editing_requires_export_and_matching_immutable_evidence(case):
    api, d, sides = case
    points, options = slabs(api, d)
    r = api.compute(points, **options, contacts='retain')
    edited = r.to_cells()
    first = edited[0][sides][0]
    table = r.derive_contacts('reciprocal', measures=True)
    assert 'attribution' not in first
    other = api.compute(points, **options, contacts='reciprocal')
    annotate = api.annotate_edge_properties if d == 2 else api.annotate_face_properties
    with pytest.raises(ValueError, match='to_cells'):
        annotate(r, r.domain)
    with pytest.raises(ValueError, match='to_cells'):
        api.analyze_tessellation(r, r.domain, **{'mark_'+sides: True})
    with pytest.raises(ValueError, match='to_cells'):
        api.normalize_vertices(r, domain=r.domain, copy_cells=False)
    with pytest.raises(ValueError, match='attribution|contacts'):
        annotate(edited, r.domain, contacts=other.contacts)
    edited[0][sides].reverse()
    annotate(edited, r.domain, contacts=table)
    assert first['length' if d == 2 else 'area'] == table[first['occurrence']].measure
    api.analyze_tessellation(edited, r.domain, contacts=table, **{'mark_'+sides: True})
    fresh = r.to_cells()[0][sides][0]
    assert first is not fresh
    assert first['_contact_boundary'] is fresh['_contact_boundary']
    assert {'normal', 'other_site', 'area', 'length', 'orphan'}.isdisjoint(fresh)
    edited[0]['vertices'][0][0] += .2
    with pytest.raises(ValueError, match='geometr|vertices|stale'):
        annotate(edited, r.domain, contacts=table)


def test_private_products_cannot_restore_suppressed_geometry(case):
    api, d, sides = case
    points, options = slabs(api, d)
    if d == 2:
        options['normalize'] = 'topology'
    r = api.compute(points, **options, return_geometry=False, contacts='retain',
                    tessellation_check='diagnose', boundary_measures=True)
    assert not r.has_boundaries
    assert r.tessellation_diagnostics.ok
    assert r.derive_complex().ok
    assert r.require_contacts().is_complete(reference='anchor')
    assert all({'vertices', 'adjacency', sides}.isdisjoint(c) for c in r.to_cells())
    for method in (r.require_boundaries, lambda: r.cells[0].centroid,
                   lambda: api.normalize_vertices(r, domain=r.domain)):
        with pytest.raises(ValueError, match='return_geometry'):
            method()
    if d == 2:
        assert r.normalized_topology is not None
        assert r.normalized_topology._contacts is r.contacts
        assert r.global_vertices is not None and r.global_edges


def test_bridge_rejects_relabelled_or_substituted_observations(case):
    api, d, sides = case
    points, options = slabs(api, d)
    r = api.compute(points, **options, complex='established')
    g = r.complex
    a, b = (getattr(c, sides)[0] for c in r.cells)
    assert g.boundary_for(a) == g.boundary_for(a.occurrence)
    for changed in (replace(a, owner=replace(a.owner, site_id=b.owner.site_id)),
                    replace(a, _native=b._native)):
        with pytest.raises(ValueError, match='operation'):
            g.boundary_for(changed)


def test_visualizers_accept_results_and_refuse_missing_geometry(case):
    api, d, _ = case
    points, options = slabs(api, d)
    if d == 2:
        plt = pytest.importorskip('matplotlib.pyplot')
        plot = planar.plot_tessellation
    else:
        pytest.importorskip('py3Dmol')
        from pyvoro2.viz3d import view_tessellation as plot
    r = api.compute(points, **options)
    view = plot(r, domain=r.domain)
    if d == 2:
        fig, ax = view
        assert ax.lines
        plt.close(fig)
    else:
        assert view is not None
    with pytest.raises(ValueError, match='return_geometry'):
        plot(api.compute(points, **options, return_geometry=False))


@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('normalize', ['vertices', 'topology'])
@pytest.mark.parametrize('contacts', [None, 'retain', 'identity', 'reciprocal'])
def test_reduced_normalization_exports_only_its_requested_payload(
    periodic, normalize, contacts,
):
    domain = planar.RectangularCell(((0., 1.),)*2, periodic=(periodic,)*2)
    result = planar.compute([[.25, .5], [.75, .5]], domain=domain, ids=[91, 37],
                            normalize=normalize, contacts=contacts,
                            return_geometry=False)
    for record in result.to_cells():
        assert {'vertices', 'adjacency', 'edges'}.isdisjoint(record)
    expected = {'id', 'site', 'area', 'vertices', 'vertex_global_id', 'vertex_shift'}
    if periodic or normalize == 'topology':
        expected.add('edges')
    if normalize == 'topology':
        expected.add('edge_global_id')
    normalized = result.require_normalized_vertices()
    if result.has_contact_evidence:
        selected = result.derive_contacts('reciprocal', measures=True)
        assert result.normalized_vertices._contacts is selected
        assert result.normalized_vertices.cells is normalized.cells
    assert [c['id'] for c in normalized.cells] == [91, 37]
    for record in normalized.cells:
        assert {k for k in record if not k.startswith('_')} == expected


_FINDINGS = {'orphan', 'reciprocal_missing', 'reciprocal_mismatch'}
_PROJECTION = {'adjacent_cell', 'adjacent_shift', 'attribution'}


def _mixed_pair(d):
    box = planar.RectangularCell if d == 2 else pv.OrthorhombicCell
    domain = box(((0., 1.),)*d, periodic=(True,) + (False,)*(d-1))
    return [[x] + [.5]*(d-1) for x in (.25, .75)], domain


def _check_diagnosed_copy(cells, result):
    kind = result.boundary_kind
    table = result.require_contacts()
    sides = [s for c in cells for s in c[kind]]
    assert len(sides) == len(table.rows)
    assert {s['occurrence'] for s in sides} == {row.occurrence for row in table}
    assert any(row.wall is not None for row in table)
    for side in sides:
        row = table[side['occurrence']]
        assert _PROJECTION.isdisjoint(side)
        assert side['orphan'] is ('missing_counterpart' in row.issues)
        missing = row.wall is None and row.reciprocal is None
        assert side['reciprocal_missing'] is missing
        assert side['reciprocal_mismatch'] is ('incompatible_counterpart' in row.issues)
    count = getattr(result.tessellation_diagnostics, f'n_{kind}_mismatched')
    assert sum(s['reciprocal_mismatch'] for s in sides) == count > 0


@pytest.mark.parametrize('normalize', ['vertices', 'topology'])
@pytest.mark.parametrize('geometry', [True, False])
@pytest.mark.parametrize('options', [
    {'return_diagnostics': True}, {'tessellation_check': 'diagnose'},
])
def test_planar_normalization_preserves_diagnosed_edges(normalize, geometry, options):
    points, domain = _mixed_pair(2)
    with patch.object(engine, '_whole_match', return_value=(False, None)) as match:
        r = planar.compute(points, domain=domain, normalize=normalize,
                           return_geometry=geometry, **options)
    assert match.called
    assert any('incompatible_counterpart' in row.issues for row in r.contacts)
    vertices = r.require_normalized_vertices()
    _check_diagnosed_copy(vertices.cells, r)
    if normalize == 'topology':
        assert r.require_normalized_topology().cells is vertices.cells
    original = r.contacts
    upgraded = r.derive_contacts(measures=True)
    assert vertices._contacts is original
    assert r.normalized_vertices._contacts is upgraded
    assert r.normalized_vertices.cells is vertices.cells
    _check_diagnosed_copy(vertices.cells, r)
    for cell in r.to_cells():
        assert ('edges' in cell) is geometry
        for edge in cell.get('edges', ()):
            assert (_FINDINGS | _PROJECTION).isdisjoint(edge)


@pytest.mark.parametrize('entry', ['normalize_vertices', 'normalize_topology'])
def test_standalone_normalization_separates_selection_from_source_findings(case, entry):
    api, d, sides = case
    points, domain = _mixed_pair(d)
    with patch.object(engine, '_whole_match', return_value=(False, None)):
        r = api.compute(points, domain=domain, ids=[37, 91], return_diagnostics=True)
    source = r.require_contacts()
    # Independently verify the same capture without the injected mismatch.
    verified = _derive_capture(source._capture, source.products)
    assert verified.is_complete(reference='anchor', reciprocal=True)
    check = 'check_vertex_edge_shift' if d == 2 else 'check_vertex_face_shift'
    for selection in (None, verified):
        normalized = getattr(api, entry)(r, domain=domain, contacts=selection)
        assert normalized._contacts is (source if selection is None else verified)
        diag = api.validate_normalized_topology(normalized, domain, **{check: True})
        unavailable = any(i.code == 'RECIPROCAL_BOUNDARY_UNAVAILABLE'
                          for i in diag.issues)
        assert unavailable is (selection is None)
        _check_diagnosed_copy(normalized.cells, r)
    assert r.contacts is source
    assert all((_FINDINGS | _PROJECTION).isdisjoint(s)
               for cell in r.to_cells() for s in cell[sides])


@pytest.mark.parametrize('periodic, diagnosed', [(True, False), (False, True)])
def test_normalization_requires_periodic_diagnostics_to_mark(case, periodic, diagnosed):
    api, d, sides = case
    points, domain = _mixed_pair(d)
    if not periodic:
        domain = api.Box(((0., 1.),)*d)
    r = api.compute(points, domain=domain, contacts='reciprocal',
                    return_diagnostics=diagnosed,
                    **({'normalize': 'topology'} if d == 2 else {}))
    copies = [api.normalize_topology(r, domain=domain)]
    if d == 2:
        copies.append(r.require_normalized_topology())
    for normalized in copies:
        assert all(_FINDINGS.isdisjoint(s) for c in normalized.cells for s in c[sides])
