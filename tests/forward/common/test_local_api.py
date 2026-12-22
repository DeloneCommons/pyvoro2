"""Public route separation, operation-preserving exports and consumer behavior."""
from dataclasses import replace
from importlib import import_module
from itertools import product

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar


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
