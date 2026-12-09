"""Raw consumer association follows immutable occurrences, never list order."""
import copy
import importlib
import pickle
from dataclasses import replace

import numpy as np
import pytest

from pyvoro2.edge_properties import annotate_edge_properties
from pyvoro2.face_properties import annotate_face_properties
from pyvoro2._internal.boundary_attribution import project_contacts


def fixture(dim, reflected=False):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    if reflected:
        basis = np.array([[-1., .2, .3], [.1, 1.4, .2], [.2, .3, 1.7]])
        domain = api.PeriodicCell(basis, origin=[.1, -.2, .4])
        points = np.random.default_rng(42).random((4, 3)) @ basis + domain.origin
    else:
        domain = api.Box(((0, 2), (0, 1), (0, 1.5))[:dim])
        points = np.array([[.3, .4, .3], [1.2, .7, .9], [1.7, .2, .6]])[:, :dim]
    result = api.compute(points, domain=domain,
                         contacts='reciprocal', boundary_measures=True)
    kind = 'edges' if dim == 2 else 'faces'
    annotate = annotate_edge_properties if dim == 2 else annotate_face_properties
    return api, domain, points, result, kind, annotate


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('structured', [False, True])
@pytest.mark.parametrize('copy_cells', [False, True])
def test_normalization_copy_and_inplace_ownership(dim, structured, copy_cells):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    domain = api.Box(((0., 1.),) * dim)
    result = api.compute([[.5] * dim], domain=domain,
                         contacts='reciprocal', boundary_measures=True)
    before = tuple(result.contacts.rows)
    normalized = api.normalize_topology(result if structured else result.cells,
                                        domain=domain, copy_cells=copy_cells)
    assert (normalized.cells is result.cells) is (not copy_cells)
    assert ('vertex_global_id' in result.cells[0]) is (not copy_cells)
    assert 'edge_global_id' in normalized.cells[0]
    if dim == 3:
        assert 'face_global_id' in normalized.cells[0]
    assert tuple(result.contacts.rows) == before
    if copy_cells:
        assert normalized.cells[0]['vertices'] is result.cells[0]['vertices']


@pytest.mark.parametrize('dim,reflected', [(2, False), (3, False), (3, True)])
@pytest.mark.parametrize('copy_method', [
    lambda x: x, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
def test_properties_follow_reordered_occurrences(dim, reflected, copy_method):
    _, domain, _, result, kind, annotate = fixture(dim, reflected)
    result = copy_method(result)
    original_rows = tuple(result.contacts.rows)
    annotate(result, domain)
    fields = ('length', 'midpoint', 'normal', 'other_site') if dim == 2 else (
        'area', 'centroid', 'normal', 'other_site')
    before = {b['attribution'].occurrence: tuple(copy.deepcopy(b[k]) for k in fields)
              for c in result.cells for b in c[kind]}
    for cell in result.cells:
        cell[kind].reverse()
        for boundary in cell[kind]:
            boundary['user_note'] = 'retained'
    annotate(result, domain)
    annotate(result.cells, domain, contacts=result.contacts)
    for cell in result.cells:
        for boundary in cell[kind]:
            assert tuple(boundary[k] for k in fields) == before[
                boundary['attribution'].occurrence]
            assert boundary['user_note'] == 'retained'
    assert tuple(result.contacts.rows) == original_rows


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('consumer', ['properties', 'normalization', 'diagnostics'])
def test_foreign_or_swapped_attached_rows_refuse(dim, consumer):
    api, domain, points, result, kind, annotate = fixture(dim)
    other = api.compute(points + .01, domain=domain,
                        contacts='reciprocal', boundary_measures=True)
    cell = result.cells[0]
    original = cell[kind][0]['attribution']
    for wrong in (cell[kind][1]['attribution'], other.cells[0][kind][0]['attribution']):
        cell[kind][0]['attribution'] = wrong
        with pytest.raises(ValueError, match='attribution|geometry|occurrence'):
            if consumer == 'properties':
                annotate(result, domain)
            elif consumer == 'normalization':
                api.normalize_topology(result, domain=domain)
            else:
                api.analyze_tessellation(result, domain)
    cell[kind][0]['attribution'] = original


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('consumer', [
    'properties', 'diagnostics', 'aggregate_diagnostics'])
@pytest.mark.parametrize('structured', [False, True])
def test_explicit_foreign_table_refuses(dim, consumer, structured):
    api, domain, points, result, _, annotate = fixture(dim)
    other = api.compute(points, domain=domain,
                        contacts='reciprocal', boundary_measures=True)
    with pytest.raises(ValueError, match='attribution|contacts'):
        function = annotate if consumer == 'properties' else api.analyze_tessellation
        value = result if structured else result.cells
        kwargs = ({'mark_edges' if dim == 2 else 'mark_faces': False}
                  if consumer == 'aggregate_diagnostics' else {})
        function(value, domain, contacts=other.contacts, **kwargs)


@pytest.mark.parametrize('dim', [2, 3])
def test_properties_without_attached_attribution_drop_historical_image_claims(dim):
    _, domain, _, result, kind, annotate = fixture(dim)
    annotate(result, domain)
    for cell in result.cells:
        for boundary in cell[kind]:
            del boundary['attribution']
    result.cells[0]['vertices'][0][0] += .01
    annotate(result.cells, domain)
    assert all(b['other_site'] is None for c in result.cells for b in c[kind])


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('field,value', [
    ('adjacent_cell', 999), ('native_label', 999), ('adjacent_shift', None)])
def test_consumed_identity_projection_must_agree(dim, field, value):
    api, domain, _, result, kind, annotate = fixture(dim)
    boundary = next(b for c in result.cells for b in c[kind]
                    if b['attribution'].adjacent_cell is not None)
    boundary[field] = value
    with pytest.raises(ValueError, match='attribution'):
        annotate(result, domain)
    with pytest.raises(ValueError, match='attribution'):
        api.normalize_topology(result, domain=domain)


@pytest.mark.parametrize('dim,reflected', [(2, False), (3, False), (3, True)])
@pytest.mark.parametrize('consumer', ['properties', 'normalization'])
def test_changed_consumed_geometry_refuses(dim, reflected, consumer):
    api, domain, _, result, kind, annotate = fixture(dim, reflected)
    row = result.cells[0][kind][0]
    result.cells[0]['vertices'][row['vertices'][0]][0] += 1e-5
    with pytest.raises(ValueError, match='geometry|attribution'):
        if consumer == 'properties':
            annotate(result, domain)
        else:
            api.normalize_topology(result, domain=domain)


@pytest.mark.parametrize('dim', [2, 3])
def test_diagnostic_marks_follow_occurrences_without_consuming_geometry(dim):
    api, domain, _, result, kind, _ = fixture(dim)
    target = next(r for r in result.contacts if r.adjacent_cell is not None)
    table = replace(result.contacts, rows=tuple(
        replace(r, reciprocal=None, issues=('missing_counterpart',))
        if r is target else r for r in result.contacts))
    result = replace(result, contacts=table)
    project_contacts(result.cells, table)
    for cell in result.cells:
        cell[kind].reverse()
        cell['vertices'] = []  # marking uses the row, not finite geometry
    diagnostics = api.analyze_tessellation(result, domain)
    assert any(i.code == 'MISSING_RECIPROCAL' for i in diagnostics.issues)
    for cell in result.cells:
        for boundary in cell[kind]:
            assert boundary.get('orphan', False) is (
                boundary['attribution'].occurrence == target.occurrence)


def test_face_properties_ignore_unconsumed_wall_site():
    import pyvoro2 as pv
    domain = pv.Box(((0., 1.),)*3)
    result = pv.compute([[.5]*3], domain=domain,
                        contacts='reciprocal', boundary_measures=True)
    before = tuple(result.contacts.rows)
    annotate_face_properties(result, domain)
    faces = result.cells[0]['faces']
    expected = copy.deepcopy([(f['area'], f['centroid'], f['normal']) for f in faces])
    result.cells[0]['site'][0] += .01
    annotate_face_properties(result, domain)
    assert [(f['area'], f['centroid'], f['normal']) for f in faces] == expected
    assert all(f['other_site'] is None and f['intersection'] is None for f in faces)
    assert tuple(result.contacts.rows) == before


def test_face_intersection_refuses_changed_consumed_site():
    _, domain, _, result, _, annotate = fixture(3)
    result.cells[0]['site'][0] += .01
    with pytest.raises(ValueError, match='consumed site geometry'):
        annotate(result, domain)


def test_unattributed_degenerate_face_clears_previous_image_properties():
    import pyvoro2 as pv
    domain = pv.Box(((0., 1.),)*3)
    result = pv.compute([[.25, .5, .5], [.75, .5, .5]], domain=domain,
                        contacts='reciprocal', boundary_measures=True)
    rows = tuple(result.contacts.rows)
    annotate_face_properties(result, domain)
    face = next(f for f in result.cells[0]['faces']
                if f['attribution'].adjacent_cell == 1)
    assert face['other_site'] is not None and face['intersection'] is not None
    del face['attribution']
    del face['adjacent_shift']
    face['vertices'] = face['vertices'][:2]
    annotate_face_properties(result, domain)
    assert face['area'] == 0.
    for key in ('centroid', 'normal', 'other_site', 'intersection',
                'intersection_inside', 'intersection_centroid_dist',
                'intersection_edge_min_dist'):
        assert face[key] is None
    assert tuple(result.contacts.rows) == rows
