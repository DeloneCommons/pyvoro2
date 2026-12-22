"""Targeted PR #187 acceptance controls for normalization and reannotation."""
import copy
import importlib

import numpy as np
import pytest


def finite_case(dim, *, periodic=False):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    cls = api.RectangularCell if dim == 2 else api.OrthorhombicCell
    domain = cls(((0., 1.),)*dim, periodic=(periodic,)*dim)
    kind = 'edges' if dim == 2 else 'faces'
    result = api.compute([[.5]*dim], domain=domain, contacts='reciprocal')
    build = api.normalize_edges if dim == 2 else api.normalize_edges_faces
    return api, domain, result, kind, build


def cycles(cell, kind):
    return [tuple(tuple(cell['vertices'][i]) for i in boundary['vertices'])
            for boundary in cell[kind]]


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('periodic', [False, True])
def test_coherent_local_vertex_renumbering_preserves_ordered_geometry(dim, periodic):
    api, domain, result, kind, _ = finite_case(dim, periodic=periodic)
    cells = result.to_cells()
    cell = cells[0]
    del cell['adjacency']
    original = cycles(cell, kind)
    n = len(cell['vertices'])
    cell['vertices'].reverse()
    for boundary in cell[kind]:
        boundary['vertices'] = [n-1-i for i in boundary['vertices']]
    assert cycles(cell, kind) == original
    normalized = api.normalize_topology(cells, domain=domain, contacts=result.contacts)
    assert api.validate_normalized_topology(normalized, domain, level='strict').ok
    assert cycles(normalized.cells[0], kind) == original


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('boundaries', [False, True])
@pytest.mark.parametrize('edit', ['coordinate', 'multiplicity'])
def test_finite_pool_rejects_coordinate_and_multiplicity_edits(dim, boundaries, edit):
    api, domain, result, kind, _ = finite_case(dim)
    cells = result.to_cells()
    if not boundaries:
        del cells[0][kind]
    expected = copy.copy(result).derive_contacts(measures=True)
    vertices = cells[0]['vertices']
    if edit == 'coordinate':
        # Even a single representable step must not be hidden by normalization tol.
        vertices[0][0] = np.nextafter(vertices[0][0], np.inf)
    else:
        original_points = set(map(tuple, vertices))
        vertices.append(list(vertices[0]))
        assert set(map(tuple, vertices)) == original_points
    with pytest.raises(ValueError, match='cell geometry disagrees with attribution'):
        api.normalize_vertices(cells, domain=domain, contacts=result.contacts)
    assert result.derive_contacts(measures=True).rows == expected.rows


@pytest.mark.parametrize('dim', [2, 3])
def test_renumbering_without_boundary_remapping_still_refuses(dim):
    api, domain, result, kind, build = finite_case(dim)
    cells = result.to_cells()
    original = cycles(cells[0], kind)
    cells[0]['vertices'].reverse()
    assert cycles(cells[0], kind) != original
    # Finite vertex-only normalization consumes the unchanged coordinate multiset.
    vertices = api.normalize_vertices(cells, domain=domain, contacts=result.contacts)
    # Topology must still check each original ordered occurrence.
    with pytest.raises(ValueError, match='boundary geometry disagrees'):
        build(vertices, domain=domain)


@pytest.mark.parametrize('dim', [2, 3])
def test_malformed_normalized_cell_preserves_diagnostic_and_exception_contract(dim):
    api, domain, result, _, build = finite_case(dim)
    vertices = api.normalize_vertices(result, domain=domain)
    vertices.cells[0] = None
    diagnostic = api.validate_normalized_topology(vertices, domain)
    assert not diagnostic.ok
    assert any(issue.code == 'INVALID_NORMALIZED_REPRESENTATION'
               for issue in diagnostic.issues)
    with pytest.raises(api.NormalizationError):
        api.validate_normalized_topology(vertices, domain, level='strict')
    with pytest.raises(ValueError, match='must be a dict'):
        build(vertices, domain=domain)


@pytest.mark.parametrize('dim', [2, 3])
def test_empty_unselected_wrapper_cannot_adopt_nonempty_foreign_contacts(dim):
    api, domain, other, _, build = finite_case(dim)
    empty = api.compute(np.empty((0, dim)), domain=domain, contacts='retain')
    unselected = api.normalize_vertices(empty, domain=domain)
    assert unselected.cells == [] and unselected._contacts is None
    assert other.contacts.rows
    with pytest.raises(ValueError, match='no capture association'):
        build(unselected, domain=domain, contacts=other.contacts)
    assert unselected._contacts is None and empty.contacts is None

    # An associated structured empty result can select its own empty table.
    own = empty.derive_contacts('identity')
    selected = api.normalize_vertices(empty, domain=domain, contacts=own)
    assert build(selected, domain=domain, contacts=own)._contacts is own

    # A previous wrapper selection witnesses its operation even after extraction.
    associated = api.normalize_vertices(other, domain=domain)
    associated.cells.clear()
    assert build(associated, domain=domain,
                 contacts=other.contacts)._contacts is other.contacts
    other.to_cells().clear()
    structured = api.normalize_vertices(other, domain=domain, contacts=other.contacts)
    assert build(structured, domain=domain)._contacts is other.contacts


@pytest.mark.parametrize('raw_vertices', [False, True])
def test_shared_planar_edges_clear_stale_properties_on_explicit_reannotation(
        raw_vertices):
    import pyvoro2.planar as api
    domain = api.Box(((0., 1.),)*2)
    result = api.compute([[.25, .5], [.75, .5]], domain=domain, normalize='topology',
                         return_geometry=raw_vertices)
    view = result.normalized_topology
    api.annotate_edge_properties(view.cells, domain, contacts=result.contacts)
    owned = ('length', 'midpoint', 'normal', 'tangent', 'other_site')
    edges = [edge for cell in view.cells for edge in cell['edges']]
    assert any(edge['other_site'] is not None for edge in edges)
    assert all(a is b for a, b in zip(
        edges, [edge for cell in result.normalized_vertices.cells
                for edge in cell['edges']]))
    exported = result.to_cells()
    assert all(('edges' in c) == raw_vertices for c in exported)
    assert all('other_site' not in e for c in exported for e in c.get('edges', ()))
    for edge in edges:
        edge['user_note'] = 'preserve me'
    snapshot = [[copy.deepcopy(edge[key]) for key in owned] for edge in edges]
    result.derive_contacts('reciprocal', measures=True)
    assert [[edge[key] for key in owned] for edge in edges] == snapshot
    if not raw_vertices:
        for cell in view.cells:
            del cell['vertices']
    api.annotate_edge_properties(view.cells, domain)
    assert all(edge['other_site'] is None for edge in edges)
    assert all(edge['user_note'] == 'preserve me' for edge in edges)
    if raw_vertices:
        assert all(edge['length'] > 0 and edge['midpoint'] is not None
                   for edge in edges)
    else:
        assert all(edge[key] is None for edge in edges for key in owned)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('copy_cells', [False, True])
@pytest.mark.parametrize('entry', ['normalize_vertices', 'normalize_topology'])
def test_empty_raw_normalization_requires_source(dim, copy_cells, entry):
    api, domain, other, _, _ = finite_case(dim)
    cells = []
    assert other.contacts.rows
    with pytest.raises(ValueError, match='no capture association'):
        getattr(api, entry)(cells, domain=domain, contacts=other.contacts,
                            copy_cells=copy_cells)
    assert cells == []


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('copy_cells', [False, True])
@pytest.mark.parametrize('entry', ['normalize_vertices', 'normalize_topology'])
@pytest.mark.parametrize('source_kind', [
    'empty_result', 'cleared_result', 'selected_vertices', 'selected_topology'])
def test_associated_empty_normalization_keeps_source(
        dim, copy_cells, entry, source_kind):
    api, domain, result, _, build = finite_case(dim)
    if source_kind == 'empty_result':
        result = api.compute(np.empty((0, dim)), domain=domain, contacts='reciprocal')
    source = result
    if source_kind.startswith('selected_'):
        normalize = (api.normalize_vertices if source_kind == 'selected_vertices'
                     else api.normalize_topology)
        source = normalize(result, domain=domain)
        assert source._contacts is result.contacts
        source.cells.clear()
    table = result.contacts
    if source_kind == 'cleared_result':
        cells = source.to_cells()
        cells.clear()
        with pytest.raises(ValueError, match='no capture association'):
            getattr(api, entry)(cells, domain=domain, contacts=table,
                                copy_cells=copy_cells)
        assert len(source.cells) == 1
        return
    if source is result and not copy_cells:
        with pytest.raises(ValueError, match='to_cells'):
            getattr(api, entry)(source, domain=domain, copy_cells=False)
        return
    assert bool(table.rows) is (source_kind != 'empty_result')
    for selection in (None, table):
        normalized = getattr(api, entry)(source, domain=domain, contacts=selection,
                                         copy_cells=copy_cells)
        assert normalized.cells == [] and normalized._contacts is table
        assert (normalized.cells is source.cells) is (not copy_cells)
        staged = build(normalized, domain=domain, copy_cells=copy_cells)
        assert staged.cells == [] and staged._contacts is table
        assert (staged.cells is normalized.cells) is (not copy_cells)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('copy_cells', [False, True])
@pytest.mark.parametrize('entry', ['normalize_vertices', 'normalize_topology'])
def test_empty_raw_normalization_without_nonempty_table(dim, copy_cells, entry):
    api, domain, _, _, build = finite_case(dim)
    empty = api.compute(np.empty((0, dim)), domain=domain, contacts='reciprocal')
    assert not empty.contacts.rows
    for selection in (None, empty.contacts):
        cells = []
        normalized = getattr(api, entry)(cells, domain=domain, contacts=selection,
                                         copy_cells=copy_cells)
        assert normalized.cells == [] and normalized._contacts is selection
        assert (normalized.cells is cells) is (not copy_cells)
        staged = build(normalized, domain=domain, copy_cells=copy_cells)
        assert staged.cells == [] and staged._contacts is selection


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('copy_cells', [False, True])
@pytest.mark.parametrize('entry', ['normalize_vertices', 'normalize_topology'])
def test_nonempty_subset_normalization_preserves_selection(dim, copy_cells, entry):
    api, domain, _, _, _ = finite_case(dim)
    points = [[.25]+[.5]*(dim-1), [.75]+[.5]*(dim-1)]
    result = api.compute(points, domain=domain, contacts='reciprocal')
    foreign = api.compute(points, domain=domain, contacts='reciprocal').contacts
    cells = result.to_cells()[:1]
    normalize = getattr(api, entry)
    normalized = normalize(cells, domain=domain, contacts=result.contacts,
                           copy_cells=copy_cells)
    assert normalized._contacts is result.contacts
    assert [cell['id'] for cell in normalized.cells] == [result.cells[0].site_id]
    assert (normalized.cells is cells) is (not copy_cells)
    for source in (result, normalized, cells):
        with pytest.raises(ValueError, match='attribution|contacts'):
            normalize(source, domain=domain, contacts=foreign, copy_cells=copy_cells)
