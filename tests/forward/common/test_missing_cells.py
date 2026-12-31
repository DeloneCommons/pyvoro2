"""Missing operands in editable exports and diagnostic representations."""
from dataclasses import replace
import pickle

import numpy as np
import pytest

import pyvoro2 as spatial
from pyvoro2 import planar
from pyvoro2._internal.boundary_attribution import project_contacts


@pytest.fixture(params=[2, 3])
def dim(request):
    return request.param


def records(dim, x=.25):
    api = planar if dim == 2 else spatial
    kind = 'edges' if dim == 2 else 'faces'
    domain_type = planar.RectangularCell if dim == 2 else spatial.OrthorhombicCell
    domain = domain_type(((0., 1.),) * dim)
    points = [[a] + [.5] * (dim - 1) for a in (x, .75)]
    result = api.compute(points, domain=domain, ids=[11, 22],
                         contacts='reciprocal', boundary_measures=True)
    cells = result.to_cells()
    project_contacts(cells, result.contacts)
    return api, domain, result.contacts, kind, cells


def masked(value):
    array = np.ma.array(value, mask=False, copy=True)
    array.mask.flat[-1] = True
    return array


def annotate(dim):
    if dim == 2:
        return planar.annotate_edge_properties
    return spatial.annotate_face_properties


def unchanged(cells, field, operation):
    before = pickle.dumps(cells)
    with pytest.raises(ValueError, match=field):
        operation()
    assert pickle.dumps(cells) == before


@pytest.mark.parametrize('size', [1., 2.])
def test_last_boundary_index_and_last_vertex_never_change_first_descriptor(dim, size):
    domain = (planar if dim == 2 else spatial).Box(((0., size),)*dim)
    kind = 'edges' if dim == 2 else 'faces'
    name = 'length' if dim == 2 else 'area'
    vertices = np.eye(dim) * size
    vertices[-1] = 0.
    indices = np.arange(dim)
    expected = size if dim == 2 else size**2 / 2
    for mask in (None, np.ma.nomask, False):
        def data(value):
            if mask is None:
                return value.copy()
            return np.ma.array(value, mask=mask, copy=True)

        cells = [dict(id=i, site=data(vertices[0]), vertices=data(vertices),
                      note=np.ma.masked, **{kind: [dict(vertices=data(indices))]})
                 for i in range(2)]
        first = cells[0][kind][0]
        annotate(dim)(cells, domain)
        assert first[name] == pytest.approx(expected)
        assert cells[0]['note'] is np.ma.masked
        first[name] = 'unchanged'
        for owner, field in [(cells[-1][kind][0], 'vertices'), (cells[-1], 'vertices')]:
            original = owner[field]
            owner[field] = masked(original)
            unchanged(cells, field, lambda: annotate(dim)(cells, domain))
            owner[field] = original
        if dim == 3:
            cells[-1]['site'] = masked(cells[-1]['site'])
            unchanged(cells, 'site', lambda: annotate(dim)(cells, domain))
            cells[-1]['site'] = data(vertices[0])
            unchanged(cells, 'tol',
                      lambda: annotate(dim)(cells, domain, tol=masked(size)))


@pytest.mark.parametrize('field', ['occurrence', 'native_label', 'adjacent_cell',
                                   'adjacent_shift'])
def test_projected_contact_fields_are_checked_before_marking_or_annotating(dim, field):
    api, box, contacts, kind, cells = records(dim)
    first = cells[0][kind][0]
    first.update(orphan=True, length='unchanged', area='unchanged')
    last = cells[-1][kind][-1]
    if field == 'occurrence':
        last[field] = (last[field][0], masked(last[field][1]))
    else:
        last[field] = masked(last[field])
    unchanged(cells, field,
              lambda: api.analyze_tessellation(cells, box, contacts=contacts))
    unchanged(cells, field, lambda: annotate(dim)(cells, box, contacts=contacts))
    unchanged(cells, field, lambda: api.normalize_topology(
        cells, domain=box, copy_cells=False, contacts=contacts))
    # Aggregate-only analysis consumes no occurrence or projected identity fields.
    diag = api.analyze_tessellation(cells, box, contacts=contacts,
                                    **{'mark_' + kind: False})
    assert diag.ok and first['orphan'] is True


@pytest.mark.parametrize('x', [.25, .375])
@pytest.mark.parametrize('copy_cells', [False, True])
def test_normalization_and_staged_maps_check_the_last_cell(dim, x, copy_cells):
    api, box, contacts, kind, cells = records(dim, x)
    kwargs = dict(domain=box, contacts=contacts, copy_cells=copy_cells)
    original = api.normalize_topology(cells, domain=box, contacts=contacts)
    for operation in (api.normalize_vertices, api.normalize_topology):
        for owner in (cells[-1], cells[-1][kind][-1]):
            vertices = owner['vertices']
            owner['vertices'] = masked(vertices)
            unchanged(cells, 'vertices', lambda: operation(cells, **kwargs))
            owner['vertices'] = vertices
    stage = planar.normalize_edges if dim == 2 else spatial.normalize_edges_faces
    nv = api.normalize_vertices(cells, domain=box, contacts=contacts)
    bad = replace(nv, global_vertices=masked(nv.global_vertices))
    unchanged(nv.cells, 'global_vertices', lambda: stage(bad, **kwargs))
    for field in ('vertex_global_id', 'vertex_shift'):
        values = nv.cells[-1][field]
        nv.cells[-1][field] = masked(values)
        unchanged(nv.cells, field, lambda: stage(nv, **kwargs))
        nv.cells[-1][field] = values
    for mask in (np.ma.nomask, False):
        for cell in cells:
            cell['vertices'] = np.ma.array(cell['vertices'], mask=mask)
            for record in cell[kind]:
                record['vertices'] = np.ma.array(record['vertices'], mask=mask)
        result = api.normalize_topology(cells, **kwargs)
        np.testing.assert_array_equal(result.global_vertices, original.global_vertices)
        assert result.global_edges == original.global_edges
        assert api.validate_normalized_topology(result, box, level='strict').ok


@pytest.mark.parametrize('hidden', [False, True])
def test_diagnostics_guard_ids_and_empty_flags_before_annotations(dim, hidden):
    api, box, contacts, kind, cells = records(dim)
    first = cells[0][kind][0]
    first['orphan'] = True
    for check in (api.analyze_tessellation, api.validate_tessellation):
        def run(**kwargs):
            return check(cells, box, contacts=contacts, **kwargs)

        unchanged(cells, 'expected_ids', lambda: run(expected_ids=masked([11, 22])))
        cells[-1]['empty'] = masked(hidden)
        unchanged(cells, 'empty', run)
        del cells[-1]['empty']
        cells[-1]['id'] = masked(22)
        unchanged(cells, 'id', run)
        cells[-1]['id'] = 22
    for ids in ([11, 22], np.ma.array([11, 22]), np.ma.array([11, 22], mask=False)):
        diag = api.analyze_tessellation(cells, box, contacts=contacts, expected_ids=ids)
        assert diag.ok and not first['orphan']


@pytest.mark.parametrize('hidden', [0., .5])
def test_invalid_cell_measure_keeps_its_diagnostic_channel(dim, hidden):
    api, box, contacts, kind, cells = records(dim)
    cells[-1]['area' if dim == 2 else 'volume'] = masked(hidden)
    cells[0][kind][0]['orphan'] = True
    before = pickle.dumps(cells)
    diag = api.validate_tessellation(cells, box, contacts=contacts)
    assert not diag.ok
    assert 'INVALID_CELL_MEASURE' in {issue.code for issue in diag.issues}
    with pytest.raises(api.TessellationError) as exc:
        api.validate_tessellation(cells, box, contacts=contacts, level='strict')
    assert exc.value.diagnostics == diag
    assert pickle.dumps(cells) == before


def invalid(api, box, topology, field, **kwargs):
    diag = api.validate_normalized_topology(topology, box, **kwargs)
    assert not diag.ok
    assert any(issue.code == 'INVALID_NORMALIZED_REPRESENTATION'
               and field in issue.message for issue in diag.issues)
    assert diag.ok_incidence is None
    with pytest.raises(api.NormalizationError) as exc:
        api.validate_normalized_topology(topology, box, level='strict', **kwargs)
    assert exc.value.diagnostics == diag


def test_normalized_validation_reports_named_invalid_fields(dim):
    api, box, contacts, kind, cells = records(dim)
    topology = api.normalize_topology(cells, domain=box, contacts=contacts)
    cell = topology.cells[-1]
    global_boundaries = topology.global_edges if dim == 2 else topology.global_faces
    cell['empty'] = False
    for owner, names in [
        (cell, ('empty', 'vertices', 'vertex_global_id', 'vertex_shift',
                'edge_global_id' if dim == 2 else 'face_global_id')),
        (cell[kind][-1], ('vertices', 'adjacent_shift')),
        (global_boundaries[-1], ('vertices', 'vertex_shifts', 'cells', 'cell_shifts')),
    ]:
        for field in names:
            original = owner[field]
            owner[field] = masked(original)
            invalid(api, box, topology, field)
            owner[field] = original
    bad = replace(topology, global_vertices=masked(topology.global_vertices))
    invalid(api, box, bad, 'global_vertices')


@pytest.mark.parametrize('field', ['edges', 'edge_global_id'])
def test_spatial_incidence_reads_a_separate_local_edge_map(field):
    api, box, contacts, _, cells = records(3)
    topology = api.normalize_topology(cells, domain=box, contacts=contacts)
    expected = api.validate_normalized_topology(topology, box, check_incidence=True)
    cell = topology.cells[-1]
    values = cell[field]
    cell[field] = masked(values)
    assert api.validate_normalized_topology(topology, box).ok
    invalid(api, box, topology, field, check_incidence=True)
    for mask in (np.ma.nomask, False):
        cell[field] = np.ma.array(values, mask=mask)
        assert api.validate_normalized_topology(
            topology, box, check_incidence=True) == expected


@pytest.fixture
def periodic_topology():
    box = spatial.OrthorhombicCell(((0., 1.),) * 3)
    result = spatial.compute([[.25]*3, [.75]*3], domain=box, contacts='reciprocal')
    return box, spatial.normalize_topology(result, domain=box)


@pytest.mark.parametrize('form', [
    'tuple', 'record', 'structured', 'edges', 'pair', 'edge_global_id',
])
@pytest.mark.parametrize('hidden', [0, 1])
def test_incidence_checks_original_endpoints_and_ids_once(
    periodic_topology, form, hidden,
):
    box, topology = periodic_topology
    cell, other = topology.cells
    assert cell['edges'][0][0] == cell['edge_global_id'][0] == 0

    def check(value, level='basic'):
        edges = cell['edges'].copy()
        ids = cell['edge_global_id'].copy()
        if form == 'edge_global_id':
            ids[0] = value
            ids = iter(ids)
        elif form in ('structured', 'record'):
            array = np.array(edges, dtype=[('a', object), ('b', int)])
            array['a'][0] = value
            if form == 'record':
                edges[0] = array[0]
            else:
                edges = array
        else:
            pair = (value, edges[0][1])
            edges[0] = iter(pair) if form == 'pair' else pair
            if form == 'edges':
                edges = iter(edges)
        edited = dict(cell, edges=edges, edge_global_id=ids)
        data = replace(topology, cells=[edited, other])
        assert spatial.validate_normalized_topology(data, box).ok
        return spatial.validate_normalized_topology(
            data, box, level=level, check_incidence=True,
        )

    field = 'edge_global_id' if form == 'edge_global_id' else 'edges'
    diag = check(masked(hidden))
    assert not diag.ok and diag.ok_incidence is None
    assert diag.n_edges_low_incidence is diag.n_vertices_low_incidence is None
    assert any(issue.code == 'INVALID_NORMALIZED_REPRESENTATION'
               and field in issue.message for issue in diag.issues)
    with pytest.raises(spatial.NormalizationError, match=field) as exc:
        check(masked(hidden), level='strict')
    assert exc.value.diagnostics == diag
    expected = check(hidden)
    assert expected.ok and expected.n_edges_low_incidence == hidden
    for complete in (np.array(hidden), np.ma.array(hidden),
                     np.ma.array(hidden, mask=False)):
        assert check(complete, level='strict') == expected


def test_incidence_snapshots_each_endpoint_before_reading_the_next(periodic_topology):
    box, topology = periodic_topology
    cell = topology.cells[0]

    def pair(missing):
        index = np.ma.array(0, mask=missing)
        yield index
        index[()] = 1
        yield index

    # (0, 1) has a different image anchor from the overwritten (1, 1).
    cell['edges'][0] = pair(False)
    diag = spatial.validate_normalized_topology(topology, box, check_incidence=True)
    assert diag.n_edges_low_incidence == 0
    cell['edges'][0] = pair(True)
    with pytest.raises(spatial.NormalizationError, match='edges'):
        spatial.validate_normalized_topology(
            topology, box, check_incidence=True, level='strict',
        )


@pytest.mark.parametrize('field', ['edges', 'edge_global_id'])
def test_incidence_checks_unpaired_tail_for_masks(periodic_topology, field):
    box, topology = periodic_topology
    values = topology.cells[0][field]
    values.extend([values[0], np.ma.masked])
    invalid(spatial, box, topology, field, check_incidence=True)


@pytest.mark.parametrize('field', ['edges', 'edge_global_id'])
def test_empty_cell_streams_still_reject_missing_entries(periodic_topology, field):
    box, topology = periodic_topology
    cell = topology.cells[0]
    cell['empty'] = True
    missing = masked(0)
    if field == 'edges':
        missing = iter((missing, 1))
    cell[field] = iter([missing])
    assert spatial.validate_normalized_topology(topology, box).ok
    with pytest.raises(spatial.NormalizationError, match=field) as exc:
        spatial.validate_normalized_topology(
            topology, box, check_incidence=True, level='strict',
        )
    assert exc.value.diagnostics.n_edges_low_incidence is None


def test_contact_lookup_and_iterators_preserve_occurrences(dim):
    api, box, contacts, kind, cells = records(dim)
    for cid in (11, 22):
        assert contacts.for_cell(cid)[0] is contacts[cid, 0]
        with pytest.raises(ValueError, match='cell_id'):
            contacts.for_cell(masked(cid))
        with pytest.raises(ValueError, match='occurrence'):
            contacts[masked(cid), 0]
    cells[-1][kind][-1]['vertices'] = masked(cells[-1][kind][-1]['vertices'])
    unchanged(cells, 'vertices', lambda: annotate(dim)(iter(cells), box))
    cells[-1]['empty'] = np.ma.masked
    unchanged(cells, 'empty', lambda: api.analyze_tessellation(iter(cells), box))


@pytest.mark.parametrize('name', ['vertices', 'vertex_shifts'])
def test_planar_incidence_checks_unreferenced_global_edges(name):
    api, box, contacts, _, cells = records(2)
    topology = api.normalize_topology(cells, domain=box, contacts=contacts)
    extra = dict(topology.global_edges[-1])
    extra[name] = masked(extra[name])
    topology.global_edges.append(extra)
    assert api.validate_normalized_topology(topology, box).ok
    invalid(api, box, topology, name, check_incidence=True)


def test_complete_contact_shifts_and_unused_metadata(dim):
    api, box, contacts, kind, cells = records(dim)
    last = cells[-1][kind][-1]
    shift = last['adjacent_shift']
    name = 'length' if dim == 2 else 'area'
    for value in (shift, np.asarray(shift), np.ma.array(shift),
                  np.ma.array(shift, mask=False)):
        last.update(adjacent_shift=value, user_note={'untouched': np.ma.masked})
        cells[-1]['empty'] = np.ma.array(False, mask=False)
        annotate(dim)(cells, box, contacts=contacts)
        assert last[name] == contacts[last['occurrence']].measure
        assert api.analyze_tessellation(cells, box, contacts=contacts).ok
        topology = api.normalize_topology(cells, domain=box, contacts=contacts)
        assert api.validate_normalized_topology(topology, box, level='strict').ok
        assert last['user_note']['untouched'] is np.ma.masked


@pytest.mark.parametrize('wrapped', [False, True])
def test_missing_boundary_records_cannot_partially_reset_flags(dim, wrapped):
    api, box, contacts, kind, cells = records(dim)
    cells[0][kind][0]['orphan'] = True
    last = cells[-1][kind]
    if wrapped:
        cells[-1][kind] = masked(last)
    else:
        last[-1] = np.ma.masked
    for check in (True, False):
        unchanged(cells, kind, lambda: api.analyze_tessellation(
            cells, box, contacts=contacts, check_reciprocity=check,
        ))
    unchanged(cells, kind, lambda: annotate(dim)(cells, box, contacts=contacts))
    unchanged(cells, kind, lambda: project_contacts(cells, contacts))


def test_contact_projection_does_not_bind_earlier_cells_on_a_bad_occurrence(dim):
    api, box, contacts, kind, _ = records(dim)
    points = [[a] + [.5] * (dim - 1) for a in (.25, .75)]
    result = api.compute(points, domain=box, ids=[11, 22], contacts='reciprocal')
    cells = result.to_cells()
    last = cells[-1][kind][-1]
    last['occurrence'] = (22, masked(last['occurrence'][1]))
    unchanged(cells, 'occurrence', lambda: project_contacts(cells, result.contacts))


def test_boundary_collections_and_scalar_pool_use_the_representation_channel(dim):
    api, box, contacts, kind, cells = records(dim)
    topology = api.normalize_topology(cells, domain=box, contacts=contacts)
    invalid(api, box, replace(topology, global_vertices=np.ma.masked),
            'global_vertices')
    last = topology.cells[-1]
    records_here = last[kind]
    last[kind] = masked(records_here)
    invalid(api, box, topology, kind)
    for mask in (np.ma.nomask, False):
        last[kind] = np.ma.array(records_here, mask=mask)
        assert api.validate_normalized_topology(topology, box, level='strict').ok


def test_missing_normalized_collections_report_invalid_representation(dim):
    api, box, contacts, _, cells = records(dim)
    topology = api.normalize_topology(cells, domain=box, contacts=contacts)
    for name in ['cells', 'global_edges'] + (['global_faces'] if dim == 3 else []):
        for bad in (np.ma.masked, masked(getattr(topology, name))):
            invalid(api, box, replace(topology, **{name: bad}), name)


@pytest.mark.parametrize('name', ['bounds', 'periodic'])
def test_domain_checked_before_comparing_with_saved_contact_geometry(dim, name):
    api, box, contacts, kind, cells = records(dim)
    cells[0][kind][0]['orphan'] = True
    # Compare both a separate domain and the very same object kept by the
    # capture. Equality can skip a field entirely in the latter case.
    for domain in (replace(box), box):
        value = getattr(domain, name)
        object.__setattr__(domain, name, masked(value))
        unchanged(cells, name, lambda: annotate(dim)(cells, domain, contacts=contacts))
        for operation in (api.normalize_vertices, api.normalize_topology):
            unchanged(cells, name, lambda: operation(
                cells, domain=domain, contacts=contacts, copy_cells=False,
            ))
        object.__setattr__(domain, name, value)


def test_one_shot_collections_do_not_hide_missing_records(dim):
    api, box, contacts, kind, cells = records(dim)

    class Once:
        def __init__(self, values):
            self.values = values

        def __iter__(self):
            assert self.values is not None, 'iterable consumed twice'
            values, self.values = self.values, None
            return iter(values)

    first = cells[0][kind][0]
    first['orphan'] = True
    with pytest.raises(ValueError, match='contacts'):
        annotate(dim)(cells, box, contacts=np.ma.masked)
    vertices = cells[-1]['vertices']
    cells[-1]['vertices'] = masked(vertices)
    unchanged(cells, 'vertices', lambda: annotate(dim)(Once(cells), box))
    cells[-1]['vertices'] = vertices
    last = cells[-1][kind]
    cells[-1][kind] = Once([*last, np.ma.masked])
    with pytest.raises(ValueError, match=kind):
        api.analyze_tessellation(Once(cells), box, contacts=contacts,
                                 check_reciprocity=False)
    assert first['orphan'] is True
    cells[-1][kind] = Once(last)
    annotate(dim)(Once(cells), box, contacts=contacts)
    assert last[-1]['length' if dim == 2 else 'area'] > 0.
