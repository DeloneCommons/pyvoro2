"""Raw consumer association follows immutable occurrences, never list order."""
import copy
import importlib
import pickle
from dataclasses import replace

import numpy as np
import pytest

from pyvoro2.edge_properties import annotate_edge_properties
from pyvoro2.face_properties import annotate_face_properties
from pyvoro2._internal.boundary_association import BoundaryAssociation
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


def annotation_case(field, expected):
    """Control original metadata independently of the attribution predicates."""
    _, domain, _, result, kind, _ = fixture(2)
    cell, boundary = next((c, b) for c in result.cells for b in c[kind]
                          if b['attribution'].adjacent_cell is not None)
    original = boundary['attribution']
    capture = result.contacts._capture
    if field == 'native_label':
        evidence = capture.evidence
        i = result.contacts._owner_index[cell['id']]
        generator = evidence.generators[i]
        generator = replace(generator, boundaries=tuple(
            replace(b, native_label=expected) if b.ordinal == original.occurrence[1]
            else b for b in generator.boundaries))
        capture = replace(capture, evidence=replace(evidence, generators=tuple(
            generator if k == i else g for k, g in enumerate(evidence.generators))))
    row_field = 'anchor_shift' if field == 'adjacent_shift' else field
    row = replace(original, **{row_field: expected})
    table = replace(result.contacts, _capture=capture, rows=tuple(
        row if r is original else r for r in result.contacts))
    project_contacts(result.cells, table)
    return BoundaryAssociation(table, domain), cell, boundary


@pytest.mark.parametrize('field', ['native_label', 'adjacent_cell'])
@pytest.mark.parametrize('integer', [np.int64, np.uint64])
def test_wide_scalar_identity_annotations_compare_exactly(field, integer):
    expected = 2**53 + 1
    association, cell, boundary = annotation_case(field, expected)
    boundary[field] = integer(expected)
    assert association.resolve(cell, boundary)[1] is boundary['attribution']
    boundary[field] = integer(expected - 1)
    with pytest.raises(ValueError, match='disagrees with boundary attribution'):
        association.resolve(cell, boundary)


@pytest.mark.parametrize('expected,raw,edited', [
    ((2**53 + 1, 0), (np.uint64(2**53 + 1), np.int64(0)),
     (np.uint64(2**53), np.int64(0))),
    ((-2**53 - 1, 2**53 + 1), [np.int64(-2**53 - 1), np.uint64(2**53 + 1)],
     [np.int64(-2**53), np.uint64(2**53 + 1)]),
    ((2**63 + 1, -2**53 - 1), (np.uint64(2**63 + 1), np.int64(-2**53 - 1)),
     (np.uint64(2**63 + 2), np.int64(-2**53 - 1))),
    ((2**100 + 1, 0), np.array([2**100 + 1, 0], dtype=object),
     np.array([2**100, 0], dtype=object)),
])
def test_wide_shift_annotations_compare_exactly(expected, raw, edited):
    association, cell, boundary = annotation_case('adjacent_shift', expected)
    boundary['adjacent_shift'] = raw
    assert association.resolve(cell, boundary)[1] is boundary['attribution']
    boundary['adjacent_shift'] = edited
    with pytest.raises(ValueError, match='disagrees with boundary attribution'):
        association.resolve(cell, boundary)


@pytest.mark.parametrize('representation', [
    tuple, list, range,
    lambda x: np.array(x, dtype=np.int64),
    lambda x: np.array(x, dtype=np.uint64),
    lambda x: np.array(x, dtype=object),
    lambda x: (np.int32(x[0]), np.uint64(x[1])),
])
def test_ordinary_integer_annotation_representations(representation):
    association, cell, boundary = annotation_case('adjacent_shift', (0, 1))
    boundary['adjacent_shift'] = (range(2) if representation is range else
                                  representation((0, 1)))
    boundary['native_label'] = np.int32(boundary['native_label'])
    boundary['adjacent_cell'] = np.uint64(boundary['adjacent_cell'])
    assert association.resolve(cell, boundary)[1] is boundary['attribution']


@pytest.mark.parametrize('field,raw', [
    ('adjacent_shift', None), ('adjacent_shift', (0,)),
    ('adjacent_shift', (0, 0, 0)), ('adjacent_shift', [[0, 0]]),
    ('adjacent_shift', np.array(0)), ('adjacent_shift', np.zeros(2)),
    ('adjacent_shift', (np.array(0), 0)), ('adjacent_shift', (True, 0)),
    ('adjacent_shift', (np.bool_(False), 0)), ('adjacent_shift', {0: 0, 1: 0}),
    ('adjacent_cell', None), ('adjacent_cell', 1.),
    ('adjacent_cell', np.array(1)), ('adjacent_cell', True),
    ('native_label', np.bool_(True)), ('native_label', 1+0j),
])
def test_annotation_shape_type_and_none_are_strict(field, raw):
    expected = (0, 0) if field == 'adjacent_shift' else 1
    association, cell, boundary = annotation_case(field, expected)
    boundary[field] = raw
    with pytest.raises(ValueError, match='integers|disagrees'):
        association.resolve(cell, boundary)


@pytest.mark.parametrize('field,edited', [
    ('adjacent_cell', 0), ('adjacent_shift', (0, 0))])
def test_unrequested_identity_annotations_only_match_none(field, edited):
    import pyvoro2.planar as pv
    result = pv.compute([[.5, .5]], domain=pv.Box(((0, 1),)*2), contacts='retain')
    cell = result.cells[0]
    boundary = cell['edges'][0]
    association = BoundaryAssociation()
    assert boundary[field] is None
    assert association.resolve(cell, boundary)[1].anchor_shift is None
    boundary[field] = edited
    with pytest.raises(ValueError, match='disagrees'):
        association.resolve(cell, boundary)


@pytest.mark.parametrize('edited_field', ['id', '_contact_occurrence'])
def test_wide_owner_identity_is_exact(edited_field):
    import pyvoro2.planar as pv
    owner = 2**53 + 1
    result = pv.compute([[.5, .5]], ids=[owner],
                        domain=pv.Box(((0, 1),)*2), contacts='identity')
    cell = result.cells[0]
    boundary = cell['edges'][0]
    ordinal = boundary['_contact_occurrence'][1]
    cell['id'] = np.uint64(owner)
    boundary['_contact_occurrence'] = (np.uint64(owner), ordinal)
    association = BoundaryAssociation(result.contacts)
    assert association.resolve(cell, boundary)[1].occurrence == (owner, ordinal)
    if edited_field == 'id':
        cell['id'] = np.uint64(owner - 1)
    else:
        boundary['_contact_occurrence'] = (np.uint64(owner - 1), ordinal)
    with pytest.raises(ValueError, match='foreign to its captured owner'):
        association.resolve(cell, boundary)


class CountedCaptureTuple(tuple):
    """Count iteration; forbid per-occurrence linear membership/index searches."""
    visits = 0

    def __iter__(self):
        for value in super().__iter__():
            self.visits += 1
            yield value

    def __contains__(self, value):
        pytest.fail('linear capture membership search')

    def index(self, value, *args):
        pytest.fail('linear capture index search')


@pytest.mark.parametrize('n', [4, 16])
@pytest.mark.parametrize('product', ['retain', 'identity', 'deferred'])
def test_association_indexes_each_capture_owner_and_boundary_once(n, product):
    import pyvoro2.planar as pv
    result = pv.compute(np.random.default_rng(179).uniform(.05, .95, (n, 2)),
                        domain=pv.Box(((0, 1),)*2),
                        contacts='identity' if product == 'identity' else 'retain')
    table = (result.derive_contacts('identity') if product == 'deferred'
             else result.contacts)
    evidence = result._contact_capture.evidence
    owners = CountedCaptureTuple(evidence.external_ids)
    generators = tuple(replace(g, boundaries=CountedCaptureTuple(g.boundaries[::-1]))
                       for g in evidence.generators)
    capture = replace(result._contact_capture, evidence=replace(
        evidence, external_ids=owners, generators=generators))
    table = replace(table, _capture=capture) if table is not None else None
    for cell in result.cells:
        cell['_contact_capture'] = capture
        if product == 'identity':
            cell['_contacts'] = table
    owners.visits = 0  # The materialized table already built its owner index.
    association = BoundaryAssociation(table if product == 'deferred' else None)
    for _ in range(2):
        for cell in result.cells[::-1]:
            for boundary in cell['edges'][::-1]:
                _, row = association.resolve(cell, boundary)
                assert row.occurrence == boundary['_contact_occurrence']
    assert owners.visits == (n if product == 'retain' else 0)
    assert all(g.boundaries.visits == len(g.boundaries) for g in generators)
    # The retained lookup belongs to this consumer, not a persistent registry.
    if product == 'retain':
        BoundaryAssociation().resolve(result.cells[0], result.cells[0]['edges'][0])
        assert owners.visits == 2*n
