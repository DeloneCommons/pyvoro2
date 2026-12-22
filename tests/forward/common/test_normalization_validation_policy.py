"""I3-V: internal maps need not share every reciprocal global representation."""
import copy
from dataclasses import replace
import importlib
import pickle

import numpy as np
import pytest

from test_normalization_coherence import check_representation


def witness(dim, tol=None, staged=False):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    origin = np.array([-5.18173655127182e-10, 0., 0.]) if dim == 3 else np.zeros(2)
    domain = (api.PeriodicCell(np.eye(3), origin=origin) if dim == 3 else
              api.RectangularCell(((0., 1.),)*2, periodic=(True, True)))
    result = api.compute(np.random.default_rng(42).random((8, dim))+origin,
                         domain=domain, contacts='reciprocal', boundary_measures=True)
    result.contacts.require_complete(reference='anchor', reciprocal=True)
    if staged:
        vertices = api.normalize_vertices(result, domain=domain, tol=tol)
        assert api.validate_normalized_topology(vertices, domain, level='strict').ok
        build = api.normalize_edges if dim == 2 else api.normalize_edges_faces
        normalized = build(vertices, domain=domain, tol=tol)
    else:
        normalized = api.normalize_topology(result, domain=domain, tol=tol)
    return api, domain, result, normalized


@pytest.mark.parametrize('dim,tol', [(2, 2e-16), (3, None), (3, 5e-16)])
@pytest.mark.parametrize('staged', [False, True])
def test_coherent_separate_representation_passes_ordinary_strict(
        dim, tol, staged):
    api, domain, result, normalized = witness(dim, tol, staged)
    before = pickle.dumps(normalized)
    table_before = tuple(result.contacts.rows), result.contacts.keys(reference='anchor')
    check_representation(normalized, domain, dim, tol or 1e-8)
    diag = api.validate_normalized_topology(normalized, domain, level='strict')
    assert diag.ok and not any(i.severity == 'error' for i in diag.issues)
    boundaries = normalized.global_edges if dim == 2 else normalized.global_faces
    # Native finite-coordinate roundoff varies across builds. These fixtures
    # must exercise permitted separation, not force one build's merged counts.
    assert len(boundaries) > len(result.contacts.keys(reference='anchor'))
    assert pickle.dumps(normalized) == before
    assert (tuple(result.contacts.rows), result.contacts.keys(reference='anchor')) == (
        table_before)
    result.contacts.require_complete(reference='anchor', reciprocal=True)
    result.contacts.require_complete(reference='effective')
    noun = 'edge' if dim == 2 else 'face'
    for key in (f'ok_vertex_{noun}_shift', f'ok_{noun}_vertex_sets', 'ok_incidence',
                f'n_vertex_{noun}_shift_mismatch', f'n_{noun}_vertex_set_mismatch',
                'n_vertices_low_incidence'):
        assert getattr(diag, key) is None


@pytest.mark.parametrize('dim,tol', [(2, 2e-16), (3, None), (3, 5e-16)])
def test_explicit_shared_vertex_sets_refuse_separate_representations(dim, tol):
    api, domain, _, normalized = witness(dim, tol)
    noun = 'edge' if dim == 2 else 'face'
    options = {f'check_{noun}_vertex_sets': True}
    diag = api.validate_normalized_topology(normalized, domain, **options)
    assert getattr(diag, f'n_{noun}_vertex_set_mismatch') > 0
    assert getattr(diag, f'ok_{noun}_vertex_sets') is False
    with pytest.raises(api.NormalizationError):
        api.validate_normalized_topology(normalized, domain, level='strict', **options)
    with pytest.raises(api.NormalizationError):
        api.validate_normalized_topology(normalized, domain, level='strict',
                                         **{f'check_vertex_{noun}_shift': True})


def analytic_self_images(dim):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    domain = (api.PeriodicCell(np.eye(3)) if dim == 3 else
              api.RectangularCell(((0., 1.),)*2, periodic=(True, True)))
    result = api.compute([[.5]*dim], domain=domain,
                         contacts='reciprocal', boundary_measures=True)
    vertices = api.normalize_vertices(result, domain=domain)
    # The unit square/cube has one quotient vertex with distinct corner images.
    # This analytic staged input changes no raw geometry or contact evidence.
    for cell in vertices.cells:
        np.testing.assert_allclose(cell['vertices'], np.rint(cell['vertices']),
                                   atol=1e-15, rtol=0)
        cell['vertex_global_id'] = [0]*len(cell['vertices'])
        cell['vertex_shift'] = [tuple(int(x) for x in np.rint(v))
                                for v in cell['vertices']]
    vertices = replace(vertices, global_vertices=np.zeros((1, dim)))
    build = api.normalize_edges if dim == 2 else api.normalize_edges_faces
    return api, domain, result, build(vertices, domain=domain)


@pytest.mark.parametrize('dim', [2, 3])
def test_periodic_self_images_of_one_gid_are_valid_and_share_correspondence(dim):
    api, domain, result, normalized = analytic_self_images(dim)
    check_representation(normalized, domain, dim, 1e-8)
    noun = 'edge' if dim == 2 else 'face'
    diag = api.validate_normalized_topology(normalized, domain, level='strict',
                                            check_incidence=True, **{
                                               f'check_vertex_{noun}_shift': True,
                                               f'check_{noun}_vertex_sets': True})
    assert diag.ok
    assert getattr(diag, f'ok_vertex_{noun}_shift') is True
    assert getattr(diag, f'ok_{noun}_vertex_sets') is True
    assert diag.ok_incidence is True
    result.contacts.require_complete(reference='anchor', reciprocal=True)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('field', ['vertex_shift', 'vertex_global_id',
                                   'boundary_map', 'identity', 'global_identity'])
def test_internal_errors_remain_strict_without_shared_requirements(dim, field):
    api, domain, _, normalized = witness(dim, 2e-16 if dim == 2 else None)
    cell = normalized.cells[0]
    if field == 'vertex_shift':
        s = cell[field][0]
        cell[field][0] = (s[0]+1,)+tuple(s[1:])
    elif field == 'vertex_global_id':
        cell[field][0] = (cell[field][0]+1) % len(normalized.global_vertices)
    elif field == 'boundary_map':
        key = 'edge_global_id' if dim == 2 else 'face_global_id'
        size = len(normalized.global_edges if dim == 2 else normalized.global_faces)
        cell[key][0] = (cell[key][0]+1) % size
    elif field == 'identity':
        boundary = cell['edges' if dim == 2 else 'faces'][0]
        s = normalized._contacts[boundary['occurrence']].anchor_shift
        boundary['adjacent_shift'] = (s[0]+1,)+tuple(s[1:])
    else:
        boundary = (normalized.global_edges if dim == 2 else
                    normalized.global_faces)[0]
        s = boundary['cell_shifts'][1]
        boundary['cell_shifts'] = (boundary['cell_shifts'][0],
                                   (s[0]+1,)+tuple(s[1:]))
    diag = api.validate_normalized_topology(normalized, domain, max_examples=0)
    assert not diag.ok and any(i.severity == 'error' for i in diag.issues)
    assert all(not i.examples for i in diag.issues)
    with pytest.raises(api.NormalizationError):
        api.validate_normalized_topology(normalized, domain, level='strict',
                                         max_examples=0)


@pytest.mark.parametrize('dim', [2, 3])
def test_same_directed_identity_cannot_supply_a_reciprocal_pointer(dim):
    api, domain, result, normalized = analytic_self_images(dim)
    kind = 'edges' if dim == 2 else 'faces'
    cell = normalized.cells[0]
    original = cell[kind][0]
    duplicate = replace(result.contacts[original['occurrence']], occurrence=(0, 100),
                        reciprocal=None, slot_map=None,
                        issues=('duplicate_directed_identity',))
    # Make the duplicate an actual captured occurrence, rather than forging a
    # public row outside its original observation (which association rejects).
    from pyvoro2._internal.native_evidence import NativeBoundary
    evidence = result.contacts._evidence
    generator = evidence.generators[0]
    evidence = replace(evidence, generators=(replace(
        generator, boundaries=generator.boundaries + (NativeBoundary(
            100, duplicate.vertex_indices, duplicate.native_label),)),))
    capture = replace(result.contacts._capture, evidence=evidence)
    table = replace(result.contacts, rows=result.contacts.rows+(duplicate,),
                    _capture=capture)
    from pyvoro2._internal.cell_output import bind_contacts
    bind_contacts(normalized.cells, capture)
    normalized = replace(normalized, _contacts=table)
    boundary = copy.copy(original)
    boundary['occurrence'] = duplicate.occurrence
    boundary['_contact_boundary'] = evidence.generators[0].boundaries[-1]
    cell[kind].append(boundary)
    key = 'edge_global_id' if dim == 2 else 'face_global_id'
    cell[key].append(cell[key][0])
    assert api.validate_normalized_topology(normalized, domain, level='strict').ok
    noun = 'edge' if dim == 2 else 'face'
    for option in (f'check_{noun}_vertex_sets', f'check_vertex_{noun}_shift'):
        diag = api.validate_normalized_topology(normalized, domain, **{option: True})
        assert not diag.ok
        assert getattr(diag, option.replace('check_', 'ok_', 1)) is False
        count = (f'n_{noun}_vertex_set_mismatch' if 'sets' in option else
                 f'n_vertex_{noun}_shift_mismatch')
        assert getattr(diag, count) == 0  # unavailable, not a verified match
        assert any(i.code == 'RECIPROCAL_BOUNDARY_UNAVAILABLE' for i in diag.issues)
        with pytest.raises(api.NormalizationError):
            api.validate_normalized_topology(normalized, domain, level='strict',
                                             **{option: True})


@pytest.mark.parametrize('dim', [2, 3])
def test_inapplicable_periodic_checks_do_not_report_verified_correspondence(dim):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    domain = api.Box(((0., 1.),)*dim)
    result = api.compute([[.5]*dim], domain=domain,
                         contacts='reciprocal', boundary_measures=True)
    normalized = api.normalize_topology(result, domain=domain)
    noun = 'edge' if dim == 2 else 'face'
    diag = api.validate_normalized_topology(normalized, domain, level='strict',
                                            check_incidence=True, **{
                                               f'check_vertex_{noun}_shift': True,
                                               f'check_{noun}_vertex_sets': True})
    assert diag.ok and diag.ok_incidence is None
    assert getattr(diag, f'ok_vertex_{noun}_shift') is None
    assert getattr(diag, f'ok_{noun}_vertex_sets') is None
    assert getattr(diag, f'n_vertex_{noun}_shift_mismatch') is None
    assert getattr(diag, f'n_{noun}_vertex_set_mismatch') is None


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('invalid', [False, 0.0])
def test_consumed_global_owner_id_requires_exact_integer(dim, invalid):
    api, domain, _, normalized = analytic_self_images(dim)
    boundary = (normalized.global_edges if dim == 2 else normalized.global_faces)[0]
    assert boundary['cells'] == (0, 0)
    boundary['cells'] = (invalid, 0)
    with pytest.raises(api.NormalizationError, match='global boundary.cells'):
        api.validate_normalized_topology(normalized, domain, level='strict')


@pytest.mark.parametrize('dim', [2, 3])
def test_sanity_check_is_unavailable_without_requested_boundary_geometry(dim):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    domain = api.Box(((0., 1.),)*dim)
    result = api.compute([[.5]*dim], domain=domain, output='cells',
                         **{'return_edges' if dim == 2 else 'return_faces': False})
    normalized = api.normalize_vertices(result, domain=domain)
    diag = api.validate_normalized_topology(normalized, domain, level='strict')
    noun = 'polygon' if dim == 2 else 'euler'
    assert diag.ok and not diag.issues
    assert getattr(diag, f'ok_{noun}') is None
    assert getattr(diag, f'n_cells_bad_{noun}') is None


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('staged', [False, True])
def test_deferred_physical_wall_flags_match_eager(dim, mixed, staged):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    cls = api.RectangularCell if dim == 2 else api.OrthorhombicCell
    domain = (cls(((0, 1),)*dim, periodic=(True,)+(False,)*(dim-1)) if mixed
              else api.Box(((0, 1),)*dim))
    points = [[x]+[.5]*(dim-1) for x in (.25, .75)]
    retained = api.compute(points, domain=domain, contacts='retain')
    selected = retained.derive_contacts('reciprocal')
    before = pickle.dumps(retained)
    eager = api.compute(points, domain=domain, contacts='reciprocal')
    expected_walls = (4*(dim-1) if mixed else 4*dim-2)
    assert sum(r.wall is not None for r in selected) == expected_walls

    def normalize(result, table):
        if staged:
            vertices = api.normalize_vertices(result, domain=domain, contacts=table)
            finish = api.normalize_edges if dim == 2 else api.normalize_edges_faces
            return finish(vertices, domain=domain, contacts=table)
        return api.normalize_topology(result, domain=domain, contacts=table)
    eager_diag = api.validate_normalized_topology(normalize(eager, eager.contacts),
                                                  domain, check_incidence=True)
    deferred_diag = api.validate_normalized_topology(normalize(retained, selected),
                                                     domain, check_incidence=True)
    assert getattr(deferred_diag, 'has_wall_edges' if dim == 2 else 'has_wall_faces')
    assert deferred_diag == eager_diag
    assert pickle.dumps(retained) == before
    if not mixed:
        plain = api.compute(points, domain=domain)
        vertices = api.normalize_vertices(plain, domain=domain)
        assert getattr(api.validate_normalized_topology(vertices, domain),
                       'has_wall_edges' if dim == 2 else 'has_wall_faces')


@pytest.mark.parametrize('dim', [2, 3])
def test_shared_validator_matches_same_capture_derivatives(dim):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    cls = api.RectangularCell if dim == 2 else api.OrthorhombicCell
    domain = cls(((0, 1),)*dim, periodic=(True,)+(False,)*(dim-1))
    result = api.compute([[x]+[.5]*(dim-1) for x in (.25, .75)],
                         domain=domain, contacts='retain')
    table = result.derive_contacts('reciprocal')
    full = table.derive_contacts(measures=True)
    cells = result.to_cells()
    first = api.normalize_vertices(cells[:1], domain=domain, contacts=table)
    second = api.normalize_vertices(cells[1:], domain=domain, contacts=full)
    combined = first.cells + second.cells
    opts = {'check_vertex_edge_shift' if dim == 2 else 'check_vertex_face_shift': True}
    with pytest.raises(ValueError, match='anchor identity'):
        api.normalize_topology(combined, domain=domain)
    mixed = api.normalize_topology(combined, domain=domain, contacts=table)
    unified = api.normalize_topology(combined, domain=domain, contacts=full)
    assert api.validate_normalized_topology(mixed, domain).ok
    a = api.validate_normalized_topology(mixed, domain, **opts)
    b = api.validate_normalized_topology(unified, domain, **opts)
    codes = [issue.code for issue in a.issues]
    assert 'RECIPROCAL_BOUNDARY_UNAVAILABLE' not in codes
    assert ('VERTEX_EDGE_SHIFT_MISMATCH' if dim == 2 else
            'VERTEX_FACE_SHIFT_MISMATCH') in codes
    assert a == b


@pytest.mark.parametrize('dim', [2, 3])
def test_reciprocal_record_join_is_capture_and_product_qualified(dim):
    from pyvoro2._internal.normalization import (
        normalized_boundary_records, reciprocal_boundary_records)
    api, domain, result, normalized = analytic_self_images(dim)
    records = normalized_boundary_records(normalized, domain, dim)
    full = result.contacts
    # A different derivative instance still owns the same original occurrences.
    derived = replace(full)
    mixed = [dict(r, table=derived if i % 2 else full)
             for i, r in enumerate(records)]
    pairs, unavailable = reciprocal_boundary_records(mixed)
    assert len(pairs) == len(records) and not unavailable
    with pytest.raises(ValueError, match='duplicate original boundary occurrence'):
        reciprocal_boundary_records([records[0], dict(records[0], table=derived)])
    for missing in ('mate', 'product', 'capture'):
        altered = [dict(r) for r in records]
        mate_index = next(i for i, r in enumerate(altered)
                          if r['row'].occurrence == altered[0]['row'].reciprocal)
        if missing == 'mate':
            altered.pop(mate_index)
        elif missing == 'product':
            altered[mate_index]['table'] = replace(
                full, products=frozenset({'identity'}))
        else:
            altered[mate_index]['table'] = replace(
                full, _capture=replace(full._capture))
        _, unavailable = reciprocal_boundary_records(altered)
        assert (records[0]['cell'], records[0]['index']) in unavailable
