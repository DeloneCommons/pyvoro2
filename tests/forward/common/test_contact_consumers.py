"""Consumers must use complete evidence without inventing image identities."""
from dataclasses import replace

import pytest

from test_contacts import square_evidence
from pyvoro2._internal.boundary_attribution import attribute
from test_native_evidence import setup_case


@pytest.mark.parametrize('dim', [2, 3])
def test_implicit_diagnostics_capture_and_partial_refusal(dim):
    api, domain, _ = setup_case(dim, 'rectangle', (True,) * dim)
    result = api.compute([[.5] * dim], domain=domain, tessellation_check='raise',
                         return_vertices=False,
                         **{'return_edges' if dim == 2 else 'return_faces': False})
    assert result.require_contacts().is_complete(reference='anchor', reciprocal=True)
    assert result.require_tessellation_diagnostics().ok


def test_inverse_collector_accepts_one_sided_and_refuses_unrequested_unknowns():
    from pyvoro2.inverse.separator.realize import _collect_boundary_maps
    from pyvoro2 import planar
    ev = square_evidence()
    second = replace(ev.generators[1], computed=False, boundaries=(), local_vertices=())
    table = attribute(replace(ev, generators=(ev.generators[0], second)))
    result = planar.compute([[.25, .5], [.75, .5]], domain=ev.domain)
    # Synthetic collector fixture supplies its known operation capture.
    for cell in result.cells:
        cell['_contact_capture'] = table._capture
    result = replace(result, contacts=table, _contact_capture=table._capture)
    _, shifts, measures = _collect_boundary_maps(result, return_boundary_measure=True)
    assert shifts == {(0, 1): {(0, 0)}}
    assert measures == {(0, 1, (0, 0)): 1.0}
    bad = replace(table.rows[0], adjacent_cell=None, anchor_shift=None,
                  effective_shift=None, wall=None, issues=('unknown_label',))
    with pytest.raises(ValueError, match='incomplete effective'):
        _collect_boundary_maps(replace(result, contacts=replace(
            table, rows=(bad,) + table.rows[1:])), return_boundary_measure=False)


def test_inverse_scalar_duplicate_refuses_without_merging_occurrences():
    from pyvoro2.inverse.separator.realize import _collect_boundary_maps
    from pyvoro2 import planar
    result = planar.compute([[.25, .5], [.75, .5]],
                            domain=planar.Box(((0, 1),) * 2), contacts='reciprocal',
                            boundary_measures=True)
    table = result.require_contacts()
    contact = next(r for r in table if r.adjacent_cell == 1)
    duplicate = replace(contact, occurrence=(0, 99))
    result = replace(result, contacts=replace(table, rows=table.rows + (duplicate,)))
    _collect_boundary_maps(result, return_boundary_measure=False)
    with pytest.raises(ValueError, match='multiple.*occurrences'):
        _collect_boundary_maps(result, return_boundary_measure=True)


@pytest.mark.parametrize('dim', [2, 3])
def test_property_outward_orientation_for_offsite_power_and_unknown_neighbor(dim):
    from pyvoro2.edge_properties import annotate_edge_properties
    from pyvoro2.face_properties import annotate_face_properties
    import numpy as np
    api, _, _ = setup_case(dim, 'box', (False,) * dim)
    domain = api.Box(((-4., 4.),) * dim)
    points = [[0.] * dim, [2.] + [0.] * (dim - 1)]
    result = api.compute(points, domain=domain, mode='power', radii=[0., 4.],
                         contacts='reciprocal', boundary_measures=True)
    function = annotate_edge_properties if dim == 2 else annotate_face_properties
    function(result, domain)
    kind = 'edges' if dim == 2 else 'faces'
    row = next(b for b in result.cells[0][kind]
               if result.contacts[b['occurrence']].adjacent_cell == 1)
    np.testing.assert_array_equal(row['normal'], [1.] + [0.] * (dim - 1))
    assert row['other_site'] == points[1]
    plain = api.compute(points, domain=domain)
    function(plain, domain)
    assert all(b['other_site'] is None for c in plain.cells for b in c[kind])


def test_normalization_requires_only_consumed_anchor_identities():
    from pyvoro2.planar import compute, RectangularCell, normalize_vertices
    domain = RectangularCell(((0., 1.),) * 2, periodic=(True, True))
    result = compute([[.5, .5]], domain=domain,
                     contacts='reciprocal', boundary_measures=True)
    table = result.require_contacts()
    modified = replace(
        table,
        rows=tuple(replace(r, effective_shift=None, reciprocal=None) for r in table),
    )
    from pyvoro2._internal.boundary_attribution import project_contacts
    project_contacts(result.cells, modified)
    assert normalize_vertices(result.cells, domain=domain).global_vertices.shape[1] == 2
    bad = replace(modified, rows=(replace(modified.rows[0], adjacent_cell=None,
                                          anchor_shift=None),) + modified.rows[1:])
    project_contacts(result.cells, bad)
    with pytest.raises(ValueError, match='unavailable anchor'):
        normalize_vertices(result.cells, domain=domain)


@pytest.mark.parametrize('dim,seed', [(2, 0), (3, 42)])
def test_nonperiodic_local_vertices_remain_valid_with_partial_attribution(dim, seed):
    import numpy as np
    import importlib
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    domain = api.Box(((0., 1.),)*dim)
    points = np.random.default_rng(seed).random((4, dim))
    result = api.compute(points, domain=domain, contacts='reciprocal',
                         boundary_measures=True, contact_tol=0)
    assert not result.require_contacts().is_complete(reference='anchor')
    vertices = api.normalize_vertices(result, domain=domain)
    assert api.validate_normalized_topology(vertices, domain).ok


@pytest.mark.parametrize('dim', [2, 3])
def test_plain_nonperiodic_diagnostics_do_not_require_optional_contacts(dim):
    import importlib
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    domain = api.Box(((0., 1.),)*dim)
    result = api.compute([[.5]*dim], domain=domain)
    assert api.analyze_tessellation(result, domain).ok
    assert api.validate_tessellation(result, domain).ok


def test_plain_planar_vertex_normalization_does_not_request_attribution():
    from pyvoro2.planar import compute, Box
    result = compute([[.25, .5], [.75, .5]], domain=Box(((0., 1.),)*2),
                     normalize='vertices', return_vertices=False, return_edges=False)
    assert result.require_normalized_vertices().global_vertices.shape == (6, 2)
    assert not result.has_contacts


def test_normalization_keeps_distinct_representations_across_quantization_bins():
    import numpy as np
    import pyvoro2 as pv
    origin = np.array([-5.18173655127182e-10, 0., 0.])
    domain = pv.PeriodicCell(np.eye(3), origin=origin)
    points = np.random.default_rng(42).random((8, 3))+origin
    result = pv.compute(points, domain=domain,
                        contacts='reciprocal', boundary_measures=True)
    table = result.require_contacts()
    table.require_complete(reference='anchor', reciprocal=True)
    normalized = pv.normalize_topology(result, domain=domain)
    from test_normalization_coherence import check_representation
    check_representation(normalized, domain, 3, 1e-8)
    assert len(table.keys(reference='anchor')) == 63
    assert len(normalized.global_faces) > 63


def test_duplicate_issue_preserves_mixed_reciprocal_and_one_sided_coverage():
    from pyvoro2 import planar
    from pyvoro2.inverse.separator.realize import _collect_boundary_maps
    evidence = square_evidence()
    owner, neighbor = evidence.generators
    original = next(b for b in owner.boundaries if b.native_label == 1)
    a, b = [owner.local_vertices[k] for k in original.vertices]
    extra = tuple(tuple(x+t*(y-x) for x, y in zip(a, b)) for t in (.125, .625))
    duplicate = replace(original, ordinal=75, vertices=(len(owner.local_vertices),
                                                        len(owner.local_vertices)+1))
    owner = replace(owner, local_vertices=owner.local_vertices+extra,
                    boundaries=owner.boundaries+(duplicate,))
    table = attribute(replace(evidence, external_ids=(90, 8),
                              generators=(owner, neighbor)))
    forward = [r for r in table if r.occurrence[0] == 90 and r.adjacent_cell == 8]
    reverse = next(r for r in table if r.adjacent_cell == 90)
    assert sorted(r.measure for r in forward) == [.5, 1.]
    assert sum(r.reciprocal is not None for r in forward) == 1
    assert all('duplicate_directed_identity' in r.issues for r in forward)
    assert reverse.reciprocal == (90, original.ordinal)
    assert 'duplicate_directed_identity' not in reverse.issues
    assert len(table.keys(reference='effective')) == 1
    table.require_complete(reference='effective')
    result = planar.compute([[.25, .5], [.75, .5]], domain=evidence.domain, ids=[90, 8])
    # Synthetic collector fixture supplies its known operation capture.
    for cell in result.cells:
        cell['_contact_capture'] = table._capture
    result = replace(result, contacts=table, _contact_capture=table._capture)
    _collect_boundary_maps(result, return_boundary_measure=False)
    with pytest.raises(ValueError, match='multiple.*occurrences'):
        _collect_boundary_maps(result, return_boundary_measure=True)
