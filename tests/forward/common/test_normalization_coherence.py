"""Independent checks of the finite representation, not just shared ID counts."""
from fractions import Fraction as F
import importlib

import numpy as np
import pytest


def equivalent(first, second):
    """Same IDs and shifts up to cyclic reversal and one common translation."""
    if len(first) != len(second):
        return False
    for candidate in (second, second[::-1]):
        for start in range(len(candidate)):
            ordered = candidate[start:] + candidate[:start]
            offset = tuple(a-b for a, b in zip(first[0][1], ordered[0][1]))
            if all(a[0] == b[0] and tuple(x-y for x, y in zip(a[1], b[1])) == offset
                   for a, b in zip(first, ordered)):
                return True
    return False


def check_representation(normalized, domain, dim, tol):
    lattice = (np.asarray(domain.vectors) if hasattr(domain, 'vectors') else
               np.diag([hi-lo for lo, hi in domain.bounds]))
    lattice = [[F(float(x)) for x in row] for row in lattice]
    vertices = [[F(float(x)) for x in row] for row in normalized.global_vertices]
    edge_descriptors = [list(zip(e['vertices'], e['vertex_shifts']))
                        for e in normalized.global_edges]
    kind = 'edges' if dim == 2 else 'faces'
    for cell in normalized.cells:
        gids, shifts = cell['vertex_global_id'], cell['vertex_shift']
        for raw, gid, shift in zip(cell['vertices'], gids, shifts):
            exact = [vertices[gid][k] + sum(int(s)*a[k] for s, a in zip(shift, lattice))
                     for k in range(dim)]
            assert all(abs(F(float(x))-y) <= F(tol) for x, y in zip(raw, exact))
        boundary_ids = cell['edge_global_id' if dim == 2 else 'face_global_id']
        global_boundaries = (normalized.global_edges if dim == 2 else
                             normalized.global_faces)
        for boundary, global_id in zip(cell[kind], boundary_ids):
            mapped = [(gids[k], shifts[k]) for k in boundary['vertices']]
            global_boundary = global_boundaries[global_id]
            stored = list(zip(global_boundary['vertices'],
                              global_boundary['vertex_shifts']))
            assert equivalent(mapped, stored), (cell['id'], boundary['attribution'])
            assert set(global_boundary['vertices']).issubset(gids)
            if dim == 3:
                local_edges = [edge_descriptors[k] for k in cell['edge_global_id']]
                for a, b in zip(stored, stored[1:]+stored[:1]):
                    assert any(equivalent([a, b], e) for e in local_edges)
        if dim == 3:
            for (a, b), global_id in zip(cell['edges'], cell['edge_global_id']):
                assert equivalent([(gids[a], shifts[a]), (gids[b], shifts[b])],
                                  edge_descriptors[global_id])


@pytest.mark.parametrize('dim,tol', [
    (3, None), (3, 5e-16), (2, None), (2, 2e-16)])
def test_seed42_normalized_finite_mapping_or_explicit_refusal(dim, tol):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    origin = np.array([-5.18173655127182e-10, 0., 0.])[:dim]
    if dim == 3:
        domain = api.PeriodicCell(np.eye(3), origin=origin)
    else:
        origin = np.zeros(2)
        domain = api.RectangularCell(((0., 1.),)*2, periodic=(True, True))
    points = np.random.default_rng(42).random((8, dim)) + origin
    result = api.compute(points, domain=domain,
                         contacts='reciprocal', boundary_measures=True)
    table = result.require_contacts()
    table.require_complete(reference='anchor', reciprocal=True)
    rows = tuple(table.rows)
    try:
        normalized = api.normalize_topology(result, domain=domain, tol=tol)
    except ValueError as exc:
        assert tol is not None
        assert 'normalization tolerance' in str(exc)
        assert not any('vertex_global_id' in c for c in result.cells)
    else:
        check_representation(normalized, domain, dim, tol or 1e-8)
    assert tuple(table.rows) == rows


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('periodic', [False, True])
def test_ordinary_normalized_representation(dim, periodic):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    bounds = ((0., 1.),)*dim
    if periodic:
        cls = api.RectangularCell if dim == 2 else api.OrthorhombicCell
        domain = cls(bounds, periodic=(True,)*dim)
    else:
        domain = api.Box(bounds)
    result = api.compute([[.25]+[.5]*(dim-1), [.75]+[.5]*(dim-1)],
                         domain=domain, contacts='reciprocal', boundary_measures=True)
    normalized = api.normalize_topology(result, domain=domain, tol=1e-8)
    check_representation(normalized, domain, dim, 1e-8)


@pytest.mark.parametrize('dim', [2, 3])
def test_staged_topology_checks_the_finite_vertex_mapping(dim):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    domain = api.Box(((0., 1.),)*dim)
    result = api.compute([[.5]*dim], domain=domain,
                         contacts='reciprocal', boundary_measures=True)
    vertices = api.normalize_vertices(result, domain=domain)
    vertices.global_vertices[0][0] += 1e-5
    function = api.normalize_edges if dim == 2 else api.normalize_edges_faces
    with pytest.raises(ValueError, match='normalization tolerance'):
        function(vertices, domain=domain, copy_cells=False)
    assert 'edge_global_id' not in vertices.cells[0]
