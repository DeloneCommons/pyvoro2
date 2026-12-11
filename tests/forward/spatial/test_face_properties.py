import numpy as np

from pyvoro2 import (
    PeriodicCell,
    compute,
    analyze_tessellation,
    annotate_face_properties,
)


def _find_face(cell_dict, contacts, *, adjacent_cell, adjacent_shift):
    for f in cell_dict.get('faces', []):
        if contacts[f['occurrence']].adjacent_cell != int(adjacent_cell):
            continue
        s = contacts[f['occurrence']].anchor_shift
        s = (int(s[0]), int(s[1]), int(s[2]))
        if s == tuple(int(x) for x in adjacent_shift):
            return f
    raise AssertionError('face not found')


def test_face_properties_standard_periodic_midface():
    cell = PeriodicCell(vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    pts = np.array([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]], dtype=float)

    result = compute(pts, domain=cell, mode='standard', return_vertices=True,
                     return_faces=True, return_adjacency=False, contacts='reciprocal',
                     boundary_measures=True)
    cells = result.cells
    # Mark faces (orphan/mismatch flags)
    analyze_tessellation(
        result, cell, expected_ids=[0, 1], mode='standard', mark_faces=True
    )

    annotate_face_properties(result, cell)

    c0 = next(c for c in cells if int(c['id']) == 0)

    # Face between 0 and 1 without wrapping: should be the x=0.5 plane.
    f = _find_face(c0, result.contacts, adjacent_cell=1, adjacent_shift=(0, 0, 0))
    cent = np.asarray(f['centroid'], dtype=float)
    assert np.allclose(cent, [0.5, 0.5, 0.5], atol=1e-10)

    other = np.asarray(f['other_site'], dtype=float)
    assert np.allclose(other, [0.75, 0.5, 0.5], atol=1e-10)

    n = np.asarray(f['normal'], dtype=float)
    # Normal oriented from site0 -> face should point in +x.
    assert n[0] > 0.0
    assert abs(n[1]) < 1e-12
    assert abs(n[2]) < 1e-12

    x = np.asarray(f['intersection'], dtype=float)
    assert np.allclose(x, cent, atol=1e-10)
    assert bool(f['intersection_inside']) is True
    assert abs(float(f['intersection_centroid_dist'])) < 1e-10
    assert abs(float(f['intersection_edge_min_dist']) - 0.5) < 1e-10
