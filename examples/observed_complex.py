"""Find active sites, check orientations and walk through periodic images."""
from collections import Counter

import numpy as np
import pyvoro2 as pv
from pyvoro2 import planar


def active_cells():
    points = [[x, .5, .5] for x in (.25, .5, .75)]
    result = pv.compute(points, domain=pv.Box(((0., 1.),)*3), mode='power',
                        radii=[.5, 0., .5], ids=[91, 37, 4], contacts='retain')
    graph = result.derive_complex()
    graph.raise_for_status()
    assert graph.cells[1] == graph.cells.by_id(37)
    assert result.cells.by_id(37).is_empty and graph.cells[1].is_empty
    assert graph.boundary_arrays(3).offsets.tolist() == [0, 6, 6, 12]
    return [(graph.cells[i].site_id, graph.cells[i].local_volume)
            for i in np.flatnonzero(~graph.empty_mask)]


def shared_normal(labels):
    domain = pv.Box(((0., 1.),)*3)
    result = pv.compute([[.75, .5, .5], [.25, .5, .5]], domain=domain, ids=labels,
                        blocks=(2, 1, 1), complex='established')
    graph = result.complex
    graph.raise_for_status()
    face, = (f for f in graph.faces if f.wall is None)
    assert face.representative.cell == graph.cells[0]
    witness = graph.metric.reported.worst
    assert graph.cells.by_id(witness.key[0]) == graph.cells[0]
    assert graph.cells[0].outward_normal(face) == face.normal
    assert graph.cells[1].outward_normal(face) == (1., 0., 0.)
    return face.normal


def winding():
    domain = planar.RectangularCell(((0., 1.),)*2, periodic=(True, True))
    result = planar.compute([[.5, .5]], domain=domain, contacts='retain')
    graph = result.derive_complex()
    graph.raise_for_status()
    edge = graph.edges[0]
    start, junction = edge.vertices
    onward = next(e for e in junction.edges
                  if e.id == edge.id and e.vertices[0] == junction)
    finish = onward.vertices[1]
    assert finish.id == start.id
    return tuple(b-a for a, b in zip(start.shift, finish.shift))


def two_cubes():
    domain = pv.OrthorhombicCell(((0., 1.),)*3, periodic=(True,)*3)
    result = pv.compute([[.5]*3], domain=domain, ids=[37], complex='established')
    graph = result.complex
    graph.raise_for_status()
    cell = graph.cells.by_id(37)
    coefficients = Counter()
    for image in (cell, cell.translated((1, 0, 0))):
        for use in image.boundary:
            coefficients[use.child] += use.sign
    for face, count in coefficients.items():
        if not count:
            continue
        cycle = face.vertices if count > 0 else face.vertices[::-1]
        points = graph.positions([v.id for v in cycle], [v.shift for v in cycle])
        if not np.isfinite(points).all():
            raise ArithmeticError('face coordinates unavailable in this image')
        area = face.area
        if area is None:
            raise ArithmeticError('shared face area unavailable')
        yield points, count, area


if __name__ == '__main__':
    print('Active IDs and local volumes in input order', active_cells())
    assert shared_normal([0, 1]) == shared_normal([1, 0]) == (-1., 0., 0.)
    print('Two-step winding', winding())
    faces = list(two_cubes())
    assert len(faces) == 10 and all(abs(n) == 1 for _, n, _ in faces)
    print('Exterior area from shared face rings',
          sum(area for _, _, area in faces))
