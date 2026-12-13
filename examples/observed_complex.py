"""Follow a winding edge and extract the signed boundary of two cube images."""
from collections import Counter

import numpy as np
import pyvoro2 as pv
from pyvoro2 import planar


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
    cell = graph.cell_for_site(37)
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
        yield points, count, face.observed_area


if __name__ == '__main__':
    print('Two-step winding', winding())
    faces = list(two_cubes())
    assert len(faces) == 10 and all(abs(n) == 1 for _, n, _ in faces)
    print('Exterior area from original face observations',
          sum(area for _, _, area in faces))
