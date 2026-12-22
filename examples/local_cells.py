"""Cross one of two distinct interfaces between the same pair of sites."""

import pyvoro2 as pv
from pyvoro2 import planar


def spatial() -> None:
    box = pv.OrthorhombicCell(
        ((0., 4.), (0., 2.), (0., 2.)), periodic=(True, True, True))
    result = pv.compute([[.5, 1., 1.], [7.5, 1., 1.]], domain=box,
                        ids=[37, 91], contacts='retain')
    owner = result.cells.by_id(37)
    other = result.cells[1]
    assert owner.site_index == 0 and other.site_id == 91
    assert other.site == (7.5, 1., 1.) and other.anchor == (3.5, 1., 1.)
    assert other.site_shift == (1, 0, 0)
    faces = owner.faces
    assert result.contacts is None and result.complex is None
    assert all(f.neighbor_status == 'not_requested' for f in faces)

    table = result.derive_contacts('identity')
    face, = (f for f in faces if f.neighbor_id == 91 and f.anchor_shift == (-1, 0, 0))
    assert face.neighbor_index == 1 and face.contact == table[face.occurrence]
    assert face.effective_shift == (-2, 0, 0)

    graph = result.derive_complex()
    graph.raise_for_status()
    cell = graph.cells[owner.site_index]
    interface = graph.boundary_for(face)
    neighbor = cell.across(interface)
    assert neighbor is not None and neighbor == graph.cells[1].translated((-1, 0, 0))
    assert neighbor.anchor == (-.5, 1., 1.) and neighbor.across(interface) == cell
    side = cell.observation(interface)
    assert side.key == face.occurrence and side.area == face.area
    assert result.contacts is not None and result.contacts[side.key].measure is None
    assert cell.local_volume == owner.volume
    assert cell.outward_normal(interface) == (-1., 0., 0.)
    assert neighbor.outward_normal(interface) == (1., 0., 0.)
    assert graph.cells[1].translated(other.site_shift).anchor == other.site
    print('3D neighbor anchor, shared area and volume', neighbor.anchor,
          interface.area, cell.volume)


def planar_walk() -> None:
    box = planar.RectangularCell(((0., 4.), (0., 2.)), periodic=(True, True))
    result = planar.compute([[.5, 1.], [7.5, 1.]], domain=box,
                            ids=[37, 91], contacts='retain')
    edges = result.cells.by_id(37).edges
    assert all(e.neighbor_status == 'not_requested' for e in edges)
    table = result.derive_contacts('identity')
    edge, = (e for e in edges if e.neighbor_id == 91 and e.anchor_shift == (-1, 0))
    assert edge.neighbor_index == 1 and edge.contact == table[edge.occurrence]
    assert edge.effective_shift == (-2, 0)

    graph = result.derive_complex()
    graph.raise_for_status()
    # Lift the same directed edge and its owner by one period.
    cell = graph.cells[0].translated((1, 0))
    interface = graph.boundary_for(edge).translated(cell.shift)
    neighbor = cell.across(interface)
    assert neighbor is not None and neighbor == graph.cells[1]
    assert neighbor.anchor == (3.5, 1.) and neighbor.across(interface) == cell
    side = cell.observation(interface)
    assert side.key == edge.occurrence and side.length == edge.length
    assert cell.outward_normal(interface) == (-1., 0.)
    assert neighbor.outward_normal(interface) == (1., 0.)
    print('2D neighbor anchor, shared length and area', neighbor.anchor,
          interface.length, cell.area)


if __name__ == '__main__':
    spatial()
    planar_walk()
