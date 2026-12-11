import numpy as np
from pyvoro2.edge_properties import annotate_edge_properties
from pyvoro2.planar import compute, RectangularCell


def test_annotate_edge_properties_basic():
    domain = RectangularCell(((0., 1.),) * 2, periodic=(True, False))
    result = compute([[.1, .5], [.9, .5]], domain=domain,
                     contacts='reciprocal', boundary_measures=True)
    annotate_edge_properties(result, domain)
    edge = next(b for b in result.cells[0]['edges']
                if result.contacts[b['occurrence']].adjacent_cell == 1
                and result.contacts[b['occurrence']].anchor_shift == (0, 0))
    np.testing.assert_allclose(edge['midpoint'], [.5, .5])
    assert edge['length'] == 1.
    np.testing.assert_allclose(edge['normal'], [1., 0.])
    np.testing.assert_allclose(edge['other_site'], [.9, .5])
