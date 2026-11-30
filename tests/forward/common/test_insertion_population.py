"""Analytic controls for contained upper-block insertion, in both dimensions."""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest


CASES = [(dim, mask, axis) for dim in (2, 3)
         for mask in product((False, True), repeat=dim)
         for axis in range(dim) if not mask[axis]]


def domain_api(dim, mask):
    import pyvoro2 as spatial
    import pyvoro2.planar as planar

    api = planar if dim == 2 else spatial
    cls = api.RectangularCell if dim == 2 else api.OrthorhombicCell
    return api, cls(((-1., 1.),) * dim, periodic=mask)


@pytest.mark.parametrize('dim,mask,axis', CASES)
@pytest.mark.parametrize('representation', ['standard', 'weights', 'radii'])
@pytest.mark.parametrize('t', [np.nextafter(1., 0.), .875])
def test_upper_block_insertion_geometry_and_owners(dim, mask, axis,
                                                  representation, t):
    api, domain = domain_api(dim, mask)
    points = np.zeros((2, dim))
    points[1, axis] = t
    kwargs = dict(domain=domain, blocks=(1,) * dim, ids=[71, 12])
    if representation != 'standard':
        kwargs.update(mode='power', **{representation: [1., 1.]})
    cells = api.compute(points, output='cells', include_empty=True, **kwargs)
    measure = 'area' if dim == 2 else 'volume'
    bisector = Fraction(float(t)) / 2
    expected = {71: float((1 + bisector) * 2**(dim - 1)),
                12: float((1 - bisector) * 2**(dim - 1))}
    assert len(cells) == 2
    for cell in cells:
        assert not cell.get('empty', False)
        assert cell[measure] == pytest.approx(expected[cell['id']], abs=2e-14)
        np.testing.assert_array_equal(
            cell['site'], points[[71, 12].index(cell['id'])])
        vertices = np.asarray(cell['vertices'])
        end = vertices[:, axis].max() if cell['id'] == 71 else vertices[:, axis].min()
        assert end == pytest.approx(float(bisector), abs=2e-15)
    query = np.zeros((1, dim))
    query[0, axis] = .75
    # Locate is radius-first; weight-first compute still has the same geometry.
    locate_kwargs = dict(kwargs)
    if representation == 'weights':
        locate_kwargs.pop('weights')
        locate_kwargs['radii'] = [1., 1.]
    assert api.locate(points, query, **locate_kwargs)['owner_id'].tolist() == [12]
    empty = api.locate(points, np.empty((0, dim)), **locate_kwargs)
    assert empty['owner_id'].size == 0


@pytest.mark.parametrize('dim,mask,axis', CASES)
@pytest.mark.parametrize('power', [False, True])
def test_upper_block_persistent_and_sentinel_ghost_measures(dim, mask, axis, power):
    api, domain = domain_api(dim, mask)
    t = np.nextafter(1., 0.)
    points = np.zeros((2, dim))
    points[1, axis] = t
    query = np.zeros((1, dim))
    query[0, axis] = .75
    kwargs = dict(domain=domain, blocks=(1,) * dim)
    if power:
        kwargs.update(mode='power', radii=[1., 1.], ghost_radius=1.)
    cells = api.ghost_cells(points, query, **kwargs)
    measure = 'area' if dim == 2 else 'volume'
    assert len(cells) == 1
    assert not cells[0]['empty']
    assert cells[0][measure] == pytest.approx(float(Fraction(float(t)) * 2**(dim - 2)),
                                           abs=2e-14)
    # The same defect can drop the sentinel itself, formerly false-empty in 2D.
    if power:
        kwargs['radii'] = [1.]
    sentinel = api.ghost_cells(points[:1], points[1:], **kwargs)
    expected = float((1 - Fraction(float(t)) / 2) * 2**(dim - 1))
    assert not sentinel[0]['empty']
    assert sentinel[0][measure] == pytest.approx(expected, abs=2e-14)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('power', [False, True])
@pytest.mark.parametrize('coordinate', [1., np.nextafter(1., np.inf),
                                       np.nextafter(-1., -np.inf)])
def test_insertion_keeps_half_open_admission(dim, power, coordinate):
    api, domain = domain_api(dim, (False,) * dim)
    points = np.zeros((1, dim))
    points[0, -1] = coordinate
    kwargs = dict(domain=domain, blocks=(1,) * dim)
    if power:
        kwargs.update(mode='power', radii=[0.])
    with pytest.raises(ValueError, match='outside'):
        api.compute(points, **kwargs)
    with pytest.raises(ValueError, match='outside'):
        api.locate(points, np.empty((0, dim)), **kwargs)
    with pytest.raises(ValueError, match='outside'):
        api.ghost_cells(np.zeros((1, dim)), points,
                        **kwargs, **({'ghost_radius': 0.} if power else {}))
