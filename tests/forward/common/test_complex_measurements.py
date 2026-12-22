"""Public geometry of the assembled rings and their original directed sides."""
import copy
from dataclasses import replace
from fractions import Fraction as F
import pickle

import pytest

import pyvoro2 as pv
from pyvoro2._internal import boundary_attribution, complex_geometry as geo
from pyvoro2.complex import BoundaryObservation, Face
from test_complex import rectangular
from test_shared_geometry import altered_split


@pytest.mark.parametrize('d', [2, 3])
def test_one_site_torus_and_dimension_specific_names(d):
    api, domain = rectangular((True,)*d)
    r = api.compute([[.5]*d], domain=domain, contacts='retain')
    local = r.cells[0]
    sides = local.edges if d == 2 else local.faces
    g = r.derive_complex()
    g.raise_for_status()
    c = g.cells[0]
    assert len(g.edges if d == 2 else g.faces) == d
    assert len(c.edges if d == 2 else c.faces) == 2*d
    assert c.centroid == c.local_centroid == local.centroid == (.5,)*d
    if d == 2:
        assert c.area == c.local_area == local.area == 1.
    else:
        assert c.volume == c.local_volume == local.volume == 1.
    for name in ('volume', 'local_volume') if d == 2 else ('area', 'local_area'):
        with pytest.raises(AttributeError):
            getattr(c, name)
    assert not hasattr(c, 'native_measure') and not hasattr(c, 'observed_centroid')
    assert all(not hasattr(e, 'midpoint') for e in g.edges)
    for e in c.edges:
        assert e.centroid == tuple((x+y)/2 for x, y in zip(*e.endpoints))
        if d == 3:
            with pytest.raises(AttributeError):
                _ = e.normal
            with pytest.raises(ValueError):
                c.outward_normal(e)
    for side in sides:
        f = g.boundary_for(side)
        b = c.across(f)
        assert b is not None and b.id == c.id and b.shift != c.shift
        assert b.across(f) == c
        n = c.outward_normal(f)
        assert n == tuple(2*x-1 for x in f.centroid)
        assert b.outward_normal(f) == tuple(-x for x in n)
        o = c.observation(f)
        assert type(o) is BoundaryObservation
        assert o.key == side.occurrence and o in f.observations
        assert o.normal == side.normal == n
        assert f.normal == tuple(o.sign*x for x in n)
        assert o.centroid == side.centroid == f.centroid
        if d == 2:
            assert f.normal == (f.vector[1], -f.vector[0])
            assert f.length == o.length == o.measure == side.length == 1.
        else:
            assert f.area_vector == f.normal
            assert f.area == o.area == o.measure == side.area == 1.
            for old in ('observed_area', 'observed_centroid', 'observed_normal'):
                assert not hasattr(f, old)
        with pytest.raises(AttributeError):
            getattr(o, 'area' if d == 2 else 'length')
        assert r.contacts[o.key].measure is None
        for point in (f.centroid, f.normal, c.centroid, n):
            assert type(point) is tuple and all(type(x) is float for x in point)
        for obj, name in [(f, 'normal'), (f, 'centroid'), (c, 'centroid'),
                          (o, 'area' if d == 3 else 'length')]:
            with pytest.raises((AttributeError, TypeError)):
                setattr(obj, name, None)
    assert r.contacts.products == {'identity', 'reciprocal'}


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('k', [2**54, -2**87, 2**1100])
def test_intrinsic_geometry_survives_coincident_and_unavailable_positions(d, k):
    api, domain = rectangular((True,)*d)
    r = api.compute([[.5]*d], domain=domain, ids=[37], complex='established')
    g = r.complex
    c = g.cells.by_id(37).translated((k,)*d)
    expected = None if k == 2**1100 else (float(k),)*d
    assert {v.position for v in c.vertices} == {expected}
    assert (c.area if d == 2 else c.volume) == 1.
    assert c.centroid == c.local_centroid == expected
    for e in c.edges:
        assert e.length == 1. and e.centroid == expected
        assert e.vector == g.edges[e.id].vector
    for use in c.boundary:
        f = use.child
        if d == 3:
            assert f.area_vector == f.normal and f.area == 1.
        assert f.centroid == c.observation(f).centroid == expected
        assert c.outward_normal(f) == tuple(use.sign*x for x in f.normal)
        assert c.across(f).across(f) == c


def _rescaled(d, factors):
    """Private post-assembly fixture. Keep original charts and disposition."""
    api, domain = rectangular((False,)*d)
    g = api.compute([[.5]*d], domain=domain, complex='established').complex
    data = g._store
    means = tuple(tuple((x-F(1, 2))*s for x, s in zip(p, factors))
                  for p in data.means)
    return replace(g, _data=replace(data, means=means))


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('factor', [0, -1])
def test_zero_and_negative_content_preserve_computed_owner(d, factor):
    g = _rescaled(d, (factor,)+(1,)*(d-1))
    c = g.cells[0]
    assert not c.is_empty and c.centroid is None
    content = c.area if d == 2 else c.volume
    assert content == (0. if factor == 0 else None)
    assert (c.local_area if d == 2 else c.local_volume) == 1.
    assert c.local_centroid == (.5,)*d
    assert len(c.boundary) == 2*d
    if factor == 0:
        collapsed = [a.child for a in c.boundary if a.child.normal is None]
        assert len(collapsed) == 2*(d-1)
        for f in collapsed:
            assert c.outward_normal(f) is None and c.across(f) is None
            assert c.observation(f).measure == 1.
            if d == 2:
                assert f.length == 0. and f.centroid is not None
            else:
                assert f.area_vector == (0.,)*3 and f.area == 0.
                assert f.centroid is None


@pytest.mark.parametrize('d,exponent', [(2, -1076), (2, 1024), (3, -550), (3, 550)])
def test_positive_unexportable_measures_leave_normals_and_centroids(d, exponent):
    size = F(2)**exponent
    g = _rescaled(d, (size,)*d)
    c = g.cells[0]
    assert (c.area if d == 2 else c.volume) is None
    assert c.centroid == (0.,)*d
    for a in c.boundary:
        f = a.child
        assert (f.length if d == 2 else f.area) is None
        vector = f.vector if d == 2 else f.area_vector
        assert vector == ((0.,)*d if exponent < 0 else None)
        assert f.normal == c.observation(f).normal == c.outward_normal(f)
        assert f.centroid == tuple(float(size*F(x)/2) for x in f.normal)


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('eager', [False, True])
def test_reads_preserve_reduced_geometry_and_independent_selection(
        d, eager, monkeypatch):
    api, domain = rectangular((True,)+(False,)*(d-1))
    r = api.compute([[.5]*d], domain=domain, contacts='retain',
                    return_geometry=False, complex='established' if eager else None)
    g = r.derive_complex()
    table = r.contacts
    with pytest.raises(ValueError, match='return_geometry'):
        _ = r.cells[0].centroid
    c = g.cells[0].translated((2,)+(0,)*(d-1))
    f = next(a.child for a in c.boundary if a.child.wall is None)
    o = c.observation(f)

    def fail(*args, **kwargs):
        pytest.fail('unexpected work')

    with monkeypatch.context() as m:
        m.setattr(boundary_attribution, 'attribute', fail)
        m.setattr(pv.complex, 'assemble', fail)
        m.setattr(geo, 'projected_centroid', fail)
        m.setattr(geo, 'local_centroid', fail)
        assert (c.area if d == 2 else c.volume) == 1.
        assert (f.length if d == 2 else f.area) == 1.
        for name in ('area', 'area_vector', 'normal', 'centroid'):
            m.setattr(Face, name, property(fail))
        assert c.centroid == c.local_centroid == (2.5,)+(.5,)*(d-1)
    assert f.centroid == o.centroid and c.outward_normal(f) == o.normal
    assert table is r.contacts and table[o.key].measure is None
    assert table.products == {'identity', 'reciprocal'}
    assert r.derive_contacts(measures=True)[o.key].measure == o.measure == 1.
    assert table[o.key].measure is None and r.derive_complex() is g
    saved = (c, f, o)
    del r, g, table
    for cell, boundary, side in (saved, copy.deepcopy(saved),
                                 pickle.loads(pickle.dumps(saved))):
        assert cell.centroid == cell.local_centroid == (2.5,)+(.5,)*(d-1)
        assert cell.observation(boundary) == side
        assert cell.outward_normal(boundary) == side.normal
        assert cell.across(boundary).across(boundary) == cell


@pytest.mark.parametrize('warp', [False, True])
def test_directed_shared_and_selected_descriptors_have_different_sources(warp):
    r = altered_split(warp=warp)
    g = r.complex
    f, = (f for f in g.faces if f.wall is None)
    left, right = g.cells
    a, b = left.observation(f), right.observation(f)
    table = r.contacts
    for c, o in ((left, a), (right, b)):
        local = r.cells[c.id]
        side = local.faces[o.key[1]]
        assert c.local_volume == local.volume == r.cell_measures[c.id] == .5
        assert c.local_centroid == local.centroid != c.centroid
        assert (o.centroid, o.normal, o.area) == (side.centroid, side.normal, side.area)
        assert table[o.key].measure is None
    if warp:
        assert left.volume == 129/256 and right.volume == 127/256
        assert f.centroid not in (a.centroid, b.centroid)
        assert f.area_vector == (1., -1/128, -1/128)
    else:
        assert a.area == 1. and b.area == (63/64)**2
        assert f.area == (127/128)**2 != (a.area+b.area)/2
    measured = r.derive_contacts(measures=True)
    assert measured[a.key].measure == a.area and measured[b.key].measure == b.area
    assert table[a.key].measure is table[b.key].measure is None
    assert r.derive_complex() is g
