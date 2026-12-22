"""Directed local observations and checked image walks in the same operation."""
from dataclasses import FrozenInstanceError
import itertools

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar
from test_native_evidence import setup_case


def api(d):
    return planar.api if d == 2 else pv.api


def unit(d):
    return (planar if d == 2 else pv).Box(((0., 1.),)*d)


def pair(d, **kwargs):
    cls = planar.RectangularCell if d == 2 else pv.OrthorhombicCell
    domain = cls(((0., 4.),)+((0., 2.),)*(d-1), periodic=(True,)*d)
    return api(d).compute([[x]+[1.]*(d-1) for x in (.5, 7.5)],
                          domain=domain, ids=[37, 91], **kwargs)


def sides(cell):
    return cell.edges if len(cell.site) == 2 else cell.faces


def magnitude(side):
    return side.length if len(side.owner.site) == 2 else side.area


@pytest.mark.parametrize('d', [2, 3])
def test_walk_the_selected_interface_and_its_existing_lift(d):
    r = pair(d, contacts='retain')
    owner = r.cells.by_id(37)
    other = r.cells[1]
    assert owner.site_index == 0 and other.site_id == 91
    assert other.site == (7.5,)+(1.,)*(d-1)
    assert other.anchor == (3.5,)+(1.,)*(d-1)
    k = (1,)+(0,)*(d-1)
    assert other.site_shift == k
    assert r.origin == (0.,)*d and r.periodic_axes == (True,)*d
    assert r.dimension == r.periodic_dimension == d
    np.testing.assert_array_equal(r.translation_vectors, np.diag((4.,)+(2.,)*(d-1)))
    np.testing.assert_array_equal(r.site_shifts, [(0,)*d, k])
    np.testing.assert_array_equal(r.anchors, [owner.site, other.anchor])
    saved = sides(owner)
    assert r.contacts is r.complex is None
    assert all(f.neighbor_status == 'not_requested' for f in saved)
    assert all(f.contact is None for f in saved)
    t = r.derive_contacts('identity')
    h = (-1,)+(0,)*(d-1)
    side, = (f for f in saved if f.neighbor_id == 91 and f.anchor_shift == h)
    assert side.neighbor_index == 1 and side.contact is t[side.occurrence]
    assert side.effective_shift == (-2,)+(0,)*(d-1)
    assert magnitude(side) == pytest.approx(2.**(d-1))
    assert side.normal == pytest.approx(h)
    assert side.centroid == pytest.approx((0.,)+(1.,)*(d-1))
    g = r.derive_complex()
    g.raise_for_status()
    c = g.cells[owner.site_index]
    f = g.boundary_for(side)
    assert f == g.boundary_for(side.occurrence)
    b = c.across(f)
    assert b == g.cells[1].translated(h)
    assert b.anchor == (-.5,)+(1.,)*(d-1) and b.across(f) == c
    assert c.observation(f).key == side.occurrence
    assert b.observation(f).key == side.contact.reciprocal
    assert g.cells[1].translated(k).anchor == other.site
    mate = next(s for s in sides(other) if s.occurrence == side.contact.reciprocal)
    assert g.boundary_for(mate).translated(b.shift) == f
    assert g.boundary_for(mate).shift != f.shift
    delta = (2**70, -5, 13)[:d]
    image = c.translated(delta)
    boundary = f.translated(delta)
    assert image.across(boundary) == b.translated(delta)
    assert image.observation(boundary).cell == image
    assert image.observation(boundary).key == side.occurrence
    foreign = pair(d, complex='established')
    with pytest.raises(ValueError, match='operation'):
        foreign.complex.boundary_for(side)
    for wrong in (boundary, foreign.complex.boundary_for(side.occurrence),
                  g.vertices[0], side, None):
        with pytest.raises(ValueError):
            c.across(wrong)
        with pytest.raises(ValueError):
            c.observation(wrong)
        with pytest.raises(ValueError):
            c.outward_normal(wrong)


@pytest.mark.parametrize('d,hidden,geometry', tuple(itertools.product(
    (2, 3), (0, 1, 2), (True, False))))
def test_native_empty_access_and_reduced_rows(d, hidden, geometry):
    xs = [.25, .75]
    xs.insert(hidden, .5)
    ids = [91, 4]
    ids.insert(hidden, 37)
    points = [[x]+[.5]*(d-1) for x in xs]
    r = api(d).compute(points, domain=unit(d), mode='power',
                       radii=[.5 if x != .5 else 0. for x in xs], ids=ids,
                       return_geometry=geometry, complex='established')
    g = r.complex
    assert len(r.cells) == len(g.cells) == 3
    assert r.translation_vectors is None and r.periodic_dimension == 0
    assert r.periodic_axes == (False,)*d and r.origin == (0.,)*d
    assert r.has_boundaries is geometry
    assert r.cells.by_id(37) is r.cells[hidden]
    assert g.cells.by_id(37) == g.cells[hidden]
    assert r.anchors.shape == r.site_shifts.shape == (3, d)
    for i, c in enumerate(r.cells):
        assert c.site_id == r.ids[i] == g.cells[i].site_id
        assert c.site_index == i
        assert c.site == tuple(points[i]) == c.anchor == g.cells[i].anchor
        assert c.site_shift == (0,)*d and all(type(j) is int for j in c.site_shift)
        assert c.is_empty == r.empty_mask[i] == g.cells[i].is_empty == (i == hidden)
        measure = c.area if d == 2 else c.volume
        assert type(measure) is float
        image = g.cells[i]
        assert measure == r.cell_measures[i] == (
            image.local_area if d == 2 else image.local_volume)
        if c.is_empty:
            assert measure == 0. and c.centroid is None
            assert c.vertices == c.adjacency == sides(c) == ()
            with pytest.raises(ValueError):
                image.across(g.edges[0] if d == 2 else g.faces[0])
            with pytest.raises(ValueError, match='empty'):
                image.outward_normal(g.edges[0] if d == 2 else g.faces[0])
        elif geometry:
            assert measure == pytest.approx(.5)
            assert c.centroid == pytest.approx(points[i])
            assert len(sides(c)) == 2*d
        else:
            for field in ('vertices', 'adjacency', 'centroid',
                          'edges' if d == 2 else 'faces'):
                with pytest.raises(ValueError, match='return_geometry'):
                    getattr(c, field)


@pytest.mark.parametrize('d', [2, 3])
def test_exact_addresses_readonly_and_dimension_specific_attributes(d):
    r = api(d).compute([[x]+[.5]*(d-1) for x in (.75, .25)],
                       domain=unit(d), ids=[1, 0], blocks=(2,)+(1,)*(d-1))
    a, b = r.cells
    assert r.cells.by_id(np.int64(0)) is b is r.cells[-1]
    assert r.cells[::-1] == (b, a)
    assert r.cells[np.int64(-2):1] == (a,)
    assert r.cells[np.uint64(0)] is a is not r.cells.by_id(0)
    for bad in (True, np.bool_(False), 0., '1', None, np.array(1)):
        with pytest.raises(ValueError):
            r.cells[bad]
        with pytest.raises(ValueError):
            r.cells.by_id(bad)
    for bad in (-3, 2, 2**100):
        with pytest.raises(IndexError):
            r.cells[bad]
        with pytest.raises(KeyError):
            r.cells.by_id(bad)
    with pytest.raises(TypeError):
        r.cells[0] = b
    with pytest.raises((FrozenInstanceError, AttributeError)):
        a.site_id = 4
    for field in (('volume', 'faces') if d == 2 else ('area', 'edges')):
        with pytest.raises(AttributeError):
            getattr(a, field)
    assert isinstance(a.vertices, tuple) and isinstance(a.adjacency, tuple)
    assert all(isinstance(row, tuple) for row in a.vertices+a.adjacency)
    for ordinal, side in enumerate(sides(a)):
        assert side.owner is a
        assert side.occurrence == (1, ordinal)
        assert side.vertices == tuple(a.vertices[i] for i in side.vertex_indices)
        assert isinstance(side.vertices, tuple)
        assert magnitude(side) > 0.
        assert side.neighbor_status == 'not_requested'
        with pytest.raises(AttributeError):
            getattr(side, 'area' if d == 2 else 'length')
        assert side.contact is None and r.contacts is None
    assert not r.has_contact_evidence
    for array in (r.sites, r.ids, r.anchors, r.site_shifts, r.empty_mask,
                  r.cell_measures):
        assert not array.flags.writeable
    zero = api(d).compute(np.empty((0, d)), domain=unit(d))
    assert zero.sites.shape == zero.site_shifts.shape == zero.anchors.shape == (0, d)
    assert zero.cells[:] == ()


@pytest.mark.parametrize('d', [2, 3])
def test_walls_without_sentinels_and_nonincident_owner(d):
    r = api(d).compute([[x]+[.5]*(d-1) for x in (.25, .75)],
                       domain=unit(d), complex='established')
    g = r.complex
    walls = [s for s in sides(r.cells[0]) if s.neighbor_status == 'wall']
    assert len(walls) == 2*d-1
    for side in walls:
        assert side.neighbor_id is side.neighbor_index is None
        assert side.anchor_shift is side.effective_shift is None
        assert side.wall is side.contact.wall
        f = g.boundary_for(side)
        assert f.wall == side.wall and g.cells[0].across(f) is None
        assert g.cells[0].observation(f).key == side.occurrence
        with pytest.raises(ValueError):
            g.cells[1].observation(f)
        assert g.cells[0].outward_normal(f) == side.normal
        with pytest.raises(ValueError, match='incident'):
            g.cells[1].outward_normal(f)


@pytest.mark.parametrize('d', [2, 3])
def test_self_images_mixed_axes_and_shifted_origin(d):
    cls = planar.RectangularCell if d == 2 else pv.OrthorhombicCell
    flags = (True,)+(False,)*(d-1)
    domain = cls(((2., 6.),)+((-2., 0.),)*(d-1), periodic=flags)
    r = api(d).compute([[10.5]+[-1.]*(d-1)], domain=domain, ids=[91],
                       complex='established')
    assert r.origin == (2.,)+(-2.,)*(d-1) and r.periodic_axes == flags
    assert r.periodic_dimension == 1 and not r.translation_vectors.flags.writeable
    np.testing.assert_array_equal(r.translation_vectors, np.diag([4.]+[2.]*(d-1)))
    assert r.cells[0].site_shift == (2,)+(0,)*(d-1)
    g = r.complex
    c = g.cells[0].translated((-3,)+(0,)*(d-1))
    self_sides = [s for s in sides(r.cells[0]) if s.neighbor_status == 'neighbor']
    assert {s.anchor_shift[0] for s in self_sides} == {-1, 1}
    for side in self_sides:
        f = g.boundary_for(side).translated(c.shift)
        b = c.across(f)
        assert b == c.translated(side.anchor_shift) and b.across(f) == c
        assert c.observation(f).key == side.occurrence
        assert b.observation(f).key != side.occurrence
        assert c.outward_normal(f) == side.normal
        assert b.outward_normal(f) == tuple(-x for x in side.normal)
    with pytest.raises(ValueError):
        c.translated((0, 1, 0)[:d])


@pytest.mark.parametrize('parity', [-1, 1])
@pytest.mark.parametrize('power', ['weights', 'radii'])
def test_local_native_order_matches_directed_observations(parity, power):
    m, domain, pts = setup_case(3, 'periodic', parity)
    pts[1] += 2*np.array(domain.vectors[2])
    opts = dict(mode='power', **{power: [.01, .02, 0.]})
    plain = m.compute(pts, domain=domain, **opts)
    r = m.compute(pts, domain=domain, complex='established', **opts)
    g = r.complex
    g.raise_for_status()
    np.testing.assert_array_equal(r.translation_vectors, domain.vectors)
    assert r.origin == domain.origin
    for a, b, c in zip(plain.cells, r.cells, g.cells):
        assert a.centroid == b.centroid == c.local_centroid
        assert a.anchor == c.anchor == tuple(r.anchors[c.id])
        for k, point in enumerate(a.vertices):
            key = a.site_id, k
            o, = (o for o in g.vertex_for(key).observations if o.key == key)
            assert point == o.position
        for first, side in zip(a.faces, b.faces):
            f = g.boundary_for(side)
            o = c.observation(f)
            assert first.native_label == side.native_label == o.native_label
            assert first.occurrence == side.occurrence == o.key
            assert first.vertex_indices == side.vertex_indices == o.vertex_indices
            assert first.area == side.area == o.measure
            assert first.normal == side.normal == o.normal
            assert first.centroid == side.centroid == o.centroid
            assert side.contact.measure is None
            assert first.contact is None
            assert first.vertices == side.vertices
    assert plain.contacts is plain.complex is None


def test_large_origin_preserves_local_descriptors_and_walks_despite_metric_failure():
    origin = (2.**54,)*3
    domain = pv.PeriodicCell(np.eye(3), origin=origin)
    r = pv.api.compute([origin], domain=domain)
    c, = r.cells
    assert not r.has_contact_evidence
    assert c.vertices == (origin,)*8 and c.centroid == origin
    assert {tuple(np.rint(s.normal)) for s in c.faces} == {
        tuple(sign*a) for a in np.eye(3) for sign in (-1, 1)}
    for f in c.faces:
        assert f.area == pytest.approx(1., abs=1.e-14)
        assert f.centroid == origin
    r = pv.api.compute([origin], domain=domain, complex='established')
    g = r.complex
    assert g.ok and not g.metric.ok
    assert g.cells[0].volume == pytest.approx(1., abs=1.e-14)
    assert g.cells[0].centroid == origin
    for side in r.cells[0].faces:
        f = g.boundary_for(side)
        assert g.cells[0].across(f) == g.cells[0].translated(side.anchor_shift)


def test_computed_zero_area_has_directed_edges_and_independent_degeneracy():
    r = planar.api.compute(
        [[x, .5] for x in (.25, .5, .75)], domain=unit(2), mode='power',
        ids=[91, 37, 4], radii=[.25, 0., .25], complex='established')
    c = r.cells.by_id(37)
    assert c.area == 0. and not c.is_empty and c.centroid is None
    assert c.vertices and c.edges and not r.complex.ok
    zero, = (edge for edge in c.edges if edge.length == 0.)
    assert zero.normal is None and zero.centroid == zero.vertices[0]
    assert zero.neighbor_status == 'unresolved'
    assert zero.contact.measure is None


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('power', [{'weights': [25/64, 0.]}, {'radii': [5/8, 0.]}])
def test_signed_moments_when_generator_is_outside_its_cell(d, power):
    r = api(d).compute([[x]+[.5]*(d-1) for x in (.25, .75)],
                       domain=unit(d), mode='power', **power)
    a, b = r.cells
    assert a.centroid == (57/128,)+(.5,)*(d-1)
    assert b.centroid == (121/128,)+(.5,)*(d-1)
    assert min(v[0] for v in b.vertices) == 57/64 > b.anchor[0]
    f, = (s for s in sides(b) if s.native_label == 0)
    assert f.normal == (-1.,)+(0.,)*(d-1)
    assert f.centroid == (57/64,)+(.5,)*(d-1)
    assert magnitude(f) == 1.


def test_unrepresentable_area_and_nonfinite_positions_are_independent(monkeypatch):
    core = pv.api._require_core()
    original = core.compute_box_standard

    def thin(*args):
        row, = original(*args)
        size = 2.**-550
        pool = tuple((x, size*y, size*z) for x, y, z in row[4])
        return [row[:4] + (pool,) + row[5:]]

    monkeypatch.setattr(core, 'compute_box_standard', thin)
    r = pv.api.compute([[.5]*3], domain=unit(3))
    c, = r.cells
    for side in c.faces:
        if side.native_label in (-1, -2):
            assert side.area is None and abs(side.normal[0]) == 1.
            assert side.centroid[1:] == (.5, .5)
        else:
            assert side.area == 2.**-550

    def broken(*args):
        row, = original(*args)
        return [row[:4] + (((np.inf, 0., 0.),) + row[4][1:],) + row[5:]]

    monkeypatch.setattr(core, 'compute_box_standard', broken)
    r = pv.api.compute([[.5]*3], domain=unit(3))
    c, = r.cells
    assert c.vertices[0] is None and c.centroid is None
    for side in c.faces:
        if 0 in side.vertex_indices:
            assert side.area is side.normal is side.centroid is None
        else:
            assert side.area == 1. and side.normal and side.centroid
