"""Public observed incidence, image navigation and compact exports."""
from collections import Counter
from itertools import product

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar


def rectangular(mask):
    api, cls = ((planar, planar.RectangularCell) if len(mask) == 2
                else (pv, pv.OrthorhombicCell))
    return api, cls(((0., 1.),) * len(mask), periodic=mask)


@pytest.mark.parametrize('d', [2, 3])
def test_periodic_square_and_cube(d):
    api, domain = rectangular((True,) * d)
    r = api.compute([[.5] * d], domain=domain, ids=[37], contacts='retain',
                    complex='established' if d == 3 else None)
    if d == 2:
        assert r.contacts is r.complex is None
    g = r.derive_complex()
    assert g is r.complex is r.derive_complex(source='established')
    assert type(g) is pv.ObservedComplex is planar.ObservedComplex
    assert g.ok and g.status == 'assembled' and g.issues == ()
    assert r.contacts.products == {'identity', 'reciprocal'}
    assert tuple(map(len, (g.vertices, g.edges, g.faces, g.cells))) == (
        1, d, 3 if d == 3 else 0, 1)
    assert len(g.vertices[0].cells) == 2**d
    e = g.edges[0]
    start, junction = e.vertices
    assert start.id == junction.id and start.shift != junction.shift
    assert len(junction.edges) == 2*d
    step = next(u for u in junction.edges if u.id == e.id and u.vertices[0] == junction)
    finish = step.vertices[1]
    assert finish.id == start.id
    assert sum(abs(b-a) for a, b in zip(start.shift, finish.shift)) == 2
    interface = (g.faces if d == 3 else g.edges)[0]
    assert len(interface.cells) == 2
    assert sorted(a.sign for a in interface.coboundary) == [-1, 1]
    for use in interface.coboundary:
        assert use == use.parent.boundary[use.ordinal]
    coefficients = Counter()
    for c in (g.cells[0], g.cells[0].translated((1,) + (0,) * (d-1))):
        for use in c.boundary:
            coefficients[use.child] += use.sign
    assert Counter(map(abs, coefficients.values())) == {1: 4*d-2, 0: 1}


@pytest.mark.parametrize('d', [2, 3])
def test_original_occurrence_maps_commute_in_every_lift(d):
    api, domain = rectangular((True,)*d)
    r = api.compute([[.25]+[.5]*(d-1), [.75]+[.5]*(d-1)], domain=domain, ids=[91, 4],
                    complex='established')
    g = r.complex
    assert g.site_ids == (91, 4)
    assert [c.site_id for c in g.cells] == [91, 4]
    assert g.native_anchor(91) == (.25,) + (.5,)*(d-1)
    assert g.cells.by_id(91) == g.cells[0]
    assert len({row.anchor_shift for row in r.contacts.for_cell(4)
                if row.adjacent_cell == 91}) == 2
    edge_lookup = g.edge_for if d == 3 else g.boundary_for
    for elements, lookup in [(g.vertices, g.vertex_for), (g.edges, edge_lookup),
                             (g.faces, g.boundary_for)]:
        keys = set()
        for item in elements:
            image = item.translated((1,)*d)
            obs = image.observations
            assert image.representative == obs[0]
            assert obs[0].potential == (0,)*d and obs[0].sign == 1
            addresses = [(o.cell.site_index, *o.key[1:]) for o in obs]
            assert addresses == sorted(addresses)
            for o in obs:
                assert o.key not in keys
                keys.add(o.key)
                assert o.cell.site_id == o.key[0]
                assert lookup(o.key).translated(o.cell.shift) == image
                assert lookup(o.key).shift == o.potential
                if lookup == g.boundary_for:
                    row = r.contacts[o.key]
                    assert row.native_label == o.native_label
                    assert row.vertex_indices == o.vertex_indices
                    assert row.local_vertices == o.local_vertices
                    for k in row.vertex_indices:
                        v = g.vertex_for((o.key[0], k))
                        assert v.translated(o.cell.shift) in image.vertices
                    assert (o.cell, o.sign) in [(a.parent, a.sign)
                                                for a in image.coboundary]
                if d == 3 and lookup == g.edge_for:
                    owner, lo, hi = o.key
                    assert lo < hi and len(o.local_vertices) == 2
                    ends = tuple(g.vertex_for((owner, k)).translated(o.cell.shift)
                                 for k in (lo, hi))
                    assert ends == image.vertices[::o.sign]
        with pytest.raises(KeyError):
            lookup((999, 0))
    with pytest.raises(KeyError):
        g.cells.by_id(0)
    with pytest.raises(KeyError):
        g.native_anchor(0)


def _cube(element, rank, d):
    """Integer lower corner, varying axes and sign in increasing-axis orientation."""
    if rank == 0:
        return element.position, (), 1
    xyz = np.array([v.position for v in element.vertices])
    lo = xyz.min(axis=0)
    axes = tuple(np.nonzero(xyz.max(axis=0) - lo)[0])
    assert len(axes) == rank
    assert {tuple(row) for row in xyz} == set(product(*[
        (x, x+1) if i in axes else (x,) for i, x in enumerate(lo)]))
    sign = 1
    if rank == 1:
        sign = int(xyz[1, axes[0]] - xyz[0, axes[0]])
    elif rank == 2:
        a, b = (xyz[1]-xyz[0])[list(axes)], (xyz[-1]-xyz[0])[list(axes)]
        sign = int(a[0]*b[1] - a[1]*b[0])
    if rank == d:
        assert sign == 1
    return tuple(lo), axes, sign


@pytest.mark.parametrize('mask', [m for d in (2, 3)
                                  for m in product([False, True], repeat=d)])
def test_product_of_circles_and_intervals(mask):
    api, domain = rectangular(mask)
    d = len(mask)
    g = api.compute([[.5]*d], domain=domain, complex='established').complex
    levels = (g.vertices, g.edges, g.faces, g.cells) if d == 3 else (
        g.vertices, g.edges, g.cells)
    # A periodic interval has one vertex orbit. A finite interval has two.
    expected = Counter()
    for factors in product(*[('e', 0) if p else ('e', 0, 1) for p in mask]):
        axes = tuple(i for i, x in enumerate(factors) if x == 'e')
        expected[len(axes), tuple(0 if x == 'e' else x for x in factors), axes] += 1
    actual = Counter()
    assert g.metric.ok and g.metric.native.max_squared == 0
    delta = tuple(int(p)*(1-2*i) for i, p in enumerate(mask))
    for k, level in enumerate(levels):
        for item in level:
            lo, axes, sign = _cube(item, k, d)
            actual[k, tuple(0 if p else x for p, x in zip(mask, lo)), axes] += 1
            lifted = item.translated(delta)
            origin = tuple(x+y for x, y in zip(lo, delta))
            assert _cube(lifted, k, d) == (origin, axes, sign)
            assert item != lifted or not any(delta)
            if k == d-1:
                axis, = set(range(d)) - set(axes)
                if mask[axis]:
                    assert item.wall is None and len(item.cells) == 2
                else:
                    assert (item.wall.axis, item.wall.coordinate) == (axis, lo[axis])
                    assert len(item.cells) == 1
            # Tensor-product differential, converted to each view's gauge.
            want = Counter()
            for ordinal, axis in enumerate(axes):
                for side in (0, 1):
                    corner = list(origin)
                    corner[axis] += side
                    remaining = tuple(a for a in axes if a != axis)
                    want[tuple(corner), remaining, (-1)**ordinal * (2*side-1)] += 1
            got = Counter()
            for use in lifted.boundary:
                assert use in use.child.coboundary
                corner, remaining, orientation = _cube(use.child, k-1, d)
                got[corner, remaining, sign*use.sign*orientation] += 1
            assert got == want
    assert actual == expected
    assert len(g.cells[0].vertices) == 2**d
    assert len(g.cells[0].edges) == d * 2**(d-1)


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('empty', [False, True])
def test_arrays_agree_with_every_use_and_empty_shapes(d, empty):
    api, domain = rectangular((True,)*d)
    points = np.empty((0, d)) if empty else [[.25]+[.5]*(d-1), [.75]+[.5]*(d-1)]
    ids = [] if empty else [91, 4]
    g = api.compute(points, domain=domain, ids=ids, complex='established').complex
    assert g.ok
    if empty:
        assert g.metric.native.n_checked == g.metric.reported.n_checked == 0
        assert g.metric.ok and g.metric.native.worst is None
        assert g.metric.reported.max_distance_upper is None
        assert g.boundary_arrays(d).offsets.tolist() == [0]
        assert not g.cells and g.cells[:] == ()
        with pytest.raises(IndexError):
            g.cells[-1]
        with pytest.raises(KeyError):
            g.cells.by_id(0)
    assert g.site_ids == tuple(ids) and g.empty_mask.shape == (len(ids),)
    assert g.empty_mask.dtype == np.bool_ and not g.empty_mask.any()
    assert g.vertex_positions.shape == (len(g.vertices), d)
    assert g.edge_vectors.shape == (len(g.edges), d)
    assert g.edge_lengths.shape == (len(g.edges),)
    for v in g.vertices:
        assert np.array_equal(g.vertex_positions[v.id], v.position)
        assert np.array_equal(g.positions(v.id, v.shift), v.position)
    for e in g.edges:
        assert np.array_equal(g.edge_vectors[e.id], e.vector)
        assert g.edge_lengths[e.id] == e.length
    for rank in range(1, d+1):
        level = g.cells if rank == d else g.edges if rank == 1 else g.faces
        b = g.boundary_arrays(rank)
        assert b.offsets.shape == (len(level)+1,)
        assert b.offsets[0] == 0 and b.offsets[-1] == len(b.child_ids)
        assert b.offsets.dtype == b.child_ids.dtype == np.intp
        assert b.shifts.dtype == np.int64 and b.signs.dtype == np.int8
        assert b.shifts.shape == (len(b.child_ids), d)
        for parent in level:
            i = parent.id
            uses = slice(b.offsets[i], b.offsets[i+1])
            assert list(zip(b.child_ids[uses], map(tuple, b.shifts[uses]),
                            b.signs[uses])) == [
                (a.child.id, a.child.shift, a.sign) for a in parent.boundary]
        for x in (b.offsets, b.child_ids, b.shifts, b.signs, g.vertex_positions,
                  g.edge_vectors, g.edge_lengths, g.empty_mask):
            assert not x.flags.writeable
    b = g.boundary_arrays(1)
    xyz = g.positions(b.child_ids.reshape(-1, 2), b.shifts.reshape(-1, 2, d))
    assert xyz.shape == (len(g.edges), 2, d) and not xyz.flags.writeable
    for i, edge in enumerate(g.edges):
        assert np.array_equal(xyz[i], edge.endpoints)


def test_strict_addresses_and_shift_shapes():
    api, domain = rectangular((True, False))
    g = api.compute([[.5]*2], domain=domain, complex='established').complex
    for value in (True, np.bool_(False), .5):
        with pytest.raises(ValueError):
            g.edges[value]
        with pytest.raises(ValueError):
            g.positions([0, value], [[0, 0], [1, 0]])
    for bad in ((0, 1), (False, 0), (1., 0), (0,), None, (1, 0, 0)):
        with pytest.raises(ValueError):
            g.vertices[0].translated(bad)
        with pytest.raises(ValueError):
            g.positions(0, bad)
    with pytest.raises(ValueError):
        g.positions([0], (0, 0))
    for index in (-1, len(g.vertices)):
        with pytest.raises(ValueError):
            g.positions(index, (0, 0))
    for k in (0, 3, True):
        with pytest.raises(ValueError):
            g.boundary_arrays(k)
    with pytest.raises(IndexError):
        g.vertices[len(g.vertices)]
    assert g.vertices[-1] == g.vertices[:][-1]
    assert g.positions(0, [2**1100, 0]).shape == (2,)
    assert np.isnan(g.positions(0, [2**1100, 0])).all()
    wide = (2**100, 0)
    expected = g.vertices[0].translated(wide).position
    assert np.array_equal(g.positions(0, wide), expected)
    assert np.array_equal(g.positions([0], [wide]), [expected])


@pytest.mark.parametrize('dtype', ['datetime64[ns]', 'timedelta64[ns]'])
@pytest.mark.parametrize('field', ['ids', 'shifts', 'nested'])
def test_positions_reject_temporal_arrays(dtype, field):
    api, domain = rectangular((True, True))
    g = api.compute([[.5, .5]], domain=domain, complex='established').complex
    ids, shifts = [0], [[1, 0]]
    if field == 'ids':
        ids = np.array(ids, dtype=dtype)
    elif field == 'shifts':
        shifts = np.array(shifts, dtype=dtype)
    else:
        shifts = [np.array(shifts[0], dtype=dtype)]
    with pytest.raises(ValueError):
        g.positions(ids, shifts)


def test_image_slices_and_identity():
    g = pv.compute([[.5]*3], domain=pv.Box(((0., 1.),)*3),
                   complex='established').complex
    edges = g.edges
    for bad in (slice(False, None), slice(None, True),
                slice(None, None, np.bool_(True))):
        with pytest.raises(ValueError):
            edges[bad]
    for valid in (slice(None, None, -1), slice(-9, -1, 2), slice(-50, 50, np.int64(3))):
        assert edges[valid] == tuple(edges)[valid]
    images = {s[0] for s in (g.vertices, g.edges, g.faces, g.cells)}
    assert len(images) == 4
    assert all(x.translated((0, 0, 0)) in images for x in images)


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('include', [False, True])
def test_hidden_owners_with_and_without_raw_records(d, include):
    api = planar if d == 2 else pv
    points = [[x]+[.5]*(d-1) for x in (.25, .75)]
    r = api.compute(points, domain=api.Box(((0., 1.),)*d), ids=[20, 10],
                    mode='power', radii=[1., 2.],
                    complex='established')
    g = r.complex
    raw = api.compute(points, domain=r.domain, ids=[20, 10], mode='power',
                      radii=[1., 2.], output='cells', include_empty=include)
    assert len(raw) == 1 + include
    assert len(r.cells) == 2
    assert g.cells.by_id(20).is_empty and g.native_anchor(20) == tuple(points[0])
    assert g.empty_mask.tolist() == [True, False] and g.site_ids == (20, 10)
    assert g.cells[1].observed_centroid == (.5,)*d
    assert all(a.child.wall and len(a.child.coboundary) == 1
               for a in g.cells[1].boundary)


@pytest.mark.parametrize('parity', [-1, 1])
def test_skew_lifted_inputs_keep_anchor_gauge_and_translated_boundary_squared(parity):
    basis = np.array([[1., 0., 0.], [.25, 1., 0.], [.125, .25, float(parity)]])
    points = np.array([[.25, .25, .25], [.75, .5, .5]]) @ basis
    lifts = np.array([[2**20, -3, 7], [0, 5, -2]])
    g = pv.compute(points + lifts @ basis, domain=pv.PeriodicCell(basis),
                   complex='established').complex
    assert g.metric.ok and g.reporting_parity == parity
    assert np.array_equal([c.anchor for c in g.cells], points)
    for x in (*g.faces, *g.cells):
        image = x.translated((1, -3, 5))
        coefficients = Counter()
        for a in image.boundary:
            assert a in a.child.coboundary
            for b in a.child.boundary:
                coefficients[b.child] += a.sign*b.sign
        assert not any(coefficients.values())
    for v in g.vertices:
        shifted = v.translated((2, -1, 3))
        np.testing.assert_allclose(np.subtract(shifted.position, v.position),
                                   [2, -1, 3] @ basis, rtol=0, atol=1e-15)


def test_weighted_cross_omits_a_positive_source_facet_with_exact_agreement():
    points = [[1., 0., .5], [-1., 0., .5], [0., 1., .5], [0., -1., .5]]
    domain = pv.Box(((-2., 2.), (-2., 2.), (0., 1.)))
    g = pv.compute(points, domain=domain, mode='power', complex='established',
                   radii=[2.**-26]*2 + [0., 0.]).complex
    # On x=0, comparing these powers to the two unweighted sites gives
    # |y| <= 2^-53, a positive strip of height one missing from the observation.
    assert g.metric.native.max_squared == g.metric.reported.max_squared == 0
    assert not set(g.cells[0].faces).intersection(g.cells[1].faces)


def test_parallel_edges_keep_distinct_ids_for_the_same_vertex_orbits():
    api, domain = rectangular((True, True))
    g = api.compute([[.25, .5], [.75, .5]], domain=domain,
                    complex='established').complex
    groups = Counter(tuple(sorted(v.id for v in e.vertices)) for e in g.edges)
    assert len(g.edges) == 4 and groups[0, 1] == 2
