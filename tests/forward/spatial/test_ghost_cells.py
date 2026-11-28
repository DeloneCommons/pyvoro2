from itertools import permutations, product

import numpy as np
import pytest

import pyvoro2


@pytest.mark.parametrize('power', [False, True])
@pytest.mark.parametrize('B,bx,bxz,delta', [
    (54421094400., 2.**38, 5*2.**35, 3*2.**-18),
    (1.5838623046875, 8., 5., 1.000000000001e-5),
])
def test_public_r1_source_witnesses_refuse_during_preparation(B, bx, bxz, delta, power):
    # These source inputs are not the same as the direct binding's operands:
    # F1 preparation snaps z to zero and the x separation becomes unsafe.
    domain = pyvoro2.PeriodicCell.from_params(bx, 0., B, bxz, 0., B)
    z = np.nextafter(B, 0.)
    points = np.array([[0., B/2, z]])
    queries = np.array([[delta, B/2, z]])
    options = dict(mode='power', radii=[0.], ghost_radius=0.) if power else {}
    with pytest.raises(pyvoro2.DuplicateError, match='backend-unsafe'):
        pyvoro2.ghost_cells(points, queries, domain=domain, blocks=(1, 1, 1), **options)


def _assert_cuboid(cell, lower, upper):
    """Match vertices and connectivity to an analytic query-relative cuboid."""
    vertices = np.asarray(cell['vertices']) - cell['site']
    expected = np.array(list(product(*zip(lower, upper))))
    mapping = []
    for vertex in vertices:
        matches = np.flatnonzero(np.max(abs(expected - vertex), axis=1) < 32e-12)
        assert len(matches) == 1
        mapping.append(int(matches[0]))
    assert sorted(mapping) == list(range(8))
    for i, row in enumerate(cell['adjacency']):
        neighbors = {j for j in range(8)
                     if np.count_nonzero(expected[mapping[i]] != expected[j]) == 1}
        assert {mapping[j] for j in row} == neighbors
    actual_faces = {frozenset(mapping[i] for i in f['vertices'])
                    for f in cell['faces']}
    expected_faces = {frozenset(np.flatnonzero(expected[:, axis] == bound))
                      for axis in range(3) for bound in (lower[axis], upper[axis])}
    assert actual_faces == expected_faces


def _periodic_domain(kind):
    if kind == 'rectangular':
        return pyvoro2.OrthorhombicCell(((0, 1),)*3), np.zeros(3)
    if kind == 'partial':
        return pyvoro2.OrthorhombicCell(
            ((0, 1),)*3, periodic=(True, False, False)), np.zeros(3)
    if kind == 'oblique':
        # det(A) = 1 by integer cofactor expansion: this is exactly Z^3.
        a = ((0, -1, -1), (1, 0, 0), (-1, -1, 0))
        det = (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
               - a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
               + a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))
        assert det == 1
        origin = np.array([1.25, -.5, .125])
        return pyvoro2.PeriodicCell(a, origin), origin
    return pyvoro2.PeriodicCell(np.eye(3)), np.zeros(3)


def test_ghost_cells_box_standard_inside_and_outside_rejected() -> None:
    pts = np.array([[0.0, 0.0, 0.0]], dtype=float)
    queries = np.array([[0.5, 0.0, 0.0]], dtype=float)
    box = pyvoro2.Box(bounds=((-1, 1), (-1, 1), (-1, 1)))

    cells = pyvoro2.ghost_cells(
        pts,
        queries,
        domain=box,
        mode='standard',
        return_vertices=False,
        return_adjacency=False,
        return_faces=False,
        include_empty=True,
    )

    assert isinstance(cells, list)
    assert len(cells) == 1

    c0 = cells[0]

    assert c0['query_index'] == 0
    assert np.allclose(np.asarray(c0['query'], dtype=float), queries[0])
    assert c0['empty'] is False
    # Expected half-space volume: x in [0.25, 1] -> 0.75 * 2 * 2 = 3.0
    assert abs(float(c0['volume']) - 3.0) < 1e-6

    with pytest.raises(ValueError, match='outside the native primary domain'):
        pyvoro2.ghost_cells(
            pts,
            np.array([[2.0, 0.0, 0.0]]),
            domain=box,
        )


def test_ghost_cells_box_power_volume_shift() -> None:
    pts = np.array([[0.0, 0.0, 0.0]], dtype=float)
    radii = np.array([0.3], dtype=float)
    queries = np.array([[0.5, 0.0, 0.0]], dtype=float)
    box = pyvoro2.Box(bounds=((-1, 1), (-1, 1), (-1, 1)))

    cells = pyvoro2.ghost_cells(
        pts,
        queries,
        domain=box,
        mode='power',
        radii=radii,
        ghost_radius=0.0,
        return_vertices=False,
        return_adjacency=False,
        return_faces=False,
        include_empty=True,
    )

    assert len(cells) == 1
    c = cells[0]
    assert c['empty'] is False

    # Power bisector between (0, r0) and (0.5, rg=0):
    # x = 0.25 + r0^2 - rg^2 = 0.25 + 0.09 = 0.34
    # Ghost region x in [0.34, 1] => (1-0.34)*4 = 2.64
    assert abs(float(c['volume']) - 2.64) < 1e-4


def test_ghost_cells_ids_remap_faces() -> None:
    pts = np.array([[0.0, 0.0, 0.0]], dtype=float)
    ids = [123]
    queries = np.array([[0.5, 0.0, 0.0]], dtype=float)
    box = pyvoro2.Box(bounds=((-1, 1), (-1, 1), (-1, 1)))

    cells = pyvoro2.ghost_cells(
        pts,
        queries,
        domain=box,
        ids=ids,
        mode='standard',
        return_vertices=True,
        return_adjacency=False,
        return_faces=True,
        include_empty=True,
    )

    assert len(cells) == 1
    c = cells[0]
    assert c['empty'] is False
    neigh = [int(f['adjacent_cell']) for f in c.get('faces', [])]
    assert 123 in neigh


def test_ghost_cells_orthorhombic_periodic_query_wrapping() -> None:
    domain = pyvoro2.OrthorhombicCell(
        bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
        periodic=(True, False, False),
    )
    pts = np.array([[0.1, 0.1, 0.1]], dtype=float)
    queries = np.array([[1.2, 0.1, 0.1]], dtype=float)  # wraps to x=0.2

    cells = pyvoro2.ghost_cells(
        pts,
        queries,
        domain=domain,
        mode='standard',
        return_vertices=False,
        return_adjacency=False,
        return_faces=False,
        include_empty=True,
    )

    assert len(cells) == 1
    c = cells[0]
    assert c['empty'] is False

    site = np.asarray(c['site'], dtype=float)
    assert abs(site[0] - 0.2) < 1e-12
    assert abs(site[1] - 0.1) < 1e-12
    assert abs(site[2] - 0.1) < 1e-12


@pytest.mark.parametrize('kind', ['periodic', 'rectangular', 'partial', 'oblique'])
@pytest.mark.parametrize('power', [False, True])
@pytest.mark.parametrize(('blocks', 'init_mem'), [((1, 1, 1), 1), ((3, 2, 4), 8)])
@pytest.mark.parametrize('full', [False, True])
def test_independent_distinct_ghost_slabs(kind, power, blocks, init_mem, full):
    domain, origin = _periodic_domain(kind)
    points = origin + np.array([[x, .5, .5] for x in (.25, .5, .75)])
    queries = origin + np.array([[x, .5, .5] for x in (9/32, 11/32, 9/32)])
    kwargs = dict(mode='power', radii=[.25]*3, ghost_radius=.25) if power else {}
    # All three-query permutations include repeated positions, both orders of
    # distinct positions, and a nonconsecutive repeated query.
    for order in permutations(range(3)):
        selected = queries[list(order)]
        cells = pyvoro2.ghost_cells(
            points, selected, domain=domain, blocks=blocks, init_mem=init_mem,
            return_vertices=full, return_adjacency=full, return_faces=full,
            **kwargs)
        for i, (source, cell) in enumerate(zip(order, cells, strict=True)):
            assert cell['id'] == -1 and cell['query_index'] == i
            assert not cell['empty']
            np.testing.assert_array_equal(cell['query'], selected[i])
            assert cell['volume'] == pytest.approx(1/8, abs=32e-12, rel=0)
            if full:
                lo, hi = (-3/64, 5/64) if source == 1 else (-1/64, 7/64)
                _assert_cuboid(cell, [lo, -.5, -.5], [hi, .5, .5])
            else:
                assert not {'vertices', 'faces', 'adjacency'} & cell.keys()


@pytest.mark.parametrize('kind', ['periodic', 'rectangular', 'partial', 'oblique'])
@pytest.mark.parametrize(('rp', 'rg', 'volume'), [
    (0, None, .5), (.25, .25, .5), (0, .25, 2/3), (.5, 1, 1), (.5, 0, 0),
])
def test_two_orbit_power_ghosts_have_analytic_supports(kind, rp, rg, volume):
    domain, origin = _periodic_domain(kind)
    points = origin + [[1/8, .5, .5]]
    queries = origin + np.array([[x, .5, .5] for x in (3/8, 7/8)])
    kwargs = {} if rg is None else dict(mode='power', radii=[rp], ghost_radius=rg)
    for selected in (queries, queries[::-1]):
        cells = pyvoro2.ghost_cells(
            points, selected, domain=domain, blocks=(1, 1, 1), init_mem=1, **kwargs)
        for query, cell in zip(selected, cells, strict=True):
            assert cell['volume'] == pytest.approx(volume, abs=32e-12, rel=0)
            assert cell['empty'] == (volume == 0)
            if volume:
                a = query[0] - points[0, 0]
                delta = 0 if rg is None else rg*rg - rp*rp
                lo = max(-.5, -a/2 - delta/(2*a))
                hi = min(.5, (1-a)/2 + delta/(2*(1-a)))
                _assert_cuboid(cell, [lo, -.5, -.5], [hi, .5, .5])
            else:
                assert cell['vertices'] == cell['faces'] == cell['adjacency'] == []


@pytest.mark.parametrize('kind', ['periodic', 'rectangular', 'partial', 'oblique'])
@pytest.mark.parametrize('include_empty', [False, True])
def test_repeated_ghost_position_with_independent_radii(kind, include_empty):
    domain, origin = _periodic_domain(kind)
    for radii in ([1, .5, 0], [0, .5, 1]):
        cells = pyvoro2.ghost_cells(
            origin + [[.125, .5, .5]], origin + np.array([[.375, .5, .5]]*3),
            domain=domain, mode='power', radii=[.5], ghost_radius=radii,
            blocks=(1, 1, 1), init_mem=1, include_empty=include_empty)
        expected = [r for r in radii if include_empty or r]
        assert [c['volume'] for c in cells] == pytest.approx(
            expected, abs=32e-12, rel=0)
        assert [c['query_index'] for c in cells] == [
            i for i, r in enumerate(radii) if include_empty or r]
        for cell in cells:
            assert cell['id'] == -1
            assert cell['empty'] == (radii[cell['query_index']] == 0)


@pytest.mark.parametrize(('rp', 'rg', 'volume', 'left'), [
    (0, None, 3, .25), (.5, 0, 2, .5), (.5, 1, 6, -.5), (1, 0, 0, None),
])
def test_finite_box_ghost_power_supports(rp, rg, volume, left):
    kwargs = {} if rg is None else dict(mode='power', radii=[rp], ghost_radius=rg)
    cells = pyvoro2.ghost_cells(
        [[0, 0, 0]], [[.5, 0, 0]]*2, domain=pyvoro2.Box(((-1, 1),)*3),
        blocks=(1, 1, 1), init_mem=1, **kwargs)
    assert len(cells) == 2
    for cell in cells:
        assert cell['volume'] == pytest.approx(volume, abs=2e-14, rel=0)
        assert cell['empty'] == (volume == 0)
        if volume:
            _assert_cuboid(cell, [left-.5, -1, -1], [.5, 1, 1])


@pytest.mark.parametrize('kind', ['box', 'periodic', 'rectangular', 'partial'])
@pytest.mark.parametrize('radius', [None, 0, 1])
def test_sole_ghost_and_empty_query_batch(kind, radius):
    domain = (pyvoro2.Box(((0, 1),)*3) if kind == 'box'
              else _periodic_domain(kind)[0])
    kwargs = {} if radius is None else dict(mode='power', radii=[], ghost_radius=radius)
    cells = pyvoro2.ghost_cells(
        np.empty((0, 3)), [[.5]*3]*2, domain=domain,
        blocks=(1, 1, 1), init_mem=1, **kwargs)
    assert len(cells) == 2
    for cell in cells:
        assert not cell['empty']
        assert cell['volume'] == pytest.approx(1, abs=2e-14, rel=0)
        _assert_cuboid(cell, [-.5]*3, [.5]*3)
    assert pyvoro2.ghost_cells(
        np.empty((0, 3)), np.empty((0, 3)), domain=domain, **kwargs) == []


@pytest.mark.parametrize('external', [[11, 13, 17], [3, 2147483647, 17]])
@pytest.mark.parametrize('kind', ['box', 'rectangular', 'periodic'])
def test_ghost_neighbor_remapping_preserves_external_n_and_int_max(external, kind):
    domain = (pyvoro2.Box(((0, 1),)*3) if kind == 'box'
              else _periodic_domain(kind)[0])
    cell = pyvoro2.ghost_cells(
        [[x, .5, .5] for x in (.25, .5, .75)], [[9/32, .5, .5]],
        domain=domain, ids=external, blocks=(1, 1, 1), init_mem=1)[0]
    vertices = np.array(cell['vertices'])
    for support, owner in [(17/64, external[0]), (25/64, external[1])]:
        faces = [f for f in cell['faces']
                 if np.all(abs(vertices[f['vertices'], 0] - support) < 2e-14)]
        assert len(faces) == 1
        assert faces[0]['adjacent_cell'] == owner
    assert cell['id'] == -1


@pytest.mark.parametrize('external', [1, 2147483647])
@pytest.mark.parametrize('power', [False, True])
def test_public_ghost_marker_is_positive_and_may_equal_external_id(external, power):
    kwargs = dict(mode='power', radii=[0], ghost_radius=0) if power else {}
    cell = pyvoro2.ghost_cells(
        [[.125]*3], [[.375, .125, .125]], domain=pyvoro2.PeriodicCell(np.eye(3)),
        ids=[external], blocks=(1, 1, 1), init_mem=1, **kwargs)[0]
    assert cell['volume'] == pytest.approx(.5, abs=2e-14, rel=0)
    assert cell['id'] == -1
    assert {f['adjacent_cell'] for f in cell['faces']} == {external, 2147483647}


@pytest.mark.parametrize('power', [False, True])
def test_skew_ghost_batch_singleton_and_augmented_compute_integration(power):
    # A shared-backend integration control, supplementary to the slab oracles.
    domain = pyvoro2.PeriodicCell.from_params(1, .25, 1, -.125, .25, 1)
    points = np.array([[.125, .25, .25], [.75, .625, .75]])
    queries = np.array([[.375, .5, .25], [.5, .25, .625], [.375, .5, .25]])
    kwargs = (dict(mode='power', radii=[.125, .25], ghost_radius=[.25, .125, 0])
              if power else {})
    cells = pyvoro2.ghost_cells(points, queries, domain=domain, **kwargs)
    for i, (query, cell) in enumerate(zip(queries, cells, strict=True)):
        single_kwargs = dict(kwargs)
        if power:
            single_kwargs['ghost_radius'] = kwargs['ghost_radius'][i]
        singleton = pyvoro2.ghost_cells(
            points, [query], domain=domain, **single_kwargs)[0]
        compute_kwargs = (
            dict(mode='power', radii=[.125, .25, kwargs['ghost_radius'][i]])
            if power else {})
        augmented = pyvoro2.compute(
            np.vstack((points, query)), domain=domain,
            output='cells', include_empty=True, **compute_kwargs)
        reference = next(c for c in augmented if c['id'] == 2)
        for other in (singleton, reference):
            assert cell['volume'] == pytest.approx(other['volume'], abs=32e-12, rel=0)
            vertices = np.array(cell['vertices']) - cell['site']
            expected = np.array(other['vertices']) - other['site']
            mapping = []
            for vertex in vertices:
                matches = np.flatnonzero(np.max(abs(expected-vertex), axis=1) < 32e-12)
                assert len(matches) == 1
                mapping.append(int(matches[0]))
            assert sorted(mapping) == list(range(len(expected)))
            for j, row in enumerate(cell['adjacency']):
                assert {mapping[k] for k in row} == set(other['adjacency'][mapping[j]])
            faces = {frozenset(mapping[k] for k in f['vertices'])
                     for f in cell['faces']}
            assert faces == {frozenset(f['vertices']) for f in other['faces']}
