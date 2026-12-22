"""Exact controls for shared moments, independent of local triangulation."""
from dataclasses import replace
from fractions import Fraction as F
from math import hypot

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2._internal import complex_geometry as geo
from pyvoro2._internal.boundary_attribution import attribute
from pyvoro2._internal.contact_geometry import area_vector
from test_complex import rectangular
from test_complex_admission import split


_TOP = ((0, 0, 0), (2, 0, 0), (3, 1, 1), (1, 2, 0), (0, 1, 0))
_APEX = (1, 1, -1)
_EXACT = np.vectorize(F, otypes=[object])


def _projected_polygon(points):
    """Project the vertices first, then use an ordinary planar shoelace."""
    xyz = _EXACT(points)
    center = xyz.mean(axis=0)
    # Signed areas on the three coordinate planes (Newell's formula).
    x, y, z = xyz.T
    area = np.array([sum((a-np.roll(a, -1))*(b+np.roll(b, -1)))/2
                     for a, b in ((y, z), (z, x), (x, y))])
    projected = np.array([p - area*((p-center) @ area)/(area @ area) for p in xyz])
    k = max(range(3), key=lambda j: abs(area[j]))
    i, j = (k+1) % 3, (k+2) % 3
    x, y = projected[:, i], projected[:, j]
    u, v = np.roll(x, -1), np.roll(y, -1)
    weights = x*v-y*u
    centroid = center.copy()
    centroid[i] = weights @ (x+u)/(3*sum(weights))
    centroid[j] = weights @ (y+v)/(3*sum(weights))
    centroid[k] -= (centroid-center) @ area/area[k]
    return tuple(area), tuple(centroid)


def _surface_integrals(rings, top_hub=None):
    """Integrate x n_x and x² n_x/2 on triangles, once for each axis."""
    volume = moment = 0
    for index, ring in enumerate(rings):
        xyz = _EXACT(ring)
        h = _EXACT(top_hub) if index == 0 and top_hub is not None else xyz.mean(axis=0)
        for a, b in zip(xyz, np.roll(xyz, -1, axis=0)):
            twice_area = np.cross(a-h, b-h)
            volume = volume + twice_area*(h+a+b)/6
            moment = moment + twice_area*(h*h+a*a+b*b+h*a+a*b+b*h)/24
    assert volume[0] == volume[1] == volume[2]
    return volume[0], tuple(moment)


def test_asymmetric_projection_is_intrinsic_to_the_cycle():
    p = tuple(F(x, 5) for x in (6, 4, 1))
    area = (-1, F(-1, 2), 4)
    center = tuple(F(x, 71415) for x in (94232, 59536, 16717))
    assert _projected_polygon(_TOP) == (area, center)
    assert geo.mean(_TOP) == p != center
    assert sum(a*(x-y) for a, x, y in zip(area, center, p)) == 0
    # An unsigned surface centroid of the same mean fan differs as well.
    xyz = np.array(_TOP)
    hub = xyz.mean(axis=0)
    other = np.roll(xyz, -1, axis=0)
    weights = np.linalg.norm(np.cross(xyz-hub, other-hub), axis=1)
    unsigned = np.average((xyz+other+hub)/3, axis=0, weights=weights)
    assert sum(weights)/2 > hypot(*area)
    assert not np.allclose(unsigned, tuple(map(float, center)))
    for i in range(len(_TOP)):
        cycle = _TOP[i:] + _TOP[:i]
        for sign in (-1, 1):
            ring = cycle[::sign]
            vector = area_vector(ring)
            assert vector == tuple(sign*x for x in area)
            assert geo.magnitude(vector) == hypot(*area)
            assert geo.unit_direction(vector) == pytest.approx(
                [sign*x/hypot(*area) for x in area])
            assert geo.projected_centroid(ring) == center


def test_closed_warped_shell_uses_mean_hubs_for_both_moments():
    sides = tuple((b, a, _APEX) for a, b in zip(_TOP, _TOP[1:]+_TOP[:1]))
    shell = (_TOP, *sides)
    assert tuple(map(sum, zip(*map(area_vector, shell)))) == (0, 0, 0)
    volume = F(47, 30)
    center = (F(1147, 940), F(202, 235), F(-39, 470))
    v, first = _surface_integrals(shell)
    assert v == volume and first == tuple(v*x for x in center)
    # Replacing the mean by the projected center would evade a volume test.
    wrong_v, wrong_first = _surface_integrals(shell, _projected_polygon(_TOP)[1])
    assert wrong_v == v and wrong_first != first

    for q in [(0, 0, 0), _APEX, (F(5, 3), -7, 4), (2**80, 2**70, -2**90)]:
        faces = []
        for i, ring in enumerate(shell):
            sign = (-1)**i
            points = tuple(tuple(a-b for a, b in zip(p, q)) for p in ring[::sign])
            faces.append((sign, points))
        assert geo.shell_moments(faces, first=False) == (volume, None)
        v, z = geo.shell_moments(faces, first=True)
        assert v == volume and tuple(a+b for a, b in zip(q, z)) == center
        reversed_faces = [(-s, ring) for s, ring in faces]
        assert geo.shell_moments(reversed_faces, first=True) == (-volume, None)


def test_trapezoid_and_oblique_planar_face():
    # Rectangle [0, 2] x [0, 1] plus a right triangle of area one.
    xy = ((0, 0), (4, 0), (2, 1), (0, 1))
    center = (F(14, 9), F(4, 9))
    assert geo.mean(xy) != center
    for i in range(4):
        ring = xy[i:] + xy[:i]
        assert geo.polygon_moments(ring, first=True) == (3, center)
        assert geo.polygon_moments(ring, first=False) == (3, None)
        assert geo.polygon_moments(ring[::-1], first=True) == (-3, None)
        tilted = tuple((x, y, x-2*y+1) for x, y in ring)
        expected = (*center, center[0]-2*center[1]+1)
        assert _projected_polygon(tilted) == ((-3, 6, 3), expected)
        assert geo.projected_centroid(tilted) == expected
        assert geo.projected_centroid(tilted[::-1]) == expected


def test_signed_projection_with_mean_outside_the_polygon():
    # A 4x4 square minus a 3x3 corner. This is a kernel control only.
    xy = ((0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4))
    center = (F(19, 14),)*2
    assert geo.polygon_moments(xy, first=True) == (7, center)
    ring = tuple((x, y, 2) for x, y in xy)
    assert geo.projected_centroid(ring) == (*center, 2)


def test_exact_zero_and_export_limits_are_separate():
    flat = ((0, 0, 0), (1, 0, 0), (2, 0, 0))
    assert geo.projected_centroid(flat) is None
    assert geo.shell_moments([(1, flat)], first=True) == (0, None)
    assert geo.polygon_moments((), first=True) == (0, None)
    assert geo.unit_direction((0, 0)) is None
    assert geo.unit_direction((0, 0, 0)) is None
    assert geo.magnitude((0, 0, 0)) == geo.export_measure(F(0)) == 0.
    assert geo.export_measure(F(-1)) is None
    for size in (F(2)**-1100, F(2)**1100):
        v = (3*size, -4*size, 0)
        assert geo.magnitude(v) is geo.export_measure(size) is None
        assert geo.unit_direction(v) == (.6, -.8, 0.)
    assert geo.unit_direction((F(2)**-2000, 1)) == (0., 1.)
    # The normalized small component is just below the half-subnormal tie.
    half = F(2)**-1075
    assert geo.unit_direction((half, 1)) == (0., 1.)
    assert geo.unit_direction((half + half**2, 1)) == (2.**-1074, 1.)
    assert geo.export_measure(half) is None
    assert geo.export_measure(half + half**2) == 2.**-1074


def altered_split(*, warp):
    """Edit a copy of the captured charts, then re-attribute and reassemble."""
    from pyvoro2.result import _build_tessellation_result

    original = split()
    generators = []
    for i, owner in enumerate(original._data.generators):
        offsets = []
        for x, y, z in owner.local_vertices:
            if warp:
                if x == (.25 if i == 0 else -.25) and y == z == .5:
                    x += 1/64
            elif i == 1:
                y, z = 63*y/64, 63*z/64
            offsets.append((x, y, z))
        generators.append(replace(owner, local_vertices=tuple(offsets)))
    ev = replace(original.contacts._evidence, generators=tuple(generators))
    table = attribute(ev, contact_tol=1/32, products=frozenset({
        'identity', 'reciprocal'}))
    data = replace(original._data, generators=ev.generators, capture=table._capture)
    result = _build_tessellation_result(data, table)
    result.derive_complex().raise_for_status()
    return result


def _check_closure(g):
    for c in g.cells:
        vectors = [tuple(a.sign*x for x in g._store.face_vector(a.child.id))
                   for a in c.boundary]
        assert tuple(map(sum, zip(*vectors))) == (0, 0, 0)


def test_two_scaled_half_cubes_have_one_shared_ring():
    r = altered_split(warp=False)
    g = r.complex
    face, = (f for f in g.faces if f.wall is None)
    a, b = face.observations
    assert (a.measure, b.measure) == (1., (63/64)**2)
    old_average = (a.measure+b.measure)/2
    vector = g._store.face_vector(face.id)
    assert vector == (F(127, 128)**2, 0, 0)
    assert geo.magnitude(vector) == face.area != old_average
    assert g._store.face_centroid(face.id, face.shift) == (.5, .5, .5)
    assert all(r.contacts[o.key].measure is None for o in (a, b))
    # Square frusta, with top and bottom widths changing linearly along X.
    for i, w in enumerate((F(1), F(63, 64))):
        mid = F(127, 128)
        expected = (w*w + w*mid + mid*mid)/6
        assert g._store.cell_moments(i, first=False) == (expected, None)
        assert expected != r.cell_measures[i]
    _check_closure(g)


def test_warped_interface_can_have_zero_residuals():
    g = altered_split(warp=True).complex
    assert g.metric.native.max_squared == g.metric.reported.max_squared == 0
    face, = (f for f in g.faces if f.wall is None)
    h = F(1, 64)
    assert g._store.face_vector(face.id) == (1, -h/2, -h/2)
    for i, sign in enumerate((1, -1)):
        vol = F(1, 2)+sign*h/4
        assert vol not in (F(1, 2)+sign*h/6, F(1, 2)+sign*h/3)
        assert g._store.cell_moments(i, first=False) == (vol, None)
        c = g.cells[i]
        rings = [tuple(v.position for v in use.child.vertices[::use.sign])
                 for use in c.boundary]
        volume, first = _surface_integrals(rings)
        assert volume == vol
        expected = tuple(float(x/vol) for x in first)
        assert g._store.cell_centroid(i, c.shift) == expected
        assert expected == c.centroid != c.local_centroid
    _check_closure(g)


def _exact_position(g, v):
    """Reconstruct the reporting point directly from original observations."""
    positions = []
    for o in v.observations:
        native = _EXACT(g.native_anchor(o.cell.site_id)) + _EXACT(o.local_position)
        positions.append(native + o.cell.shift @ _EXACT(g.native_lattice))
    return _EXACT(g.reporting_origin) + sum(positions) @ _EXACT(
        g.reporting_matrix)/len(positions)


def test_shifted_reflected_skew_shell_matches_surface_integrals():
    basis = np.array([[1., 1., 0.], [-1., .25, .25], [.5, .125, -1.]])
    origin = np.array([5., -3., .125])
    points = np.array([[.25, .25, .25], [.75, .5, .5]]) @ basis + origin
    r = pv.compute(points, domain=pv.PeriodicCell(basis, origin=origin),
                   ids=[91, 4], complex='established')
    g = r.complex
    assert g.reporting_parity == -1
    _check_closure(g)
    for c in g.cells:
        cell = c.translated((7, -4, 3))
        rings = []
        for a in cell.boundary:
            f = a.child
            ring = tuple(_exact_position(g, v) for v in f.vertices)
            area, center = _projected_polygon(ring)
            assert g._store.face_vector(f.id) == area
            assert f.area_vector == tuple(map(float, area))
            assert f.centroid == tuple(map(float, center))
            rings.append(ring[::a.sign])
        volume, first = _surface_integrals(rings)
        assert volume > 0
        assert g._store.cell_moments(c.id, first=False) == (volume, None)
        expected = tuple(float(x/volume) for x in first)
        assert cell.centroid == expected
        assert cell.volume == float(volume)


@pytest.mark.parametrize('d', [2, 3])
def test_periodic_ring_keeps_all_lifts_and_defers_moments(d, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('unrequested descriptor')

    api, domain = rectangular((True,)*d)
    with monkeypatch.context() as m:
        for name in ('polygon_moments', 'shell_moments', 'projected_centroid',
                     'unit_direction'):
            m.setattr(geo, name, fail)
        m.setattr(pv.complex, 'area_vector', fail)
        g = api.compute([[.5]*d], domain=domain, complex='established').complex
        c = g.cells[0]
        assert len(c.vertices) == 2**d and len({v.id for v in c.vertices}) == 1
        for a in c.boundary:
            assert c.across(a.child).across(a.child) == c
            assert c.observation(a.child).sign == a.sign
    data = g._store
    monkeypatch.setattr(geo, 'projected_centroid', fail)
    assert data.cell_moments(0, first=False) == (1, None)
    assert data.cell_centroid(0, (0,)*d) == (.5,)*d
    assert data.cell_centroid(0, (2**1100,)*d) is None
    if d == 2:
        for e in c.edges:
            normal = data.frame.right_normal(data.difference(e.id))
            assert normal == (e.vector[1], -e.vector[0])
    else:
        _check_closure(g)
        for f in c.faces:
            assert geo.magnitude(data.face_vector(f.id)) == 1.
