"""Independent rational and analytic checks for lifted graph geometry."""
from dataclasses import replace
from fractions import Fraction as F
import sys

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar
from pyvoro2._internal.boundary_attribution import attribute
from test_complex_admission import build, split, with_array


def test_each_original_slot_once_even_at_valence_three():
    r = pv.compute([[.5]*3], domain=pv.OrthorhombicCell(
        ((0., 1.),)*3, periodic=(True,)*3), complex='established', contact_tol=0.)
    g = r.complex
    assert g.metric.ok and g.metric.native.n_checked == g.metric.reported.n_checked == 8
    v, = g.vertices
    assert v.position == (0., 0., 0.) and v.metric == g.metric
    assert v.metric.native.worst.key == (0, 0)
    assert v.metric.reported.worst.shift == (0, 0, 0)
    assert len(v.observations) == 8
    for obs in v.translated((1, -2, 3)).observations:
        assert obs.tolerance == obs.native_residual_squared == 0
        assert obs.reported_residual_squared == 0
        assert obs.position == (1., -2., 3.)
        assert g.vertex_for(obs.key).translated(obs.cell.shift).position == obs.position
        assert obs.local_position == r.contacts._evidence.generators[0].local_vertices[
            obs.key[1]]


def test_drift_unequal_budgets_and_inclusive_threshold():
    from pyvoro2._internal.complex_geometry import Frame, audit, mean
    frame = Frame.from_evidence(split(2)._contact_capture.evidence)

    def check(points, budgets):
        aligned = tuple((F(x), F(0)) for x in points)
        center = mean(aligned)
        members = ((7, (i, 0), (0, 0), center, q, F(tau))
                   for i, (q, tau) in enumerate(zip(aligned, budgets)))
        summary = audit(frame, {i: i for i in range(len(points))}, members)
        return center[0], summary

    center, result = check([0, .75, 1.5, 2.25, 3, 2.25, 1.5, .75], [1]*8)
    assert center == F(3, 2)
    for check_result in (result.native, result.reported):
        assert check_result.n_checked == 8 and check_result.n_failed == 2
        assert check_result.max_squared == F(9, 4)
        assert check_result.max_distance_upper == F(3, 2)
        assert check_result.worst.key == (0, 0)
    assert check([0, 1], [.25, 1])[1].native.n_failed == 1
    assert check([0, 1], [.5, .5])[1].ok
    assert check([0, .75, 1.5], [1, 0, 1])[1].ok
    assert check([0, 1, 3], [2, .25, 2])[1].native.n_failed == 1


def test_nonzero_witness_ties_use_vertex_row_slot_and_shift_in_any_visit_order():
    from pyvoro2._internal.complex_geometry import Frame, audit
    frame = Frame.from_evidence(split(2, True)._contact_capture.evidence)
    center = (F(0), F(0))
    # Equal exact errors on opposite sides of both centers. Row 0 has ID 91.
    members = [(v, (site, slot), shift, center, (F(x), F(0)), F(1))
               for v, site, slot, shift, x in [
                   (1, 91, 0, (0, 0), 1), (1, 4, 0, (0, 0), -1),
                   (0, 4, 1, (0, 0), 1), (0, 91, 3, (0, 0), 1),
                   (0, 91, 2, (-1, 0), -1), (0, 4, 2, (0, 0), -1)]]
    for order in (members, reversed(members)):
        m = audit(frame, {91: 0, 4: 1}, order)
        assert m.ok and m.native.max_squared == m.reported.max_squared == 1
        assert m.native.worst == (0, (91, 2), None)
        assert m.reported.worst == (0, (91, 2), (-1, 0))


def test_one_third_single_rounding_and_positive_length_out_of_range():
    from pyvoro2._internal.complex_geometry import Frame, mean
    frame = Frame.from_evidence(split(2, True)._contact_capture.evidence)
    center = mean(((0, 0), (0, 0), (1, 0)))
    assert center[0] == F(1, 3)
    assert frame.position(center, (-1, 0)) == (float(F(-2, 3)), 0.)
    assert frame.position(center, (-1, 0))[0] != float(F(1, 3)) - 1
    for size in (F(2)**1024, F(2)**-1076):
        assert frame.length((size, F(0))) is None
    assert frame.length((F(0), F(0))) == 0.


def test_actual_reporting_rounding_can_fail_while_all_native_positions_agree():
    r = planar.compute([[.5, .5]], domain=planar.RectangularCell(
        ((0., 1.),)*2, periodic=(True, True)), contacts='reciprocal')
    ev = replace(r.contacts._evidence, reporting_origin=(2.**53, 0.))
    g = build(attribute(ev, contact_tol=0))
    assert g.ok and not g.metric.ok and g.metric.native.ok
    assert g.metric.reported.n_failed == 2
    assert g.metric.reported.max_squared == 1
    assert g.metric.reported.worst.shift == (1, 0)
    e = next(e for e in g.edges if e.vector[0])
    assert e.length == 1. and e.endpoints[0] == e.endpoints[1]
    assert e.translated((-2**53, 0)).midpoint == (.5, 0.)
    assert e.translated((2**1100, 0)).endpoints == (None, None)
    assert e.translated((2**1100, 0)).length == 1.
    v = g.vertices[0]
    assert [o.reported_residual_squared for o in v.observations] == [0, 1, 1, 0]


def test_unavailable_audited_lift_does_not_hide_other_lifts():
    r = split(2, True)
    ev = replace(r.contacts._evidence, reporting_origin=(sys.float_info.max, 0.),
                 reporting_matrix=((2.**973, 0.), (0., 1.)))
    g = build(attribute(ev))
    assert g.ok and g.metric.reported.n_unavailable > 0
    assert not g.metric.ok
    assert any(o.reported_residual_squared is None for v in g.vertices
               for o in v.observations)
    v = g.vertices[0]
    assert v.translated((2, 0)).position is None
    assert v.translated((-1, 0)).position is not None


def test_native_drift_does_not_discard_incidence():
    t = split(2).contacts
    # One supported side differs by an exactly representable displacement.
    ev = t._evidence
    a, b = ev.generators
    changed = tuple((x + 2.**-13 if x < 0 else x, y) for x, y in b.local_vertices)
    altered = replace(ev, generators=(a, replace(b, local_vertices=changed)))
    g = build(attribute(altered, contact_tol=2.**-12))
    assert g.ok and g.metric.native.max_squared == F(2)**-28
    assert g.metric.native.n_checked == 8
    e = next(e for e in g.edges if e.wall is None)
    assert all(v.position[0] == .5 + 2.**-14 for v in e.vertices)
    assert {o.position[0] for o in e.vertices[0].observations} == {.5, .5+2.**-13}


def test_exact_wide_shift_after_lattice_shear():
    r = planar.compute([[.5, .5]], domain=planar.RectangularCell(
        ((0., 1.),)*2, periodic=(True, True)), contacts='reciprocal')
    wide = 2**80
    ev = with_array(r.contacts._evidence, 2, [[1., 0.], [float(wide), 1.]])
    g = build(attribute(ev, contact_tol=0))
    assert g.metric.ok and len(g.vertices) == 1
    assert g.vertices[0].translated((-wide, 1)).position == (0., 1.)
    assert sorted(e.length for e in g.edges) == [1., 1.]


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('kind,values', [
    ('weights', [25/64, 0.]), ('radii', [5/8, 0.])])
def test_power_signed_centroid_outside_anchor_and_unpublished_measures(d, kind, values):
    api = planar if d == 2 else pv
    points = [[x]+[.5]*(d-1) for x in (.25, .75)]
    r = api.compute(points, domain=api.Box(((0., 1.),)*d), ids=[91, 4], mode='power',
                    complex='established', **{kind: values})
    g = r.complex
    c = g.cells.by_id(4)
    assert c.anchor == tuple(points[1])
    assert c.native_measure == r.cell_measures[1] == 7/64
    expected = (121/128,) + (.5,)*(d-1)
    assert c.observed_centroid == expected
    assert g.cells.by_id(91).observed_centroid[0] == 57/128
    interior = next(a.child for a in c.boundary if a.child.wall is None)
    for o in interior.observations:
        assert o.measure == 1.
        assert o.centroid == (57/64,) + (.5,)*(d-1)
        assert o.normal == (o.sign,) + (0.,)*(d-1)
        assert r.contacts[o.key].measure is None
    if d == 3:
        assert interior.observed_area == 1.
        assert interior.observed_centroid == (57/64, .5, .5)
        assert interior.observed_normal == (1., 0., 0.)
        for wall in (f for f in c.faces if f.wall is not None):
            assert wall.observed_centroid == wall.representative.centroid
            assert wall.observed_normal == wall.representative.normal
            assert wall.observed_area == wall.representative.measure
    assert 'measures' not in r.contacts.products


def _surface_centroid(evidence, shift, parity):
    # Independent divergence theorem control. For each coordinate x integrate
    # x n_x and x² n_x / 2 on the captured fan triangles, giving volume and
    # first moment. A common reversal of all normals cancels in the ratio.
    chart, = evidence.generators
    exact = np.vectorize(F, otypes=[object])
    points = exact(chart.local_vertices) + exact(evidence.reference.anchors[0])
    points = (points + shift) * (1, 1, parity)
    volume = moment = 0
    for boundary in chart.boundaries:
        a, *ring = points[list(boundary.vertices)]
        for b, c in zip(ring, ring[1:]):
            normal = np.cross(b-a, c-a)
            s = a + b + c
            volume = volume + normal*s/6
            moment = moment + normal*(s**2 + a**2 + b**2 + c**2)/48
    assert volume[0] == volume[1] == volume[2] != 0
    return tuple(map(float, moment/volume))


@pytest.mark.parametrize('parity', [-1, 1])
def test_translated_spatial_seams_and_reported_outward_orientation(parity):
    basis = np.diag([1., 1., float(parity)])
    r = pv.compute([[.5, .5, parity*.5]], domain=pv.PeriodicCell(basis),
                   complex='established')
    g = r.complex
    assert g.reporting_parity == parity
    assert np.array_equal(g.reporting_matrix, basis)
    assert np.array_equal(g.native_lattice, np.eye(3))
    c = g.cells[0].translated((1, -2, 3))
    expected = _surface_centroid(r.contacts._evidence, c.shift, parity)
    assert c.observed_centroid == expected
    np.testing.assert_allclose(c.observed_centroid, (1.5, -1.5, parity*3.5),
                               rtol=0, atol=1e-15)
    for a in c.boundary:
        f = a.child
        sides = f.observations
        # PeriodicCell emits slightly warped local polygons even on this
        # diagonal lattice. Each normal is independently measured.
        for o in sides:
            np.testing.assert_allclose(o.centroid, f.observed_centroid, atol=1e-15)
            np.testing.assert_allclose(o.normal, np.multiply(o.sign, f.observed_normal),
                                       atol=1e-15)
        delta = np.subtract(f.observed_centroid, c.observed_centroid)
        np.testing.assert_allclose(a.sign*np.array(f.observed_normal), 2*delta,
                                   atol=1e-15)
        points = np.array([v.position for v in f.vertices])
        np.testing.assert_allclose(np.cross(points[1]-points[0], points[2]-points[0]),
                                   f.observed_normal, atol=1e-15)


def test_warped_fan_keeps_native_root_and_distinct_vector_area():
    from pyvoro2._internal import complex_geometry as geo
    from pyvoro2._internal.contact_geometry import observed_measure
    # Two triangles of cross magnitudes 1 and sqrt(3), with a lifted last vertex.
    points = ((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 1.))
    z = geo.local_centroid(points)
    w = np.sqrt(3.)
    expected = (np.array([2., 1., 0.]) + w*np.array([1., 2., 1.]))/(3*(1+w))
    np.testing.assert_allclose(list(map(float, z)), expected)
    assert z != geo.local_centroid(points[1:] + points[:1])
    assert observed_measure(points) == np.sqrt(6.)/2 < (1+w)/2
    tiny = 2.**-1074
    assert geo.local_centroid(((0., 0., 0.), (tiny, 0., 0.), (0., tiny, 0.),
                               (1., 1., 0.), (0., 1., 0.))) is None


def test_unavailable_directed_magnitude_does_not_remove_geometry():
    # A thin periodic slab has positive area below the least subnormal.
    r = pv.compute([[.5]*3], domain=pv.OrthorhombicCell(
        ((0., 1.),)*3, periodic=(True,)*3), contacts='reciprocal')
    ev = r.contacts._evidence
    size = 2.**-550
    ev = with_array(ev, 2, np.diag([1., size, size]))
    gen, = ev.generators
    gen = replace(gen, local_vertices=tuple((x, size*y, size*z)
                                            for x, y, z in gen.local_vertices))
    table = attribute(replace(ev, generators=(gen,)), contact_tol=0.)
    g = build(table)
    assert g.ok
    f = next(f for f in g.faces if abs(f.observed_normal[0]) == 1)
    assert all(o.measure is None for o in f.observations)
    assert f.observed_area is None and f.observed_centroid is not None
    assert all('measure_unavailable' in table[o.key].issues for o in f.observations)


@pytest.mark.parametrize('wide', [2**63, 2**80])
def test_export_widens_before_negation_and_object_rows_are_detached(wide):
    r = planar.compute([[.5, .5]], domain=planar.RectangularCell(
        ((0., 1.),)*2, periodic=(True, True)), contacts='reciprocal')
    ev = with_array(r.contacts._evidence, 2, [[1., 0.], [float(wide), 1.]])
    g = build(attribute(ev, contact_tol=0))
    shifts = g.boundary_arrays(2).shifts
    assert min(shifts[:, 0]) == -wide
    assert shifts.dtype == (object if wide > 2**63 else np.int64)
    assert any(a.parent.shift[0] == wide for e in g.edges for a in e.coboundary)
    if shifts.dtype == object:
        assert all(type(x) is int for x in shifts.flat)
        shifts.setflags(write=True)
        shifts.fill(0)
        assert min(g.boundary_arrays(2).shifts[:, 0]) == -wide


def test_smaller_owner_budget_can_fail_despite_complete_gluing():
    # The displaced side belongs to the wide cell. It stays within that
    # owner's support tolerance and the reciprocal budget. The narrow cell
    # has a much smaller diagonal and cannot accept the mean displacement.
    domain = planar.Box(((0., 1.), (0., 1/128)))
    r = planar.compute([[1/256, 1/256], [3/256, 1/256]], domain=domain,
                       contacts='reciprocal')
    ev = r.contacts._evidence
    a, b = ev.generators
    changed = tuple((x + 2.**-34 if x < 0 else x, y) for x, y in b.local_vertices)
    altered = replace(ev, generators=(a, replace(b, local_vertices=changed)))
    g = build(attribute(altered))
    assert g.ok and not g.metric.ok
    assert g.metric.native.n_failed == g.metric.reported.n_failed == 2
    assert g.metric.native.max_squared == F(2)**-70
    e = next(e for e in g.edges if e.wall is None)
    for v in e.vertices:
        near, far = v.observations
        assert near.tolerance < F(2)**-35 < far.tolerance
        assert v.metric.native.n_failed == v.metric.reported.n_failed == 1
        assert np.array_equal(v.position, g.positions(v.id, v.shift))


def test_unavailable_edge_exports_have_nan_masks_without_dropping_an_edge():
    ev = split(2)._contact_capture.evidence
    # Both components can round to finite values while their norm overflows.
    maximum = sys.float_info.max
    g = build(attribute(replace(ev, reporting_matrix=((1., 0.), (maximum, maximum)))))
    assert g.ok and len(g.edges) == 7
    for e in g.edges:
        assert np.isfinite(g.edge_lengths[e.id]) == (e.length is not None)
        assert np.isfinite(g.edge_vectors[e.id]).all() == (e.vector is not None)
    assert np.isnan(g.edge_lengths).sum() == 3
    assert np.isfinite(g.edge_vectors).all()
    # Coarsen the observed coordinates themselves, preserving the local charts.
    wide = planar.compute([[1., 1.]], domain=planar.Box(((0., 2.),)*2),
                          contacts='retain')
    g = build(attribute(replace(wide._contact_capture.evidence,
                                reporting_matrix=((maximum, 0.), (0., 1.)))))
    assert np.isnan(g.edge_vectors).all(axis=1).sum() == 2
    assert np.isnan(g.vertex_positions).all(axis=1).sum() == 2
    assert any(e.midpoint is not None and None in e.endpoints for e in g.edges)


def test_unequal_native_sides_contribute_equally_to_face_summaries():
    # Shorten the second owner's top side and tilt its inward face slightly.
    t = split().contacts
    a, b = t._evidence.generators
    h = 2.**-8
    offsets = tuple((x+h*y if x < 0 else x, y-h if y > 0 else y, z)
                    for x, y, z in b.local_vertices)
    ev = replace(t._evidence, generators=(a, replace(b, local_vertices=offsets)))
    table = attribute(ev, contact_tol=2*h)
    g = build(table)
    face = next(f for f in g.faces if not f.wall)
    first, second = face.observations
    assert first.measure == 1. and second.measure == np.hypot(1-h, h)
    assert first.measure != second.measure
    assert face.observed_area == float((F(1) + F(second.measure))/2)
    assert face.observed_centroid == (.5, .5-h/4, .5)
    normal = np.array([1-h, -h, 0.])
    normal = normal/np.linalg.norm(normal) + [1., 0., 0.]
    np.testing.assert_allclose(face.observed_normal, normal/np.linalg.norm(normal),
                               rtol=1e-14)
    assert all(o.measure == table[o.key].measure for o in face.observations)


def test_opposing_consensus_and_unavailable_side_do_not_synthesize_properties():
    from pyvoro2._internal import complex_geometry as geo
    frame = geo.Frame.from_evidence(split()._contact_capture.evidence)
    face = ((0., 0., 0.), (0., 1., 0.), (1., 1., 0.), (1., 0., 0.))
    assert geo.reported_normal(frame, face) == (0., 0., 1.)
    assert geo.reported_normal(frame, face, face) is None
    perpendicular = tuple((x, z, y) for x, y, z in face)
    assert geo.reported_normal(frame, face, perpendicular) is None


@pytest.mark.parametrize('parity', [-1, 1])
def test_unrounded_qr_reporting_against_rational_oracle(parity):
    basis = np.array([[1., 1., 0.], [-1., .25, .25], [.5, .125, float(parity)]])
    origin = np.array([5., -3., .125])
    points = np.array([[.25, .25, .25], [.75, .5, .5]]) @ basis + origin
    r = pv.compute(points, domain=pv.PeriodicCell(basis, origin=origin),
                   complex='established')
    ev = r.contacts._evidence
    g = r.complex
    exact = np.vectorize(F, otypes=[object])
    lattice = exact(ev.reference.lattice)
    matrix = exact(ev.reporting_matrix)
    shift = (2**17, 7, -4)
    for vertex in g.vertices:
        samples = []
        for o in vertex.observations:
            anchor = exact(ev.reference.anchors[o.key[0]])
            u = exact(ev.generators[o.key[0]].local_vertices[o.key[1]])
            samples.append(anchor + u - o.potential @ lattice)
        center = sum(samples)/len(samples)
        for t in (shift, (0, 0, 0)):
            position = exact(origin) + (center + t @ lattice) @ matrix
            expected = tuple(map(float, position))
            assert vertex.translated(t).position == expected
            assert np.array_equal(g.positions(vertex.id, t), expected)
        for q, o in zip(samples, vertex.observations):
            assert o.native_residual_squared == sum((center-q)**2)
            errors = []
            for t in ((0, 0, 0), o.potential):
                exported = exact(g.positions(vertex.id, t))
                unrounded = exact(origin) + (q + t @ lattice) @ matrix
                errors.append(sum((exported-unrounded)**2))
            assert o.reported_residual_squared == max(errors)
