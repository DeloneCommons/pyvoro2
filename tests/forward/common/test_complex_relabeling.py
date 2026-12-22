"""Fixed input rows determine the gauge. Public keys keep external labels."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from itertools import permutations

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar
from pyvoro2._internal.boundary_attribution import attribute
from test_complex_admission import build


def _row_key(g, key):
    return (g.site_ids.index(key[0]), *key[1:])


def _mapped_contacts(g, table):
    """Compare every field, including search work and both shift references."""
    mapped = []
    for row in table:
        if row.wall is None:
            row = replace(row, adjacent_cell=g.site_ids.index(row.adjacent_cell),
                          reciprocal=_row_key(g, row.reciprocal))
        mapped.append(replace(row, occurrence=_row_key(g, row.occurrence)))
    for reference in ('anchor', 'effective'):
        expected = set()
        for row in table:
            if row.wall is None:
                i, j = row.occurrence[0], row.adjacent_cell
                s = getattr(row, reference+'_shift')
                expected.add(min((i, j, s), (j, i, tuple(-x for x in s))))
        assert table.keys(reference=reference) == tuple(sorted(expected))
    return tuple(mapped)


def _mapped_check(g, check):
    w = check.worst
    return replace(check, worst=w._replace(key=_row_key(g, w.key)))


def _signature(g, table):
    """Retain the actual order of every buffer, class and member."""
    g.raise_for_status()
    arrays = [g.vertex_positions, g.edge_vectors, g.edge_lengths, g.empty_mask]
    for k in range(1, g.dimension+1):
        arrays.extend(g.boundary_arrays(k))
    buffers = tuple((a.shape, a.dtype, a.tobytes()) for a in arrays)
    observations = []
    for level in (g.vertices, g.edges, g.faces):
        roots = []
        for i, x in enumerate(level):
            members = x.observations
            keys = [_row_key(g, o.key) for o in members]
            assert x.id == i and keys == sorted(keys)
            assert members[0] == x.representative
            assert members[0].potential == (0,)*g.dimension and members[0].sign == 1
            roots.append(keys[0])
            assert all(o.key[0] == o.cell.site_id for o in members)
            observations.append(tuple((k, o.potential, o.sign, o.cell.site_index,
                                       o.cell.shift) for k, o in zip(keys, members)))
        assert roots == sorted(roots)
    metrics = tuple((_mapped_check(g, m.native), _mapped_check(g, m.reported))
                    for m in (g.metric, *(v.metric for v in g.vertices)))
    edges = tuple((e.centroid, e.normal if g.dimension == 2 else None) for e in g.edges)
    faces = tuple((f.area_vector, f.area, f.normal, f.centroid) for f in g.faces)
    cells = tuple((c.area if g.dimension == 2 else c.volume, c.centroid,
                   c.local_centroid) for c in g.cells)
    geometry = edges, faces, cells
    return buffers, observations, _mapped_contacts(g, table), metrics, geometry


@pytest.mark.parametrize('d', [2, 3])
def test_zero_error_ties_and_shared_outward_orientation_follow_the_first_row(d):
    api = planar if d == 2 else pv
    points = [[x]+[.5]*(d-1) for x in (.75, .25)]
    signatures = []
    for ids in ([0, 1], [1, 0]):
        r = api.compute(points, domain=api.Box(((0., 1.),)*d), ids=ids,
                        blocks=(2,)+(1,)*(d-1),
                        complex='established')
        g = r.complex
        shared, = (x for x in (g.edges if d == 2 else g.faces) if x.wall is None)
        assert shared.representative.cell == g.cells[0]
        assert shared.representative.normal == (-1.,)+(0.,)*(d-1)
        if d == 2:
            assert shared.vector == (0., -1.)
        assert shared.normal == (-1.,)+(0.,)*(d-1)
        assert [(a.parent.id, a.sign) for a in shared.coboundary] == [(0, 1), (1, -1)]
        for check in (g.metric.native, g.metric.reported):
            assert check.max_squared == 0
            assert check.worst.vertex_id == 0
            assert _row_key(g, check.worst.key) == (0, 0)
        assert g.metric.native.worst.shift is None
        assert g.metric.reported.worst.shift == (0,)*d
        for v in g.vertices:
            first = min(_row_key(g, o.key) for o in v.observations)
            for check in (v.metric.native, v.metric.reported):
                assert check.worst.vertex_id == v.id
                assert _row_key(g, check.worst.key) == first
        signatures.append(_signature(g, r.contacts))
    assert signatures[0] == signatures[1]


_ORIGIN = (2.**49-1, 0., 0.)
_POINTS = [[5/16, .5, .5], [13/16, .5, .5]]


def _seam(ids, offsets):
    if offsets is None:
        domain = pv.PeriodicCell(np.eye(3), origin=_ORIGIN)
        r = pv.compute(np.add(_POINTS, _ORIGIN), domain=domain, ids=ids,
                       contact_tol=1/16, complex='established')
        return r.complex, r.contacts

    # Make the seam deterministic even if the native cutter rounds differently.
    # In the left lift the two x values are 1/16 - h and 1/16 + 2h, h = 1/1024.
    # Their mean rounds to 1/16 here and 1/8 one period higher, beyond 2**49.
    # Swap the offsets to put the right owner's error over budget in its lift.
    domain = pv.OrthorhombicCell(((0., 1.),)*3, periodic=(True,)*3)
    r = pv.compute(_POINTS, domain=domain, ids=ids, contacts='retain')
    ev = r._contact_capture.evidence
    generators = []
    for i, gen in enumerate(ev.generators):
        side = -1 if i == 0 else 1
        dx = offsets[i]/1024
        local = tuple(((.25 if x > 0 else -.25) + (dx if side*x > 0 else 0.),
                       .5 if y > 0 else -.5, .5 if z > 0 else -.5)
                      for x, y, z in gen.local_vertices)
        generators.append(replace(gen, local_vertices=local))
    evidence = replace(ev, generators=tuple(generators), reporting_origin=_ORIGIN)
    table = attribute(evidence, contact_tol=1/16)
    return build(table), table


def _check_audit(g, check, errors):
    # Each record contributes one maximum, with the first maximizing lift.
    square, address = min(errors, key=lambda e: (-e[0], e[1]))
    assert check.n_checked == len(errors) and check.n_unavailable == 0
    assert check.max_squared == square
    assert check.n_failed == sum(err > F(1, 16)**2 for err, _ in errors)
    assert check.ok == (check.n_failed == 0)
    assert _mapped_check(g, check).worst == address


def _audit_unit_seam(g, table):
    """Independent dyadic reconstruction in the identity frame at both lifts."""
    exact = np.vectorize(F, otypes=[object])
    origin = exact(_ORIGIN)
    ev = table._evidence
    assert np.array_equal(g.native_lattice, np.eye(3))
    assert np.array_equal(g.reporting_matrix, np.eye(3))
    assert np.array_equal(ev.reference.anchors, _POINTS)
    native, reported = [], []
    for v in g.vertices:
        members = v.observations
        raw = []
        for o in members:
            i, slot = _row_key(g, o.key)
            local = ev.generators[i].local_vertices[slot]
            raw.append(exact(_POINTS[i])+exact(local))
        # The nearest integer displacement recovers each lift independently
        # for this unit lattice and these small perturbations.
        samples = []
        for point, o in zip(raw, members):
            potential = tuple(map(round, point-raw[0]))
            assert o.potential == potential == g.vertex_for(o.key).shift
            samples.append(point-potential)
        center = sum(samples)/len(samples)
        for q, o in zip(samples, members):
            assert o.tolerance == F(1, 16)
            key = _row_key(g, o.key)
            n = sum((center-q)**2)
            assert o.native_residual_squared == n
            native.append((n, (v.id, key, None)))
            errors = []
            for t in sorted({(0, 0, 0), o.potential}):
                rounded = tuple(map(float, origin+center+t))
                assert v.translated(t).position == rounded
                assert tuple(g.positions(v.id, t)) == rounded
                errors.append((sum((exact(rounded)-(origin+q+t))**2), t))
            error, lift = max(errors, key=lambda e: e[0])
            assert o.reported_residual_squared == error
            reported.append((error, (v.id, key, lift)))
        _check_audit(g, v.metric.native, native[-len(samples):])
        _check_audit(g, v.metric.reported, reported[-len(samples):])
    assert len(native) == len(reported) == 16
    _check_audit(g, g.metric.native, native)
    _check_audit(g, g.metric.reported, reported)


@pytest.mark.parametrize('offsets', [None, (-1, 2), (2, -1)])
def test_rounding_at_a_periodic_seam_is_independent_of_labels(offsets):
    signatures = []
    for ids in ([0, 1], [1, 0]):
        g, table = _seam(ids, offsets)
        assert g.ok and table.is_complete(reference='anchor', slots=True)
        _audit_unit_seam(g, table)
        if offsets is not None:
            error = F(1, 16)-F(offsets[1], 1024)
            assert g.metric.reported.max_squared == error**2
            assert g.metric.reported.n_failed == (4 if offsets[1] < 0 else 0)
            assert g.metric.native.ok and g.metric.ok == (offsets[1] > 0)
        signatures.append(_signature(g, table))
    assert signatures[0] == signatures[1]


def _check_squared(parent):
    coefficients = Counter()
    for a in parent.boundary:
        assert a in a.child.coboundary
        for b in a.child.boundary:
            coefficients[b.child] += a.sign*b.sign
    assert not any(coefficients.values())


def _check_reflected_walks(r, points, basis, source_lifts):
    g = r.complex
    assert g.reporting_parity == -1 and g.metric.ok
    shift = (2, -3, 1)
    for cell in g.cells:
        owner = cell.translated(shift)
        i = cell.site_index
        start = points[i] + shift @ basis
        assert owner.anchor == tuple(start)
        _check_squared(owner)
        # There are self-neighbors in distinct images of the same face orbit.
        assert len({f.id for f in owner.faces}) < len(set(owner.faces))
        for use in owner.boundary:
            face = use.child
            key = cell.site_id, use.ordinal
            row = r.contacts[key]
            assert g.boundary_for(key).translated(shift) == face
            j = g.site_ids.index(row.adjacent_cell)
            opposite = tuple(np.add(shift, row.anchor_shift))
            neighbor = g.cells[j].translated(opposite)
            back = neighbor.boundary[row.reciprocal[1]]
            assert back.child == face and back.sign == -use.sign
            assert g.boundary_for(row.reciprocal).translated(opposite) == face
            assert set(face.coboundary) == {use, back}
            mate = r.contacts[row.reciprocal]
            assert mate.reciprocal == key
            returned = np.add(opposite, mate.anchor_shift)
            assert g.cells.by_id(mate.adjacent_cell).translated(returned) == owner
            assert row.effective_shift == tuple(
                row.anchor_shift + source_lifts[i] - source_lifts[j])

            # In negative parity the original native slot cycle is outward
            # in Cartesian coordinates. Match it up to cyclic rotation only.
            cycle = face.vertices[::use.sign]
            ring = tuple(g.vertex_for((cell.site_id, k)).translated(shift)
                         for k in row.vertex_indices)
            k = ring.index(cycle[0])
            assert ring[k:] + ring[:k] == cycle
            xyz = np.array([v.position for v in cycle])
            connector = points[j] + opposite @ basis - start
            unit = connector/np.linalg.norm(connector)
            # Every corner lies on the independently known source bisector.
            np.testing.assert_allclose((xyz-start-connector/2) @ unit, 0., atol=1e-14)
            assert np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0]) @ unit > 0
            np.testing.assert_allclose(owner.outward_normal(face), unit,
                                       rtol=0, atol=1e-14)
            assert neighbor.outward_normal(face) == tuple(
                -x for x in owner.outward_normal(face))
            side, = (o for o in face.observations if o.cell == owner)
            assert side.key == key and side.measure == row.measure
            np.testing.assert_allclose(side.normal, unit, rtol=0, atol=1e-14)
    for face in g.faces:
        _check_squared(face.translated(shift))


def test_reflected_lattice_all_labelings_preserve_oriented_lifts_and_buffers():
    basis = np.array([[1., 0., 0.], [.25, 1., 0.], [.125, .25, -1.]])
    fractions = np.array([[47, 38, 43], [34, 38, 27], [18, 42, 51], [25, 48, 8]])/64
    points = fractions @ basis
    domain = pv.PeriodicCell(basis)
    baseline = None
    for ids in permutations([0, 1, 4, 91]):
        r = pv.compute(points, domain=domain, ids=ids, complex='established',
                       boundary_measures=True)
        _check_reflected_walks(r, points, basis, np.zeros_like(points, dtype=int))
        current = _signature(r.complex, r.contacts)
        if baseline is None:
            baseline = current
        assert current == baseline, ids

    # Distinguish effective/source shifts from the anchor shifts used by incidence.
    lifts = np.array([[2, -3, 1], [0, 0, 0], [-1, 0, 2], [4, 2, -1]])
    r = pv.compute(points + lifts @ basis, domain=domain, ids=[91, 1, 4, 0],
                   complex='established', boundary_measures=True)
    _check_reflected_walks(r, points, basis, lifts)
