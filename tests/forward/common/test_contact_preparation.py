"""P3 indexed exact operands, demand boundaries and raw counterpart probes."""
from dataclasses import replace
from fractions import Fraction as F
import gc
import math
import random
import weakref

import pytest

from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal import contact_geometry as geom
from test_contact_integer_geometry import plane_oracle, sub, dot
from test_contacts import square_evidence


@pytest.mark.parametrize('dim', [2, 3])
def test_prepared_rational_planes_and_whole_matches_against_oracles(dim):
    rng = random.Random(181 + dim)
    for _ in range(100):
        n = 2 if dim == 2 else rng.randrange(3, 8)
        points = tuple(tuple(F(rng.randrange(-4, 5), rng.choice((3, 5, 8)))
                             for _ in range(dim)) for _ in range(n))
        normal = tuple(F(rng.randrange(-2, 3), 7) for _ in range(dim))
        pool = points + tuple(tuple(F(int(i == j), 11) for j in range(dim))
                              for i in range(dim))
        tolerance = rng.choice((0., .125, 1., 10.))
        owner = geom.OwnerGeometry(pool, tolerance)
        boundary = geom.PreparedBoundary.from_owner(owner, tuple(range(n)))
        intercept = F(rng.randrange(-4, 5), 13)
        assert geom.plane_valid(owner, boundary, normal, intercept) == plane_oracle(
            pool, points, normal, intercept, tolerance)
        assert boundary.exact_vertices == points
        assert all(boundary.exact_vertices[k] is owner.exact_vertices[k]
                   for k in range(n))
        assert boundary.extents == tuple((min(c), max(c)) for c in zip(*points))
        opposite = tuple(sub(p, normal) for p in reversed(points))
        other = geom.OwnerGeometry(opposite + ((F(1, 17),)*dim,), tolerance)
        mate = geom.PreparedBoundary.from_owner(other, tuple(range(n)))
        tol = F(rng.choice((0, 1, 10)), 3)
        matches = []
        for start in range(n) if dim == 3 else (n-1,):
            slots = tuple((start-k) % n for k in range(n))
            if all(dot(error, error) <= tol*tol for error in (
                    sub(sub(points[k], opposite[j]), normal)
                    for k, j in enumerate(slots))):
                matches.append(slots)
        expected = bool(matches), matches[0] if len(matches) == 1 else None
        assert engine._whole_match(boundary, mate, normal, tol) == expected


@pytest.mark.parametrize('exponent', [0, -80, -600, -1074])
def test_unrelated_owner_exponent_does_not_inflate_whole_match(exponent):
    points = ((F(1, 3), 0), (F(1, 3), F(1, 5)))
    owner = geom.OwnerGeometry(points + ((0, 2.**exponent),), 0)
    boundary = geom.PreparedBoundary.from_owner(owner, (0, 1))
    opposite = geom.OwnerGeometry(tuple(reversed(points)) + ((0, F(1, 7)),), 0)
    mate = geom.PreparedBoundary.from_owner(opposite, (0, 1))
    assert owner.scale == 15 * 2**(-exponent)
    assert boundary.aligned == (15, ((5, 0), (5, 3)))
    assert boundary.aligned is boundary.aligned
    assert engine._whole_match(boundary, mate, (0, 0), F(0)) == (True, (1, 0))
    # Exact inclusive equality across different non-dyadic owner scales.
    assert engine._whole_match(boundary, mate, (F(1, 7), 0), F(1, 7))[0]
    assert not engine._whole_match(boundary, mate, (F(1, 7), 0),
                                   F(1, 7)-F(1, 10**20))[0]


def test_prepared_plane_keeps_inclusive_tolerance_and_strict_witness():
    points = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    for tol, expected in ((math.nextafter(.25, 0), False), (.25, True)):
        owner = geom.OwnerGeometry(points, tol)
        boundary = geom.PreparedBoundary.from_owner(owner, (1, 2))
        assert geom.plane_valid(owner, boundary, (F(1, 3), 0), F(1, 4)) == expected
    owner = geom.OwnerGeometry(((1, 0), (1, 1), (2, 0)), 2)
    boundary = geom.PreparedBoundary.from_owner(owner, (0, 1))
    assert not geom.plane_valid(owner, boundary, (1, 0), 1)


def test_raw_index_retains_invalid_counterpart_probe_and_order(monkeypatch):
    evidence = square_evidence()
    first, second = evidence.generators
    valid = next(b for b in second.boundaries if b.native_label == 0)
    invalid = replace(valid, ordinal=99, vertices=(valid.vertices[0],)*2)
    occurrence = next(b.ordinal for b in first.boundaries if b.native_label == 1)
    original = next(b for b in first.boundaries if b.ordinal == occurrence)
    # A complete planar relation costs one probe and two prefix extensions.
    # Invalid first prevents that completion; invalid last is still probed and
    # exhausts the endpoint after its successful relation. Neither is skipped.
    monkeypatch.setattr(engine, '_WORK_LIMIT', 3)
    for boundaries in ((invalid, valid), (valid, invalid)):
        changed = replace(evidence, generators=(first, replace(
            second, boundaries=boundaries)))
        calls = []
        probes = []
        eligible = engine._eligible
        directed = engine.directed

        def raw(*args):
            calls.append(args[1:])
            return eligible(*args)

        def direct(owner, boundary, *args):
            probes.append(boundary.indices)
            return directed(owner, boundary, *args)

        with monkeypatch.context() as m:
            m.setattr(engine, '_eligible', raw)
            m.setattr(engine, 'directed', direct)
            table = engine.attribute(changed, 0)
        row = table[(0, occurrence)]
        assert row.search_work == (3, 3)
        assert 'reciprocal_incomplete' in row.issues
        assert row.anchor_shift == (0, 0) and row.reciprocal is None
        assert len(calls) == sum(len(g.boundaries) for g in changed.generators)
        # With the invalid observation first, the original endpoint exhausts
        # before testing its valid relation; the opposite endpoint reaches it.
        expected = [original.vertices, valid.vertices]
        assert probes[:2] == (expected[::-1] if boundaries[0] is invalid else expected)
        assert [r.occurrence[1] for r in table.for_cell(1)] == [
            b.ordinal for b in boundaries]


def test_finite_identity_does_not_prepare_reciprocal_or_rational_data(monkeypatch):
    def fail(*args):
        raise AssertionError('unrequested preparation')

    for name in ('extents', 'aligned', 'exact_vertices'):
        monkeypatch.setattr(geom.PreparedBoundary, name, property(fail))
    monkeypatch.setattr(geom.OwnerGeometry, 'exact_vertices', property(fail))
    table = engine.attribute(square_evidence(), products={'identity'})
    table.require_complete(reference='effective')


def test_prepared_operands_die_with_operation_even_when_result_survives(monkeypatch):
    # The tracking subclass adds weak-reference support without changing the
    # production record's size or retaining a geometry object in the result.
    class Tracked(geom.PreparedBoundary):
        pass

    references = []
    original = Tracked.from_owner

    def prepare(*args):
        boundary = original(*args)
        references.append(weakref.ref(boundary))
        return boundary

    monkeypatch.setattr(engine, 'PreparedBoundary', Tracked)
    monkeypatch.setattr(Tracked, 'from_owner', prepare)
    evidence = square_evidence()
    table = engine.attribute(evidence)
    gc.collect()
    assert references and all(r() is None for r in references)
    assert table._evidence is evidence
    table.require_complete(reference='effective', reciprocal=True)
    references.clear()

    def fail(*args):
        raise RuntimeError('injected predicate failure')

    with monkeypatch.context() as m:
        m.setattr(engine, 'directed', fail)
        with pytest.raises(RuntimeError, match='injected predicate failure'):
            engine.attribute(evidence)
    gc.collect()
    assert references and all(r() is None for r in references)
