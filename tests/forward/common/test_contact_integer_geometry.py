"""Independent rational and binary64-grid oracles for the integer kernels."""
from fractions import Fraction as F
from itertools import combinations
import math
import random
import struct
import sys

import pytest

from pyvoro2._internal import contact_geometry as geom
from pyvoro2._internal.boundary_attribution import _whole_match


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
            a[0]*b[1]-a[1]*b[0])


def rational_points(points):
    return tuple(tuple(F(x) for x in p) for p in points)


def rank_oracle(points):
    if not points:
        return False
    points = rational_points(points)
    rows = [list(sub(p, points[0])) for p in points[1:]]
    rank = 0
    for column in range(len(points[0])):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(rank+1, len(rows)):
            ratio = rows[i][column] / rows[rank][column]
            rows[i] = [x-ratio*y for x, y in zip(rows[i], rows[rank])]
        rank += 1
    return rank == len(points[0])


def projection_oracle(points, normal):
    """Construct the rational orthogonal projection, independently of the chart."""
    normal = tuple(map(F, normal))
    square = dot(normal, normal)
    if not square or len(points) < len(normal):
        return False
    projected = [sub(p, tuple(n*dot(p, normal)/square for n in normal))
                 for p in rational_points(points)]
    if len(set(projected)) != len(projected):
        return False
    if len(normal) == 2:
        if len(projected) != 2:
            return False
        x, y = sub(projected[1], projected[0])
        return dot((y, -x), normal) > 0
    projected.reverse()
    edges = list(zip(projected, projected[1:] + projected[:1]))
    if sum(dot(normal, cross(a, b)) for a, b in edges) <= 0:
        return False
    return all(dot(normal, cross(sub(b, a), sub(p, a))) >= 0
               for a, b in edges for p in projected)


def plane_oracle(owner, boundary, normal, intercept, tolerance):
    normal = tuple(map(F, normal))
    if not rank_oracle(owner) or not any(normal):
        return False
    bound = dot(normal, normal) * F(tolerance)**2
    residuals = [dot(normal, p)-intercept for p in rational_points(owner)]
    return (all((dot(normal, p)-intercept)**2 <= bound
                for p in rational_points(boundary))
            and all(r <= 0 or r*r <= bound for r in residuals)
            and any(r < 0 for r in residuals)
            and projection_oracle(boundary, normal))


def float_at(bits):
    return struct.unpack('>d', struct.pack('>Q', bits))[0]


def measure_oracle(points):
    """Search ordered binary64 values and compare their exact midpoint squares.

    No exponent selection, integer square root or production helper is used.
    """
    points = rational_points(points)
    if len(points[0]) == 2:
        direction = sub(points[1], points[0])
    else:
        direction = tuple(sum(c[k] for c in (
            cross(a, b) for a, b in zip(points, points[1:] + points[:1]))) / 2
            for k in range(3))
    square = dot(direction, direction)
    if not square:
        return 0.0
    maximum = 0x7fefffffffffffff
    lo, hi = 0, maximum
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if F(float_at(mid))**2 <= square:
            lo = mid
        else:
            hi = mid-1
    lower = F(float_at(lo))
    upper = F(float_at(lo+1)) if lo < maximum else F(2)**1024
    middle_square = ((lower+upper)/2)**2
    rounded = lo + (square > middle_square or
                    (square == middle_square and lo % 2 == 1))
    return float_at(rounded) if 0 < rounded <= maximum else None


@pytest.mark.parametrize('dim', [2, 3])
def test_integer_rank_and_owner_tolerance_against_rational_elimination(dim):
    rng = random.Random(177 + dim)
    for _ in range(150):
        points = tuple(tuple(F(rng.randrange(-3, 4), 2**rng.randrange(4))
                             for _ in range(dim)) for _ in range(rng.randrange(9)))
        # Include many exact lower-dimensional and duplicate cases.
        if points and rng.choice((True, False)):
            points = tuple(p[:-1] + (sum(p[:-1]),) for p in points)
        owner = geom.OwnerGeometry(points)
        assert owner.valid == rank_oracle(points)
        widths = [max(col)-min(col) for col in zip(*points)]
        assert owner.tau == F(1e-10) * geom.sqrt_upper(dot(widths, widths))
    assert not geom.OwnerGeometry(((float('inf'),)*dim,)).valid


@pytest.mark.parametrize('dim', [2, 3])
def test_projection_and_directed_predicates_against_rational_geometry(dim):
    rng = random.Random(351 + dim)
    for _ in range(250):
        normal = tuple(F(rng.randrange(-2, 3), rng.choice((1, 3, 5)))
                       for _ in range(dim))
        points = tuple(tuple(F(rng.randrange(-4, 5), 4) for _ in range(dim))
                       for _ in range(2 if dim == 2 else rng.randrange(3, 8)))
        assert geom.projected_valid(points, normal) == projection_oracle(points, normal)
        owner = points + tuple(tuple(F(int(i == j)) for j in range(dim))
                               for i in range(dim))
        tolerance = rng.choice((0., .125, 1., 10.))
        intercept = F(rng.randrange(-4, 5), 3)
        prepared = geom.OwnerGeometry(owner, tolerance)
        assert geom.plane_valid(prepared, points, normal, intercept) == plane_oracle(
            owner, points, normal, intercept, tolerance)
        delta = F(rng.randrange(-4, 5), 7)
        assert geom.directed(prepared, points, normal, delta) == plane_oracle(
            owner, points, normal, (dot(normal, normal)+delta)/2, tolerance)


def test_plane_exact_tolerance_boundary_and_owner_side():
    boundary = ((F(1), F(0)), (F(1), F(1)))
    owner = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    for tol, expected in ((math.nextafter(.25, 0), False), (.25, True),
                          (math.nextafter(.25, 1), True)):
        prepared = geom.OwnerGeometry(owner, tol)
        assert geom.plane_valid(prepared, boundary, (F(1, 3), F(0)),
                                F(1, 4)) == expected
    # Owner-side rejection is separate from the boundary slab test.
    outside = owner + ((2., .5),)
    assert not geom.plane_valid(geom.OwnerGeometry(outside, .25), boundary, (1, 0), 1)
    assert not geom.plane_valid(geom.OwnerGeometry(boundary, 2), boundary, (1, 0), 1)
    no_witness = ((1., 0.), (2., 0.), (1., 1.))
    assert not geom.plane_valid(geom.OwnerGeometry(no_witness, 2), boundary, (1, 0), 1)


def test_every_edge_support_and_projected_distinctness():
    star = ((0, 3, 1), (2, -3, 1), (-3, 1, 1), (3, 1, 1), (-2, -3, 1))
    cycles = [star, star[::-1], ((0, 0, 0), (0, 0, 1), (1, 1, 0)),
              ((0, 0, 0), (2, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
    for cycle in cycles:
        assert not geom.projected_valid(cycle, (0, 0, 1))
    good = ((0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0))[::-1]
    assert geom.projected_valid(good, (0, 0, 1))
    # A non-axis normal exercises the other chart, including normal offsets.
    lifted = tuple((x, y, -x-y) for x, y, _ in good)
    assert geom.projected_valid(lifted, (1, 1, 1))


def test_whole_matching_against_all_rational_slot_maps():
    rng = random.Random(177)
    for dim in (2, 3):
        for _ in range(120):
            n = 2 if dim == 2 else rng.randrange(3, 8)
            first = tuple(tuple(F(rng.randrange(-3, 4), 3) for _ in range(dim))
                          for _ in range(n))
            connector = tuple(F(rng.randrange(-2, 3), 7) for _ in range(dim))
            second = tuple(sub(p, connector) for p in reversed(first))
            tol = rng.choice((F(0), F(1, 3), F(10)))
            matches = []
            for start in range(n) if dim == 3 else (n-1,):
                slots = tuple((start-k) % n for k in range(n))
                if all(dot(error, error) <= tol*tol for error in (
                        sub(sub(first[k], second[j]), connector)
                        for k, j in enumerate(slots))):
                    matches.append(slots)
            expected = bool(matches), matches[0] if len(matches) == 1 else None
            assert _whole_match(first, second, connector, tol) == expected
    first, second = ((0, 0), (0, 1)), ((0, 1), (0, 0))
    assert _whole_match(first, second, (F(1, 3), 0), F(1, 3))[0]
    assert not _whole_match(first, second, (F(1, 3), 0), F(1, 3)-F(1, 10**20))[0]


def test_measure_against_independent_binary64_grid():
    rng = random.Random(5201)
    for dim in (2, 3):
        for _ in range(90):
            exponent = rng.randrange(-1070, 1000)
            points = tuple(tuple(math.ldexp(rng.uniform(-1, 1), exponent)
                                 for _ in range(dim))
                           for _ in range(2 if dim == 2 else rng.randrange(3, 8)))
            assert geom.observed_measure(points) == measure_oracle(points)


def test_measure_ties_subnormals_overflow_and_exact_zero():
    tiny, largest = 2.**-1074, sys.float_info.max
    cases = [
        (((-2.**-53, 0.), (1., 0.)), 1.),
        (((-2.**-53, 0.), (1.+2.**-52, 0.)), 1.+2.**-51),
        (((0., 0.), (tiny, 0.)), tiny),
        (((0., 0., 0.), (tiny, 0., 0.), (0., 1., 0.)), None),
        (((0., 0., 0.), (3*tiny, 0., 0.), (0., 1., 0.)), 2*tiny),
        (((-2.**970, 0.), (largest, 0.)), None),  # overflow midpoint
        (((-math.nextafter(2.**970, 0), 0.), (largest, 0.)), largest),
        (((0., 0.), (0., 0.)), 0.),
    ]
    for points, expected in cases:
        assert geom.observed_measure(points) == expected == measure_oracle(points)
    for points in ((), ((0., 0.),), ((float('nan'), 0.), (0., 0.))):
        assert geom.observed_measure(points) is None
    for points in (((0., 0., 0.),), ((0., 0., 0.), (1., 1., 1.))):
        assert geom.observed_measure(points) == 0.


def test_rank_determinant_is_not_rounded_to_zero():
    # All displacement triples, including a very thin but exactly positive one.
    points = ((0., 0., 0.), (1., 1., 0.), (1., 0., 1.),
              (2., 1., math.nextafter(1., 2.)))
    assert geom.OwnerGeometry(points).valid
    assert any(dot(a, cross(b, c))
               for a, b, c in combinations(rational_points(points)[1:], 3))
