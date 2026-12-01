"""Independent exact oracles for the observed-contact mathematics."""
from fractions import Fraction as F
from itertools import product
import random

import pytest

from pyvoro2._internal import contact_geometry as geom
from pyvoro2._internal.lattice_box import (
    WorkAllowance, SearchIncomplete, enumerate_box,
)


def test_exact_boxes_against_bounded_brute_force():
    rng = random.Random(351)
    for dim in (2, 3):
        for _ in range(30):
            lattice = tuple(tuple(F(rng.randint(-2, 2), 2) if j < i else
                                  F(rng.randint(2, 4)) if j == i else F(0)
                                  for j in range(dim)) for i in range(dim))
            axes = tuple(rng.choice((False, True)) for _ in range(dim))
            bounds = tuple((F(rng.randint(-4, 0), 2),
                            F(rng.randint(0, 4), 2)) for _ in range(dim))
            oracle = set()
            for c in product(range(-6, 7), repeat=dim):
                if any(c[k] and not axes[k] for k in range(dim)):
                    continue
                t = [sum(c[k] * lattice[k][j] for k in range(dim))
                     for j in range(dim)]
                if all(lo <= x <= hi for x, (lo, hi) in zip(t, bounds)):
                    oracle.add(c)
            assert set(enumerate_box(lattice, axes, bounds,
                                     WorkAllowance(100000))) == oracle


def test_wide_shear_and_inactive_axes():
    m = 2**80
    lattice = ((F(1), F(0)), (F(m), F(1)))
    assert list(enumerate_box(lattice, (True, True), ((0, 0), (1, 1)),
                              WorkAllowance(3))) == [(-m, 1)]
    assert list(enumerate_box(lattice, (False, True), ((0, 0), (1, 1)),
                              WorkAllowance(3))) == []


def test_incomplete_is_distinct_from_empty_and_zero_is_charged():
    lattice = ((F(1), F(0)), (F(0), F(1)))
    work = WorkAllowance(2)
    with pytest.raises(SearchIncomplete):
        list(enumerate_box(lattice, (True, True), ((-1, 1), (-1, 1)), work))
    assert work.used == 2
    with pytest.raises(SearchIncomplete):
        list(enumerate_box(lattice, (False, False), ((0, 0), (0, 0)),
                           WorkAllowance(0)))


def test_scale_is_specified_outward_dyadic_not_float_sqrt():
    x = F(2)
    s = geom.sqrt_upper(x)
    b = F(1, 2**80)
    assert s * s >= x and (s - b)**2 < x
    owner = geom.OwnerGeometry(((0., 0.), (1., 0.), (0., 1.)))
    assert owner.tau == F(1e-10) * s
    assert geom.OwnerGeometry(((0., 0.), (1., 0.), (0., 1.)), 0).tau == 0


def owner_for_face(face, dim=3):
    # Native inward order; cube extends toward negative normal.
    return geom.OwnerGeometry(tuple(face) + ((0., 0., -1.),))


def test_projection_accepts_collinear_slots_and_rejects_bad_cycles():
    # Outward order is CCW in xy, native order is reversed.
    good = ((0, 0, 1), (2, 0, 1), (2, 2, 1), (1, 2, 1), (0, 2, 1))
    native = tuple(reversed(good))
    owner = owner_for_face(native)
    assert geom.directed(owner, native, (F(0), F(0), F(2)), F(0))
    bad = [good[::-1], (good[0], good[2], good[1], good[4]),
           good + (good[0],), (good[0], good[2], good[1], good[2], good[4])]
    for cycle in bad:
        assert not geom.directed(owner, tuple(reversed(cycle)), (0, 0, 2), 0)
    star = ((0, 3, 1), (2, -3, 1), (-3, 1, 1), (3, 1, 1), (-2, -3, 1))
    assert not geom.directed(owner_for_face(star), star, (0, 0, 2), 0)


def test_thin_strict_witness_and_offsite_power():
    # The mean is on the wrong side, but a strictly negative witness exists.
    owner = geom.OwnerGeometry(((0., 0.), (2e-12, 0.),
                                (2e-12, 1.), (-1e-14, 1.)), 1e-10)
    assert geom.directed(owner, ((0, 0), (0, 1)), (2, 0), -4)
    # Off-site cell: x in [-3,-2], right boundary x=-2, D=2, Delta=-12.
    owner = geom.OwnerGeometry(((-3., 0.), (-2., 0.), (-2., 1.), (-3., 1.)), 0)
    assert geom.directed(owner, ((-2, 0), (-2, 1)), (2, 0), -12)
    assert not geom.directed(owner, ((-2, 1), (-2, 0)), (2, 0), -12)
    assert not geom.directed(owner, ((-2, 0), (-2, 1)), (0, 0), 0)


def test_measures_do_not_underflow_intermediates_or_drop_small_positive():
    assert geom.observed_measure(((0., 0.), (2.**-600, 0.))) == 2.**-600
    face = ((0., 0., 0.), (2.**-300, 0., 0.),
            (2.**-300, 2.**-300, 0.), (0., 2.**-300, 0.))
    assert geom.observed_measure(face) == 2.**-600
    assert geom.observed_measure(((0., 0.), (0., 0.))) == 0
    assert geom.observed_measure(((0., 0.), (float('nan'), 0.))) is None


def test_measure_rounding_uses_exact_midpoints_not_the_tolerance_enclosure():
    import math
    import sys
    x, y = 1. + 2.**-52, 2.**-26
    assert geom.observed_measure(((0., 0.), (x, y))) == x
    x, y = sys.float_info.max, float.fromhex('0x1.6a09e667f3bccp+997')
    assert geom.observed_measure(((0., 0.), (x, y))) == x
    assert geom.observed_measure(((0., 0.), (x, x))) is None
    assert math.hypot(x, y) == x
