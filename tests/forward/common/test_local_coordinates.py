"""Bitwise checks of typed local positions from the original native operands."""
from dataclasses import replace
from fractions import Fraction
import math
import random
import sys

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar
from pyvoro2._internal import complex_geometry as geo
from pyvoro2._internal.native_evidence import _ArraySnapshot
from pyvoro2.local import LocalCellSequence
from test_local_views import api, sides, unit


def bits(point):
    return None if point is None else tuple(float.hex(x) for x in point)


def exact(data, anchor, offset):
    """Evaluate the row-vector affine expression without the frame helpers."""
    if offset is None:
        return None
    try:
        native = [Fraction(a) + Fraction(u) for a, u in zip(anchor, offset)]
        point = []
        for j, b in enumerate(data.reporting_origin):
            value = Fraction(b)
            for i, x in enumerate(native):
                value += x * Fraction(data.reporting_matrix[i][j])
            point.append(float(value))
        return tuple(point)
    except (ValueError, OverflowError):
        return None


def check_reads(result, monkeypatch):
    data = result._data
    fallback = (any(data.reporting_origin)
                or not np.array_equal(data.reporting_matrix, np.eye(result.dimension)))
    calls = []
    position = geo.Frame.position

    def trace(*args):
        calls.append(True)
        return position(*args)

    monkeypatch.setattr(geo.Frame, 'position', trace)
    for i, g in enumerate(data.generators):
        anchor = tuple(map(float, data.anchors.view()[i]))
        c = result.cells.by_id(data.external_ids[i])
        assert c.site_index == i
        assert bits(c.anchor) == bits(exact(data, anchor, (0.,)*result.dimension))
        assert bool(calls) == fallback
        calls.clear()
        if not data.geometry and g.computed:
            with pytest.raises(ValueError, match='return_geometry'):
                c.vertices
            continue
        slots = tuple(bits(exact(data, anchor, v)) for v in g.local_vertices)
        assert tuple(map(bits, c.vertices)) == slots
        assert bool(calls) == (bool(slots) and fallback)
        calls.clear()
        for side, boundary in zip(sides(c), g.boundaries, strict=True):
            assert side.owner is c and side.vertex_indices == boundary.vertices
            assert tuple(map(bits, side.vertices)) == tuple(
                slots[k] for k in boundary.vertices)
            assert bool(calls) == fallback
            calls.clear()


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('options', [{}, {'contacts': 'retain'},
                                     {'return_diagnostics': True}])
def test_shifted_box_reports_in_native_frame(d, options, monkeypatch):
    cls = planar.RectangularCell if d == 2 else pv.OrthorhombicCell
    domain = cls(((2., 3.),)*d, periodic=(True,)*d)
    points = [[3.25]+[2.25]*(d-1), [2.75]*d, [1.5]+[2.75]*(d-1)]
    r = api(d).compute(points, domain=domain, ids=[91, 4, 37], **options)
    assert r.origin == (2.,)*d and r._data.reporting_origin == (0.,)*d
    assert tuple(r.site_shifts[:, 0]) == (1, 0, -1)
    check_reads(r, monkeypatch)


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('geometry', [True, False])
def test_hidden_and_reduced_anchors(d, geometry, monkeypatch):
    r = api(d).compute([[x]+[.5]*(d-1) for x in (.25, .5, .75)],
                       domain=unit(d), mode='power', radii=[.5, 0., .5],
                       ids=[91, 37, 4], return_geometry=geometry, contacts='retain')
    assert tuple(r.empty_mask) == (False, True, False)
    check_reads(r, monkeypatch)


@pytest.mark.parametrize('case', ['aligned', 'translated', 'rotated', 'reflected',
                                  'perturbed', 'large'])
def test_skew_reporting_map(case, monkeypatch):
    rows = np.array([[1., 0., 0.], [.25, 1., 0.], [.125, -.375, 1.]])
    origin = (0.,)*3
    if case == 'translated':
        origin = (-1., 0., 0.)
    elif case == 'rotated':
        rows = rows @ [[.6, .8, 0.], [-.8, .6, 0.], [0., 0., 1.]]
    elif case == 'reflected':
        rows[:, 0] *= -1
    elif case == 'perturbed':
        rows[0, 1] = 2.**-50
    elif case == 'large':
        origin = (2.**54,)*3
    points = np.array([[.25, .25, .25], [.5, .75, .5]]) @ rows + origin
    r = pv.compute(points[:1] if case == 'large' else points,
                   domain=pv.PeriodicCell(rows, origin=origin))
    check_reads(r, monkeypatch)


@pytest.fixture
def chart():
    data = planar.compute([[.5, .5]], domain=unit(2))._data

    def make(anchor, **frame):
        row = replace(data, anchors=_ArraySnapshot.capture([anchor]), **frame)
        return LocalCellSequence(row, None, object())[0]
    return make


def test_rounding_boundaries_and_whole_point_availability(chart):
    high = sys.float_info.max
    tiny = math.ulp(0.)
    odd = math.nextafter(1., 2.)
    for a, u, expected in [
        ((-0., -0.), (-0., 0.), (0., 0.)),
        ((1., -tiny), (-1., 2*tiny), (0., tiny)),
        ((1., odd), (2.**-53, 2.**-53), (1., math.nextafter(odd, 2.))),
        ((0., high), (1., 2.**969), (1., high)),
        ((0., high), (1., 2.**970), None),
        ((0., 0.), None, None),
        ((0., 0.), (math.nan, 1.), None),
        ((0., 0.), (1., math.inf), None),
        ((0., 0.), (-math.inf, 1.), None),
    ]:
        c = chart(a)
        assert bits(c.anchor) == bits(tuple(float(Fraction(x)) for x in a))
        assert bits(c._position(u)) == bits(expected)


def test_exact_fallbacks(chart, monkeypatch):
    c = chart((1., 0.), reporting_origin=(-1., 0.))
    assert c._position((2.**-53, 0.)) == (2.**-53, 0.)
    assert c._position((math.inf, 0.)) is None
    c = chart((0., 0.), reporting_origin=(2.**-60, 0.))
    assert c.anchor == c._position((0., 0.)) == (2.**-60, 0.)
    c = chart((1., 0.), reporting_matrix=((1., 2.**-60), (0., 1.)))
    assert c._position((0., 0.)) == (1., 2.**-60)

    c = chart((-1., 0.))
    offset = (Fraction(1, 3), Fraction(-1, 2**1075))
    monkeypatch.setattr(geo, 'cell_centroid', lambda *args: offset)
    monkeypatch.setattr(geo, 'local_centroid', lambda *args: offset)
    assert bits(c._position((0., offset[1]))) == bits((-1., -0.))
    assert bits(c.centroid) == bits((-2/3, -0.))
    assert bits(c.edges[0].centroid) == bits((-2/3, -0.))


def test_random_finite_binary64_sums(chart):
    rng = random.Random(202)

    def component():
        return math.ldexp(rng.uniform(-1., 1.), rng.randint(-1074, 1024))

    for _ in range(512):
        a = component(), component()
        u = component(), component()
        exact_sum = tuple(Fraction(x) + Fraction(y) for x, y in zip(a, u))
        c = chart(a)
        try:
            expected = tuple(map(float, exact_sum))
        except OverflowError:
            expected = None
        actual = bits(c._position(u))
        assert actual == bits(c._frame.position(exact_sum, ()))
        assert actual == bits(expected)
