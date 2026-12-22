"""One exact chart for all lifts, single-rounding exports and agreement checks."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import hypot, isfinite
from typing import NamedTuple

from .boundary_properties import outward_normal
from .contact_geometry import (
    area_vector, cross, dot, integral_vectors, rounded_magnitude, sqrt_upper,
    sub, vector,
)


def add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def neg(a):
    return tuple(-x for x in a)


def mean(values):
    """Sum aligned integer numerators, retaining any odd factor in the mean."""
    scale, points = integral_vectors(values)
    return tuple(Fraction(sum(column), len(points)*scale) for column in zip(*points))


def _export(exact):
    try:
        return tuple(map(float, exact))
    except OverflowError:
        return None


def export_measure(content):
    """Distinguish exact collapse from a positive value rounding to zero."""
    if content < 0:
        return None
    if not content:
        return 0.
    try:
        return float(content) or None
    except OverflowError:
        return None


def magnitude(direction):
    return rounded_magnitude(*dot(direction, direction).as_integer_ratio())


def unit_direction(direction):
    """Round each component of v/|v| without exporting v or its length."""
    _, (v,) = integral_vectors((direction,))
    square = dot(v, v)
    if not square:
        return None
    # Each ratio lies in [0, 1]. Underflow of one component is harmless.
    return tuple((-1 if x < 0 else 1)*(rounded_magnitude(x*x, square) or 0.)
                 for x in v)


def _product(row, matrix):
    return tuple(dot(row, col) for col in zip(*matrix))


@dataclass(frozen=True, slots=True)
class Frame:
    lattice: tuple
    matrix: tuple
    origin: tuple
    anchors: tuple

    @classmethod
    def from_evidence(cls, ev):
        ref = ev.reference
        return cls(tuple(map(vector, ref.lattice)),
                   tuple(map(vector, ev.reporting_matrix)),
                   vector(ev.reporting_origin), tuple(map(vector, ref.anchors)))

    def lift(self, native, shift):
        if not any(shift):
            return native
        return add(native, _product(shift, self.lattice))

    def reported(self, native):
        return add(self.origin, _product(native, self.matrix))

    def position(self, native, shift):
        return _export(self.reported(self.lift(native, shift)))

    def vector(self, difference):
        return _export(_product(difference, self.matrix))

    def length(self, difference):
        return magnitude(_product(difference, self.matrix))

    def right_normal(self, difference):
        x, y = _product(difference, self.matrix)
        return unit_direction((y, -x))

    def relative(self, points, base):
        """Exact Cartesian differences, omitting the common image and origin."""
        offsets = tuple(sub(p, base) for p in points)
        # A nonzero reporting origin still cancels when the linear map is I.
        if all(x == (i == j) for i, row in enumerate(self.matrix)
               for j, x in enumerate(row)):
            return offsets
        return tuple(_product(p, self.matrix) for p in offsets)

    def offset_position(self, base, shift, offset):
        if offset is None:
            return None
        return _export(add(self.reported(self.lift(base, shift)), offset))


def _fan(ring):
    """Put vertices and their exact mean on one integer scale."""
    scale, points = integral_vectors(ring)
    m = len(points)
    hub = tuple(map(sum, zip(*points)))
    return m*scale, hub, tuple(tuple(m*x for x in p) for p in points)


def projected_centroid(ring):
    """Signed centroid on the plane through the mean perpendicular to vector area."""
    scale, hub, points = _fan(ring)
    offsets = tuple(sub(x, hub) for x in points)
    pairs = tuple(zip(offsets, offsets[1:] + offsets[:1]))
    # Doubled areas in integer units. The common factor cancels in the weights.
    wedges = tuple(cross(a, b) for a, b in pairs)
    area = tuple(map(sum, zip(*wedges)))
    square = dot(area, area)
    if not square:
        return None
    moment = (0, 0, 0)
    for (a, b), wedge in zip(pairs, wedges):
        weight = dot(wedge, area)
        moment = add(moment, (weight*x for x in add(a, b)))
    # Project the accumulated offset only. The shared edges stay unchanged.
    along = Fraction(dot(moment, area), square)
    return tuple(Fraction(h, scale) + (x-n*along)/(3*square*scale)
                 for h, x, n in zip(hub, moment, area))


def polygon_moments(ring, *, first):
    """Signed area and optional centroid of an oriented planar walk."""
    scale, points = integral_vectors(ring)
    total = 0
    moment = (0, 0)
    for a, b in zip(points, points[1:] + points[:1]):
        weight = a[0]*b[1] - a[1]*b[0]
        total += weight
        if first:
            moment = add(moment, (weight*x for x in add(a, b)))
    center = None
    if first and total > 0:
        center = tuple(Fraction(x, 3*total*scale) for x in moment)
    return Fraction(total, 2*scale**2), center


def shell_moments(faces, *, first):
    """Signed volume and optional centroid relative to a common reference.

    Use the unprojected mean fan for both moments. Accumulate in integers
    within each ring, restoring units once per face as scales can differ.
    """
    total = Fraction()
    moment = (0, 0, 0)
    for sign, ring in faces:
        scale, hub, points = _fan(ring)
        subtotal = 0
        local = (0, 0, 0)
        for a, b in zip(points, points[1:] + points[:1]):
            weight = sign*dot(hub, cross(a, b))
            subtotal += weight
            if first:
                local = add(local, (weight*x for x in add(hub, add(a, b))))
        total += Fraction(subtotal, scale**3)
        if first:
            moment = add(moment, (Fraction(x, scale**4) for x in local))
    center = None
    if first and total > 0:
        center = tuple(x/(4*total) for x in moment)
    return total/6, center


class MetricWitness(NamedTuple):
    """First maximizing occurrence and, for reported errors, its audited lift."""
    vertex_id: int
    key: tuple
    shift: tuple | None


@dataclass(frozen=True, slots=True)
class MetricCheck:
    """An unavailable occurrence contributes to neither checks nor extrema."""
    n_checked: int
    n_failed: int
    n_unavailable: int
    max_squared: Fraction | None
    worst: MetricWitness | None

    @property
    def max_distance_upper(self):
        return None if self.max_squared is None else sqrt_upper(self.max_squared)

    @property
    def ok(self):
        return not (self.n_failed or self.n_unavailable)


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """Fixed native and reporting checks, independent of the requested image."""
    native: MetricCheck
    reported: MetricCheck

    @property
    def ok(self):
        return self.native.ok and self.reported.ok


class _Accumulator:
    def __init__(self, owner_index):
        self.owner_index = owner_index
        self.checked = self.failed = self.unavailable = 0
        self.maximum = self.worst = None

    def _order(self, witness):
        site, slot = witness.key
        return witness.vertex_id, self.owner_index[site], slot, witness.shift

    def observe(self, squared, budget, witness):
        if squared is None:
            self.unavailable += 1
            return
        self.checked += 1
        self.failed += squared > budget
        if (self.maximum is None or squared > self.maximum
                or (squared == self.maximum
                    and self._order(witness) < self._order(self.worst))):
            self.maximum, self.worst = squared, witness

    def finish(self):
        return MetricCheck(self.checked, self.failed, self.unavailable,
                           self.maximum, self.worst)


def residuals(frame, potential, center, aligned):
    """Compare actual exports against unrounded observations at both fixed lifts."""
    delta = sub(center, aligned)
    native = dot(delta, delta)
    maximum = worst = None
    for shift in sorted({(0,)*len(potential), potential}):
        reported = frame.position(center, shift)
        if reported is None:
            return native, None, None
        original = frame.reported(frame.lift(aligned, shift))
        error = sub(vector(reported), original)
        squared = dot(error, error)
        if maximum is None or squared > maximum:
            maximum, worst = squared, shift
    return native, maximum, worst


def audit(frame, owner_index, members):
    native, reported = _Accumulator(owner_index), _Accumulator(owner_index)
    for i, key, potential, center, aligned, tau in members:
        n, r, shift = residuals(frame, potential, center, aligned)
        budget = tau*tau
        native.observe(n, budget, MetricWitness(i, key, None))
        reported.observe(r, budget, MetricWitness(i, key, shift))
    return MetricSummary(native.finish(), reported.finish())


def aligned_vertex(frame, evidence, index, key, potential):
    site, slot = key
    i = index[site]
    local = evidence.generators[i].local_vertices[slot]
    return frame.lift(add(frame.anchors[i], vector(local)), neg(potential))


def local_centroid(vertices):
    """Segment midpoint or unsigned native-root fan in the owner chart."""
    if len(vertices[0]) == 2:
        return mean(vertices)
    scale, points = integral_vectors(vertices)
    root = points[0]
    triangles = []
    for a, b in zip(points[1:], points[2:]):
        normal = cross(sub(a, root), sub(b, root))
        square = dot(normal, normal)
        if square:
            triangles.append((square, add(root, add(a, b))))
    if not triangles:
        return None
    # Keep the largest cross magnitude in [1,2). All triangles use the
    # same binary scale. A positive contribution must survive conversion.
    largest = max(square for square, _ in triangles)
    denominator = 1 << (2*((largest.bit_length()-1)//2))
    total = Fraction()
    moment = (0, 0, 0)
    for square, coords in triangles:
        weight = rounded_magnitude(square, denominator)
        if weight is None:
            return None
        w = Fraction(weight)
        total += w
        moment = add(moment, (w*x for x in coords))
    return tuple(x/(3*total*scale) for x in moment)


def cell_centroid(generator, d):
    """Signed simplex moment. The generator need not be inside the cell."""
    scale, points = integral_vectors(generator.local_vertices)
    moment = (0,)*d
    total = 0
    for boundary in generator.boundaries:
        ring = tuple(points[i] for i in boundary.vertices)
        if d == 2:
            a, b = ring
            weight = a[0]*b[1] - a[1]*b[0]
            total += weight
            moment = add(moment, (weight*x for x in add(a, b)))
        else:
            root = ring[0]
            for a, b in zip(ring[1:], ring[2:]):
                # Reverse each inward triangle around its native fan root.
                weight = dot(root, cross(b, a))
                total += weight
                moment = add(moment, (weight*x for x in add(root, add(a, b))))
    if total <= 0:
        return None
    return tuple(Fraction(x, (d+1)*scale*total) for x in moment)


def reported_normal(frame, first, second=None):
    """Transform directed or orientation-aligned unit normals as polar vectors."""
    n = outward_normal(first)
    if n is None:
        return None
    direction = vector(n)
    if second is not None:
        a, b = (area_vector(tuple(map(vector, side))) for side in (first, second))
        if dot(a, b) >= 0:
            return None
        other = outward_normal(second)
        if other is None:
            return None
        direction = sub(direction, vector(other))
    result = _product(direction, frame.matrix)
    scale = max(map(abs, result))
    if not scale:
        return None
    unit = tuple(float(x/scale) for x in result)
    length = hypot(*unit)
    if not length or not isfinite(length):
        return None
    return tuple(x/length for x in unit)


def face_area(sides):
    values = tuple(o.measure for o in sides)
    if None in values:
        return None
    return float(sum(map(Fraction, values))/len(values))


def face_centroid(frame, sides):
    points = tuple(o._native_centroid() for o in sides)
    if None in points:
        return None
    return _export(frame.reported(mean(points)))
