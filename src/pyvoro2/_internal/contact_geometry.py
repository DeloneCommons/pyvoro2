"""Exact local predicates shared by spatial faces and planar segments.

Binary64 observations are exact operands, not an error model for the native
producer. The only dimension-specific mathematics is projected boundary
validity and the existing vector-area/segment-length measure convention.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import isfinite, isqrt, lcm


def vector(values):
    return tuple(F(x) for x in values)


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def sqrt_upper(x):
    """Section 2.6's deterministic outward dyadic enclosure (80 guard bits)."""
    x = F(x)
    if x == 0:
        return F(0)
    if x < 0:
        raise ValueError('negative square root')
    exponent = (x.numerator.bit_length() - x.denominator.bit_length()) // 2 - 80
    step = F(2)**exponent
    scaled = x / (step * step)
    k = isqrt(scaled.numerator // scaled.denominator)
    if k * k * scaled.denominator < scaled.numerator:
        k += 1
    return k * step


def full_rank(points):
    if not points:
        return False
    dim = len(points[0])
    rows = [list(sub(p, points[0])) for p in points[1:]]
    rank = 0
    for col in range(dim):
        pivot = next((k for k in range(rank, len(rows)) if rows[k][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for k in range(rank + 1, len(rows)):
            if rows[k][col]:
                ratio = rows[k][col] / rows[rank][col]
                rows[k] = [x - ratio * y for x, y in zip(rows[k], rows[rank])]
        rank += 1
    return rank == dim


@dataclass(init=False, slots=True)
class OwnerGeometry:
    vertices: tuple
    integer_vertices: tuple
    scale: int
    tau: F
    valid: bool

    def __init__(self, vertices, contact_tol=None):
        finite = all(isfinite(x) for p in vertices for x in p)
        self.vertices = tuple(vector(p) for p in vertices) if finite else ()
        self.scale, self.integer_vertices = integral_vectors(self.vertices)
        self.valid = finite and full_rank(self.vertices)
        if contact_tol is not None:
            self.tau = F(contact_tol)
        elif self.vertices:
            widths = [max(col) - min(col) for col in zip(*self.vertices)]
            self.tau = F(1e-10) * sqrt_upper(dot(widths, widths))
        else:
            self.tau = F(0)


def area_vector(vertices):
    base = vertices[0]
    vectors = [cross(sub(a, base), sub(b, base))
               for a, b in zip(vertices[1:-1], vertices[2:])]
    return tuple(sum(col, F(0)) / 2 for col in zip(*vectors)) if vectors else (0, 0, 0)


def integral_vectors(points):
    """Clear positive denominators once; retain exact sign/equality predicates."""
    scale = lcm(*(x.denominator for p in points for x in p))
    return scale, tuple(tuple(x.numerator * (scale // x.denominator) for x in p)
                        for p in points)


def projected_valid(vertices, normal):
    """Fixed native order, distinct projection and every-edge support."""
    # Projection needs signs and exact equalities only. Clearing denominators
    # removes Fraction normalization from the quadratic all-edge support loop.
    _, vertices = integral_vectors(vertices)
    _, (normal,) = integral_vectors((normal,))
    dim = len(normal)
    norm2 = dot(normal, normal)
    if norm2 == 0 or len(vertices) < dim:
        return False
    if dim == 2:
        if len(vertices) != 2:
            return False
        edge = sub(vertices[1], vertices[0])
        return dot((edge[1], -edge[0]), normal) > 0
    # 3D native faces are inward: reverse, never orient toward a candidate.
    outward = vertices[::-1]
    base = outward[0]
    twice_area = tuple(sum(col) for col in zip(*(
        cross(sub(a, base), sub(b, base))
        for a, b in zip(outward[1:-1], outward[2:]))))
    if dot(twice_area, normal) <= 0:
        return False
    for k, a in enumerate(outward):
        for b in outward[k + 1:]:
            delta = sub(b, a)
            if dot(delta, delta) * norm2 == dot(delta, normal)**2:
                return False
        edge = sub(outward[(k + 1) % len(outward)], a)
        for b in outward:
            if dot(normal, cross(edge, sub(b, a))) < 0:
                return False
    return True


def plane_valid(owner, boundary, normal, intercept):
    """For residual normal.u-intercept, support, owner side and strict witness."""
    if not owner.valid:
        return False
    if not any(normal):
        return False
    vertices = tuple(vector(p) for p in boundary)
    scale = lcm(owner.scale, *(x.denominator for p in vertices for x in p))
    vertices = tuple(tuple(x.numerator * (scale // x.denominator) for x in p)
                     for p in vertices)
    _, (plane,) = integral_vectors((tuple(normal) + (intercept,),))
    normal, intercept = plane[:-1], plane[-1] * scale
    bound = dot(normal, normal) * scale**2 * owner.tau.numerator**2
    denominator = owner.tau.denominator**2
    if any((dot(normal, p) - intercept)**2 * denominator > bound for p in vertices):
        return False
    witness = False
    factor = scale // owner.scale
    for p in owner.integer_vertices:
        residual = dot(normal, p) * factor - intercept
        if residual > 0 and residual * residual * denominator > bound:
            return False
        witness |= residual < 0
    return witness and projected_valid(vertices, normal)


def directed(owner, boundary, connector, delta):
    """One common directed pair predicate, including off-site power owners."""
    d = vector(connector)
    if not any(d):
        return False
    return plane_valid(owner, boundary, d, (dot(d, d) + delta) / 2)


def observed_measure(vertices):
    """Safely rounded vector-area magnitude or segment length; no tiny cutoff.

    A positive value outside binary64's representable positive range is None.
    Exactly zero remains zero, independently of attribution validity.
    """
    if not vertices or not all(isfinite(x) for p in vertices for x in p):
        return None
    points = tuple(vector(p) for p in vertices)
    if len(points[0]) == 2:
        if len(points) != 2:
            return None
        direction = sub(points[1], points[0])
    else:
        direction = area_vector(points)
    square = dot(direction, direction)
    if not square:
        return 0.0
    # Round sqrt(square) directly at exact binary64 midpoints. The outward
    # enclosure used for tolerances/search boxes must not round measurements:
    # even its 80 guard bits can cross a midpoint (including overflow).
    exponent = square.numerator.bit_length() - square.denominator.bit_length()
    if square < F(2)**exponent:
        exponent -= 1
    step = F(2)**max(exponent // 2 - 52, -1074)
    scaled = square / (step * step)
    k = isqrt(scaled.numerator // scaled.denominator)
    midpoint = (2 * k + 1)**2 * scaled.denominator
    target = 4 * scaled.numerator
    if target > midpoint or (target == midpoint and k % 2):
        k += 1
    try:
        measure = float(k * step)
    except OverflowError:
        return None
    return measure if isfinite(measure) and measure > 0 else None
