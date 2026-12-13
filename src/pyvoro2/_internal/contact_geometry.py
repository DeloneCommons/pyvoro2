"""Exact local predicates shared by spatial faces and planar segments.

Binary64 observations are exact operands, not an error model for the native
producer. The only dimension-specific mathematics is projected boundary
validity and the existing vector-area/segment-length measure convention.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd, isfinite, isqrt, lcm, ldexp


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
    """An incremental affine basis, with no division or rational elimination."""
    if not points:
        return False
    base = points[0]
    first = normal = None
    for p in points[1:]:
        delta = sub(p, base)
        if first is None:
            if any(delta):
                first = delta
        elif len(base) == 2:
            if first[0] * delta[1] != first[1] * delta[0]:
                return True
        elif normal is None:
            candidate = cross(first, delta)
            if any(candidate):
                normal = candidate
        elif dot(normal, delta):
            return True
    return False


@dataclass(init=False, slots=True)
class OwnerGeometry:
    integer_vertices: tuple
    scale: int
    tau: F
    valid: bool
    _exact_vertices: tuple | None

    def __init__(self, vertices, contact_tol=None):
        finite = all(isfinite(x) for p in vertices for x in p)
        self.scale, self.integer_vertices = integral_vectors(vertices if finite else ())
        self.valid = finite and full_rank(self.integer_vertices)
        self._exact_vertices = None
        if contact_tol is not None:
            self.tau = F(contact_tol)
        elif self.integer_vertices:
            widths = [max(col) - min(col) for col in zip(*self.integer_vertices)]
            self.tau = F(1e-10) * sqrt_upper(F(dot(widths, widths), self.scale**2))
        else:
            self.tau = F(0)

    @property
    def exact_vertices(self):
        # Only the one-sided search needs rational points. Most periodic rows
        # finish using integer directed predicates and reciprocal extents.
        if self._exact_vertices is None:
            self._exact_vertices = tuple(tuple(F(x, self.scale) for x in p)
                                         for p in self.integer_vertices)
        return self._exact_vertices


@dataclass(slots=True)
class PreparedBoundary:
    """An operation-local indexed view, never attached to a public result.

    Directed predicates use the owner's existing scale. Reciprocal extents and
    boundary-only integers are lazy: finite identity needs neither. Clearing
    common factors for whole matching avoids carrying an unrelated owner's
    tiny coordinate through every squared distance. GCD/LCM work for arbitrary
    rational operands, not only the dyadic native observations.
    """

    owner: OwnerGeometry
    indices: tuple
    integer_vertices: tuple
    _extents: tuple | None = None
    _aligned: tuple | None = None

    @classmethod
    def from_owner(cls, owner, indices):
        return cls(owner, indices, tuple(owner.integer_vertices[k] for k in indices))

    @property
    def exact_vertices(self):
        pool = self.owner.exact_vertices
        return tuple(pool[k] for k in self.indices)

    @property
    def extents(self):
        if self._extents is None:
            self._extents = tuple((F(min(col), self.owner.scale),
                                   F(max(col), self.owner.scale))
                                  for col in zip(*self.integer_vertices))
        return self._extents

    @property
    def aligned(self):
        if self._aligned is None:
            scale, points = self.owner.scale, self.integer_vertices
            common = gcd(scale, *(x for p in points for x in p))
            if common != 1:
                scale //= common
                points = tuple(tuple(x // common for x in p) for p in points)
            self._aligned = scale, points
        return self._aligned


def area_vector(vertices):
    base = vertices[0]
    vectors = [cross(sub(a, base), sub(b, base))
               for a, b in zip(vertices[1:-1], vertices[2:])]
    return tuple(sum(col, F(0)) / 2 for col in zip(*vectors)) if vectors else (0, 0, 0)


def integral_vectors(points, min_scale=1):
    """Align exact operands without constructing a Fraction for each binary64.

    Captured operands are dyadic; derived rational inputs need not be. LCM
    also preserves those denominators and any already prepared owner scale.
    """
    ratios = tuple(tuple(x.as_integer_ratio() for x in p) for p in points)
    scale = lcm(min_scale, *(d for p in ratios for _, d in p))
    return scale, tuple(tuple(n * (scale // d) for n, d in p) for p in ratios)


def projected_valid(vertices, normal):
    """Fixed native order, distinct projection and every-edge support."""
    # plane_valid has already aligned these operands to integers.
    dim = len(normal)
    if not any(normal) or len(vertices) < dim:
        return False
    if dim == 2:
        if len(vertices) != 2:
            return False
        edge = sub(vertices[1], vertices[0])
        return dot((edge[1], -edge[0]), normal) > 0
    # 3D native faces are inward: reverse, never orient toward a candidate.
    a, b, c = normal
    if a or b:
        # u=(b,-a,0), v=normal x u; u x v=(a*a+b*b)*normal.
        # This exact chart preserves projected equality and orientation signs.
        ab = a*a + b*b
        projected = [(b*x - a*y, c*(a*x + b*y) - ab*z)
                     for x, y, z in reversed(vertices)]
    else:
        projected = [(x, c*y) for x, y, z in reversed(vertices)]
    if len(set(projected)) != len(projected):
        return False
    edges = list(zip(projected, projected[1:] + projected[:1]))
    if sum(x*v - y*u for (x, y), (u, v) in edges) <= 0:
        return False
    for (x, y), (u, v) in edges:
        dx, dy = u-x, v-y
        if any(dx*(q-y) < dy*(p-x) for p, q in projected):
            return False
    return True


def plane_valid(owner, boundary, normal, intercept):
    """For residual normal.u-intercept, support, owner side and strict witness."""
    if not owner.valid:
        return False
    if not any(normal):
        return False
    if isinstance(boundary, PreparedBoundary):
        scale = lcm(owner.scale, boundary.owner.scale)
        factor = scale // boundary.owner.scale
        vertices = boundary.integer_vertices
        if factor != 1:
            vertices = tuple(tuple(x * factor for x in p) for p in vertices)
    else:
        scale, vertices = integral_vectors(boundary, owner.scale)
    _, (plane,) = integral_vectors((tuple(normal) + (intercept,),))
    normal, intercept = plane[:-1], plane[-1] * scale
    # Residual squares are integers: comparison with a rational bound is
    # exactly comparison with its floor, including equality at the boundary.
    bound = (dot(normal, normal) * (scale * owner.tau.numerator)**2
             // owner.tau.denominator**2)
    if any((dot(normal, p) - intercept)**2 > bound for p in vertices):
        return False
    witness = False
    factor = scale // owner.scale
    for p in owner.integer_vertices:
        residual = dot(normal, p) * factor - intercept
        if residual > 0 and residual * residual > bound:
            return False
        witness |= residual < 0
    return witness and projected_valid(vertices, normal)


def directed(owner, boundary, connector, delta):
    """One common directed pair predicate, including off-site power owners."""
    d = vector(connector)
    if not any(d):
        return False
    return plane_valid(owner, boundary, d, (dot(d, d) + delta) / 2)


def observed_measure_squared(vertices):
    """Exact numerator/denominator for degeneracy, without scalar rounding."""
    if not vertices or not all(isfinite(x) for p in vertices for x in p):
        return None
    scale, points = integral_vectors(vertices)
    if len(points[0]) == 2:
        if len(points) != 2:
            return None
        direction = sub(points[1], points[0])
    else:
        base = points[0]
        offsets = [sub(p, base) for p in points[1:]]
        components = [cross(a, b) for a, b in zip(offsets, offsets[1:])]
        direction = tuple(map(sum, zip(*components)))
        scale = 2 * scale**2
    numerator = dot(direction, direction)
    return numerator, scale**2


def observed_measure(vertices):
    """Correctly rounded local magnitude; positive out-of-range is unavailable."""
    squared = observed_measure_squared(vertices)
    if squared is None:
        return None
    return rounded_magnitude(*squared)


def rounded_magnitude(numerator, denominator):
    """Round a nonnegative rational square root directly to binary64."""
    if not numerator:
        return 0.0
    # Round sqrt(square) directly at exact binary64 midpoints. The outward
    # enclosure used for tolerances/search boxes must not round measurements:
    # even its 80 guard bits can cross a midpoint (including overflow).
    exponent = numerator.bit_length() - denominator.bit_length()
    if (numerator < (denominator << exponent) if exponent >= 0 else
            (numerator << -exponent) < denominator):
        exponent -= 1
    step_exponent = max(exponent // 2 - 52, -1074)
    if step_exponent >= 0:
        denominator <<= 2 * step_exponent
    else:
        numerator <<= -2 * step_exponent
    k = isqrt(numerator // denominator)
    midpoint = (2 * k + 1)**2 * denominator
    target = 4 * numerator
    if target > midpoint or (target == midpoint and k % 2):
        k += 1
    try:
        # k has at most 53 bits (54 only for the exact carry 2**53).
        # The integer is exactly representable and the selected spacing is
        # never smaller than a subnormal ULP, so ldexp adds no rounding.
        measure = ldexp(float(k), step_exponent)
    except OverflowError:
        return None
    return measure if isfinite(measure) and measure > 0 else None
