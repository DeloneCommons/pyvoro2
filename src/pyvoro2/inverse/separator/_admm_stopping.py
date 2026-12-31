"""Scale-safe primal and dual comparisons for fixed-observation ADMM."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import sys
from typing import TYPE_CHECKING

import numpy as np

from ._numerics import _can_multiply, _can_subtract, _scaled_sum_squares_state

if TYPE_CHECKING:
    from .solver import _AdmmCoordinates


@dataclass(frozen=True, slots=True)
class _Norm:
    """An estimate and its uncancelled scale, both in units of 2**exponent."""

    value: float
    exponent: int
    magnitude: float = 0.


def _norm(values: np.ndarray, factor: float = 1., peak: float = 0.) -> _Norm:
    """Keep rho outside the incidence reduction, even for subnormal rho."""
    scale, squares, n = _scaled_sum_squares_state(values)
    if not math.isfinite(scale):
        raise FloatingPointError('non-finite ADMM stopping operand')
    _, e = math.frexp(max(scale, peak))
    f, p = math.frexp(factor)
    return _Norm(
        math.ldexp(scale, -e) * f * math.sqrt(squares), e + p,
        math.ldexp(peak, -e) * f * math.sqrt(n),
    )


def _compare(
    residual: _Norm, scales: tuple[_Norm, ...], count: int,
    atol: float, rtol: float, *, edges: int = 0,
) -> bool | None:
    """Decide separated bounds. Return None for exact input comparison."""
    a, ae = math.frexp(atol)
    b, be = math.frexp(rtol)
    terms = [residual, _Norm(a * math.sqrt(count), ae)]
    terms.extend(
        _Norm(b * s.value, be + s.exponent, b * s.magnitude) for s in scales
    )
    shift = max(t.exponent for t in terms if t.value or t.magnitude)
    x, absolute, *relative = (math.ldexp(t.value, t.exponent - shift) for t in terms)
    limit = absolute + max(relative)
    magnitude = max(math.ldexp(t.magnitude, t.exponent - shift) for t in terms)

    # The normalized sum of nonnegative squares has at most count additions.
    # Include division, sqrt, scale factors and tolerance addition. Discarded
    # square tails (< 2**-998 each) and underflow after common scaling are
    # smaller than one roundoff at the largest term, even for 2**63 entries.
    # Include the dual incidence error on the scale *before* cancellation.
    # The factor eight covers both sides and rounding of the bounds themselves.
    error = 8 * (count + edges + 8) * sys.float_info.epsilon
    if error >= .125 or abs(x - limit) <= error * max(x, limit, magnitude):
        return None
    return x < limit


def _exact_compare(
    x: Fraction, scale: Fraction, count: int, atol: float, rtol: float,
) -> bool:
    """Compare squared norms without rounding either root or their sum."""
    a = count * Fraction(atol)**2
    b = scale * Fraction(rtol)**2
    gap = x - a - b
    return gap <= 0 or gap*gap <= 4*a*b


def _primal_converged(
    blocks: tuple[slice | np.ndarray, ...],
    predicted: np.ndarray, auxiliary: np.ndarray, residual: np.ndarray,
    tol_abs: float, tol_rel: float,
) -> bool:
    """Check each unit separately, using the full working affine residual."""
    def squared(values: np.ndarray) -> Fraction:
        return sum((Fraction(v)**2 for v in values.tolist()), Fraction(0))

    for block in blocks:
        r, g, y = residual[block], predicted[block], auxiliary[block]
        passed = _compare(_norm(r), (_norm(g), _norm(y)), r.size, tol_abs, tol_rel)
        if passed is None:
            passed = _exact_compare(
                squared(r), max(squared(g), squared(y)), r.size, tol_abs, tol_rel,
            )
        if not passed:
            return False
    return True


def _exact_sites(
    c: _AdmmCoordinates, selected: np.ndarray,
    values: np.ndarray, previous: np.ndarray | None,
) -> dict[int, Fraction]:
    """Recover every incident term at selected sites from its source operands."""
    def operand(value: float) -> Fraction:
        if not math.isfinite(value):
            raise FloatingPointError('non-finite ADMM incidence operand')
        return Fraction(float(value))

    sums = dict.fromkeys(np.flatnonzero(selected).tolist(), Fraction(0))
    rows = np.flatnonzero(selected[c.i] | selected[c.j])
    for k in rows:
        delta = operand(values[k])
        if previous is not None:
            delta -= operand(previous[k])
        term = operand(c.alpha[k]) * delta
        i, j = c.i[k], c.j[k]
        if selected[i]:
            sums[i] += term
        if selected[j]:
            sums[j] -= term
    return sums


def _incidence_norm(
    c: _AdmmCoordinates, n: int, rho: float,
    values: np.ndarray, previous: np.ndarray | None = None,
) -> _Norm | None:
    """Estimate ||rho B diag(alpha) (values - previous)|| after centering."""
    i, j = c.i, c.j
    if previous is None:
        delta = values
        safe = _can_multiply(c.alpha, delta)
    else:
        safe = _can_subtract(values, previous)
        delta = np.zeros_like(values)
        np.subtract(values, previous, out=delta, where=safe)
        safe &= _can_multiply(c.alpha, delta)
    edge = np.zeros_like(values)
    np.multiply(c.alpha, delta, out=edge, where=safe)
    # Even 2**63 terms leave room for both site sums and centering.
    # Omit an unsafe edge only from the estimate and rebuild both endpoints.
    safe &= np.abs(edge) <= 2.**900
    edge[~safe] = 0.
    repair = np.zeros(n, dtype=bool)
    repair[i[~safe]] = repair[j[~safe]] = True

    pos, neg = np.maximum(edge, 0.), np.maximum(-edge, 0.)
    positive = np.bincount(i, pos, n) + np.bincount(j, neg, n)
    negative = np.bincount(j, pos, n) + np.bincount(i, neg, n)
    sites = positive - negative
    # At most m additions per sign, a subtraction and two edge operations.
    # (m+4)*eps times the sum of magnitudes bounds each absolute error.
    # Use sqrt(n) times the largest such sum to bound the norm error.
    # Even total cancellation can be harmless relative to the tolerance.
    magnitude = positive + negative
    if np.any(repair):
        magnitude[repair] = 0.
        for k, total in _exact_sites(c, repair, values, previous).items():
            if abs(total) > 2.**900:
                return None
            sites[k] = float(total)
            if total and abs(sites[k]) < sys.float_info.min:
                return None

    # Exact incidence sums have zero mean. Centering is a contraction on
    # the coordinate errors. Bound the mean's rounding and subtraction in
    # the same norm, avoiding an absolute subnormal error on tiny vectors.
    peak = float(np.max(np.abs(sites)))
    if 0. < peak < 2.**-900:
        return None
    mean = math.fsum(sites.tolist()) / n
    return _norm(sites - mean, rho, float(np.max(magnitude)))


def _dual_norms(
    coordinates: _AdmmCoordinates, n_sites: int, rho: float,
    y: np.ndarray, previous: np.ndarray, u: np.ndarray,
) -> tuple[_Norm | None, _Norm | None]:
    return (
        _incidence_norm(coordinates, n_sites, rho, y, previous),
        _incidence_norm(coordinates, n_sites, rho, u),
    )


def _dual_converged(
    coordinates: _AdmmCoordinates, n_sites: int, rho: float,
    y: np.ndarray, previous: np.ndarray, u: np.ndarray,
    tol_abs: float, tol_rel: float,
) -> bool:
    """Combine all units in site space before testing the two dual norms."""
    s, t = _dual_norms(coordinates, n_sites, rho, y, previous, u)
    if s is not None and t is not None:
        passed = _compare(s, (t,), n_sites, tol_abs, tol_rel, edges=y.size)
        if passed is not None:
            return passed

    # If cancellation or rounding could change the decision, recover both
    # vectors from source operands. Their exact means vanish by incidence.
    all_sites = np.ones(n_sites, dtype=bool)

    def squared(values: np.ndarray, old: np.ndarray | None = None) -> Fraction:
        sites = _exact_sites(coordinates, all_sites, values, old)
        return Fraction(rho)**2 * sum(v*v for v in sites.values())

    return _exact_compare(squared(y, previous), squared(u), n_sites, tol_abs, tol_rel)
