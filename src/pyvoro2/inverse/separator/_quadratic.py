"""Certified least-squares kernels for separator quadratics.

The public separator objective is expressed in source units as

``0.5 * confidence * residual**2``

plus optional L2 regularization.  The authoritative path solves the equivalent
augmented least-squares problem directly.  A guarded normal-equation fast path
is allowed only for conservatively conditioned systems, and every candidate is
still checked against the source objective.  Failure to certify a binary64
result is a numerical failure rather than an ``optimal`` solution.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
import heapq
import math
from typing import Iterator, Literal, Sequence

import numpy as np

from ..._internal.validation import require_unmasked
from ._numerics import (
    _ldexp,
    _finite_product_exponents,
    _power_scaled_product,
    _stable_product,
    _stable_ratio_difference,
    _stable_ratio_product_scalar,
    _stable_scaled_difference,
    _stable_sum,
    _stable_sum_scalar,
    _stable_sum_products_sign,
    _stable_sum_squares,
    _two_product_error,
    _two_sum,
)
from ._objective import _l2_value, _mismatch_values_from_affine
from .model import SquaredLoss, _site_strengths


_FLOAT_EPS = np.finfo(np.float64).eps
_TINY_EXACT_ORACLE_MAX_SITES = 16
_TINY_EXACT_ORACLE_MAX_ROWS = 256
_EXACT_GRADIENT_MAX_SITES = 8192
_EXACT_GRADIENT_MAX_ROWS = 65536
_ZERO_CANDIDATE_MAX_SITES = 256
_ZERO_CANDIDATE_MAX_ROWS = 4096
_ENERGY_BLOCK_SIZE = 1024
_UNIT_ROUNDOFF = Fraction(1, 2**53)
_DENSE_REFINEMENT_CONDITION = 1.0 / math.sqrt(_FLOAT_EPS)
_DENSE_REFINEMENT_STEPS = 3
# Forming normal equations is a performance optimization only for systems
# whose conservative augmented-design condition bound remains modest.  Every
# candidate is certified against the source objective and falls back to the
# unsquared augmented system on any failure.
_NORMAL_FAST_CONDITION_LIMIT = 0.5 / math.sqrt(_FLOAT_EPS)


class QuadraticNumericalError(RuntimeError):
    """Raised when a quadratic component cannot be certified in binary64."""


def _require_scipy_sparse() -> None:
    """Validate the optional dependency for an explicitly sparse solve."""

    try:
        import scipy.sparse  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised by API tests
        raise ImportError(
            "linear_backend='sparse' requires SciPy; install "
            'pyvoro2[sparse] or scipy'
        ) from exc


def _fraction(value: float) -> Fraction:
    return Fraction(*float(value).as_integer_ratio())


def _positive_sum_upper(terms: np.ndarray) -> float:
    """Bound a binary64 reduction of nonnegative terms in any order."""

    if terms.size > 2**52:
        return math.inf
    # (1-u)^m >= 1-m*u, and this denominator is exactly representable.
    denominator = 1.0 - terms.size * 2.0**-53
    return math.nextafter(float(np.sum(terms)) / denominator, math.inf)


def _fraction_frexp_exponent(value: Fraction) -> int:
    """Return the exponent used by ``frexp`` for a nonzero rational value."""

    numerator = abs(value.numerator)
    denominator = value.denominator
    floor_log2 = numerator.bit_length() - denominator.bit_length()
    if floor_log2 >= 0:
        if numerator < (denominator << floor_log2):
            floor_log2 -= 1
    elif (numerator << -floor_log2) < denominator:
        floor_log2 -= 1
    return floor_log2 + 1


def _component_mean(values: np.ndarray) -> float:
    """Return a stable finite component mean."""

    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return 0.0
    maximum = float(np.max(np.abs(array)))
    if maximum == 0.0:
        return 0.0
    # The quotient can round up. At equality even fsum can overflow
    # (for example, three copies of the rounded binary64 maximum / 3).
    if maximum < np.finfo(np.float64).max / int(array.size):
        return float(math.fsum(array.tolist()) / int(array.size))
    exact = sum((_fraction(value) for value in array), Fraction(0))
    try:
        return float(exact / int(array.size))
    except OverflowError as exc:  # pragma: no cover - guarded by finite inputs
        raise QuadraticNumericalError(
            'component mean is outside the binary64 output range'
        ) from exc


def _gauge_mean(values: np.ndarray) -> float:
    """Keep the ordinary NumPy gauge rounding, even under cancellation."""

    # A finite component can overflow the reduction, including with opposite
    # signs in different partial sums. Only retry a failed reduction.
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        mean = float(np.mean(values))
    if math.isfinite(mean):
        return mean
    if not np.all(np.isfinite(values)):
        raise QuadraticNumericalError('non-finite weights in component gauge')
    return _component_mean(values)


@dataclass(frozen=True, slots=True)
class _QuadraticSource:
    """Active loss rows and the independent site axis before any scaling."""

    n_sites: int
    I: np.ndarray
    J: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    target: np.ndarray
    strength: np.ndarray
    reference: np.ndarray
    lambda_regularize: float | np.ndarray
    enabled: np.ndarray

    @property
    def site_strengths(self) -> np.ndarray:
        return np.broadcast_to(self.lambda_regularize, (self.n_sites,))

    @property
    def relative_limit(self) -> Fraction:
        dimension = self.n_sites if self.enabled.size else self.n_sites - 1
        return Fraction(max(1, dimension), 2**43)


def _rooted_tree(size, root, edges, anchors):
    """Yield a maximum spanning tree in child-before-parent order (Prim)."""
    adjacency = [[] for _ in range(size)]
    # Break ties in input order, as in the scalar stable Kruskal ordering.
    for index, (i, j, weight) in enumerate(edges):
        adjacency[i].append((-weight, index, i, j))
        adjacency[j].append((-weight, index, j, i))
    # Every ground edge is incident on the initial root.
    for i, weight in anchors:
        adjacency[root].append((-weight, -1, root, i))
    seen = {root}
    frontier = adjacency[root]
    heapq.heapify(frontier)
    order = []
    while frontier and len(seen) < size:
        negative, _, parent, site = heapq.heappop(frontier)
        if site in seen:
            continue
        seen.add(site)
        order.append((site, parent, -negative))
        for edge in adjacency[site]:
            if edge[3] not in seen:
                heapq.heappush(frontier, edge)
    if len(seen) != size:
        raise QuadraticNumericalError('quadratic spanning-tree bound is disconnected')
    return reversed(order)


def _dyadic_bits(*arrays: np.ndarray) -> int:
    """Smallest k such that 2**k clears all binary denominators."""
    return max(
        float(x).as_integer_ratio()[1].bit_length() for a in arrays for x in a
    ) - 1


def _integer(value: float, bits: int) -> int:
    numerator, denominator = float(value).as_integer_ratio()
    return numerator << (bits + 1 - denominator.bit_length())


def _round_translated_weights(
    u: list[int], scale: int, total: int, numerator: int,
) -> np.ndarray:
    """Round (total * u + numerator) / total on a grid of spacing 2**-scale."""
    denominator = total << scale
    try:
        return np.array([(total * x + numerator) / denominator for x in u])
    except OverflowError as exc:
        raise QuadraticNumericalError('anchored weight exceeds binary64 range') from exc


def _recover_uniform_offset(
    unknown: np.ndarray, reference: np.ndarray, exponent: int,
) -> np.ndarray:
    """Remove fitted mean bias before rounding a direct or ADMM weight vector."""
    # Uniform positive strengths cancel. Extract all 53-bit significands
    # together, then reverse scaling and accumulate in unbounded integers.
    mantissa, power = np.frexp(unknown)
    ref_mantissa, ref_power = np.frexp(reference)
    power += exponent
    scale = max(0, 53 - min(int(power.min()), int(ref_power.min())))

    def integers(parts, powers):
        significands = (parts * 2.**53).astype(np.int64)
        shifts = powers + (scale - 53)
        return (x << k for x, k in zip(significands.tolist(), shifts.tolist()))

    u = list(integers(mantissa, power))
    numerator = sum(integers(ref_mantissa, ref_power)) - sum(u)
    return _round_translated_weights(u, scale, len(u), numerator)


def _recover_offset(
    contrasts: np.ndarray, strengths: np.ndarray, reference: np.ndarray,
    *, exponent: int = 0,
) -> np.ndarray:
    """Round the final coordinates once, even if the common shift overflows."""
    sites = np.flatnonzero(strengths)
    if not sites.size:
        raise QuadraticNumericalError('weighted offset requires an anchor')
    # The single nonzero coefficient cancels exactly, even when subnormal.
    factors = strengths[sites] if sites.size > 1 else np.ones(1)
    bits = _dyadic_bits(contrasts, factors, reference[sites])
    # Include the exact power-of-two reversal, without forming large contrasts.
    scale = bits + max(0, -exponent)
    u = [_integer(x, scale + exponent) for x in contrasts]
    total = numerator = 0
    for i, factor in zip(sites, factors):
        strength = _integer(factor, bits)
        total += strength
        numerator += strength * (_integer(reference[i], scale) - u[i])
    weights = _round_translated_weights(u, scale, total, numerator)
    if sites.size == 1:
        weights[sites] = reference[sites]
    return weights


def _tree_gap_certified(source: _QuadraticSource, weights: np.ndarray) -> bool:
    """Bound the full continuous gap on the exact grounded source graph."""
    sites = source.enabled
    strengths = source.site_strengths
    size, root = source.n_sites + 1, source.n_sites
    if sites.size == 1 and weights[sites[0]] == source.reference[sites[0]]:
        # The sole ground edge carries exactly zero total gradient. Contract
        # it before choosing the denominator, retaining the anchored limit.
        size, root = source.n_sites, int(sites[0])
        sites = sites[:0]
    bits = _dyadic_bits(
        weights, source.alpha, source.beta, source.target, source.strength,
        strengths[sites], source.reference[sites],
    )
    # Q = 2**bits. Accumulate 2F Q**5, g Q**4 and edge curvatures Q**3.
    w = [_integer(x, bits) for x in weights]
    gradient = [0] * size
    energy = 0
    edges = {}
    for i, j, a, b, y, c in zip(
        source.I.tolist(), source.J.tolist(), source.alpha, source.beta,
        source.target, source.strength,
    ):
        slope = _integer(a, bits)
        confidence = _integer(c, bits)
        residual = ((_integer(b, bits) - _integer(y, bits)) << bits) + (
            slope * (w[i] - w[j])
        )
        energy += confidence * residual**2
        value = confidence * slope * residual
        gradient[i] += value
        gradient[j] -= value
        pair = (i, j) if i < j else (j, i)
        edges[pair] = edges.get(pair, 0) + confidence * slope**2

    anchors = []
    for i in sites.tolist():
        curvature = _integer(strengths[i], bits) << (2 * bits)
        displacement = w[i] - _integer(source.reference[i], bits)
        energy += curvature * displacement**2
        gradient[i] += curvature * displacement
        anchors.append((i, curvature))

    # Zero energy here proves every enabled square vanished exactly.
    if not any(gradient):
        return True
    tree = _rooted_tree(
        size, root,
        ((i, j, h) for (i, j), h in edges.items()), anchors,
    )
    guard = 96
    bound = 0
    for site, parent, curvature in tree:
        # Round each nonnegative term upward on a common integer grid.
        bound += ((gradient[site]**2 << guard) + curvature - 1) // curvature
        gradient[parent] += gradient[site]
    return (bound << 43) <= (source.n_sites * energy << guard)


def _zero_forest(source: _QuadraticSource) -> Iterator[tuple[int, int, int]]:
    """Yield (known site, new site, source row) in propagation order."""
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(source.n_sites)]
    for row, (i, j) in enumerate(zip(source.I.tolist(), source.J.tolist())):
        adjacency[i].append((j, row))
        adjacency[j].append((i, row))

    # Reserve every anchor before traversing any edge. Only an unseeded
    # component needs a free root, at its first site as before.
    anchored = source.site_strengths > 0
    seen = np.zeros(source.n_sites, dtype=bool)
    for root in source.enabled.tolist() + list(range(source.n_sites)):
        if seen[root]:
            continue
        seen[root] = True
        stack = [root]
        while stack:
            site = stack.pop()
            for neighbor, row in adjacency[site]:
                if seen[neighbor] or anchored[neighbor]:
                    continue
                seen[neighbor] = True
                stack.append(neighbor)
                yield site, neighbor, row


def _propagate_zero(
    source: _QuadraticSource, *, exact: bool,
) -> np.ndarray | None:
    """Extend anchor values or a free gauge within the graph search budget."""
    if (
        source.n_sites > _ZERO_CANDIDATE_MAX_SITES
        or source.I.size > _ZERO_CANDIDATE_MAX_ROWS
    ):
        return None

    differences = None
    if not exact:
        differences = _stable_ratio_difference(source.target, source.beta, source.alpha)
        if not np.all(np.isfinite(differences)):
            return None

    candidate = np.zeros(source.n_sites)
    candidate[source.enabled] = source.reference[source.enabled]
    for site, neighbor, row in _zero_forest(source):
        value = float(candidate[site])
        sign = 1 if neighbor == source.I[row] else -1
        if differences is None:
            # The difference (target - beta) / alpha need not fit binary64.
            # Round-trip only the complete new coordinate.
            delta = _fraction(source.target[row]) - _fraction(source.beta[row])
            endpoint = _fraction(value) + sign * delta / _fraction(source.alpha[row])
            try:
                proposed = float(endpoint)
            except OverflowError:
                return None
            if not math.isfinite(proposed) or _fraction(proposed) != endpoint:
                return None
        else:
            proposed = _stable_sum_scalar(value, sign * float(differences[row]))
            if not math.isfinite(proposed):
                return None
        candidate[neighbor] = proposed

    if not exact:
        # A rounded residual can miss an exact zero. Use this prefilter
        # only to skip the cheap floating trial on ordinary nonzero inputs.
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            residual = (
                source.beta + source.alpha * (candidate[source.I] - candidate[source.J])
                - source.target
            )
        if np.any(residual != 0.0):
            return None
    return candidate


def _zero_objective_candidate(
    source: _QuadraticSource, *, recover: bool = False,
) -> np.ndarray | None:
    """Prove zero at the reference or try a bounded graph search."""
    if source.enabled.size == source.n_sites:
        # A zero must equal the reference. Reject it early only when
        # an outward-rounded residual interval excludes zero.
        candidate = source.reference
        for start in range(0, source.I.size, _ENERGY_BLOCK_SIZE):
            rows = slice(start, start + _ENERGY_BLOCK_SIZE)
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                lo, hi = _residual_bounds(
                    source.beta[rows], source.alpha[rows],
                    candidate[source.I[rows]], candidate[source.J[rows]],
                    source.target[rows],
                )
            if np.any((lo > 0) | (hi < 0)):
                return None
    else:
        candidate = _propagate_zero(source, exact=recover)
        if candidate is None:
            return None

    # Include every anchor and row, even across trees and on parallel edges.
    return candidate.copy() if _is_exact_zero_objective(source, candidate) else None


def _is_exact_zero_objective(
    prepared: _QuadraticSource,
    weights: np.ndarray,
) -> bool:
    """Prove that every active source-objective term is exactly zero."""

    candidate = np.asarray(weights, dtype=np.float64)
    if not np.array_equal(
        candidate[prepared.enabled],
        prepared.reference[prepared.enabled],
    ):
        return False
    if prepared.I.size == 0:
        return True

    # The shared sign helper rejects ordinary nonzero rows vectorially and
    # invokes exact finite-input arithmetic only for doubtful cancellations.
    signs = _stable_sum_products_sign(
        (
            (prepared.beta,),
            (prepared.alpha, candidate[prepared.I]),
            (-1.0, prepared.alpha, candidate[prepared.J]),
            (-1.0, prepared.target),
        )
    )
    return bool(np.all(signs == 0))


def _exact_scaled_exponent(
    factors: Sequence[float],
    *,
    difference: tuple[float, float] | None = None,
) -> int | None:
    value = Fraction(1)
    for factor in factors:
        value *= _fraction(factor)
    if difference is not None:
        value *= _fraction(difference[0]) - _fraction(difference[1])
    if value == 0:
        return None
    return _fraction_frexp_exponent(value)


def _scaled_difference_exponents(
    left: np.ndarray,
    right: np.ndarray | float,
    scale: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nonzero masks and safe upper exponents for scaled differences.

    For finite binary64 operands, ``two_sum(left, -right)`` supplies a rounded
    high part and its exact low correction.  A nonzero finite difference has a
    nonzero high part, whose exponent is a safe upper exponent for the exact
    difference.  Only subtraction-overflow rows require rational fallback.
    """

    left_array, right_array, scale_array = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
        np.asarray(scale, dtype=np.float64),
    )
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        difference_high, difference_low = _two_sum(
            left_array,
            -right_array,
        )
    valid, exponent = _finite_product_exponents(
        scale_array,
        difference_high,
    )
    finite_inputs = (
        np.isfinite(left_array)
        & np.isfinite(right_array)
        & np.isfinite(scale_array)
    )
    exceptional = (
        finite_inputs
        & (scale_array != 0.0)
        & (left_array != right_array)
        & (
            ~np.isfinite(difference_high)
            | ~np.isfinite(difference_low)
            | ~valid
        )
    )
    for flat_index in np.flatnonzero(exceptional):
        exact = _exact_scaled_exponent(
            (float(scale_array.flat[flat_index]),),
            difference=(
                float(left_array.flat[flat_index]),
                float(right_array.flat[flat_index]),
            ),
        )
        if exact is not None:
            valid.flat[flat_index] = True
            exponent.flat[flat_index] = exact
    return valid, exponent


def _power_scaled_product_parts(
    power: int,
    left: np.ndarray,
    right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a compensated expansion of ``2**power * left * right``.

    Ordinary normal products use Dekker's error-free product on normalized
    mantissas.  Rational fallback is restricted to finite rows whose product
    lands outside that normal range.
    """

    left_array, right_array = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
    )
    high = _power_scaled_product(power, left_array, right_array)
    low = np.zeros(high.shape, dtype=np.float64)
    ordinary = (
        np.isfinite(left_array)
        & np.isfinite(right_array)
        & (left_array != 0.0)
        & (right_array != 0.0)
        & np.isfinite(high)
        & (np.abs(high) >= np.finfo(np.float64).tiny)
    )
    if np.any(ordinary):
        left_part, left_exponent = np.frexp(left_array[ordinary])
        right_part, right_exponent = np.frexp(right_array[ordinary])
        rounded_part = left_part * right_part
        error_part = _two_product_error(
            left_part,
            right_part,
            rounded_part,
        )
        exponent = (
            left_exponent.astype(np.int64)
            + right_exponent.astype(np.int64)
            + int(power)
        )
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            low[ordinary] = _ldexp(error_part, exponent)

    exceptional = (
        np.isfinite(left_array)
        & np.isfinite(right_array)
        & (left_array != 0.0)
        & (right_array != 0.0)
        & ~ordinary
    )
    for flat_index in np.flatnonzero(exceptional):
        exact = (
            _fraction(left_array.flat[flat_index])
            * _fraction(right_array.flat[flat_index])
        )
        if power >= 0:
            exact *= 1 << power
        else:
            exact /= 1 << -power
        try:
            high_value = float(exact)
        except OverflowError:
            high_value = float('-inf') if exact < 0 else float('inf')
        high.flat[flat_index] = high_value
        if math.isfinite(high_value):
            remainder = exact - _fraction(high_value)
            try:
                low.flat[flat_index] = float(remainder)
            except OverflowError:
                low.flat[flat_index] = (
                    float('-inf') if remainder < 0 else float('inf')
                )
    return high, low


def _scaled_difference_parts(
    left: np.ndarray,
    right: np.ndarray | float,
    scale: np.ndarray | float,
    power: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return high/low parts of ``2**power * scale * (left-right)``."""

    left_array, right_array, scale_array = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
        np.asarray(scale, dtype=np.float64),
    )
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        difference_high, difference_low = _two_sum(
            left_array,
            -right_array,
        )
    high, high_error = _power_scaled_product_parts(
        power,
        scale_array,
        difference_high,
    )
    low_high, low_error = _power_scaled_product_parts(
        power,
        scale_array,
        difference_low,
    )
    low = _stable_sum(high_error, low_high, low_error)

    finite_inputs = (
        np.isfinite(left_array)
        & np.isfinite(right_array)
        & np.isfinite(scale_array)
    )
    exceptional = (
        finite_inputs
        & (scale_array != 0.0)
        & (left_array != right_array)
        & (
            ~np.isfinite(difference_high)
            | ~np.isfinite(difference_low)
            | ~np.isfinite(high)
            | ~np.isfinite(low)
        )
    )
    for flat_index in np.flatnonzero(exceptional):
        exact = (
            _fraction(scale_array.flat[flat_index])
            * (
                _fraction(left_array.flat[flat_index])
                - _fraction(right_array.flat[flat_index])
            )
        )
        if power >= 0:
            exact *= 1 << power
        else:
            exact /= 1 << -power
        try:
            high_value = float(exact)
        except OverflowError:
            high_value = float('-inf') if exact < 0 else float('inf')
        high.flat[flat_index] = high_value
        if math.isfinite(high_value):
            remainder = exact - _fraction(high_value)
            try:
                low.flat[flat_index] = float(remainder)
            except OverflowError:
                low.flat[flat_index] = (
                    float('-inf') if remainder < 0 else float('inf')
                )
    return high, low


@dataclass(frozen=True, slots=True)
class _PreparedQuadratic(_QuadraticSource):
    anchor: int
    sqrt_strength: np.ndarray
    variable_exponent: int
    design_exponent: int
    observation_coefficient: np.ndarray
    regularization_coefficient: np.ndarray
    observation_rhs: np.ndarray
    observation_rhs_low: np.ndarray
    regularization_rhs: np.ndarray
    regularization_rhs_low: np.ndarray
    n_unknowns: int
    _singular_lower_cache: float | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def full_design(self) -> bool:
        return self.n_unknowns == self.n_sites

    def dense_design(self) -> np.ndarray:
        n_rows = int(self.I.size + self.regularization_coefficient.size)
        design = np.zeros((n_rows, self.n_unknowns), dtype=np.float64)
        rows = np.arange(self.I.size, dtype=np.int64)
        if self.full_design:
            np.add.at(
                design,
                (rows, self.I),
                self.observation_coefficient,
            )
            np.add.at(
                design,
                (rows, self.J),
                -self.observation_coefficient,
            )
            diagonal = self.I.size + np.arange(self.enabled.size)
            design[diagonal, self.enabled] = self.regularization_coefficient
            return design

        mask_i = self.I != self.anchor
        if np.any(mask_i):
            columns_i = self.I[mask_i] - (
                self.I[mask_i] > self.anchor
            )
            np.add.at(
                design,
                (rows[mask_i], columns_i),
                self.observation_coefficient[mask_i],
            )
        mask_j = self.J != self.anchor
        if np.any(mask_j):
            columns_j = self.J[mask_j] - (
                self.J[mask_j] > self.anchor
            )
            np.add.at(
                design,
                (rows[mask_j], columns_j),
                -self.observation_coefficient[mask_j],
            )
        return design

    def sparse_design(self):
        try:
            from scipy.sparse import coo_matrix, vstack
        except ImportError as exc:  # pragma: no cover - exercised by caller
            raise ImportError(
                "linear_backend='sparse' requires SciPy; install "
                'pyvoro2[sparse] or scipy'
            ) from exc

        row_index = np.arange(self.I.size, dtype=np.int64)
        if self.full_design:
            rows = np.concatenate((row_index, row_index))
            columns = np.concatenate((self.I, self.J))
            data = np.concatenate(
                (
                    self.observation_coefficient,
                    -self.observation_coefficient,
                )
            )
            observation = coo_matrix(
                (data, (rows, columns)),
                shape=(self.I.size, self.n_unknowns),
            ).tocsc()
            regularization = coo_matrix(
                (self.regularization_coefficient,
                 (np.arange(self.enabled.size), self.enabled)),
                shape=(self.enabled.size, self.n_sites),
            )
            return vstack(
                (observation, regularization),
                format='csc',
            )

        rows_parts: list[np.ndarray] = []
        column_parts: list[np.ndarray] = []
        data_parts: list[np.ndarray] = []
        mask_i = self.I != self.anchor
        if np.any(mask_i):
            rows_parts.append(row_index[mask_i])
            column_parts.append(
                self.I[mask_i] - (self.I[mask_i] > self.anchor)
            )
            data_parts.append(self.observation_coefficient[mask_i])
        mask_j = self.J != self.anchor
        if np.any(mask_j):
            rows_parts.append(row_index[mask_j])
            column_parts.append(
                self.J[mask_j] - (self.J[mask_j] > self.anchor)
            )
            data_parts.append(-self.observation_coefficient[mask_j])
        if rows_parts:
            rows = np.concatenate(rows_parts)
            columns = np.concatenate(column_parts)
            data = np.concatenate(data_parts)
        else:
            rows = np.zeros(0, dtype=np.int64)
            columns = np.zeros(0, dtype=np.int64)
            data = np.zeros(0, dtype=np.float64)
        return coo_matrix(
            (data, (rows, columns)),
            shape=(self.I.size, self.n_unknowns),
        ).tocsc()

    def design_frobenius_square(self) -> float:
        """Return a scale-safe upper bound for the Hessian norm."""

        if self.full_design:
            row_norm_factor = np.full(
                self.I.size,
                math.sqrt(2.0),
                dtype=np.float64,
            )
            observation_norms = _stable_product(
                self.observation_coefficient,
                row_norm_factor,
            )
            regularization_square = _stable_sum_squares(self.regularization_coefficient)
        else:
            touches_anchor = (self.I == self.anchor) | (self.J == self.anchor)
            row_norm_factor = np.where(
                touches_anchor,
                1.0,
                math.sqrt(2.0),
            )
            observation_norms = _stable_product(
                self.observation_coefficient,
                row_norm_factor,
            )
            regularization_square = 0.0
        return _stable_sum_scalar(
            _stable_sum_squares(observation_norms),
            regularization_square,
        )

    def smallest_singular_lower_bound(self) -> float:
        """Return a proved lower bound for the gauge-fixed design."""

        if self._singular_lower_cache is not None:
            return self._singular_lower_cache
        if self.enabled.size == self.n_sites:
            # Stacking an incidence block above a positive diagonal gives
            # ``||A x|| >= mu ||x||`` in every direction.
            lower = float(np.min(self.regularization_coefficient))
            if lower > 0.0 and math.isfinite(lower):
                object.__setattr__(
                    self,
                    '_singular_lower_cache',
                    lower,
                )
                return lower
            raise QuadraticNumericalError(
                'scaled design has no certifiable singular-value bound'
            )
        # For partial anchoring include the ground vertex in the design tree.
        edges = zip(
            self.I.tolist(), self.J.tolist(),
            np.abs(self.observation_coefficient).tolist(),
        )
        root = self.n_sites if self.full_design else self.anchor
        anchors = zip(self.enabled.tolist(), self.regularization_coefficient.tolist())
        tree = _rooted_tree(
            self.n_unknowns + 1, root, edges, anchors if self.full_design else (),
        )
        # The inverse reduced incidence has one reciprocal per root-path edge.
        subtree_size = [1] * (self.n_unknowns + 1)
        subtree_counts = []
        subtree_coefficients = []
        for site, parent, coefficient in tree:
            subtree_counts.append(subtree_size[site])
            subtree_coefficients.append(coefficient)
            subtree_size[parent] += subtree_size[site]
        bottleneck = min(subtree_coefficients)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            ratio_upper = np.nextafter(
                bottleneck
                / np.asarray(subtree_coefficients, dtype=np.float64),
                math.inf,
            )
            square_upper = np.nextafter(
                ratio_upper * ratio_upper,
                math.inf,
            )
            normalized_terms = np.nextafter(
                np.asarray(subtree_counts, dtype=np.float64)
                * square_upper,
                math.inf,
            )
        if not np.all(np.isfinite(normalized_terms)):
            raise QuadraticNumericalError(
                'quadratic spanning-tree bound is not finite'
            )
        inverse_frobenius_square = _positive_sum_upper(normalized_terms)
        denominator = math.nextafter(
            math.sqrt(inverse_frobenius_square),
            math.inf,
        )
        lower = math.nextafter(bottleneck / denominator, 0.0)
        if lower == 0.0 or not math.isfinite(lower):
            raise QuadraticNumericalError(
                'scaled design has no certifiable singular-value bound'
            )
        object.__setattr__(
            self,
            '_singular_lower_cache',
            lower,
        )
        return lower

    def sparse_condition_upper_bound(self) -> float:
        """Conservatively bound the scaled design condition."""

        lower = self.smallest_singular_lower_bound()
        frobenius_square = self.design_frobenius_square()
        if frobenius_square <= 0.0 or not math.isfinite(frobenius_square):
            raise QuadraticNumericalError(
                'scaled sparse design norm cannot be certified'
            )
        return _stable_ratio_product_scalar(
            (math.sqrt(frobenius_square),),
            (lower,),
        )

    def rhs_parts_for_target(
        self,
        target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        target_array = np.asarray(target, dtype=np.float64)
        if target_array.shape != self.target.shape:
            raise QuadraticNumericalError(
                'quadratic right-hand side has an unexpected shape'
            )
        observation_rhs, observation_rhs_low = _scaled_difference_parts(
            target_array,
            self.beta,
            self.sqrt_strength,
            -self.design_exponent,
        )
        if not (
            np.all(np.isfinite(observation_rhs))
            and np.all(np.isfinite(observation_rhs_low))
        ):
            raise QuadraticNumericalError(
                'scaled quadratic right-hand side is outside binary64 range'
            )
        represented_rhs = _stable_sum(
            observation_rhs,
            observation_rhs_low,
        )
        lost = (represented_rhs == 0.0) & (target_array != self.beta)
        if np.any(lost):
            raise QuadraticNumericalError(
                'quadratic right-hand-side range exceeds binary64 support'
            )
        if not self.full_design:
            return observation_rhs, observation_rhs_low
        return (
            np.concatenate((observation_rhs, self.regularization_rhs)),
            np.concatenate(
                (observation_rhs_low, self.regularization_rhs_low)
            ),
        )

    def weights_from_unknown(self, unknown: np.ndarray) -> np.ndarray:
        """Recover the minimizing offset before any use of the fitted weights."""
        scaled = np.asarray(unknown, dtype=np.float64)
        if not np.all(np.isfinite(scaled)):
            raise QuadraticNumericalError(
                'least-squares solve produced non-finite scaled weights'
            )
        if isinstance(self.lambda_regularize, np.ndarray):
            if not self.full_design:
                contrasts = np.zeros(self.n_sites)
                contrasts[np.arange(self.n_sites) != self.anchor] = scaled
            else:
                contrasts = scaled
            return _recover_offset(
                contrasts, self.lambda_regularize, self.reference,
                exponent=self.variable_exponent,
            )
        if self.full_design:
            return _recover_uniform_offset(
                scaled, self.reference, self.variable_exponent,
            )
        contrast_values = _power_scaled_product(
            self.variable_exponent,
            scaled,
        )
        if not np.all(np.isfinite(contrast_values)):
            raise QuadraticNumericalError(
                'quadratic optimum is outside the binary64 weight range'
            )
        weights = np.zeros(self.n_sites, dtype=np.float64)
        free = np.arange(self.n_sites, dtype=np.int64) != self.anchor
        weights[free] = contrast_values
        # Preserve the public site-zero gauge even though the numerical
        # solve anchors the strongest site.
        weights = _stable_scaled_difference(weights, weights[0], 1.0)
        if not np.all(np.isfinite(weights)):
            raise QuadraticNumericalError(
                'quadratic optimum is outside the binary64 weight range'
            )
        return weights

    @property
    def rhs_parts(self) -> tuple[np.ndarray, np.ndarray]:
        if self.full_design:
            return (
                np.concatenate(
                    (self.observation_rhs, self.regularization_rhs)
                ),
                np.concatenate(
                    (
                        self.observation_rhs_low,
                        self.regularization_rhs_low,
                    )
                ),
            )
        return self.observation_rhs, self.observation_rhs_low

    @property
    def rhs(self) -> np.ndarray:
        high, low = self.rhs_parts
        return _stable_sum(high, low)


def _prepare_quadratic(
    I: np.ndarray,
    J: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    target: np.ndarray,
    strength: np.ndarray,
    reference: np.ndarray,
    lambda_regularize: float | np.ndarray,
    *,
    rhs_hints: Sequence[np.ndarray] = (),
) -> _PreparedQuadratic:
    source = _quadratic_source(
        I, J, alpha, beta, target, strength, reference, lambda_regularize,
    )
    hints = []
    for hint in rhs_hints:
        values = np.asarray(hint, dtype=np.float64)
        if values.shape != np.shape(target):
            raise QuadraticNumericalError(
                'quadratic right-hand-side hint has an unexpected shape'
            )
        hints.append(values[np.asarray(strength) > 0])
    return _prepare_design(source, hints)


def _quadratic_source(
    I, J, alpha, beta, target, strength, reference, lambda_regularize,
) -> _QuadraticSource:
    I_array = np.asarray(I, dtype=np.int64)
    J_array = np.asarray(J, dtype=np.int64)
    alpha_array = np.asarray(alpha, dtype=np.float64)
    beta_array = np.asarray(beta, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    strength_array = np.asarray(strength, dtype=np.float64)
    reference_array = np.asarray(reference, dtype=np.float64)
    if not (
        I_array.shape
        == J_array.shape
        == alpha_array.shape
        == beta_array.shape
        == target_array.shape
        == strength_array.shape
    ):
        raise QuadraticNumericalError(
            'quadratic component arrays have inconsistent shapes'
        )
    n_sites = int(reference_array.size)
    if reference_array.shape != (n_sites,):
        raise QuadraticNumericalError('quadratic reference must match site axis')
    if n_sites == 0:
        raise QuadraticNumericalError('quadratic component is empty')
    if np.any(~np.isfinite(strength_array)) or np.any(strength_array < 0.0):
        raise QuadraticNumericalError(
            'quadratic row strengths must be finite and nonnegative'
        )
    active = strength_array > 0.0
    I_active = I_array[active]
    J_active = J_array[active]
    alpha_active = alpha_array[active]
    beta_active = beta_array[active]
    target_active = target_array[active]
    strength_active = strength_array[active]
    if not np.all(
        np.isfinite(
            np.concatenate(
                (
                    alpha_active,
                    beta_active,
                    target_active,
                    strength_active,
                    reference_array,
                )
            )
        )
    ):
        raise QuadraticNumericalError(
            'quadratic component inputs must be finite'
        )
    if np.any(alpha_active == 0.0):
        raise QuadraticNumericalError(
            'quadratic component contains a zero affine coefficient'
        )

    strengths = _site_strengths(lambda_regularize, n_sites)
    lam = float(strengths[0]) if np.all(strengths == strengths[0]) else strengths
    return _QuadraticSource(
        n_sites, I_active, J_active, alpha_active, beta_active, target_active,
        strength_active, reference_array, lam, np.flatnonzero(strengths),
    )


def _prepare_design(
    source: _QuadraticSource, rhs_hints: Sequence[np.ndarray] = (),
) -> _PreparedQuadratic:
    n_sites = source.n_sites
    I_active, J_active = source.I, source.J
    alpha_active, beta_active, target_active = source.alpha, source.beta, source.target
    sqrt_strength = np.sqrt(source.strength)
    # A sole anchor fixes only translation. Eliminate it before scaling.
    full = source.enabled.size > 1 or n_sites == source.enabled.size
    sites = source.enabled if full else source.enabled[:0]
    reference = source.reference[sites]
    sqrt_lambda = np.sqrt(source.site_strengths[sites])
    reference_mean = _component_mean(reference) if full else 0.0

    coefficient_valid, coefficient_exponents = _finite_product_exponents(
        sqrt_strength,
        alpha_active,
    )
    if np.any(coefficient_valid):
        max_coefficient_exp = int(
            np.max(coefficient_exponents[coefficient_valid])
        )
    elif full:
        max_coefficient_exp = math.frexp(float(np.max(sqrt_lambda)))[1]
    else:
        raise QuadraticNumericalError(
            'quadratic component has no positive-curvature rows'
        )
    if full:
        max_coefficient_exp = max(
            max_coefficient_exp, math.frexp(float(np.max(sqrt_lambda)))[1],
        )

    max_rhs_exp: int | None = None
    for hint in (target_active, *rhs_hints):
        rhs_valid, rhs_exponents = _scaled_difference_exponents(
            hint,
            beta_active,
            sqrt_strength,
        )
        if np.any(rhs_valid):
            candidate_exp = int(np.max(rhs_exponents[rhs_valid]))
            max_rhs_exp = (
                candidate_exp
                if max_rhs_exp is None
                else max(max_rhs_exp, candidate_exp)
            )
    if full:
        rhs_valid, rhs_exponents = _scaled_difference_exponents(
            reference,
            reference_mean,
            sqrt_lambda,
        )
        if np.any(rhs_valid):
            candidate_exp = int(np.max(rhs_exponents[rhs_valid]))
            max_rhs_exp = (
                candidate_exp
                if max_rhs_exp is None
                else max(max_rhs_exp, candidate_exp)
            )

    if max_rhs_exp is not None:
        variable_exponent = max_rhs_exp - max_coefficient_exp
        design_exponent = max_rhs_exp
    else:
        variable_exponent = 0
        design_exponent = max_coefficient_exp

    coefficient_power = variable_exponent - design_exponent
    observation_coefficient = _power_scaled_product(
        coefficient_power,
        sqrt_strength,
        alpha_active,
    )
    regularization_coefficient = _power_scaled_product(coefficient_power, sqrt_lambda)
    observation_rhs, observation_rhs_low = _scaled_difference_parts(
        target_active,
        beta_active,
        sqrt_strength,
        -design_exponent,
    )
    if not full:
        regularization_rhs = np.zeros(0, dtype=np.float64)
        regularization_rhs_low = np.zeros(0, dtype=np.float64)
    else:
        regularization_rhs, regularization_rhs_low = (
            _scaled_difference_parts(
                reference,
                reference_mean,
                sqrt_lambda,
                -design_exponent,
            )
        )

    if not (
        np.all(np.isfinite(observation_coefficient))
        and np.all(np.isfinite(regularization_coefficient))
        and np.all(np.isfinite(observation_rhs))
        and np.all(np.isfinite(observation_rhs_low))
        and np.all(np.isfinite(regularization_rhs))
        and np.all(np.isfinite(regularization_rhs_low))
    ):
        raise QuadraticNumericalError(
            'scaled augmented least-squares design is outside binary64 range'
        )

    if np.any(observation_coefficient == 0.0):
        raise QuadraticNumericalError(
            'quadratic coefficient range exceeds binary64 support'
        )
    represented_observation_rhs = _stable_sum(
        observation_rhs,
        observation_rhs_low,
    )
    if np.any(
        (represented_observation_rhs == 0.0)
        & (target_active != beta_active)
    ):
        raise QuadraticNumericalError(
            'quadratic right-hand-side range exceeds binary64 support'
        )
    if np.any(regularization_coefficient == 0.0):
        raise QuadraticNumericalError(
            'L2 curvature is below the supported binary64 design range'
        )
    if full:
        represented_regularization_rhs = _stable_sum(
            regularization_rhs,
            regularization_rhs_low,
        )
        if np.any(
            (represented_regularization_rhs == 0.0)
            & (reference != reference_mean)
        ):
            raise QuadraticNumericalError(
                'L2 right-hand-side range exceeds binary64 support'
            )

    if full:
        anchor = 0
    elif source.enabled.size:
        anchor = int(source.enabled[0])
    else:
        # Gauge fixing is mathematically arbitrary but numerically important.
        # Anchor the site with the largest scaled weighted degree rather than
        # whichever site happened to be numbered zero.  A final uniform shift
        # restores the historical site-zero output gauge.
        scaled_curvature = _stable_product(
            observation_coefficient,
            observation_coefficient,
        )
        weighted_degree = (
            np.bincount(
                I_active,
                weights=scaled_curvature,
                minlength=n_sites,
            )
            + np.bincount(
                J_active,
                weights=scaled_curvature,
                minlength=n_sites,
            )
        )
        if not np.all(np.isfinite(weighted_degree)):
            raise QuadraticNumericalError(
                'quadratic gauge anchor cannot be selected safely'
            )
        anchor = int(np.argmax(weighted_degree))

    return _PreparedQuadratic(
        n_sites=n_sites,
        anchor=anchor,
        I=I_active,
        J=J_active,
        alpha=alpha_active,
        beta=beta_active,
        target=target_active,
        strength=source.strength,
        sqrt_strength=sqrt_strength,
        reference=source.reference,
        lambda_regularize=source.lambda_regularize,
        enabled=source.enabled,
        variable_exponent=variable_exponent,
        design_exponent=design_exponent,
        observation_coefficient=np.asarray(
            observation_coefficient, dtype=np.float64
        ),
        regularization_coefficient=regularization_coefficient,
        observation_rhs=np.asarray(observation_rhs, dtype=np.float64),
        observation_rhs_low=np.asarray(
            observation_rhs_low, dtype=np.float64
        ),
        regularization_rhs=np.asarray(
            regularization_rhs, dtype=np.float64
        ),
        regularization_rhs_low=np.asarray(
            regularization_rhs_low, dtype=np.float64
        ),
        n_unknowns=(n_sites if full else max(0, n_sites - 1)),
    )


class _LeastSquaresFactor:
    condition: float | None
    largest_singular: float | None
    smallest_singular_lower_bound: float | None = None

    def solve(self, rhs: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError


class _CertificationFactor(_LeastSquaresFactor):
    """Singular-value metadata for certifying an externally made candidate."""

    def __init__(self, prepared: _PreparedQuadratic) -> None:
        frobenius_square = prepared.design_frobenius_square()
        self.largest_singular = math.sqrt(frobenius_square)
        self.smallest_singular_lower_bound = (
            prepared.smallest_singular_lower_bound()
        )
        self.condition = _stable_ratio_product_scalar(
            (self.largest_singular,),
            (self.smallest_singular_lower_bound,),
        )


class _DenseLeastSquaresFactor(_LeastSquaresFactor):
    def __init__(self, design: np.ndarray) -> None:
        matrix = np.asarray(design, dtype=np.float64)
        if matrix.ndim != 2:
            raise QuadraticNumericalError(
                'dense least-squares design must be two-dimensional'
            )
        if matrix.shape[1] == 0:
            self.design = matrix
            self.q = np.zeros((matrix.shape[0], 0), dtype=np.float64)
            self.r = np.zeros((0, 0), dtype=np.float64)
            self.condition = 1.0
            self.largest_singular = 0.0
            return
        try:
            q, r = np.linalg.qr(matrix, mode='reduced')
            singular = np.linalg.svd(r, compute_uv=False)
        except np.linalg.LinAlgError as exc:
            raise QuadraticNumericalError(
                'dense augmented least-squares factorization failed'
            ) from exc
        if singular.size != matrix.shape[1] or singular[-1] == 0.0:
            raise QuadraticNumericalError(
                'quadratic component is rank deficient after gauge fixing'
            )
        self.design = matrix
        self.q = q
        self.r = r
        self.largest_singular = float(singular[0])
        self.condition = _stable_ratio_product_scalar(
            (float(singular[0]),),
            (float(singular[-1]),),
        )
        self.extended_design = (
            matrix.astype(np.longdouble)
            if np.finfo(np.longdouble).eps < _FLOAT_EPS
            else None
        )

    def _accurate_residual(
        self,
        rhs: np.ndarray,
        solution: np.ndarray,
    ) -> tuple[np.ndarray, float | np.longdouble]:
        if self.extended_design is not None:
            residual_extended = (
                np.asarray(rhs, dtype=np.longdouble)
                - self.extended_design
                @ np.asarray(solution, dtype=np.longdouble)
            )
            score = np.sum(
                residual_extended * residual_extended,
                dtype=np.longdouble,
            )
            return np.asarray(residual_extended, dtype=np.float64), score

        fitted = np.asarray(
            [
                _stable_sum_scalar(
                    *_stable_product(row, solution).tolist()
                )
                for row in self.design
            ],
            dtype=np.float64,
        )
        residual = _stable_sum(rhs, -fitted)
        return residual, _stable_sum_squares(residual)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if self.r.size == 0:
            return np.zeros(0, dtype=np.float64)
        rhs_array = np.asarray(rhs, dtype=np.float64)
        try:
            projected = self.q.T @ rhs_array
            solution = np.linalg.solve(self.r, projected)
            if not np.all(np.isfinite(solution)):
                raise QuadraticNumericalError(
                    'dense augmented least-squares solve produced '
                    'non-finite unknowns'
                )
            if self.condition > _DENSE_REFINEMENT_CONDITION:
                best_solution = np.asarray(solution, dtype=np.float64)
                residual, best_score = self._accurate_residual(
                    rhs_array,
                    best_solution,
                )
                current = best_solution
                for _ in range(_DENSE_REFINEMENT_STEPS):
                    correction = np.linalg.solve(
                        self.r,
                        self.q.T @ residual,
                    )
                    if self.extended_design is not None:
                        candidate = np.asarray(
                            np.asarray(current, dtype=np.longdouble)
                            + np.asarray(correction, dtype=np.longdouble),
                            dtype=np.float64,
                        )
                    else:
                        candidate = _stable_sum(current, correction)
                    if np.array_equal(candidate, current):
                        break
                    residual, score = self._accurate_residual(
                        rhs_array,
                        candidate,
                    )
                    if score < best_score:
                        best_solution = candidate
                        best_score = score
                    current = candidate

                # A full-rank triangular solve can amplify a singular direction
                # that binary64 cannot resolve.  LAPACK's rank-revealing
                # least-squares candidate truncates only such directions.  It
                # is accepted solely when the accurately evaluated augmented
                # residual is smaller than every full-rank candidate.
                truncated = np.linalg.lstsq(
                    self.design,
                    rhs_array,
                    rcond=None,
                )[0]
                if np.all(np.isfinite(truncated)):
                    _truncated_residual, truncated_score = (
                        self._accurate_residual(rhs_array, truncated)
                    )
                    if truncated_score < best_score:
                        best_solution = np.asarray(
                            truncated, dtype=np.float64
                        )
                solution = best_solution
        except np.linalg.LinAlgError as exc:
            raise QuadraticNumericalError(
                'dense augmented least-squares solve failed'
            ) from exc
        return np.asarray(solution, dtype=np.float64)


class _SparseLeastSquaresFactor(_LeastSquaresFactor):
    def __init__(self, design) -> None:
        try:
            from scipy.sparse import bmat, eye
            from scipy.sparse.linalg import splu
        except ImportError as exc:  # pragma: no cover - exercised by caller
            raise ImportError(
                "linear_backend='sparse' requires SciPy; install "
                'pyvoro2[sparse] or scipy'
            ) from exc
        matrix = design.tocsc()
        n_rows, n_columns = matrix.shape
        if n_columns == 0:
            self.factor = None
            self.n_rows = n_rows
            self.n_columns = 0
            self.condition = 1.0
            self.largest_singular = 0.0
            return
        kkt = bmat(
            [
                [eye(n_rows, format='csc'), matrix],
                [matrix.T, None],
            ],
            format='csc',
        )
        try:
            self.factor = splu(kkt)
        except RuntimeError as exc:
            raise QuadraticNumericalError(
                'sparse augmented least-squares system is singular'
            ) from exc
        self.n_rows = n_rows
        self.n_columns = n_columns
        self.condition = None
        self.largest_singular = None

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if self.n_columns == 0:
            return np.zeros(0, dtype=np.float64)
        assert self.factor is not None
        system_rhs = np.concatenate(
            (
                np.asarray(rhs, dtype=np.float64),
                np.zeros(self.n_columns, dtype=np.float64),
            )
        )
        try:
            solution = self.factor.solve(system_rhs)
        except RuntimeError as exc:
            raise QuadraticNumericalError(
                'sparse augmented least-squares solve failed'
            ) from exc
        return np.asarray(solution[self.n_rows:], dtype=np.float64)


class _NormalEquationFactor(_LeastSquaresFactor):
    """Fast, guarded normal-equation map for ordinary scaled systems."""

    def __init__(
        self,
        prepared: _PreparedQuadratic,
        backend: Literal['dense', 'sparse'],
        condition_bound: float,
    ) -> None:
        self.prepared = prepared
        self.backend = backend
        self.condition = float(condition_bound)
        self.smallest_singular_lower_bound = (
            prepared.smallest_singular_lower_bound()
        )
        self.largest_singular = math.sqrt(
            prepared.design_frobenius_square()
        )
        curvature = _stable_product(
            prepared.observation_coefficient,
            prepared.observation_coefficient,
        )
        if np.any(~np.isfinite(curvature)) or np.any(curvature == 0.0):
            raise QuadraticNumericalError(
                'guarded normal equations lost observation curvature'
            )
        regularization_curvature = _stable_product(
            prepared.regularization_coefficient, prepared.regularization_coefficient,
        )
        if (not np.all(np.isfinite(regularization_curvature))
                or np.any(regularization_curvature == 0.0)):
            raise QuadraticNumericalError('guarded normal equations lost L2 curvature')

        if backend == 'dense':
            full = np.zeros(
                (prepared.n_sites, prepared.n_sites),
                dtype=np.float64,
            )
            np.add.at(full, (prepared.I, prepared.I), curvature)
            np.add.at(full, (prepared.J, prepared.J), curvature)
            np.add.at(full, (prepared.I, prepared.J), -curvature)
            np.add.at(full, (prepared.J, prepared.I), -curvature)
            if prepared.full_design:
                full[prepared.enabled, prepared.enabled] += regularization_curvature
                self.matrix = full
            else:
                free = (
                    np.arange(prepared.n_sites, dtype=np.int64)
                    != prepared.anchor
                )
                self.matrix = full[np.ix_(free, free)]
            self.factor = None
            return

        if backend != 'sparse':
            raise ValueError(
                f'unsupported quadratic backend: {backend!r}'
            )
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.linalg import splu
        except ImportError as exc:  # pragma: no cover - caller validates
            raise ImportError(
                "linear_backend='sparse' requires SciPy; install "
                'pyvoro2[sparse] or scipy'
            ) from exc
        data = np.concatenate(
            (curvature, curvature, -curvature, -curvature)
        )
        rows = np.concatenate(
            (prepared.I, prepared.J, prepared.I, prepared.J)
        )
        columns = np.concatenate(
            (prepared.I, prepared.J, prepared.J, prepared.I)
        )
        matrix = coo_matrix(
            (data, (rows, columns)),
            shape=(prepared.n_sites, prepared.n_sites),
        ).tocsc()
        if prepared.full_design:
            matrix = matrix + coo_matrix(
                (regularization_curvature, (prepared.enabled, prepared.enabled)),
                shape=matrix.shape,
            ).tocsc()
        else:
            free = np.arange(prepared.n_sites) != prepared.anchor
            matrix = matrix[free, :][:, free]
        try:
            self.factor = splu(matrix) if matrix.shape[0] else None
        except RuntimeError as exc:
            raise QuadraticNumericalError(
                'guarded sparse normal equations are singular'
            ) from exc
        self.matrix = None

    def _normal_rhs(self, rhs: np.ndarray) -> np.ndarray:
        prepared = self.prepared
        rhs_array = np.asarray(rhs, dtype=np.float64)
        expected_rows = prepared.I.size + prepared.regularization_coefficient.size
        if rhs_array.shape != (expected_rows,):
            raise QuadraticNumericalError(
                'guarded normal-equation RHS has an unexpected shape'
            )
        row_rhs = _stable_product(
            prepared.observation_coefficient,
            rhs_array[: prepared.I.size],
        )
        # This is only the guarded ordinary-system candidate.  Direct
        # vectorized accumulation keeps the fast path competitive; the
        # authoritative source-gradient certificate rejects any material
        # cancellation and falls back to the augmented solve.
        full_rhs = (
            np.bincount(
                prepared.I,
                weights=row_rhs,
                minlength=prepared.n_sites,
            )
            - np.bincount(
                prepared.J,
                weights=row_rhs,
                minlength=prepared.n_sites,
            )
        )
        if not np.all(np.isfinite(full_rhs)):
            raise QuadraticNumericalError(
                'guarded normal-equation RHS accumulation failed'
            )
        if prepared.full_design:
            regularization_rhs = _stable_product(
                prepared.regularization_coefficient,
                rhs_array[prepared.I.size :],
            )
            full_rhs[prepared.enabled] = _stable_sum(
                full_rhs[prepared.enabled], regularization_rhs,
            )
            return full_rhs
        free = (
            np.arange(prepared.n_sites, dtype=np.int64)
            != prepared.anchor
        )
        return full_rhs[free]

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        normal_rhs = self._normal_rhs(rhs)
        if normal_rhs.size == 0:
            return np.zeros(0, dtype=np.float64)
        try:
            if self.backend == 'dense':
                assert self.matrix is not None
                solution = np.linalg.solve(self.matrix, normal_rhs)
            else:
                assert self.factor is not None
                solution = self.factor.solve(normal_rhs)
        except (np.linalg.LinAlgError, RuntimeError) as exc:
            raise QuadraticNumericalError(
                'guarded normal-equation solve failed'
            ) from exc
        solution = np.asarray(solution, dtype=np.float64)
        if not np.all(np.isfinite(solution)):
            raise QuadraticNumericalError(
                'guarded normal-equation solve produced non-finite unknowns'
            )
        return solution


def _make_normal_factor(
    prepared: _PreparedQuadratic,
    backend: Literal['dense', 'sparse'],
) -> _NormalEquationFactor | None:
    """Return a guarded ordinary-system fast path, when conservative."""

    condition_bound = prepared.sparse_condition_upper_bound()
    if condition_bound > _NORMAL_FAST_CONDITION_LIMIT:
        return None
    return _NormalEquationFactor(prepared, backend, condition_bound)


def _solve_rhs_parts(
    factor: _LeastSquaresFactor,
    parts: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Solve a factored linear least-squares map for high/low RHS parts."""

    high, low = parts
    solution = factor.solve(high)
    if np.any(low != 0.0):
        solution = _stable_sum(solution, factor.solve(low))
    if not np.all(np.isfinite(solution)):
        raise QuadraticNumericalError(
            'augmented least-squares solve produced non-finite unknowns'
        )
    return np.asarray(solution, dtype=np.float64)


def _make_factor(
    prepared: _PreparedQuadratic,
    backend: Literal['dense', 'sparse'],
) -> _LeastSquaresFactor:
    lower_bound = prepared.smallest_singular_lower_bound()
    if backend == 'dense':
        factor = _DenseLeastSquaresFactor(prepared.dense_design())
        factor.smallest_singular_lower_bound = lower_bound
        return factor
    if backend == 'sparse':
        factor = _SparseLeastSquaresFactor(prepared.sparse_design())
        factor.condition = prepared.sparse_condition_upper_bound()
        factor.largest_singular = math.sqrt(
            prepared.design_frobenius_square()
        )
        factor.smallest_singular_lower_bound = lower_bound
        return factor
    raise ValueError(f'unsupported quadratic backend: {backend!r}')


def _quadratic_objective(
    prepared: _QuadraticSource,
    weights: np.ndarray,
) -> float:
    mismatch = _mismatch_values_from_affine(
        prepared.beta,
        prepared.alpha,
        np.asarray(weights, dtype=np.float64)[prepared.I],
        np.asarray(weights, dtype=np.float64)[prepared.J],
        prepared.target,
        prepared.strength,
        SquaredLoss(),
    )
    l2 = _l2_value(
        weights,
        prepared.reference,
        prepared.lambda_regularize,
    )
    return _stable_sum_scalar(*mismatch.tolist(), l2)


def _can_use_tiny_exact_oracle(prepared: _QuadraticSource) -> bool:
    """Return whether bounded rational certification is resource-safe."""

    return (
        prepared.n_sites <= _TINY_EXACT_ORACLE_MAX_SITES
        and prepared.I.size <= _TINY_EXACT_ORACLE_MAX_ROWS
    )


def _exact_fraction_solve(
    matrix: list[list[Fraction]],
    rhs: list[Fraction],
) -> list[Fraction]:
    size = len(rhs)
    for column in range(size):
        pivot = max(
            range(column, size),
            key=lambda row: abs(matrix[row][column]),
        )
        if matrix[pivot][column] == 0:
            raise QuadraticNumericalError(
                'tiny exact certification system is singular'
            )
        if pivot != column:
            matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
            rhs[column], rhs[pivot] = rhs[pivot], rhs[column]
        pivot_value = matrix[column][column]
        for row in range(column + 1, size):
            if matrix[row][column] == 0:
                continue
            factor = matrix[row][column] / pivot_value
            matrix[row][column] = Fraction(0)
            for inner in range(column + 1, size):
                matrix[row][inner] -= factor * matrix[column][inner]
            rhs[row] -= factor * rhs[column]
    solution = [Fraction(0) for _ in range(size)]
    for row in range(size - 1, -1, -1):
        remainder = rhs[row] - sum(
            (
                matrix[row][column] * solution[column]
                for column in range(row + 1, size)
            ),
            Fraction(0),
        )
        solution[row] = remainder / matrix[row][row]
    return solution


def _exact_source_energy(
    prepared: _QuadraticSource,
    candidate: Sequence[Fraction],
) -> Fraction:
    """Evaluate the complete objective only within the exact work budgets."""

    strengths = prepared.site_strengths
    value = Fraction(0)
    for row in range(prepared.I.size):
        residual = (
            _fraction(prepared.beta[row])
            + _fraction(prepared.alpha[row])
            * (
                candidate[int(prepared.I[row])]
                - candidate[int(prepared.J[row])]
            )
            - _fraction(prepared.target[row])
        )
        value += (
            Fraction(1, 2)
            * _fraction(prepared.strength[row])
            * residual
            * residual
        )
    for site in prepared.enabled:
        displacement = candidate[site] - _fraction(prepared.reference[site])
        value += _fraction(strengths[site]) * displacement**2 / 2
    return value


def _tiny_exact_objective_gap(
    prepared: _QuadraticSource,
    weights: np.ndarray | None,
    *,
    required_mean: float | None,
) -> tuple[Fraction, Fraction, Fraction, np.ndarray | None, Fraction | None]:
    """Evaluate the continuous gap and, if different, a rounded replacement."""

    n_sites = prepared.n_sites
    strengths = prepared.site_strengths
    matrix = [
        [Fraction(0) for _ in range(n_sites)]
        for _ in range(n_sites)
    ]
    rhs = [Fraction(0) for _ in range(n_sites)]
    for row in range(prepared.I.size):
        strength = _fraction(prepared.strength[row])
        alpha = _fraction(prepared.alpha[row])
        curvature = strength * alpha * alpha
        row_rhs = strength * alpha * (
            _fraction(prepared.target[row]) - _fraction(prepared.beta[row])
        )
        site_i = int(prepared.I[row])
        site_j = int(prepared.J[row])
        matrix[site_i][site_i] += curvature
        matrix[site_j][site_j] += curvature
        matrix[site_i][site_j] -= curvature
        matrix[site_j][site_i] -= curvature
        rhs[site_i] += row_rhs
        rhs[site_j] -= row_rhs
    if prepared.enabled.size:
        for site in prepared.enabled:
            lam = _fraction(strengths[site])
            matrix[site][site] += lam
            rhs[site] += lam * _fraction(prepared.reference[site])
        optimum = _exact_fraction_solve(matrix, rhs)
    else:
        reduced = [row[1:] for row in matrix[1:]]
        optimum = [Fraction(0)] + _exact_fraction_solve(reduced, rhs[1:])
        if required_mean is not None:
            exact_mean = sum(optimum, Fraction(0)) / n_sites
            shift = _fraction(required_mean) - exact_mean
            optimum = [value + shift for value in optimum]

    if weights is None:
        # Generation failed before supplying a candidate. Only the rounded
        # exact optimum can be proposed, with its own continuous gap check.
        try:
            weights = np.array([float(x) for x in optimum])
        except OverflowError as exc:
            raise QuadraticNumericalError('exact optimum exceeds binary64') from exc
    candidate_exact = [_fraction(value) for value in weights]
    optimum_objective = _exact_source_energy(prepared, optimum)
    candidate_objective = (
        optimum_objective if candidate_exact == optimum
        else _exact_source_energy(prepared, candidate_exact)
    )
    rounded_gap = None
    try:
        rounded_weights = np.asarray([float(value) for value in optimum])
    except OverflowError:
        rounded_weights = None
    else:
        if np.all(np.isfinite(rounded_weights)) and not np.array_equal(
            rounded_weights, weights,
        ):
            rounded = list(map(_fraction, rounded_weights))
            rounded_gap = (
                Fraction(0) if rounded == optimum
                else _exact_source_energy(prepared, rounded) - optimum_objective
            )
    return (
        candidate_objective - optimum_objective,
        candidate_objective,
        optimum_objective,
        rounded_weights,
        rounded_gap,
    )


def _exact_certified_candidate(
    prepared: _QuadraticSource,
    weights: np.ndarray | None,
    *,
    relative_limit: Fraction,
    allow_recovery: bool,
    required_mean: float | None,
) -> np.ndarray:
    """Select and certify a tiny component with an exact rational oracle.

    The oracle is deliberately bounded by ``_can_use_tiny_exact_oracle`` and
    is reached only after the ordinary floating-point certificates detect a
    doubtful candidate.  It may replace that candidate by the binary64
    rounding of the exact continuous optimum when the replacement has a
    smaller source-objective gap.
    """

    (
        exact_gap,
        exact_candidate_objective,
        exact_optimum,
        rounded_weights,
        rounded_gap,
    ) = _tiny_exact_objective_gap(
        prepared,
        weights,
        required_mean=required_mean,
    )

    selected = rounded_weights if weights is None else np.asarray(weights)
    if selected is None:
        raise QuadraticNumericalError('quadratic optimum exceeds binary64')
    selected_gap = exact_gap
    selected_objective = exact_candidate_objective
    if (
        allow_recovery
        and rounded_weights is not None
        and rounded_gap is not None
        and rounded_gap < selected_gap
    ):
        selected = rounded_weights
        selected_gap = rounded_gap
        selected_objective = exact_optimum + rounded_gap

    # Rounding an exact minimizer only proposes a new candidate. Check
    # its actual continuous gap, including the zero-objective case.
    if not 0 <= selected_gap <= relative_limit * selected_objective:
        raise QuadraticNumericalError(
            'quadratic optimum cannot be certified at binary64 output '
            'resolution'
        )
    if selected is rounded_weights and not math.isfinite(
        _quadratic_objective(prepared, selected)
    ):
        raise QuadraticNumericalError('quadratic replacement has non-finite objective')
    return np.asarray(selected, dtype=np.float64)


def _can_accumulate_exactly(prepared: _PreparedQuadratic) -> bool:
    return (
        prepared.n_sites <= _EXACT_GRADIENT_MAX_SITES
        and prepared.I.size <= _EXACT_GRADIENT_MAX_ROWS
    )


def _exact_gradient_norm_upper(
    prepared: _PreparedQuadratic,
    weights: np.ndarray,
) -> float | None:
    """Return a bounded exact-dyadic gradient-norm upper bound."""

    if not _can_accumulate_exactly(prepared):
        return None

    dyadic_cache: dict[float, tuple[int, int]] = {}

    def dyadic(value: float) -> tuple[int, int]:
        scalar = float(value)
        cached = dyadic_cache.get(scalar)
        if cached is not None:
            return cached
        numerator, denominator = scalar.as_integer_ratio()
        result = (
            int(numerator),
            -(int(denominator).bit_length() - 1),
        )
        dyadic_cache[scalar] = result
        return result

    def sum_dyadics(
        terms: Sequence[tuple[int, int]],
    ) -> tuple[int, int]:
        nonzero = tuple(term for term in terms if term[0] != 0)
        if not nonzero:
            return 0, 0
        exponent = min(term[1] for term in nonzero)
        numerator = sum(
            term[0] << (term[1] - exponent)
            for term in nonzero
        )
        return numerator, exponent

    gradient_numerator = [0 for _ in range(prepared.n_sites)]
    gradient_exponent = [0 for _ in range(prepared.n_sites)]

    def add_gradient(site: int, numerator: int, exponent: int) -> None:
        if numerator == 0:
            return
        current = gradient_numerator[site]
        if current == 0:
            gradient_numerator[site] = numerator
            gradient_exponent[site] = exponent
            return
        current_exponent = gradient_exponent[site]
        if exponent < current_exponent:
            current = (
                (current << (current_exponent - exponent))
                + numerator
            )
            current_exponent = exponent
        else:
            current += numerator << (exponent - current_exponent)
        gradient_numerator[site] = current
        gradient_exponent[site] = current_exponent

    candidate = np.asarray(weights, dtype=np.float64)
    for row in range(prepared.I.size):
        site_i = int(prepared.I[row])
        site_j = int(prepared.J[row])
        confidence_num, confidence_exp = dyadic(
            float(prepared.strength[row])
        )
        alpha_num, alpha_exp = dyadic(float(prepared.alpha[row]))
        beta_num, beta_exp = dyadic(float(prepared.beta[row]))
        target_num, target_exp = dyadic(float(prepared.target[row]))
        left_num, left_exp = dyadic(float(candidate[site_i]))
        right_num, right_exp = dyadic(float(candidate[site_j]))
        confidence_alpha_num = confidence_num * alpha_num
        confidence_alpha_exp = confidence_exp + alpha_exp
        alpha_square_num = confidence_alpha_num * alpha_num
        alpha_square_exp = confidence_alpha_exp + alpha_exp
        contribution_num, contribution_exp = sum_dyadics(
            (
                (
                    confidence_alpha_num * beta_num,
                    confidence_alpha_exp + beta_exp,
                ),
                (
                    alpha_square_num * left_num,
                    alpha_square_exp + left_exp,
                ),
                (
                    -alpha_square_num * right_num,
                    alpha_square_exp + right_exp,
                ),
                (
                    -confidence_alpha_num * target_num,
                    confidence_alpha_exp + target_exp,
                ),
            )
        )
        add_gradient(site_i, contribution_num, contribution_exp)
        add_gradient(site_j, -contribution_num, contribution_exp)
    if prepared.lambda_regularize > 0.0:
        lambda_num, lambda_exp = dyadic(
            prepared.lambda_regularize
        )
        for site in range(prepared.n_sites):
            candidate_num, candidate_exp = dyadic(
                float(candidate[site])
            )
            reference_num, reference_exp = dyadic(
                float(prepared.reference[site])
            )
            displacement_num, displacement_exp = sum_dyadics(
                (
                    (candidate_num, candidate_exp),
                    (-reference_num, reference_exp),
                )
            )
            add_gradient(
                site,
                lambda_num * displacement_num,
                lambda_exp + displacement_exp,
            )
        selected = range(prepared.n_sites)
    else:
        selected = (
            site
            for site in range(prepared.n_sites)
            if site != prepared.anchor
        )

    power = prepared.variable_exponent - 2 * prepared.design_exponent
    square, exponent = sum_dyadics([
        (gradient_numerator[site]**2, 2 * (gradient_exponent[site] + power))
        for site in selected
    ])
    if not square:
        return 0.0

    # Take the ceiling of the exact norm in units of its binary64 spacing.
    # This rounds just once, including at the subnormal boundary.
    binade = (square.bit_length() - 1 + exponent) // 2
    spacing = max(binade - 52, -1074)
    shift = exponent - 2 * spacing
    if shift >= 0:
        units_squared = square << shift
    else:
        units_squared = ((square - 1) >> -shift) + 1
    units = math.isqrt(units_squared - 1) + 1
    try:
        return math.ldexp(float(units), spacing)
    except OverflowError:
        return math.inf


def _residual_bounds(
    beta: np.ndarray,
    alpha: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Enclose the source residual, without rounding a shifted prediction."""

    delta = left - right
    offset = beta - target
    lo, hi = _scale_interval(
        np.nextafter(delta, -math.inf), np.nextafter(delta, math.inf), alpha,
    )
    return (
        np.nextafter(lo + np.nextafter(offset, -math.inf), -math.inf),
        np.nextafter(hi + np.nextafter(offset, math.inf), math.inf),
    )


def _scale_interval(
    lo: np.ndarray,
    hi: np.ndarray,
    scale: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    first = lo * scale
    last = hi * scale
    return (
        np.nextafter(np.minimum(first, last), -math.inf),
        np.nextafter(np.maximum(first, last), math.inf),
    )


def _energy_block_lower(
    lo: np.ndarray,
    hi: np.ndarray,
    strength: np.ndarray | float,
) -> Fraction:
    """Bound a disjoint sum of half-weighted squares from below."""

    magnitude = np.maximum(0.0, np.maximum(lo, -hi))
    magnitude[~(np.isfinite(lo) & np.isfinite(hi))] = 0.0
    nonzero = magnitude > 0.0
    if not np.any(nonzero):
        return Fraction(0)

    # Keep even a subnormal square or confidence on the same footing as
    # normal rows. Only the final scalar exponent is applied exactly.
    c, ce = np.frexp(strength)
    r, re = np.frexp(magnitude)
    power = ce + 2 * re
    common = int(np.max(power[nonzero]))
    terms = np.nextafter(np.nextafter(c * r, 0.0) * r, 0.0)
    terms = np.nextafter(_ldexp(terms, power - common), 0.0)
    # Any binary reduction of m nonnegative values inflates by at most
    # (1+u)^m. Its reciprocal is >= 1-m*u. Subnormal additions are exact.
    total = _fraction(np.sum(terms))
    return total * (1 - _UNIT_ROUNDOFF * terms.size) * Fraction(2)**(common - 1)


def _energy_lower_blocks(
    prepared: _PreparedQuadratic,
    weights: np.ndarray,
) -> Iterator[Fraction]:
    """Yield source energy bounds lazily. Omitted blocks contribute zero."""

    for start in range(0, prepared.I.size, _ENERGY_BLOCK_SIZE):
        rows = slice(start, start + _ENERGY_BLOCK_SIZE)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            lo, hi = _residual_bounds(
                prepared.beta[rows], prepared.alpha[rows],
                weights[prepared.I[rows]], weights[prepared.J[rows]],
                prepared.target[rows],
            )
            lower = _energy_block_lower(lo, hi, prepared.strength[rows])
        if lower:
            yield lower
    if prepared.lambda_regularize > 0.0:
        for start in range(0, prepared.n_sites, _ENERGY_BLOCK_SIZE):
            sites = slice(start, start + _ENERGY_BLOCK_SIZE)
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                delta = weights[sites] - prepared.reference[sites]
                lower = _energy_block_lower(
                    np.nextafter(delta, -math.inf),
                    np.nextafter(delta, math.inf),
                    prepared.lambda_regularize,
                )
            if lower:
                yield lower


def _norm_upper(coordinates: np.ndarray) -> float:
    """Round a Euclidean norm of binary64 magnitude bounds outward."""

    scale = float(np.max(coordinates, initial=0.0))
    if not math.isfinite(scale) or scale == 0.0:
        return scale
    with np.errstate(under='ignore'):
        ratios = np.nextafter(coordinates / scale, math.inf)
        squares = np.nextafter(ratios * ratios, math.inf)
    root = math.nextafter(math.sqrt(_positive_sum_upper(squares)), math.inf)
    return math.nextafter(scale * root, math.inf)


def _floating_gradient_norm_upper(
    prepared: _PreparedQuadratic,
    weights: np.ndarray,
    dtype: type = np.float64,
) -> float | None:
    """Enclose the scaled source gradient in binary64 or a wider format."""

    i, j = prepared.I, prepared.J
    n = prepared.n_sites
    w = np.asarray(weights, dtype=dtype)
    alpha = np.asarray(prepared.alpha, dtype=dtype)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        lo, hi = _residual_bounds(
            np.asarray(prepared.beta, dtype=dtype), alpha, w[i], w[j],
            np.asarray(prepared.target, dtype=dtype),
        )
        lo, hi = _scale_interval(lo, hi, alpha)
        lo, hi = _scale_interval(lo, hi, prepared.strength)
        lower = np.zeros(n, dtype=dtype)
        upper = np.zeros(n, dtype=dtype)
        absolute = np.zeros(n, dtype=dtype)
        magnitude = np.maximum(np.abs(lo), np.abs(hi))
        np.add.at(lower, i, lo)
        np.add.at(lower, j, -hi)
        np.add.at(upper, i, hi)
        np.add.at(upper, j, -lo)
        np.add.at(absolute, i, magnitude)
        np.add.at(absolute, j, magnitude)
        degree = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
        if prepared.lambda_regularize > 0.0:
            delta = w - prepared.reference
            lo, hi = _scale_interval(
                np.nextafter(delta, -math.inf), np.nextafter(delta, math.inf),
                prepared.lambda_regularize,
            )
            lower += lo
            upper += hi
            absolute += np.maximum(np.abs(lo), np.abs(hi))
            degree += 1

        # For d rounded additions and unit roundoff u, both the endpoint
        # error and any underestimate of the absolute sum are bounded by
        # gamma_d * sum(abs). Thus 2*d*u times the computed absolute sum
        # covers either endpoint when d*u <= 1/4 (ADR 0007).
        if np.any(degree > 2**51):
            return None
        error = np.nextafter(degree * np.finfo(dtype).eps * absolute, math.inf)
        bounds = np.nextafter(np.maximum(-lower, upper) + error, math.inf)
        if prepared.lambda_regularize == 0.0:
            bounds[prepared.anchor] = 0.0
        scaled = _ldexp(
            bounds, prepared.variable_exponent - 2 * prepared.design_exponent,
        )
        # Binary scaling is exact except at the format limits. Round
        # outward there and again after any narrowing to binary64.
        if dtype is not np.float64:
            scaled = np.nextafter(scaled, math.inf)
        coordinates = np.nextafter(np.asarray(scaled, dtype=np.float64), math.inf)
    if not np.all(np.isfinite(coordinates)):
        return None
    return _norm_upper(coordinates)


def _extended_gradient_norm_upper(
    prepared: _PreparedQuadratic,
    weights: np.ndarray,
) -> float | None:
    """Use only extended binary or binary128, never double-double."""

    info = np.finfo(np.longdouble)
    if info.nmant not in (63, 112) or info.maxexp != 16384 or info.minexp != -16382:
        return None
    return _floating_gradient_norm_upper(prepared, weights, np.longdouble)


def _source_singular_square(
    prepared: _PreparedQuadratic,
    stored_lower: float,
) -> Fraction:
    """Translate the factor's bound to the exact scaled source design."""

    if prepared.lambda_regularize > 0.0:
        power = 2 * (prepared.variable_exponent - prepared.design_exponent)
        return _fraction(prepared.lambda_regularize) * Fraction(2)**power
    # The stored tree coefficients include a rounded square root, a
    # mantissa product and possibly a subnormal power-of-two scaling.
    # Every tree coefficient is >= stored_lower. See ADR 0007.
    source = (
        (_fraction(stored_lower) - Fraction(1, 2**1075))
        * (1 - 2 * _UNIT_ROUNDOFF)
    )
    return source**2


def _gap_certified(
    gradient: float,
    singular_square: Fraction,
    relative_limit: Fraction,
    design_exponent: int,
    energy_lower: Fraction,
) -> bool:
    """Compare exact dyadics, including the scale on the energy side."""

    return (
        energy_lower > 0
        and _fraction(gradient)**2 <= (
            2 * singular_square * relative_limit
            * Fraction(2)**(-2 * design_exponent) * energy_lower
        )
    )


def _checked_candidate(
    prepared: _QuadraticSource, weights: np.ndarray,
) -> np.ndarray:
    """Reject invalid inputs before attempting a proof or a replacement."""
    candidate = np.asarray(require_unmasked(weights, name='weights'), dtype=np.float64)
    if candidate.shape != (prepared.n_sites,) or not np.all(np.isfinite(candidate)):
        raise QuadraticNumericalError(
            'quadratic solve produced non-finite weights or invalid shape'
        )
    if not math.isfinite(_quadratic_objective(prepared, candidate)):
        raise QuadraticNumericalError(
            'quadratic solution has a non-finite authoritative objective'
        )
    return candidate


def _certify(
    prepared: _QuadraticSource,
    factor: _LeastSquaresFactor | None,
    weights: np.ndarray,
    *,
    allow_recovery: bool = True,
    required_mean: float | None = None,
) -> np.ndarray:
    """Certify the source objective on these exact public binary64 values."""

    candidate = _checked_candidate(prepared, weights)
    if isinstance(prepared.lambda_regularize, np.ndarray):
        if _tree_gap_certified(prepared, candidate):
            return candidate
        if _can_use_tiny_exact_oracle(prepared):
            return _exact_certified_candidate(
                prepared, candidate, relative_limit=prepared.relative_limit,
                allow_recovery=allow_recovery, required_mean=None,
            )
        raise QuadraticNumericalError('grounded tree cannot certify quadratic gap')

    assert isinstance(prepared, _PreparedQuadratic) and factor is not None
    blocks = _energy_lower_blocks(prepared, candidate)
    lower = next(blocks, Fraction(0))
    if not lower and _is_exact_zero_objective(prepared, candidate):
        return candidate

    design_square = prepared.design_frobenius_square()
    if design_square <= 0.0 or not math.isfinite(design_square):
        raise QuadraticNumericalError(
            'quadratic design norm cannot be certified'
        )
    stored = factor.smallest_singular_lower_bound
    if stored is None or not math.isfinite(stored) or stored <= 0.0:
        raise QuadraticNumericalError(
            'quadratic forward objective gap cannot be certified because '
            'the factor path has no defensible smallest-singular-value bound'
        )
    singular_square = _source_singular_square(prepared, stored)
    relative_limit = prepared.relative_limit

    def passes(gradient: float, energy: Fraction) -> bool:
        return _gap_certified(
            gradient, singular_square, relative_limit,
            prepared.design_exponent, energy,
        )

    # With L2 this also bounds the component mean direction. Neither a
    # rounded mean excess nor a rounded objective can authorize success.
    best = math.inf
    for estimate in (
        _floating_gradient_norm_upper,
        _extended_gradient_norm_upper,
        _exact_gradient_norm_upper,
    ):
        bound = estimate(prepared, candidate)
        if bound is None or not 0.0 <= bound < best:
            continue
        best = bound
        if passes(best, lower):
            return candidate
        for block in blocks:
            lower += block
            if passes(best, lower):
                return candidate

    if _can_use_tiny_exact_oracle(prepared):
        # This helper already evaluates the entire source energy exactly.
        return _exact_certified_candidate(
            prepared,
            candidate,
            relative_limit=relative_limit,
            allow_recovery=allow_recovery,
            required_mean=required_mean,
        )
    if math.isfinite(best) and _can_accumulate_exactly(prepared):
        exact = _exact_source_energy(prepared, list(map(_fraction, candidate)))
        if passes(best, exact):
            return candidate
    raise QuadraticNumericalError(
        'quadratic candidate failed the forward objective-gap certificate'
    )


@dataclass(slots=True)
class QuadraticWeightSystem:
    """Reusable centered/scaled least-squares system for ADMM weight steps."""

    prepared: _PreparedQuadratic
    factor: _LeastSquaresFactor

    @classmethod
    def build(
        cls,
        I: np.ndarray,
        J: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
        target_hint: np.ndarray,
        row_strength: np.ndarray,
        reference: np.ndarray,
        lambda_regularize: float | np.ndarray,
        *,
        backend: Literal['dense', 'sparse'] = 'dense',
        rhs_hints: Sequence[np.ndarray] = (),
    ) -> QuadraticWeightSystem:
        prepared = _prepare_quadratic(
            I,
            J,
            alpha,
            beta,
            target_hint,
            row_strength,
            reference,
            lambda_regularize,
            rhs_hints=rhs_hints,
        )
        factor = _make_factor(prepared, backend)
        return cls(prepared=prepared, factor=factor)

    def solve(self, target: np.ndarray) -> np.ndarray:
        rhs_parts = self.prepared.rhs_parts_for_target(target)
        unknown = _solve_rhs_parts(self.factor, rhs_parts)
        return self.prepared.weights_from_unknown(unknown)


def _solve_prepared_quadratic(
    prepared: _PreparedQuadratic,
    factor: _LeastSquaresFactor,
    *,
    required_mean: float | None = None,
) -> np.ndarray:
    """Solve one prepared system and apply all output certificates."""

    try:
        unknown = _solve_rhs_parts(factor, prepared.rhs_parts)
        weights = prepared.weights_from_unknown(unknown)
    except (QuadraticNumericalError, FloatingPointError, OverflowError) as exc:
        if isinstance(factor, _NormalEquationFactor):
            raise
        return _recover_failed_design(prepared, exc)
    if required_mean is not None:
        weights = _shift_to_required_mean(weights, required_mean)
    certified = _certify(
        prepared,
        factor,
        weights,
        required_mean=required_mean,
    )
    if (
        required_mean is not None
        and not np.array_equal(certified, weights)
    ):
        certified = _shift_to_required_mean(
            certified,
            required_mean,
        )
        certified = _certify(
            prepared,
            factor,
            certified,
            allow_recovery=False,
            required_mean=required_mean,
        )
    return certified


def _shift_to_required_mean(
    weights: np.ndarray,
    required_mean: float,
) -> np.ndarray:
    """Apply the public uniform mean gauge until its float map is stable."""

    shifted = np.asarray(weights, dtype=np.float64).copy()
    for _ in range(4):
        delta = required_mean - _gauge_mean(shifted)
        with np.errstate(over='ignore'):
            updated = shifted + delta
        if not np.all(np.isfinite(updated)):
            raise QuadraticNumericalError('component gauge produced non-finite weights')
        if np.array_equal(updated, shifted):
            return shifted
        shifted = updated
    return shifted


def _recover_failed_design(
    source: _QuadraticSource, error: Exception,
) -> np.ndarray:
    """A tiny anchored system can be solved even when scaling or QR/LU fails."""
    if not (
        isinstance(source.lambda_regularize, np.ndarray)
        and _can_use_tiny_exact_oracle(source)
    ):
        if isinstance(error, QuadraticNumericalError):
            raise error
        raise QuadraticNumericalError(str(error)) from error
    return _exact_certified_candidate(
        source, None, relative_limit=source.relative_limit,
        allow_recovery=True, required_mean=None,
    )


def solve_quadratic_component(
    I: np.ndarray,
    J: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    reference: np.ndarray,
    lambda_regularize: float | np.ndarray,
    *,
    backend: Literal['dense', 'sparse'],
    required_mean: float | None = None,
) -> np.ndarray:
    """Solve and certify one connected squared-plus-L2 component."""

    if backend == 'sparse':
        _require_scipy_sparse()

    source = _quadratic_source(
        I, J, alpha, beta, target, confidence, reference, lambda_regularize,
    )
    try:
        return _solve_quadratic_source(source, backend, required_mean)
    except (QuadraticNumericalError, FloatingPointError, OverflowError):
        # Only partial anchors need a second search. Preserve the original
        # numerical failure unless an exact source zero is proved.
        if 0 < source.enabled.size < source.n_sites and required_mean is None:
            zero = _zero_objective_candidate(source, recover=True)
            if zero is not None:
                return zero
        raise


def _solve_quadratic_source(
    source: _QuadraticSource,
    backend: Literal['dense', 'sparse'],
    required_mean: float | None,
) -> np.ndarray:
    zero_candidate = _zero_objective_candidate(source)
    if zero_candidate is not None and required_mean is None:
        return zero_candidate

    try:
        prepared = _prepare_design(source)
    except QuadraticNumericalError as exc:
        return _recover_failed_design(source, exc)
    if zero_candidate is not None:
        return _certify(
            prepared,
            _CertificationFactor(prepared),
            _shift_to_required_mean(zero_candidate, required_mean),
            required_mean=required_mean,
        )

    try:
        normal_prepared = prepared
        if (
            backend == 'sparse'
            and not prepared.enabled.size
            and prepared.anchor != 0
        ):
            # SuperLU's sparse normal solve is most reproducible in the
            # historical site-zero gauge.  The authoritative augmented
            # fallback retains the stronger weighted-degree anchor.
            normal_prepared = replace(prepared, anchor=0)
        normal_factor = _make_normal_factor(normal_prepared, backend)
        if normal_factor is not None:
            return _solve_prepared_quadratic(
                normal_prepared,
                normal_factor,
                required_mean=required_mean,
            )
    except (QuadraticNumericalError, FloatingPointError, OverflowError):
        # Normal equations are only a guarded ordinary-system fast path.  The
        # unsquared augmented system remains authoritative whenever assembly,
        # solving, or source-objective certification is doubtful.
        pass

    try:
        factor = _make_factor(prepared, backend)
    except QuadraticNumericalError as exc:
        return _recover_failed_design(source, exc)
    return _solve_prepared_quadratic(
        prepared,
        factor,
        required_mean=required_mean,
    )


def certify_quadratic_component_candidate(
    I: np.ndarray,
    J: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    reference: np.ndarray,
    lambda_regularize: float | np.ndarray,
    weights: np.ndarray,
    *,
    backend: Literal['dense', 'sparse'],
    allow_recovery: bool = True,
    required_mean: float | None = None,
) -> np.ndarray:
    """Certify a final binary64 candidate against the source quadratic."""

    if backend == 'sparse':
        _require_scipy_sparse()
    source = _quadratic_source(
        I, J, alpha, beta, target, confidence, reference, lambda_regularize,
    )
    try:
        if isinstance(source.lambda_regularize, np.ndarray):
            # The tree proof is independent of the rounded design.
            return _certify(source, None, weights, allow_recovery=allow_recovery)
        prepared = _prepare_design(source)
        if not prepared.enabled.size and prepared.anchor != 0:
            # Final certification uses the public site-zero gauge.
            prepared = replace(prepared, anchor=0)
        return _certify(
            prepared, _CertificationFactor(prepared), weights,
            allow_recovery=allow_recovery, required_mean=required_mean,
        )
    except QuadraticNumericalError:
        # A scale failure in the auxiliary certification design cannot
        # invalidate an exact proof on the supplied binary64 values.
        current = _checked_candidate(source, weights)
        if _is_exact_zero_objective(source, current):
            return current
        # A converged ADMM iterate may miss an attainable zero by one bit.
        # Search only on the original loss rows, never on a weight-step RHS.
        if not allow_recovery:
            raise
        zero = _zero_objective_candidate(source, recover=True)
        if zero is None:
            raise
        if required_mean is not None:
            zero = _shift_to_required_mean(zero, required_mean)
            if not _is_exact_zero_objective(source, zero):
                raise
        return _checked_candidate(source, zero)


__all__ = [
    'QuadraticNumericalError',
    'QuadraticWeightSystem',
    'certify_quadratic_component_candidate',
    'solve_quadratic_component',
]
