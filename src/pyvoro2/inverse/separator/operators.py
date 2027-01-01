"""Public graph and quadratic-operator views for separator problems."""

from __future__ import annotations

from dataclasses import InitVar, KW_ONLY, dataclass, field, fields
import math
import sys

import numpy as np

from ..._internal.inputs import coerce_finite_vector
from ..._internal.validation import require_string, require_unmasked
from ._availability import _check_fields
from ._identity import _hide_reconstruction
from .model import (
    L2Regularization, _check_site_state, _free_components, _site_fields,
    _site_strengths,
)
from ._numerics import (
    _can_multiply,
    _can_subtract,
    _direct_product,
    _stable_scaled_difference_scalar,
)
from .types import (
    _restore_fields, ConnectivityDiagnostics, ConstraintGraphDiagnostics,
    PowerFitBounds,
)


def _scipy_sparse():
    """Import and return ``scipy.sparse`` only for an explicit conversion."""

    try:
        from scipy import sparse
    except ImportError as exc:
        raise ImportError(
            'SciPy is required for sparse separator-operator conversion; '
            'install scipy or use the dense NumPy conversion instead'
        ) from exc
    return sparse


def _vector(value: np.ndarray, n_sites: int, *, name: str) -> np.ndarray:
    return coerce_finite_vector(value, name=name, n=n_sites)


@dataclass(frozen=True, slots=True)
class SeparatorObservationGraphView:
    """Oriented multigraph and row data of a separator-fit problem.

    Obtain this provisional view from
    :attr:`SeparatorFitProblem.observation_graph`.  Each observation is one
    distinct edge column, including zero-confidence rows, repeated rows, and
    different periodic images of the same site pair.  The incidence column is
    ``+1`` at ``site_i`` and ``-1`` at ``site_j``.

    Array fields share the read-only arrays owned by the problem or its
    resolved observations, except for the derived read-only
    ``informative_mask``.
    """

    n_sites: int
    site_i: np.ndarray
    site_j: np.ndarray
    observation_indices: np.ndarray
    requested_shifts: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    z_obs: np.ndarray
    rho: np.ndarray
    informative_mask: np.ndarray
    connectivity: ConnectivityDiagnostics
    # Share the problem's read-only operand. A standalone graph built with
    # only the original fields can apply only its supplied coefficients.
    _confidence: np.ndarray | None = field(
        default=None, kw_only=True, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        # Keep buffer access and matrix-free arithmetic on the same storage
        # even if a caller changes a complete mask after construction.
        _check_fields(self, initializing=True)

    def _check_buffers(self) -> None:
        # Construction strips complete masks. Only a restored wrapper can
        # hide a value here. Never walk the edges to validate a matvec.
        for name in ('n_sites', 'site_i', 'site_j', 'alpha', 'rho', '_confidence'):
            value = getattr(self, name, None)
            if isinstance(value, np.ma.MaskedArray):
                require_unmasked(value, name=name)

    @property
    def n_observations(self) -> int:
        """Number of observation rows and incidence columns."""

        return int(self.site_i.shape[0])

    @property
    def implied_difference_targets(self) -> np.ndarray:
        """Alias for the implied targets ``z_obs``."""

        return self.z_obs

    @property
    def effective_edge_weights(self) -> np.ndarray:
        """Alias for ``rho = confidence * alpha**2``."""

        return self.rho

    @property
    def informative_graph(self) -> ConstraintGraphDiagnostics:
        """Connectivity induced only by positive-confidence rows."""

        return self.connectivity.effective_graph

    @property
    def informative_components(self) -> tuple[tuple[int, ...], ...]:
        """Informative connected components, including isolated sites."""

        return self.informative_graph.connected_components

    @property
    def isolated_sites(self) -> tuple[int, ...]:
        """Sites isolated in the informative observation graph."""

        return self.informative_graph.isolated_points

    @property
    def relative_component_offsets_identified_by_data(self) -> bool:
        """Whether informative data connect all sites into one component."""

        return bool(self.connectivity.candidate_offsets_identified_by_data)

    @property
    def global_geometric_gauge_identified_by_data(self) -> bool:
        """Always false for separator observations of weight differences."""

        return False

    def incidence_dense(self) -> np.ndarray:
        """Return the oriented incidence matrix as a dense NumPy array.

        The result has shape ``(n_sites, n_observations)``.  Column ``r`` is
        ``+1`` at ``site_i[r]`` and ``-1`` at ``site_j[r]``, so
        ``B.T @ weights == weights[site_i] - weights[site_j]``.
        """

        self._check_buffers()
        incidence = np.zeros(
            (int(self.n_sites), self.n_observations),
            dtype=np.float64,
        )
        columns = np.arange(self.n_observations, dtype=np.int64)
        np.add.at(incidence, (self.site_i, columns), 1.0)
        np.add.at(incidence, (self.site_j, columns), -1.0)
        return incidence

    def incidence_sparse(self, *, format: str = 'csr') -> object:
        """Return the incidence matrix in a requested SciPy sparse format.

        SciPy is imported lazily and remains optional.  The sparse storage
        format is a conversion choice, not part of the mathematical contract.
        """

        self._check_buffers()
        format = require_string(format, name='format')
        sparse = _scipy_sparse()
        columns = np.arange(self.n_observations, dtype=np.int64)
        rows = np.concatenate((self.site_i, self.site_j))
        column_indices = np.concatenate((columns, columns))
        data = np.concatenate(
            (
                np.ones(self.n_observations, dtype=np.float64),
                -np.ones(self.n_observations, dtype=np.float64),
            )
        )
        incidence = sparse.coo_matrix(
            (data, (rows, column_indices)),
            shape=(int(self.n_sites), self.n_observations),
            dtype=np.float64,
        )
        return incidence.asformat(format)


# Every finite binary64 is a multiple of 2**-1074. An expanded site term
# contains at most four factors (confidence, slope twice, vector entry).
_MATVEC_BITS = 4 * 1074
_MATVEC_DENOMINATOR = 1 << _MATVEC_BITS


def _product_units(*factors: float) -> int:
    """Express a product exactly on the common grid, without rounding it."""

    units = 1
    shift = _MATVEC_BITS
    for factor in factors:
        numerator, denominator = float(factor).as_integer_ratio()
        units *= numerator
        shift -= denominator.bit_length() - 1
    return units << shift


def _weighted_contrast_units(c: float, alpha: float, x: float, y: float) -> int:
    """Return c * alpha**2 * (x - y) in exact integer units."""

    xn, xd = x.as_integer_ratio()
    yn, yd = y.as_integer_ratio()
    dx, dy = xd.bit_length(), yd.bit_length()
    d = dx if dx > dy else dy
    delta = (xn << (d - dx)) - (yn << (d - dy))
    cn, cd = c.as_integer_ratio()
    an, ad = alpha.as_integer_ratio()
    # Each bit length exceeds its denominator exponent by one, so the
    # aligned difference has denominator 2**(d - 1). The four exponents
    # are each at most 1074, leaving a nonnegative shift onto the grid.
    shift = _MATVEC_BITS + 4 - d - cd.bit_length() - 2 * ad.bit_length()
    return (cn * an * an * delta) << shift


def _scalar_view(array: np.ndarray, dtype: type) -> memoryview:
    """Read Python scalars directly, including from strided read-only arrays."""

    # memoryview indexing needs a native format. Normalize byte order,
    # width and alignment only when necessary, without making Python lists.
    return memoryview(np.require(array, dtype=dtype, requirements=['A']))


def _repair_matvec(
    result: np.ndarray,
    sites: np.ndarray,
    graph: SeparatorObservationGraphView,
    factors: tuple[np.ndarray, ...],
    active: np.ndarray,
    value: np.ndarray,
    strength: np.ndarray | None,
) -> None:
    """Rebuild each affected coordinate from all its original incident terms."""

    keys = memoryview(np.flatnonzero(sites))
    values = _scalar_view(value, np.float64)
    totals = dict.fromkeys(keys, 0)
    if strength is not None:
        diagonal = _scalar_view(strength, np.float64)
        for k in keys:
            if diagonal[k] > 0.:
                totals[k] = _product_units(diagonal[k], values[k])
    nonfinite: dict[int, float] = {}
    i, j = graph.site_i, graph.site_j
    rows = np.flatnonzero(active & (sites[i] | sites[j]))
    left, right = _scalar_view(i, np.intp), _scalar_view(j, np.intp)
    coefficients = _scalar_view(factors[0], np.float64)
    slopes = _scalar_view(factors[1], np.float64) if len(factors) > 1 else None
    for row in memoryview(rows):
        a, b = left[row], right[row]
        x, y = values[a], values[b]
        c = coefficients[row]
        alpha = slopes[row] if slopes is not None else None
        if not math.isfinite(c) or (alpha is not None and not math.isfinite(alpha)):
            # A working slope can itself be infinite. Retain the sign of
            # the contrast without subtracting two infinite products.
            q = _stable_scaled_difference_scalar(x, y, *(f[row] for f in factors))
            nonfinite[a] = nonfinite.get(a, 0.0) + q
            nonfinite[b] = nonfinite.get(b, 0.0) - q
            continue
        if alpha is None:  # Standalone graph with only a supplied rho.
            term = _product_units(c, x) - _product_units(c, y)
        else:
            term = _weighted_contrast_units(c, alpha, x, y)
        if a in totals:
            totals[a] += term
        if b in totals:
            totals[b] -= term
    for k, total in totals.items():
        if k in nonfinite:
            result[k] = nonfinite[k]
            continue
        try:
            result[k] = total / _MATVEC_DENOMINATOR
        except OverflowError:
            result[k] = -math.inf if total < 0 else math.inf


def _matvec(
    graph: SeparatorObservationGraphView, vector: np.ndarray,
    strength: np.ndarray | None,
) -> np.ndarray:
    """Apply the signed incidence sum and optional diagonal in one pass."""

    graph._check_buffers()
    require_unmasked(strength, name='regularization_strength')
    n = int(graph.n_sites)
    value = _vector(vector, n, name='vector')
    i, j = graph.site_i, graph.site_j
    left, right = value[i], value[j]
    # Older serialized graphs also lack the source operand.
    confidence = getattr(graph, '_confidence', None)
    factors = (graph.rho,) if confidence is None else (
        confidence, graph.alpha, graph.alpha,
    )
    active = (factors[0] != 0.0) & (left != right)
    safe = _can_subtract(left, right)
    contrast = np.zeros_like(left)
    np.subtract(left, right, out=contrast, where=active & safe)
    # Check every multiplication prefix, including subnormal curvature.
    edge, direct = _direct_product((*factors, contrast))

    # Leave room for every partial sum and the 64-fold error comparison.
    # Unsafe entries are omitted only from the provisional vectorized sum.
    limit = sys.float_info.max / (128 * (i.size + 1))
    safe &= direct & (np.abs(edge) <= limit)
    edge[~safe] = 0.0
    risky = active & ~safe
    repair = np.zeros(n, dtype=bool)
    repair[i[risky]] = repair[j[risky]] = True
    diagonal = np.zeros_like(value)
    if strength is not None:
        safe = _can_multiply(value, strength)
        np.multiply(value, strength, out=diagonal, where=safe & (strength > 0.))
        safe &= np.abs(diagonal) <= limit
        diagonal[~safe] = 0.0
        repair |= ~safe

    # Split by sign to measure cancellation in the complete site expression.
    pos, neg = np.maximum(edge, 0.0), np.maximum(-edge, 0.0)
    positive = (
        np.bincount(i, weights=pos, minlength=n)
        + np.bincount(j, weights=neg, minlength=n)
        + np.maximum(diagonal, 0.0)
    )
    negative = (
        np.bincount(j, weights=pos, minlength=n)
        + np.bincount(i, weights=neg, minlength=n)
        + np.maximum(-diagonal, 0.0)
    )
    result = positive - negative
    magnitude = np.abs(result)
    # Include the lowest normal bin in case rounding crossed the boundary.
    repair |= (magnitude > 0.0) & (magnitude < 2 * sys.float_info.min)

    # At degree d >= 1, each term sees at most four edge operations and
    # d additions including L2. With unit roundoff eps/2, (d+2)*eps covers
    # this error. Compare to ADR 0007's 64*eps after cancelling eps to
    # avoid underflow. At d+2 >= 64 every mixed sum qualifies.
    degree = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    repair |= (positive > 0.0) & (negative > 0.0) & (
        np.minimum(degree + 2, 64) * (positive + negative) >= 64 * magnitude
    )
    if np.any(repair):
        _repair_matvec(result, repair, graph, factors, active, value, strength)
    return result


# A finite matrix sum is numerator / 2**exponent. Keep each denominator
# local to its entry so ordinary sparse graphs need only small integers.
# None marks an unresolved nonfinite contribution.
_Entry = tuple[int, int] | None


def _coefficient(c: float, alpha: float | None = None) -> _Entry:
    """Use a supplied scalar directly, or multiply by the working slope squared."""

    if c == 0.0 or alpha == 0.0:
        return (0, 0)
    if not math.isfinite(c) or (alpha is not None and not math.isfinite(alpha)):
        return None
    numerator, denominator = c.as_integer_ratio()
    exponent = denominator.bit_length() - 1
    if alpha is not None:
        a, d = alpha.as_integer_ratio()
        numerator *= a * a
        exponent += 2 * (d.bit_length() - 1)
    return numerator, exponent


def _add_entry(x: _Entry, y: _Entry) -> _Entry:
    """Align the two power-of-two denominators before adding numerators."""

    if x is None or y is None:
        return None
    a, d = x
    b, e = y
    if d >= e:
        return a + (b << (d - e)), d
    return (a << (e - d)) + b, e


def _pair_weights(
    graph: SeparatorObservationGraphView,
) -> dict[tuple[int, int], _Entry]:
    """Sum exact coefficients by unordered pair without changing graph rows."""

    left = _scalar_view(graph.site_i, np.intp)
    right = _scalar_view(graph.site_j, np.intp)
    confidence = getattr(graph, '_confidence', None)
    if confidence is None:
        coefficients = _scalar_view(graph.rho, np.float64)
        slopes = None
    else:
        coefficients = _scalar_view(confidence, np.float64)
        slopes = _scalar_view(graph.alpha, np.float64)

    pairs: dict[tuple[int, int], _Entry] = {}
    for row, (i, j, c) in enumerate(zip(left, right, coefficients, strict=True)):
        if i == j or c == 0.0:
            continue
        key = (i, j) if i < j else (j, i)
        weight = _coefficient(c, slopes[row] if slopes is not None else None)
        if key in pairs:
            weight = _add_entry(pairs[key], weight)
        pairs[key] = weight
    return pairs


def _matrix_entries(
    graph: SeparatorObservationGraphView, strength: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble L (strength absent) or A (including zero L2) in coordinates."""

    graph._check_buffers()
    require_unmasked(strength, name='regularization_strength')
    n = int(graph.n_sites)
    pairs = _pair_weights(graph)
    diagonal = (
        [_coefficient(0.)] * n if strength is None
        else [_coefficient(x) for x in _scalar_view(strength, np.float64)]
    )
    size = n + 2 * len(pairs)
    rows = memoryview(np.empty(size, dtype=np.intp))
    cols = memoryview(np.empty(size, dtype=np.intp))
    data = memoryview(np.empty(size, dtype=np.float64))
    failure: tuple[int, int, str] | None = None

    def rounded(i: int, j: int, total: _Entry) -> float | None:
        nonlocal failure
        if total is None:
            reason = 'has a nonfinite contribution'
        else:
            numerator, exponent = total
            try:
                value = numerator / (1 << exponent)
            except OverflowError:
                reason = 'would overflow binary64'
            else:
                if value or not numerator:
                    return value
                reason = 'would underflow to zero in binary64'
        # By symmetry the first failure is in the upper triangle. Track
        # its row-major index without sorting the sparse entries.
        if failure is None or (i, j) < failure[:2]:
            failure = i, j, reason
        return None

    count = 0
    for (i, j), weight in pairs.items():
        # Both endpoints receive the exact pair sum. Negation is exact,
        # so the two off-diagonal entries share a single rounding.
        diagonal[i] = _add_entry(diagonal[i], weight)
        diagonal[j] = _add_entry(diagonal[j], weight)
        value = rounded(i, j, weight)
        if value:
            rows[count], cols[count], data[count] = i, j, -value
            rows[count + 1], cols[count + 1], data[count + 1] = j, i, -value
            count += 2
    for i, total in enumerate(diagonal):
        value = rounded(i, i, total)
        if value:
            rows[count], cols[count], data[count] = i, i, value
            count += 1

    if failure is not None:
        i, j, reason = failure
        if strength is None:
            name, method = 'L', 'observation_laplacian_matvec'
        else:
            name, method = 'A', 'regularized_normal_matvec'
        raise FloatingPointError(
            f'{name} entry ({i}, {j}) {reason}. Try {method} for a product.'
        )
    return rows.obj[:count], cols.obj[:count], data.obj[:count]


def _dense_matrix(
    graph: SeparatorObservationGraphView, strength: np.ndarray | None = None,
) -> np.ndarray:
    rows, cols, data = _matrix_entries(graph, strength)
    n = int(graph.n_sites)
    matrix = np.zeros((n, n), dtype=np.float64)
    matrix[rows, cols] = data
    return matrix


def _sparse_matrix(
    graph: SeparatorObservationGraphView, format: str,
    strength: np.ndarray | None = None,
) -> object:
    format = require_string(format, name='format')
    sparse = _scipy_sparse()
    rows, cols, data = _matrix_entries(graph, strength)
    n = int(graph.n_sites)
    return sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).asformat(format)


class _SiteOrigin:
    __slots__ = ('_site_origin',)


class _SiteInit:
    """Carry the problem's site evidence through dataclass replacement."""

    def __get__(self, instance, owner=None):
        return getattr(instance, '_site_origin', None)


@_hide_reconstruction('_site_init')
@dataclass(frozen=True, slots=True)
class SeparatorQuadraticOperatorView(_SiteOrigin):
    """Least-squares normal operator for a quadratic separator problem.

    Obtain this provisional view from
    :attr:`SeparatorFitProblem.quadratic_operator`.  It is available only for
    ``SquaredLoss`` with no positive-strength scalar penalties.  A
    zero-strength penalty is absent from the objective.  Hard restrictions may
    still be present; in that case the matrices describe the quadratic
    objective while ``SeparatorFitProblem.bounds`` separately defines
    feasibility, and the unconstrained normal equation need not hold at a
    constrained optimum.

    For site strengths ``s`` (expanding a scalar), L2 adds ``diag(s)`` to
    the normal matrix and ``s * regularization_reference`` to the RHS.
    Explicit matrices sum each entry exactly from confidence and the stored
    slope, then round once to binary64. Standalone graphs without confidence
    use the supplied ``rho`` instead. A failed conversion identifies the first
    offending zero-based entry in row-major order and the matching product.
    """

    observation_graph: SeparatorObservationGraphView
    observation_rhs: np.ndarray
    regularized_normal_rhs: np.ndarray
    regularization_strength: float | np.ndarray
    regularization_reference: np.ndarray
    bounds: PowerFitBounds
    has_hard_constraints: bool
    _: KW_ONLY
    _site_init: InitVar[L2Regularization | None] = _SiteInit()

    def __post_init__(self, _site_init) -> None:
        _check_fields(self, initializing=True)
        if isinstance(self.observation_graph, SeparatorObservationGraphView):
            _check_fields(self.observation_graph)
        if isinstance(self.bounds, PowerFitBounds):
            _check_fields(self.bounds)
        # Re-enter the same immutable storage on direct construction,
        # replacement and recovery from NumPy pickle buffers.
        sites = _site_fields(
            _site_init, self.regularization_strength, self.regularization_reference,
            self.observation_graph.n_sites,
        )
        object.__setattr__(self, 'regularization_reference', sites.reference)
        object.__setattr__(self, 'regularization_strength', sites.strength)
        object.__setattr__(self, '_site_origin', sites)

    def _check_sites(self) -> None:
        self._site_origin._check_projection(
            self.regularization_strength, self.regularization_reference,
            self.observation_graph.n_sites,
        )

    @property
    def _strengths(self) -> np.ndarray:
        self._check_sites()
        return _site_strengths(
            self.regularization_strength, self.observation_graph.n_sites,
        )

    @property
    def represents_full_quadratic_objective(self) -> bool:
        """Whether this view represents every smooth objective term."""

        return True

    @property
    def normal_equations_characterize_fit(self) -> bool:
        """Whether an unconstrained solver result must satisfy ``A @ w == b``."""

        return not self.has_hard_constraints

    @property
    def observation_nullity(self) -> int:
        """Nullity of the observation Laplacian."""

        return int(self.observation_graph.informative_graph.n_components)

    @property
    def regularized_normal_nullity(self) -> int:
        """Number of informative components without an anchor, including isolates.

        This mathematical nullity can differ from that of a rounded matrix.
        """

        return len(_free_components(
            self.observation_graph.informative_components, self._strengths,
        ))

    @property
    def component_alignment_policy(self) -> str:
        """Policy used by the current solver for free component offsets."""

        return self.observation_graph.connectivity.gauge_policy

    @property
    def relative_component_offsets_identified_by_data(self) -> bool:
        """Whether separator data connect every site component."""

        return (
            self.observation_graph.relative_component_offsets_identified_by_data
        )

    @property
    def regularization_removes_observation_nullspace(self) -> bool:
        """Whether positive L2 regularization removes Laplacian null modes."""

        return self.observation_nullity > 0 and self.regularized_normal_nullity == 0

    def observation_laplacian_matvec(self, vector: np.ndarray) -> np.ndarray:
        """Apply ``L_obs = B @ diag(rho) @ B.T`` without forming a matrix.

        Problem-owned views retain the confidence and working slope even
        when the corresponding binary64 ``rho`` overflows or rounds to zero.
        Opposite infinite contributions at a site can produce NaN.
        """

        return _matvec(self.observation_graph, vector, None)

    def regularized_normal_matvec(self, vector: np.ndarray) -> np.ndarray:
        """Apply ``A = L_obs + diag(s)`` for the expanded site strengths.

        Include the diagonal in each site sum before final range rounding.
        The regularization reference contributes only to the right-hand side.
        Opposite infinite contributions at a site can produce NaN.
        """

        return _matvec(
            self.observation_graph, vector, self._strengths,
        )

    def observation_laplacian_dense(self) -> np.ndarray:
        """Return the NumPy observation Laplacian with once-rounded entries.

        Raise ``FloatingPointError`` for a nonfinite contribution or a nonzero
        entry that rounds to zero or infinity. For a product, try
        ``observation_laplacian_matvec``.
        """

        return _dense_matrix(self.observation_graph)

    def regularized_normal_matrix_dense(self) -> np.ndarray:
        """Return the NumPy normal matrix, including L2 before rounding.

        Raise ``FloatingPointError`` for a nonfinite contribution or a nonzero
        entry that rounds to zero or infinity. For a product, try
        ``regularized_normal_matvec``.
        """

        return _dense_matrix(self.observation_graph, self._strengths)

    def observation_laplacian_sparse(self, *, format: str = 'csr') -> object:
        """Return the observation Laplacian in the requested SciPy format.

        Use the same entry rounding and ``FloatingPointError`` conditions as
        ``observation_laplacian_dense``. For a product, try
        ``observation_laplacian_matvec``.
        """

        return _sparse_matrix(self.observation_graph, format)

    def regularized_normal_matrix_sparse(
        self,
        *,
        format: str = 'csr',
    ) -> object:
        """Return the normal matrix in the requested SciPy format.

        Include L2 before rounding, with the same ``FloatingPointError``
        conditions as ``regularized_normal_matrix_dense``. For a product, try
        ``regularized_normal_matvec``.
        """

        return _sparse_matrix(
            self.observation_graph, format, self._strengths,
        )


def _operator_getstate(op):
    op._check_sites()
    return [getattr(op, f.name) for f in fields(op)] + [op._site_origin]


def _operator_setstate(op, state):
    # Field-only states enter the same validation as standalone operators.
    n = len(fields(op))
    if len(state) not in (n, n + 1):
        raise ValueError('invalid quadratic operator state')
    _check_site_state(op, state)
    op.__init__(*state[:n], _site_init=None if len(state) == n else state[n])


# Python 3.10 installs default state hooks during dataclass decoration.
SeparatorObservationGraphView.__setstate__ = _restore_fields
SeparatorQuadraticOperatorView.__getstate__ = _operator_getstate
SeparatorQuadraticOperatorView.__setstate__ = _operator_setstate


__all__ = [
    'SeparatorObservationGraphView',
    'SeparatorQuadraticOperatorView',
]
