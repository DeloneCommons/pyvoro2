"""Descriptive separator arithmetic on source rows and one evaluated vector.

This module supplies no coefficients, predictions or success decisions to a
solver. The ordinary box proves range for all columns and reductions at once.
Only the exceptional rows (or a genuinely ambiguous sum) need exact inputs.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from decimal import Context, Decimal
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..._internal.validation import require_unmasked
from ._identity import (
    _observation_identity,
    _require_intact_observations,
    _source_identity,
)
from ._numerics import (
    _stable_affine_residual,
    _two_product_error,
    _two_sum,
)
from .constraints import SeparatorObservations


_REASON = 'out_of_binary64_range'
_MAX = Fraction.from_float(sys.float_info.max)
_MAX_SQUARE = _MAX**2
_EDGE_COLUMNS = ('alpha', 'beta', 'z_obs', 'edge_weight', 'z_fit', 'residual')
_EDGE_SUMMARIES = ('weighted_l2', 'weighted_rmse', 'rmse', 'mae')
_FIT_COLUMNS = ('predicted', 'predicted_fraction', 'predicted_position', 'residuals')
_FIT_SUMMARIES = ('rms_residual', 'max_residual')


def _immutable_array(values, dtype=None) -> np.ndarray:
    """Own contiguous immutable storage, including through setflags()."""

    array = np.asarray(values, dtype=dtype)
    base = array
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, bytes) and array.flags.c_contiguous:
        return array
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, eq=False)
class _Diagnostics:
    """Single snapshot shared by the fit, views and algebraic projection."""

    observations: SeparatorObservations
    weights: np.ndarray | None
    values: Mapping[str, np.ndarray | float | None] = field(init=False)
    masks: Mapping[str, np.ndarray] = field(init=False)
    missing: tuple[str, ...] = field(init=False)
    _identity: object = field(init=False)
    _source: object = field(init=False)

    def __post_init__(self):
        if self.weights is not None:
            require_unmasked(self.weights, name='weights')
            weights = _immutable_array(self.weights, np.float64)
            if weights.shape != (self.observations.n_points,) or not np.all(
                np.isfinite(weights)
            ):
                raise ValueError('invalid separator diagnostic weights')
            object.__setattr__(self, 'weights', weights)
        values, masks, missing = _calculate(self.observations, self.weights)
        object.__setattr__(self, 'values', MappingProxyType(values))
        object.__setattr__(self, 'masks', MappingProxyType(masks))
        object.__setattr__(self, 'missing', missing)
        object.__setattr__(self, '_identity', _observation_identity(self.observations))
        object.__setattr__(self, '_source', _source_identity(self.observations))

    def check_origin(self):
        # Unbound observations may acquire their first validated source later.
        if self._identity != _observation_identity(self.observations) or (
            self._source is not None
            and self._source != _source_identity(self.observations)
        ):
            raise ValueError('stale separator diagnostic origin')

    def __reduce__(self):
        # Rebuild the proof and immutable storage from its actual operands.
        self.check_origin()
        return type(self), (self.observations, self.weights)


def _ordinary(*arrays: np.ndarray) -> np.ndarray:
    """Prove a broad common range without forming products or differences.

    Nonzero inputs in [2^-100, 2^100] in magnitude are multiples of
    2^-152. Affine expressions are on a 2^-304 grid with magnitude < 2^202.
    Nonzero q has magnitude at least 2^-404 by division by alpha and
    |q| <= |(t-beta)/alpha| + |wi| + |wj| < 2^202. Thus every nonzero
    square and confidence-weighted square lies between 2^-808 and 2^504.
    Even 2^63 rows fit, and division by their count remains normal.
    """

    safe = np.ones(arrays[0].shape, dtype=bool)
    for array in arrays:
        absolute = np.abs(array)
        safe &= (absolute == 0.) | ((absolute >= 2.**-100) & (absolute <= 2.**100))
    return safe


def _affine(beta, alpha, left, right, target):
    """Keep the usual rounding except in severely cancelling ordinary rows."""

    # Inside the box all six terms of the exact expansion are safe, as
    # are all their partial sums. A deliberately wide guard (2^-20 times
    # the largest term, versus < 8 eps times their sum for forward error)
    # includes every possible zero and the scalar cancellation fallback.
    target = np.broadcast_to(target, beta.shape)
    p, q = alpha * left, -alpha * right
    scale = np.maximum.reduce((np.abs(beta), np.abs(p), np.abs(q), np.abs(target)))
    cancel = np.abs(beta + p + q - target) <= 2.**-20 * scale
    result = _stable_affine_residual(beta, alpha, left, right, target, active=~cancel)
    if np.any(cancel):
        # Grow a nonoverlapping expansion in increasing magnitude. Each
        # two-sum keeps its exact low part. Only the final estimate rounds,
        # so a vanishing estimate certifies zero even in a batch of near fits.
        partials = []
        for term in (
            beta[cancel], p[cancel], q[cancel], -target[cancel],
            _two_product_error(alpha[cancel], left[cancel], p[cancel]),
            _two_product_error(-alpha[cancel], right[cancel], q[cancel]),
        ):
            for k, part in enumerate(partials):
                term, partials[k] = _two_sum(term, part)
            partials.append(term)
        result[cancel] = sum(partials)
    return result


def _ordinary_rows(obs, weights, rows, fraction, position):
    """Evaluate only admitted lanes. All quantities here are in range."""

    a, b = fraction[rows], position[rows]
    half = np.full(a.shape, .5)
    midpoint = .5 * obs.distance[rows]
    alpha, beta = (a, half) if obs.measurement == 'fraction' else (b, midpoint)
    target = obs.target[rows]
    values = {
        'alpha': alpha, 'beta': beta, 'z_obs': (target - beta) / alpha,
        'edge_weight': obs.confidence[rows] * alpha * alpha,
    }
    if weights is not None:
        left, right = weights[obs.i[rows]], weights[obs.j[rows]]
        values['z_fit'] = left - right
        values['predicted_fraction'] = _affine(half, a, left, right, 0.)
        values['predicted_position'] = _affine(midpoint, b, left, right, 0.)
        values['predicted'] = values['predicted_' + obs.measurement]
        r = _affine(beta, alpha, left, right, target)
        values['residuals'] = r
        # q = -r/alpha. The complete affine numerator retains cancellation
        # lost by subtracting separately rounded z_obs and z_fit. The box
        # excludes underflow and overflow of the numerator and quotient.
        values['residual'] = -r / alpha
    return values


def _slope(distance):
    """Round the descriptive quotient once, including at the subnormal end."""

    # One binary64 division is safe for exact quotients in [2^-1022, 2^1023].
    # Scaling a rounded mantissa down to a subnormal can round it again.
    normal = (distance >= 2.**-1024) & (distance <= 2.**1021)
    slope = np.empty_like(distance)
    np.divide(.5, distance, out=slope, where=normal)
    for k in np.flatnonzero(~normal):
        ratio = Fraction(1, 2) / Fraction.from_float(float(distance[k]))
        slope[k] = math.inf if ratio > _MAX else float(ratio)
    return slope


def _ratio(coefficient, distance) -> Fraction:
    """Use only the canonical coefficient, or prove overflow from geometry."""

    if math.isfinite(coefficient):
        return Fraction.from_float(float(coefficient))
    ratio = Fraction(1, 2) / Fraction.from_float(float(distance))
    if coefficient != math.inf or ratio <= _MAX:
        raise ValueError('inconsistent separator diagnostic coefficient')
    return ratio


def _exact_row(obs, weights, k, fraction, position):
    """Evaluate every field before any conversion to binary64."""

    a = _ratio(fraction[k], obs.distance2[k])
    b = _ratio(position[k], obs.distance[k])
    half = Fraction(1, 2)
    midpoint = Fraction.from_float(float(.5 * obs.distance[k]))
    alpha, beta = (a, half) if obs.measurement == 'fraction' else (b, midpoint)
    target = Fraction.from_float(float(obs.target[k]))
    confidence = Fraction.from_float(float(obs.confidence[k]))
    z = (target - beta) / alpha
    values = {
        'alpha': alpha, 'beta': beta, 'z_obs': z, 'edge_weight': confidence * alpha**2,
    }
    if weights is not None:
        left = Fraction.from_float(float(weights[obs.i[k]]))
        right = Fraction.from_float(float(weights[obs.j[k]]))
        values['z_fit'] = left - right
        values['residual'] = z - left + right
        values['predicted_fraction'] = half + a * (left - right)
        values['predicted_position'] = midpoint + b * (left - right)
        values['predicted'] = values['predicted_' + obs.measurement]
        values['residuals'] = values['predicted'] - target
    return values


def _terms(row, confidence):
    r, q = row['residuals'], row['residual']
    return r*r, confidence * r*r, q*q, abs(q)


def _root(value: Fraction) -> float:
    """Take a finite root without requiring the radicand to fit binary64."""

    context = Context(prec=80)
    ratio = context.divide(Decimal(value.numerator), Decimal(value.denominator))
    return float(context.sqrt(ratio))


def _summaries(obs, weights, safe, ordinary, exceptional, fraction, position):
    """Decide each reduction separately before its final rounding."""

    n = obs.n_constraints
    if n == 0:
        return dict.fromkeys(_FIT_SUMMARIES + _EDGE_SUMMARIES, 0.)
    r = ordinary['residuals']
    q = ordinary['residual']
    c = obs.confidence[safe]
    maximum = float(np.max(np.abs(r), initial=0.))
    # The ordinary box proves even the smallest nonzero squared term
    # divided by n stays normal and the largest possible sum fits. Use the
    # same contiguous NumPy reductions on replay, independent of BLAS threads.
    rr = float(np.sum(r * r))
    qq = float(np.sum(q * q))
    weighted = float(np.sum(c * r * r))
    if not exceptional:
        return {
            'rms_residual': math.sqrt(rr / n), 'max_residual': maximum,
            'weighted_l2': math.sqrt(weighted),
            'weighted_rmse': math.sqrt(weighted / n),
            'rmse': math.sqrt(qq / n), 'mae': float(np.mean(np.abs(q))),
        }

    sums = [Fraction() for _ in range(4)]
    for k, row in exceptional.items():
        terms = _terms(row, Fraction.from_float(float(obs.confidence[k])))
        for j, term in enumerate(terms):
            sums[j] += term
        maximum = max(maximum, abs(row['residuals']))

    # A safe row contributes < 2^504 to every sum. If that whole
    # allowance cannot reach the threshold, the ordinary subtotal affects
    # only rounding. At exact equality all that matters is whether the tail
    # is positive. The ordinary box and error-free cancellation path ensure
    # that squares and weighted squares vanish only for true zeros. Adding
    # the subtotal as a Fraction preserves even that smallest positive tail.
    # A strictly positive but ambiguous gap requires the original operands.
    approx = (rr, weighted, qq, np.sum(np.abs(q)))
    bounds = ((_MAX_SQUARE * n,), (_MAX_SQUARE, _MAX_SQUARE * n),
              (_MAX_SQUARE * n,), (_MAX * n,))
    allowance = int(r.size) << 504
    if any(total < bound < total + allowance
           for total, limits in zip(sums, bounds) for bound in limits):
        for k in np.flatnonzero(safe):
            row = _exact_row(obs, weights, k, fraction, position)
            terms = _terms(row, Fraction.from_float(float(obs.confidence[k])))
            for j, term in enumerate(terms):
                sums[j] += term
    else:
        for j, value in enumerate(approx):
            sums[j] += Fraction.from_float(float(value))

    rr, cr, qq, absolute = sums
    return {
        'rms_residual': _root(rr / n) if rr <= n * _MAX_SQUARE else None,
        'max_residual': float(maximum) if maximum <= _MAX else None,
        'weighted_l2': _root(cr) if cr <= _MAX_SQUARE else None,
        'weighted_rmse': _root(cr / n) if cr <= n * _MAX_SQUARE else None,
        'rmse': _root(qq / n) if qq <= n * _MAX_SQUARE else None,
        'mae': float(absolute / n) if absolute <= n * _MAX else None,
    }


def _calculate(
    obs: SeparatorObservations, weights: np.ndarray | None,
):
    """Compute one set of source diagnostics, independent of working arrays."""

    fraction = _slope(obs.distance2)
    position = _slope(obs.distance)
    if not np.all(np.isfinite(fraction)) or not np.all(np.isfinite(position)):
        _require_intact_observations(obs)
    safe = _ordinary(fraction, position, .5 * obs.distance, obs.target, obs.confidence)
    if weights is not None:
        safe &= _ordinary(weights[obs.i], weights[obs.j])
    ordinary = _ordinary_rows(obs, weights, safe, fraction, position)
    exceptional = {
        k: _exact_row(obs, weights, k, fraction, position)
        for k in np.flatnonzero(~safe)
    }
    values = dict.fromkeys(
        _FIT_COLUMNS + _EDGE_COLUMNS + _FIT_SUMMARIES + _EDGE_SUMMARIES
    )
    masks = {}
    for name, column in ordinary.items():
        available = np.ones(safe.shape, dtype=bool)
        if exceptional:
            combined = np.empty(safe.shape)
            combined[safe] = column
            for k, row in exceptional.items():
                exact = row[name]
                if abs(exact) > _MAX:
                    available[k] = False
                    combined[k] = -math.inf if exact < 0 else math.inf
                else:
                    combined[k] = float(exact)
            column = combined
        values[name] = _immutable_array(column)
        masks[name] = _immutable_array(available)
    summaries = {}
    if weights is not None:
        summaries = _summaries(
            obs, weights, safe, ordinary, exceptional, fraction, position,
        )
        values.update(summaries)
    missing = tuple(name for name, value in summaries.items() if value is None)
    return values, masks, missing
