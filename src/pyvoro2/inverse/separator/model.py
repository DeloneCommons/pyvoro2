"""Objective models for inverse fitting of power weights.

The inverse-fit API is intentionally generic: downstream code specifies which
pairs matter, which periodic image is used for each pair, and which scalar
separator target should be matched. This module defines the objective pieces
used to fit power weights from those constraints.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import InitVar, KW_ONLY, dataclass, field, fields, replace
from fractions import Fraction

import numpy as np

from ..._internal.inputs import coerce_finite_1d_array, owned_readonly_array
from ..._internal.validation import (
    _as_original_array,
    _finite_float64_array,
    require_bool,
    require_bool_mask,
    require_finite_real,
    require_nonnegative_finite_real,
    require_positive_finite_real,
    require_unmasked,
)
from ._availability import _require_same
from ._diagnostics import _immutable_array
from ._identity import (
    _ObservationBindingInit,
    _ObservationBoundResult,
    _bind_originating_observations,
    _hide_reconstruction,
    _originating_observations,
    _require_intact_observations,
    _require_observation_association,
)
from .constraints import (
    SeparatorObservations, _canonical_space, _SpaceInput,
)


_Values = float | Sequence[float] | np.ndarray
_HardSpace = _SpaceInput | Sequence[_SpaceInput] | np.ndarray | None
_Applicable = bool | Sequence[bool] | np.ndarray


def _is_sequence(value: object) -> bool:
    return isinstance(value, (Sequence, np.ndarray)) and not isinstance(
        value, (str, bytes)
    )


def _numeric_parameter(value: _Values, name: str) -> float | np.ndarray:
    if not _is_sequence(value):
        return require_finite_real(value, name=name)
    # An empty typed array still declares its element category.
    if isinstance(value, np.ndarray) and value.dtype.kind not in 'iufO':
        require_unmasked(value, name=name)
        raise ValueError(f'{name} must contain only real numeric values')
    return _immutable_array(coerce_finite_1d_array(value, name=name))


def _space(value, name: str, *, rowwise: bool = False):
    if value is None:
        return None
    vector = rowwise and _is_sequence(value)
    value = require_unmasked(value, name=name)
    if vector:
        if isinstance(value, np.ndarray) and (
            value.ndim != 1 or value.dtype.kind not in 'UOT'
        ):
            raise ValueError(f'{name} must be a scalar or a vector of units')
        return _immutable_array(
            [_canonical_space(item, name=name) for item in value], dtype=np.str_,
        )
    return _canonical_space(value, name=name)


def _boolean_vector(value, *, name: str, length: int | None = None) -> np.ndarray:
    # Preserve mixed Python categories and accept an empty sequence without
    # inferring a float dtype. Typed arrays still have to declare Booleans.
    if not isinstance(value, np.ndarray):
        value = require_unmasked(value, name=name)
        value = np.asarray(value, dtype=object)
    return require_bool_mask(value, name=name, length=length)


def _interval(lower, upper, *, name: str, strict: bool):
    lo = _numeric_parameter(lower, f'{name}.lower')
    hi = _numeric_parameter(upper, f'{name}.upper')
    if isinstance(lo, np.ndarray) and isinstance(hi, np.ndarray):
        if lo.shape != hi.shape:
            raise ValueError(f'{name} endpoint vectors must have the same shape')
    if not np.all(hi > lo if strict else hi >= lo):
        op = '>' if strict else '>='
        raise ValueError(f'{name} requires upper {op} lower')
    return lo, hi


def _restore_model_part(cls, values):
    return cls(**values)


def _model_reduce(part):
    # Re-enter the validating constructors. NumPy pickle alone would
    # recreate writable arrays and slots alone would lose the row origin.
    if isinstance(part, (_SiteL2, L2Regularization)):
        _check_site_storage(part)
    values = {f.name: getattr(part, f.name) for f in fields(part)}
    if isinstance(part, FitModel):
        values['_observations'] = part._observations
    return _restore_model_part, (type(part), values)


class ScalarMismatch:
    """Base class for mismatch terms applied to predicted separator positions."""


@dataclass(frozen=True, slots=True)
class SquaredLoss(ScalarMismatch):
    """Quadratic mismatch loss ``0.5 * (predicted - target)**2``."""

    _: KW_ONLY
    space: _SpaceInput | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'space', _space(self.space, 'SquaredLoss.space'))


@dataclass(frozen=True, slots=True)
class HuberLoss(ScalarMismatch):
    """Huber mismatch penalty in the chosen measurement space.

    For residual ``e``, the loss is ``0.5 * e**2`` when
    ``abs(e) <= delta`` and
    ``delta * (abs(e) - 0.5 * delta)`` otherwise.
    """

    delta: float = 1.0

    def __post_init__(self) -> None:
        delta = require_positive_finite_real(
            self.delta,
            name='HuberLoss.delta',
        )
        object.__setattr__(self, 'delta', delta)


class HardConstraint:
    """Base class for hard feasibility restrictions."""


@dataclass(frozen=True, slots=True)
class Interval(HardConstraint):
    """Inclusive hard bounds. Equal endpoints specify an equality."""

    lower: _Values
    upper: _Values
    _: KW_ONLY
    space: _HardSpace = None
    applicable: _Applicable = True

    __reduce__ = _model_reduce

    def __post_init__(self) -> None:
        lo, hi = _interval(self.lower, self.upper, name='Interval', strict=False)
        object.__setattr__(self, 'lower', lo)
        object.__setattr__(self, 'upper', hi)
        _set_hard_options(self)


@dataclass(frozen=True, slots=True)
class FixedValue(HardConstraint):
    """Hard equality at a scalar or a value per observation."""

    value: _Values
    _: KW_ONLY
    space: _HardSpace = None
    applicable: _Applicable = True

    __reduce__ = _model_reduce

    def __post_init__(self) -> None:
        value = _numeric_parameter(self.value, 'FixedValue.value')
        object.__setattr__(self, 'value', value)
        _set_hard_options(self)


def _set_hard_options(term: Interval | FixedValue) -> None:
    space = _space(term.space, f'{type(term).__name__}.space', rowwise=True)
    object.__setattr__(term, 'space', space)
    value = term.applicable
    if _is_sequence(value):
        value = _immutable_array(_boolean_vector(value, name='applicable'))
    else:
        value = require_bool(value, name='applicable')
    object.__setattr__(term, 'applicable', value)


class ScalarPenalty:
    """Base class for additional scalar penalties."""


@dataclass(frozen=True, slots=True)
class SoftIntervalPenalty(ScalarPenalty):
    """Quadratic penalty for leaving a preferred interval.

    At scalar value ``y`` it is
    ``strength * (max(lower - y, 0)**2 + max(y - upper, 0)**2)``.
    """

    lower: _Values
    upper: _Values
    strength: _Values
    _: KW_ONLY
    space: _SpaceInput | None = None

    __reduce__ = _model_reduce

    def __post_init__(self) -> None:
        name = 'SoftIntervalPenalty'
        lo, hi = _interval(self.lower, self.upper, name=name, strict=True)
        strength = _numeric_parameter(self.strength, f'{name}.strength')
        if np.any(strength < 0):
            raise ValueError(f'{name}.strength must be non-negative')
        object.__setattr__(self, 'lower', lo)
        object.__setattr__(self, 'upper', hi)
        object.__setattr__(self, 'strength', strength)
        object.__setattr__(self, 'space', _space(self.space, f'{name}.space'))


@dataclass(frozen=True, slots=True)
class ExponentialBoundaryPenalty(ScalarPenalty):
    """Repulsive penalty near the boundaries of an interval.

    At scalar value ``y`` it is ``strength`` times
    ``exp((lower + margin - y) / tau)
    + exp((y - (upper - margin)) / tau)``.
    """

    lower: float = 0.0
    upper: float = 1.0
    margin: float = 0.02
    strength: float = 1.0
    tau: float = 0.01

    def __post_init__(self) -> None:
        lower_value = require_finite_real(
            self.lower,
            name='ExponentialBoundaryPenalty.lower',
        )
        upper_value = require_finite_real(
            self.upper,
            name='ExponentialBoundaryPenalty.upper',
        )
        margin_value = require_nonnegative_finite_real(
            self.margin,
            name='ExponentialBoundaryPenalty.margin',
        )
        strength_value = require_nonnegative_finite_real(
            self.strength,
            name='ExponentialBoundaryPenalty.strength',
        )
        tau_value = require_positive_finite_real(
            self.tau,
            name='ExponentialBoundaryPenalty.tau',
        )
        if not upper_value > lower_value:
            raise ValueError('ExponentialBoundaryPenalty requires upper > lower')
        lower = Fraction.from_float(lower_value)
        upper = Fraction.from_float(upper_value)
        margin = Fraction.from_float(margin_value)
        if lower + margin > upper - margin:
            raise ValueError('ExponentialBoundaryPenalty margin is too large')
        object.__setattr__(self, 'lower', lower_value)
        object.__setattr__(self, 'upper', upper_value)
        object.__setattr__(self, 'margin', margin_value)
        object.__setattr__(self, 'strength', strength_value)
        object.__setattr__(self, 'tau', tau_value)


@dataclass(frozen=True, slots=True)
class ReciprocalBoundaryPenalty(ScalarPenalty):
    """Reciprocal repulsion near interval boundaries.

    This penalty is intended to be used together with a hard interval or a
    strong outside penalty. It penalizes separator positions that enter the
    boundary layers ``[lower, lower + margin]`` and ``[upper - margin, upper]``.
    Each inward boundary distance uses reciprocal repulsion above ``epsilon``
    and its finite tangent continuation at and below ``epsilon``.  A boundary
    contribution is zero at and beyond ``margin``.
    """

    lower: float = 0.0
    upper: float = 1.0
    margin: float = 0.05
    strength: float = 1.0
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        lower = require_finite_real(
            self.lower,
            name='ReciprocalBoundaryPenalty.lower',
        )
        upper = require_finite_real(
            self.upper,
            name='ReciprocalBoundaryPenalty.upper',
        )
        margin = require_positive_finite_real(
            self.margin,
            name='ReciprocalBoundaryPenalty.margin',
        )
        strength = require_nonnegative_finite_real(
            self.strength,
            name='ReciprocalBoundaryPenalty.strength',
        )
        epsilon = require_positive_finite_real(
            self.epsilon,
            name='ReciprocalBoundaryPenalty.epsilon',
        )
        if not upper > lower:
            raise ValueError('ReciprocalBoundaryPenalty requires upper > lower')
        if not 0.0 < epsilon < margin:
            raise ValueError(
                'ReciprocalBoundaryPenalty requires 0 < epsilon < margin'
            )
        if 2 * Fraction.from_float(margin) > (
            Fraction.from_float(upper) - Fraction.from_float(lower)
        ):
            raise ValueError('ReciprocalBoundaryPenalty margin is too large')
        object.__setattr__(self, 'lower', lower)
        object.__setattr__(self, 'upper', upper)
        object.__setattr__(self, 'margin', margin)
        object.__setattr__(self, 'strength', strength)
        object.__setattr__(self, 'epsilon', epsilon)


@dataclass(frozen=True, slots=True)
class L2Regularization:
    """Optional ``0.5 * strength * ||weights - reference||**2`` term.

    A supplied reference with zero strength contributes nothing to the
    objective.  Existing solver gauge/alignment policy may still use that
    reference to choose otherwise unidentified component offsets.
    """

    strength: float = 0.0
    reference: np.ndarray | None = None

    __reduce__ = _model_reduce

    def __post_init__(self) -> None:
        strength = require_nonnegative_finite_real(
            self.strength,
            name='L2Regularization.strength',
        )
        object.__setattr__(self, 'strength', strength)
        ref = self.reference
        if ref is not None:
            if _has_site_buffer(ref):
                _check_site_array(ref, 'regularization_reference')
            arr = coerce_finite_1d_array(
                ref,
                name='L2Regularization.reference',
            )
            object.__setattr__(
                self,
                'reference',
                owned_readonly_array(arr, dtype=np.float64),
            )


class _SiteBuffer(bytes):
    """Distinguish a resolved site vector from a caller's convertible input."""

    __slots__ = ()


def _has_site_buffer(value) -> bool:
    return isinstance(value, np.ndarray) and isinstance(value.base, _SiteBuffer)


def _check_site_layout(value: np.ndarray, name: str, n: int | None = None) -> None:
    if value.ndim != 1 or (n is not None and value.shape != (n,)):
        expected = 'n' if n is None else n
        raise ValueError(f'{name} must have shape ({expected},)')
    # NumPy deepcopy can give an empty array a zero stride.
    empty_copy = not value.size and not _has_site_buffer(value)
    if (value.dtype != np.float64 or not value.flags.c_contiguous
            or (not empty_copy and value.strides != (value.itemsize,))):
        raise ValueError(f'{name} must be a contiguous native float64 vector')


def _check_site_state(owner, state) -> None:
    # Pickle and deepcopy can recreate writable arrays. Check their layout
    # before the constructors can convert an edited field back to float64.
    for f, value in zip(fields(owner), state):
        if f.name in ('regularization_strength', 'regularization_reference'):
            if isinstance(value, np.ndarray):
                _check_site_layout(value, f.name)


def _check_site_array(value, name: str, n: int | None = None) -> None:
    # Read-only bytes do not freeze ndarray metadata. Check the header
    # against the independent buffer length and the owner's point count.
    if (not _has_site_buffer(value) or value.flags.writeable
            or value.nbytes != len(value.base)):
        raise ValueError(f'invalid resolved {name} storage')
    _check_site_layout(value, name, n)


def _check_site_storage(reg, n: int | None = None) -> None:
    if type(reg.strength) is not float:
        _check_site_array(reg.strength, 'regularization_strength', n)
    # The standalone public input still owns a detachable reference.
    if reg.reference is not None and (
        n is not None or isinstance(reg, _SiteL2) or _has_site_buffer(reg.reference)
    ):
        _check_site_array(reg.reference, 'regularization_reference', n)


def _site_vector(value, *, name: str) -> np.ndarray:
    """Keep original categories and signs until binary64 conversion is checked."""
    if _has_site_buffer(value):
        _check_site_array(value, name)
        return value
    if isinstance(value, np.ndarray) and value.dtype.kind not in 'iufO':
        require_unmasked(value, name=name)
        raise ValueError(f'{name} must contain only real numeric values')
    if isinstance(value, np.ndarray) and value.dtype == np.float64:
        require_unmasked(value, name=name)
        vector = np.asarray(value)
        if not np.all(np.isfinite(vector)):
            raise ValueError(f'{name} must contain only finite values')
    else:
        original = _as_original_array(value, name=name)
        vector = _finite_float64_array(original, name=name)
        # Conversion to either signed zero can silently remove an anchor.
        if any(x != 0 for x in original[vector == 0.]):
            raise ValueError(f'{name} contains a nonzero value rounded to zero')
    if vector.ndim != 1:
        raise ValueError(f'{name} must be a site vector of shape (n,)')
    return np.frombuffer(_SiteBuffer(vector), dtype=np.float64)


def _site_strength(value) -> float | np.ndarray:
    if not _is_sequence(value):
        return require_nonnegative_finite_real(value, name='regularization_strength')
    vector = _site_vector(value, name='regularization_strength')
    if np.any(vector < 0.):
        raise ValueError('regularization_strength must be nonnegative')
    return vector


def _site_strengths(strength, n: int) -> np.ndarray:
    """Resolve the site axis. A one-element vector never broadcasts."""
    value = _site_strength(strength)
    if isinstance(value, float):
        return np.broadcast_to(_immutable_array([value]), (n,))
    if value.shape != (n,):
        raise ValueError(f'regularization_strength must have shape ({n},)')
    return value


@dataclass(frozen=True, slots=True)
class _SiteL2:
    """Immutable site parameters shared by a problem and its operator.

    Also serves as the private vector input term. Keep the scalar spelling
    for public fields and the absence of a reference on the input model.
    """

    strength: float | np.ndarray
    reference: np.ndarray | None = None

    __reduce__ = _model_reduce

    def __post_init__(self):
        object.__setattr__(self, 'strength', _site_strength(self.strength))
        if self.reference is not None:
            reference = _site_vector(self.reference, name='regularization_reference')
            object.__setattr__(self, 'reference', reference)

    def check(self, strength, reference, n: int) -> None:
        _check_site_storage(self, n)
        for name, actual, expected in (
            ('regularization_strength', strength, self.strength),
            ('regularization_reference', reference, self.reference),
        ):
            if actual is not expected:
                if isinstance(actual, np.ndarray):
                    _check_site_array(actual, name, n)
                _require_same(name, actual, expected)


def _site_fields(origin, strength, reference, n: int) -> _SiteL2:
    """Validate projections before sharing an existing immutable snapshot."""
    if origin is not None and not isinstance(origin, _SiteL2):
        raise ValueError('invalid site regularization state')
    sites = _SiteL2(strength, reference)
    if origin is None and not isinstance(sites.strength, float):
        # Standalone public construction and field-only legacy operators.
        raise ValueError('regularization_strength must be a scalar')
    if sites.reference is None or sites.reference.shape != (n,):
        raise ValueError('regularization_reference must have shape (n,)')
    if isinstance(sites.strength, np.ndarray) and sites.strength.shape != (n,):
        raise ValueError('regularization_strength must have shape (n,)')
    if origin is not None:
        if origin.reference is None:
            _check_site_storage(origin, n)
            _require_same('regularization_strength', sites.strength, origin.strength)
            if np.any(sites.reference != 0.):
                raise ValueError('inconsistent regularization_reference')
        else:
            origin.check(sites.strength, sites.reference, n)
            return origin
    return sites


def _require_scalar_l2(model: FitModel) -> None:
    if isinstance(model.regularization, _SiteL2):
        raise ValueError('site strengths are for internal evaluation only')


def _free_components(components, strengths: np.ndarray):
    """Test anchors on the caller's graph, including singleton components."""
    return [c for c in components if not any(strengths[i] > 0. for i in c)]


@_hide_reconstruction('_observations')
@dataclass(frozen=True, slots=True)
class FitModel(_ObservationBoundResult):
    """Complete objective definition for inverse power-weight fitting.

    The objective consists of:
      - one required mismatch term multiplied rowwise by confidence,
      - an optional hard feasibility set,
      - zero or more extra penalties not multiplied by confidence,
      - optional L2 regularization on the weights.

    A scalar penalty with zero strength is mathematically absent.
    """

    mismatch: ScalarMismatch = field(default_factory=SquaredLoss)
    feasible: HardConstraint | None = None
    penalties: tuple[ScalarPenalty, ...] = ()
    regularization: L2Regularization = field(default_factory=L2Regularization)
    _: KW_ONLY
    _observations: InitVar[SeparatorObservations | None] = _ObservationBindingInit()

    __reduce__ = _model_reduce

    def __post_init__(self, _observations: SeparatorObservations | None) -> None:
        if not isinstance(self.mismatch, (SquaredLoss, HuberLoss)):
            raise ValueError('FitModel.mismatch must be SquaredLoss or HuberLoss')
        if self.feasible is not None and not isinstance(
            self.feasible, (Interval, FixedValue)
        ):
            raise ValueError('FitModel.feasible must be Interval, FixedValue or None')
        if isinstance(self.penalties, (set, frozenset, dict)):
            raise ValueError('FitModel.penalties must be ordered')
        try:
            penalties = tuple(self.penalties)
        except TypeError:
            raise ValueError(
                'FitModel.penalties must be an iterable of ScalarPenalty instances'
            ) from None
        object.__setattr__(self, 'penalties', penalties)
        supported = (
            SoftIntervalPenalty, ExponentialBoundaryPenalty, ReciprocalBoundaryPenalty,
        )
        if not all(isinstance(p, supported) for p in penalties):
            raise ValueError('FitModel.penalties must contain ScalarPenalty instances')
        if not isinstance(self.regularization, (L2Regularization, _SiteL2)):
            raise ValueError(
                'FitModel.regularization must be an L2Regularization instance'
            )
        self._check_parameters()
        reg = self.regularization
        if reg.reference is not None:
            # Own an immutable snapshot, even if the caller unlocks the
            # original L2 array. Share it through every row selection.
            reference = _site_vector(reg.reference, name='regularization_reference')
            if reference is not reg.reference:
                reg = replace(reg)
                object.__setattr__(reg, 'reference', reference)
                object.__setattr__(self, 'regularization', reg)
        if _observations is not None:
            self._resolve(_observations)

    def _check_parameters(self) -> None:
        # A recovered term can bypass its constructor. Check full parameters
        # before selecting rows or interpreting a scalar applicability flag.
        terms = (self.mismatch, self.feasible, *self.penalties, self.regularization)
        for term in terms:
            if term is not None:
                for f in fields(term):
                    require_unmasked(getattr(term, f.name), name=f.name)
        _check_site_storage(self.regularization)

    def bind(self, obs: SeparatorObservations) -> FitModel:
        """Resolve inherited units and bind row parameters to this exact source.

        Use the complete candidate set. Observation vectors require explicit
        binding even for one row. A regularization reference follows sites.
        Squared loss, hard intervals or equalities, and ordered soft
        intervals may use different units. Huber loss and boundary penalties
        retain their scalar source-space contract.
        """
        if not isinstance(obs, SeparatorObservations):
            raise ValueError('FitModel.bind requires SeparatorObservations')
        # A recovered term can have bypassed its validating constructor.
        # Validate before dropping any rows, including disabled entries.
        terms = (self.mismatch, self.feasible, *self.penalties, self.regularization)
        for term in terms:
            if term is not None:
                replace(term)
        owner = self._observations
        if owner is not None:
            _require_intact_observations(owner)
            if owner is obs:
                self._check_shapes(obs)
                return self
            _require_observation_association(owner, obs, context='FitModel')
        # Reconstruction calls _resolve, which checks the supplied rows and
        # retains their own warnings and any subsequent first source binding.
        return replace(self, _observations=obs)

    def _check_shapes(self, obs: SeparatorObservations) -> None:
        for term in (self.feasible, *self.penalties):
            for name, value in _row_vectors(term).items():
                if value.shape != (obs.n_constraints,):
                    raise ValueError(
                        f'{type(term).__name__}.{name} must have shape '
                        f'({obs.n_constraints},) in observation order'
                    )
        _check_site_storage(self.regularization, obs.n_points)
        # This check also applies to a recovered model already bound to obs.
        if not self._scalar_source_terms(obs.measurement) and (
            isinstance(self.mismatch, HuberLoss)
            or any(not isinstance(p, SoftIntervalPenalty) for p in self.penalties)
        ):
            raise ValueError(
                'HuberLoss and boundary penalties require scalar source-space terms'
            )

    def _resolve(self, obs: SeparatorObservations) -> None:
        _require_intact_observations(obs)
        self._check_shapes(obs)

        def inherit(term):
            if isinstance(term, _SPACE_TERMS) and term.space is None:
                return replace(term, space=obs.measurement)
            return term

        object.__setattr__(self, 'mismatch', inherit(self.mismatch))
        object.__setattr__(self, 'feasible', inherit(self.feasible))
        object.__setattr__(self, 'penalties', tuple(map(inherit, self.penalties)))
        _bind_originating_observations(self, obs)

    def _has_vectors(self) -> bool:
        return any(_row_vectors(term) for term in (self.feasible, *self.penalties))

    def _scalar_source_terms(self, measurement: str) -> bool:
        return (
            not isinstance(self.regularization, _SiteL2)
            and not self._has_vectors()
            and (self.feasible is None or self.feasible.applicable)
            and all(
                term.space in (None, measurement)
                for term in (self.mismatch, self.feasible, *self.penalties)
                if isinstance(term, _SPACE_TERMS)
            )
        )

    def _select(
        self, mask: Sequence[bool] | np.ndarray,
    ) -> tuple[SeparatorObservations, FitModel]:
        """Select in local row order. Select again from the owner for re-entry."""
        obs = _originating_observations(self, context='FitModel')
        self.bind(obs)
        mask = _boolean_vector(mask, name='mask', length=obs.n_constraints)
        return self._select_verified(mask)

    def _select_verified(
        self, mask: np.ndarray,
    ) -> tuple[SeparatorObservations, FitModel]:
        """Project the owner already verified at active solver entry."""
        obs = _originating_observations(self, context='FitModel')
        selected = obs.subset(mask)

        def subset(term):
            rows = {k: v[mask] for k, v in _row_vectors(term).items()}
            return replace(term, **rows) if rows else term

        return selected, replace(
            self, feasible=subset(self.feasible),
            penalties=tuple(map(subset, self.penalties)), _observations=selected,
        )


_SPACE_TERMS = (SquaredLoss, Interval, FixedValue, SoftIntervalPenalty)


def _row_vectors(term) -> dict[str, np.ndarray]:
    """Only these terms have observation fields. Never visit the site axis."""
    if not isinstance(term, (Interval, FixedValue, SoftIntervalPenalty)):
        return {}
    return {
        f.name: value for f in fields(term)
        if isinstance(value := getattr(term, f.name), np.ndarray)
    }


def _model_specification(model: FitModel | None) -> FitModel:
    """Observation vectors always need a verified owner, even for empty fits."""
    if model is None:
        return FitModel()
    if not isinstance(model, FitModel):
        raise ValueError('model must be a FitModel')
    model._check_parameters()
    if model._observations is None and model._has_vectors():
        raise ValueError('observation vectors require explicit FitModel.bind(obs)')
    return model


def _model_parameters(
    model: FitModel, mask: np.ndarray | None = None, *, measurement: str | None = None,
) -> tuple:
    """Exact, comparable values of ordered, resolved terms on their own axes."""
    model._check_parameters()

    def term_values(term):
        if term is None:
            return None
        columns = _row_vectors(term)
        values = []
        for item in fields(term):
            value = getattr(term, item.name)
            if item.name == 'space' and value is None:
                # The public problem may keep a reusable scalar specification.
                value = measurement
            if isinstance(value, np.ndarray):
                if mask is not None and item.name in columns:
                    value = value[mask]
                value = (value.dtype.kind, tuple(value.tolist()))
            else:
                value = (type(value).__name__, value)
            values.append((item.name, value))
        return (type(term).__name__, tuple(values))

    return (
        term_values(model.mismatch), term_values(model.feasible),
        tuple(map(term_values, model.penalties)), term_values(model.regularization),
    )


@dataclass(frozen=True, slots=True)
class _ModelState:
    """The actual bound model and independent evidence for reconstruction."""

    model: FitModel = field(compare=False)
    parameters: tuple = field(init=False)

    def __post_init__(self):
        _originating_observations(self.model, context='FitModel')
        object.__setattr__(self, 'parameters', _model_parameters(self.model))

    def check(self, observations: SeparatorObservations) -> FitModel:
        owner = _originating_observations(self.model, context='FitModel')
        _require_observation_association(owner, observations, context='fit model')
        if owner is not observations:
            _require_intact_observations(owner)
        if _model_parameters(self.model) != self.parameters:
            raise ValueError('fit model parameters no longer match their origin')
        return self.model
