"""Public power-fit problem construction, evaluation, and result packaging."""

from __future__ import annotations

from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, fields, replace
from fractions import Fraction
import math
import sys
from typing import Literal

import numpy as np

from ..._internal.inputs import coerce_finite_vector, coerce_real_vector
from ..._internal.validation import (
    require_bool,
    require_bool_mask,
    require_nonnegative_index,
    require_optional_string,
    require_string,
    require_string_tuple,
    require_unmasked,
    unmasked_view,
)
from ..._internal.weight_transforms import (
    validate_weight_representation_options,
    weights_to_radii,
)
from ._availability import _check_fields, _require_same
from ._diagnostics import (
    _Diagnostics,
    _EDGE_COLUMNS,
    _EDGE_SUMMARIES,
    _immutable_array,
)
from ._objective import (
    HARD_ATOL,
    HARD_RTOL,
    _hard_accepted_measurement_bounds,
    _hard_row_status,
    _l2_value,
    _mismatch_terms as _objective_mismatch_terms,
    _mismatch_values as _objective_mismatch_values,
    _mismatch_values_from_affine,
    _penalty_terms,
    _penalty_value,
    _penalty_value_from_affine,
    _quadratic_row_data,
)
from ._numerics import (
    _fraction,
    _stable_affine_difference,
    _stable_incidence_accumulate,
    _stable_ratio_difference,
    _stable_scaled_difference,
    _stable_sum_products,
    _stable_sum_scalar,
)
from ._quadratic import _gauge_mean
from .constraints import SeparatorObservations
from ._identity import (
    _bind_originating_observations, _originating_observations,
    _require_complete_observations, _require_observation_association, _row_ids,
)
from .model import (
    _ModelState,
    _SiteL2,
    _check_site_state,
    _free_components,
    _model_parameters,
    _model_specification,
    _require_scalar_l2,
    _row_vectors,
    _site_fields,
    _site_strengths,
    ExponentialBoundaryPenalty,
    FitModel,
    FixedValue,
    HuberLoss,
    ReciprocalBoundaryPenalty,
    ScalarPenalty,
    SoftIntervalPenalty,
    SquaredLoss,
)
from .operators import (
    SeparatorObservationGraphView,
    SeparatorQuadraticOperatorView,
)
from .types import (
    AlgebraicEdgeDiagnostics,
    ConnectivityDiagnostics,
    ConstraintGraphDiagnostics,
    HardConstraintConflict,
    HardConstraintConflictTerm,
    HardConstraintSummary,
    HardConstraintWorstRow,
    PowerFitBounds,
    PowerFitObjectiveBreakdown,
    PowerFitPredictions,
    SeparatorFitResult,
    _readonly_array,
)


class _FitGaugeError(ValueError):
    """The aligned candidate has a weight outside the binary64 range."""


class _FitRadiusConversionError(ValueError):
    """Distinguish a failed radius conversion from other fit builder errors."""

    reason = 'the proposed weights cannot be converted to radii with the given options'


class _InvalidFitSuccessError(ValueError):
    """The final candidate does not support an optimal or converged result."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(
            f"Cannot claim status='optimal' or converged=True because {reason}. "
            'Use a non-optimal status and converged=False to inspect the candidate.'
        )


_ALLOW_DERIVED_NONFINITE_PROBLEM_VALUES: ContextVar[bool] = ContextVar(
    '_ALLOW_DERIVED_NONFINITE_PROBLEM_VALUES',
    default=False,
)


@dataclass(frozen=True, slots=True)
class _MeasurementGeometry:
    alpha: np.ndarray
    beta: np.ndarray
    target: np.ndarray


@dataclass(frozen=True, slots=True)
class _DifferenceEdge:
    source: int
    target: int
    cost: int
    constraint_index: int
    relation: Literal['<=', '>=']


@dataclass(frozen=True, slots=True)
class _HardRows:
    """Compact hard coordinates in fit order, each in its own unit.

    indices[k] maps compact coordinate k to its fit-local observation.
    The observations retain the source row IDs and input indices.
    """

    observations: SeparatorObservations
    indices: np.ndarray
    position: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    bounds: PowerFitBounds
    projection: tuple[np.ndarray, np.ndarray]

    def __post_init__(self) -> None:
        for name in ('indices', 'position', 'alpha', 'beta'):
            object.__setattr__(self, name, _immutable_array(getattr(self, name)))
        projection = tuple(map(_immutable_array, self.projection))
        object.__setattr__(self, 'projection', projection)

    def predict(self, weights: np.ndarray) -> np.ndarray:
        obs = self.observations
        w = np.asarray(weights, dtype=np.float64)
        return _stable_affine_difference(
            self.beta, self.alpha, w[obs.i[self.indices]], w[obs.j[self.indices]],
        )

    def status(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _hard_row_status(
            self.bounds.measurement_lower, self.predict(weights),
            self.bounds.measurement_upper,
        )


class _HardPrecheckDiagnostics:
    """Keep hard-row state and proof warnings local to the problem."""

    __slots__ = ('_precheck_warnings', '_hard_rows', '_model_state', '_sites')

    @property
    def _resolved_model(self) -> FitModel:
        return self._model_state.model

    def _add_precheck_warnings(self, warnings: list[str]) -> None:
        for warning in getattr(self, '_precheck_warnings', ()):
            if warning not in warnings:
                warnings.append(warning)


@dataclass(frozen=True, slots=True)
class SeparatorFitProblem(_HardPrecheckDiagnostics):
    """Resolved fixed-observation separator fit problem.

    The affine coefficients ``alpha``, ``beta``, translated targets ``z_obs``
    and quadratic weights ``edge_weight`` use ``loss_space`` and ``loss_target``.
    ``measurement``, ``measurement_target`` and ``edge_diagnostics`` refer to
    the original observations. Each applicable hard row uses its own unit.

    ``offset_identifying_constraint_mask`` is the historical public name for
    the row mask used to decompose the numerical problem.  It includes rows
    touched by hard restrictions or positive-strength penalties because those
    terms can couple solver variables.  Zero-strength penalties are absent.
    The mask does not claim that those rows identify offsets from separator
    data or select them uniquely.

    For a problem built by ``build_power_fit_problem``, ``hard_feasible=True``
    means the precheck proved no contradiction. Feasibility is undecided.
    A false flag comes with a verified negative cycle in ``hard_conflict``.
    Test any proposed weights with ``objective_breakdown``.
    """

    constraints: SeparatorObservations
    model: FitModel
    alpha: np.ndarray
    beta: np.ndarray
    z_obs: np.ndarray
    edge_weight: np.ndarray
    regularization_strength: float
    regularization_reference: np.ndarray
    offset_identifying_constraint_mask: np.ndarray
    bounds: PowerFitBounds
    connectivity: ConnectivityDiagnostics
    hard_feasible: bool
    hard_conflict: HardConstraintConflict | None

    def __post_init__(self) -> None:
        for name in ('constraints', 'bounds', 'connectivity', 'hard_conflict'):
            value = getattr(self, name)
            if isinstance(value, np.ma.MaskedArray):
                require_unmasked(value, name=name)
        require_unmasked(self.constraints.n_points, name='n_points')
        m = int(self.constraints.n_constraints)
        n = int(self.constraints.n_points)
        # R1/R2 deliberately support finite source data whose scaled derived
        # row representation overflows. Only the builder may retain those
        # derived infinities; direct construction remains finite-strict.
        from_builder = _ALLOW_DERIVED_NONFINITE_PROBLEM_VALUES.get()
        derived_vector = coerce_real_vector if from_builder else coerce_finite_vector
        alpha = _readonly_array(
            derived_vector(self.alpha, name='alpha', n=m),
            dtype=np.float64,
        )
        beta = _readonly_array(
            derived_vector(self.beta, name='beta', n=m),
            dtype=np.float64,
        )
        z_obs = _readonly_array(
            derived_vector(self.z_obs, name='z_obs', n=m),
            dtype=np.float64,
        )
        edge_weight = _readonly_array(
            derived_vector(self.edge_weight, name='edge_weight', n=m),
            dtype=np.float64,
        )
        reg = getattr(self.model, 'regularization', None)
        sites = _site_fields(
            reg if isinstance(reg, _SiteL2) else None,
            self.regularization_strength, self.regularization_reference, n,
        )
        offset_mask = require_bool_mask(
            self.offset_identifying_constraint_mask,
            name='offset_identifying_constraint_mask',
            length=m,
        )
        hard_feasible = require_bool(
            self.hard_feasible,
            name='hard_feasible',
        )

        object.__setattr__(self, 'alpha', alpha)
        object.__setattr__(self, 'beta', beta)
        object.__setattr__(self, 'z_obs', z_obs)
        object.__setattr__(
            self,
            'edge_weight',
            edge_weight,
        )
        self._set_sites(sites)
        object.__setattr__(
            self,
            'offset_identifying_constraint_mask',
            offset_mask,
        )
        object.__setattr__(self, 'hard_feasible', hard_feasible)
        if not from_builder:
            _restore_problem(self)

    def _set_sites(self, sites: _SiteL2) -> None:
        object.__setattr__(self, '_sites', sites)
        object.__setattr__(self, 'regularization_strength', sites.strength)
        object.__setattr__(self, 'regularization_reference', sites.reference)

    def _check_operands(self) -> None:
        """Check recovered fields before candidate evaluation or projection."""
        _require_complete_observations(self.constraints)
        _check_fields(self)
        _check_fields(self.bounds)
        self.model._check_parameters()
        self._check_sites()

    def _check_sites(self) -> None:
        self._sites.check(
            self.regularization_strength, self.regularization_reference,
            self.constraints.n_points,
        )

    @property
    def _strengths(self) -> np.ndarray:
        return _site_strengths(self.regularization_strength, self.constraints.n_points)

    @property
    def measurement(self) -> str:
        require_unmasked(self.constraints.measurement, name='measurement')
        return self.constraints.measurement

    @property
    def measurement_target(self) -> np.ndarray:
        return _target_column(self.constraints, self.measurement)

    @property
    def loss_space(self) -> str:
        """Unit of the working affine map and objective mismatch."""
        return _loss_space(self.constraints, self.model)

    @property
    def loss_target(self) -> np.ndarray:
        """The working alpha, beta, z_obs and edge_weight belong to this target."""
        return _target_column(self.constraints, self.loss_space)

    @property
    def confidence(self) -> np.ndarray:
        require_unmasked(self.constraints.confidence, name='confidence')
        return np.asarray(self.constraints.confidence, dtype=np.float64)

    @property
    def observation_graph(self) -> SeparatorObservationGraphView:
        """Return the oriented observation multigraph and its row data.

        Every resolved observation remains a distinct incidence column.  The
        view shares the problem's established read-only arrays; only the
        derived positive-confidence mask is newly allocated.
        """

        self._check_operands()
        informative_mask = _readonly_array(
            self.constraints.confidence > 0.0,
            dtype=bool,
        )
        return SeparatorObservationGraphView(
            n_sites=int(self.constraints.n_points),
            site_i=self.constraints.i,
            site_j=self.constraints.j,
            observation_indices=self.constraints.input_index,
            requested_shifts=self.constraints.shifts,
            alpha=self.alpha,
            beta=self.beta,
            z_obs=self.z_obs,
            rho=self.edge_weight,
            informative_mask=informative_mask,
            connectivity=self.connectivity,
            _confidence=self.confidence,
        )

    @property
    def quadratic_operator(self) -> SeparatorQuadraticOperatorView:
        """Return the exact fixed least-squares normal operator.

        This view is intentionally limited to ``SquaredLoss`` models without
        positive-strength penalties.  Zero-strength penalties are
        absent from the objective.  Hard restrictions may coexist, but they
        remain in ``bounds`` and are not folded into the unconstrained normal
        equation.
        """

        graph = self.observation_graph
        if not isinstance(self.model.mismatch, SquaredLoss):
            raise ValueError(
                'quadratic_operator is available only for SquaredLoss models'
            )
        if any(np.any(enabled) for enabled in _penalty_activity(self.model)):
            raise ValueError(
                'quadratic_operator is unavailable when positive-strength '
                'scalar penalties are present because one fixed normal system '
                'does not represent the full objective'
            )

        _require_working_geometry(self)
        rows = _quadratic_row_data(
            self.alpha,
            self.beta,
            self.loss_target,
            self.confidence,
        )
        observation_rhs = _stable_incidence_accumulate(
            int(self.constraints.n_points),
            self.constraints.i,
            self.constraints.j,
            rows.rhs,
        )
        # Keep the existing observation rounding stage. This diagnostic
        # RHS is not the source gradient used for certification.
        strengths = self._strengths
        enabled = strengths > 0.
        regularized_rhs = observation_rhs.copy()
        regularized_rhs[enabled] = _stable_sum_products((
            (observation_rhs[enabled],),
            (strengths[enabled], self.regularization_reference[enabled]),
        ))
        return SeparatorQuadraticOperatorView(
            observation_graph=graph,
            observation_rhs=_readonly_array(
                observation_rhs,
                dtype=np.float64,
            ),
            regularized_normal_rhs=_readonly_array(
                regularized_rhs,
                dtype=np.float64,
            ),
            regularization_strength=self.regularization_strength,
            regularization_reference=self.regularization_reference,
            bounds=self.bounds,
            has_hard_constraints=self._hard_rows is not None,
            _site_init=self._sites,
        )

    def _model_coupling_components(self) -> list[list[int]]:
        mask = np.asarray(self.offset_identifying_constraint_mask, dtype=bool)
        return _connected_components(
            int(self.constraints.n_points),
            self.constraints.i[mask],
            self.constraints.j[mask],
        )

    def _free_gauge_components(self) -> list[list[int]]:
        components = self._model_coupling_components()
        # The standalone convention applies when the full graph is
        # disconnected, even if precisely one block remains free.
        if len(components) <= 1:
            return []
        return _free_components(components, self._strengths)

    @property
    def suggested_anchor_indices(self) -> tuple[int, ...]:
        self._check_operands()
        return tuple(int(c[0]) for c in self._free_gauge_components())

    def predict(self, weights: np.ndarray) -> PowerFitPredictions:
        w = _validated_weight_vector(self, weights)
        return _predict_all(self, w)

    def predict_difference(self, weights: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict(weights).difference, dtype=np.float64)

    def predict_fraction(self, weights: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict(weights).fraction, dtype=np.float64)

    def predict_position(self, weights: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict(weights).position, dtype=np.float64)

    def predict_measurement(self, weights: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict(weights).measurement, dtype=np.float64)

    def predict_loss(self, weights: np.ndarray) -> np.ndarray:
        """Evaluate the loss map using the working coefficients."""
        w = _validated_weight_vector(self, weights)
        _require_working_geometry(self)
        return _stable_affine_difference(
            self.beta, self.alpha, w[self.constraints.i], w[self.constraints.j],
        )

    def edge_diagnostics(self, weights: np.ndarray) -> AlgebraicEdgeDiagnostics:
        w = _validated_weight_vector(self, weights)
        _require_working_geometry(self)
        return _compute_edge_diagnostics(self.constraints, weights=w)

    def objective_breakdown(
        self,
        weights: np.ndarray,
    ) -> PowerFitObjectiveBreakdown:
        w = _validated_weight_vector(self, weights)
        _require_working_geometry(self)
        return _objective_breakdown(self, w)

    def evaluate_objective(self, weights: np.ndarray) -> float:
        parts = self.objective_breakdown(weights)
        if not parts.hard_constraints_satisfied:
            return float('inf')
        return float(parts.total)

    def canonicalize_gauge(self, weights: np.ndarray) -> np.ndarray:
        """Apply the standalone component gauge convention to candidate weights.

        Raise ``ValueError`` if an aligned weight cannot be represented as
        a finite float64.
        """

        w = _validated_weight_vector(self, weights)
        return _apply_component_mean_gauge(
            w,
            self._free_gauge_components(),
            reference=(
                None
                if self.model.regularization.reference is None
                else self.regularization_reference
            ),
        )


def _problem_getstate(problem: SeparatorFitProblem) -> list[object]:
    """Keep the site snapshot shared on joint problem/operator recovery."""
    problem._check_sites()
    state = [getattr(problem, field.name) for field in fields(problem)]
    return state + [problem._precheck_warnings, problem._sites]


def _problem_setstate(problem: SeparatorFitProblem, state: list[object]) -> None:
    problem_fields = fields(problem)
    n = len(problem_fields)
    if len(state) not in (n, n + 1, n + 2):
        raise ValueError('invalid SeparatorFitProblem reconstruction state')
    _check_site_state(problem, state)
    # Legacy field-only states can contain derived infinities. Check masks
    # before rebuilding hard rows, without treating those columns as sources.
    for item, value in zip(problem_fields, state):
        object.__setattr__(problem, item.name, unmasked_view(value, name=item.name))
    _restore_problem(problem)
    if len(state) > n:
        _require_same('precheck warnings', state[n], problem._precheck_warnings)
    if len(state) == n + 2:
        problem._set_sites(_site_fields(
            state[-1], problem.regularization_strength,
            problem.regularization_reference, problem.constraints.n_points,
        ))


# Frozen slotted dataclasses omit inherited slots from copies and pickle.
SeparatorFitProblem.__getstate__ = _problem_getstate
SeparatorFitProblem.__setstate__ = _problem_setstate


def _restore_problem(problem: SeparatorFitProblem) -> None:
    """Recover the same compact rows, maps and proof as a fresh build.

    Only the builder can supply derived infinities. Require exact agreement
    with its columns before accepting them from a same-version pickle.
    """
    if not isinstance(problem.bounds, PowerFitBounds):
        raise ValueError('invalid separator problem bounds')
    _check_fields(problem.bounds)
    if not isinstance(problem.model, FitModel):
        raise ValueError('model must be a FitModel')
    spec = _model_specification(problem.model)
    rebuilt = _assemble_power_fit_problem(spec.bind(problem.constraints))
    for f in fields(problem):
        name = f.name
        if name in ('constraints', 'model'):
            continue
        if name == 'bounds':
            for column in fields(problem.bounds):
                key = column.name
                _require_same(key, getattr(problem.bounds, key),
                              getattr(rebuilt.bounds, key))
        else:
            _require_same(name, getattr(problem, name), getattr(rebuilt, name))
        # Restore immutable storage as well as the derived values.
        object.__setattr__(problem, name, getattr(rebuilt, name))
    for slot in _HardPrecheckDiagnostics.__slots__:
        object.__setattr__(problem, slot, getattr(rebuilt, slot))


def _hard_precheck(
    hard: _HardRows | None,
) -> tuple[bool, HardConstraintConflict | None, tuple[str, ...]]:
    if hard is None:
        return True, None, ()
    # The proof encloses the rounded predicate on the original endpoints.
    # Feeding it the projection interval would apply the tolerance twice.
    necessary = _hard_certificate_bounds(
        hard.bounds.measurement_lower, hard.bounds.measurement_upper,
        hard.alpha, hard.beta,
    )
    obs = hard.observations
    warnings: list[str] = []
    feasible, conflict = _check_hard_feasibility(
        int(obs.n_points), obs.i[hard.indices], obs.j[hard.indices], *necessary,
        fit_indices=hard.indices, warnings=warnings,
    )
    return feasible, conflict, tuple(warnings)


def build_power_fit_problem(
    constraints: SeparatorObservations,
    *,
    model: FitModel | None = None,
) -> SeparatorFitProblem:
    """Build a separator-fit problem and check for a provable hard conflict.

    The private check accounts for rounding of each predicted measurement.
    Public difference bounds retain their nominal translation. Imposing them
    exactly in an external solver can exclude a valid weight vector.
    """

    # Keep an implicitly bound scalar specification reusable on another
    # source. An explicitly bound model retains its original association.
    specification = _model_specification(model)
    return _assemble_power_fit_problem(
        specification.bind(constraints), specification=specification,
    )


def _assemble_power_fit_problem(
    model: FitModel, *, specification: FitModel | None = None,
) -> SeparatorFitProblem:
    """Use the verified owner and its local rows, without rebinding the source."""
    constraints = _originating_observations(model, context='FitModel')
    _require_complete_observations(constraints)
    model._check_parameters()
    geom = _measurement_geometry(constraints, _loss_space(constraints, model))
    reg = model.regularization
    reg_ref = reg.reference
    if reg_ref is None:
        reg_ref = np.zeros(constraints.n_points)
    coupling, hard = _prepare_rows(model)
    bounds = PowerFitBounds(None, None, None, None) if hard is None else hard.bounds
    hard_feasible, conflict, precheck_warnings = _hard_precheck(hard)
    connectivity = _build_fit_connectivity_diagnostics(
        constraints,
        model=model,
        gauge_policy=_standalone_gauge_policy_description(model),
    )
    alpha = np.asarray(geom.alpha, dtype=np.float64)
    beta = np.asarray(geom.beta, dtype=np.float64)
    target = np.asarray(geom.target, dtype=np.float64)
    quadratic_rows = _quadratic_row_data(
        alpha,
        beta,
        target,
        constraints.confidence,
    )
    token = _ALLOW_DERIVED_NONFINITE_PROBLEM_VALUES.set(True)
    try:
        problem = SeparatorFitProblem(
            constraints=constraints,
            model=(
                model if specification is None or isinstance(reg, _SiteL2)
                else specification
            ),
            alpha=alpha,
            beta=beta,
            z_obs=quadratic_rows.z_obs,
            edge_weight=quadratic_rows.rho,
            regularization_strength=reg.strength,
            regularization_reference=reg_ref,
            offset_identifying_constraint_mask=coupling,
            bounds=bounds,
            connectivity=connectivity,
            hard_feasible=bool(hard_feasible),
            hard_conflict=conflict,
        )
        object.__setattr__(problem, '_hard_rows', hard)
        object.__setattr__(problem, '_model_state', _ModelState(model))
        object.__setattr__(problem, '_precheck_warnings', precheck_warnings)
        return problem
    finally:
        _ALLOW_DERIVED_NONFINITE_PROBLEM_VALUES.reset(token)


def build_power_fit_result(
    problem: SeparatorFitProblem,
    weights: np.ndarray,
    *,
    solver: str = 'external',
    linear_backend: str | None = None,
    status: str = 'optimal',
    status_detail: str | None = None,
    converged: bool = True,
    n_iter: int = 0,
    warnings: tuple[str, ...] = (),
    canonicalize_gauge: bool = True,
    r_min: float = 0.0,
    weight_shift: float | None = None,
) -> SeparatorFitResult:
    """Package candidate weights into a standard power-fit result object.

    An optimal or converged request requires no proven hard conflict,
    satisfaction of every hard row by the outgoing weights, and a finite
    reported soft objective. To inspect a violating candidate, pass a
    non-optimal status and ``converged=False``.
    """

    _require_scalar_l2(problem.model)
    return _build_power_fit_result(
        problem, weights, solver=solver, linear_backend=linear_backend,
        status=status, status_detail=status_detail, converged=converged,
        n_iter=n_iter, warnings=warnings, canonicalize_gauge=canonicalize_gauge,
        r_min=r_min, weight_shift=weight_shift,
    )


def _build_power_fit_result(
    problem: SeparatorFitProblem,
    weights: np.ndarray,
    *,
    solver: str,
    linear_backend: str | None,
    status: str,
    status_detail: str | None = None,
    converged: bool,
    n_iter: int,
    warnings: tuple[str, ...],
    canonicalize_gauge: bool,
    r_min: float,
    weight_shift: float | None,
) -> SeparatorFitResult:
    """Validate the outgoing vector and bind the actual resolved model."""
    solver = require_string(solver, name='solver')
    linear_backend = require_optional_string(
        linear_backend,
        name='linear_backend',
    )
    status = require_string(status, name='status')
    status_detail = require_optional_string(
        status_detail,
        name='status_detail',
    )
    warnings = require_string_tuple(warnings, name='warnings')
    converged_value = require_bool(converged, name='converged')
    canonicalize_gauge_value = require_bool(
        canonicalize_gauge,
        name='canonicalize_gauge',
    )
    n_iter_value = require_nonnegative_index(
        n_iter,
        name='n_iter',
        maximum=sys.maxsize,
    )
    r_min_value, weight_shift_value = validate_weight_representation_options(
        r_min,
        weight_shift,
    )
    w = _validated_weight_vector(problem, weights)
    _require_working_geometry(problem)
    if canonicalize_gauge_value:
        w = problem.canonicalize_gauge(w)
    success = status == 'optimal' or converged_value
    # Equal weights suffice to evaluate a trial at an overflowed slope
    # (#230). They do not make that working loss row usable for a solve.
    if success and np.any((problem.confidence > 0.0) & ~np.isfinite(problem.alpha)):
        raise _InvalidFitSuccessError('an active loss slope is non-finite')
    objective_breakdown = _objective_breakdown(problem, w)
    if success:
        if not problem.hard_feasible:
            raise _InvalidFitSuccessError(
                'the hard feasibility precheck found contradictory constraints'
            )
        if not objective_breakdown.hard_constraints_satisfied:
            raise _InvalidFitSuccessError(
                'the proposed weights violate hard measurement bounds'
            )
        if not _soft_objective_is_finite(objective_breakdown):
            raise _InvalidFitSuccessError(
                'the proposed weights yield a non-finite soft objective'
            )
    warnings_list = list(warnings)
    problem._add_precheck_warnings(warnings_list)
    if not objective_breakdown.hard_constraints_satisfied:
        warnings_list.append(
            'candidate weights violate hard measurement bounds'
        )
    radii, shift = _fit_weights_to_radii(
        w,
        r_min=r_min_value,
        weight_shift=weight_shift_value,
    )
    diagnostics = _Diagnostics(problem.constraints, w)
    result = SeparatorFitResult(
        status=status,
        status_detail=status_detail,
        hard_feasible=bool(problem.hard_feasible),
        weights=np.asarray(w, dtype=np.float64),
        radii=radii,
        weight_shift=shift,
        measurement=problem.constraints.measurement,
        target=np.asarray(problem.measurement_target, dtype=np.float64),
        predicted=diagnostics.values['predicted'],
        predicted_fraction=diagnostics.values['predicted_fraction'],
        predicted_position=diagnostics.values['predicted_position'],
        residuals=diagnostics.values['residuals'],
        rms_residual=diagnostics.values['rms_residual'],
        max_residual=diagnostics.values['max_residual'],
        used_shifts=np.asarray(problem.constraints.shifts),
        solver=solver,
        linear_backend=linear_backend,
        n_iter=n_iter_value,
        converged=converged_value,
        conflict=problem.hard_conflict,
        warnings=tuple(warnings_list),
        connectivity=problem.connectivity,
        edge_diagnostics=_edge_projection(diagnostics),
        objective_breakdown=objective_breakdown,
    )
    _bind_originating_observations(result, problem.constraints)
    result._bind_fit_model(problem._resolved_model)
    return result


def _fit_weights_to_radii(
    weights: np.ndarray,
    *,
    r_min: float,
    weight_shift: float | None,
) -> tuple[np.ndarray, float]:
    """Tag only conversion failures so an optional alignment can be discarded."""

    try:
        return weights_to_radii(weights, r_min=r_min, weight_shift=weight_shift)
    except ValueError as exc:
        raise _FitRadiusConversionError(str(exc)) from exc


def _validated_weight_vector(
    problem: SeparatorFitProblem,
    weights: np.ndarray,
) -> np.ndarray:
    problem._check_operands()
    return coerce_finite_vector(
        weights,
        name='weights',
        n=int(problem.constraints.n_points),
    )


def _working_coefficients(
    distance: np.ndarray,
    distance2: np.ndarray,
    *,
    position: bool | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Use each stored operand directly, including for mixed hard rows."""
    # Select before dividing. An unused fractional slope can overflow
    # even when the requested position slope is finite.
    denominator = np.where(position, distance, distance2)
    alpha = _stable_ratio_difference(0.5, 0.0, denominator)
    beta = 0.5 * np.where(position, distance, 1.0)
    return alpha, beta


def _loss_space(obs: SeparatorObservations, model: FitModel) -> str:
    # A reusable scalar specification can still have an inherited space.
    mismatch = model.mismatch
    if isinstance(mismatch, SquaredLoss) and mismatch.space is not None:
        return mismatch.space
    return obs.measurement


def _target_column(obs: SeparatorObservations, space: str) -> np.ndarray:
    name = 'target_' + space
    target = getattr(obs, name)
    require_unmasked(target, name=name)
    return np.asarray(target, dtype=np.float64)


def _measurement_geometry(
    constraints: SeparatorObservations, space: str,
) -> _MeasurementGeometry:
    alpha, beta = _working_coefficients(
        constraints.distance, constraints.distance2, position=space == 'position',
    )
    return _MeasurementGeometry(alpha, beta, _target_column(constraints, space))


def _predict_all(
    problem: SeparatorFitProblem,
    weights: np.ndarray,
) -> PowerFitPredictions:
    left = weights[problem.constraints.i]
    right = weights[problem.constraints.j]
    z_pred = _stable_scaled_difference(left, right, 1.0)
    fraction = _stable_affine_difference(
        0.5,
        _stable_ratio_difference(
            0.5,
            0.0,
            problem.constraints.distance2,
        ),
        left,
        right,
    )
    position = _stable_affine_difference(
        0.5 * problem.constraints.distance,
        _stable_ratio_difference(
            0.5,
            0.0,
            problem.constraints.distance,
        ),
        left,
        right,
    )
    measurement = (
        fraction if problem.constraints.measurement == 'fraction' else position
    )
    return PowerFitPredictions(
        difference=np.asarray(z_pred, dtype=np.float64),
        fraction=np.asarray(fraction, dtype=np.float64),
        position=np.asarray(position, dtype=np.float64),
        measurement=np.asarray(measurement, dtype=np.float64),
    )


def _require_working_geometry(problem: SeparatorFitProblem) -> None:
    """Reject stale model rows before certifying or describing a candidate."""

    # Compare against the operational coefficients, including legitimate
    # derived infinities. Descriptive slopes have their own rounding rule.
    canonical = _measurement_geometry(problem.constraints, problem.loss_space)
    for name in ('alpha', 'beta'):
        if not np.array_equal(getattr(problem, name), getattr(canonical, name)):
            raise ValueError(f'non-canonical separator coefficient {name}')
    # Equal maps do not imply equal hard endpoints, enabled rows or costs.
    # Preserve the reusable scalar specification on the public problem while
    # checking it against the immutable model that owns the derived rows.
    state = problem._model_state
    if state.check(problem.constraints) is not problem.model:
        if problem.model._observations is not None:
            _require_observation_association(
                problem.model._observations, problem.constraints, context='fit model',
            )
        if state.parameters != _model_parameters(
            problem.model, measurement=problem.measurement,
        ):
            raise ValueError('problem model differs from its resolved model')


def _edge_projection(diagnostics: _Diagnostics) -> AlgebraicEdgeDiagnostics:
    return AlgebraicEdgeDiagnostics(
        **{key: diagnostics.values[key] for key in _EDGE_COLUMNS + _EDGE_SUMMARIES},
        _diagnostics_init=diagnostics,
    )


def _compute_edge_diagnostics(
    constraints: SeparatorObservations,
    *,
    weights: np.ndarray | None,
) -> AlgebraicEdgeDiagnostics:
    return _edge_projection(_Diagnostics(constraints, weights))


def _edge_diagnostics_for_result(
    result: SeparatorFitResult,
    constraints: SeparatorObservations,
) -> AlgebraicEdgeDiagnostics:
    if result.edge_diagnostics is not None:
        return result.edge_diagnostics
    return _compute_edge_diagnostics(constraints, weights=result.weights)


def _mismatch_values(
    measurement: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    mismatch: SquaredLoss | HuberLoss,
) -> np.ndarray:
    return _objective_mismatch_values(
        measurement,
        target,
        confidence,
        mismatch,
    )


def _penalty_values(
    measurement: np.ndarray,
    penalty: SoftIntervalPenalty
    | ExponentialBoundaryPenalty
    | ReciprocalBoundaryPenalty,
) -> np.ndarray:
    return _penalty_value(measurement, penalty)


def _hard_constraint_status(
    hard: _HardRows | None,
    weights: np.ndarray,
) -> tuple[tuple[HardConstraintSummary, ...], HardConstraintWorstRow | None]:
    if hard is None:
        return (), None
    # The predicate classifies the original endpoints before any reduction.
    satisfied, violation, tolerance = hard.status(weights)
    groups = tuple(
        HardConstraintSummary(
            space, bool(np.all(satisfied[mask])),
            float(np.max(violation[mask])), float(np.max(tolerance[mask])),
        )
        for space, mask in (('fraction', ~hard.position), ('position', hard.position))
        if np.any(mask)
    )

    predicted = None

    def severity(k):
        nonlocal predicted
        # Exact ratios of rounded diagnostics avoid overflow, underflow and
        # spurious ties. Only ranking needs this arithmetic, never admission.
        if violation[k] == 0:
            return 0
        if math.isfinite(violation[k]):
            return _fraction(violation[k]) / _fraction(tolerance[k])
        if predicted is None:
            predicted = hard.predict(weights)
        lower = _fraction(hard.bounds.measurement_lower[k])
        upper = _fraction(hard.bounds.measurement_upper[k])
        if math.isfinite(predicted[k]):
            # A gap can exceed binary64 even between two finite endpoints.
            y = _fraction(predicted[k])
            tol = _fraction(tolerance[k])
        elif math.isfinite(hard.alpha[k]):
            # Rank a range exit using the finite map operands. This cannot
            # make the failed binary64 predicate pass.
            i = hard.observations.i[hard.indices[k]]
            j = hard.observations.j[hard.indices[k]]
            z = _fraction(weights[i]) - _fraction(weights[j])
            y = _fraction(hard.beta[k]) + _fraction(hard.alpha[k]) * z
            scale = max(abs(lower), abs(y), abs(upper))
            tol = _fraction(HARD_ATOL) + _fraction(HARD_RTOL) * scale
        else:
            return math.inf
        return max(lower - y, y - upper, 0) / tol

    k = max(range(len(hard.indices)), key=severity)
    return groups, HardConstraintWorstRow(
        int(hard.indices[k]), hard.bounds.row_ids[k], hard.bounds.spaces[k],
        float(violation[k]), float(tolerance[k]),
    )


def _penalty_blocks(
    penalty: ScalarPenalty, rows: np.ndarray,
) -> Iterator[tuple[np.ndarray, ScalarPenalty]]:
    """Group enabled local rows of one term by their exact scalar parameters."""
    vectors = _row_vectors(penalty)
    if not vectors:
        if penalty.strength > 0.0 and rows.size:
            yield np.arange(rows.size), penalty
        return

    groups: dict[tuple[float, ...], list[int]] = {}
    for local, row in enumerate(rows):
        strength = (penalty.strength if 'strength' not in vectors
                    else penalty.strength[row])
        if strength > 0.0:
            key = tuple(float(column[row]) for column in vectors.values())
            groups.setdefault(key, []).append(local)
    for key, local_rows in groups.items():
        yield np.asarray(local_rows), replace(penalty, **dict(zip(vectors, key)))


def _penalty_total(
    problem: SeparatorFitProblem, penalty: ScalarPenalty,
    left: np.ndarray, right: np.ndarray,
) -> float:
    obs = problem.constraints
    space = getattr(penalty, 'space', None) or obs.measurement
    values = np.zeros(obs.n_constraints)
    for rows, term in _penalty_blocks(penalty, np.arange(obs.n_constraints)):
        if space == problem.loss_space:
            alpha, beta = problem.alpha[rows], problem.beta[rows]
        else:
            alpha, beta = _working_coefficients(
                obs.distance[rows], obs.distance2[rows], position=space == 'position',
            )
        values[rows] = _penalty_value_from_affine(
            beta, alpha, left[rows], right[rows], term,
        )
    return _stable_sum_scalar(*values.tolist())


def _objective_breakdown(
    problem: SeparatorFitProblem,
    weights: np.ndarray,
) -> PowerFitObjectiveBreakdown:
    confidence = problem.confidence
    left = weights[problem.constraints.i]
    right = weights[problem.constraints.j]
    mismatch_values = _mismatch_values_from_affine(
        problem.beta,
        problem.alpha,
        left,
        right,
        problem.loss_target,
        confidence,
        problem.model.mismatch,
    )
    mismatch = _stable_sum_scalar(*mismatch_values.tolist())
    penalty_terms_list: list[tuple[str, float]] = []
    penalties_total = 0.0
    for penalty in problem.model.penalties:
        value = _penalty_total(problem, penalty, left, right)
        penalty_terms_list.append((type(penalty).__name__, value))
        penalties_total = _stable_sum_scalar(penalties_total, value)
    reg = _l2_value(
        weights,
        problem.regularization_reference,
        problem.regularization_strength,
    )
    hard, worst = _hard_constraint_status(problem._hard_rows, weights)
    single = hard[0] if len(hard) == 1 else None
    return PowerFitObjectiveBreakdown(
        total=float(_stable_sum_scalar(mismatch, penalties_total, reg)),
        mismatch=float(mismatch),
        penalties_total=float(penalties_total),
        penalty_terms=tuple(penalty_terms_list),
        regularization=float(reg),
        hard_constraints_satisfied=all(group.satisfied for group in hard),
        hard_max_violation=single.max_violation if single else (None if hard else 0.),
        hard_max_tolerance=single.max_tolerance if single else (None if hard else 0.),
        hard_by_space=hard,
        hard_worst_row=worst,
    )


def _soft_objective_is_finite(
    breakdown: PowerFitObjectiveBreakdown,
) -> bool:
    """Return whether every reported soft-objective value is finite."""

    values = (
        breakdown.total,
        breakdown.mismatch,
        breakdown.penalties_total,
        breakdown.regularization,
        *(value for _, value in breakdown.penalty_terms),
    )
    return bool(np.all(np.isfinite(np.asarray(values, dtype=np.float64))))


def _informative_observation_mask(
    constraints: SeparatorObservations,
) -> np.ndarray:
    return np.asarray(constraints.confidence > 0.0, dtype=bool)


def _offsets_identified_in_objective(
    graph: ConstraintGraphDiagnostics, model: FitModel,
) -> bool:
    """Use the informative graph, including isolates, for relative offsets.

    Hard conditions and flat penalties can couple blocks without uniquely
    selecting offsets. In disconnected data each block needs its own anchor.
    """
    return graph.fully_connected or not _free_components(
        graph.connected_components,
        _site_strengths(model.regularization.strength, graph.n_points),
    )


def _align_component_mean(values: np.ndarray, target_mean: float) -> np.ndarray:
    """Apply one uniform shift to the actual binary64 weights."""
    current_mean = _gauge_mean(values)
    # Keep the usual two roundings. Either the shift or its addition
    # can overflow even when the complete expression is finite.
    with np.errstate(over='ignore'):
        shifted = values + (target_mean - current_mean)
    for k in np.flatnonzero(~np.isfinite(shifted)):
        shifted[k] = _stable_sum_scalar(values[k], target_mean, -current_mean)
        if not math.isfinite(shifted[k]):
            raise _FitGaugeError(
                'component gauge produced a weight outside the finite float64 range'
            )
    return shifted


def _apply_component_mean_gauge(
    weights: np.ndarray,
    comps: list[list[int]],
    *,
    reference: np.ndarray | None,
) -> np.ndarray:
    aligned = np.asarray(weights, dtype=np.float64).copy()
    ref = None if reference is None else np.asarray(reference, dtype=np.float64)
    for comp in comps:
        idx = np.asarray(comp, dtype=np.int64)
        if idx.size == 0:
            continue
        if ref is None:
            target_mean = 0.0
        else:
            target_mean = _gauge_mean(ref[idx])
        aligned[idx] = _align_component_mean(aligned[idx], target_mean)
    return aligned


def _standalone_gauge_policy_description(model: FitModel) -> str:
    reg = model.regularization
    positive = reg.strength > 0.
    if np.any(positive) and not np.all(positive):
        return (
            'L2 selects an offset in anchored blocks; disconnected free '
            'model-coupling blocks use their reference mean or zero'
        )
    if np.any(positive):
        if reg.reference is not None:
            return (
                'positive L2 regularization selects weights relative to the '
                'supplied reference'
            )
        return 'positive L2 regularization selects weights relative to zero'
    if reg.reference is not None:
        return (
            'disconnected model-coupling components are shifted so each mean '
            'matches its reference mean; within-component solver conventions '
            'are retained'
        )
    return (
        'disconnected model-coupling components are centered to mean zero; '
        'within-component solver conventions are retained'
    )


def _connected_components(
    n: int,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in zip(i_idx.tolist(), j_idx.tolist()):
        adj[i].append(j)
        adj[j].append(i)
    seen = np.zeros(n, dtype=bool)
    comps: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        if len(adj[start]) == 0:
            seen[start] = True
            comps.append([start])
            continue
        stack = [start]
        seen[start] = True
        comp: list[int] = []
        while stack:
            v = stack.pop()
            comp.append(v)
            for nb in adj[v]:
                if not seen[nb]:
                    seen[nb] = True
                    stack.append(nb)
        comps.append(sorted(comp))
    return comps


def _graph_diagnostics(
    n: int,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    *,
    n_constraints: int,
) -> ConstraintGraphDiagnostics:
    ii = np.asarray(i_idx, dtype=np.int64)
    jj = np.asarray(j_idx, dtype=np.int64)
    degree = np.zeros(n, dtype=np.int64)
    if ii.size:
        np.add.at(degree, ii, 1)
        np.add.at(degree, jj, 1)
    isolated = tuple(np.flatnonzero(degree == 0).tolist())
    components = tuple(
        tuple(int(node) for node in comp)
        for comp in _connected_components(n, ii, jj)
    )
    edges = {
        (int(min(i, j)), int(max(i, j)))
        for i, j in zip(ii.tolist(), jj.tolist())
    }
    return ConstraintGraphDiagnostics(
        n_points=int(n),
        n_constraints=int(n_constraints),
        n_edges=int(len(edges)),
        isolated_points=isolated,
        connected_components=components,
        fully_connected=bool((n <= 1) or len(components) == 1),
    )


def _format_component_counts(graph: ConstraintGraphDiagnostics) -> str:
    n_components = graph.n_components
    if n_components == 1:
        return '1 connected component'
    return f'{n_components} connected components'


def _format_point_list(points: tuple[int, ...]) -> str:
    return '[' + ', '.join(str(int(v)) for v in points) + ']'


def _build_fit_connectivity_diagnostics(
    constraints: SeparatorObservations,
    *,
    model: FitModel,
    gauge_policy: str,
) -> ConnectivityDiagnostics:
    n = int(constraints.n_points)
    candidate_graph = _graph_diagnostics(
        n,
        constraints.i,
        constraints.j,
        n_constraints=constraints.n_constraints,
    )
    effective_mask = _informative_observation_mask(constraints)
    effective_graph = _graph_diagnostics(
        n,
        constraints.i[effective_mask],
        constraints.j[effective_mask],
        n_constraints=int(np.count_nonzero(effective_mask)),
    )

    messages: list[str] = []
    if candidate_graph.isolated_points:
        messages.append(
            'candidate graph leaves unconstrained points '
            f'{_format_point_list(candidate_graph.isolated_points)}'
        )
    if candidate_graph.n_components > 1:
        messages.append(
            'candidate graph has ' f'{_format_component_counts(candidate_graph)}'
        )
    if np.any(~effective_mask):
        messages.append(
            'zero-confidence candidate rows are excluded from the informative '
            'observation graph and data-identification diagnostics; model '
            'restrictions and penalties are assessed separately'
        )
    if effective_graph.n_components > 1:
        messages.append(
            'pairwise data identify only '
            f'{_format_component_counts(effective_graph)}; relative component '
            'offsets are not identified by the data'
        )

    return ConnectivityDiagnostics(
        unconstrained_points=candidate_graph.isolated_points,
        candidate_graph=candidate_graph,
        effective_graph=effective_graph,
        candidate_offsets_identified_by_data=bool(effective_graph.fully_connected),
        active_offsets_identified_by_data=None,
        offsets_identified_in_objective=_offsets_identified_in_objective(
            effective_graph, model,
        ),
        gauge_policy=gauge_policy,
        messages=tuple(messages),
    )


def _build_active_set_connectivity_diagnostics(
    constraints: SeparatorObservations,
    active_mask: np.ndarray,
    *,
    model: FitModel,
    gauge_policy: str,
) -> ConnectivityDiagnostics:
    mask = np.asarray(active_mask, dtype=bool)
    if mask.shape != (constraints.n_constraints,):
        raise ValueError('active_mask must have shape (m,)')

    n = int(constraints.n_points)
    candidate_graph = _graph_diagnostics(
        n,
        constraints.i,
        constraints.j,
        n_constraints=constraints.n_constraints,
    )
    effective_mask = _informative_observation_mask(constraints)
    effective_graph = _graph_diagnostics(
        n,
        constraints.i[effective_mask],
        constraints.j[effective_mask],
        n_constraints=int(np.count_nonzero(effective_mask)),
    )

    active_constraints = constraints.subset(mask)
    active_graph = _graph_diagnostics(
        n,
        active_constraints.i,
        active_constraints.j,
        n_constraints=active_constraints.n_constraints,
    )
    active_effective_mask = _informative_observation_mask(active_constraints)
    active_effective_graph = _graph_diagnostics(
        n,
        active_constraints.i[active_effective_mask],
        active_constraints.j[active_effective_mask],
        n_constraints=int(np.count_nonzero(active_effective_mask)),
    )

    messages: list[str] = []
    if candidate_graph.isolated_points:
        messages.append(
            'candidate graph leaves unconstrained points '
            f'{_format_point_list(candidate_graph.isolated_points)}'
        )
    if candidate_graph.n_components > 1:
        messages.append(
            'candidate graph has ' f'{_format_component_counts(candidate_graph)}'
        )
    if np.any(~effective_mask):
        messages.append(
            'zero-confidence candidate rows are excluded from the informative '
            'observation graph and data-identification diagnostics; model '
            'restrictions and penalties are assessed separately'
        )
    if effective_graph.n_components > 1:
        messages.append(
            'candidate pairwise data identify only '
            f'{_format_component_counts(effective_graph)}; relative component '
            'offsets are not identified by the data'
        )
    if active_graph.n_components > 1:
        messages.append(
            'final active graph has ' f'{_format_component_counts(active_graph)}'
        )
    if np.any(mask) and np.any(~active_effective_mask):
        messages.append(
            'zero-confidence active rows are excluded from the active '
            'informative observation graph and data-identification '
            'diagnostics; model restrictions and penalties are assessed '
            'separately'
        )
    identified = _offsets_identified_in_objective(active_effective_graph, model)
    if active_effective_graph.n_components > 1:
        if identified:
            messages.append(
                'final active pairwise data identify only '
                f'{_format_component_counts(active_effective_graph)}; relative '
                'component offsets are selected by the objective rather than '
                'identified by the data'
            )
        elif np.any(model.regularization.strength):
            messages.append(
                'final active pairwise data identify only '
                f'{_format_component_counts(active_effective_graph)}. '
                'At least one informative component lacks an L2 anchor. '
                'Only free model-coupling components can be aligned'
            )
        else:
            messages.append(
                'final active pairwise data identify only '
                f'{_format_component_counts(active_effective_graph)}; relative '
                'component offsets are preserved by the self-consistent gauge '
                'policy rather than identified by the data'
            )

    return ConnectivityDiagnostics(
        unconstrained_points=candidate_graph.isolated_points,
        candidate_graph=candidate_graph,
        effective_graph=effective_graph,
        active_graph=active_graph,
        active_effective_graph=active_effective_graph,
        candidate_offsets_identified_by_data=bool(effective_graph.fully_connected),
        active_offsets_identified_by_data=bool(
            active_effective_graph.fully_connected
        ),
        offsets_identified_in_objective=identified,
        gauge_policy=gauge_policy,
        messages=tuple(messages),
    )


def _penalty_activity(model: FitModel) -> Iterator[np.bool_ | np.ndarray]:
    """A positive strength couples the sites even when the current cost is zero."""
    for penalty in model.penalties:
        yield np.asarray(penalty.strength) > 0.0


def _prepare_rows(model: FitModel) -> tuple[np.ndarray, _HardRows | None]:
    """Collect model coupling and applicable hard rows after full binding."""
    obs = _originating_observations(model, context='FitModel')
    coupling = _informative_observation_mask(obs)
    for enabled in _penalty_activity(model):
        coupling |= enabled
    feasible = model.feasible
    if feasible is None:
        return coupling, None

    shape = (obs.n_constraints,)
    indices = np.flatnonzero(np.broadcast_to(feasible.applicable, shape))
    if not indices.size:
        return coupling, None
    coupling[indices] = True

    def take(value):
        return np.broadcast_to(value, shape)[indices]

    if isinstance(feasible, FixedValue):
        lower = upper = take(feasible.value)
    else:
        lower, upper = take(feasible.lower), take(feasible.upper)

    position = take(feasible.space) == 'position'
    alpha, beta = _working_coefficients(
        obs.distance[indices], obs.distance2[indices], position=position,
    )
    projection = _hard_accepted_measurement_bounds(lower, upper)
    z_lo = _stable_ratio_difference(projection[0], beta, alpha)
    z_hi = _stable_ratio_difference(projection[1], beta, alpha)
    bounds = PowerFitBounds(
        measurement_lower=lower, measurement_upper=upper,
        difference_lower=np.minimum(z_lo, z_hi),
        difference_upper=np.maximum(z_lo, z_hi),
        constraint_indices=tuple(indices.tolist()),
        spaces=tuple(take(feasible.space).tolist()),
        row_ids=tuple(_row_ids(obs)[k] for k in indices),
    )
    return coupling, _HardRows(
        obs, indices, position, alpha, beta, bounds, projection,
    )


def _project_hard_bounds(
    values: np.ndarray,
    lower: np.ndarray | None,
    upper: np.ndarray | None,
) -> np.ndarray:
    """Clip already aligned coordinates to the accepted projection interval."""
    if lower is not None:
        values = np.maximum(values, lower)
    if upper is not None:
        values = np.minimum(values, upper)
    return values


def _upper_edge_bound(value: Fraction) -> float:
    """Round a necessary upper bound up, or omit it on range failure."""

    if abs(value) > sys.float_info.max:
        return math.inf
    rounded = float(value)
    if _fraction(rounded) >= value:
        return rounded
    rounded = math.nextafter(rounded, math.inf)
    if not math.isfinite(rounded) or _fraction(rounded) < value:
        return math.inf
    return rounded


def _hard_certificate_bounds(
    lower: float | np.ndarray,
    upper: float | np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Enclose all differences that can pass the actual rounded row check.

    ADR 0007 bounds both the rounded tolerance comparison and every branch
    of the affine predictor, including cancellation after a common shift.
    These outer bounds are private to the graph, never used for projection.
    """

    u = Fraction(1, 2**53)
    k = 1 + 8 * u
    atol, rtol = _fraction(HARD_ATOL), _fraction(HARD_RTOL)
    lower = np.broadcast_to(lower, alpha.shape)
    upper = np.broadcast_to(upper, alpha.shape)
    z_lo = np.full(alpha.size, -math.inf)
    z_hi = np.full(alpha.size, math.inf)
    previous = None
    for row, (slope, offset) in enumerate(zip(alpha, beta)):
        if not (math.isfinite(slope) and slope > 0 and math.isfinite(offset)):
            continue
        endpoints = lower[row], upper[row]
        if endpoints != previous:
            # Scalar specifications share one exact expansion across rows.
            lo, hi = map(_fraction, endpoints)
            scale = max(abs(lo), abs(hi))
            distance = k * (atol + rtol * scale) / (1 - k * rtol)
            error = 256 * u * (scale + distance)
            lo -= distance + error
            hi += distance + error
            previous = endpoints
        a, b = _fraction(slope), _fraction(offset)
        z_hi[row] = _upper_edge_bound((hi - b) / a)
        z_lo[row] = -_upper_edge_bound((b - lo) / a)
    return z_lo, z_hi


def _edge_units(value: float) -> int:
    """Express a finite binary64 cost exactly in units of 2**-1074."""

    numerator, denominator = value.as_integer_ratio()
    return numerator << (1074 - (denominator.bit_length() - 1))


def _predecessor_cycle(
    start: int,
    predecessors: list[_DifferenceEdge | None],
) -> tuple[_DifferenceEdge, ...]:
    """Enter and close a cycle in at most n predecessor steps each."""

    n = len(predecessors)

    def previous(node: int) -> _DifferenceEdge | None:
        if not 0 <= node < n:
            return None
        edge = predecessors[node]
        if (
            not isinstance(edge, _DifferenceEdge)
            or edge.target != node
            or not 0 <= edge.source < n
        ):
            return None
        return edge

    node = start
    for _ in range(n):
        edge = previous(node)
        if edge is None:
            return ()
        node = edge.source

    root = node
    reverse: list[_DifferenceEdge] = []
    for _ in range(n):
        edge = previous(node)
        if edge is None:
            return ()
        reverse.append(edge)
        node = edge.source
        if node == root:
            return tuple(reversed(reverse))
    return ()


def _verified_hard_conflict(
    cycle: tuple[_DifferenceEdge, ...],
    n: int,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    *,
    fit_indices: np.ndarray | None = None,
) -> HardConstraintConflict | None:
    """Reconstruct the oriented edges and exact sum from the public terms."""

    if not cycle or len(cycle) > n:
        return None
    terms: list[HardConstraintConflictTerm] = []
    total = 0
    for position, edge in enumerate(cycle):
        row = edge.constraint_index
        if not 0 <= row < len(i_idx) or edge.relation not in ('<=', '>='):
            return None
        term = HardConstraintConflictTerm(
            constraint_index=row if fit_indices is None else int(fit_indices[row]),
            site_i=int(i_idx[row]),
            site_j=int(j_idx[row]),
            relation=edge.relation,
            bound_value=float(z_hi[row] if edge.relation == '<=' else z_lo[row]),
        )
        if term.relation == '<=':
            source, target = term.site_j, term.site_i
            cost = term.bound_value
        else:
            source, target = term.site_i, term.site_j
            cost = -term.bound_value
        if (
            not math.isfinite(cost)
            or not (0 <= source < n and 0 <= target < n)
            or (source, target) != (edge.source, edge.target)
            or source != cycle[position - 1].target
        ):
            return None
        units = _edge_units(cost)
        if edge.cost != units:
            return None
        total += units
        terms.append(term)
    if total >= 0:
        return None

    nodes = tuple(edge.source for edge in cycle)
    component = next(
        comp for comp in _connected_components(n, i_idx, j_idx) if nodes[0] in comp
    )
    indices = sorted({term.constraint_index for term in terms})
    return HardConstraintConflict(
        component_nodes=tuple(component),
        cycle_nodes=nodes,
        terms=tuple(terms),
        message=(
            'inconsistent hard separator restrictions on connected component '
            f'{component}. The contradiction cycle uses constraint rows {indices}'
        ),
    )


def _check_hard_feasibility(
    n: int,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    *,
    fit_indices: np.ndarray | None = None,
    warnings: list[str] | None = None,
) -> tuple[bool, HardConstraintConflict | None]:
    """Check supplied difference bounds as-is. Only a certificate rejects."""

    edges: list[_DifferenceEdge] = []
    for row, (i, j, lo, hi) in enumerate(zip(i_idx, j_idx, z_lo, z_hi)):
        if math.isfinite(hi):
            edges.append(
                _DifferenceEdge(int(j), int(i), _edge_units(float(hi)), row, '<=')
            )
        if math.isfinite(lo):
            edges.append(
                _DifferenceEdge(int(i), int(j), _edge_units(-float(lo)), row, '>=')
            )

    # Zero labels give a virtual source for every component. No measurement
    # tolerance belongs in this exact difference-space relaxation.
    distances = [0] * n
    predecessors: list[_DifferenceEdge | None] = [None] * n
    # Keep distinct final-pass targets so a broken predecessor chain cannot
    # obscure a certificate in a different component.
    final_updates: dict[int, None] = {}
    for step in range(n):
        updated = False
        for edge in edges:
            candidate = distances[edge.source] + edge.cost
            if candidate < distances[edge.target]:
                distances[edge.target] = candidate
                predecessors[edge.target] = edge
                updated = True
                if step == n - 1:
                    final_updates[edge.target] = None
        if not updated:
            break

    for start in reversed(final_updates):
        cycle = _predecessor_cycle(start, predecessors)
        conflict = _verified_hard_conflict(
            cycle, n, i_idx, j_idx, z_lo, z_hi, fit_indices=fit_indices,
        )
        if conflict is not None:
            return False, conflict

    if warnings is not None and (final_updates or len(edges) < 2 * len(i_idx)):
        warnings.append(
            'hard feasibility precheck incomplete because a bound or cycle '
            'could not be certified. All hard rows remain in the fit.'
        )
    return True, None


def _requires_admm(model: FitModel, *, has_hard_constraints: bool) -> bool:
    if has_hard_constraints:
        return True
    if any(np.any(enabled) for enabled in _penalty_activity(model)):
        return True
    return not isinstance(model.mismatch, SquaredLoss)


def _mismatch_derivatives(
    y: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    mismatch: SquaredLoss | HuberLoss,
) -> tuple[np.ndarray, np.ndarray]:
    _, first, second = _objective_mismatch_terms(
        y,
        target,
        confidence,
        mismatch,
        evaluate_value=False,
    )
    return first, second


def _penalty_derivatives(
    y: np.ndarray,
    penalty: SoftIntervalPenalty
    | ExponentialBoundaryPenalty
    | ReciprocalBoundaryPenalty,
) -> tuple[np.ndarray, np.ndarray]:
    _, first, second = _penalty_terms(
        y,
        penalty,
        evaluate_value=False,
    )
    return first, second
