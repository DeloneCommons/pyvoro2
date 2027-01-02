"""Native numerical solvers for fitting power weights."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
import sys
from typing import Literal, Sequence

import numpy as np

from ..._internal.validation import (
    require_nonnegative_index,
    require_positive_finite_real,
    require_positive_index,
    require_string_choice,
    require_unmasked,
)
from ..._internal.weight_transforms import validate_weight_representation_options

from ._admm_stopping import _dual_converged, _primal_converged
from ._objective import (
    _active_scalar_penalties,
    _hard_row_status,
    _l2_value,
    _mismatch_values_from_affine,
)
from ._numerics import (
    _stable_affine_difference,
    _stable_affine_residual,
    _stable_product_scalar,
    _stable_ratio_product,
    _stable_scaled_difference,
    _stable_sum,
    _stable_sum_products_sign,
    _stable_sum_scalar,
    _stable_weighted_average,
)
from ._scalar_prox import (
    _batch_spec_supported,
    _compile_scalar_prox_spec,
    _penalties_inactive_at,
    _ScalarProxError,
    _ScalarProxSpec,
    _solve_scalar_prox_batch_ordinary,
    _solve_scalar_prox_coordinate,
)
from ._quadratic import (
    QuadraticNumericalError,
    QuadraticWeightSystem,
    _gauge_mean,
    _require_scipy_sparse,
    _shift_to_required_mean,
    certify_quadratic_component_candidate,
    solve_quadratic_component,
)
from .constraints import (
    _separator_points,
    _canonical_space,
    _SpaceInput,
    DomainAny,
    SeparatorObservations,
    resolve_separator_observations,
)
from ._identity import _bind_fitting_source, _bind_originating_observations
from .model import (
    FitModel, HuberLoss, ScalarPenalty, SquaredLoss, _model_specification,
    _free_components, _site_strengths,
)
from .problem import (
    _align_component_mean,
    _assemble_power_fit_problem,
    build_power_fit_result as _build_power_fit_result,
    _compute_edge_diagnostics,
    _connected_components,
    _FitGaugeError,
    _FitRadiusConversionError,
    _HardRows,
    _InvalidFitSuccessError,
    _penalty_activity,
    _penalty_blocks,
    _project_hard_bounds,
    _requires_admm,
    _require_working_geometry,
    _soft_objective_is_finite,
    _working_coefficients,
    SeparatorFitProblem,
)
from .types import (
    ConnectivityDiagnostics,
    SeparatorFitResult,
)


class ConnectivityDiagnosticsError(ValueError):
    """Raised when connectivity_check='raise' detects a graph issue."""

    def __init__(
        self,
        message: str,
        diagnostics: ConnectivityDiagnostics,
    ) -> None:
        super().__init__(message, diagnostics)
        self.diagnostics = diagnostics

    def __str__(self) -> str:
        return str(self.args[0])


class _NumericalFailure(RuntimeError):
    """Raised when the numerical backend fails before producing a result."""


class _IterativeNumericalFailure(_NumericalFailure):
    """Carry completed ADMM work and budget exhaustion through late failures."""

    def __init__(self, message: str, *, n_iter: int, exhausted: bool) -> None:
        super().__init__(message)
        self.n_iter = int(n_iter)
        self.exhausted = exhausted


@dataclass(frozen=True, slots=True)
class _HuberReplacement:
    """Keep the original block until the complete fit can be represented."""

    weights: np.ndarray
    ordinary: np.ndarray
    ordinary_failure: str | None


def _numerical_failure_result(
    problem: SeparatorFitProblem,
    constraints: SeparatorObservations,
    *,
    solver: str,
    linear_backend: str | None,
    n_iter: int,
    warnings_list: list[str],
    connectivity: ConnectivityDiagnostics | None,
    error: Exception,
) -> SeparatorFitResult:
    """Build the existing structured result for a numerical solver failure."""

    detail = error.reason if isinstance(error, _InvalidFitSuccessError) else str(error)
    problem._add_precheck_warnings(warnings_list)
    warnings_list.append(f'numerical solver failure: {detail}')
    result = SeparatorFitResult(
        status='numerical_failure',
        status_detail=detail,
        hard_feasible=problem.hard_feasible,
        weights=None,
        radii=None,
        weight_shift=None,
        measurement=constraints.measurement,
        target=np.asarray(problem.measurement_target, dtype=np.float64),
        predicted=None,
        predicted_fraction=None,
        predicted_position=None,
        residuals=None,
        rms_residual=None,
        max_residual=None,
        used_shifts=np.asarray(constraints.shifts),
        solver=solver,
        linear_backend=linear_backend,
        n_iter=int(n_iter),
        converged=False,
        conflict=problem.hard_conflict,
        warnings=tuple(warnings_list),
        connectivity=connectivity,
        edge_diagnostics=_compute_edge_diagnostics(
            problem.constraints,
            weights=None,
        ),
        objective_breakdown=None,
    )
    _bind_originating_observations(result, constraints)
    result._bind_fit_model(problem._resolved_model)
    return result


@dataclass(frozen=True, slots=True)
class _FitComponent:
    """Site and fit indices in owner order, with component-local incidence."""

    sites: np.ndarray
    rows: np.ndarray
    i: np.ndarray
    j: np.ndarray
    hard_indices: np.ndarray
    pure: bool
    required_mean: float | None
    strength: float | np.ndarray


def _fit_components(problem: SeparatorFitProblem) -> Iterator[_FitComponent]:
    """Partition enabled rows once. Singletons already hold their references."""
    obs = problem.constraints
    nodes = problem._model_coupling_components()
    strength = problem.regularization_strength
    owner = np.empty(obs.n_points, dtype=np.intp)
    groups: list[list[int]] = [[] for _ in nodes]
    for k, sites in enumerate(nodes):
        owner[sites] = k
    for row in np.flatnonzero(problem.offset_identifying_constraint_mask):
        groups[owner[obs.i[row]]].append(row)

    hard = problem._hard_rows
    compact = np.full(obs.n_constraints, -1, dtype=np.intp)
    if hard is not None:
        compact[hard.indices] = np.arange(hard.indices.size)
    penalties = np.zeros(obs.n_constraints, dtype=bool)
    for enabled in _penalty_activity(problem._resolved_model):
        penalties |= enabled
    squared = isinstance(problem.model.mismatch, SquaredLoss)
    for sites, group in zip(nodes, groups):
        if not group:
            continue
        indices = np.asarray(sites, dtype=np.intp)
        rows = np.asarray(group, dtype=np.intp)
        hard_indices = compact[rows]
        hard_indices = hard_indices[hard_indices >= 0]
        required_mean = None
        local = strength[indices] if isinstance(strength, np.ndarray) else strength
        if len(nodes) > 1 and not np.any(local):
            required_mean = _gauge_mean(problem.regularization_reference[indices])
        yield _FitComponent(
            indices, rows,
            np.searchsorted(indices, obs.i[rows]),
            np.searchsorted(indices, obs.j[rows]),
            hard_indices,
            squared and not hard_indices.size and not np.any(penalties[rows]),
            required_mean, local,
        )


@dataclass(frozen=True, slots=True)
class _ComponentBounds:
    """Only original finite bounds enter the hard test. Project on all coordinates."""

    coordinates: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    projection: tuple[np.ndarray, np.ndarray]


def _component_bounds(
    hard: _HardRows | None, indices: np.ndarray, coordinates: np.ndarray, size: int,
) -> _ComponentBounds | None:
    if hard is None or not indices.size:
        return None
    lower = np.full(size, -np.inf)
    upper = np.full(size, np.inf)
    lower[coordinates] = hard.projection[0][indices]
    upper[coordinates] = hard.projection[1][indices]
    return _ComponentBounds(
        coordinates, hard.bounds.measurement_lower[indices],
        hard.bounds.measurement_upper[indices], (lower, upper),
    )


def _certify_final_quadratic_weights(
    problem: SeparatorFitProblem,
    weights: np.ndarray,
    components: list[_FitComponent],
    *,
    backend: Literal['dense', 'sparse'],
    components_already_certified: bool,
) -> np.ndarray:
    """Apply the final gauge and C1 only to pure components, including recovery."""
    candidate = weights.copy()
    reference = problem.regularization_reference
    target = problem.loss_target
    confidence = problem.confidence
    for component in components:
        sites, rows = component.sites, component.rows

        def align(values: np.ndarray) -> np.ndarray:
            if component.required_mean is None:
                return values
            return _align_component_mean(values, component.required_mean)

        current = weights[sites]
        final = align(current)
        if components_already_certified and np.array_equal(final, current):
            # The direct solver proved this exact binary64 vector.
            continue
        for allow_recovery in (True, False):
            certified = certify_quadratic_component_candidate(
                component.i, component.j, problem.alpha[rows], problem.beta[rows],
                target[rows], confidence[rows], reference[sites],
                component.strength, final, backend=backend,
                allow_recovery=allow_recovery, required_mean=component.required_mean,
            )
            if np.array_equal(certified, final):
                break
            if not allow_recovery:
                raise QuadraticNumericalError(
                    'quadratic recovery changed the final gauge-canonical candidate'
                )
            final = align(certified)
        candidate[sites] = final
    return candidate


@dataclass(slots=True)
class _DirectWork:
    """Track attempted and completed components across numerical failures."""

    started: bool = False
    completed: bool = False

    def solve(
        self, problem: SeparatorFitProblem, backend: Literal['dense', 'sparse'],
    ) -> np.ndarray:
        # Isolates (including empty fits) keep their reference or zero.
        weights = problem.regularization_reference.copy()
        components = []
        target = problem.loss_target
        for component in _fit_components(problem):
            if not component.pure:
                raise ValueError('direct solve requires pure quadratic components')
            self.started = True
            sites, rows = component.sites, component.rows
            values = _solve_component_direct(
                component.i, component.j, problem.alpha[rows], problem.beta[rows],
                target[rows], problem.confidence[rows],
                problem.regularization_reference[sites], component.strength,
                backend=backend, required_mean=component.required_mean,
            )
            if not np.all(np.isfinite(values)):
                raise QuadraticNumericalError('component returned non-finite weights')
            weights[sites] = values
            self.completed = True
            components.append(component)
        return _certify_final_quadratic_weights(
            problem, weights, components, backend=backend,
            components_already_certified=True,
        )


def fit_weights_from_separators(
    points: np.ndarray,
    constraints: SeparatorObservations | list[tuple] | tuple[tuple, ...],
    *,
    measurement: _SpaceInput = 'fraction',
    domain: DomainAny | None = None,
    ids: Sequence[int | np.integer] | np.ndarray | None = None,
    index_mode: Literal['index', 'id'] = 'index',
    image: Literal['nearest', 'given_only'] = 'nearest',
    image_search: int = 1,
    confidence: list[float] | tuple[float, ...] | np.ndarray | None = None,
    model: FitModel | None = None,
    r_min: float = 0.0,
    weight_shift: float | None = None,
    solver: Literal['direct', 'admm'] = 'direct',
    linear_backend: Literal['dense', 'sparse'] = 'dense',
    admm_max_iter: int = 2000,
    admm_rho: float = 1.0,
    admm_abs_tol: float = 1e-6,
    admm_rel_tol: float = 1e-5,
    connectivity_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'warn',
) -> SeparatorFitResult:
    """Fit power weights from resolved pairwise separator observations.

    Bind observation vectors with ``model.bind(observations)`` before fitting.
    L2 strengths and references alone need no explicit binding. A strength
    vector belongs to the squared-loss family. Squared loss uses one unit
    across all observations. Hard conditions and ordered penalties may use
    other units. Returned residuals keep the source measurement unit.

    ``solver='direct'`` solves a purely quadratic model directly.
    ``solver='admm'`` executes ADMM whenever a component solve is required and
    is required for Huber mismatch, positive-strength penalty rows or applicable
    hard restrictions. A scalar penalty on zero rows requires no work.
    A no-work fit reports ``solver='none'`` and
    ``linear_backend=None``.  ``linear_backend`` selects dense NumPy or
    explicitly requested sparse SciPy linear algebra without size-based
    switching.  Zero-strength penalties are absent and do not force ADMM.
    A site isolated in the model-coupling graph takes its reference weight
    or zero. Successful fits satisfy the hard rows after final gauge changes.
    Only a certified contradiction can stop a hard-constrained solve as
    ``infeasible_hard_constraints``. Otherwise ``hard_feasible=True`` leaves
    feasibility undecided and the solver continues.
    For unconstrained squared loss with optional L2, both methods certify
    the continuous objective gap on the returned weights in each component.
    Failure to prove the bound gives ``numerical_failure`` without weights
    or an objective breakdown. A rounded total of zero can hide nonzero
    residuals.
    Huber fits have no such gap bound. When a required component shift
    increases a tied positive cost, ADMM can retry the shift while
    preserving the stored weight differences and the stopping checks.
    Supported numerical failure of the optional direct ADMM warm start falls
    back to the reference or zero initialization.
    """
    measurement = _canonical_space(measurement)
    index_mode = require_string_choice(
        index_mode,
        name='index_mode',
        choices=('index', 'id'),
    )
    image = require_string_choice(
        image,
        name='image',
        choices=('nearest', 'given_only'),
    )
    solver = require_string_choice(
        solver,
        name='solver',
        choices=('direct', 'admm'),
    )
    linear_backend = require_string_choice(
        linear_backend,
        name='linear_backend',
        choices=('dense', 'sparse'),
    )
    connectivity_check = require_string_choice(
        connectivity_check,
        name='connectivity_check',
        choices=('none', 'diagnose', 'warn', 'raise'),
    )
    image_search_value = require_nonnegative_index(
        image_search,
        name='image_search',
        maximum=sys.maxsize,
    )
    admm_max_iter_value = require_positive_index(
        admm_max_iter,
        name='admm_max_iter',
        maximum=sys.maxsize,
    )
    admm_rho_value = require_positive_finite_real(admm_rho, name='admm_rho')
    admm_abs_tol_value = require_positive_finite_real(
        admm_abs_tol,
        name='admm_abs_tol',
    )
    admm_rel_tol_value = require_positive_finite_real(
        admm_rel_tol,
        name='admm_rel_tol',
    )
    r_min_value, weight_shift_value = validate_weight_representation_options(
        r_min,
        weight_shift,
    )

    pts = _separator_points(points)

    model = _model_specification(model)
    if isinstance(constraints, SeparatorObservations):
        require_unmasked(ids, name='ids')
        require_unmasked(confidence, name='confidence')
        resolved = constraints
        require_unmasked(resolved.n_points, name='n_points')
        if resolved.n_points != pts.shape[0]:
            raise ValueError('resolved constraints do not match the number of points')
        if resolved.dim != pts.shape[1]:
            raise ValueError('resolved constraints do not match the point dimension')
    else:
        resolved = resolve_separator_observations(
            pts,
            constraints,
            measurement=measurement,
            domain=domain,
            ids=ids,
            index_mode=index_mode,
            image=image,
            image_search=image_search_value,
            confidence=confidence,
            allow_empty=True,
        )

    model = model.bind(resolved)
    _bind_fitting_source(resolved, pts, domain)

    if linear_backend == 'sparse':
        _require_scipy_sparse()
    return _fit_power_weights_resolved(
        _assemble_power_fit_problem(model),
        r_min=r_min_value,
        weight_shift=weight_shift_value,
        solver=solver,
        linear_backend=linear_backend,
        admm_max_iter=admm_max_iter_value,
        admm_rho=admm_rho_value,
        admm_abs_tol=admm_abs_tol_value,
        admm_rel_tol=admm_rel_tol_value,
        connectivity_check=connectivity_check,
    )


def _check_solver_compatibility(
    model: FitModel,
    solver: Literal['direct', 'admm'],
    *,
    name: str = 'solver',
) -> bool:
    """Check capabilities without assembling or testing any hard bounds."""
    has_hard = (
        model.feasible is not None and model._observations.n_constraints > 0
        and bool(np.any(model.feasible.applicable))
    )
    requires_admm = _requires_admm(model, has_hard_constraints=has_hard)
    if solver == 'direct' and requires_admm:
        raise ValueError(
            f"{name}='direct' cannot be used with hard constraints, "
            "non-quadratic mismatch, or active scalar penalties; select "
            f"{name}='admm'"
        )
    return requires_admm


def _fit_power_weights_resolved(
    problem: SeparatorFitProblem,
    *,
    r_min: float,
    weight_shift: float | None,
    solver: Literal['direct', 'admm'],
    linear_backend: Literal['dense', 'sparse'],
    admm_max_iter: int,
    admm_rho: float,
    admm_abs_tol: float,
    admm_rel_tol: float,
    connectivity_check: Literal['none', 'diagnose', 'warn', 'raise'],
) -> SeparatorFitResult:
    """Solve an assembled fixed problem, including an active selection or refit."""
    problem._check_operands()
    _require_working_geometry(problem)
    solver = require_string_choice(
        solver,
        name='solver',
        choices=('direct', 'admm'),
    )
    linear_backend = require_string_choice(
        linear_backend,
        name='linear_backend',
        choices=('dense', 'sparse'),
    )
    connectivity_check = require_string_choice(
        connectivity_check,
        name='connectivity_check',
        choices=('none', 'diagnose', 'warn', 'raise'),
    )
    admm_max_iter = require_positive_index(
        admm_max_iter,
        name='admm_max_iter',
        maximum=sys.maxsize,
    )
    admm_rho = require_positive_finite_real(admm_rho, name='admm_rho')
    admm_abs_tol = require_positive_finite_real(
        admm_abs_tol,
        name='admm_abs_tol',
    )
    admm_rel_tol = require_positive_finite_real(
        admm_rel_tol,
        name='admm_rel_tol',
    )
    r_min, weight_shift = validate_weight_representation_options(
        r_min,
        weight_shift,
    )
    model = problem._resolved_model
    constraints = problem.constraints
    n = int(constraints.n_points)
    m = int(constraints.n_constraints)
    warnings_list = list(constraints.warnings)
    _check_solver_compatibility(model, solver)
    if linear_backend == 'sparse':
        _require_scipy_sparse()
    reference = (
        None
        if problem.model.regularization.reference is None
        else problem.regularization_reference
    )

    connectivity = None if connectivity_check == 'none' else problem.connectivity
    if connectivity is not None:
        _apply_connectivity_policy(connectivity_check, connectivity, warnings_list)

    if problem.hard_conflict is not None:
        warnings_list.append('hard feasibility check failed before optimization')
        warnings_list.append(problem.hard_conflict.message)
        result = SeparatorFitResult(
            status='infeasible_hard_constraints',
            status_detail=problem.hard_conflict.message,
            hard_feasible=False,
            weights=None,
            radii=None,
            weight_shift=None,
            measurement=constraints.measurement,
            target=np.asarray(problem.measurement_target, dtype=np.float64),
            predicted=None,
            predicted_fraction=None,
            predicted_position=None,
            residuals=None,
            rms_residual=None,
            max_residual=None,
            used_shifts=np.asarray(constraints.shifts),
            solver='none',
            linear_backend=None,
            n_iter=0,
            converged=False,
            conflict=problem.hard_conflict,
            warnings=tuple(warnings_list),
            connectivity=connectivity,
            edge_diagnostics=_compute_edge_diagnostics(
                problem.constraints,
                weights=None,
            ),
            objective_breakdown=None,
        )
        _bind_originating_observations(result, constraints)
        result._bind_fit_model(model)
        return result

    if m == 0:
        if np.any(problem.regularization_strength):
            weights = problem.regularization_reference.copy()
            warnings_list.append(
                'empty constraint set; using the regularization-only solution'
            )
        elif reference is not None:
            weights = reference.copy()
            warnings_list.append(
                'empty constraint set; no pair data are present, so weights '
                'follow the zero-strength reference gauge convention'
            )
        else:
            weights = np.zeros(n, dtype=np.float64)
            warnings_list.append(
                'empty constraint set; returning the mean-zero gauge solution'
            )
        try:
            result = _build_power_fit_result(
                problem,
                weights,
                solver='none',
                linear_backend=None,
                status='optimal',
                converged=True,
                n_iter=0,
                warnings=tuple(warnings_list),
                canonicalize_gauge=True,
                r_min=r_min,
                weight_shift=weight_shift,
            )
        except _InvalidFitSuccessError as exc:
            return _numerical_failure_result(
                problem,
                constraints,
                solver='none',
                linear_backend=None,
                n_iter=0,
                warnings_list=warnings_list,
                connectivity=connectivity,
                error=exc,
            )
        if connectivity is None:
            result = replace(result, connectivity=None)
            return _bind_originating_observations(result, constraints)
        return result

    converged_all = True
    status_detail = None
    n_iter_max = 0
    solver_ran = False
    pure_components: list[_FitComponent] = []
    replacements: list[tuple[np.ndarray, _HuberReplacement]] = []

    def record_admm_work(steps: int, *, exhausted: bool) -> None:
        nonlocal n_iter_max, converged_all, status_detail
        n_iter_max = max(n_iter_max, steps)
        if exhausted and converged_all:
            converged_all = False
            status_detail = 'iterative solver reached max_iter before convergence'
            warnings_list.append(status_detail)

    try:
        if solver == 'direct':
            work = _DirectWork()
            try:
                weights = work.solve(problem, linear_backend)
            finally:
                solver_ran = work.started
                n_iter_max = int(work.completed)
        else:
            weights = problem.regularization_reference.copy()
            for component in _fit_components(problem):
                if component.pure:
                    pure_components.append(component)
                idx_nodes = component.sites
                w0_c = problem.regularization_reference[idx_nodes]
                solver_ran = True
                coordinates = _admm_coordinates(problem, component)
                try:
                    w_c, iters, conv = _solve_component_admm(
                        coordinates, w0_c,
                        model=model,
                        lambda_regularize=component.strength,
                        backend=linear_backend,
                        required_mean=component.required_mean,
                        rho=admm_rho,
                        max_iter=admm_max_iter,
                        tol_abs=admm_abs_tol,
                        tol_rel=admm_rel_tol,
                        pure=component.pure,
                    )
                except _IterativeNumericalFailure as exc:
                    record_admm_work(exc.n_iter, exhausted=exc.exhausted)
                    raise
                record_admm_work(iters, exhausted=not conv)
                if isinstance(w_c, _HuberReplacement):
                    replacements.append((idx_nodes, w_c))
                    w_c = w_c.weights
                if not np.all(np.isfinite(w_c)):
                    raise _NumericalFailure(
                        'component solver returned non-finite weights'
                    )
                weights[idx_nodes] = w_c
            if not np.all(np.isfinite(weights)):
                raise _NumericalFailure('assembled weight vector is non-finite')
            if converged_all and pure_components:
                weights = _certify_final_quadratic_weights(
                    problem,
                    weights,
                    pure_components,
                    backend=linear_backend,
                    components_already_certified=False,
                )

        def build_result(values: np.ndarray) -> SeparatorFitResult:
            result = _build_power_fit_result(
                problem,
                values,
                solver=solver if solver_ran else 'none',
                linear_backend=linear_backend if solver_ran else None,
                status='optimal' if converged_all else 'max_iter',
                status_detail=status_detail,
                converged=bool(converged_all),
                n_iter=int(n_iter_max),
                warnings=tuple(warnings_list),
                canonicalize_gauge=False,
                r_min=r_min,
                weight_shift=weight_shift,
            )
            if (
                result.objective_breakdown is None
                or not _soft_objective_is_finite(result.objective_breakdown)
            ):
                raise _NumericalFailure('solver produced a non-finite soft objective')
            return result

        try:
            result = build_result(weights)
        except (
            FloatingPointError, OverflowError, _NumericalFailure,
            _InvalidFitSuccessError, _FitGaugeError, _FitRadiusConversionError,
        ):
            if not replacements:
                raise
            # One radius shift serves all blocks. Rebuild the entire ordinary
            # fit once, and only if every original passed its outgoing checks.
            for _, replacement in replacements:
                if replacement.ordinary_failure is not None:
                    raise _NumericalFailure(replacement.ordinary_failure)
            for sites, replacement in replacements:
                weights[sites] = replacement.ordinary
            result = build_result(weights)
        if connectivity is None:
            result = replace(result, connectivity=None)
            return _bind_originating_observations(result, constraints)
        return result
    except (
        np.linalg.LinAlgError,
        FloatingPointError,
        OverflowError,
        QuadraticNumericalError,
        _NumericalFailure,
        _InvalidFitSuccessError,
        _FitGaugeError,
        _FitRadiusConversionError,
    ) as exc:
        # A failed default shift after a completed solve is numerical.
        # Explicit representation controls and no-work fits keep their error.
        if isinstance(exc, _FitRadiusConversionError) and (
            n_iter_max == 0 or weight_shift is not None or r_min != 0.0
        ):
            raise
        return _numerical_failure_result(
            problem,
            constraints,
            solver=solver if solver_ran else 'none',
            linear_backend=linear_backend if solver_ran else None,
            n_iter=n_iter_max,
            warnings_list=warnings_list,
            connectivity=connectivity,
            error=exc,
        )


def _solve_component_direct(
    I: np.ndarray,
    J: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    w0: np.ndarray,
    lambda_regularize: float | np.ndarray,
    *,
    backend: Literal['dense', 'sparse'],
    required_mean: float | None = None,
) -> np.ndarray:
    """Solve one component through the requested certified backend."""

    return solve_quadratic_component(
        I,
        J,
        alpha,
        beta,
        target,
        confidence,
        w0,
        lambda_regularize,
        backend=backend,
        required_mean=required_mean,
    )


def _solve_component_analytic(
    I: np.ndarray,
    J: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    w0: np.ndarray,
    lambda_regularize: float,
) -> np.ndarray:
    """Private dense-direct helper retained for focused internal tests."""

    return _solve_component_direct(
        I,
        J,
        alpha,
        beta,
        target,
        confidence,
        w0,
        lambda_regularize,
        backend='dense',
    )


def _solve_component_sparse(
    I: np.ndarray,
    J: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    w0: np.ndarray,
    lambda_regularize: float,
) -> np.ndarray:
    """Solve one component through certified sparse least squares."""

    return _solve_component_direct(
        I,
        J,
        alpha,
        beta,
        target,
        confidence,
        w0,
        lambda_regularize,
        backend='sparse',
    )


def _admm_warm_start_weights(
    I: np.ndarray,
    J: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    w0: np.ndarray,
    *,
    lambda_regularize: float | np.ndarray,
    backend: Literal['dense', 'sparse'],
) -> np.ndarray:
    """Return an optional direct warm start or the safe reference/zero seed."""

    n_c = w0.size
    strengths = _site_strengths(lambda_regularize, n_c)
    anchored = strengths > 0.
    data = confidence > 0.0
    # Hard and soft bridges disappear from the optional data system.
    # A single gauge suffices only for one connected, wholly free block.
    eligible = np.any(data)
    if eligible and not np.all(anchored):
        components = _connected_components(n_c, I[data], J[data])
        eligible = (
            not _free_components(components, strengths) if np.any(anchored)
            else len(components) == 1
        )
    if eligible:
        try:
            return _solve_component_direct(
                I[data], J[data], alpha[data], beta[data],
                target[data], confidence[data], w0, lambda_regularize,
                backend=backend,
            )
        except (
            np.linalg.LinAlgError,
            FloatingPointError,
            OverflowError,
            QuadraticNumericalError,
            _NumericalFailure,
        ):
            # The warm start is acceleration only.  Its supported
            # linear-algebra failure must not prevent ADMM from continuing.
            pass
    # A disabled reference can be arbitrarily far from the working scale.
    return np.where(anchored, w0, 0.)


def _mismatch_component_objective(
    alpha: np.ndarray,
    beta: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    weights: np.ndarray,
    I: np.ndarray,
    J: np.ndarray,
    reference: np.ndarray,
    lambda_regularize: float | np.ndarray,
    mismatch: SquaredLoss | HuberLoss,
) -> float:
    """Return the authoritative local mismatch-plus-L2 objective."""

    rows = _mismatch_values_from_affine(
        beta,
        alpha,
        weights[I],
        weights[J],
        target,
        confidence,
        mismatch,
    )
    regularization = _l2_value(
        weights,
        reference,
        lambda_regularize,
    )
    return _stable_sum_scalar(*rows.tolist(), regularization)


def _materially_better_huber_objective(candidate: float, other: float) -> bool:
    """Use the same comparison for candidate selection and gauge changes."""

    tolerance = _stable_product_scalar(
        64.0 * np.finfo(np.float64).eps,
        max(abs(candidate), abs(other)),
    )
    return other - candidate > tolerance


def _recover_huber_shift(
    ordinary: np.ndarray,
    stored: np.ndarray,
    best_cost: float,
    required_mean: float,
    objective: Callable[[np.ndarray], float],
    check_terminal: Callable[[np.ndarray], None],
) -> _HuberReplacement | None:
    """Try two translations of the stored vector on an exact positive tie."""
    try:
        winner_cost = objective(ordinary)
    except (FloatingPointError, OverflowError, _NumericalFailure):
        return None
    better = _materially_better_huber_objective
    if not np.isfinite(winner_cost) or not better(best_cost, winner_cost):
        return None

    winner = None
    for pivot in (np.min(stored), np.max(stored)):
        try:
            relative = _stable_scaled_difference(stored, pivot, 1.0)
            candidate = _shift_to_required_mean(relative, required_mean)
            if (
                not np.all(np.isfinite(candidate))
                or _gauge_mean(candidate) != required_mean
                or not np.array_equal(
                    _align_component_mean(candidate, required_mean), candidate,
                )
            ):
                continue
            # Rounded differences can agree even when the exact shifts differ.
            change = _stable_sum_products_sign((
                (candidate,), (-1., candidate[0]), (-1., stored), (stored[0],),
            ))
            if np.any(change):
                continue
            cost = objective(candidate)
            if (
                not np.isfinite(cost)
                or better(best_cost, cost)
                or not better(cost, winner_cost)
            ):
                continue
            check_terminal(candidate)
        except (
            FloatingPointError, OverflowError, QuadraticNumericalError,
            _FitGaugeError, _NumericalFailure,
        ):
            continue
        winner, winner_cost = candidate, cost
    if winner is None:
        return None
    # A passing replacement can rescue a failed ordinary primal check.
    failure = None
    try:
        check_terminal(ordinary)
    except (FloatingPointError, OverflowError, _NumericalFailure) as exc:
        failure = str(exc)
    return _HuberReplacement(winner, ordinary, failure)


_ProxGroups = tuple[tuple[np.ndarray, _ScalarProxSpec], ...]
_PenaltyBlock = tuple[np.ndarray, int, ScalarPenalty]


@dataclass(frozen=True, slots=True)
class _AdmmCoordinates:
    """One coordinate for each enabled (fit row, unit) in this component."""

    fit_rows: np.ndarray
    local_rows: np.ndarray
    position: np.ndarray
    i: np.ndarray
    j: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    target: np.ndarray
    confidence: np.ndarray
    bounds: _ComponentBounds | None
    groups: _ProxGroups
    unit_blocks: tuple[slice | np.ndarray, ...]


def _compile_prox_groups(
    model: FitModel, blocks: list[_PenaltyBlock], lookup: np.ndarray, size: int,
) -> _ProxGroups:
    """Group only identical ordered lists of enabled scalar terms."""
    if not blocks:
        return ()
    # Common scalar case, including a second unit used only by hard rows.
    unit = blocks[0][1]
    if all(u == unit and indices.size == len(lookup) for indices, u, _ in blocks):
        terms = tuple(term for _, _, term in blocks)
        return ((lookup[:, unit], _compile_scalar_prox_spec(model, penalties=terms)),)

    sequences: list[list[ScalarPenalty]] = [[] for _ in range(size)]
    for indices, unit, term in blocks:
        for k in lookup[indices, unit]:
            sequences[k].append(term)
    groups: dict[tuple[ScalarPenalty, ...], list[int]] = {}
    for k, sequence in enumerate(sequences):
        if sequence:
            groups.setdefault(tuple(sequence), []).append(k)
    return tuple(
        (np.asarray(indices), _compile_scalar_prox_spec(model, penalties=penalties))
        for penalties, indices in groups.items()
    )


def _admm_coordinates(
    problem: SeparatorFitProblem, component: _FitComponent,
) -> _AdmmCoordinates:
    """Join data, applicable hard rows and enabled penalties by local row and unit."""
    obs, model = problem.constraints, problem._resolved_model
    rows = component.rows
    # Columns 0 and 1 are fraction and position. Omit a contribution before
    # arithmetic, even if a different term needs this row in the same unit.
    loss_unit = int(problem.loss_space == 'position')
    enabled = np.zeros((rows.size, 2), dtype=bool)
    enabled[:, loss_unit] = obs.confidence[rows] > 0.0
    hard, compact = problem._hard_rows, component.hard_indices
    if hard is not None and compact.size:
        hard_rows = np.searchsorted(rows, hard.indices[compact])
        hard_units = hard.position[compact].astype(np.intp)
        enabled[hard_rows, hard_units] = True
    blocks: list[_PenaltyBlock] = []
    for penalty in model.penalties:
        unit = int(penalty.space == 'position')
        for indices, term in _penalty_blocks(penalty, rows):
            enabled[indices, unit] = True
            blocks.append((indices, unit, term))

    local, units = np.nonzero(enabled)
    size = local.size
    fit_rows = rows[local]
    position = units == 1
    lookup = np.full(enabled.shape, -1, dtype=np.intp)
    lookup[local, units] = np.arange(size)
    bounds = None
    if hard is not None and compact.size:
        bounds = _component_bounds(hard, compact, lookup[hard_rows, hard_units], size)
    try:
        groups = _compile_prox_groups(model, blocks, lookup, size)
    except (TypeError, ValueError) as exc:
        raise _NumericalFailure(
            f'invalid compiled scalar proximal objective: {exc}'
        ) from exc

    in_loss = units == loss_unit
    alpha, beta = problem.alpha[fit_rows], problem.beta[fit_rows]
    if not np.all(in_loss):
        other = fit_rows[~in_loss]
        alpha[~in_loss], beta[~in_loss] = _working_coefficients(
            obs.distance[other], obs.distance2[other], position=position[~in_loss],
        )
    confidence = np.where(in_loss, obs.confidence[fit_rows], 0.0)
    data = confidence > 0.0
    target = np.zeros(size)
    target[data] = problem.loss_target[fit_rows[data]]
    unit_blocks = (
        (np.flatnonzero(~position), np.flatnonzero(position))
        if np.any(position) and not np.all(position) else (slice(None),)
    )
    return _AdmmCoordinates(
        fit_rows, local, position, component.i[local], component.j[local],
        alpha, beta, target, confidence, bounds, groups, unit_blocks,
    )


def _admm_weight_system(
    coordinates: _AdmmCoordinates, reference: np.ndarray, lam: float | np.ndarray,
    rho: float,
    backend: Literal['dense', 'sparse'],
) -> QuadraticWeightSystem:
    """Factor rho G.T G + diag(lam) once, including hard- and soft-only rows."""
    c = coordinates
    # A missing mismatch gives no data-based scale hint. The accepted
    # endpoints are separate hints for the corresponding hard coordinates.
    hint = np.where(c.confidence > 0.0, c.target, c.beta)
    hints = () if c.bounds is None else tuple(
        np.where(np.isfinite(bound), bound, hint) for bound in c.bounds.projection
    )
    return QuadraticWeightSystem.build(
        c.i, c.j, c.alpha, c.beta, hint, np.full(c.alpha.shape, rho),
        reference, lam, backend=backend, rhs_hints=hints,
    )


def _solve_component_admm(
    coordinates: _AdmmCoordinates,
    w0: np.ndarray,
    *,
    model: FitModel,
    lambda_regularize: float | np.ndarray,
    backend: Literal['dense', 'sparse'],
    required_mean: float | None,
    rho: float,
    max_iter: int,
    tol_abs: float,
    tol_rel: float,
    pure: bool,
) -> tuple[np.ndarray | _HuberReplacement, int, bool]:
    I, J = coordinates.i, coordinates.j
    alpha, beta = coordinates.alpha, coordinates.beta
    target, confidence = coordinates.target, coordinates.confidence
    bounds = coordinates.bounds
    n_c, m_c = w0.size, I.size
    prox_lower, prox_upper = (None, None) if bounds is None else bounds.projection
    weight_system = _admm_weight_system(
        coordinates, w0, lambda_regularize, rho, backend,
    )
    # Use the same validated local scalar or vector on both paths.
    lam = weight_system.prepared.lambda_regularize
    anchored = bool(weight_system.prepared.enabled.size)

    w = _admm_warm_start_weights(
        I,
        J,
        alpha,
        beta,
        target,
        confidence,
        w0,
        lambda_regularize=lam,
        backend=backend,
    )
    if not np.all(np.isfinite(w)):
        raise _NumericalFailure('ADMM warm start produced non-finite values')

    track_huber_candidates = (
        isinstance(model.mismatch, HuberLoss)
        and not _active_scalar_penalties(model.penalties)
        and bounds is None
    )

    def huber_objective(weights: np.ndarray) -> float:
        return _mismatch_component_objective(
            alpha, beta, target, confidence, weights, I, J, w0, lam, model.mismatch,
        )

    def primal_checks(
        predicted: np.ndarray,
        auxiliary: np.ndarray,
        residual: np.ndarray,
    ) -> tuple[bool, bool]:
        primal = _primal_converged(
            coordinates.unit_blocks, predicted, auxiliary, residual, tol_abs, tol_rel,
        )
        hard_satisfied = True
        if bounds is not None:
            hard_satisfied = bool(np.all(_hard_row_status(
                bounds.lower, predicted[bounds.coordinates], bounds.upper,
            )[0]))
        return primal, hard_satisfied

    def check_terminal(weights: np.ndarray) -> None:
        # The dual test uses unchanged auxiliary state. Include cancellation
        # against the actual final y in each outgoing primal check.
        left, right = weights[I], weights[J]
        predicted = _stable_affine_difference(beta, alpha, left, right)
        residual = _stable_affine_residual(beta, alpha, left, right, y)
        primal, hard_satisfied = primal_checks(predicted, y, residual)
        if not hard_satisfied:
            raise _NumericalFailure(
                'the proposed weights violate hard measurement bounds'
            )
        if not np.all(np.isfinite(predicted)) or not primal:
            raise _NumericalFailure(
                'component gauge invalidated ADMM primal convergence'
            )

    best_huber_w = None
    best_huber_objective = last_huber_objective = float('inf')
    if track_huber_candidates:
        best_huber_w = w.copy()
        best_huber_objective = huber_objective(w)

    y = _stable_affine_difference(beta, alpha, w[I], w[J])
    y = _project_hard_bounds(y, prox_lower, prox_upper)
    u = np.zeros(m_c, dtype=np.float64)
    converged = False
    iteration = 0
    completed_iterations = 0

    try:
        for iteration in range(1, max_iter + 1):
            target_w = _stable_scaled_difference(y, u, 1.0)
            w = weight_system.solve(target_w)
            if not np.all(np.isfinite(w)):
                raise _NumericalFailure(
                    'ADMM primal iterate became non-finite'
                )

            if track_huber_candidates:
                last_huber_objective = huber_objective(w)
                if last_huber_objective < best_huber_objective:
                    best_huber_objective = last_huber_objective
                    best_huber_w = w.copy()

            predicted_y = _stable_affine_difference(
                beta,
                alpha,
                w[I],
                w[J],
            )
            y_prev = y.copy()
            prox_input = _stable_affine_residual(
                beta,
                alpha,
                w[I],
                w[J],
                -u,
            )
            y = _prox_measurement_objective(
                prox_input,
                target,
                confidence,
                model=model,
                rho=rho,
                y_lo=prox_lower,
                y_hi=prox_upper,
                coordinates=coordinates,
            )
            r = _stable_affine_residual(
                beta,
                alpha,
                w[I],
                w[J],
                y,
            )
            u = _stable_sum(u, r)
            if not (
                np.all(np.isfinite(predicted_y))
                and np.all(np.isfinite(y))
                and np.all(np.isfinite(r))
                and np.all(np.isfinite(u))
            ):
                raise _NumericalFailure('ADMM iterates became non-finite')

            dual = _dual_converged(
                coordinates, n_c, rho, y, y_prev, u, tol_abs, tol_rel,
            )
            primal, hard_satisfied = primal_checks(predicted_y, y, r)
            if primal and dual and hard_satisfied:
                completed_iterations = iteration
                converged = True
                break
            completed_iterations = iteration

        terminal_iterate = True
        retained_objective = None
        if best_huber_w is not None and (
            best_huber_objective == 0.0
            or _materially_better_huber_objective(
                best_huber_objective, last_huber_objective,
            )
        ):
            terminal_iterate = np.array_equal(w, best_huber_w)
            retained_objective = best_huber_objective
            w = best_huber_w
        if not anchored:
            w = _stable_scaled_difference(w, w[0], 1.0)
            if required_mean is not None:
                w = _shift_to_required_mean(w, required_mean)

        # Pure squared fits have their own final certificate and recovery.
        if converged and not anchored and not pure:
            if terminal_iterate:
                if (
                    required_mean is not None and best_huber_w is not None
                    and retained_objective is None
                    and 0.0 < best_huber_objective == last_huber_objective
                    and np.isfinite(best_huber_objective)
                ):
                    replacement = _recover_huber_shift(
                        w, best_huber_w, best_huber_objective, required_mean,
                        huber_objective, check_terminal,
                    )
                    if replacement is not None:
                        return replacement, completed_iterations, converged
                check_terminal(w)
            if retained_objective is not None:
                # An earlier candidate has no relation to the terminal y.
                # Preserve its own objective, including a computed zero.
                outgoing = huber_objective(w)
                if not np.isfinite(outgoing) or _materially_better_huber_objective(
                    retained_objective, outgoing,
                ):
                    raise _NumericalFailure(
                        'component gauge lost the retained Huber objective'
                    )
    except (
        np.linalg.LinAlgError,
        FloatingPointError,
        OverflowError,
        QuadraticNumericalError,
        _NumericalFailure,
    ) as exc:
        raise _IterativeNumericalFailure(
            str(exc),
            n_iter=completed_iterations,
            exhausted=completed_iterations == max_iter and not converged,
        ) from exc
    return w, completed_iterations, converged


def _prox_measurement_mismatch_only(
    v: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    mismatch: SquaredLoss | HuberLoss,
    rho: float,
) -> np.ndarray:
    if isinstance(mismatch, SquaredLoss):
        return _stable_weighted_average(v, rho, target, confidence)
    if isinstance(mismatch, HuberLoss):
        delta = float(mismatch.delta)
        y_quad = _stable_weighted_average(v, rho, target, confidence)
        shift = _stable_ratio_product(
            (confidence, delta),
            (rho,),
        )
        y_lower = _stable_sum(v, shift)
        y_upper = _stable_sum(v, -shift)
        lower_sign = _stable_sum_products_sign(
            (
                (rho, v),
                (-rho, target),
                (rho, delta),
                (confidence, delta),
            )
        )
        upper_sign = _stable_sum_products_sign(
            (
                (rho, v),
                (-rho, target),
                (-rho, delta),
                (-1.0, confidence, delta),
            )
        )
        return np.where(
            lower_sign < 0,
            y_lower,
            np.where(upper_sign > 0, y_upper, y_quad),
        )
    raise TypeError(f'unsupported mismatch: {type(mismatch)!r}')


def _prox_measurement_objective(
    v: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    *,
    model: FitModel,
    rho: float,
    y_lo: np.ndarray | None,
    y_hi: np.ndarray | None,
    spec: _ScalarProxSpec | None = None,
    coordinates: _AdmmCoordinates | None = None,
    row_indices: np.ndarray | None = None,
) -> np.ndarray:
    active = confidence > 0.0
    if np.all(active):
        y = _prox_measurement_mismatch_only(v, target, confidence, model.mismatch, rho)
    else:
        y = v.copy()
        if np.any(active):
            y[active] = _prox_measurement_mismatch_only(
                v[active], target[active], confidence[active], model.mismatch, rho,
            )
    y = _project_hard_bounds(y, y_lo, y_hi)
    if coordinates is not None:
        groups = coordinates.groups
        row_indices = coordinates.fit_rows
    else:
        if not _active_scalar_penalties(model.penalties):
            return y
        try:
            if spec is None:
                spec = _compile_scalar_prox_spec(model)
        except (TypeError, ValueError) as exc:
            raise _NumericalFailure(
                f'invalid compiled scalar proximal objective: {exc}'
            ) from exc
        groups = ((np.arange(y.size), spec),)
    if not groups:
        return y
    original_rows = (
        np.arange(y.shape[0], dtype=np.int64)
        if row_indices is None
        else np.asarray(row_indices, dtype=np.int64)
    )
    if original_rows.shape != y.shape:
        raise _NumericalFailure('scalar proximal row metadata shape mismatch')

    for indices, compiled in groups:
        _apply_prox_group(
            indices, compiled, y, v, target, confidence, rho, y_lo, y_hi,
            original_rows, coordinates,
        )
    return y


def _apply_prox_group(
    indices: np.ndarray,
    spec: _ScalarProxSpec,
    y: np.ndarray,
    v: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    rho: float,
    y_lo: np.ndarray | None,
    y_hi: np.ndarray | None,
    original_rows: np.ndarray,
    coordinates: _AdmmCoordinates | None,
) -> None:
    """Certify general coordinates with a shared spec and a group-local cache."""
    general_indices = np.asarray([
        k for k in indices if not _penalties_inactive_at(spec, float(y[k]))
    ], dtype=np.intp)
    batch_certified = np.zeros(general_indices.size, dtype=bool)
    general_keys = {
        (
            float(target[index]),
            float(confidence[index]),
            float(v[index]),
            float('-inf') if y_lo is None else float(y_lo[index]),
            float('inf') if y_hi is None else float(y_hi[index]),
        )
        for index in general_indices
    }
    if len(general_keys) >= 8 and _batch_spec_supported(spec):
        batch_lower = (
            np.full(general_indices.size, -np.inf, dtype=np.float64)
            if y_lo is None
            else np.asarray(y_lo[general_indices], dtype=np.float64)
        )
        batch_upper = (
            np.full(general_indices.size, np.inf, dtype=np.float64)
            if y_hi is None
            else np.asarray(y_hi[general_indices], dtype=np.float64)
        )
        batch_outcome = _solve_scalar_prox_batch_ordinary(
            spec=spec,
            initial=y[general_indices],
            target=target[general_indices],
            confidence=confidence[general_indices],
            v=v[general_indices],
            rho=float(rho),
            lower=batch_lower,
            upper=batch_upper,
        )
        for batch_index, result in enumerate(batch_outcome.results):
            if result is None:
                continue
            local_index = int(general_indices[batch_index])
            y[local_index] = result.value
            batch_certified[batch_index] = True

    coordinate_cache: dict[
        tuple[float, float, float, float, float],
        float,
    ] = {}
    for local_index in general_indices[~batch_certified]:
        lower = (
            float('-inf')
            if y_lo is None
            else float(y_lo[local_index])
        )
        upper = (
            float('inf')
            if y_hi is None
            else float(y_hi[local_index])
        )
        cache_key = (
            float(target[local_index]),
            float(confidence[local_index]),
            float(v[local_index]),
            lower,
            upper,
        )
        cached = coordinate_cache.get(cache_key)
        if cached is not None:
            y[local_index] = cached
            continue
        try:
            result = _solve_scalar_prox_coordinate(
                spec=spec,
                target=float(target[local_index]),
                confidence=float(confidence[local_index]),
                v=float(v[local_index]),
                rho=float(rho),
                lower=lower,
                upper=upper,
            )
        except _ScalarProxError as exc:
            failure = exc.failure
            location = f'component-local row {local_index}'
            if coordinates is not None and len(coordinates.unit_blocks) > 1:
                space = 'position' if coordinates.position[local_index] else 'fraction'
                location = (
                    f'component-local row {coordinates.local_rows[local_index]}, '
                    f'{space} coordinate {local_index}'
                )
            raise _NumericalFailure(
                'scalar proximal failure for observation row '
                f'{int(original_rows[local_index])} '
                f'({location}): '
                f'reason={failure.reason}; scalar_iterations='
                f'{failure.scalar_iterations}; expansions='
                f'{failure.expansion_count}; last_candidate='
                f'{failure.last_candidate!r}; last_finite_bracket='
                f'{failure.last_finite_bracket!r}; '
                f'last_derivative_enclosure='
                f'{failure.last_derivative_enclosure!r}; '
                f'localization_bound={failure.localization_bound!r}; '
                f'fallback_count={failure.fallback_count}'
            ) from exc
        y[local_index] = result.value
        coordinate_cache[cache_key] = result.value


def _apply_connectivity_policy(
    policy: Literal['none', 'diagnose', 'warn', 'raise'],
    diagnostics: ConnectivityDiagnostics,
    warnings_list: list[str],
) -> None:
    if policy in ('none', 'diagnose') or not diagnostics.messages:
        return
    if policy == 'warn':
        warnings_list.extend(diagnostics.messages)
        return
    if policy == 'raise':
        raise ConnectivityDiagnosticsError(
            '; '.join(diagnostics.messages),
            diagnostics,
        )
    raise ValueError('unsupported connectivity policy')


__all__ = [
    'fit_weights_from_separators',
    'ConnectivityDiagnosticsError',
]
