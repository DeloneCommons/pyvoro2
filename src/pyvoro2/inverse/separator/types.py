"""Shared public value objects for inverse power fitting."""

from __future__ import annotations

from dataclasses import InitVar, KW_ONLY, astuple, dataclass, fields
import sys
from types import MappingProxyType
from typing import Sequence

import numpy as np

from ..._internal.weight_transforms import weights_to_radii
from ..._internal.validation import (
    require_bool,
    require_finite_real,
    require_nonnegative_finite_real,
    require_nonnegative_index,
    require_optional_string,
    require_string,
    require_string_tuple,
    require_unmasked,
)
from ._availability import (
    _check_fields,
    _DiagnosticInit,
    _DiagnosticOwner,
    _projection_reduce,
    _record_columns,
    _row_diagnostics,
    _require_same,
)
from ._diagnostics import (
    _Diagnostics,
    _EDGE_COLUMNS,
    _EDGE_SUMMARIES,
    _FIT_COLUMNS,
    _FIT_SUMMARIES,
    _immutable_array,
)
from .constraints import (
    _canonical_space,
    _external_id_label,
    _validated_ids_array,
    SeparatorObservations,
)
from ._identity import (
    _ObservationBindingInit,
    _hide_reconstruction,
    _originating_observations,
    _require_complete_observations,
    _require_intact_observations,
    _require_observation_association,
    _row_ids,
)
from .model import FitModel, _ModelState, _model_parameters, _scalar_model


def _plain_value(value: object) -> object:
    return value.item() if hasattr(value, 'item') else value


def _readonly_array(
    value: np.ndarray | None,
    *,
    dtype: np.dtype | type | None = None,
) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.array(value, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


def _restore_fields(owner, state):
    """Re-enter validation for plain frozen slots, honoring older defaults."""
    owner.__init__(**{f.name: v for f, v in zip(fields(owner), state)})


def _own_float_arrays(owner):
    """Copy the named columns of bounds and predictions, including infinities."""
    for f in fields(owner):
        value = getattr(owner, f.name)
        value = require_unmasked(value, name=f.name)
        object.__setattr__(owner, f.name, _readonly_array(value, dtype=np.float64))


@dataclass(frozen=True, slots=True)
class ConstraintGraphDiagnostics:
    """Connectivity summary for a graph induced by constraint rows."""

    n_points: int
    n_constraints: int
    n_edges: int
    isolated_points: tuple[int, ...]
    connected_components: tuple[tuple[int, ...], ...]
    fully_connected: bool

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)

    @property
    def n_components(self) -> int:
        return int(len(self.connected_components))


@dataclass(frozen=True, slots=True)
class ConnectivityDiagnostics:
    """Structured connectivity diagnostics for the inverse-fit graph.

    ``effective_graph`` and ``active_effective_graph`` are the informative
    observation graphs induced only by positive-confidence rows.  The
    historical ``unconstrained_points`` field remains candidate-graph based.
    ``offsets_identified_in_objective`` conservatively reports complete
    relative-offset determination by informative data or positive L2
    regularization; arbitrary penalties and hard restrictions do not set it.
    """

    unconstrained_points: tuple[int, ...]
    candidate_graph: ConstraintGraphDiagnostics
    effective_graph: ConstraintGraphDiagnostics
    active_graph: ConstraintGraphDiagnostics | None = None
    active_effective_graph: ConstraintGraphDiagnostics | None = None
    candidate_offsets_identified_by_data: bool = False
    active_offsets_identified_by_data: bool | None = None
    offsets_identified_in_objective: bool = False
    gauge_policy: str = ''
    messages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)
        object.__setattr__(
            self,
            'gauge_policy',
            require_string(self.gauge_policy, name='gauge_policy'),
        )
        object.__setattr__(
            self,
            'messages',
            require_string_tuple(self.messages, name='messages'),
        )


@_hide_reconstruction('_diagnostics_init')
@dataclass(frozen=True, slots=True)
class AlgebraicEdgeDiagnostics(_DiagnosticOwner):
    """Edge-space diagnostics matching the paper-side algebraic formulas."""

    alpha: np.ndarray
    beta: np.ndarray
    z_obs: np.ndarray
    z_fit: np.ndarray | None
    residual: np.ndarray | None
    edge_weight: np.ndarray
    weighted_l2: float | None
    weighted_rmse: float | None
    rmse: float | None
    mae: float | None

    _: KW_ONLY
    _diagnostics_init: InitVar[_Diagnostics | None] = _DiagnosticInit()

    _diagnostic_fields = _EDGE_COLUMNS + _EDGE_SUMMARIES
    __reduce__ = _projection_reduce

    def __post_init__(self, _diagnostics_init):
        _check_fields(self, initializing=True)
        self._bind_diagnostics(_diagnostics_init)


@dataclass(frozen=True, slots=True)
class PowerFitBounds:
    """Original hard measurement bounds and nominal translated differences.

    In a problem, only applicable rows appear here. Entry ``k`` refers to
    ``constraint_indices[k]`` in this fit, with unit ``spaces[k]`` and original
    identity ``row_ids[k]``. Both translated bounds use the accepted projection.
    Applying the differences as exact constraints in an external solver can
    exclude valid weights because the affine prediction is rounded. Evaluate
    actual candidates with ``SeparatorFitProblem.objective_breakdown``.
    """

    measurement_lower: np.ndarray | None
    measurement_upper: np.ndarray | None
    difference_lower: np.ndarray | None
    difference_upper: np.ndarray | None
    _: KW_ONLY
    constraint_indices: tuple[int, ...] = ()
    spaces: tuple[str, ...] = ()
    row_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)
        for name in ('measurement_lower', 'measurement_upper',
                     'difference_lower', 'difference_upper'):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, _immutable_array(values, np.float64))
        indices = tuple(require_nonnegative_index(i, name='constraint_indices')
                        for i in self.constraint_indices)
        spaces = tuple(_canonical_space(s, name='spaces') for s in self.spaces)
        ids = require_string_tuple(self.row_ids, name='row_ids')
        if (
            not (len(indices) == len(spaces) == len(ids) == len(set(ids)))
            or indices != tuple(sorted(set(indices)))
        ):
            raise ValueError('inconsistent hard row mapping')
        if indices:
            for name in ('measurement_lower', 'measurement_upper',
                         'difference_lower', 'difference_upper'):
                if np.shape(getattr(self, name)) != (len(indices),):
                    raise ValueError(f'{name} does not match the hard row mapping')
        object.__setattr__(self, 'constraint_indices', indices)
        object.__setattr__(self, 'spaces', spaces)
        object.__setattr__(self, 'row_ids', ids)


@dataclass(frozen=True, slots=True)
class PowerFitPredictions:
    difference: np.ndarray
    fraction: np.ndarray
    position: np.ndarray
    measurement: np.ndarray

    def __post_init__(self) -> None:
        _own_float_arrays(self)


def _hard_metric(value, name):
    """A positive infinity denotes a range exit on a computed diagnostic."""
    if isinstance(value, (float, np.floating)) and value == np.inf:
        return float('inf')
    return require_nonnegative_finite_real(value, name=name)


@dataclass(frozen=True, slots=True)
class HardConstraintSummary:
    """Raw maxima and joint predicate result for one applicable hard unit."""

    space: str
    satisfied: bool
    max_violation: float
    max_tolerance: float

    def __post_init__(self):
        _check_fields(self, initializing=True)
        object.__setattr__(self, 'space', _canonical_space(self.space, name='space'))
        object.__setattr__(self, 'satisfied', require_bool(
            self.satisfied, name='satisfied',
        ))
        for name in ('max_violation', 'max_tolerance'):
            object.__setattr__(self, name, _hard_metric(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class HardConstraintWorstRow:
    """First fit-local maximizer of the row's violation divided by its tolerance."""

    constraint_index: int
    row_id: str
    space: str
    violation: float
    tolerance: float

    def __post_init__(self):
        _check_fields(self, initializing=True)
        object.__setattr__(self, 'constraint_index', require_nonnegative_index(
            self.constraint_index, name='constraint_index',
        ))
        object.__setattr__(self, 'row_id', require_string(self.row_id, name='row_id'))
        object.__setattr__(self, 'space', _canonical_space(self.space, name='space'))
        for name in ('violation', 'tolerance'):
            object.__setattr__(self, name, _hard_metric(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class PowerFitObjectiveBreakdown:
    """Reported soft-objective terms and hard-bound classification.

    The terms and ``total`` are rounded diagnostics. A small positive
    quadratic energy can round to zero even for a certified fit.
    The scalar hard maxima are zero without applicable rows and ``None``
    across different units. See ``hard_by_space`` for the individual maxima.
    ``hard_worst_row`` compares each violation to its own tolerance. An exact
    tie, including all zeros, selects the first applicable row in fit order.
    With no applicable rows there is no worst row.
    """

    total: float
    mismatch: float
    penalties_total: float
    penalty_terms: tuple[tuple[str, float], ...]
    regularization: float
    hard_constraints_satisfied: bool
    hard_max_violation: float | None
    hard_max_tolerance: float | None
    _: KW_ONLY
    hard_by_space: tuple[HardConstraintSummary, ...] = ()
    hard_worst_row: HardConstraintWorstRow | None = None

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)
        object.__setattr__(self, 'hard_by_space', tuple(self.hard_by_space))
        object.__setattr__(
            self,
            'penalty_terms',
            tuple(
                (
                    require_string(name, name=f'penalty_terms[{index}][0]'),
                    value,
                )
                for index, (name, value) in enumerate(self.penalty_terms)
            ),
        )


@dataclass(frozen=True, slots=True)
class HardConstraintConflictTerm:
    """One certified bound on the original ``w_i - w_j``.

    The finite ``bound_value`` may differ from the nominal problem bounds.
    For ``<=`` its cost runs from j to i. For ``>=`` the cost is the negated
    bound and runs from i to j.

    ``constraint_index`` is local to the observations of this fit. For an
    active refit, look up the row in the nested fit's ``constraints`` and use
    its ``input_index`` or ``row_id`` to match the row in the full input.
    """

    constraint_index: int
    site_i: int
    site_j: int
    relation: str
    bound_value: float

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)
        object.__setattr__(
            self,
            'relation',
            require_string(self.relation, name='relation'),
        )

    def _to_record(self, ids: np.ndarray | None) -> dict[str, object]:
        """Return a record using IDs already validated by the caller."""

        _check_fields(self)
        i = require_nonnegative_index(self.site_i, name='conflict site_i')
        j = require_nonnegative_index(self.site_j, name='conflict site_j')
        return {
            'constraint_index': require_nonnegative_index(
                self.constraint_index, name='conflict constraint_index',
            ),
            'site_i': i if ids is None else _external_id_label(ids, i),
            'site_j': j if ids is None else _external_id_label(ids, j),
            'relation': self.relation,
            'bound_value': require_finite_real(
                self.bound_value, name='conflict bound_value',
            ),
        }

    def to_record(
        self,
        *,
        ids: Sequence[int | np.integer] | np.ndarray | None = None,
    ) -> dict[str, object]:
        ids_array = None if ids is None else _validated_ids_array(ids)
        return self._to_record(ids_array)


@dataclass(frozen=True, slots=True)
class HardConstraintConflict:
    """Oriented contradiction cycle for inconsistent hard restrictions.

    Built-in witnesses traverse ``cycle_nodes`` in order, returning to the
    first node. The exact sum of the signed term costs is strictly negative.
    """

    component_nodes: tuple[int, ...]
    cycle_nodes: tuple[int, ...]
    terms: tuple[HardConstraintConflictTerm, ...]
    message: str

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)
        for term in self.terms:
            _check_fields(term)
        object.__setattr__(
            self,
            'message',
            require_string(self.message, name='message'),
        )

    def _check_observations(self, observations: SeparatorObservations) -> None:
        """Check fit-local references before converting to external IDs."""

        _check_fields(self)
        for node in (*self.component_nodes, *self.cycle_nodes):
            require_nonnegative_index(
                node, name='conflict node', maximum=observations.n_points - 1,
            )
        for term in self.terms:
            k = require_nonnegative_index(
                term.constraint_index, name='conflict constraint_index',
                maximum=observations.n_constraints - 1,
            )
            i = require_nonnegative_index(term.site_i, name='conflict site_i')
            j = require_nonnegative_index(term.site_j, name='conflict site_j')
            if (i, j) != (observations.i[k], observations.j[k]):
                raise ValueError('conflict sites disagree with the observation row')
            require_finite_real(term.bound_value, name='conflict bound_value')

    @property
    def constraint_indices(self) -> tuple[int, ...]:
        require_unmasked(self.terms, name='terms')
        return tuple(sorted({
            require_nonnegative_index(
                term.constraint_index, name='conflict constraint_index',
            )
            for term in self.terms
        }))

    def to_records(
        self,
        *,
        ids: Sequence[int | np.integer] | np.ndarray | None = None,
    ) -> tuple[dict[str, object], ...]:
        ids_array = None if ids is None else _validated_ids_array(ids)
        _check_fields(self)
        return tuple(term._to_record(ids_array) for term in self.terms)


@dataclass(frozen=True, slots=True)
class SeparatorFitStateView:
    """Fitted mathematical state and its backend representation.

    ``global_representation_shift`` is the one common additive shift used to
    convert ``mathematical_weights`` to non-negative ``backend_radii``.  It
    selects a backend representation within the global geometric gauge; it is
    distinct from component offsets and is not recovered from the separator
    observations.
    """

    mathematical_weights: np.ndarray | None
    backend_radii: np.ndarray | None
    global_representation_shift: float | None

    def __post_init__(self):
        _check_fields(self, initializing=True)
        for name in ('mathematical_weights', 'backend_radii'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _immutable_array(value))

    def __reduce__(self):
        return type(self), (
            self.mathematical_weights, self.backend_radii,
            self.global_representation_shift,
        )


@dataclass(frozen=True, slots=True)
class SeparatorIdentificationView:
    """Identification and component-alignment meaning of a separator fit.

    The informative observation graph contains positive-confidence separator
    rows only.  ``relative_component_offsets_identified_by_data`` is true
    exactly when that graph is connected.  Hard restrictions and scalar
    penalties may constrain offsets but are not separator-observation data.

    ``component_offsets_selected_by_objective`` is conservative: it is true
    only when otherwise free informative-component offsets are guaranteed to
    be selected by a supported additional objective, currently positive L2
    regularization.  Exact hard equalities are not summarized by this view.
    """

    global_geometric_gauge_identified_by_data: bool
    effective_observation_components: tuple[tuple[int, ...], ...] | None
    relative_component_offsets_identified_by_data: bool | None
    component_offsets_selected_by_objective: bool | None
    component_alignment_policy: str | None
    unconstrained_sites: tuple[int, ...] | None
    connectivity: ConnectivityDiagnostics | None

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)
        object.__setattr__(
            self,
            'component_alignment_policy',
            require_optional_string(
                self.component_alignment_policy,
                name='component_alignment_policy',
            ),
        )


@_hide_reconstruction('_diagnostics_init')
@dataclass(frozen=True, slots=True)
class SeparatorObservationView(_DiagnosticOwner):
    """Observation-space targets, predictions, residuals, and confidence.

    Arrays are references to the fit result or supplied resolved observations;
    constructing the view does not copy them.
    """

    measurement: str
    targets: np.ndarray
    target_fraction: np.ndarray
    target_position: np.ndarray
    confidence: np.ndarray
    predictions: np.ndarray | None
    predicted_fraction: np.ndarray | None
    predicted_position: np.ndarray | None
    residuals: np.ndarray | None
    rms_residual: float | None
    max_residual: float | None
    requested_shifts: np.ndarray

    _: KW_ONLY
    _diagnostics_init: InitVar[_Diagnostics | None] = _DiagnosticInit()

    _diagnostic_fields = ('predictions',) + _FIT_COLUMNS[1:] + _FIT_SUMMARIES
    __reduce__ = _projection_reduce

    def __post_init__(self, _diagnostics_init):
        _check_fields(self, initializing=True)
        object.__setattr__(self, 'measurement', _canonical_space(self.measurement))
        self._bind_diagnostics(_diagnostics_init, view=True)
        if _diagnostics_init is not None:
            obs = _diagnostics_init.observations
            _require_same('measurement', self.measurement, obs.measurement)
            for name, expected in (
                ('targets', obs.target), ('confidence', obs.confidence),
                ('target_fraction', obs.target_fraction),
                ('target_position', obs.target_position),
                ('requested_shifts', obs.shifts),
            ):
                value = getattr(self, name)
                _require_same(name, value, expected)
                if value is not expected or value.flags.writeable:
                    object.__setattr__(self, name, _immutable_array(value))


@dataclass(frozen=True, slots=True)
class SeparatorAlgebraicView:
    """Existing difference-space and connectivity diagnostics.

    Public incidence, Laplacian, and normal-operator representations are
    deliberately not part of this view.
    """

    edge_diagnostics: AlgebraicEdgeDiagnostics | None
    connectivity: ConnectivityDiagnostics | None

    @property
    def diagnostic_masks(self):
        """Availability in the enclosed edge diagnostics."""

        return (
            self.edge_diagnostics.diagnostic_masks
            if self.edge_diagnostics else MappingProxyType({})
        )

    @property
    def unavailable_diagnostics(self):
        """Reasons in the enclosed edge diagnostics."""

        return (
            self.edge_diagnostics.unavailable_diagnostics
            if self.edge_diagnostics else MappingProxyType({})
        )


@dataclass(frozen=True, slots=True)
class SeparatorSolverTerminationView:
    """Termination state of the fixed-observation separator solver.

    ``hard_feasible=True`` means only that no contradiction was proved.
    A technically incomplete precheck without a conflict adds one warning.
    """

    status: str
    status_detail: str | None
    solver: str
    linear_backend: str | None
    n_iter: int
    converged: bool
    hard_feasible: bool
    conflict: HardConstraintConflict | None
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)
        object.__setattr__(
            self,
            'status',
            require_string(self.status, name='status'),
        )
        object.__setattr__(
            self,
            'status_detail',
            require_optional_string(self.status_detail, name='status_detail'),
        )
        object.__setattr__(
            self,
            'solver',
            require_string(self.solver, name='solver'),
        )
        object.__setattr__(
            self,
            'linear_backend',
            require_optional_string(
                self.linear_backend,
                name='linear_backend',
            ),
        )
        object.__setattr__(
            self,
            'warnings',
            require_string_tuple(self.warnings, name='warnings'),
        )


class _FitOwner(_DiagnosticOwner):
    """Keep the resolved model separate from source-space diagnostics."""

    __slots__ = ('_model_state', '_evaluation')

    def _evaluation_values(self):
        # Source diagnostics alone cannot identify the evaluated model.
        # Retain exact parameters, including terms with identical zero cost,
        # alongside the immutable values of this evaluation and its witness.
        objective = self.objective_breakdown
        if objective is not None:
            _check_fields(objective)
            for summary in objective.hard_by_space:
                _check_fields(summary)
            if objective.hard_worst_row is not None:
                _check_fields(objective.hard_worst_row)
        if self.conflict is not None:
            _check_fields(self.conflict)
            for term in self.conflict.terms:
                _check_fields(term)
        return (
            self._model_state.parameters,
            self.hard_feasible,
            None if objective is None else astuple(objective),
            None if self.conflict is None else astuple(self.conflict),
        )

    def _fit_model(self) -> FitModel:
        if self._model_state is None:
            raise ValueError('fit result has no originating model')
        observations = _originating_observations(self, context='fit result')
        model = self._model_state.check(observations)
        if self._evaluation != self._evaluation_values():
            raise ValueError('fit model or evaluation differs from its origin')
        return model

    def _bind_fit_model(self, model: FitModel) -> None:
        observations = _originating_observations(self, context='fit result')
        if self._model_state is None:
            object.__setattr__(self, '_model_state', _ModelState(model))
            object.__setattr__(self, '_evaluation', self._evaluation_values())
        elif self._model_state.parameters != _model_parameters(model):
            raise ValueError('fit result belongs to a different model')
        self._model_state.check(observations)


class _ModelInit:
    def __get__(self, instance, owner=None):
        if getattr(instance, '_model_state', None) is None:
            return None
        return instance._model_state, instance._evaluation


@_hide_reconstruction('_diagnostics_init', '_model_init')
@dataclass(frozen=True, slots=True)
class SeparatorFitResult(_FitOwner):
    """Result of fitting power weights from separator observations.

    A built-in ``hard_feasible=False`` result includes a verified ``conflict``.
    Otherwise check ``objective.hard_constraints_satisfied`` when weights
    are available. The precheck alone cannot establish feasibility.
    """

    status: str
    hard_feasible: bool
    weights: np.ndarray | None
    radii: np.ndarray | None
    weight_shift: float | None
    measurement: str
    target: np.ndarray
    predicted: np.ndarray | None
    predicted_fraction: np.ndarray | None
    predicted_position: np.ndarray | None
    residuals: np.ndarray | None
    rms_residual: float | None
    max_residual: float | None
    used_shifts: np.ndarray
    solver: str
    n_iter: int
    converged: bool
    conflict: HardConstraintConflict | None
    warnings: tuple[str, ...]
    linear_backend: str | None = None
    status_detail: str | None = None
    connectivity: ConnectivityDiagnostics | None = None
    edge_diagnostics: AlgebraicEdgeDiagnostics | None = None
    objective_breakdown: PowerFitObjectiveBreakdown | None = None
    _: KW_ONLY
    _originating_observations_init: InitVar[
        SeparatorObservations | None
    ] = _ObservationBindingInit()

    _diagnostics_init: InitVar[_Diagnostics | None] = _DiagnosticInit()
    _model_init: InitVar[tuple[_ModelState, tuple] | None] = _ModelInit()
    _diagnostic_fields = _FIT_COLUMNS + _FIT_SUMMARIES

    def __post_init__(
        self,
        _originating_observations_init: SeparatorObservations | None,
        _diagnostics_init: _Diagnostics | None,
        _model_init: tuple[_ModelState, tuple] | None,
    ) -> None:
        _check_fields(self, initializing=True)
        object.__setattr__(
            self,
            'status',
            require_string(self.status, name='status'),
        )
        object.__setattr__(
            self,
            'status_detail',
            require_optional_string(self.status_detail, name='status_detail'),
        )
        object.__setattr__(self, 'measurement', _canonical_space(self.measurement))
        object.__setattr__(
            self,
            'solver',
            require_string(self.solver, name='solver'),
        )
        object.__setattr__(
            self,
            'linear_backend',
            require_optional_string(
                self.linear_backend,
                name='linear_backend',
            ),
        )
        object.__setattr__(
            self,
            'warnings',
            require_string_tuple(self.warnings, name='warnings'),
        )
        object.__setattr__(
            self, 'n_iter',
            require_nonnegative_index(self.n_iter, name='n_iter', maximum=sys.maxsize),
        )
        if _originating_observations_init is not None:
            _require_complete_observations(_originating_observations_init)
            for record in (self.connectivity, self.objective_breakdown, self.conflict):
                if record is not None:
                    _check_fields(record)
            object.__setattr__(
                self,
                '_originating_observations',
                _originating_observations_init,
            )

        model_state, evaluation = _model_init or (None, None)
        object.__setattr__(self, '_model_state', model_state)
        object.__setattr__(self, '_evaluation', evaluation)
        if _model_init is not None:
            self._fit_model()
        snapshot = _diagnostics_init
        if snapshot is None and self.edge_diagnostics is not None:
            snapshot = self.edge_diagnostics._diagnostics
        self._bind_diagnostics(snapshot)
        if snapshot is not None:
            _require_same('weights', self.weights, snapshot.weights)
            if self.edge_diagnostics is None:
                raise ValueError('missing separator edge diagnostics')
            self.edge_diagnostics._check_diagnostics(snapshot)
            if _originating_observations_init is not None:
                _require_observation_association(
                    _originating_observations_init, snapshot.observations,
                    context='fit diagnostics',
                )
            object.__setattr__(self, 'weights', snapshot.weights)
        elif self.weights is not None:
            object.__setattr__(self, 'weights', _immutable_array(self.weights))
        for name in ('target', 'used_shifts', 'radii'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _immutable_array(value))

    def _validated_diagnostics(self, observations):
        """Check duplicated columns and range evidence against the actual inputs."""

        if self._model_state is not None:
            self._fit_model()
        require_nonnegative_index(self.n_iter, name='n_iter', maximum=sys.maxsize)
        if self.conflict is not None:
            self.conflict._check_observations(observations)
        if self._diagnostics is not None:
            _require_same('weights', self.weights, self._diagnostics.weights)
        if self.weights is not None:
            radii, shift = weights_to_radii(
                self.weights, weight_shift=self.weight_shift,
            )
            _require_same('radii', self.radii, radii)
            _require_same('weight_shift', self.weight_shift, shift)
        elif self.radii is not None or self.weight_shift is not None:
            raise ValueError('unavailable weights cannot have a radius representation')
        expected = _Diagnostics(observations, self.weights)
        self._check_diagnostics(expected)
        if self.edge_diagnostics is not None:
            if self._diagnostics is None or self.edge_diagnostics._diagnostics is None:
                raise ValueError('missing separator diagnostic evidence')
            self.edge_diagnostics._check_diagnostics(expected)
        elif self._diagnostics is not None:
            raise ValueError('missing separator edge diagnostics')
        return expected

    @property
    def model(self) -> FitModel:
        """Verified resolved model on the exact fitted rows, even on failure."""
        _require_intact_observations(_originating_observations(self, context='fit'))
        return self._fit_model()

    @property
    def is_optimal(self) -> bool:
        return self.status == 'optimal'

    @property
    def is_infeasible(self) -> bool:
        return self.status == 'infeasible_hard_constraints'

    @property
    def conflicting_constraint_indices(self) -> tuple[int, ...]:
        if self.conflict is None:
            return tuple()
        return self.conflict.constraint_indices

    @property
    def state(self) -> SeparatorFitStateView:
        """Return fitted weights and their backend-radius representation."""

        return SeparatorFitStateView(
            mathematical_weights=self.weights,
            backend_radii=self.radii,
            global_representation_shift=self.weight_shift,
        )

    @property
    def identification(self) -> SeparatorIdentificationView:
        """Return data-identification and component-alignment metadata."""

        connectivity = self.connectivity
        if connectivity is None:
            return SeparatorIdentificationView(
                global_geometric_gauge_identified_by_data=False,
                effective_observation_components=None,
                relative_component_offsets_identified_by_data=None,
                component_offsets_selected_by_objective=None,
                component_alignment_policy=None,
                unconstrained_sites=None,
                connectivity=None,
            )

        _check_fields(connectivity)
        effective = connectivity.effective_graph
        _check_fields(effective)
        has_relative_offsets = effective.n_components > 1
        return SeparatorIdentificationView(
            global_geometric_gauge_identified_by_data=False,
            effective_observation_components=effective.connected_components,
            relative_component_offsets_identified_by_data=bool(
                connectivity.candidate_offsets_identified_by_data
            ),
            component_offsets_selected_by_objective=bool(
                has_relative_offsets
                and connectivity.offsets_identified_in_objective
            ),
            component_alignment_policy=connectivity.gauge_policy,
            unconstrained_sites=effective.isolated_points,
            connectivity=connectivity,
        )

    def observation_view(
        self,
        observations: SeparatorObservations,
    ) -> SeparatorObservationView:
        """Return diagnostics for the observations that produced this result.

        Solver and problem-builder results retain a private reference to their
        resolved source observations.  The supplied object may be that source
        or an independently resolved, fully equivalent observation set.  The
        returned view shares arrays and does not copy them.
        """

        originating = _originating_observations(
            self,
            context='fit result',
        )
        _require_observation_association(
            originating,
            observations,
            context='fit result',
        )

        _require_intact_observations(originating)
        if observations is not originating:
            _require_intact_observations(observations)
        _check_fields(self)
        if self.measurement != originating.measurement:
            raise ValueError(
                'fit result measurement does not match its originating '
                'observations'
            )
        expected_target = (
            originating.target_fraction
            if self.measurement == 'fraction'
            else originating.target_position
        )
        if not np.array_equal(self.target, expected_target):
            raise ValueError(
                'fit result target does not match its originating observations'
            )
        if not np.array_equal(self.used_shifts, originating.shifts):
            raise ValueError(
                'fit result requested shifts do not match its originating '
                'observations'
            )

        n_observations = int(observations.n_constraints)

        for name in (
            'predicted',
            'predicted_fraction',
            'predicted_position',
            'residuals',
        ):
            value = getattr(self, name)
            if value is not None and value.shape != (n_observations,):
                raise ValueError(
                    f'fit result {name} must have shape (n_observations,)'
                )

        snapshot = self._validated_diagnostics(observations)
        if observations is originating and self._diagnostics is not None:
            snapshot = self._diagnostics
        return SeparatorObservationView(
            _diagnostics_init=snapshot,
            measurement=self.measurement,
            targets=self.target,
            target_fraction=observations.target_fraction,
            target_position=observations.target_position,
            confidence=observations.confidence,
            predictions=self.predicted,
            predicted_fraction=self.predicted_fraction,
            predicted_position=self.predicted_position,
            residuals=self.residuals,
            rms_residual=self.rms_residual,
            max_residual=self.max_residual,
            requested_shifts=self.used_shifts,
        )

    @property
    def objective(self) -> PowerFitObjectiveBreakdown | None:
        """Return the existing objective-contribution breakdown, if available."""

        return self.objective_breakdown

    @property
    def algebraic(self) -> SeparatorAlgebraicView:
        """Return difference-space and connectivity diagnostics."""

        return SeparatorAlgebraicView(
            edge_diagnostics=self.edge_diagnostics,
            connectivity=self.connectivity,
        )

    @property
    def solver_termination(self) -> SeparatorSolverTerminationView:
        """Return termination metadata for the fixed-observation solver."""

        return SeparatorSolverTerminationView(
            status=self.status,
            status_detail=self.status_detail,
            solver=self.solver,
            linear_backend=self.linear_backend,
            n_iter=self.n_iter,
            converged=self.converged,
            hard_feasible=self.hard_feasible,
            conflict=self.conflict,
            warnings=self.warnings,
        )

    def to_records(
        self,
        constraints: SeparatorObservations,
        *,
        use_ids: bool = False,
    ) -> tuple[dict[str, object], ...]:
        """Project one row per observation, with local numerical null reasons."""

        use_ids_value = require_bool(use_ids, name='use_ids')
        originating = _originating_observations(
            self,
            context='fit result records',
        )
        _scalar_model(self._fit_model(), originating.measurement)
        _require_observation_association(
            originating,
            constraints,
            context='fit result records',
        )
        self.observation_view(constraints)
        left, right = constraints.pair_labels(use_ids=use_ids_value)
        from .problem import _edge_diagnostics_for_result

        edge_diag = _edge_diagnostics_for_result(self, constraints)
        columns = _record_columns(self, _FIT_COLUMNS, {'residuals': 'residual'})
        columns.update(_record_columns(
            edge_diag, _EDGE_COLUMNS, {'residual': 'algebraic_residual'},
        ))
        rows: list[dict[str, object]] = []
        left_is_int = np.issubdtype(np.asarray(left).dtype, np.integer)
        right_is_int = np.issubdtype(np.asarray(right).dtype, np.integer)
        for k in range(constraints.n_constraints):
            site_i = int(left[k]) if left_is_int else _plain_value(left[k])
            site_j = int(right[k]) if right_is_int else _plain_value(right[k])
            rows.append(
                {
                    'constraint_index': int(k),
                    'row_id': _row_ids(originating)[k],
                    'site_i': site_i,
                    'site_j': site_j,
                    'shift': tuple(int(v) for v in constraints.shifts[k]),
                    'measurement': self.measurement,
                    'target': float(self.target[k]),
                    **_row_diagnostics(columns, k),
                }
            )
        return tuple(rows)

    def to_report(
        self,
        constraints: SeparatorObservations,
        *,
        use_ids: bool = False,
    ) -> dict[str, object]:
        from .report import build_fit_report

        use_ids_value = require_bool(use_ids, name='use_ids')
        return build_fit_report(self, constraints, use_ids=use_ids_value)


def _separator_fit_result_getstate(
    result: SeparatorFitResult,
) -> list[object]:
    """Preserve private observation identity in copies and pickle state."""

    values = [getattr(result, field.name) for field in fields(result)]
    values.append(getattr(result, '_originating_observations', None))
    values.append(result._diagnostics)
    values.append(result._model_init)
    return values


def _separator_fit_result_setstate(
    result: SeparatorFitResult,
    state: list[object],
) -> None:
    """Restore current state while accepting older field-only snapshots."""

    result_fields = fields(result)
    values = list(state)
    model = values.pop() if len(values) == len(result_fields) + 3 else None
    snapshot = values.pop() if len(values) == len(result_fields) + 2 else None
    if len(values) == len(result_fields) + 1:
        originating = values.pop()
    elif len(values) == len(result_fields):
        originating = None
    else:
        raise ValueError('invalid SeparatorFitResult reconstruction state')
    for field, value in zip(result_fields, values):
        object.__setattr__(result, field.name, value)
    result.__post_init__(originating, snapshot, model)


# Python 3.10's frozen/slotted dataclass decorator replaces state hooks declared
# in the class body. Install these after decoration on every supported version.
ConstraintGraphDiagnostics.__setstate__ = _restore_fields
ConnectivityDiagnostics.__setstate__ = _restore_fields
PowerFitObjectiveBreakdown.__setstate__ = _restore_fields
HardConstraintSummary.__setstate__ = _restore_fields
HardConstraintWorstRow.__setstate__ = _restore_fields
HardConstraintConflictTerm.__setstate__ = _restore_fields
HardConstraintConflict.__setstate__ = _restore_fields
SeparatorIdentificationView.__setstate__ = _restore_fields
SeparatorSolverTerminationView.__setstate__ = _restore_fields
PowerFitBounds.__setstate__ = _restore_fields
PowerFitPredictions.__setstate__ = _restore_fields
SeparatorFitResult.__getstate__ = _separator_fit_result_getstate
SeparatorFitResult.__setstate__ = _separator_fit_result_setstate
