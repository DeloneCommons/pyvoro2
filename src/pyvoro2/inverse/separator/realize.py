"""Realized-boundary matching for resolved pairwise separator constraints."""

from __future__ import annotations

from dataclasses import InitVar, KW_ONLY, astuple, dataclass, fields
from typing import Any, Literal, Sequence


import numpy as np

from ..._internal.validation import (
    require_bool,
    require_index,
    require_nonnegative_finite_real,
    require_nonnegative_index,
    require_optional_nonnegative_finite_real,
    require_string_choice,
    require_string_tuple,
    unmasked_view,
)
from ._availability import _check_fields
from ._diagnostics import _immutable_array
from .types import _restore_fields
from .constraints import (
    _separator_points,
    _external_id_label,
    _validated_ids_array,
    SeparatorObservations,
)
from ...api import compute as compute3d
from ...contacts import canonical_key
from ..._internal.boundary_attribution import project_contacts
from ..._internal.tessellation_diagnostics import mark_contact_findings
from ...diagnostics import TessellationDiagnostics as TessellationDiagnostics3D
from ...domains import Box as Box3D, OrthorhombicCell, PeriodicCell
from ...planar.api import compute as compute2d
from ...planar.diagnostics import (
    TessellationDiagnostics as TessellationDiagnostics2D,
)
from ...planar.domains import Box as Box2D, RectangularCell
from ._identity import (
    _ObservationBindingInit,
    _ObservationBoundResult,
    _bind_full_source,
    _bind_originating_observations,
    _fingerprint_payload,
    _hide_reconstruction,
    _observation_identity,
    _originating_observations,
    _require_complete_observations,
    _require_intact_observations,
    _require_observation_association,
    _row_ids,
    _source_identity,
    _vector_id,
)

ShiftTuple = tuple[int, ...]
MeasureKey = tuple[int, int, ShiftTuple]
PairKey = tuple[int, int]
CanonicalMeasureKey = tuple[int, int, ShiftTuple]
Domain3D = Box3D | OrthorhombicCell | PeriodicCell
Domain2D = Box2D | RectangularCell
DomainAny = Domain2D | Domain3D
TessellationDiagnosticsAny = TessellationDiagnostics2D | TessellationDiagnostics3D


def _plain_value(value: object) -> object:
    return value.item() if hasattr(value, 'item') else value


def _boundary_value(values, index, realized) -> float | None:
    """An unrequested or unrealized measure is structurally absent."""

    if values is None or (not realized and np.isnan(values[index])):
        return None
    if not realized or not np.isfinite(values[index]) or values[index] < 0.:
        raise ValueError('inconsistent realized boundary measure')
    return float(values[index])


def _supported_realization_dim(constraints: SeparatorObservations) -> None:
    if constraints.dim not in (2, 3):
        raise ValueError(
            'match_realized_pairs currently supports only 2D and 3D resolved '
            'constraints'
        )


def _require_realization_domain(dim: int, domain: DomainAny) -> None:
    """Validate the complete domain required by realization workflows."""

    if dim == 2 and not isinstance(domain, (Box2D, RectangularCell)):
        raise ValueError(
            '2D points require a planar domain: pyvoro2.planar.Box or '
            'RectangularCell'
        )
    if dim == 3 and not isinstance(
        domain,
        (Box3D, OrthorhombicCell, PeriodicCell),
    ):
        raise ValueError(
            '3D points require a 3D domain: Box, OrthorhombicCell, or '
            'PeriodicCell'
        )


@dataclass(frozen=True, slots=True)
class UnaccountedRealizedPair:
    """One realized internal boundary whose unordered pair was not supplied."""

    site_i: int
    site_j: int
    realized_shifts: tuple[ShiftTuple, ...]
    boundary_measure: float | None = None

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)

    def _to_record(self, ids: np.ndarray | None) -> dict[str, object]:
        """Return a record using IDs already validated by the caller."""

        _check_fields(self)
        i = require_nonnegative_index(self.site_i, name='site_i')
        j = require_nonnegative_index(self.site_j, name='site_j')
        measure = self.boundary_measure
        if measure is not None:
            measure = require_nonnegative_finite_real(measure, name='boundary_measure')
        return {
            'site_i': i if ids is None else _external_id_label(ids, i),
            'site_j': j if ids is None else _external_id_label(ids, j),
            'realized_shifts': [
                tuple(require_index(v, name='shift') for v in shift)
                for shift in self.realized_shifts
            ],
            'boundary_measure': measure,
        }

    def to_record(
        self,
        *,
        ids: Sequence[int | np.integer] | np.ndarray | None = None,
    ) -> dict[str, object]:
        """Return a plain-Python record for the unaccounted pair."""

        ids_array = None if ids is None else _validated_ids_array(ids)
        return self._to_record(ids_array)


class UnaccountedRealizedPairError(ValueError):
    """Raised when unaccounted_pair_check='raise' finds absent pairs."""

    def __init__(
        self,
        message: str,
        unaccounted_pairs: tuple[UnaccountedRealizedPair, ...],
    ) -> None:
        super().__init__(message, unaccounted_pairs)
        self.unaccounted_pairs = unaccounted_pairs

    def __str__(self) -> str:
        return str(self.args[0])


@dataclass(frozen=True, slots=True)
class RequestedImageMatchView:
    """Requested-pair and periodic-image matching results.

    Arrays are shared with the owning :class:`RealizedPairDiagnostics`.
    """

    any_realization: np.ndarray
    same_requested_shift: np.ndarray
    another_periodic_shift: np.ndarray
    realized_shifts: tuple[tuple[ShiftTuple, ...], ...]
    unrealized_observation_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True)


@dataclass(frozen=True, slots=True)
class RealizedGeometryView:
    """Optional realized geometry and tessellation-wide diagnostics."""

    endpoint_i_empty: np.ndarray
    endpoint_j_empty: np.ndarray
    boundary_measure: np.ndarray | None
    cells: list[dict[str, Any]] | None
    tessellation_diagnostics: TessellationDiagnosticsAny | None
    realized_but_unaccounted_pairs: tuple[UnaccountedRealizedPair, ...]
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_fields(self, initializing=True, skip=('cells',))
        object.__setattr__(
            self,
            'warnings',
            require_string_tuple(self.warnings, name='warnings'),
        )


@dataclass(frozen=True, slots=True)
class _Realization:
    """Keep the backend input and matching output together across copies."""

    observations: str
    source: str
    radii: bytes
    geometry: str
    tessellation: tuple | None


class _RealizationBound(_ObservationBoundResult):
    __slots__ = ('_realization',)


class _RealizationInit:
    def __get__(self, instance, owner=None):
        return getattr(instance, '_realization', None)


def _realization(diagnostics, observations, radii_id):
    # The measure column can contain structural NaNs. Compare its binary64
    # representation separately from the finite, JSON-native geometry.
    _check_fields(diagnostics, skip=('cells',))
    for pair in diagnostics.unaccounted_pairs:
        _check_fields(pair)
    column = diagnostics.boundary_measure
    if column is not None and (
        column.dtype != np.float64 or column.shape != (observations.n_constraints,)
    ):
        raise ValueError('inconsistent realized boundary measure column')
    measures = _vector_id(column)
    geometry = _fingerprint_payload({
        'realized': diagnostics.realized,
        'same': diagnostics.realized_same_shift,
        'other': diagnostics.realized_other_shift,
        'shifts': diagnostics.realized_shifts,
        'absent': diagnostics.unrealized,
        'empty_i': diagnostics.endpoint_i_empty,
        'empty_j': diagnostics.endpoint_j_empty,
        'measures': None if measures is None else measures.hex(),
        'unaccounted': [
            (p.site_i, p.site_j, p.realized_shifts, p.boundary_measure)
            for p in diagnostics.unaccounted_pairs
        ],
    })
    source = _source_identity(observations)
    if source is None or radii_id is None:
        raise ValueError('realization requires a bound source and backend radii')
    tessellation = diagnostics.tessellation_diagnostics
    if tessellation is not None:
        _check_fields(tessellation)
        for issue in tessellation.issues:
            _check_fields(issue)
    return _Realization(
        _observation_identity(observations).fingerprint, source.fingerprint,
        radii_id, geometry, None if tessellation is None else astuple(tessellation),
    )


def _bind_realization(diagnostics, observations, radii):
    _bind_originating_observations(diagnostics, observations)
    if diagnostics._realization is None:
        evidence = _realization(diagnostics, observations, _vector_id(radii))
        object.__setattr__(diagnostics, '_realization', evidence)
    else:
        diagnostics._check_realization(observations, radii)
    return diagnostics


@_hide_reconstruction('_originating_observations_init', '_realization_init')
@dataclass(frozen=True, slots=True)
class RealizedPairDiagnostics(_RealizationBound):
    """Diagnostics for matching candidate constraints to realized boundaries."""

    realized: np.ndarray
    unrealized: tuple[int, ...]
    realized_same_shift: np.ndarray
    realized_other_shift: np.ndarray
    realized_shifts: tuple[tuple[ShiftTuple, ...], ...]
    endpoint_i_empty: np.ndarray
    endpoint_j_empty: np.ndarray
    boundary_measure: np.ndarray | None
    cells: list[dict[str, Any]] | None
    tessellation_diagnostics: TessellationDiagnosticsAny | None
    unaccounted_pairs: tuple[UnaccountedRealizedPair, ...] = ()
    warnings: tuple[str, ...] = ()
    _: KW_ONLY
    _originating_observations_init: InitVar[
        SeparatorObservations | None
    ] = _ObservationBindingInit()
    _realization_init: InitVar[_Realization | None] = _RealizationInit()

    def __post_init__(
        self,
        _originating_observations_init: SeparatorObservations | None,
        _realization_init: _Realization | None,
    ) -> None:
        _check_fields(self, initializing=True, skip=('cells',))
        object.__setattr__(self, '_realization', _realization_init)
        object.__setattr__(
            self,
            'warnings',
            require_string_tuple(self.warnings, name='warnings'),
        )
        for name in (
            'realized', 'realized_same_shift', 'realized_other_shift',
            'endpoint_i_empty', 'endpoint_j_empty', 'boundary_measure',
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _immutable_array(value))
        if _originating_observations_init is not None:
            _require_complete_observations(_originating_observations_init)
            _bind_originating_observations(
                self,
                _originating_observations_init,
            )
            if _realization_init is not None:
                self._check_realization(_originating_observations_init)

    def _check_realization(self, observations, radii=None):
        evidence = self._realization
        if evidence is None:
            raise ValueError('missing separator realization evidence')
        if radii is not None and _vector_id(radii) != evidence.radii:
            raise ValueError('realization does not match the accepted radii')
        if evidence != _realization(self, observations, evidence.radii):
            raise ValueError('inconsistent separator realization geometry')

    @property
    def requested_image_matching(self) -> RequestedImageMatchView:
        """Return requested-pair and periodic-image matching diagnostics."""

        return RequestedImageMatchView(
            any_realization=self.realized,
            same_requested_shift=self.realized_same_shift,
            another_periodic_shift=self.realized_other_shift,
            realized_shifts=self.realized_shifts,
            unrealized_observation_indices=self.unrealized,
        )

    @property
    def geometry(self) -> RealizedGeometryView:
        """Return optional boundary/cell geometry and tessellation diagnostics."""

        return RealizedGeometryView(
            endpoint_i_empty=self.endpoint_i_empty,
            endpoint_j_empty=self.endpoint_j_empty,
            boundary_measure=self.boundary_measure,
            cells=self.cells,
            tessellation_diagnostics=self.tessellation_diagnostics,
            realized_but_unaccounted_pairs=self.unaccounted_pairs,
            warnings=self.warnings,
        )

    def to_records(
        self,
        constraints: SeparatorObservations,
        *,
        use_ids: bool = False,
    ) -> tuple[dict[str, object], ...]:
        """Return one plain-Python record per candidate pair."""

        use_ids_value = require_bool(use_ids, name='use_ids')
        originating = _originating_observations(
            self,
            context='realized diagnostics records',
        )
        _require_observation_association(
            originating,
            constraints,
            context='realized diagnostics records',
        )
        _require_intact_observations(originating)
        self._check_realization(originating)
        if originating is not constraints:
            _require_intact_observations(constraints)
        left, right = constraints.pair_labels(use_ids=use_ids_value)
        rows: list[dict[str, object]] = []
        left_is_int = np.issubdtype(np.asarray(left).dtype, np.integer)
        right_is_int = np.issubdtype(np.asarray(right).dtype, np.integer)
        for k in range(constraints.n_constraints):
            site_i = int(left[k]) if left_is_int else _plain_value(left[k])
            site_j = int(right[k]) if right_is_int else _plain_value(right[k])
            realized_shifts = tuple(
                tuple(int(v) for v in shift)
                for shift in self.realized_shifts[k]
            )
            rows.append(
                {
                    'constraint_index': int(k),
                    'row_id': _row_ids(originating)[k],
                    'site_i': site_i,
                    'site_j': site_j,
                    'shift': tuple(int(v) for v in constraints.shifts[k]),
                    'realized': bool(self.realized[k]),
                    'realized_same_shift': bool(self.realized_same_shift[k]),
                    'realized_other_shift': bool(self.realized_other_shift[k]),
                    'realized_shifts': realized_shifts,
                    'endpoint_i_empty': bool(self.endpoint_i_empty[k]),
                    'endpoint_j_empty': bool(self.endpoint_j_empty[k]),
                    'boundary_measure': _boundary_value(
                        self.boundary_measure, k, self.realized[k],
                    ),
                }
            )
        return tuple(rows)

    def unaccounted_records(
        self,
        *,
        ids: Sequence[int | np.integer] | np.ndarray | None = None,
    ) -> tuple[dict[str, object], ...]:
        """Return one record per realized-but-unaccounted unordered pair."""

        origin = getattr(self, '_originating_observations', None)
        if origin is not None:
            _require_intact_observations(origin)
            self._check_realization(origin)
        ids_array = None if ids is None else _validated_ids_array(ids)
        return tuple(
            pair._to_record(ids_array) for pair in self.unaccounted_pairs
        )

    def to_report(
        self,
        constraints: SeparatorObservations,
        *,
        use_ids: bool = False,
    ) -> dict[str, object]:
        """Return a JSON-friendly report for realized-boundary matching."""

        from .report import build_realized_report

        use_ids_value = require_bool(use_ids, name='use_ids')
        return build_realized_report(
            self,
            constraints,
            use_ids=use_ids_value,
        )


def _realized_pair_diagnostics_getstate(
    diagnostics: RealizedPairDiagnostics,
) -> list[object]:
    values = [getattr(diagnostics, field.name) for field in fields(diagnostics)]
    values.append(getattr(diagnostics, '_originating_observations', None))
    values.append(diagnostics._realization)
    return values


def _realized_pair_diagnostics_setstate(
    diagnostics: RealizedPairDiagnostics,
    state: list[object],
) -> None:
    diagnostic_fields = fields(diagnostics)
    values = list(state)
    evidence = values.pop() if len(values) == len(diagnostic_fields) + 2 else None
    if len(values) == len(diagnostic_fields) + 1:
        originating = values.pop()
    elif len(values) == len(diagnostic_fields):
        originating = None
    else:
        raise ValueError('invalid RealizedPairDiagnostics reconstruction state')
    for field, value in zip(diagnostic_fields, values):
        object.__setattr__(diagnostics, field.name, value)
    diagnostics.__post_init__(originating, evidence)


UnaccountedRealizedPair.__setstate__ = _restore_fields
RequestedImageMatchView.__setstate__ = _restore_fields
RealizedGeometryView.__setstate__ = _restore_fields
RealizedPairDiagnostics.__getstate__ = _realized_pair_diagnostics_getstate
RealizedPairDiagnostics.__setstate__ = _realized_pair_diagnostics_setstate


def match_realized_pairs(
    points: np.ndarray,
    *,
    domain: DomainAny,
    constraints: SeparatorObservations,
    weights: np.ndarray | None = None,
    radii: np.ndarray | None = None,
    contact_tol: float | None = None,
    return_boundary_measure: bool = False,
    return_cells: bool = False,
    return_tessellation_diagnostics: bool = False,
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'diagnose',
    unaccounted_pair_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'diagnose',
) -> RealizedPairDiagnostics:
    """Determine which resolved pair constraints correspond to realized boundaries.

    Each source-indexed ``(i, j, shift)`` is compared with the existing observed
    numerical boundaries. Same-operation preparation and stored native anchors
    transport image labels to a common effective reference; this does not
    certify source/native Cartesian equality or contact completeness. Returned
    raw cells retain their anchor-relative ``adjacent_shift`` labels, which may
    differ from diagnostic shifts. Missing required labels/anchors or nonintegral
    relative correspondence raise ``ValueError`` before classification. Supply
    exactly one of mathematical ``weights`` (preferred) or backend-compatible
    ``radii``. ``contact_tol`` forwards compute's finite nonnegative absolute
    support-distance override; None retains the relative default and zero asks
    for exact compatibility. It never bypasses complete effective accounting.
    """

    tessellation_check = require_string_choice(
        tessellation_check,
        name='tessellation_check',
        choices=('none', 'diagnose', 'warn', 'raise'),
    )
    unaccounted_pair_check = require_string_choice(
        unaccounted_pair_check,
        name='unaccounted_pair_check',
        choices=('none', 'diagnose', 'warn', 'raise'),
    )
    return_boundary_measure_value = require_bool(
        return_boundary_measure,
        name='return_boundary_measure',
    )
    return_cells_value = require_bool(return_cells, name='return_cells')
    return_tessellation_diagnostics_value = require_bool(
        return_tessellation_diagnostics,
        name='return_tessellation_diagnostics',
    )
    pts = _separator_points(points)
    # First use can permanently bind a direct observation set. Inspect the
    # caller's operands here, leaving power conversion to Forward.
    weights = unmasked_view(weights, name='weights')
    radii = unmasked_view(radii, name='radii')
    contact_tol = require_optional_nonnegative_finite_real(
        contact_tol, name='contact_tol',
    )
    _require_complete_observations(constraints)
    if pts.shape[0] != constraints.n_points:
        raise ValueError('points do not match the resolved constraint set')
    if constraints.dim != pts.shape[1]:
        raise ValueError('points do not match the resolved constraint dimension')
    _supported_realization_dim(constraints)
    _require_realization_domain(constraints.dim, domain)
    _bind_full_source(constraints, pts, domain)
    dim = int(pts.shape[1])
    compute = compute2d if dim == 2 else compute3d
    result = compute(
        pts, domain=domain, mode='power', weights=weights, radii=radii,
        contacts='identity', boundary_measures=return_boundary_measure_value,
        contact_tol=contact_tol, return_geometry=return_cells_value,
        return_diagnostics=return_tessellation_diagnostics_value,
        tessellation_check=tessellation_check,
    )
    tessellation_diagnostics = (result.tessellation_diagnostics
                                if return_tessellation_diagnostics_value else None)
    empty_by_id, shifts_by_pair, measure_by_pair_shift = _collect_boundary_maps(
        result, return_boundary_measure=return_boundary_measure_value)

    m = constraints.n_constraints
    realized = np.zeros(m, dtype=bool)
    realized_same_shift = np.zeros(m, dtype=bool)
    realized_other_shift = np.zeros(m, dtype=bool)
    endpoint_i_empty = np.zeros(m, dtype=bool)
    endpoint_j_empty = np.zeros(m, dtype=bool)
    realized_shifts_rows: list[tuple[ShiftTuple, ...]] = []
    boundary_measure = (
        np.full(m, np.nan, dtype=np.float64)
        if return_boundary_measure_value
        else None
    )
    unrealized: list[int] = []

    for k in range(m):
        i = int(constraints.i[k])
        j = int(constraints.j[k])
        target_shift = tuple(int(v) for v in constraints.shifts[k])
        endpoint_i_empty[k] = bool(empty_by_id.get(i, False))
        endpoint_j_empty[k] = bool(empty_by_id.get(j, False))

        forward = shifts_by_pair.get((i, j), set())
        reverse = {
            tuple(-int(v) for v in shift)
            for shift in shifts_by_pair.get((j, i), set())
        }
        realized_set = tuple(sorted(forward | reverse))
        realized_shifts_rows.append(realized_set)
        same = target_shift in realized_set
        any_realized = len(realized_set) > 0

        realized[k] = any_realized
        realized_same_shift[k] = same
        realized_other_shift[k] = any_realized and (not same)
        if not any_realized:
            unrealized.append(k)

        if boundary_measure is not None and any_realized:
            chosen = target_shift if same else realized_set[0]
            key_f = (i, j, chosen)
            key_r = (j, i, tuple(-int(v) for v in chosen))
            if key_f in measure_by_pair_shift:
                boundary_measure[k] = measure_by_pair_shift[key_f]
            elif key_r in measure_by_pair_shift:
                boundary_measure[k] = measure_by_pair_shift[key_r]

    warning_messages: list[str] = []
    unaccounted_pairs: tuple[UnaccountedRealizedPair, ...] = tuple()
    if unaccounted_pair_check != 'none':
        unaccounted_pairs = _collect_unaccounted_pairs(
            constraints,
            shifts_by_pair=shifts_by_pair,
            measure_by_pair_shift=measure_by_pair_shift,
            include_boundary_measure=return_boundary_measure_value,
        )
        if unaccounted_pairs:
            message = _format_unaccounted_pairs_message(unaccounted_pairs)
            if unaccounted_pair_check == 'warn':
                warning_messages.append(message)
            elif unaccounted_pair_check == 'raise':
                raise UnaccountedRealizedPairError(message, unaccounted_pairs)

    cells = None
    if return_cells_value:
        cells = result.to_cells()
        table = result.require_contacts()
        if result.has_tessellation_diagnostics and result.periodic_dimension:
            mark_contact_findings(cells, table, result.boundary_kind)
        project_contacts(cells, table)

    diagnostics = RealizedPairDiagnostics(
        realized=realized,
        unrealized=tuple(unrealized),
        realized_same_shift=realized_same_shift,
        realized_other_shift=realized_other_shift,
        realized_shifts=tuple(realized_shifts_rows),
        endpoint_i_empty=endpoint_i_empty,
        endpoint_j_empty=endpoint_j_empty,
        boundary_measure=boundary_measure,
        cells=cells,
        tessellation_diagnostics=tessellation_diagnostics,
        unaccounted_pairs=unaccounted_pairs,
        warnings=tuple(warning_messages),
    )
    return _bind_realization(diagnostics, constraints, result.backend_radii)


def _canonical_pair_and_shift(
    site_i: int,
    site_j: int,
    shift: ShiftTuple,
) -> tuple[PairKey, ShiftTuple]:
    i, j, c = canonical_key(int(site_i), int(site_j), tuple(int(v) for v in shift))
    return (i, j), c


def _collect_unaccounted_pairs(
    constraints: SeparatorObservations,
    *,
    shifts_by_pair: dict[tuple[int, int], set[ShiftTuple]],
    measure_by_pair_shift: dict[MeasureKey, float],
    include_boundary_measure: bool,
) -> tuple[UnaccountedRealizedPair, ...]:
    candidate_pairs = {
        (int(min(i, j)), int(max(i, j)))
        for i, j in zip(constraints.i.tolist(), constraints.j.tolist())
    }

    canonical_shifts: dict[PairKey, set[ShiftTuple]] = {}
    canonical_measure: dict[CanonicalMeasureKey, float] = {}
    for (site_i, site_j), shifts in shifts_by_pair.items():
        for shift in shifts:
            pair_key, pair_shift = _canonical_pair_and_shift(site_i, site_j, shift)
            canonical_shifts.setdefault(pair_key, set()).add(pair_shift)
            if include_boundary_measure:
                measure_key = (int(site_i), int(site_j), tuple(int(v) for v in shift))
                canonical_key = (pair_key[0], pair_key[1], pair_shift)
                if (
                    measure_key in measure_by_pair_shift
                    and canonical_key not in canonical_measure
                ):
                    canonical_measure[canonical_key] = (
                        measure_by_pair_shift[measure_key]
                    )

    rows: list[UnaccountedRealizedPair] = []
    for pair_key in sorted(canonical_shifts):
        if pair_key[0] == pair_key[1]:
            continue
        if pair_key in candidate_pairs:
            continue
        shifts = tuple(sorted(canonical_shifts[pair_key]))
        total_measure = None
        if include_boundary_measure:
            total_measure = float(
                sum(
                    canonical_measure.get((pair_key[0], pair_key[1], shift), 0.0)
                    for shift in shifts
                )
            )
        rows.append(
            UnaccountedRealizedPair(
                site_i=pair_key[0],
                site_j=pair_key[1],
                realized_shifts=shifts,
                boundary_measure=total_measure,
            )
        )
    return tuple(rows)


def _format_unaccounted_pairs_message(
    unaccounted_pairs: tuple[UnaccountedRealizedPair, ...],
) -> str:
    preview = ', '.join(
        f'({pair.site_i}, {pair.site_j})' for pair in unaccounted_pairs[:5]
    )
    extra = ''
    if len(unaccounted_pairs) > 5:
        extra = f' and {len(unaccounted_pairs) - 5} more'
    return (
        'realized tessellation contains internal boundaries for candidate-absent '
        f'point pairs: {preview}{extra}'
    )


def _collect_boundary_maps(result, *, return_boundary_measure):
    """Boolean absence requires complete effective observed identity accounting.

    One-sided positive identities count. A directed scalar measure has no
    defined aggregation for multiple occurrences, so those requests refuse.
    """
    contacts = result.require_contacts()
    contacts.require_complete(reference='effective', reciprocal=False)
    empty_by_id = {int(i): bool(empty)
                   for i, empty in zip(result.ids, result.empty_mask)}
    shifts_by_pair = {}
    measures = {}
    for row in contacts:
        if row.wall is not None:
            continue
        i, j, shift = row.occurrence[0], row.adjacent_cell, row.effective_shift
        shifts_by_pair.setdefault((i, j), set()).add(shift)
        if return_boundary_measure:
            key = (i, j, shift)
            if key in measures:
                raise ValueError(
                    f'multiple directed occurrences for scalar measure: {key}')
            if row.measure is None:
                raise ValueError(f'boundary measure unavailable: {row.occurrence}')
            measures[key] = row.measure
    return empty_by_id, shifts_by_pair, measures
