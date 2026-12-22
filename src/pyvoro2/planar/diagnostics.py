"""Severity-complete planar tessellation diagnostics and sanity checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from ..contacts import BoundaryAttribution
from ..result import TessellationResult
from .._internal.cell_output import DEFAULT_TRUE
from .._internal.boundary_association import unpack_cells

from .._internal.inputs import coerce_external_id_array
from .._internal.planar.domain_geometry import geometry2d
from .._internal.tessellation_diagnostics import (
    observed_contact_diagnostics,
    classify_expected_ids,
    diagnostics_ok,
    reset_owned_annotations,
    stable_measure_sum,
    validate_cell_measure,
)
from .._internal.validation import (
    require_bool,
    require_nonnegative_finite_real,
    require_optional_bool,
    require_string,
    require_string_choice,
)
from .domains import Box, RectangularCell


Domain2D = Box | RectangularCell


@dataclass(frozen=True, slots=True)
class TessellationIssue:
    code: str
    severity: Literal['info', 'warning', 'error']
    message: str
    examples: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'code', require_string(self.code, name='code'))
        object.__setattr__(
            self,
            'severity',
            require_string_choice(
                self.severity,
                name='severity',
                choices=('info', 'warning', 'error'),
            ),
        )
        object.__setattr__(
            self,
            'message',
            require_string(self.message, name='message'),
        )


@dataclass(frozen=True, slots=True)
class TessellationDiagnostics:
    domain_area: float
    sum_cell_area: float
    area_ratio: float
    area_gap: float
    area_overlap: float
    n_sites_expected: int
    n_cells_returned: int
    missing_ids: tuple[int, ...]
    empty_ids: tuple[int, ...]
    edge_shift_available: bool
    reciprocity_checked: bool
    n_edges_total: int
    n_edges_orphan: int
    n_edges_mismatched: int
    issues: tuple[TessellationIssue, ...]
    ok_area: bool
    ok_reciprocity: bool
    ok: bool


class TessellationError(ValueError):
    """Raised when planar tessellation sanity checks fail."""

    def __init__(self, message: str, diagnostics: TessellationDiagnostics):
        super().__init__(message, diagnostics)
        self.diagnostics = diagnostics

    def __str__(self) -> str:
        return str(self.args[0])


def _domain_area(domain: Domain2D) -> float:
    geom = geometry2d(domain)
    (_lengths, area) = geom._lengths_and_area()
    return float(area)


def _is_periodic_domain(domain: Domain2D) -> bool:
    return bool(geometry2d(domain).has_any_periodic_axis)


def analyze_tessellation(
    cells: Sequence[dict[str, Any]] | TessellationResult,
    domain: Domain2D,
    *,
    contacts: BoundaryAttribution | None = None,
    expected_ids: Sequence[int] | None = None,
    mode: str | None = None,
    area_tol_rel: float = 1e-8,
    area_tol_abs: float = 1e-12,
    check_reciprocity: bool = True,
    mark_edges: bool = DEFAULT_TRUE,
) -> TessellationDiagnostics:
    """Analyze planar tessellation sanity and optionally annotate edges.

    Missing expected IDs are errors in standard mode, informational hidden
    cells in power mode, and warnings when ``mode=None``. Requested periodic
    reciprocity is required. Invalid cell areas and closure failures are
    explicit errors. When marking is enabled, analyzer-owned edge flags are
    reset before current findings are marked. Structured inputs are read-only.
    For marking, pass ``result.to_cells()`` and ``contacts=result.contacts``.
    """

    if mark_edges is DEFAULT_TRUE:
        mark_edges = not isinstance(cells, TessellationResult)
    return _analyze_tessellation(
        cells,
        domain,
        contacts=contacts,
        expected_ids=expected_ids,
        mode=mode,
        area_tol_rel=area_tol_rel,
        area_tol_abs=area_tol_abs,
        check_reciprocity=require_bool(check_reciprocity, name='check_reciprocity')
        and (_is_periodic_domain(domain) or contacts is not None
             or getattr(cells, 'contacts', None) is not None),
        reciprocity_required=True,
        mark_edges=mark_edges,
    )


def _analyze_tessellation(
    cells: Sequence[dict[str, Any]] | TessellationResult,
    domain: Domain2D,
    *,
    contacts: BoundaryAttribution | None = None,
    expected_ids: Sequence[int] | None = None,
    mode: str | None = None,
    area_tol_rel: float = 1e-8,
    area_tol_abs: float = 1e-12,
    check_reciprocity: bool = True,
    reciprocity_required: bool,
    mark_edges: bool = True,
) -> TessellationDiagnostics:
    """Private analyzer with an explicit required/optional reciprocity policy."""

    if mode is not None:
        mode = require_string_choice(
            mode,
            name='mode',
            choices=('standard', 'power'),
        )
    area_tol_rel = require_nonnegative_finite_real(
        area_tol_rel,
        name='area_tol_rel',
    )
    area_tol_abs = require_nonnegative_finite_real(
        area_tol_abs,
        name='area_tol_abs',
    )
    check_reciprocity = require_bool(
        check_reciprocity,
        name='check_reciprocity',
    )
    mark_edges = require_bool(mark_edges, name='mark_edges')
    expected_ids_array = (
        None
        if expected_ids is None
        else coerce_external_id_array(expected_ids, name='expected_ids')
    )
    cells, contacts = unpack_cells(
        cells, contacts, domain=domain, require_source=True,
        editing=mark_edges, aggregate=not mark_edges)

    issues: list[TessellationIssue] = []

    dom_area = _domain_area(domain)
    valid_areas: list[float] = []
    measures_valid = True
    empty_ids: list[int] = []
    present_ids: list[int] = []
    for cell in cells:
        cid = int(cell.get('id', -1))
        if cid >= 0:
            present_ids.append(cid)
        empty = bool(cell.get('empty', False))
        if empty:
            if cid >= 0:
                empty_ids.append(cid)
        measure = validate_cell_measure(cell, field='area', empty=empty)
        if not measure.valid:
            measures_valid = False
            for code in measure.issue_codes:
                if code == 'MISSING_CELL_MEASURE':
                    message = f'Non-empty cell {cid} is missing its area'
                elif code == 'INVALID_CELL_MEASURE':
                    message = f'Cell {cid} has an invalid non-real area'
                elif code == 'NONFINITE_CELL_MEASURE':
                    message = f'Cell {cid} has a non-finite area'
                elif code == 'NEGATIVE_CELL_MEASURE':
                    message = f'Cell {cid} has a negative area'
                else:
                    message = f'Empty cell {cid} has a nonzero area'
                issues.append(
                    TessellationIssue(
                        code,
                        'error',
                        message,
                        examples=((cid,) if cid >= 0 else ()),
                    )
                )
        elif not empty:
            assert measure.value is not None
            valid_areas.append(measure.value)

    sum_area = stable_measure_sum(valid_areas)
    domain_area_valid = bool(np.isfinite(dom_area) and dom_area > 0.0)
    if not domain_area_valid:
        issues.append(
            TessellationIssue('DOMAIN_AREA', 'error', 'Domain area is non-positive')
        )
        dom_area = max(dom_area, 0.0)

    area_tol = max(float(area_tol_abs), float(area_tol_rel) * dom_area)
    diff = sum_area - dom_area
    aggregate_overflow = bool(np.isposinf(sum_area))
    ok_area = bool(
        measures_valid
        and domain_area_valid
        and not aggregate_overflow
        and abs(diff) <= area_tol
    )
    gap = max(0.0, dom_area - sum_area)
    overlap = max(0.0, sum_area - dom_area)
    if measures_valid and domain_area_valid:
        if aggregate_overflow:
            issues.append(
                TessellationIssue(
                    'OVERLAP',
                    'error',
                    'Sum of cell areas exceeds the finite representable range',
                )
            )
        elif not ok_area:
            if gap > area_tol:
                issues.append(
                    TessellationIssue(
                        'GAP',
                        'error',
                        f'Sum of cell areas is smaller than domain area by {gap:g}',
                    )
                )
            if overlap > area_tol:
                issues.append(
                    TessellationIssue(
                        'OVERLAP',
                        'error',
                        f'Sum of cell areas exceeds domain area by {overlap:g}',
                    )
                )

    missing_ids: list[int] = []
    if expected_ids_array is not None:
        classification = classify_expected_ids(
            expected_ids_array.tolist(),
            present_ids,
            mode=mode,
        )
        missing_ids = list(classification.missing_ids)
        empty_ids.extend(classification.hidden_ids)
        if classification.issue_code is not None:
            subject = (
                'hidden power'
                if classification.issue_code == 'HIDDEN_IDS'
                else 'expected'
            )
            issues.append(
                TessellationIssue(
                    classification.issue_code,
                    classification.severity,
                    f'{len(missing_ids)} {subject} ids are absent from output',
                    examples=tuple(missing_ids[:10]),
                )
            )

    if mark_edges:
        reset_owned_annotations(
            (
                edge
                for cell in cells
                for edge in (cell.get('edges') or [])
            ),
            fields=('orphan', 'reciprocal_missing', 'reciprocal_mismatch'),
        )

    findings = observed_contact_diagnostics(
        contacts, required=reciprocity_required,
        requested=check_reciprocity,
        cells=cells, boundary_key='edges', mark=mark_edges)
    (
        edge_shift_available,
        reciprocity_checked,
        n_edges_total,
        n_orphan,
        n_mismatch,
        ok_recip,
        contact_issues,
    ) = findings
    issues.extend(TessellationIssue(*issue) for issue in contact_issues)

    ok = diagnostics_ok(issues)
    if not ok and mode is not None:
        issues.append(
            TessellationIssue('MODE', 'info', f'Diagnostics produced for mode={mode!r}')
        )

    return TessellationDiagnostics(
        domain_area=float(dom_area),
        sum_cell_area=float(sum_area),
        area_ratio=float(sum_area / dom_area) if dom_area > 0 else 0.0,
        area_gap=float(gap),
        area_overlap=float(overlap),
        n_sites_expected=int(
            expected_ids_array.size
            if expected_ids_array is not None
            else len(set(present_ids))
        ),
        n_cells_returned=int(len(cells)),
        missing_ids=tuple(int(x) for x in missing_ids),
        empty_ids=tuple(int(x) for x in sorted(set(empty_ids))),
        edge_shift_available=bool(edge_shift_available),
        reciprocity_checked=bool(reciprocity_checked),
        n_edges_total=int(n_edges_total),
        n_edges_orphan=int(n_orphan),
        n_edges_mismatched=int(n_mismatch),
        issues=tuple(issues),
        ok_area=bool(ok_area),
        ok_reciprocity=bool(ok_recip),
        ok=bool(ok),
    )


def validate_tessellation(
    cells: Sequence[dict[str, Any]] | TessellationResult,
    domain: Domain2D,
    *,
    contacts: BoundaryAttribution | None = None,
    expected_ids: Sequence[int] | None = None,
    mode: str | None = None,
    level: Literal['basic', 'strict'] = 'basic',
    require_reciprocity: bool | None = None,
    area_tol_rel: float = 1e-8,
    area_tol_abs: float = 1e-12,
    mark_edges: bool | None = None,
) -> TessellationDiagnostics:
    """Validate planar tessellation sanity using the final diagnostic policy.

    Optional reciprocity inspection emits warning/info findings, while required
    reciprocity emits errors. Strict validation raises exactly when the returned
    diagnostics have ``ok=False``.
    """

    level = require_string_choice(
        level,
        name='level',
        choices=('basic', 'strict'),
    )
    if mode is not None:
        mode = require_string_choice(
            mode,
            name='mode',
            choices=('standard', 'power'),
        )

    require_reciprocity = require_optional_bool(
        require_reciprocity,
        name='require_reciprocity',
    )
    mark_edges = require_optional_bool(mark_edges, name='mark_edges')

    periodic = _is_periodic_domain(domain)
    if require_reciprocity is None:
        require_reciprocity = bool(periodic)
    if mark_edges is None:
        mark_edges = bool(periodic) and not isinstance(cells, TessellationResult)

    diag = _analyze_tessellation(
        cells,
        domain,
        contacts=contacts,
        expected_ids=expected_ids,
        mode=mode,
        area_tol_rel=area_tol_rel,
        area_tol_abs=area_tol_abs,
        check_reciprocity=bool(periodic or require_reciprocity or contacts is not None
                               or getattr(cells, 'contacts', None) is not None),
        reciprocity_required=bool(require_reciprocity),
        mark_edges=mark_edges,
    )

    if level == 'strict' and not diag.ok:
        error = next(
            (issue for issue in diag.issues if issue.severity == 'error'),
            None,
        )
        if error is None:  # pragma: no cover - guarded by severity-complete policy
            message = 'Tessellation validation failed'
        else:
            message = (
                f'Tessellation validation failed ({error.code}): '
                f'{error.message}'
            )
        raise TessellationError(message, diag)

    return diag
