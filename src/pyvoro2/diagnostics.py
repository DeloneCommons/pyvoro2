"""Tessellation diagnostics and sanity checks.

These utilities help detect when the computed collection of cells may not form
an expected partition of the domain (e.g. due to numerical issues or missing
cells in the output when empty cells are omitted).

Key ideas:
  - Required invariant failures are explicit error-severity issues and make
    ``diagnostics.ok`` false.
  - Warning- and info-only findings do not fail ``diagnostics.ok``.
  - For periodic domains, faces should be reciprocal: if cell i has a face to
    (j, s), then cell j should have a face to (i, -s).

The public entry point is :func:`analyze_tessellation`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from .contacts import BoundaryAttribution
from .result import TessellationResult
from ._internal.cell_output import DEFAULT_TRUE
from ._internal.boundary_association import unpack_cells

from .domains import Box, OrthorhombicCell, PeriodicCell
from ._internal.inputs import coerce_external_id_array
from ._internal.tessellation_diagnostics import (
    observed_contact_diagnostics,
    classify_expected_ids,
    diagnostics_ok,
    reset_owned_annotations,
    stable_measure_sum,
    validate_cell_measure,
)
from ._internal.validation import (
    require_bool,
    require_nonnegative_finite_real,
    require_optional_bool,
    require_string,
    require_string_choice,
)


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
    domain_volume: float
    sum_cell_volume: float
    volume_ratio: float
    volume_gap: float
    volume_overlap: float
    n_sites_expected: int
    n_cells_returned: int
    missing_ids: tuple[int, ...]
    empty_ids: tuple[int, ...]
    face_shift_available: bool
    reciprocity_checked: bool
    n_faces_total: int
    n_faces_orphan: int
    n_faces_mismatched: int
    issues: tuple[TessellationIssue, ...]
    ok_volume: bool
    ok_reciprocity: bool
    ok: bool


class TessellationError(ValueError):
    """Raised when tessellation sanity checks fail under strict settings."""

    def __init__(self, message: str, diagnostics: TessellationDiagnostics):
        super().__init__(message, diagnostics)
        self.diagnostics = diagnostics

    def __str__(self) -> str:
        return str(self.args[0])


def _domain_volume(domain: Box | OrthorhombicCell | PeriodicCell) -> float:
    if isinstance(domain, (Box, OrthorhombicCell)):
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = domain.bounds
        return float((xmax - xmin) * (ymax - ymin) * (zmax - zmin))
    vec = np.asarray(domain.vectors, dtype=np.float64)
    # vectors are rows -> det of rows
    return float(abs(np.linalg.det(vec)))


def _is_periodic_domain(domain: Box | OrthorhombicCell | PeriodicCell) -> bool:
    """Return True if the domain has any periodicity."""
    if isinstance(domain, PeriodicCell):
        return True
    if isinstance(domain, OrthorhombicCell):
        return bool(any(bool(x) for x in domain.periodic))
    return False


def analyze_tessellation(
    cells: Sequence[dict[str, Any]] | TessellationResult,
    domain: Box | OrthorhombicCell | PeriodicCell,
    *,
    contacts: BoundaryAttribution | None = None,
    expected_ids: Sequence[int] | None = None,
    mode: str | None = None,
    volume_tol_rel: float = 1e-8,
    volume_tol_abs: float = 1e-12,
    check_reciprocity: bool = True,
    mark_faces: bool = DEFAULT_TRUE,
) -> TessellationDiagnostics:
    """Analyze tessellation sanity and (optionally) annotate faces.

    This function is designed to be conservative: it reports issues but does not
    modify geometry. If `mark_faces=True`, it will annotate face dicts with
    local flags such as `orphan` and `reciprocal_mismatch`. Structured inputs
    are read-only. For marking, pass ``result.to_cells()`` and
    ``contacts=result.contacts``.

    Args:
        cells: Output of :func:`pyvoro2.compute`.
        domain: Domain used for computation.
        expected_ids: Optional list of expected cell ids (useful when ids were
            remapped by the user). If provided, missing ids are reported.
        mode: Optional mode string ('standard'|'power') selecting expected-ID
            semantics. Missing standard IDs are errors, missing power IDs are
            informational hidden cells, and ``None`` leaves them as warnings.
        volume_tol_rel: Relative tolerance for domain volume comparison.
        volume_tol_abs: Absolute tolerance for domain volume comparison.
        check_reciprocity: Whether to check face reciprocity (periodic domains
            or when a contact table is supplied for a nonperiodic domain).
            Unavailable identities or reciprocal evidence are errors for a
            requested public check.
        mark_faces: If True, reset and then annotate the analyzer-owned face
            flags in place. The default marks editable records only. If False,
            existing caller annotations are untouched.

    Returns:
        TessellationDiagnostics
    """
    if mark_faces is DEFAULT_TRUE:
        mark_faces = not isinstance(cells, TessellationResult)
    return _analyze_tessellation(
        cells,
        domain,
        contacts=contacts,
        expected_ids=expected_ids,
        mode=mode,
        volume_tol_rel=volume_tol_rel,
        volume_tol_abs=volume_tol_abs,
        check_reciprocity=require_bool(check_reciprocity, name='check_reciprocity')
        and (_is_periodic_domain(domain) or contacts is not None
             or getattr(cells, 'contacts', None) is not None),
        reciprocity_required=True,
        mark_faces=mark_faces,
    )


def _analyze_tessellation(
    cells: Sequence[dict[str, Any]] | TessellationResult,
    domain: Box | OrthorhombicCell | PeriodicCell,
    *,
    contacts: BoundaryAttribution | None = None,
    expected_ids: Sequence[int] | None = None,
    mode: str | None = None,
    volume_tol_rel: float = 1e-8,
    volume_tol_abs: float = 1e-12,
    check_reciprocity: bool = True,
    reciprocity_required: bool,
    mark_faces: bool = True,
) -> TessellationDiagnostics:
    """Private analyzer with an explicit required/optional reciprocity policy."""

    if mode is not None:
        mode = require_string_choice(
            mode,
            name='mode',
            choices=('standard', 'power'),
        )
    volume_tol_rel = require_nonnegative_finite_real(
        volume_tol_rel,
        name='volume_tol_rel',
    )
    volume_tol_abs = require_nonnegative_finite_real(
        volume_tol_abs,
        name='volume_tol_abs',
    )
    check_reciprocity = require_bool(
        check_reciprocity,
        name='check_reciprocity',
    )
    mark_faces = require_bool(mark_faces, name='mark_faces')
    expected_ids_array = (
        None
        if expected_ids is None
        else coerce_external_id_array(expected_ids, name='expected_ids')
    )
    cells, contacts = unpack_cells(
        cells, contacts, domain=domain, require_source=True,
        editing=mark_faces, aggregate=not mark_faces)

    issues: list[TessellationIssue] = []

    # --- Volume sanity ---
    dom_vol = _domain_volume(domain)
    valid_volumes: list[float] = []
    measures_valid = True
    empty_ids: list[int] = []
    present_ids: list[int] = []
    for c in cells:
        cid = int(c.get('id', -1))
        if cid >= 0:
            present_ids.append(cid)
        empty = bool(c.get('empty', False))
        if empty:
            if cid >= 0:
                empty_ids.append(cid)
        measure = validate_cell_measure(c, field='volume', empty=empty)
        if not measure.valid:
            measures_valid = False
            for code in measure.issue_codes:
                if code == 'MISSING_CELL_MEASURE':
                    message = f'Non-empty cell {cid} is missing its volume'
                elif code == 'INVALID_CELL_MEASURE':
                    message = f'Cell {cid} has an invalid non-real volume'
                elif code == 'NONFINITE_CELL_MEASURE':
                    message = f'Cell {cid} has a non-finite volume'
                elif code == 'NEGATIVE_CELL_MEASURE':
                    message = f'Cell {cid} has a negative volume'
                else:
                    message = f'Empty cell {cid} has a nonzero volume'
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
            valid_volumes.append(measure.value)

    sum_vol = stable_measure_sum(valid_volumes)
    domain_volume_valid = bool(np.isfinite(dom_vol) and dom_vol > 0.0)
    if not domain_volume_valid:
        # Degenerate domain; treat as error.
        issues.append(
            TessellationIssue('DOMAIN_VOLUME', 'error', 'Domain volume is non-positive')
        )
        dom_vol = max(dom_vol, 0.0)

    vol_tol = max(float(volume_tol_abs), float(volume_tol_rel) * dom_vol)
    diff = sum_vol - dom_vol
    aggregate_overflow = bool(np.isposinf(sum_vol))
    ok_volume = bool(
        measures_valid
        and domain_volume_valid
        and not aggregate_overflow
        and abs(diff) <= vol_tol
    )
    gap = max(0.0, dom_vol - sum_vol)
    overlap = max(0.0, sum_vol - dom_vol)
    if measures_valid and domain_volume_valid:
        if aggregate_overflow:
            issues.append(
                TessellationIssue(
                    'OVERLAP',
                    'error',
                    'Sum of cell volumes exceeds the finite representable range',
                )
            )
        elif not ok_volume:
            if gap > vol_tol:
                issues.append(
                    TessellationIssue(
                        'GAP',
                        'error',
                        f'Sum of cell volumes is smaller than domain volume by {gap:g}',
                    )
                )
            if overlap > vol_tol:
                issues.append(
                    TessellationIssue(
                        'OVERLAP',
                        'error',
                        f'Sum of cell volumes exceeds domain volume by {overlap:g}',
                    )
                )

    # --- Missing ids (optional) ---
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

    if mark_faces:
        reset_owned_annotations(
            (
                face
                for cell in cells
                for face in (cell.get('faces') or [])
            ),
            fields=('orphan', 'reciprocal_missing', 'reciprocal_mismatch'),
        )

    findings = observed_contact_diagnostics(
        contacts, required=reciprocity_required,
        requested=check_reciprocity,
        cells=cells, boundary_key='faces', mark=mark_faces)
    (
        face_shift_available,
        reciprocity_checked,
        n_faces_total,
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

    diag = TessellationDiagnostics(
        domain_volume=float(dom_vol),
        sum_cell_volume=float(sum_vol),
        volume_ratio=float(sum_vol / dom_vol) if dom_vol > 0 else 0.0,
        volume_gap=float(gap),
        volume_overlap=float(overlap),
        n_sites_expected=int(
            expected_ids_array.size
            if expected_ids_array is not None
            else len(set(present_ids))
        ),
        n_cells_returned=int(len(cells)),
        missing_ids=tuple(int(x) for x in missing_ids),
        empty_ids=tuple(int(x) for x in sorted(set(empty_ids))),
        face_shift_available=bool(face_shift_available),
        reciprocity_checked=bool(reciprocity_checked),
        n_faces_total=int(n_faces_total),
        n_faces_orphan=int(n_orphan),
        n_faces_mismatched=int(n_mismatch),
        issues=tuple(issues),
        ok_volume=bool(ok_volume),
        ok_reciprocity=bool(ok_recip),
        ok=bool(ok),
    )

    return diag


def validate_tessellation(
    cells: Sequence[dict[str, Any]] | TessellationResult,
    domain: Box | OrthorhombicCell | PeriodicCell,
    *,
    contacts: BoundaryAttribution | None = None,
    expected_ids: Sequence[int] | None = None,
    mode: str | None = None,
    level: Literal['basic', 'strict'] = 'basic',
    require_reciprocity: bool | None = None,
    volume_tol_rel: float = 1e-8,
    volume_tol_abs: float = 1e-12,
    mark_faces: bool | None = None,
) -> TessellationDiagnostics:
    """Validate tessellation sanity, optionally raising in strict mode.

    This is a convenience wrapper around :func:`analyze_tessellation`.

    Args:
        cells: Output of :func:`pyvoro2.compute`.
        domain: Domain used for computation.
        expected_ids: Optional list of expected ids.
        mode: Optional mode selecting standard, power, or undeclared expected-ID
            semantics.
        level: 'basic' returns diagnostics; 'strict' raises
            :class:`TessellationError` when validation fails.
        require_reciprocity: If True, periodic reciprocity findings are errors.
            If False, they are inspected as warning/info findings. If None,
            defaults to True for periodic domains and False otherwise.
        volume_tol_rel: Relative tolerance for volume closure.
        volume_tol_abs: Absolute tolerance for volume closure.
        mark_faces: Whether to annotate faces with local flags.

    Returns:
        TessellationDiagnostics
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
    mark_faces = require_optional_bool(mark_faces, name='mark_faces')

    periodic = _is_periodic_domain(domain)
    if require_reciprocity is None:
        require_reciprocity = bool(periodic)
    if mark_faces is None:
        mark_faces = bool(periodic) and not isinstance(cells, TessellationResult)

    diag = _analyze_tessellation(
        cells,
        domain,
        contacts=contacts,
        expected_ids=expected_ids,
        mode=mode,
        volume_tol_rel=volume_tol_rel,
        volume_tol_abs=volume_tol_abs,
        check_reciprocity=bool(periodic or require_reciprocity or contacts is not None
                               or getattr(cells, 'contacts', None) is not None),
        reciprocity_required=bool(require_reciprocity),
        mark_faces=mark_faces,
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
