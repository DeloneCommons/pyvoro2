"""Shared private policy helpers for tessellation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Iterable, Literal, Mapping, MutableMapping, Sequence

import numpy as np

from .validation import require_unmasked


Severity = Literal['info', 'warning', 'error']


@dataclass(frozen=True, slots=True)
class MeasureValidation:
    """Validated cell measure and any deterministic category failures."""

    value: float | None
    issue_codes: tuple[str, ...] = ()
    masked: bool = False

    @property
    def valid(self) -> bool:
        return not self.issue_codes


@dataclass(frozen=True, slots=True)
class ExpectedIdClassification:
    """Mode-aware classification of absent expected cell IDs."""

    missing_ids: tuple[int, ...]
    hidden_ids: tuple[int, ...]
    issue_code: str | None
    severity: Severity | None


def cell_identity(cell: Mapping[str, Any]) -> tuple[int, bool]:
    """Check both operands before integer or truth conversion."""
    cid = cell.get('id', -1)
    empty = cell.get('empty', False)
    require_unmasked(cid, name='cell.id')
    require_unmasked(empty, name='cell.empty')
    return int(cid), bool(empty)


def validate_cell_measure(
    cell: Mapping[str, Any],
    *,
    field: str,
    empty: bool,
) -> MeasureValidation:
    """Validate one raw area/volume value without lossy category coercion."""

    if field not in cell:
        if empty:
            return MeasureValidation(None)
        return MeasureValidation(None, ('MISSING_CELL_MEASURE',))

    value = cell[field]
    if (
        isinstance(
            value,
            (bool, np.bool_, complex, np.complexfloating, str, bytes, np.ndarray),
        )
        or not isinstance(value, (Real, np.integer, np.floating))
    ):
        # Keep the existing diagnostic channel for invalid measures, but do
        # not commit annotations when the input contains a missing entry.
        try:
            require_unmasked(value, name=field)
        except ValueError:
            return MeasureValidation(None, ('INVALID_CELL_MEASURE',), masked=True)
        return MeasureValidation(None, ('INVALID_CELL_MEASURE',))

    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError):
        return MeasureValidation(None, ('NONFINITE_CELL_MEASURE',))
    if not math.isfinite(converted):
        return MeasureValidation(None, ('NONFINITE_CELL_MEASURE',))

    issue_codes: list[str] = []
    if converted < 0.0:
        issue_codes.append('NEGATIVE_CELL_MEASURE')
    if empty and converted != 0.0:
        issue_codes.append('EMPTY_CELL_NONZERO_MEASURE')
    return MeasureValidation(converted, tuple(issue_codes))


def stable_measure_sum(values: Iterable[float]) -> float:
    """Reduce validated finite non-negative measures with stable summation.

    If their mathematical sum exceeds binary64 range, return positive infinity
    so the analyzers can report the aggregate as a closure overlap. Individual
    finite terms remain valid cell measures.
    """

    try:
        return float(math.fsum(values))
    except OverflowError:
        return math.inf


def classify_expected_ids(
    expected_ids: Sequence[int],
    present_ids: Iterable[int],
    *,
    mode: str | None,
) -> ExpectedIdClassification:
    """Classify absent expected IDs under standard/power/raw semantics."""

    missing = tuple(sorted(set(int(x) for x in expected_ids) - set(present_ids)))
    if not missing:
        return ExpectedIdClassification((), (), None, None)
    if mode == 'standard':
        return ExpectedIdClassification(missing, (), 'MISSING_IDS', 'error')
    if mode == 'power':
        return ExpectedIdClassification(missing, missing, 'HIDDEN_IDS', 'info')
    return ExpectedIdClassification(missing, (), 'MISSING_IDS', 'warning')


def reciprocity_issue_severity(
    *,
    required: bool,
    missing_shifts: bool = False,
) -> Severity:
    """Return the frozen required/optional reciprocity issue severity."""

    if required:
        return 'error'
    return 'info' if missing_shifts else 'warning'


def diagnostics_ok(issues: Iterable[object]) -> bool:
    """Return true exactly when no diagnostic issue is error-severity."""

    return not any(getattr(issue, 'severity', None) == 'error' for issue in issues)


def reset_owned_annotations(
    records: Iterable[MutableMapping[str, Any]],
    *,
    fields: Sequence[str],
) -> None:
    """Reset mutable annotations owned by a rerunnable analyzer."""

    for record in records:
        for field in fields:
            record[field] = False


def observed_contact_diagnostics(contacts, *, required, requested, cells,
                                 boundary_key, mark):
    """Consume G1a evidence without a second matcher or size-based omissions."""
    available = contacts is not None and 'reciprocal' in contacts.products
    if mark and not (requested and available):
        from .boundary_association import boundary_records
        pending = [boundary for cell in cells
                   for boundary in boundary_records(cell, boundary_key)]
        reset_owned_annotations(
            pending,
            fields=('orphan', 'reciprocal_missing', 'reciprocal_mismatch'),
        )
    if not requested:
        return False, False, 0, 0, 0, True, ()
    if not available:
        issue = ('CONTACTS_UNAVAILABLE', reciprocity_issue_severity(
            required=required, missing_shifts=True),
            'Reciprocal attribution is unavailable; request contacts="reciprocal"')
        return False, False, 0, 0, 0, False, (issue,)
    rows = [r for r in contacts if r.wall is None]
    unavailable = [r for r in rows if r.anchor_shift is None]
    missing = [r for r in rows if r.anchor_shift is not None and r.reciprocal is None]
    incompatible = [r for r in missing if 'incompatible_counterpart' in r.issues]
    issues = []
    for code, values, message in (
        (
            'CONTACT_IDENTITY_UNAVAILABLE',
            unavailable,
            'observed identities are unresolved',
        ),
        ('MISSING_RECIPROCAL', missing, 'observations lack verified reciprocity'),
        ('RECIPROCAL_MISMATCH', incompatible, 'observed counterparts are incompatible'),
    ):
        if values:
            issues.append(
                (
                    code,
                    reciprocity_issue_severity(
                        required=required,
                        missing_shifts=code == 'CONTACT_IDENTITY_UNAVAILABLE',
                    ),
                    f'{len(values)} {message}',
                    tuple(r.occurrence for r in values[:10]),
                )
            )
    if mark:
        mark_contact_findings(cells, contacts, boundary_key)
    return (not unavailable, True, len(rows), len(missing), len(incompatible),
            not unavailable and not missing, tuple(issues))


def mark_contact_findings(cells, contacts, boundary_key):
    """Mark the selected reciprocal findings on editable boundary records."""
    from .boundary_association import BoundaryAssociation, boundary_records
    association = BoundaryAssociation(contacts)
    pending = []
    for cell in cells:
        for boundary in boundary_records(cell, boundary_key):
            _, row = association.resolve(cell, boundary)
            if row is None:
                raise ValueError('diagnostic marking requires attached attribution')
            pending.append((boundary, row))

    # Resolution also checks the last projected identity. Do not clear even
    # one old flag until all consumed projections agree with the table.
    for boundary, row in pending:
        internal = row.wall is None
        boundary['reciprocal_missing'] = internal and row.reciprocal is None
        boundary['orphan'] = internal and 'missing_counterpart' in row.issues
        boundary['reciprocal_mismatch'] = (
            internal and 'incompatible_counterpart' in row.issues
        )
