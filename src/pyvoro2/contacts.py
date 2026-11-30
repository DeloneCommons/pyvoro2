"""Immutable attribution of original observed boundary occurrences.

Graph keys deduplicate identities only. Completeness refers to this native
observation, never to all positive facets of a mathematical source diagram.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ._internal.native_evidence import NativeEvidence
from ._internal.validation import require_bool, require_string_choice


def canonical_key(owner, adjacent, shift):
    """Lexicographic identity modulo directed reversal, including self-images."""
    forward = (owner, adjacent, tuple(shift))
    reverse = (adjacent, owner, tuple(-x for x in shift))
    return min(forward, reverse)


@dataclass(frozen=True, slots=True)
class PhysicalWall:
    """Established inactive-axis wall in the native rectangular frame."""
    axis: int
    side: str
    coordinate: float


@dataclass(frozen=True, slots=True)
class ContactBoundary:
    """One original directed observation; optional evidence is independent.

    ``local_vertices`` retains native order (inward in 3D). ``measure`` is the
    vector-area magnitude in 3D or segment length in 2D; None means unavailable.
    Coefficients are arbitrary-size Python integers. The reciprocal slot map,
    when unique, maps this occurrence's original slots to the mate's slots.
    """
    occurrence: tuple[int, int]
    native_label: int
    vertex_indices: tuple[int, ...]
    _local_pool: tuple[tuple[float, ...], ...] = field(repr=False)
    adjacent_cell: int | None = None
    anchor_shift: tuple[int, ...] | None = None
    effective_shift: tuple[int, ...] | None = None
    reciprocal: tuple[int, int] | None = None
    slot_map: tuple[int, ...] | None = None
    wall: PhysicalWall | None = None
    measure: float | None = None
    issues: tuple[str, ...] = ()
    search_work: tuple[int, int] = (0, 0)

    @property
    def local_vertices(self):
        """Original owner-local positions; a view of one shared immutable pool."""
        return tuple(self._local_pool[i] for i in self.vertex_indices)


@dataclass(frozen=True, slots=True)
class BoundaryAttribution:
    """One authoritative immutable table, with partial cell and graph views."""
    rows: tuple[ContactBoundary, ...]
    _evidence: NativeEvidence = field(repr=False, compare=False)

    @property
    def dimension(self):
        return len(self._evidence._periodic_axes)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, occurrence):
        for row in self.rows:
            if row.occurrence == occurrence:
                return row
        raise KeyError(occurrence)

    def for_cell(self, cell_id):
        """All original rows for an external ID, including unresolved rows."""
        if cell_id not in self._evidence.external_ids:
            raise KeyError(cell_id)
        return tuple(row for row in self.rows if row.occurrence[0] == cell_id)

    @staticmethod
    def _selection(reference, reciprocal):
        require_string_choice(reference, name='reference',
                              choices=('anchor', 'effective'))
        require_bool(reciprocal, name='reciprocal')

    def keys(self, *, reference, reciprocal=False):
        """Sorted observed graph keys; missing keys are unknown if incomplete."""
        self._selection(reference, reciprocal)
        keys = set()
        for row in self.rows:
            shift = getattr(row, reference+'_shift')
            if row.adjacent_cell is not None and shift is not None and (
                    not reciprocal or row.reciprocal is not None):
                keys.add(canonical_key(row.occurrence[0], row.adjacent_cell, shift))
        return tuple(sorted(keys))

    def incomplete(self, *, reference, reciprocal=False):
        """Rows preventing the requested strict observed coverage."""
        self._selection(reference, reciprocal)
        return tuple(row for row in self.rows if row.wall is None and (
            row.adjacent_cell is None or getattr(row, reference+'_shift') is None
            or (reciprocal and row.reciprocal is None)))

    def is_complete(self, *, reference, reciprocal=False):
        """Whether every observed row has the requested evidence."""
        return not self.incomplete(reference=reference, reciprocal=reciprocal)

    def require_complete(self, *, reference, reciprocal=False):
        """Raise on incomplete observed accounting; return self otherwise."""
        missing = self.incomplete(reference=reference, reciprocal=reciprocal)
        if missing:
            details = '; '.join(f'{r.occurrence}: {", ".join(r.issues)}'
                                for r in missing[:8])
            raise ValueError(f'incomplete {reference} boundary attribution '
                             f'({len(missing)} occurrences): {details}')
        return self
