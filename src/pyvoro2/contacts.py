"""Immutable attribution of original observed boundary occurrences.

Graph keys deduplicate identities only. Completeness refers to this native
observation, never to all positive facets of a mathematical source diagram.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType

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
    _by_occurrence: object = field(init=False, repr=False, compare=False)
    _by_cell: object = field(init=False, repr=False, compare=False)
    _owner_index: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        rows = tuple(self.rows)
        by_cell = {i: [] for i in self._evidence.external_ids}
        by_occurrence = {}
        for row in rows:
            if row.occurrence in by_occurrence:
                raise ValueError(f'duplicate boundary occurrence: {row.occurrence}')
            by_occurrence[row.occurrence] = row
            by_cell[row.occurrence[0]].append(row)
        object.__setattr__(self, 'rows', rows)
        object.__setattr__(self, '_by_occurrence', MappingProxyType(by_occurrence))
        object.__setattr__(self, '_by_cell', MappingProxyType(
            {i: tuple(values) for i, values in by_cell.items()}))
        object.__setattr__(self, '_owner_index', MappingProxyType(
            {i: k for k, i in enumerate(self._evidence.external_ids)}))

    def __reduce__(self):
        # Indexes are immutable views of the sole row/evidence state. Rebuild
        # them during copying/serialization instead of duplicating that state.
        return type(self), (self.rows, self._evidence)

    @property
    def dimension(self):
        return len(self._evidence._periodic_axes)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, occurrence):
        return self._by_occurrence[occurrence]

    def for_cell(self, cell_id):
        """All original rows for an external ID, including unresolved rows."""
        return self._by_cell[cell_id]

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
