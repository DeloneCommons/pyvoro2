"""Immutable attribution of original observed boundary occurrences.

Graph keys deduplicate identities only. Completeness refers to this native
observation, never to all positive facets of a mathematical source diagram.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from ._internal.native_evidence import ContactCapture
from ._internal.validation import require_bool, require_string_choice, require_unmasked


def _requested_products(product=None, measures=False, *, retain=False):
    """Validate the small public request vocabulary and form its product union."""
    if product is not None:
        product = require_string_choice(
            product, name='contacts' if retain else 'product',
            choices=(('retain',) if retain else ()) + ('identity', 'reciprocal'))
    require_bool(measures, name='boundary_measures' if retain else 'measures')
    products = set()
    if product in ('identity', 'reciprocal'):
        products.add('identity')
    if product == 'reciprocal':
        products.add('reciprocal')
    if measures:
        products.add('measures')
    if not retain and not products:
        raise ValueError('derive_contacts requires a product or measures=True')
    return frozenset(products)


def _derive_capture(capture, products, previous=None):
    from ._internal.boundary_attribution import attribute
    return attribute(capture.evidence, capture.contact_tol, products=products,
                     _capture=capture, _previous=previous)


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
    vector-area magnitude in 3D or segment length in 2D; None means unrequested
    unless the table's products include measures, when it means unavailable.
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
    def local_vertices(self) -> tuple[tuple[float, ...], ...]:
        """Original owner-local positions; a view of one shared immutable pool."""
        return tuple(self._local_pool[i] for i in self.vertex_indices)


@dataclass(frozen=True, slots=True)
class BoundaryAttribution:
    """One authoritative immutable table, with partial cell and graph views."""
    rows: tuple[ContactBoundary, ...]
    _capture: ContactCapture = field(repr=False, compare=False)
    products: frozenset[str]
    _by_occurrence: Mapping[tuple[int, int], ContactBoundary] = field(
        init=False, repr=False, compare=False)
    _by_cell: Mapping[int, tuple[ContactBoundary, ...]] = field(
        init=False, repr=False, compare=False)
    _owner_index: Mapping[int, int] = field(
        init=False, repr=False, compare=False)

    def __post_init__(self):
        products = frozenset(self.products)
        if (not products or products - {'identity', 'reciprocal', 'measures'}
                or ('reciprocal' in products and 'identity' not in products)):
            raise ValueError('invalid contact products')
        object.__setattr__(self, 'products', products)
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
        return type(self), (self.rows, self._capture, self.products)

    @property
    def _evidence(self):
        return self._capture.evidence

    def derive_contacts(
        self, product: Literal['identity', 'reciprocal'] | None = None, *,
        measures: bool = False,
    ) -> BoundaryAttribution:
        """Add products on the original capture/policy without changing this table.

        No native computation or raw-record mutation occurs. Already materialized
        requests return self; stronger failures retain established identities.
        """
        products = self.products | _requested_products(product, measures)
        if products == self.products:
            return self
        return _derive_capture(self._capture, products, self)

    @property
    def dimension(self) -> int:
        return len(self._evidence._periodic_axes)

    def __iter__(self) -> Iterator[ContactBoundary]:
        return iter(self.rows)

    def __getitem__(self, occurrence: tuple[int, int]) -> ContactBoundary:
        if not (type(occurrence) is tuple and len(occurrence) == 2
                and type(occurrence[0]) is int and type(occurrence[1]) is int):
            require_unmasked(occurrence, name='occurrence')
        return self._by_occurrence[occurrence]

    def for_cell(self, cell_id: int) -> tuple[ContactBoundary, ...]:
        """All original rows for an external ID, including unresolved rows."""
        require_unmasked(cell_id, name='cell_id')
        return self._by_cell[cell_id]

    @staticmethod
    def _selection(reference, reciprocal, slots=False):
        require_string_choice(reference, name='reference',
                              choices=('anchor', 'effective'))
        require_bool(reciprocal, name='reciprocal')
        require_bool(slots, name='slots')

    def _require_product(self, reciprocal=False):
        product = 'reciprocal' if reciprocal else 'identity'
        if product not in self.products:
            raise ValueError(f'contact product {product!r} was not requested')

    def keys(
        self, *, reference: Literal['anchor', 'effective'], reciprocal: bool = False,
    ) -> tuple[tuple[int, int, tuple[int, ...]], ...]:
        """Sorted observed graph keys; missing keys are unknown if incomplete."""
        self._selection(reference, reciprocal)
        self._require_product(reciprocal)
        keys = set()
        for row in self.rows:
            shift = getattr(row, reference+'_shift')
            if row.adjacent_cell is not None and shift is not None and (
                    not reciprocal or row.reciprocal is not None):
                keys.add(canonical_key(row.occurrence[0], row.adjacent_cell, shift))
        return tuple(sorted(keys))

    def incomplete(
        self, *, reference: Literal['anchor', 'effective'],
        reciprocal: bool = False, slots: bool = False,
    ) -> tuple[ContactBoundary, ...]:
        """Rows preventing the requested strict observed coverage."""
        self._selection(reference, reciprocal, slots)
        self._require_product(reciprocal or slots)
        return tuple(row for row in self.rows if row.wall is None and (
            row.adjacent_cell is None or getattr(row, reference+'_shift') is None
            or ((reciprocal or slots) and row.reciprocal is None)
            or (slots and row.slot_map is None)))

    def is_complete(
        self, *, reference: Literal['anchor', 'effective'],
        reciprocal: bool = False, slots: bool = False,
    ) -> bool:
        """Whether every observed row has the requested evidence."""
        self._selection(reference, reciprocal, slots)
        required = 'reciprocal' if reciprocal or slots else 'identity'
        return required in self.products and not self.incomplete(
            reference=reference, reciprocal=reciprocal, slots=slots)

    def require_complete(
        self, *, reference: Literal['anchor', 'effective'],
        reciprocal: bool = False, slots: bool = False,
    ) -> BoundaryAttribution:
        """Raise on incomplete observed accounting; return self otherwise."""
        missing = self.incomplete(reference=reference, reciprocal=reciprocal,
                                  slots=slots)
        if missing:
            details = '; '.join(f'{r.occurrence}: {", ".join(r.issues)}'
                                for r in missing[:8])
            raise ValueError(f'incomplete {reference} boundary attribution '
                             f'({len(missing)} occurrences): {details}')
        return self
