"""Associate mutable raw records with their existing immutable contact table."""
from collections import Counter
from collections.abc import Sequence
from operator import index

import numpy as np

from ..contacts import ContactBoundary
from .cell_output import diagnostic_rows, reported_geometry
from .validation import require_unmasked, unmasked_sequence


def boundary_records(cell, key):
    """Check the collection itself without walking through record metadata."""
    records = cell.get(key)
    if records is None:
        return ()
    return unmasked_sequence(records, name=f'cell.{key}')


def _integer(value):
    if isinstance(value, (bool, np.bool_, np.ndarray)):
        raise TypeError('expected an integer scalar')
    return index(value)


def _identity_annotation(value, *, shift=False):
    """Canonical Python integers, without NumPy comparison/type promotion."""
    if value is None:
        return None
    if shift:
        if not isinstance(value, (Sequence, np.ndarray)):
            raise TypeError('expected an integer sequence')
        return tuple(_integer(v) for v in value)
    return _integer(value)


def unpack_cells(cells, contacts=None, *, domain=None, require_source=False,
                 editing=False, aggregate=False):
    """Select same-operation evidence and enforce the editing boundary."""
    from ..domains import _check_domain as check_spatial_domain
    from ..planar.domains import _check_domain as check_planar_domain
    from ..result import TessellationResult

    # Check before equality can skip identical objects or compare masked arrays.
    check_planar_domain(domain)
    check_spatial_domain(domain)
    require_unmasked(contacts, name='contacts')
    structured = isinstance(cells, TessellationResult)
    has_source = structured
    if structured:
        capture = cells._contact_capture
        if contacts is not None and contacts._capture is not capture:
            raise ValueError('contacts disagree with originating result attribution')
        contacts = contacts if contacts is not None else cells.contacts
        if editing:
            raise ValueError('in-place changes require editable records. Use '
                             'result.to_cells() and pass contacts=result.contacts')
        if not aggregate and not cells.has_boundaries and not cells.empty_mask.all():
            raise ValueError('geometry omitted, compute with return_geometry=True')
        cells = diagnostic_rows(cells._data) if aggregate else cells.to_cells()
    elif hasattr(cells, '_contacts'):
        has_source = cells._contacts is not None
        require_source = True
        if (contacts is not None and cells._contacts is not None
                and contacts._capture is not cells._contacts._capture):
            raise ValueError('contacts disagree with normalized attribution')
        contacts = contacts if contacts is not None else cells._contacts
        cells = cells.cells
    if not isinstance(cells, (Sequence, np.ndarray)):
        cells = tuple(cells)
    if isinstance(cells, np.ma.MaskedArray):
        require_unmasked(cells, name='cells')
    for cell_index, cell in enumerate(cells):
        if not isinstance(cell, dict):
            raise ValueError(f'cells[{cell_index}] must be a dict')
        origin = cell.get('_contact_capture')
        if structured and origin is not capture:
            raise ValueError('raw cell attribution disagrees with originating result')
        if contacts is not None and origin is not contacts._capture:
            raise ValueError('raw cell attribution disagrees with selected contacts')
        if (origin is not None and domain is not None
                and origin.evidence.domain != domain):
            raise ValueError('boundary attribution belongs to a different domain')
    if contacts is not None:
        if domain is not None and contacts._evidence.domain != domain:
            raise ValueError('boundary attribution belongs to a different domain')
        if require_source and not has_source and len(cells) == 0 and contacts.rows:
            raise ValueError(
                'raw cells have no capture association for selected contacts')
    return cells, contacts


class BoundaryAssociation:
    """One consumer call's membership checks and disposable reporting operands.

    Raw cells retain the capture; only terminal projections retain a fixed table.
    Reported pools are reconstructed once per consumed owner with the producer's
    floating operation order. Geometry is checked only when the caller uses it.
    Owner and original-ordinal indexes are reused or built within this call only.
    """

    def __init__(self, contacts=None, domain=None):
        self.contacts = contacts
        self.domain = domain
        self._reported = {}
        self._owners = {}
        self._boundaries = {}

    def resolve(self, cell, boundary, *, geometry=None, site=False):
        origin = cell.get('_contacts')
        capture = cell.get('_contact_capture')
        table = self.contacts if self.contacts is not None else origin
        if '_selected_contacts' in cell:
            raise ValueError('unexpected selected attribution on raw cell')
        if origin is not None and origin._capture is not capture:
            raise ValueError(
                'original projected attribution belongs to a different capture')
        if table is not None and table._capture is not capture:
            raise ValueError('contacts disagree with the raw cell attribution')
        projected = boundary.get('attribution')
        occurrence = boundary.get('occurrence')
        if capture is None:
            if projected is not None or table is not None:
                raise ValueError(
                    'boundary attribution is foreign to its owner or table')
            return None, None
        evidence = capture.evidence
        require_unmasked(occurrence, name='boundary.occurrence')
        require_unmasked(cell.get('id'), name='cell.id')
        try:
            if not isinstance(occurrence, tuple) or len(occurrence) != 2:
                raise ValueError
            owner = _integer(occurrence[0])
            if owner != _integer(cell.get('id')):
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(
                'boundary occurrence is foreign to its captured owner') from None
        occurrence = owner, occurrence[1]
        if table is not None:
            owners = table._owner_index
        else:
            if capture not in self._owners:
                self._owners[capture] = {
                    pid: k for k, pid in enumerate(evidence.external_ids)}
            owners = self._owners[capture]
        i = owners.get(owner)
        if i is None:
            raise ValueError('boundary occurrence is foreign to its captured owner')
        generator = evidence.generators[i]
        ordinal = occurrence[1]
        if type(ordinal) is not int:
            raise ValueError('boundary occurrence is not in the original capture')
        key = capture, owner
        if key not in self._boundaries:
            self._boundaries[key] = {b.ordinal: b for b in generator.boundaries}
        native = self._boundaries[key].get(ordinal)
        if native is None or boundary.get('_contact_boundary') is not native:
            raise ValueError('boundary occurrence is not in the original capture')
        if origin is not None:
            if projected is None:
                if table is not origin:
                    raise ValueError('original projected attribution was removed')
                return table, None  # explicitly detached geometry has no image claim
            if (not isinstance(projected, ContactBoundary)
                    or origin._by_occurrence.get(occurrence) is not projected):
                raise ValueError(
                    'boundary attribution is foreign to its original occurrence')
        elif any(key in boundary for key in (
                'attribution', 'adjacent_cell', 'adjacent_shift')):
            raise ValueError('unexpected projected boundary attribution')
        if self.domain is not None and evidence.domain != self.domain:
            raise ValueError('boundary attribution belongs to a different domain')
        expected = dict(native_label=native.native_label)
        if projected is not None:
            expected.update(adjacent_cell=(projected.native_label if projected.wall
                                           else projected.adjacent_cell),
                            adjacent_shift=projected.anchor_shift)
        for key, value in expected.items():
            require_unmasked(boundary.get(key), name=f'boundary.{key}')
            try:
                raw = _identity_annotation(boundary.get(key),
                                           shift=key == 'adjacent_shift')
                value = _identity_annotation(value, shift=key == 'adjacent_shift')
            except (TypeError, ValueError):
                raise ValueError(f'boundary.{key} must contain integers') from None
            if key not in boundary or raw != value:
                raise ValueError(f'boundary.{key} disagrees with boundary attribution')
        row = (table[occurrence] if table is not None else ContactBoundary(
            occurrence, native.native_label, native.vertices, generator.local_vertices))
        if geometry is not None or site:
            vertices, reported_site = self._reported_geometry(capture, i, owner)
            if geometry is not None:
                slots = row.vertex_indices
                if evidence.reporting_parity < 0:
                    slots = slots[::-1]
                if not np.array_equal(geometry, vertices[list(slots)], equal_nan=True):
                    raise ValueError('boundary geometry disagrees with attribution')
            if site and not np.array_equal(cell.get('site'), reported_site):
                raise ValueError('consumed site geometry disagrees with attribution')
        return table, row

    def _reported_geometry(self, capture, i, owner):
        key = capture, owner
        if key not in self._reported:
            evidence = capture.evidence
            anchor = evidence.reference.anchors[i]
            self._reported[key] = reported_geometry(
                evidence, anchor, evidence.generators[i].local_vertices)
        return self._reported[key]

    def check_vertices(self, cell, vertices):
        """Finite vertex-only normalization consumes the pool, without identities."""
        capture = cell.get('_contact_capture')
        if capture is None:
            return
        if capture not in self._owners:
            self._owners[capture] = {
                pid: k for k, pid in enumerate(capture.evidence.external_ids)}
        owner = _integer(cell['id'])
        i = self._owners[capture].get(owner)
        if i is None:
            raise ValueError('cell is foreign to its captured owner')
        expected, _ = self._reported_geometry(capture, i, owner)
        if np.array_equal(vertices, expected, equal_nan=True):
            return
        # Local vertex numbering is storage, not geometry. Ordered boundary
        # correspondence is checked separately wherever occurrences are consumed.
        if (vertices.shape != expected.shape
                or not np.all(np.isfinite(vertices))
                or not np.all(np.isfinite(expected))
                or Counter(map(tuple, vertices)) != Counter(map(tuple, expected))):
            raise ValueError('cell geometry disagrees with attribution')
