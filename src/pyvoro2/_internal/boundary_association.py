"""Associate mutable raw records with their existing immutable contact table."""
from operator import index

import numpy as np

from ..contacts import ContactBoundary


def unpack_cells(cells, contacts=None):
    if hasattr(cells, 'require_contacts'):
        capture = cells._contact_capture
        if contacts is not None and contacts._capture is not capture:
            raise ValueError('contacts disagree with originating result attribution')
        contacts = contacts if contacts is not None else cells.contacts
        cells = cells.cells
    if contacts is not None and any(
            c.get('_contact_capture') is not contacts._capture
            for c in cells if c.get('faces') or c.get('edges')):
        raise ValueError('raw cell attribution disagrees with selected contacts')
    return cells, contacts


class BoundaryAssociation:
    """One consumer call's membership checks and disposable reporting operands.

    Raw cells retain only a reference to the same table, not a second snapshot.
    Reported pools are reconstructed once per consumed owner with the producer's
    floating operation order. Geometry is checked only when the caller uses it.
    """

    def __init__(self, contacts=None, domain=None):
        self.contacts = contacts
        self.domain = domain
        self._reported = {}

    def resolve(self, cell, boundary, *, geometry=None, site=False):
        origin = cell.get('_contacts')
        capture = cell.get('_contact_capture')
        table = self.contacts if self.contacts is not None else cell.get(
            '_selected_contacts', origin)
        if table is not None and table._capture is not capture:
            raise ValueError('contacts disagree with the raw cell attribution')
        projected = boundary.get('attribution')
        occurrence = boundary.get('_contact_occurrence')
        if capture is None:
            if projected is not None or table is not None:
                raise ValueError(
                    'boundary attribution is foreign to its owner or table')
            return None, None
        evidence = capture.evidence
        if (not isinstance(occurrence, tuple) or len(occurrence) != 2
                or occurrence[0] != cell.get('id')
                or occurrence[0] not in evidence.external_ids):
            raise ValueError('boundary occurrence is foreign to its captured owner')
        i = evidence.external_ids.index(occurrence[0])
        generator = evidence.generators[i]
        ordinal = occurrence[1]
        native = next((b for b in generator.boundaries if b.ordinal == ordinal), None)
        if type(ordinal) is not int or native is None:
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
        elif projected is not None:
            raise ValueError('unexpected projected boundary attribution')
        if self.domain is not None and evidence.domain != self.domain:
            raise ValueError('boundary attribution belongs to a different domain')
        expected = dict(native_label=native.native_label,
                        adjacent_cell=((projected.native_label if projected.wall else
                                        projected.adjacent_cell)
                                       if projected else None),
                        adjacent_shift=projected.anchor_shift if projected else None)
        for key, value in expected.items():
            raw = boundary.get(key)
            if raw is not None:
                values = raw if key == 'adjacent_shift' else (raw,)
                try:
                    if any(isinstance(v, (bool, np.bool_, np.ndarray)) or index(v) != v
                           for v in values):
                        raise ValueError
                except (TypeError, ValueError):
                    raise ValueError(f'boundary.{key} must contain integers') from None
            if key not in boundary or not np.array_equal(boundary[key], value):
                raise ValueError(f'boundary.{key} disagrees with boundary attribution')
        row = (table[occurrence] if table is not None else ContactBoundary(
            occurrence, native.native_label, native.vertices, generator.local_vertices))
        if geometry is not None or site:
            key = (id(capture), row.occurrence[0])
            if key not in self._reported:
                anchor = evidence.reference.anchors[i]
                vertices = np.asarray(evidence.generators[i].local_vertices) + anchor
                reported_site = anchor
                if not hasattr(evidence.domain, 'bounds'):
                    matrix = np.asarray(evidence.reporting_matrix)
                    origin = np.asarray(evidence.reporting_origin)
                    vertices = (matrix.T @ vertices.T).T + origin[None, :]
                    reported_site = (matrix.T @ anchor.reshape(-1, 1)).T[0] + origin
                self._reported[key] = vertices, reported_site
            vertices, reported_site = self._reported[key]
            if geometry is not None:
                slots = row.vertex_indices
                if evidence.reporting_parity < 0:
                    slots = slots[::-1]
                if not np.array_equal(geometry, vertices[list(slots)], equal_nan=True):
                    raise ValueError('boundary geometry disagrees with attribution')
            if site and not np.array_equal(cell.get('site'), reported_site):
                raise ValueError('consumed site geometry disagrees with attribution')
        return table, row


def _select_contacts(cells, contacts):
    """Keep the chosen derivative on normalized output, not on earlier copies."""
    if contacts is not None:
        for cell in cells:
            if cell.get('_contact_capture') is contacts._capture:
                cell['_selected_contacts'] = contacts
