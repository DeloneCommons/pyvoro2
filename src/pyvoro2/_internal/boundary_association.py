"""Associate mutable raw records with their existing immutable contact table."""
import numpy as np

from ..contacts import ContactBoundary


def unpack_cells(cells, contacts=None):
    structured = hasattr(cells, 'require_contacts')
    if structured:
        if contacts is not None and contacts is not cells.contacts:
            raise ValueError('contacts disagree with originating result attribution')
        contacts, cells = cells.contacts, cells.cells
    if (structured or contacts is not None) and any(
            c.get('_contacts') is not None and c['_contacts'] is not contacts
            for c in cells):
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
        table = self.contacts if self.contacts is not None else origin
        if origin is not None and table is not origin:
            raise ValueError('contacts disagree with the raw cell attribution')
        row = boundary.get('attribution')
        if row is None:
            return table, None  # explicitly unattributed geometry has no image claim
        if (table is None or not isinstance(row, ContactBoundary)
                or table._by_occurrence.get(row.occurrence) is not row
                or row.occurrence[0] != cell.get('id')):
            raise ValueError('boundary attribution is foreign to its owner or table')
        evidence = table._evidence
        if self.domain is not None and evidence.domain != self.domain:
            raise ValueError('boundary attribution belongs to a different domain')
        expected = dict(native_label=row.native_label,
                        adjacent_cell=(row.native_label if row.wall
                                       else row.adjacent_cell),
                        adjacent_shift=row.anchor_shift)
        for key, value in expected.items():
            if key in boundary and not np.array_equal(boundary[key], value):
                raise ValueError(f'boundary.{key} disagrees with boundary attribution')
        if geometry is not None or site:
            key = (id(table), row.occurrence[0])
            if key not in self._reported:
                i = table._owner_index[row.occurrence[0]]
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
