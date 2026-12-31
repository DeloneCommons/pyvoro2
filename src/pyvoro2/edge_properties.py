"""Edge properties using fixed outward order and optional observed attribution."""
from __future__ import annotations

from typing import Any
import numpy as np

from .contacts import BoundaryAttribution
from ._internal.boundary_association import (
    BoundaryAssociation, boundary_records, unpack_cells,
)
from ._internal.boundary_properties import local_measure, reported_other, row_normal
from ._internal.validation import unmasked_view
from .planar.domains import Box, RectangularCell


def annotate_edge_properties(
    cells: list[dict[str, Any]],
    domain: Box | RectangularCell,
    *,
    contacts: BoundaryAttribution | None = None,
) -> None:
    """Annotate editable records with midpoint, tangent, outward normal,
    length and other_site. Unknown image geometry stays None. Tiny positive
    segments remain positive; zero and unavailable measures remain distinct.
    Use ``result.to_cells()`` and ``contacts=result.contacts`` to report
    ``other_site`` from a structured result.
    """
    cells, contacts = unpack_cells(cells, contacts, domain=domain, editing=True)
    association = BoundaryAssociation(contacts, domain)
    # Resolve all original occurrences before updating any caller-owned record.
    pending = []
    for cell in cells:
        raw = unmasked_view(cell.get('vertices', []), name='cell.vertices')
        vertices = np.asarray(raw, dtype=np.float64)
        for edge in boundary_records(cell, 'edges'):
            props = dict(midpoint=None, tangent=None, normal=None, length=None,
                         other_site=None)
            pending.append((edge, props))
            if vertices.ndim != 2 or vertices.shape[1] != 2:
                continue
            indices = unmasked_view(edge.get('vertices', []), name='edge.vertices')
            idx = np.asarray(indices, dtype=np.int64)
            pair = vertices[idx]
            table, row = association.resolve(cell, edge, geometry=pair)
            if idx.shape != (2,):
                continue
            normal = row_normal(table, row, pair, capture=cell.get('_contact_capture'))
            props['length'] = local_measure(table, row, pair)
            props['midpoint'] = (pair[0] / 2 + pair[1] / 2).tolist()
            props['normal'] = None if normal is None else normal.tolist()
            props['tangent'] = None if normal is None else [-normal[1], normal[0]]
            other = reported_other(table, row)
            props['other_site'] = None if other is None else other.tolist()

    for edge, properties in pending:
        edge.update(properties)
