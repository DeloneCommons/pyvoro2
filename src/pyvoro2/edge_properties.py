"""Edge properties using fixed outward order and optional observed attribution."""
from __future__ import annotations

from typing import Any
import numpy as np

from .contacts import BoundaryAttribution
from ._internal.boundary_association import BoundaryAssociation, unpack_cells
from ._internal.boundary_properties import local_measure, reported_other, row_normal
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
    for cell in cells:
        vertices = np.asarray(cell.get('vertices', []), dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 2:
            for edge in cell.get('edges', ()):
                edge.update(midpoint=None, tangent=None, normal=None,
                            length=None, other_site=None)
            continue
        for edge in cell.get('edges', ()):
            idx = np.asarray(edge.get('vertices', []), dtype=np.int64)
            pair = vertices[idx]
            table, row = association.resolve(cell, edge, geometry=pair)
            if idx.shape != (2,):
                edge.update(midpoint=None, tangent=None, normal=None,
                            length=None, other_site=None)
                continue
            length = local_measure(table, row, pair)
            normal = row_normal(table, row, pair, capture=cell.get('_contact_capture'))
            edge['length'] = length
            edge['midpoint'] = (pair[0] / 2 + pair[1] / 2).tolist()
            edge['normal'] = None if normal is None else normal.tolist()
            edge['tangent'] = None if normal is None else [-normal[1], normal[0]]
            other = reported_other(table, row)
            edge['other_site'] = None if other is None else other.tolist()
