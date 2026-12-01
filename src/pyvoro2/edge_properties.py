"""Edge properties using fixed outward order and optional observed attribution."""
from __future__ import annotations

from typing import Any
import numpy as np

from ._internal.boundary_association import BoundaryAssociation, unpack_cells
from ._internal.boundary_properties import reported_other, row_normal
from ._internal.contact_geometry import observed_measure
from .planar.domains import Box, RectangularCell


def annotate_edge_properties(
    cells: list[dict[str, Any]],
    domain: Box | RectangularCell,
    *,
    contacts=None,
) -> None:
    """Annotate raw cells or a result with midpoint, tangent, outward normal,
    length and other_site. Unknown image geometry stays None. Tiny positive
    segments remain positive; zero and unavailable measures remain distinct.
    Supply a structured result (or contacts explicitly) to report other_site.
    """
    cells, contacts = unpack_cells(cells, contacts)
    association = BoundaryAssociation(contacts, domain)
    for cell in cells:
        vertices = np.asarray(cell.get('vertices', []), dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 2:
            continue
        for edge in cell.get('edges', ()):
            idx = np.asarray(edge.get('vertices', []), dtype=np.int64)
            pair = vertices[idx]
            table, row = association.resolve(cell, edge, geometry=pair)
            if idx.shape != (2,):
                edge.update(midpoint=None, tangent=None, normal=None,
                            length=None, other_site=None)
                continue
            length = row.measure if row is not None else observed_measure(
                tuple(map(tuple, pair)))
            normal = row_normal(table, row, pair)
            edge['length'] = length
            edge['midpoint'] = (pair[0] / 2 + pair[1] / 2).tolist()
            edge['normal'] = None if normal is None else normal.tolist()
            edge['tangent'] = None if normal is None else [-normal[1], normal[0]]
            other = reported_other(table, row)
            edge['other_site'] = None if other is None else other.tolist()
