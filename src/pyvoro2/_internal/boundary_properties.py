"""Local observed geometry and image reporting for boundary-property consumers."""
from fractions import Fraction as F
import math

import numpy as np

from .contact_geometry import area_vector, sub, vector


def unpack_cells(cells, contacts):
    if hasattr(cells, 'require_contacts'):
        contacts = cells.contacts if contacts is None else contacts
        cells = cells.cells
    return cells, contacts


def outward_normal(vertices):
    """Fixed native/reporting order, safely normalized without a size cutoff."""
    if not vertices or not all(math.isfinite(x) for p in vertices for x in p):
        return None
    points = tuple(vector(p) for p in vertices)
    if len(points[0]) == 2:
        if len(points) != 2:
            return None
        edge = sub(points[1], points[0])
        normal = (edge[1], -edge[0])
    else:
        normal = tuple(-x for x in area_vector(points))
    scale = max(map(abs, normal))
    if not scale:
        return None
    scaled = np.array([float(x / scale) for x in normal])
    return scaled / math.hypot(*scaled)


def reported_other(contacts, row):
    if contacts is None or row is None or row.anchor_shift is None:
        return None
    ev = contacts._evidence
    j = ev.external_ids.index(row.adjacent_cell)
    ref = ev.reference
    native = [F(a) + sum(c * F(ref.lattice[k, axis])
                         for k, c in enumerate(row.anchor_shift))
              for axis, a in enumerate(ref.anchors[j])]
    try:
        result = [float(F(o) + sum(x * F(ev.reporting_matrix[k][axis])
                                   for k, x in enumerate(native)))
                  for axis, o in enumerate(ev.reporting_origin)]
    except OverflowError:
        return None
    return np.array(result) if all(map(math.isfinite, result)) else None


def row_normal(contacts, row, raw_vertices):
    if contacts is None or row is None:
        return outward_normal(tuple(map(tuple, raw_vertices)))
    normal = outward_normal(row.local_vertices)
    return None if normal is None else normal @ np.asarray(
        contacts._evidence.reporting_matrix)
