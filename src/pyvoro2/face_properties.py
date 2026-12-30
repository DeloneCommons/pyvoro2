"""Face-level geometric properties.

This module adds optional post-processing utilities for Voronoi cells returned
by :func:`pyvoro2.compute`.

The core computation in Voro++ is fast and focuses on topology/geometry of the
cells. Many downstream geometry workflows benefit from extra per-face descriptors
(face centroid, oriented normals, and a few boundary heuristics). These can be
expensive, so they are provided as an explicit, opt-in post-processing step.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .contacts import BoundaryAttribution
from .domains import Box, OrthorhombicCell, PeriodicCell
from ._internal.boundary_association import (
    BoundaryAssociation, boundary_records, unpack_cells,
)
from ._internal.boundary_properties import local_measure, reported_other, row_normal
from ._internal.validation import require_unmasked, unmasked_view
from .diagnostics import TessellationDiagnostics


def _poly_centroid_area_normal(
    v: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Return (centroid, area, unit_normal) for a planar polygon.

    The polygon is assumed to be convex and vertices are assumed to be ordered
    around the face (either CW or CCW). If the polygon is degenerate, returns
    None.
    """
    if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 3:
        return None

    v0 = v[0]
    area_sum = 0.0
    centroid_sum = np.zeros(3, dtype=np.float64)
    normal_sum = np.zeros(3, dtype=np.float64)

    for i in range(1, v.shape[0] - 1):
        a = v[i] - v0
        b = v[i + 1] - v0
        cr = np.cross(a, b)
        nn = float(np.linalg.norm(cr))
        if nn == 0.0:
            continue
        tri_area = 0.5 * nn
        tri_centroid = (v0 + v[i] + v[i + 1]) / 3.0
        area_sum += tri_area
        centroid_sum += tri_area * tri_centroid
        normal_sum += cr

    if area_sum == 0.0:
        return None

    centroid = centroid_sum / area_sum
    nrm = float(np.linalg.norm(normal_sum))
    if nrm == 0.0:
        return None
    unit = normal_sum / nrm
    area = 0.5 * nrm
    return centroid, float(area), unit


def _point_in_convex_polygon_2d(poly: np.ndarray, p: np.ndarray, eps: float) -> bool:
    """Return True if point p is inside/on boundary of convex polygon poly.

    Args:
        poly: (m,2) vertices in cyclic order.
        p: (2,) point.
        eps: tolerance.
    """
    m = int(poly.shape[0])
    if m < 3:
        return False
    pos = False
    neg = False
    for i in range(m):
        j = (i + 1) % m
        e = poly[j] - poly[i]
        w = p - poly[i]
        cross = float(e[0] * w[1] - e[1] * w[0])
        if cross > eps:
            pos = True
        elif cross < -eps:
            neg = True
        if pos and neg:
            return False
    return True


def _dist_point_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance from point p to segment [a,b]."""
    ab = b - a
    den = float(np.dot(ab, ab))
    if den == 0.0:
        return float(np.linalg.norm(p - a))
    t = float(np.dot(p - a, ab) / den)
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def annotate_face_properties(
    cells: list[dict[str, Any]],
    domain: Box | OrthorhombicCell | PeriodicCell,
    *,
    contacts: BoundaryAttribution | None = None,
    diagnostics: TessellationDiagnostics | None = None,
    tol: float = 1e-10,
) -> None:
    """Annotate faces with additional geometric properties.

    This function mutates the provided cell dictionaries in-place.

    Added face fields (when computable):
      - centroid: [x,y,z]
      - normal: [nx,ny,nz] unit vector in fixed outward boundary orientation
      - area: float
      - other_site: [x,y,z] (neighbor site position, including periodic shift)
      - intersection: [x,y,z] intersection of (site->other_site) line with face plane
      - intersection_inside: bool
      - intersection_centroid_dist: float
      - intersection_edge_min_dist: float

    Policy note:
        We preserve as much information as possible. `other_site` is only set
        to None when it cannot be determined (missing neighbor id/shift). Global
        diagnostics (gap/overlap) are kept external via `diagnostics`.

    Args:
        cells: Editable records from ``output="cells"`` or ``result.to_cells()``.
        contacts: Pass ``result.contacts`` to join an export to its contact table.
        domain: Domain used for computation.
        diagnostics: Optional diagnostics object (not required). If provided,
            and `diagnostics` marked faces with local flags (e.g. orphan), those
            flags are preserved but do not suppress property computation.
        tol: Numerical tolerance.
    """
    _ = diagnostics  # reserved for future policy hooks

    cells, contacts = unpack_cells(cells, contacts, domain=domain, editing=True)
    association = BoundaryAssociation(contacts, domain)
    tol = unmasked_view(tol, name='tol')
    eps2d = float(max(tol, 1e-12))
    site_by_id = {}
    for c in cells:
        require_unmasked(c.get('id'), name='cell.id')
        if 'site' in c:
            raw = unmasked_view(c['site'], name='cell.site')
            site_by_id[int(c['id'])] = np.asarray(raw, dtype=float)

    # Keep descriptors private until every consumed field and contact agrees.
    pending = []
    for c in cells:
        cid = int(c.get('id', -1))
        site = site_by_id.get(cid)
        if site is None or c.get('faces') is None:
            continue
        raw = unmasked_view(c.get('vertices', []), name='cell.vertices')
        verts = np.asarray(raw, dtype=np.float64)
        if verts.size == 0:
            continue

        for face in boundary_records(c, 'faces'):
            indices = unmasked_view(face.get('vertices', []), name='face.vertices')
            idx = np.asarray(indices, dtype=np.int64)
            vv = verts[idx]
            table, row = association.resolve(c, face, geometry=vv)
            f = {}
            pending.append((face, f))
            if idx.size < 3:
                # Reset prior descriptors when edited unattributed geometry
                # becomes degenerate; no historical image claim can survive.
                f.update(centroid=None, normal=None, area=0.0, other_site=None,
                         intersection=None, intersection_inside=None,
                         intersection_centroid_dist=None,
                         intersection_edge_min_dist=None)
                continue

            props = _poly_centroid_area_normal(vv)
            if props is None:
                f['centroid'] = None
                normal = row_normal(table, row, vv, capture=c.get('_contact_capture'))
                f['normal'] = None if normal is None else normal.tolist()
                f['area'] = local_measure(table, row, vv)
                # still try other_site
                other = reported_other(table, row)
                f['other_site'] = other.tolist() if other is not None else None
                f['intersection'] = None
                f['intersection_inside'] = None
                f['intersection_centroid_dist'] = None
                f['intersection_edge_min_dist'] = None
                continue

            centroid, area, n = props
            n = row_normal(table, row, vv, capture=c.get('_contact_capture'))
            area = local_measure(table, row, vv)

            f['centroid'] = centroid.tolist()
            f['area'] = area
            f['normal'] = None if n is None else n.tolist()

            other = reported_other(table, row)
            f['other_site'] = other.tolist() if other is not None else None

            # Intersection-based descriptors (only if other_site is known)
            if other is None or n is None:
                f['intersection'] = None
                f['intersection_inside'] = None
                f['intersection_centroid_dist'] = None
                f['intersection_edge_min_dist'] = None
                continue

            association.resolve(c, face, site=True)
            d = other - site
            denom = float(np.dot(n, d))
            if abs(denom) < float(tol):
                f['intersection'] = None
                f['intersection_inside'] = None
                f['intersection_centroid_dist'] = None
                f['intersection_edge_min_dist'] = None
                continue

            # Plane point from any vertex (vv[0])
            t = float(np.dot(n, (vv[0] - site)) / denom)
            x = site + t * d

            # Project to 2D basis to test inside.
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(n[0])) > 0.9:
                ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            u = np.cross(n, ref)
            un = float(np.linalg.norm(u))
            if un == 0.0:
                f['intersection'] = x.tolist()
                f['intersection_inside'] = None
                f['intersection_centroid_dist'] = float(np.linalg.norm(x - centroid))
                f['intersection_edge_min_dist'] = None
                continue
            u = u / un
            v = np.cross(n, u)

            poly2 = np.stack([vv @ u, vv @ v], axis=1)
            p2 = np.array([float(np.dot(x, u)), float(np.dot(x, v))], dtype=np.float64)
            inside = _point_in_convex_polygon_2d(poly2, p2, eps2d)

            # Edge distances
            dmin = float('inf')
            for i in range(vv.shape[0]):
                j = (i + 1) % vv.shape[0]
                dmin = min(dmin, _dist_point_to_segment(x, vv[i], vv[j]))
            if not np.isfinite(dmin):
                dmin = None

            f['intersection'] = x.tolist()
            f['intersection_inside'] = bool(inside)
            f['intersection_centroid_dist'] = float(np.linalg.norm(x - centroid))
            f['intersection_edge_min_dist'] = float(dmin) if dmin is not None else None

    for face, properties in pending:
        face.update(properties)
