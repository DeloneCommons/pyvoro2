"""Shared helpers for raw cell-dictionary post-processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from .native_evidence import LocalData, NativeEvidence
from .validation import require_bool


@dataclass(frozen=True, slots=True)
class _DefaultFlag:
    """Distinguish omitted options from explicit values, including defaults."""

    value: bool

    def __bool__(self) -> bool:
        return self.value

    def __repr__(self) -> str:
        return repr(self.value)


# Default representations remain ordinary Boolean literals in the signature.
DEFAULT_TRUE = cast(bool, _DefaultFlag(True))
DEFAULT_FALSE = cast(bool, _DefaultFlag(False))


def geometry_options(
    output: str, *, return_geometry: bool, include_empty: bool,
    return_vertices: bool, return_adjacency: bool,
    return_sides: bool, side_name: str,
) -> tuple[bool, tuple[bool, bool, bool]]:
    """Validate route-specific flags before preparation or any native call."""
    flags = (
        ('include_empty', include_empty, DEFAULT_FALSE),
        ('return_vertices', return_vertices, DEFAULT_TRUE),
        ('return_adjacency', return_adjacency, DEFAULT_TRUE),
        (side_name, return_sides, DEFAULT_TRUE),
    )
    if output == 'result':
        for name, value, default in flags:
            if value is not default:
                raise ValueError(
                    f'{name} requires output="cells". Structured results include '
                    'all sites. Use return_geometry=False to omit local geometry.')
        selected = (True if return_geometry is DEFAULT_TRUE
                    else require_bool(return_geometry, name='return_geometry'))
        return True, (selected, selected, selected)
    if return_geometry is not DEFAULT_TRUE:
        raise ValueError(
            'return_geometry requires output="result". For output="cells" use '
            f'return_vertices, return_adjacency and {side_name}.')
    empty, vertices, adjacency, sides = (
        default is DEFAULT_TRUE if value is default else require_bool(value, name=name)
        for name, value, default in flags)
    return empty, (vertices, adjacency, sides)


def remap_ids_inplace(
    cells: list[dict[str, Any]],
    ids_user: np.ndarray,
    *,
    boundary_key: str,
) -> None:
    """Remap internal IDs (``0..n-1``) to user IDs in-place.

    Args:
        cells: Raw cell dictionaries returned by the C++ layer.
        ids_user: User-supplied IDs aligned with internal indices.
        boundary_key: Name of the neighbor-bearing boundary list, e.g.
            ``"faces"`` in 3D or ``"edges"`` in 2D.
    """

    for cell in cells:
        pid = int(cell.get('id', -1))
        if 0 <= pid < ids_user.size:
            cell['id'] = int(ids_user[pid])

        boundaries = cell.get(boundary_key)
        if boundaries is None:
            continue

        for item in boundaries:
            adj = int(item.get('adjacent_cell', -999999))
            if 0 <= adj < ids_user.size:
                item['adjacent_cell'] = int(ids_user[adj])


def add_empty_cells_inplace(
    cells: list[dict[str, Any]],
    *,
    n: int,
    sites: np.ndarray,
    opts: tuple[bool, bool, bool],
    measure_key: str,
    boundary_key: str,
) -> None:
    """Insert explicit empty-cell records for missing particle IDs.

    In power (Laguerre) diagrams, some sites may have empty cells and the core
    backend can omit them from iteration. This helper restores a full
    length-``n`` output (IDs ``0..n-1``), marking missing entries as empty.

    Args:
        cells: List of per-cell dictionaries returned by the C++ layer.
        n: Total number of input sites.
        sites: Site positions aligned with internal IDs (shape ``(n, d)``).
        opts: ``(return_vertices, return_adjacency, return_boundaries)``.
        measure_key: Cell measure key, e.g. ``"volume"`` or ``"area"``.
        boundary_key: Boundary list key, e.g. ``"faces"`` or ``"edges"``.
    """

    if n <= 0:
        return

    present = {int(cell.get('id', -1)) for cell in cells}
    missing = [i for i in range(n) if i not in present]
    if not missing:
        return

    ret_vertices, ret_adjacency, ret_boundaries = opts
    d = int(np.asarray(sites).shape[1])
    for i in missing:
        rec: dict[str, Any] = {
            'id': int(i),
            'empty': True,
            measure_key: 0.0,
            'site': np.asarray(sites[i], dtype=np.float64).reshape(d).tolist(),
        }
        if ret_vertices:
            rec['vertices'] = []
        if ret_adjacency:
            rec['adjacency'] = []
        if ret_boundaries:
            rec[boundary_key] = []
        cells.append(rec)

    cells.sort(key=lambda cell: int(cell.get('id', 0)))


def reported_geometry(
    source: LocalData | NativeEvidence, anchor: np.ndarray,
    offsets: tuple[tuple[float, ...], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Use exactly the raw reporting order for export and later stale checks."""
    vertices = np.asarray(offsets).reshape(-1, len(anchor)) + anchor
    if hasattr(source.domain, 'bounds'):
        return vertices, anchor
    matrix = np.asarray(source.reporting_matrix)
    origin = np.asarray(source.reporting_origin)
    vertices = (matrix.T @ vertices.T).T + origin[None, :]
    site = (matrix.T @ anchor.reshape(-1, 1)).T[0] + origin
    return vertices, site


def diagnostic_rows(data: LocalData) -> list[dict[str, Any]]:
    """Feed all inserted measures to diagnostics without exporting geometry."""
    name = 'area' if len(data.periodic_axes) == 2 else 'volume'
    return [
        {'id': pid, name: float(measure), 'empty': not g.computed,
         '_contact_capture': data.capture}
        for pid, measure, g in zip(
            data.external_ids, data.measures.view(), data.generators)
    ]


def bind_contacts(cells, capture):
    """Bind original occurrences once, before exposing mutable raw geometry."""
    evidence = capture.evidence
    kind = 'edges' if len(evidence._periodic_axes) == 2 else 'faces'
    by_id = dict(zip(evidence.external_ids, evidence.generators))
    for cell in cells:
        cell['_contact_capture'] = capture
        cell.pop('_selected_contacts', None)
        cell.pop('_contacts', None)
        for ordinal, boundary in enumerate(cell.get(kind, ())):
            occurrence = cell['id'], ordinal
            native = by_id[cell['id']].boundaries[ordinal]
            boundary['occurrence'] = occurrence
            boundary['_contact_boundary'] = native
            boundary['native_label'] = native.native_label
            for key in ('adjacent_cell', 'adjacent_shift', 'attribution'):
                boundary.pop(key, None)


def export_cells(
    data: LocalData, *, normalize_vertices: bool = False, normalize_edges: bool = False,
) -> list[dict[str, Any]]:
    """Detach records, exposing only selected or normalization-required fields."""
    include_vertices = data.geometry or normalize_vertices
    include_sides = data.geometry or normalize_edges
    measure, sides = (('area', 'edges') if len(data.periodic_axes) == 2
                      else ('volume', 'faces'))
    anchors = data.anchors.view()
    measures = data.measures.view()
    cells = []
    step = data.reporting_parity
    for i, g in enumerate(data.generators):
        vertices, site = reported_geometry(
            data, anchors[i], g.local_vertices if include_vertices else ())
        cell: dict[str, Any] = {
            'id': data.external_ids[i], measure: float(measures[i]),
            'site': site.tolist(),
        }
        if not g.computed:
            cell['empty'] = True
        if include_vertices:
            cell['vertices'] = vertices.tolist()
        if data.geometry:
            cell['adjacency'] = [list(row[::step]) for row in g.adjacency]
        if include_sides:
            boundaries = []
            for b in g.boundaries:
                label = b.native_label
                if 0 <= label < len(data.external_ids):
                    label = data.external_ids[label]
                boundaries.append(dict(adjacent_cell=label,
                                       vertices=list(b.vertices[::step])))
            cell[sides] = boundaries
        cells.append(cell)
    if data.capture is not None:
        bind_contacts(cells, data.capture)
    return cells
