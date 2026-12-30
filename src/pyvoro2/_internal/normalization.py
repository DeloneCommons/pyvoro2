"""Strict input preparation for spatial and planar normalization."""

from __future__ import annotations

from typing import Any, Sequence
from fractions import Fraction as F

import numpy as np

from .validation import (
    INT64_MAX,
    INT64_MIN,
    _as_original_array,
    _finite_float64_array,
    require_index,
    require_index_array,
    require_nonnegative_index,
    require_unmasked,
)


def unpack_normalization_cells(source, contacts, *, domain, copy_cells):
    """Keep diagnosed findings on fresh copies independently of table selection."""
    from ..result import TessellationResult
    from .boundary_association import unpack_cells
    from .tessellation_diagnostics import mark_contact_findings

    cells, selected = unpack_cells(
        source, contacts, domain=domain, require_source=True, editing=not copy_cells)
    if (isinstance(source, TessellationResult) and source.periodic_dimension
            and source.has_tessellation_diagnostics):
        mark_contact_findings(cells, source.require_contacts(), source.boundary_kind)
    return cells, selected


def coerce_normalization_vertices(
    values: Any,
    *,
    name: str,
    dim: int,
) -> np.ndarray:
    """Return finite real vertex coordinates with shape ``(m, dim)``."""

    raw = _as_original_array(values, name=name)
    if raw.shape == (0,):
        raw = raw.reshape((0, dim))
    if raw.ndim != 2 or raw.shape[1] != dim:
        raise ValueError(f'{name} must have shape (m, {dim})')
    return _finite_float64_array(raw, name=name)


def quantize_coordinates(
    coordinates: np.ndarray,
    *,
    tol: float,
    name: str,
) -> tuple[tuple[int, ...], ...]:
    """Return warning-free signed-int64 keys for finite coordinates.

    The division and rounding remain in float64 to preserve existing valid
    normalization values. Conversion happens only after every rounded quotient
    is known to be finite and within the signed-int64 destination range.
    """

    with np.errstate(all='ignore'):
        quotient = coordinates / tol
        rounded = np.rint(quotient)
    if not np.all(np.isfinite(quotient)) or not np.all(np.isfinite(rounded)):
        raise ValueError(
            f'{name} divided by tol must produce finite quantization values '
            'representable as signed int64'
        )

    keys: list[tuple[int, ...]] = []
    for row in rounded:
        key = tuple(int(value) for value in row)
        if any(value < INT64_MIN or value > INT64_MAX for value in key):
            raise ValueError(
                f'{name} divided by tol must produce finite quantization '
                'values representable as signed int64'
            )
        keys.append(key)
    return tuple(keys)


def require_cell_id(value: object, *, name: str) -> int:
    """Return a non-negative external cell ID in the public result range."""

    return require_nonnegative_index(value, name=name, maximum=INT64_MAX)


def require_adjacent_cell_id(value: object, *, name: str) -> int:
    """Return a signed-int64 adjacent cell or wall ID."""

    return require_index(
        value,
        name=name,
        minimum=INT64_MIN,
        maximum=INT64_MAX,
    )


def require_local_vertex_indices(
    values: Sequence[object] | np.ndarray,
    *,
    name: str,
    n_vertices: int,
    length: int | None = None,
) -> tuple[int, ...]:
    """Return exact local vertex indices proven safe for indexing."""

    raw = _as_original_array(values, name=name)
    if raw.ndim != 1 or (length is not None and raw.shape != (length,)):
        if length is None:
            raise ValueError(
                f'{name} must be a 1D sequence of exact integer indices'
            )
        raise ValueError(
            f'{name} must have shape ({length},) and contain exact integer '
            'indices'
        )
    result = require_index_array(
        raw,
        name=name,
        shape=raw.shape,
        minimum=0,
        maximum=INT64_MAX,
    )
    indices = tuple(int(value) for value in result)
    if any(value >= n_vertices for value in indices):
        raise ValueError(
            f'{name} must contain local vertex indices in [0, {n_vertices})'
        )
    return indices


def require_global_vertex_ids(
    values: Sequence[object] | np.ndarray,
    *,
    name: str,
    n_vertices: int,
    n_global_vertices: int,
) -> tuple[int, ...]:
    """Return exact global IDs aligned with a cell's local vertices."""

    raw = _as_original_array(values, name=name)
    if raw.shape != (n_vertices,):
        raise ValueError(f'{name} must have shape ({n_vertices},)')
    result = require_index_array(
        raw,
        name=name,
        shape=raw.shape,
        minimum=0,
        maximum=INT64_MAX,
    )
    ids = tuple(int(value) for value in result)
    if any(value >= n_global_vertices for value in ids):
        raise ValueError(
            f'{name} must contain global vertex IDs in '
            f'[0, {n_global_vertices})'
        )
    return ids


def require_shift(
    values: Sequence[object] | np.ndarray,
    *,
    name: str,
    dim: int,
) -> tuple[int, ...]:
    """Return one exact signed-int64 lattice shift."""

    result = require_index_array(
        values,
        name=name,
        shape=(dim,),
        minimum=INT64_MIN,
        maximum=INT64_MAX,
    )
    return tuple(int(value) for value in result)


def require_shift_rows(
    values: Sequence[Sequence[object]] | np.ndarray,
    *,
    name: str,
    rows: int,
    dim: int,
) -> tuple[tuple[int, ...], ...]:
    """Return exact signed-int64 lattice shifts aligned with local vertices."""

    raw = _as_original_array(values, name=name)
    if rows == 0 and raw.shape == (0,):
        raw = raw.reshape((0, dim))
    result = require_index_array(
        raw,
        name=name,
        shape=(rows, dim),
        minimum=INT64_MIN,
        maximum=INT64_MAX,
    )
    return tuple(tuple(int(value) for value in row) for row in result)


def checked_shift_difference(
    value: Sequence[int],
    anchor: Sequence[int],
    *,
    name: str,
) -> tuple[int, ...]:
    """Subtract validated shifts and require a signed-int64 result."""

    result = tuple(int(left) - int(right) for left, right in zip(value, anchor))
    if any(component < INT64_MIN or component > INT64_MAX for component in result):
        raise ValueError(
            f'{name} difference must be representable as signed int64'
        )
    return result


def validate_pairwise_shift_differences(
    shifts: Sequence[Sequence[int]],
    *,
    name: str,
) -> None:
    """Require every relative shift used by canonicalization to fit int64."""

    for anchor in shifts:
        for value in shifts:
            checked_shift_difference(value, anchor, name=name)


def checked_add_shift_arrays(
    left: np.ndarray,
    right: np.ndarray,
    *,
    name: str,
) -> np.ndarray:
    """Add signed-int64 shift arrays without allowing integer wraparound."""

    if left.shape != right.shape:
        raise ValueError(f'{name} shift arrays must have matching shapes')
    values = np.asarray(left, dtype=object) + np.asarray(right, dtype=object)
    if any(
        value < INT64_MIN or value > INT64_MAX
        for value in values.flat
    ):
        raise ValueError(f'{name} must be representable as signed int64')
    return np.asarray(values, dtype=np.int64)


def quantized_key_matches(
    first: np.ndarray,
    second: np.ndarray,
    *,
    tol: float,
) -> bool:
    """Return whether equal quantization keys remain coordinate-consistent."""

    with np.errstate(all='ignore'):
        delta = np.abs(first - second)
    return bool(np.all(np.isfinite(delta)) and np.all(delta <= tol))


def attributed_boundary_identity(boundary, *, dim, name, row=None):
    """Consume only established anchor identity, with checked export width.

    This product needs neither effective transport nor whole-result reciprocity.
    Walls have a separate descriptor; zero here is only their non-image sentinel.
    """
    from ..contacts import ContactBoundary

    if not isinstance(row, ContactBoundary):
        raise ValueError(
            f'{name} requires attribution; compute or derive contacts="identity"')
    if row.wall is not None:
        adjacent, shift = row.native_label, (0,) * dim
    elif row.adjacent_cell is None or row.anchor_shift is None:
        raise ValueError(f'{name} has unavailable anchor identity: {row.issues}')
    else:
        adjacent = row.adjacent_cell
        shift = require_shift(row.anchor_shift, name=name + '.adjacent_shift', dim=dim)
    return adjacent, shift


def validate_vertex_representation(prepared, global_vertices, mappings, domain, tol):
    """Refuse finite mappings exceeding the requested Cartesian tolerance.

    Compare represented coordinates and lattice translations exactly, including
    remapping/quantization roundoff. This checks this representation only; it
    neither reconciles different vertex IDs nor assembles a global complex.
    """
    lattice = (domain.vectors if hasattr(domain, 'vectors') else
               np.diag([hi-lo for lo, hi in domain.bounds]))
    lattice = tuple(tuple(F(float(x)) for x in row) for row in lattice)
    pool = tuple(tuple(F(float(x)) for x in row) for row in global_vertices)
    tolerance = F(tol)
    for cell in prepared:
        gids, shifts = mappings[cell['position']]
        for raw, gid, shift in zip(cell['vertices'], gids, shifts):
            for axis, value in enumerate(raw):
                represented = pool[gid][axis] + sum(
                    int(s)*row[axis] for s, row in zip(shift, lattice))
                if abs(F(float(value))-represented) > tolerance:
                    raise ValueError(
                        'finite vertex representation exceeds normalization tolerance')


def boundary_translation(first, second):
    """Translation from a stored boundary to a local cyclic/reversed mapping."""
    if len(first) != len(second):
        return None
    if not first:
        return ()
    for cycle in (second, second[::-1]):
        for start in range(len(cycle)):
            ordered = cycle[start:] + cycle[:start]
            offset = tuple(a-b for a, b in zip(first[0][1], ordered[0][1]))
            if all(a[0] == b[0] and tuple(x-y for x, y in zip(a[1], b[1])) == offset
                   for a, b in zip(first, ordered)):
                return offset
    return None


def normalized_count(values):
    """Report zero rows for a scalar pending representation diagnostics."""
    return 0 if isinstance(values, np.ndarray) and values.ndim == 0 else len(values)


def normalized_boundary_records(normalized, domain, dim):
    """Check this product's index/shift maps without requiring shared neighbors.

    This is a local representation check, not an arbitrary-object certification
    or a replay of construction's exact finite reconstruction tolerance.
    """
    from .boundary_association import (
        BoundaryAssociation, boundary_records, unpack_cells,
    )
    from ..contacts import canonical_key

    kind = 'edges' if dim == 2 else 'faces'
    id_key = 'edge_global_id' if dim == 2 else 'face_global_id'
    for name in ('global_edges', 'global_faces'):
        table = getattr(normalized, name, None)
        if isinstance(table, np.ma.MaskedArray):
            require_unmasked(table, name=name)
        if isinstance(table, np.ndarray) and not table.ndim:
            raise ValueError(f'{name} must be a sequence')
    global_boundaries = getattr(normalized, 'global_'+kind, None)
    pool = coerce_normalization_vertices(normalized.global_vertices,
                                         name='global_vertices', dim=dim)
    cells, contacts = unpack_cells(normalized, domain=domain)
    association = BoundaryAssociation(contacts, domain)
    records = []
    seen_cells, seen_occurrences = set(), set()
    for cell in cells:
        require_unmasked(cell.get('empty'), name='cell.empty')
        cid = require_cell_id(cell['id'], name='cell.id')
        if cid in seen_cells:
            raise ValueError('normalized cell IDs must be unique')
        seen_cells.add(cid)
        vertices = coerce_normalization_vertices(cell.get('vertices', []),
                                                 name='cell.vertices', dim=dim)
        gids = require_global_vertex_ids(
            cell.get('vertex_global_id'), name='cell.vertex_global_id',
            n_vertices=len(vertices), n_global_vertices=len(pool))
        shifts = require_shift_rows(cell.get('vertex_shift'), name='cell.vertex_shift',
                                    rows=len(vertices), dim=dim)
        boundaries = boundary_records(cell, kind)
        if global_boundaries is not None:
            boundary_ids = require_global_vertex_ids(
                cell.get(id_key), name='cell.'+id_key, n_vertices=len(boundaries),
                n_global_vertices=len(global_boundaries))
        for index, boundary in enumerate(boundaries):
            slots = require_local_vertex_indices(
                boundary.get('vertices', []), name=kind+'.vertices',
                n_vertices=len(vertices), length=2 if dim == 2 else None)
            table, row = association.resolve(cell, boundary,
                                             geometry=vertices[list(slots)])
            if row is not None:
                occurrence = cell['_contact_capture'], row.occurrence
                if occurrence in seen_occurrences:
                    raise ValueError('duplicate original boundary occurrence')
                seen_occurrences.add(occurrence)
            mapped = [(gids[k], shifts[k]) for k in slots]
            if global_boundaries is not None:
                stored = global_boundaries[boundary_ids[index]]
                stored_ids = require_global_vertex_ids(
                    stored['vertices'], name='global boundary.vertices',
                    n_vertices=len(stored['vertices']), n_global_vertices=len(pool))
                stored_shifts = require_shift_rows(
                    stored['vertex_shifts'], name='global boundary.vertex_shifts',
                    rows=len(stored_ids), dim=dim)
                stored_mapping = list(zip(stored_ids, stored_shifts))
                if boundary_translation(mapped, stored_mapping) is None:
                    raise ValueError(
                        f'cell {cid} {kind}[{index}] disagrees with '
                        'its global boundary map')
                if row is not None:
                    adjacent, shift = attributed_boundary_identity(
                        boundary, dim=dim, name=kind, row=row)
                    require_unmasked(stored['cells'], name='global boundary.cells')
                    first, second = stored['cells']
                    owners = [require_adjacent_cell_id(
                        owner, name=f'global boundary.cells[{i}]')
                        for i, owner in enumerate((first, second))]
                    image = require_shift_rows(stored['cell_shifts'],
                                               name='global boundary.cell_shifts',
                                               rows=2, dim=dim)
                    relative = tuple(b-a for a, b in zip(*image))
                    if canonical_key(cid, adjacent, shift) != canonical_key(
                            owners[0], owners[1], relative):
                        raise ValueError(
                            'global boundary identity disagrees with attribution')
            # Deferred classification is authoritative; historical projections
            # remain unfilled. Plain finite representations retain label rules.
            adjacent = boundary.get('adjacent_cell')
            wall = (row is not None and row.wall is not None
                    if table is not None and 'identity' in table.products else
                    adjacent is not None and require_adjacent_cell_id(
                        adjacent, name=kind+'.adjacent_cell') < 0)
            records.append(dict(cell=cid, index=index, table=table, row=row,
                                vertices=mapped, wall=wall))
    return records


def reciprocal_boundary_records(records):
    """Use mutual original-occurrence pointers, never a deduplicated graph key."""
    by_occurrence = {}
    for record in records:
        if record['row'] is not None and record['table'] is not None:
            key = record['table']._capture, record['row'].occurrence
            if key in by_occurrence:
                raise ValueError('duplicate original boundary occurrence')
            by_occurrence[key] = record
    pairs, unavailable = [], []
    for record in records:
        row = record['row']
        if row is not None and row.wall is not None:
            continue
        mate = (by_occurrence.get((record['table']._capture, row.reciprocal))
                if row is not None and record['table'] is not None
                and 'reciprocal' in record['table'].products
                else None)
        if (mate is None or 'reciprocal' not in mate['table'].products
                or mate['row'].reciprocal != row.occurrence):
            unavailable.append((record['cell'], record['index']))
        else:
            pairs.append((record, mate))
    return pairs, unavailable
