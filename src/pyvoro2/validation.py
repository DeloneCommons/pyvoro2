"""Strict validation utilities.

This module provides *post-hoc* validators that can be used to sanity check:

1) tessellation outputs (via :func:`pyvoro2.validate_tessellation`, implemented
   as a thin wrapper around :func:`pyvoro2.analyze_tessellation`), and
2) topology/normalization outputs (via :func:`validate_normalized_topology`).

The core goal is to turn subtle periodic bookkeeping mistakes into explicit,
actionable errors.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
import sys
from typing import Any, Literal

import numpy as np

from .domains import Box, OrthorhombicCell, PeriodicCell
from ._internal.spatial.domain_utils import is_periodic_domain
from ._internal.tessellation_diagnostics import diagnostics_ok
from ._internal.normalization import (
    normalized_boundary_records, normalized_count, reciprocal_boundary_records,
)
from ._internal.validation import (
    iter_unmasked,
    require_bool,
    require_nonnegative_index,
    require_string,
    require_string_choice,
    unmasked_view,
)
from .normalize import NormalizedVertices, NormalizedTopology


Domain = Box | OrthorhombicCell | PeriodicCell


@dataclass(frozen=True, slots=True)
class NormalizationIssue:
    code: str
    severity: Literal['info', 'warning', 'error']
    message: str
    examples: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'code', require_string(self.code, name='code'))
        object.__setattr__(
            self,
            'severity',
            require_string_choice(
                self.severity,
                name='severity',
                choices=('info', 'warning', 'error'),
            ),
        )
        object.__setattr__(
            self,
            'message',
            require_string(self.message, name='message'),
        )


@dataclass(frozen=True, slots=True)
class NormalizationDiagnostics:
    """Findings for the requested checks; unchecked counts/statuses are None.

    ``ok`` means no error-level issues under those checks. It does not imply
    shared reciprocal vertex IDs or a certified global periodic complex.
    """

    n_cells: int
    n_global_vertices: int
    n_global_edges: int | None
    n_global_faces: int | None
    is_periodic_domain: bool
    fully_periodic_domain: bool
    has_wall_faces: bool

    n_vertex_face_shift_mismatch: int | None
    n_face_vertex_set_mismatch: int | None
    n_vertices_low_incidence: int | None
    n_edges_low_incidence: int | None
    n_cells_bad_euler: int | None

    issues: tuple[NormalizationIssue, ...]

    ok_vertex_face_shift: bool | None
    ok_face_vertex_sets: bool | None
    ok_incidence: bool | None
    ok_euler: bool | None
    ok: bool


class NormalizationError(ValueError):
    """Raised when strict normalization validation fails."""

    def __init__(self, message: str, diagnostics: NormalizationDiagnostics):
        super().__init__(message, diagnostics)
        self.diagnostics = diagnostics

    def __str__(self) -> str:
        return str(self.args[0])


def _as_shift(s: Any) -> tuple[int, int, int]:
    return int(s[0]), int(s[1]), int(s[2])


def _fully_periodic(domain: Domain) -> bool:
    if isinstance(domain, PeriodicCell):
        return True
    if isinstance(domain, OrthorhombicCell):
        return bool(all(domain.periodic))
    return False


def _iter_face_vertex_indices(face: dict[str, Any]) -> list[int]:
    idx = face.get('vertices')
    if idx is None:
        return []
    # Keep as Python ints for safe dict/set use.
    return [int(x) for x in idx]


def _incidence_edges(edges):
    if isinstance(edges, (np.ma.MaskedArray, memoryview)):
        edges = unmasked_view(edges, name='cell.edges')
    for pair in edges:
        # A pair may itself be a one-shot iterator reusing a scalar buffer.
        yield tuple(k.copy() if isinstance(k, np.ndarray) else k
                    for k in iter_unmasked(pair, name='cell.edges'))


def _incidence_maps(cells):
    """Read the separate local edge map once, inside representation validation."""
    vertex_to_cells = {}
    edge_to_cells = {}
    absent = object()
    for cell in cells:
        empty = cell.get('empty', False)
        if not empty:
            cid = int(cell['id'])
            gids, shifts = cell['vertex_global_id'], cell['vertex_shift']
            for gid, shift in zip(gids, shifts):
                image = (cid, tuple(-int(x) for x in shift))
                vertex_to_cells.setdefault(int(gid), set()).add(image)
        # Check both streams to exhaustion, including supplied maps on empty
        # cells. Only aligned entries of nonempty cells contribute incidence.
        edges, ids = cell.get('edges'), cell.get('edge_global_id')
        pairs = () if empty and edges is None else _incidence_edges(edges)
        edge_ids = () if empty and ids is None else iter_unmasked(
            ids, name='cell.edge_global_id',
        )
        for pair, eid in zip_longest(pairs, edge_ids, fillvalue=absent):
            if empty or pair is absent or eid is absent:
                continue
            # The canonical edge starts at the least (gid, image) endpoint.
            a, b = pair
            anchor = min((int(gids[k]), _as_shift(shifts[k])) for k in (a, b))[1]
            image = (cid, tuple(-x for x in anchor))
            edge_to_cells.setdefault(int(eid), set()).add(image)
    return vertex_to_cells, edge_to_cells


def validate_normalized_topology(
    normalized: NormalizedVertices | NormalizedTopology,
    domain: Domain,
    *,
    level: Literal['basic', 'strict'] = 'basic',
    check_vertex_face_shift: bool = False,
    check_face_vertex_sets: bool = False,
    check_incidence: bool = False,
    check_euler: bool = True,
    max_examples: int = 10,
) -> NormalizationDiagnostics:
    """Validate local normalization maps, with optional shared correspondence.

    Ordinary validation checks vertex ID/shift metadata, consumed attribution,
    and (for topology) each local face's assigned global representation. Separate
    coherent reciprocal faces are permitted. Repeated global vertex IDs with
    different image shifts are valid periodic self-images, not contradictions.
    Construction's exact finite-reconstruction check remains authoritative for
    the requested normalization tolerance; this validator does not replay it.

    Stronger periodic checks are opt-in. They use verified original reciprocal
    occurrences, never graph keys alone. Unavailable correspondence is an error
    when requested; its absence is not an internal representation error.
    Counts and subcheck statuses are None when unchecked or inapplicable (also
    when an invalid representation prevents a check). A checked status is False
    if correspondence is unavailable, even with zero established mismatches.
    No combination of these checks certifies G1b incidence, equivalence or winding.

    Args:
        normalized: Output of :func:`pyvoro2.normalize_vertices` or
            :func:`pyvoro2.normalize_topology`.
        domain: Domain used to compute the tessellation.
        level: 'basic' returns diagnostics; 'strict' raises
            :class:`NormalizationError` on any error-level issue.
        check_vertex_face_shift: Require shared (vertex ID, image shift)
            multisets across verified reciprocal faces, transported by the
            anchor shift. Defaults to False; failure is error-level.
        check_face_vertex_sets: Require matching global vertex ID multisets
            across verified reciprocal faces. Defaults to False; failure is
            error-level. Counts mismatched reciprocal pairs once each.
        check_incidence: Opt into image-qualified incidence sanity checks for
            fully periodic topology without walls: warn below four cell images
            per vertex or three per edge; error below three or two respectively.
            Separate coherent representations need not meet these thresholds.
        check_euler: Check Euler characteristic per cell (V - E + F == 2)
            as a warning-level sanity check.
        max_examples: Non-negative maximum number of example tuples to attach
            per issue.

    Returns:
        NormalizationDiagnostics
    """

    level = require_string_choice(
        level,
        name='level',
        choices=('basic', 'strict'),
    )

    check_vertex_face_shift = require_bool(
        check_vertex_face_shift,
        name='check_vertex_face_shift',
    )
    check_face_vertex_sets = require_bool(
        check_face_vertex_sets,
        name='check_face_vertex_sets',
    )
    check_incidence = require_bool(check_incidence, name='check_incidence')
    check_euler = require_bool(check_euler, name='check_euler')
    max_examples = require_nonnegative_index(
        max_examples,
        name='max_examples',
        maximum=sys.maxsize,
    )
    example_probe_limit = max(max_examples, 1)

    cells = normalized.cells
    n_cells = normalized_count(cells)
    n_global_vertices = normalized_count(normalized.global_vertices)

    n_global_edges: int | None = None
    n_global_faces: int | None = None
    if isinstance(normalized, NormalizedTopology):
        n_global_edges = normalized_count(normalized.global_edges)
        n_global_faces = normalized_count(normalized.global_faces)

    periodic = bool(is_periodic_domain(domain))
    fully_periodic = bool(_fully_periodic(domain))

    has_wall_faces = False

    issues: list[NormalizationIssue] = []
    representation_valid = True
    incidence = None
    try:
        records = normalized_boundary_records(normalized, domain, 3)
        has_wall_faces = any(record['wall'] for record in records)
        # Face correspondence does not consume the separate edge map.
        if (check_incidence and fully_periodic and not has_wall_faces
                and isinstance(normalized, NormalizedTopology)):
            incidence = _incidence_maps(cells)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        representation_valid = False
        records = []
        issues.append(NormalizationIssue(
            code='INVALID_NORMALIZED_REPRESENTATION', severity='error',
            message=str(exc)))

    shift_checked = periodic and check_vertex_face_shift and representation_valid
    sets_checked = periodic and check_face_vertex_sets and representation_valid
    pairs, unavailable = (reciprocal_boundary_records(records)
                          if shift_checked or sets_checked else ([], []))
    if shift_checked or sets_checked:
        unavailable.extend((int(c['id']), None) for c in cells
                           if not c.get('empty', False) and c.get('faces') is None)
    if unavailable:
        issues.append(NormalizationIssue(
            code='RECIPROCAL_BOUNDARY_UNAVAILABLE', severity='error',
            message='Requested shared correspondence requires a present, verified '
                    'reciprocal occurrence; graph identity alone is insufficient.',
            examples=tuple(unavailable[:max_examples])))

    n_vfs_mismatch = 0 if shift_checked else None
    n_face_set_mismatch = 0 if sets_checked else None
    shift_examples, set_examples = [], []
    for record, mate in pairs:
        row = record['row']
        here, there = record['vertices'], mate['vertices']
        if shift_checked:
            expected = [(gid, tuple(t+s for t, s in zip(image, row.anchor_shift)))
                        for gid, image in there]
            missing = Counter(here) - Counter(expected)
            if missing:
                n_vfs_mismatch += sum(missing.values())
                if len(shift_examples) < example_probe_limit:
                    shift_examples.append((row.occurrence, row.reciprocal,
                                           tuple(missing.elements())))
        if row.occurrence > mate['row'].occurrence:
            continue
        if sets_checked and sorted(g for g, _ in here) != sorted(g for g, _ in there):
            n_face_set_mismatch += 1
            if len(set_examples) < example_probe_limit:
                set_examples.append((row.occurrence, row.reciprocal))
    if shift_examples:
        issues.append(NormalizationIssue(
            code='VERTEX_FACE_SHIFT_MISMATCH', severity='error',
            message='Requested shared vertex/image transport is not established '
                    'across verified reciprocal faces; separate representations '
                    'may still be internally consistent.',
            examples=tuple(shift_examples[:max_examples])))
    if set_examples:
        issues.append(NormalizationIssue(
            code='RECIPROCAL_FACE_VERTEX_SET_MISMATCH', severity='error',
            message='Requested shared global vertex IDs are not established across '
                    'verified reciprocal faces; separate representations may still '
                    'be internally consistent.',
            examples=tuple(set_examples[:max_examples])))

    # ------------------------------------------------------------------
    # Check 3: incidence sanity (fully periodic domains)
    # ------------------------------------------------------------------
    incidence_checked = incidence is not None
    n_vertices_low = 0 if incidence_checked else None
    n_edges_low = 0 if incidence_checked else None
    if incidence is not None:
        vertex_to_cells, edge_to_cells = incidence

        v_warn, v_err = 4, 3
        e_warn, e_err = 3, 2

        bad_v_warn: list[tuple[int, int]] = []
        bad_v_err: list[tuple[int, int]] = []
        for gid, ss in vertex_to_cells.items():
            deg = len(ss)
            if deg < v_err:
                n_vertices_low += 1
                if len(bad_v_err) < example_probe_limit:
                    bad_v_err.append((gid, deg))
            elif deg < v_warn:
                n_vertices_low += 1
                if len(bad_v_warn) < example_probe_limit:
                    bad_v_warn.append((gid, deg))

        bad_e_warn: list[tuple[int, int]] = []
        bad_e_err: list[tuple[int, int]] = []
        for eid, ss in edge_to_cells.items():
            deg = len(ss)
            if deg < e_err:
                n_edges_low += 1
                if len(bad_e_err) < example_probe_limit:
                    bad_e_err.append((eid, deg))
            elif deg < e_warn:
                n_edges_low += 1
                if len(bad_e_warn) < example_probe_limit:
                    bad_e_warn.append((eid, deg))

        if bad_v_err:
            issues.append(
                NormalizationIssue(
                    code='VERTEX_INCIDENCE_TOO_LOW',
                    severity='error',
                    message=(
                        'In a fully periodic tessellation, some global vertices are '
                        'incident to fewer than 3 cell images.'
                    ),
                    examples=tuple(bad_v_err[:max_examples]),
                )
            )
        if bad_v_warn:
            issues.append(
                NormalizationIssue(
                    code='VERTEX_INCIDENCE_LOW',
                    severity='warning',
                    message=(
                        'Some global vertices are incident to fewer than 4 cell images '
                        '(may indicate degeneracy or issues).'
                    ),
                    examples=tuple(bad_v_warn[:max_examples]),
                )
            )
        if bad_e_err:
            issues.append(
                NormalizationIssue(
                    code='EDGE_INCIDENCE_TOO_LOW',
                    severity='error',
                    message=(
                        'In a fully periodic tessellation, some global edges are '
                        'incident to fewer than 2 cell images.'
                    ),
                    examples=tuple(bad_e_err[:max_examples]),
                )
            )
        if bad_e_warn:
            issues.append(
                NormalizationIssue(
                    code='EDGE_INCIDENCE_LOW',
                    severity='warning',
                    message=(
                        'Some global edges are incident to fewer than 3 cell images '
                        '(may indicate degeneracy or issues).'
                    ),
                    examples=tuple(bad_e_warn[:max_examples]),
                )
            )

    # ------------------------------------------------------------------
    # Check 4: Euler characteristic per cell (warning-level)
    # ------------------------------------------------------------------
    sanity_checked = (check_euler and representation_valid
                      and all(c.get('empty', False) or c.get('faces') is not None
                              for c in cells))
    n_bad_euler = 0 if sanity_checked else None
    if sanity_checked:
        examples: list[tuple[int, int, int, int, int]] = []
        for c in cells:
            cid = int(c.get('id', -1))
            if cid < 0 or bool(c.get('empty', False)):
                continue
            faces = c['faces']
            face_cycles: list[list[int]] = []
            for f in faces:
                idx = _iter_face_vertex_indices(f)
                if len(idx) >= 3:
                    face_cycles.append(idx)
            if not face_cycles:
                continue

            vset: set[int] = set()
            eset: set[tuple[int, int]] = set()
            for cyc in face_cycles:
                for v in cyc:
                    vset.add(int(v))
                m = len(cyc)
                for k in range(m):
                    a = int(cyc[k])
                    b = int(cyc[(k + 1) % m])
                    if a == b:
                        continue
                    if a > b:
                        a, b = b, a
                    eset.add((a, b))
            V = len(vset)
            E = len(eset)
            F = len(face_cycles)
            chi = V - E + F
            if chi != 2:
                n_bad_euler += 1
                if len(examples) < example_probe_limit:
                    examples.append((cid, chi, V, E, F))

        if examples:
            issues.append(
                NormalizationIssue(
                    code='EULER_CHARACTERISTIC_MISMATCH',
                    severity='warning',
                    message=(
                        'Some cells do not satisfy Euler characteristic V - E + F == 2 '
                        '(may indicate degeneracy).'
                    ),
                    examples=tuple(examples[:max_examples]),
                )
            )

    ok_vertex_face = ((n_vfs_mismatch == 0 and not unavailable)
                      if shift_checked else None)
    ok_face_sets = ((n_face_set_mismatch == 0 and not unavailable)
                    if sets_checked else None)
    ok_inc = (n_vertices_low == 0 and n_edges_low == 0) if incidence_checked else None
    ok_euler = (n_bad_euler == 0) if sanity_checked else None
    ok = diagnostics_ok(issues)

    diag = NormalizationDiagnostics(
        n_cells=int(n_cells),
        n_global_vertices=int(n_global_vertices),
        n_global_edges=(int(n_global_edges) if n_global_edges is not None else None),
        n_global_faces=(int(n_global_faces) if n_global_faces is not None else None),
        is_periodic_domain=bool(periodic),
        fully_periodic_domain=bool(fully_periodic),
        has_wall_faces=bool(has_wall_faces),
        n_vertex_face_shift_mismatch=n_vfs_mismatch,
        n_face_vertex_set_mismatch=n_face_set_mismatch,
        n_vertices_low_incidence=n_vertices_low,
        n_edges_low_incidence=n_edges_low,
        n_cells_bad_euler=n_bad_euler,
        issues=tuple(issues),
        ok_vertex_face_shift=ok_vertex_face,
        ok_face_vertex_sets=ok_face_sets,
        ok_incidence=ok_inc,
        ok_euler=ok_euler,
        ok=bool(ok),
    )

    if level == 'strict' and not diag.ok:
        err = next((x for x in diag.issues if x.severity == 'error'), None)
        msg = err.message if err is not None else 'Normalization validation failed'
        raise NormalizationError(msg, diag)
    return diag
