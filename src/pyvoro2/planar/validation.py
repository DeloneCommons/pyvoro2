"""Strict validation utilities for planar normalization outputs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import sys
from typing import Any, Literal

from .._internal.planar.domain_geometry import geometry2d
from .._internal.tessellation_diagnostics import diagnostics_ok
from .._internal.normalization import (
    normalized_boundary_records, normalized_count, reciprocal_boundary_records,
)
from .._internal.validation import (
    require_bool,
    require_nonnegative_index,
    require_string,
    require_string_choice,
    require_unmasked,
)
from .domains import Box, RectangularCell
from .normalize import NormalizedTopology, NormalizedVertices


Domain2D = Box | RectangularCell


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
    is_periodic_domain: bool
    fully_periodic_domain: bool
    has_wall_edges: bool

    n_vertex_edge_shift_mismatch: int | None
    n_edge_vertex_set_mismatch: int | None
    n_vertices_low_incidence: int | None
    n_cells_bad_polygon: int | None

    issues: tuple[NormalizationIssue, ...]

    ok_vertex_edge_shift: bool | None
    ok_edge_vertex_sets: bool | None
    ok_incidence: bool | None
    ok_polygon: bool | None
    ok: bool


class NormalizationError(ValueError):
    """Raised when strict planar normalization validation fails."""

    def __init__(self, message: str, diagnostics: NormalizationDiagnostics):
        super().__init__(message, diagnostics)
        self.diagnostics = diagnostics

    def __str__(self) -> str:
        return str(self.args[0])


def _is_periodic_domain(domain: Domain2D) -> bool:
    return bool(geometry2d(domain).has_any_periodic_axis)


def _fully_periodic(domain: Domain2D) -> bool:
    geom = geometry2d(domain)
    return bool(all(geom.periodic_axes))


def validate_normalized_topology(
    normalized: NormalizedVertices | NormalizedTopology,
    domain: Domain2D,
    *,
    level: Literal['basic', 'strict'] = 'basic',
    check_vertex_edge_shift: bool = False,
    check_edge_vertex_sets: bool = False,
    check_incidence: bool = False,
    check_polygon: bool = True,
    max_examples: int = 10,
) -> NormalizationDiagnostics:
    """Validate local normalization maps, with optional shared correspondence.

    Ordinary validation checks vertex ID/shift metadata, consumed attribution,
    and (for topology) each local edge's assigned global representation. Separate
    coherent reciprocal edges are permitted, as are different image shifts of
    one global vertex ID. Construction's exact finite-reconstruction check
    remains authoritative for its tolerance; this validator does not replay it.

    Stronger periodic checks use verified original reciprocal occurrences,
    never graph keys alone. Unavailable correspondence is an error when requested,
    not an internal representation error. Counts and subcheck statuses are None
    when unchecked or inapplicable (also when an invalid representation prevents
    a check). A checked status is False if correspondence is unavailable, even
    with zero established mismatches. These checks do not certify G1b incidence,
    equivalence or winding.

    Args:
        normalized: Output of normalize_vertices or normalize_topology.
        domain: Domain used to compute the tessellation.
        level: 'basic' returns diagnostics; 'strict' raises NormalizationError
            on any error-level issue. Warning-only findings remain nonfatal.
        check_vertex_edge_shift: Require shared (vertex ID, image shift)
            multisets across verified reciprocal edges, transported by the
            anchor shift. Defaults to False; failure is error-level.
        check_edge_vertex_sets: Require matching global vertex ID multisets
            across verified reciprocal edges. Defaults to False; failure is
            error-level. Counts mismatched directed occurrences.
        check_incidence: Opt into a warning-level incidence sanity check for
            fully periodic topology without walls: at least three edge images
            per vertex. Separate coherent representations need not meet this.
        check_polygon: Check V == E per cell as a warning-level sanity check.
        max_examples: Non-negative maximum number of examples per issue;
            zero suppresses examples, not findings.

    Returns:
        NormalizationDiagnostics
    """

    level = require_string_choice(
        level,
        name='level',
        choices=('basic', 'strict'),
    )

    check_vertex_edge_shift = require_bool(
        check_vertex_edge_shift,
        name='check_vertex_edge_shift',
    )
    check_edge_vertex_sets = require_bool(
        check_edge_vertex_sets,
        name='check_edge_vertex_sets',
    )
    check_incidence = require_bool(check_incidence, name='check_incidence')
    check_polygon = require_bool(check_polygon, name='check_polygon')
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
    if isinstance(normalized, NormalizedTopology):
        n_global_edges = normalized_count(normalized.global_edges)

    periodic = _is_periodic_domain(domain)
    fully_periodic = _fully_periodic(domain)

    has_wall_edges = False

    issues: list[NormalizationIssue] = []
    representation_valid = True
    try:
        records = normalized_boundary_records(normalized, domain, 2)
        has_wall_edges = any(record['wall'] for record in records)
        # Incidence also visits global edges not referenced by any local cell.
        if (check_incidence and fully_periodic and not has_wall_edges
                and isinstance(normalized, NormalizedTopology)):
            for edge in normalized.global_edges:
                for key in ('vertices', 'vertex_shifts'):
                    require_unmasked(edge[key], name='global edge.' + key)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        representation_valid = False
        records = []
        issues.append(NormalizationIssue(
            code='INVALID_NORMALIZED_REPRESENTATION', severity='error',
            message=str(exc)))

    shift_checked = periodic and check_vertex_edge_shift and representation_valid
    sets_checked = periodic and check_edge_vertex_sets and representation_valid
    pairs, unavailable = (reciprocal_boundary_records(records)
                          if shift_checked or sets_checked else ([], []))
    if shift_checked or sets_checked:
        unavailable.extend((int(c['id']), None) for c in cells
                           if not c.get('empty', False) and c.get('edges') is None)
    if unavailable:
        issues.append(NormalizationIssue(
            code='RECIPROCAL_BOUNDARY_UNAVAILABLE', severity='error',
            message='Requested shared correspondence requires a present, verified '
                    'reciprocal occurrence; graph identity alone is insufficient.',
            examples=tuple(unavailable[:max_examples])))

    n_ves_mismatch = 0 if shift_checked else None
    n_evt_mismatch = 0 if sets_checked else None
    shift_examples, set_examples = [], []
    for record, mate in pairs:
        row = record['row']
        here, there = record['vertices'], mate['vertices']
        if shift_checked:
            expected = [(gid, tuple(t+s for t, s in zip(image, row.anchor_shift)))
                        for gid, image in there]
            missing = Counter(here) - Counter(expected)
            if missing:
                n_ves_mismatch += sum(missing.values())
                if len(shift_examples) < example_probe_limit:
                    shift_examples.append((row.occurrence, row.reciprocal,
                                           tuple(missing.elements())))
        if sets_checked and sorted(g for g, _ in here) != sorted(g for g, _ in there):
            n_evt_mismatch += 1
            if len(set_examples) < example_probe_limit:
                set_examples.append((row.occurrence, row.reciprocal))
    if shift_examples:
        issues.append(NormalizationIssue(
            code='VERTEX_EDGE_SHIFT_MISMATCH', severity='error',
            message='Requested shared vertex/image transport is not established '
                    'across verified reciprocal edges; separate representations '
                    'may still be internally consistent.',
            examples=tuple(shift_examples[:max_examples])))
    if set_examples:
        issues.append(NormalizationIssue(
            code='EDGE_VERTEX_SET_MISMATCH', severity='error',
            message='Requested shared global vertex IDs are not established across '
                    'verified reciprocal edges; separate representations may still '
                    'be internally consistent.',
            examples=tuple(set_examples[:max_examples])))

    incidence_checked = (check_incidence and fully_periodic and not has_wall_edges
                         and isinstance(normalized, NormalizedTopology)
                         and representation_valid)
    n_vertices_low_incidence = 0 if incidence_checked else None
    if incidence_checked:
        inc = {i: set() for i in range(n_global_vertices)}
        for eid, edge in enumerate(normalized.global_edges):
            for gid, shift in zip(edge['vertices'], edge['vertex_shifts']):
                inc[int(gid)].add((eid, tuple(-int(x) for x in shift)))
        examples: list[tuple[int, int]] = []
        for gid, eids in inc.items():
            if len(eids) < 3:
                n_vertices_low_incidence += 1
                if len(examples) < example_probe_limit:
                    examples.append((gid, len(eids)))
        if examples:
            issues.append(
                NormalizationIssue(
                    code='LOW_VERTEX_INCIDENCE',
                    severity='warning',
                    message=(
                        'Some global vertices have low edge incidence in a fully '
                        'periodic planar tessellation.'
                    ),
                    examples=tuple(examples[:max_examples]),
                )
            )

    sanity_checked = (check_polygon and representation_valid
                      and all(c.get('empty', False) or c.get('edges') is not None
                              for c in cells))
    n_cells_bad_polygon = 0 if sanity_checked else None
    if sanity_checked:
        examples: list[tuple[int, int, int]] = []
        for cell in cells:
            cid = int(cell.get('id', -1))
            if cid < 0 or bool(cell.get('empty', False)):
                continue
            nv = len(cell.get('vertices', ()))
            ne = len(cell['edges'])
            if nv != ne:
                n_cells_bad_polygon += 1
                if len(examples) < example_probe_limit:
                    examples.append((cid, nv, ne))
        if examples:
            issues.append(
                NormalizationIssue(
                    code='BAD_POLYGON_COUNT',
                    severity='warning',
                    message=(
                        'Some cells do not satisfy the expected planar polygon '
                        'count V == E.'
                    ),
                    examples=tuple(examples[:max_examples]),
                )
            )

    ok_vertex_edge_shift = ((n_ves_mismatch == 0 and not unavailable)
                            if shift_checked else None)
    ok_edge_vertex_sets = ((n_evt_mismatch == 0 and not unavailable)
                           if sets_checked else None)
    ok_incidence = (n_vertices_low_incidence == 0) if incidence_checked else None
    ok_polygon = (n_cells_bad_polygon == 0) if sanity_checked else None
    ok = diagnostics_ok(issues)

    diag = NormalizationDiagnostics(
        n_cells=int(n_cells),
        n_global_vertices=int(n_global_vertices),
        n_global_edges=(int(n_global_edges) if n_global_edges is not None else None),
        is_periodic_domain=bool(periodic),
        fully_periodic_domain=bool(fully_periodic),
        has_wall_edges=bool(has_wall_edges),
        n_vertex_edge_shift_mismatch=n_ves_mismatch,
        n_edge_vertex_set_mismatch=n_evt_mismatch,
        n_vertices_low_incidence=n_vertices_low_incidence,
        n_cells_bad_polygon=n_cells_bad_polygon,
        issues=tuple(issues),
        ok_vertex_edge_shift=ok_vertex_edge_shift,
        ok_edge_vertex_sets=ok_edge_vertex_sets,
        ok_incidence=ok_incidence,
        ok_polygon=ok_polygon,
        ok=bool(ok),
    )

    if level == 'strict' and not diag.ok:
        err = next((x for x in diag.issues if x.severity == 'error'), None)
        msg = err.message if err is not None else 'Normalization validation failed'
        raise NormalizationError(msg, diag)

    return diag
