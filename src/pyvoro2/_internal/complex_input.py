"""Established correspondence and oriented owner charts for observed assembly."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import NamedTuple

from .boundary_attribution import _eligible, _wall
from .complex_geometry import Frame
from .contact_geometry import (OwnerGeometry, PreparedBoundary, cross, directed, dot,
                               integral_vectors, sub)


@dataclass(frozen=True, slots=True)
class ComplexIssue:
    """A structural obstruction located solely by original occurrence keys."""
    code: str
    message: str
    keys: tuple
    roles: tuple
    witness: tuple | None = None


class Refusal(Exception):
    """Only expected structural obstructions cross the publication boundary."""

    def __init__(self, *issues):
        self.issues = issues


def refuse(code, message, key, role, witness=None):
    raise Refusal(ComplexIssue(code, message, (key,), (role,), witness))


class Interface(NamedTuple):
    first: tuple
    second: tuple
    shift: tuple
    slots: tuple  # original pool indices on each side, in first native order


class Charts(NamedTuple):
    # Rank -> original parent key -> ordered (child key, sign) uses.
    local: tuple
    pairs: tuple
    walls: MappingProxyType
    tolerances: tuple
    frame: Frame
    site_ids: tuple
    index: MappingProxyType


def _reduced(anchor, lattice, axes):
    """Exact fundamental representative in the represented triangular basis."""
    for k in reversed(range(len(axes))):
        if axes[k]:
            multiple = anchor[k] // lattice[k][k]
            anchor = sub(anchor, (multiple*x for x in lattice[k]))
    return anchor


def _catalogue(table, reference, anchors, lattice):
    ev = table._evidence
    ids = ev.external_ids
    if len(ids) != len(ev.generators) or len(set(ids)) != len(ids):
        refuse('incomplete_catalogue', 'Inconsistent inserted sites', ids, 'catalogue')
    keys = []
    owners = {}
    for i, (site, g) in enumerate(zip(ids, ev.generators)):
        if g.internal_id != i or not reference.anchor_present[i]:
            refuse('missing_anchor', 'Missing inserted owner anchor', (site,), 'site')
        if not g.computed:
            if g.boundaries or g.local_vertices:
                refuse('invalid_empty', 'Empty site has a chart', (site,), 'site')
            continue
        reduced = _reduced(anchors[i], lattice, ev._periodic_axes)
        if reduced in owners:
            raise Refusal(ComplexIssue(
                'coincident_owners', 'Computed anchors coincide modulo active rows',
                ((owners[reduced],), (site,)), ('cell', 'cell')))
        owners[reduced] = site
        if not g.boundaries:
            refuse('missing_boundary', 'Computed owner lacks a shell', (site,), 'cell')
        pool = g.local_vertices
        if len(set(pool)) != len(pool) or any(len(v) != table.dimension for v in pool):
            refuse('invalid_vertices', 'Invalid local vertex pool', (site,), 'cell')
        used = set()
        for ordinal, b in enumerate(g.boundaries):
            key = site, ordinal
            seq = b.vertices
            if (b.ordinal != ordinal or len(seq) < table.dimension
                    or (table.dimension == 2 and len(seq) != 2)
                    or len(set(seq)) != len(seq)
                    or any(type(j) is not int or not 0 <= j < len(pool) for j in seq)):
                refuse('invalid_boundary', 'Invalid original slots', key, 'boundary')
            used.update(seq)
            keys.append(key)
        if len(used) != len(pool):
            missing = min(set(range(len(pool))) - used)
            refuse('unused_vertex', 'Unused original slot', (site, missing), 'vertex')

    expected = Counter(keys)
    actual = Counter(r.occurrence for r in table)
    if actual != expected:
        key = min((expected - actual) or (actual - expected))
        refuse('catalogue_mismatch', 'Rows differ from capture', key, 'boundary')
    for row in table:
        site, ordinal = row.occurrence
        g = ev.generators[table._owner_index[site]]
        b = g.boundaries[ordinal]
        # Equal coordinates from another run can carry different slot proofs.
        if row._local_pool is not g.local_vertices:
            raise ValueError(f'contact {row.occurrence} has a foreign vertex pool')
        if row.vertex_indices != b.vertices or row.native_label != b.native_label:
            refuse('catalogue_mismatch', 'Row differs from capture', row.occurrence,
                   'boundary')
    return expected


def _correspondence(row, mate, axes):
    """Verify both directions on the original slots, independent of parity."""
    a, b = row.occurrence, mate.occurrence
    shift = row.anchor_shift
    n = len(row.vertex_indices)
    slots = row.slot_map
    if (a == b or mate.reciprocal != a or mate.wall is not None
            or row.adjacent_cell != b[0] or mate.adjacent_cell != a[0]
            or len(shift) != len(axes)
            or any(type(v) is not int or (v and not active)
                   for v, active in zip(shift, axes))
            or mate.anchor_shift != tuple(-v for v in shift)):
        refuse('invalid_pair', 'Inconsistent reciprocal owners or shifts', a,
               'boundary', b)
    if (n != len(mate.vertex_indices) or len(slots) != n
            or len(mate.slot_map) != n
            or any(type(j) is not int or not 0 <= j < n or mate.slot_map[j] != k
                   or j != (slots[0]-k) % n for k, j in enumerate(slots))
            or (len(axes) == 2 and slots != (1, 0))):
        refuse('invalid_slots', 'Expected inverse reversed slot maps', a, 'boundary', b)


def _partition(table, expected):
    missing = table.incomplete(reference='anchor', slots=True)
    if missing:
        raise Refusal(*(ComplexIssue(
            'ambiguous_slots' if row.reciprocal is not None else 'missing_reciprocal',
            'Incomplete anchor correspondence', (row.occurrence,), ('boundary',),
            row.issues) for row in sorted(missing, key=lambda r: r.occurrence)))
    pairs, walls, directed_keys = [], {}, set()
    for key in sorted(expected):
        row = table[key]
        if 'reciprocal_incomplete' in row.issues or 'local_incomplete' in row.issues:
            refuse('missing_reciprocal', 'Incomplete contact search', key, 'boundary',
                   row.issues)
        if row.wall is not None:
            if any(x is not None for x in (row.adjacent_cell, row.anchor_shift,
                                           row.reciprocal, row.slot_map)):
                refuse('invalid_wall', 'Conflicting wall evidence', key, 'boundary')
            walls[key] = row.wall
            continue
        if row.reciprocal not in expected:
            refuse('missing_reciprocal', 'Unknown reciprocal key', key, 'boundary')
        mate = table[row.reciprocal]
        _correspondence(row, mate, table._evidence._periodic_axes)
        direction = key[0], row.adjacent_cell, row.anchor_shift
        if direction in directed_keys:
            refuse('duplicate_interface', 'Fragmented directed interface', key,
                   'boundary', direction)
        directed_keys.add(direction)
        if key < mate.occurrence:
            slots = tuple((i, mate.vertex_indices[j])
                          for i, j in zip(row.vertex_indices, row.slot_map))
            pairs.append(Interface(key, mate.occurrence, row.anchor_shift, slots))
    counts = Counter(walls.keys())
    for pair in pairs:
        counts.update((pair.first, pair.second))
    if counts != expected:
        refuse('invalid_partition', 'Incomplete interface partition',
               min((expected-counts) or (counts-expected)), 'boundary')
    return tuple(pairs), MappingProxyType(walls)


def _strict_face(key, vertices, normal):
    """Test every chord against every outward edge in the connector chart."""
    _, (n,) = integral_vectors((normal,))
    cycle = vertices[::-1]
    for a, b in zip(cycle, cycle[1:] + cycle[:1]):
        edge = sub(b, a)
        if any(dot(n, cross(edge, sub(p, a))) <= 0
               for p in cycle if p != a and p != b):
            refuse('non_strict_polygon', 'Non-strict projected face', key, 'face')


def _support(table, i, owners, frame):
    """Check only the supplied plane and slot witnesses, never alternatives."""
    ev = table._evidence
    site = ev.external_ids[i]
    gen = ev.generators[i]
    owner = owners[i]
    anchors = frame.anchors
    if not owner.valid:
        refuse('invalid_geometry', 'Nonfinite or deficient chart', (site,), 'cell')
    for b in gen.boundaries:
        key = site, b.ordinal
        row = table[key]
        face = PreparedBoundary.from_owner(owner, b.vertices)
        if row.wall is not None:
            wall = _wall(ev, b, owner, anchors[i], face)
            if wall != row.wall:
                refuse('invalid_wall', 'Unsupported physical wall', key, 'boundary')
            sign = 1 if wall.side == 'upper' else -1
            normal = tuple(sign if k == wall.axis else 0
                           for k in range(table.dimension))
        else:
            j = table._owner_index[row.adjacent_cell]
            normal = frame.lift(sub(anchors[j], anchors[i]), row.anchor_shift)
            other = ev.generators[j]
            delta = Fraction(gen.radius or 0)**2 - Fraction(other.radius or 0)**2
            if (j not in _eligible(ev, i, b.native_label)
                    or not directed(owner, face, normal, delta)):
                refuse('invalid_support', 'Unsupported connector', key, 'boundary')
            if key < row.reciprocal:
                mate = table[row.reciprocal]
                budget = max(owner.tau, owners[j].tau)**2
                for slot, opposite in zip(b.vertices, row.slot_map):
                    u = owner.exact_vertices[slot]
                    v = owners[j].exact_vertices[mate.vertex_indices[opposite]]
                    error = sub(sub(u, v), normal)
                    if dot(error, error) > budget:
                        refuse('invalid_slots', 'Matched corners exceed tolerance',
                               key, 'boundary', (slot, mate.occurrence, opposite))
        if table.dimension == 3:
            _strict_face(key, face.integer_vertices, normal)


def _planar_cycle(site, vertices, edges):
    n = len(vertices)
    successors = {i: (k, j) for k, (i, j) in enumerate(edges)}
    if (len(edges) != n or len(successors) != n or len({j for i, j in edges}) != n
            or len({tuple(sorted(e)) for e in edges}) != n):
        refuse('invalid_cycle', 'Repeated or missing planar use', (site,), 'cell')
    cycle = []
    i = 0
    for _ in edges:
        if cycle and i == 0:
            refuse('invalid_cycle', 'Disconnected cycles', (site, i), 'vertex')
        k, j = successors[i]
        cycle.append(((site, k), 1))
        i = j
    for k, (i, j) in enumerate(edges):
        a, b = vertices[i], vertices[j]
        dx, dy = sub(b, a)
        if any(dx*(y-a[1]) <= dy*(x-a[0]) for t, (x, y) in enumerate(vertices)
               if t != i and t != j):
            refuse('non_strict_polygon', 'Expected strict left support', (site, k),
                   'edge')
    return tuple(cycle)


def _connected(graph):
    seen = set()
    pending = [next(iter(graph))]
    while pending:
        v = pending.pop()
        if v not in seen:
            seen.add(v)
            pending.extend(graph[v] - seen)
    return len(seen) == len(graph)


def _check_shell(site, n, faces):
    """Closed orientable spherical boundary, including the link at every slot."""
    edges = Counter()
    graph = defaultdict(set)
    links = [defaultdict(set) for _ in range(n)]
    for face in faces:
        for i, v in enumerate(face):
            a, b = face[i-1], face[(i+1) % len(face)]
            edges[v, b] += 1
            graph[v].add(b)
            link = links[v]
            if b in link[a]:
                refuse('invalid_link', 'Repeated link edge', (site, v), 'vertex')
            link[a].add(b)
            link[b].add(a)
    for (a, b), count in edges.items():
        if count != 1 or edges[b, a] != 1:
            refuse('invalid_edge', 'Expected two opposite uses',
                   (site, min(a, b), max(a, b)), 'edge')
    if not _connected(graph):
        refuse('invalid_shell', 'Disconnected boundary', (site,), 'cell')
    for v, link in enumerate(links):
        if any(len(x) != 2 for x in link.values()) or not _connected(link):
            refuse('invalid_link', 'Expected a single cyclic link', (site, v), 'vertex')
    if n - len(edges)//2 + len(faces) != 2:
        refuse('invalid_shell', 'Non-spherical boundary', (site,), 'cell')


def _spatial(site, generator, local, parity):
    _check_shell(site, len(generator.local_vertices),
                 tuple(b.vertices for b in generator.boundaries))
    shell = []
    for b in generator.boundaries:
        key = site, b.ordinal
        shell.append((key, 1))
        # Voro++ cycles are inward. Reflection reverses outward order again.
        cycle = b.vertices[::-parity]
        start = cycle.index(min(cycle))
        cycle = cycle[start:] + cycle[:start]
        uses = []
        for i, j in zip(cycle, cycle[1:] + cycle[:1]):
            lo, hi = sorted((i, j))
            edge = site, lo, hi
            local[1][edge] = (((site, lo), -1), ((site, hi), 1))
            uses.append((edge, 1 if i < j else -1))
        local[2][key] = tuple(uses)
    local[3][site,] = tuple(shell)


def established(capture, table):
    """Supply original charts and disjoint interfaces without another search."""
    if table._capture is not capture:
        raise ValueError('complex requires the same result capture')
    evidence = capture.evidence
    ref = evidence.reference
    frame = Frame.from_evidence(evidence)
    expected = _catalogue(table, ref, frame.anchors, frame.lattice)
    pairs, walls = _partition(table, expected)
    local = tuple({} for _ in range(table.dimension + 1))
    owners = tuple(OwnerGeometry(g.local_vertices, capture.contact_tol)
                   for g in evidence.generators)
    for i, (site, g) in enumerate(zip(evidence.external_ids, evidence.generators)):
        if not g.computed:
            continue
        _support(table, i, owners, frame)
        for k in range(len(g.local_vertices)):
            local[0][site, k] = ()
        if table.dimension == 2:
            edges = tuple(b.vertices for b in g.boundaries)
            local[2][site,] = _planar_cycle(site, owners[i].integer_vertices, edges)
            for k, (a, b) in enumerate(edges):
                local[1][site, k] = (((site, a), -1), ((site, b), 1))
        else:
            _spatial(site, g, local, evidence.reporting_parity)
    return Charts(tuple(map(MappingProxyType, local)), pairs, walls,
                  tuple(owner.tau for owner in owners), frame, evidence.external_ids,
                  table._owner_index)
