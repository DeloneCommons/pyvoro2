"""Exact occurrence transport and translated incidence in dimensions two and three."""
from collections import defaultdict
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

from .complex_geometry import add, neg
from .complex_input import ComplexIssue, Refusal, refuse
from .contact_geometry import sub


class Member(NamedTuple):
    key: tuple
    potential: tuple
    sign: int


class Use(NamedTuple):
    child: int
    shift: tuple
    sign: int


@dataclass(frozen=True, slots=True)
class Layer:
    """One store of uses. Only lower ranks have occurrence groups and keys."""
    groups: tuple
    boundaries: tuple
    child_count: int
    index: MappingProxyType = field(init=False, repr=False)
    reverse: tuple = field(init=False, repr=False)

    def __post_init__(self):
        index = {m.key: (i, m) for i, group in enumerate(self.groups) for m in group}
        reverse = [[] for _ in range(self.child_count)]
        for parent, uses in enumerate(self.boundaries):
            for ordinal, use in enumerate(uses):
                reverse[use.child].append((parent, ordinal))
        object.__setattr__(self, 'index', MappingProxyType(index))
        object.__setattr__(self, 'reverse', tuple(map(tuple, reverse)))

    def __reduce__(self):
        return type(self), (self.groups, self.boundaries, self.child_count)


def _relations(charts):
    d = len(charts.local) - 1
    relations = [[] for _ in range(d)]
    for a, b, shift, slots in charts.pairs:
        relations[d-1].append((a, b, shift, -1))
        for i, j in slots:
            relations[0].append(((a[0], i), (b[0], j), shift, 1))
        if d == 3:
            for (i, j), (k, l) in zip(slots, slots[1:] + slots[:1]):
                first = a[0], min(i, k), max(i, k)
                second = b[0], min(j, l), max(j, l)
                sign = 1 if (i < k) == (j < l) else -1
                relations[1].append((first, second, shift, sign))
    return relations


def _conflict(parent, a, b, expected, actual, role):
    def path(key):
        branch = [key]
        while key in parent:
            key = parent[key]
            branch.append(key)
        return branch

    left, right = path(a), path(b)
    while len(left) > 1 and len(right) > 1 and left[-2] == right[-2]:
        left.pop()
        right.pop()
    cycle = tuple(left[::-1] + right)
    if expected.potential != actual.potential:
        code = 'translation_cycle'
        residual = sub(actual.potential, expected.potential)
    else:
        code = 'orientation_cycle'
        residual = -1
    raise Refusal(ComplexIssue(code, 'Inconsistent occurrence transport', cycle,
                               (role,) * len(cycle), residual))


def _solve(keys, relations, zero, role, owner_index):
    def order(key):
        # Choose the gauge by input row. Keep the original key on every member.
        return (owner_index[key[0]], *key[1:])

    graph = defaultdict(list)
    for a, b, shift, sign in relations:
        graph[a].append((b, shift, sign))
        graph[b].append((a, neg(shift), sign))

    seen = {}
    for root in sorted(keys, key=order):
        if root in seen:
            continue
        seen[root] = Member(root, zero, 1)
        parent = {}
        group = [seen[root]]
        for m in group:
            for key, shift, sign in graph.get(m.key, ()):
                other = Member(key, sub(m.potential, shift), m.sign * sign)
                if key not in seen:
                    parent[key] = m.key
                    seen[key] = other
                    group.append(other)
                elif seen[key] != other:
                    _conflict(parent, m.key, key, other, seen[key], role)
        yield tuple(sorted(group, key=lambda m: order(m.key)))


def _uses(chart, children):
    uses = []
    for key, sign in chart:
        i, member = children.index[key]
        uses.append(Use(i, member.potential, sign * member.sign))
    return tuple(uses)


def _reconstruct(charts, layers):
    """Expand from each representative into every original owner's lift."""
    d = len(layers) - 1
    for rank in range(1, d+1):
        layer, children = layers[rank], layers[rank-1]
        role = 'cell' if rank == d else ('edge' if rank == 1 else 'face')
        for key, chart in charts.local[rank].items():
            if rank == d:
                actual = layer.boundaries[charts.index[key[0]]]
            else:
                i, m = layer.index[key]
                row = layer.boundaries[i]
                actual = tuple(Use(u.child, add(m.potential, u.shift), m.sign*u.sign)
                               for u in row[::m.sign])
            expected = _uses(chart, children)
            if actual == expected:
                continue
            # The least original corner can differ on the mate. Retain
            # multiplicity even if a use has more than one possible start.
            if role != 'face' or not any(
                    actual[k:] + actual[:k] == expected
                    for k, u in enumerate(actual) if u == expected[0]):
                refuse('attachment_mismatch', 'Cannot reconstruct original boundary',
                       key, role)

    # Original top uses have just been checked against the stored rows.
    for a, b, shift, _ in charts.pairs:
        i, first = layers[d-1].index[a]
        j, second = layers[d-1].index[b]
        if (i != j or first.sign != -second.sign
                or sub(first.potential, second.potential) != shift):
            refuse('attachment_mismatch', 'Inconsistent opposite side',
                   a, 'boundary', b)

    for i, cycle in enumerate(layers[2].boundaries):
        for previous, current in zip(cycle[-1:] + cycle[:-1], cycle):
            end = layers[1].boundaries[previous.child][int(previous.sign > 0)]
            start = layers[1].boundaries[current.child][int(current.sign < 0)]
            if (end.child != start.child or
                    add(previous.shift, end.shift) != add(current.shift, start.shift)):
                key = layers[2].groups[i][0].key if d == 3 else (charts.site_ids[i],)
                refuse('attachment_mismatch', 'Open lifted walk',
                       key, 'face' if d == 3 else 'cell')


def _check_squared(layers, site_ids):
    for rank in range(2, len(layers)):
        for i, row in enumerate(layers[rank].boundaries):
            coefficients = defaultdict(int)
            for u in row:
                for v in layers[rank-1].boundaries[u.child]:
                    coefficients[v.child, add(u.shift, v.shift)] += u.sign * v.sign
            for (child, shift), total in coefficients.items():
                if total:
                    top = rank == len(layers)-1
                    key = (site_ids[i],) if top else layers[rank].groups[i][0].key
                    lower = layers[rank-2].groups[child][0].key
                    refuse('boundary_squared', 'Uncancelled translated boundary', key,
                           'cell' if top else 'face', (lower, shift, total))


def assemble(charts):
    """Quotient local incidence, retaining repeated attachments and winding."""
    d = len(charts.local) - 1
    layers = []
    for rank, relations in enumerate(_relations(charts)):
        local = charts.local[rank]
        role = ('vertex', 'edge', 'face')[rank]
        groups = tuple(_solve(local, relations, (0,) * d, role, charts.index))
        children = layers[-1] if rank else None
        rows = tuple(_uses(local[group[0].key], children) for group in groups)
        layers.append(Layer(groups, rows, len(children.groups) if rank else 0))
    # Top IDs are input rows, including sites without a chart. There is no
    # quotient to solve or second numbering to translate on reverse lookup.
    top_rows = [()] * len(charts.site_ids)
    for (site,), chart in charts.local[d].items():
        top_rows[charts.index[site]] = _uses(chart, layers[-1])
    layers.append(Layer((), tuple(top_rows), len(layers[-1].groups)))
    _reconstruct(charts, layers)
    _check_squared(layers, charts.site_ids)
    return tuple(layers)
