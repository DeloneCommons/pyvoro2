"""ADR 0035: reciprocal-first, then complete one-sided observed attribution."""
from dataclasses import replace
from fractions import Fraction as F
from math import isfinite

from .contact_geometry import (
    OwnerGeometry, directed, dot, integral_vectors, observed_measure,
    plane_valid, sqrt_upper, sub, vector,
)
from .lattice_box import SearchIncomplete, WorkAllowance, enumerate_box
from .validation import require_optional_nonnegative_finite_real
from ..contacts import BoundaryAttribution, ContactBoundary, PhysicalWall

_WORK_LIMIT = 100000


class _SuccessfulRelations:
    """Bounded operation-local reuse of successful combined exact evaluations."""

    def __init__(self, limit):
        self.limit = limit
        self.relations = {}

    @staticmethod
    def _key(first, second, shift):
        if first < second:
            return (first, second, shift), False
        return (second, first, tuple(-x for x in shift)), True

    @staticmethod
    def _inverse(slots):
        if slots is None:
            return None
        inverse = [0]*len(slots)
        for i, j in enumerate(slots):
            inverse[j] = i
        return tuple(inverse)

    def get(self, first, second, shift):
        key, reverse = self._key(first, second, shift)
        if key not in self.relations:
            return False, None
        slots = self.relations[key]
        return True, self._inverse(slots) if reverse else slots

    def remember(self, first, second, shift, slots):
        if len(self.relations) < self.limit:
            key, reverse = self._key(first, second, shift)
            self.relations[key] = self._inverse(slots) if reverse else slots


def _eligible(evidence, owner, label):
    """Native seed semantics, independently of geometric candidate selection.

    container[_2d].hh seeds rectangular c.init; cell[_2d].cc labels xmin,
    xmax,ymin,ymax[,zmin,zmax] as -1..-2d on BOTH inactive and active axes.
    unitcell.cc cuts a non-neighbor cell; cell.cc's neighbor assignment resets
    its labels to zero. Thus full-periodic label zero can also denote self.
    """
    dim = len(evidence._periodic_axes)
    if 0 <= label < len(evidence.generators):
        if label == 0 and not hasattr(evidence.domain, 'bounds'):
            return tuple(sorted({0, owner}))
        return (label,)
    if -2 * dim <= label < 0 and hasattr(evidence.domain, 'bounds'):
        axis = (-label - 1) // 2
        if evidence._periodic_axes[axis]:
            return (owner,)
    return ()


def _wall(evidence, owner, boundary, geometry, anchor):
    label = boundary.native_label
    dim = len(evidence._periodic_axes)
    if not (-2 * dim <= label < 0 and hasattr(evidence.domain, 'bounds')):
        return None
    axis, side = divmod(-label - 1, 2)
    if evidence._periodic_axes[axis]:
        return None
    coordinate = evidence.domain.bounds[axis][side]
    sign = 2 * side - 1
    normal = tuple(F(sign if k == axis else 0) for k in range(dim))
    points = tuple(evidence.generators[owner].local_vertices[k]
                   for k in boundary.vertices)
    if plane_valid(geometry, points, normal, sign * (F(coordinate) - anchor[axis])):
        return PhysicalWall(axis, 'upper' if side else 'lower', coordinate)
    return None


def _translation(c, lattice):
    return tuple(sum(ci * row[k] for ci, row in zip(c, lattice))
                 for k in range(len(c)))


def _whole_match(first, second, connector, tolerance):
    """Whole reversed cyclic correspondence; retain a map only if unique."""
    n = len(first)
    if n != len(second):
        return False, None
    starts = range(n) if len(connector) == 3 else (n - 1,)
    matches = []
    scale, operands = integral_vectors((*first, *second, connector))
    first = operands[:n]
    second = tuple(tuple(x + d for x, d in zip(p, operands[-1]))
                   for p in operands[n:2*n])
    numerator, denominator = tolerance.as_integer_ratio()
    # Squared distances in this chart are integers; floor the exact bound.
    tol2 = (scale * numerator)**2 // denominator**2
    for start in starts:
        slots = tuple((start - k) % n for k in range(n))
        if all(sum((x-y)**2 for x, y in zip(first[k], second[j])) <= tol2
               for k, j in enumerate(slots)):
            matches.append(slots)
            if len(matches) == 2:
                return True, None
    return bool(matches), matches[0] if matches else None


def _local_box(points, difference, delta, tau):
    dim = len(difference)
    q = tuple(sum(p[k] for p in points) / len(points) for k in range(dim))
    # Upper bound on ||q|| gives a sound enclosing radicand even if very near
    # zero. A negative upper bound certifies exclusion; no normal is fitted.
    radicand = (sqrt_upper(dot(q, q)) + tau)**2 - delta
    if radicand < 0:
        return None
    radius = tau + sqrt_upper(radicand)
    return tuple((x - a - radius, x - a + radius) for x, a in zip(q, difference))


def attribute(evidence, contact_tol=None):
    """Consume already-owned evidence; never mutate it or rerun native compute."""
    contact_tol = require_optional_nonnegative_finite_real(
        contact_tol, name='contact_tol')
    reference = evidence.reference
    anchors = tuple(vector(a) for a in reference.anchors)
    lattice = tuple(vector(row) for row in reference.lattice)
    axes = reference.periodic_axes
    owners = tuple(OwnerGeometry(g.local_vertices, contact_tol)
                   for g in evidence.generators)
    powers = tuple(F(0) if g.radius is None else F(g.radius)**2
                   for g in evidence.generators)
    rows, data, by_owner = [], [], [[] for _ in owners]
    eligible = []
    for i, g in enumerate(evidence.generators):
        for boundary in g.boundaries:
            points = tuple(g.local_vertices[k] for k in boundary.vertices)
            measure = observed_measure(points)
            issues = []
            if not all(isfinite(x) for p in points for x in p):
                issues.append('invalid_geometry')
            elif len(points) < len(axes) or measure == 0:
                issues.append('degenerate_geometry')
            elif len(set(points)) != len(points):
                issues.append('invalid_geometry')
            elif not owners[i].valid:
                issues.append('invalid_owner_geometry')
            wall = None if issues else _wall(
                evidence, i, boundary, owners[i], anchors[i])
            candidates = _eligible(evidence, i, boundary.native_label)
            if not issues and wall is None and not candidates:
                is_wall_label = (-2 * len(axes) <= boundary.native_label < 0
                                 and hasattr(evidence.domain, 'bounds'))
                issues.append('invalid_wall' if is_wall_label else 'unknown_label')
            geometry_issues = bool(issues)
            if measure is None:
                issues.append('measure_unavailable')
            row = ContactBoundary((evidence.external_ids[i], boundary.ordinal),
                                  boundary.native_label, boundary.vertices,
                                  g.local_vertices, wall=wall, measure=measure,
                                  issues=tuple(issues))
            by_owner[i].append(len(rows))
            rows.append(row)
            data.append((i, tuple(vector(p)
                        for p in points) if not geometry_issues else ()))
            eligible.append(candidates if not geometry_issues and wall is None else ())

    # Endpoints search their own entire eligible universe. Storing only up to
    # two compatible relations is enough to demonstrate ambiguity. Cached
    # accepted pairs never short-circuit an endpoint's completeness requirement.
    relations, completed, work_counts, counterpart = [], [], [], []
    successful = _SuccessfulRelations(2*len(rows))
    for index, row in enumerate(rows):
        i, points = data[index]
        work = WorkAllowance(_WORK_LIMIT)
        found, complete, present = [], True, False
        try:
            for j in eligible[index]:
                for mate in by_owner[j]:
                    if mate == index or i not in _eligible(
                            evidence, j, rows[mate].native_label):
                        continue
                    present = True
                    work.charge()
                    if i not in eligible[mate]:
                        # Invalid observed counterparts are present and consume
                        # their probe, but cannot supply reciprocal evidence.
                        continue
                    opposite = data[mate][1]
                    tau = max(owners[i].tau, owners[j].tau)
                    difference = sub(anchors[j], anchors[i])
                    bounds = []
                    for k in range(len(axes)):
                        first = [p[k] for p in points]
                        second = [p[k] for p in opposite]
                        bmin = -difference[k] + min(first) - min(second)
                        bmax = -difference[k] + max(first) - max(second)
                        bounds.append((max(bmin, bmax) - tau, min(bmin, bmax) + tau))
                    for c in enumerate_box(lattice, axes, bounds, work):
                        if i == j and not any(c):
                            continue
                        # This candidate's probe/prefix charges precede lookup.
                        # A hit proves only this relation, not search completeness.
                        match, slots = successful.get(
                            row.occurrence, rows[mate].occurrence, c)
                        if not match:
                            d = tuple(a + b for a, b in zip(difference,
                                      _translation(c, lattice)))
                            if not directed(owners[i], points, d, powers[i]-powers[j]):
                                continue
                            if not directed(owners[j], opposite, tuple(-x for x in d),
                                            powers[j]-powers[i]):
                                continue
                            match, slots = _whole_match(points, opposite, d, tau)
                            if match:
                                successful.remember(
                                    row.occurrence, rows[mate].occurrence, c, slots)
                        if match:
                            found.append((mate, c, slots))
                            if len(found) == 2:
                                break
                    if len(found) == 2:
                        break
                if len(found) == 2:
                    complete = False  # demonstrated ambiguity, no uniqueness claim
                    break
        except SearchIncomplete:
            complete = False
            rows[index] = replace(row, issues=row.issues + ('reciprocal_incomplete',))
        relations.append(found)
        completed.append(complete)
        work_counts.append(work.used)
        counterpart.append(present)

    offsets = {}

    def identified(index, j, c, reciprocal=None, slots=None):
        i, _ = data[index]
        if (i, j) not in offsets:
            try:
                offsets[i, j] = reference.shift_offset(i, j)
            except ValueError:
                offsets[i, j] = None
        offset = offsets[i, j]
        effective = None if offset is None else tuple(x + y for x, y in zip(c, offset))
        row = rows[index]
        issues = row.issues + (('effective_unavailable',) if effective is None else ())
        rows[index] = replace(row, adjacent_cell=evidence.external_ids[j],
                              anchor_shift=c, effective_shift=effective,
                              reciprocal=reciprocal, slot_map=slots, issues=issues)

    for index, matches in enumerate(relations):
        if not completed[index] or len(matches) != 1:
            continue
        mate, c, slots = matches[0]
        reverse = relations[mate]
        if (completed[mate] and len(reverse) == 1 and reverse[0][0] == index
                and reverse[0][1] == tuple(-v for v in c)):
            identified(index, data[mate][0], c, rows[mate].occurrence, slots)

    for index, row in enumerate(rows):
        work = WorkAllowance(_WORK_LIMIT)
        if eligible[index] and row.anchor_shift is None:
            i, points = data[index]
            found, complete = [], True
            issues = list(row.issues)
            if len(relations[index]) > 1:
                issues.append('reciprocal_ambiguous')
            elif not completed[index]:
                pass  # The exhausted endpoint already carries its reason.
            elif relations[index]:
                mate = relations[index][0][0]
                issues.append('reciprocal_ambiguous' if len(relations[mate]) > 1
                              else 'reciprocal_incomplete')
            else:
                issues.append('incompatible_counterpart' if counterpart[index]
                              else 'missing_counterpart')
            try:
                for j in eligible[index]:
                    work.charge()
                    difference = sub(anchors[j], anchors[i])
                    delta = powers[i] - powers[j]
                    bounds = _local_box(points, difference, delta, owners[i].tau)
                    if bounds is None:
                        continue
                    for c in enumerate_box(lattice, axes, bounds, work):
                        if i == j and not any(c):
                            continue
                        d = tuple(a + b for a, b in zip(difference,
                                  _translation(c, lattice)))
                        if directed(owners[i], points, d, delta):
                            found.append((j, c))
                            if len(found) == 2:
                                break
                    if len(found) == 2:
                        complete = False
                        break
            except SearchIncomplete:
                complete = False
                issues.append('local_incomplete')
            if len(found) > 1:
                issues.append('ambiguous_identity')
            elif not found and complete:
                issues.append('no_compatible_identity')
            rows[index] = replace(row, issues=tuple(issues))
            if complete and len(found) == 1:
                identified(index, *found[0])
        rows[index] = replace(rows[index], search_work=(work_counts[index], work.used))
    directed_groups = {}
    for index, row in enumerate(rows):
        if row.wall is None and row.anchor_shift is not None:
            key = row.occurrence[0], row.adjacent_cell, row.anchor_shift
            directed_groups.setdefault(key, []).append(index)
    for group in directed_groups.values():
        if len(group) > 1:
            for index in group:
                row = rows[index]
                rows[index] = replace(
                    row, issues=row.issues + ('duplicate_directed_identity',))
    return BoundaryAttribution(tuple(rows), evidence)


def project_contacts(cells, contacts):
    """Disposable raw annotations referring to the authoritative immutable rows.

    Call after external ID remapping/reporting. Original occurrence ordinals do
    not depend on later raw mutation; no identity is recovered from annotations.
    """
    kind = 'edges' if contacts.dimension == 2 else 'faces'
    by_id = {}
    for row in contacts:
        by_id.setdefault(row.occurrence[0], {})[row.occurrence[1]] = row
    for cell in cells:
        if cell.get(kind):
            cell['_contacts'] = contacts
        for ordinal, boundary in enumerate(cell.get(kind, ())):
            row = by_id[cell['id']][ordinal]
            boundary['attribution'] = row
            boundary['native_label'] = row.native_label
            boundary['adjacent_cell'] = (row.native_label if row.wall else
                                         row.adjacent_cell)
            boundary['adjacent_shift'] = row.anchor_shift
