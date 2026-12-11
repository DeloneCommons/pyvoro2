"""ADR 0035: reciprocal-first, then complete one-sided observed attribution."""
from dataclasses import replace
from fractions import Fraction as F
from math import isfinite, lcm

from .contact_geometry import (
    OwnerGeometry, PreparedBoundary, directed, dot, integral_vectors, observed_measure,
    observed_measure_squared, plane_valid, sqrt_upper, sub, vector,
)
from .native_evidence import ContactCapture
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


def _wall(evidence, boundary, geometry, anchor, points):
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
    if plane_valid(geometry, points, normal, sign * (F(coordinate) - anchor[axis])):
        return PhysicalWall(axis, 'upper' if side else 'lower', coordinate)
    return None


def _translation(c, lattice):
    return tuple(sum(ci * row[k] for ci, row in zip(c, lattice))
                 for k in range(len(c)))


def _whole_match(first, second, connector, tolerance):
    """Whole reversed cyclic correspondence; retain a map only if unique."""
    if isinstance(first, PreparedBoundary) and isinstance(second, PreparedBoundary):
        if len(first.integer_vertices) != len(second.integer_vertices):
            return False, None
        first_scale, first = first.aligned
        second_scale, second = second.aligned
        scale, (displacement,) = integral_vectors(
            (connector,), lcm(first_scale, second_scale))
        factor = scale // first_scale
        if factor != 1:
            first = tuple(tuple(x * factor for x in p) for p in first)
        factor = scale // second_scale
        second = tuple(tuple(x * factor + d for x, d in zip(p, displacement))
                       for p in second)
    else:
        if len(first) != len(second):
            return False, None
        scale, operands = integral_vectors((*first, *second, connector))
        n = len(first)
        first = operands[:n]
        second = tuple(tuple(x + d for x, d in zip(p, operands[-1]))
                       for p in operands[n:2*n])
    n = len(first)
    starts = range(n) if len(connector) == 3 else (n - 1,)
    matches = []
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


def attribute(evidence, contact_tol=None, *,
              products=frozenset({'identity', 'reciprocal', 'measures'}),
              _capture=None, _previous=None):
    """Consume already-owned evidence; never mutate it or rerun native compute."""
    contact_tol = require_optional_nonnegative_finite_real(
        contact_tol, name='contact_tol')
    capture = _capture or ContactCapture(evidence, contact_tol)
    measures = 'measures' in products
    if 'identity' not in products:
        rows = tuple(ContactBoundary(
            (evidence.external_ids[i], b.ordinal), b.native_label, b.vertices,
            g.local_vertices, measure=(value := observed_measure(tuple(
                g.local_vertices[k] for k in b.vertices))),
            issues=('measure_unavailable',) if value is None else ())
            for i, g in enumerate(evidence.generators) for b in g.boundaries)
        return BoundaryAttribution(rows, capture, products)
    if _previous is not None and products - _previous.products == {'measures'}:
        rows = tuple(replace(
            row, measure=(value := observed_measure(row.local_vertices)),
            issues=_measure_issues(row.issues, value)) for row in _previous)
        return BoundaryAttribution(rows, capture, products)
    reference = evidence.reference
    anchors = tuple(vector(a) for a in reference.anchors)
    lattice = tuple(vector(row) for row in reference.lattice)
    axes = reference.periodic_axes
    finite_identity = not any(axes) and 'reciprocal' not in products
    owners = tuple(OwnerGeometry(g.local_vertices, contact_tol)
                   for g in evidence.generators)
    powers = tuple(F(0) if g.radius is None else F(g.radius)**2
                   for g in evidence.generators)
    rows, data = [], []
    # Raw eligibility includes invalid observations. Preserve encounter order
    # and charge their probes even though they cannot establish a relation.
    counterparts = None if finite_identity else [{} for _ in owners]
    eligible = []
    for i, g in enumerate(evidence.generators):
        for boundary in g.boundaries:
            points = tuple(g.local_vertices[k] for k in boundary.vertices)
            if measures:
                occurrence = evidence.external_ids[i], boundary.ordinal
                measure = (_previous[occurrence].measure
                           if _previous is not None and 'measures' in _previous.products
                           else observed_measure(points))
                zero = measure == 0
            else:
                measure = None
                squared = observed_measure_squared(points)
                zero = squared is not None and squared[0] == 0
            issues = []
            if not all(isfinite(x) for p in points for x in p):
                issues.append('invalid_geometry')
            elif len(points) < len(axes) or zero:
                issues.append('degenerate_geometry')
            elif len(set(points)) != len(points):
                issues.append('invalid_geometry')
            elif not owners[i].valid:
                issues.append('invalid_owner_geometry')
            prepared = (None if issues else
                        PreparedBoundary.from_owner(owners[i], boundary.vertices))
            wall = None if issues else _wall(
                evidence, boundary, owners[i], anchors[i], prepared)
            candidates = _eligible(evidence, i, boundary.native_label)
            if counterparts is not None:
                for source in candidates:
                    counterparts[i].setdefault(source, []).append(len(rows))
            if not issues and wall is None and not candidates:
                is_wall_label = (-2 * len(axes) <= boundary.native_label < 0
                                 and hasattr(evidence.domain, 'bounds'))
                issues.append('invalid_wall' if is_wall_label else 'unknown_label')
            geometry_issues = bool(issues)
            if measures and measure is None:
                issues.append('measure_unavailable')
            row = ContactBoundary((evidence.external_ids[i], boundary.ordinal),
                                  boundary.native_label, boundary.vertices,
                                  g.local_vertices, wall=wall, measure=measure,
                                  issues=tuple(issues))
            rows.append(row)
            data.append((i, prepared if not geometry_issues else None))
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
            for j in (() if finite_identity else eligible[index]):
                for mate in counterparts[j].get(i, ()):
                    if mate == index:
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
                        first = points.extents[k]
                        second = opposite.extents[k]
                        bmin = -difference[k] + first[0] - second[0]
                        bmax = -difference[k] + first[1] - second[1]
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
            if finite_identity:
                pass
            elif len(relations[index]) > 1:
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
                    if finite_identity:
                        # One owner probe proves the complete singleton c=0
                        # universe. There are no integer-prefix extensions.
                        candidates = ((0,) * len(axes),)
                    else:
                        bounds = _local_box(points.exact_vertices, difference,
                                            delta, owners[i].tau)
                        if bounds is None:
                            continue
                        candidates = enumerate_box(lattice, axes, bounds, work)
                    for c in candidates:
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
    if _previous is not None:
        rows = [_preserve_identity(old, new)
                for old, new in zip(_previous.rows, rows)]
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
    if 'reciprocal' not in products:
        # Joint search is private identity evidence. An omitted correspondence
        # product is not a missing public mate. Keep actual exhaustion reasons.
        omitted = {'missing_counterpart', 'incompatible_counterpart',
                   'reciprocal_ambiguous'}
        rows = [replace(row, reciprocal=None, slot_map=None,
                        issues=tuple(x for x in row.issues if x not in omitted))
                for row in rows]
    return BoundaryAttribution(tuple(rows), capture, products)


def _measure_issues(issues, value):
    # P2 places the independent scalar failure after geometry classification
    # and before search/reference issues. Preserve that order on deferred work.
    geometry = {'invalid_geometry', 'degenerate_geometry', 'invalid_owner_geometry',
                'invalid_wall', 'unknown_label'}
    split = next((i for i, issue in enumerate(issues) if issue not in geometry),
                 len(issues))
    return issues[:split] + (('measure_unavailable',)
                             if value is None else ()) + issues[split:]


def _preserve_identity(old, new):
    if old.occurrence != new.occurrence:
        raise RuntimeError('contact derivation changed original occurrence membership')
    for name in ('adjacent_cell', 'anchor_shift', 'effective_shift', 'wall'):
        established, derived = getattr(old, name), getattr(new, name)
        if established is not None:
            if derived is not None and established != derived:
                raise RuntimeError(
                    f'contact derivation conflicts with established {name}')
            if derived is None:
                new = replace(new, **{name: established})
    if new.wall is not None and any(getattr(new, name) is not None for name in (
            'adjacent_cell', 'anchor_shift', 'effective_shift')):
        raise RuntimeError(
            'contact derivation conflicts between wall and intercell identity')
    if (old.anchor_shift is not None and new.effective_shift is None
            and 'effective_unavailable' in old.issues
            and 'effective_unavailable' not in new.issues):
        new = replace(new, issues=new.issues + ('effective_unavailable',))
    return new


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


def project_contacts(cells, contacts):
    """Fixed terminal projection for raw-only compute and inverse cell returns.

    Join bound original occurrences, never the exposed list order. Structured
    results and subsequent derivation do not call this compatibility projector.
    """
    from .boundary_association import BoundaryAssociation, unpack_cells

    cells, _ = unpack_cells(cells, contacts)
    association = BoundaryAssociation(contacts)
    kind = 'edges' if contacts.dimension == 2 else 'faces'
    for cell in cells:
        rows = [(boundary, association.resolve(cell, boundary)[1])
                for boundary in cell.get(kind, ())]
        if rows:
            cell['_contacts'] = contacts
        for boundary, row in rows:
            if row is None:
                raise ValueError('cannot project detached boundary attribution')
            boundary['attribution'] = row
            boundary['adjacent_cell'] = (row.native_label if row.wall else
                                         row.adjacent_cell)
            boundary['adjacent_shift'] = row.anchor_shift
