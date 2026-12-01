"""Native and independently controlled evidence for unified attribution."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
import pickle

import pytest

from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal.native_evidence import NativeBoundary, _ArraySnapshot
from test_native_evidence import VARIANTS, setup_case


@pytest.mark.parametrize('dim,kind,mask', VARIANTS)
@pytest.mark.parametrize('representation', ['standard', 'weights', 'radii'])
def test_attribution_matrix(dim, kind, mask, representation):
    api, domain, points = setup_case(dim, kind, mask)
    points[0, 0] += 1 / 32
    power = {} if representation == 'standard' else {
        'mode': 'power', representation: [1 / 1024, 2 / 1024, 0.]}
    _, evidence = api._compute_with_native_evidence(points, domain=domain, **power)
    table = engine.attribute(evidence)
    table.require_complete(reference='anchor')
    table.require_complete(reference='effective')
    for row in table:
        if row.wall:
            assert not evidence.reference.periodic_axes[row.wall.axis]
            assert row.adjacent_cell is row.anchor_shift is row.reciprocal is None
        else:
            assert row.adjacent_cell is not None
            assert row.anchor_shift is not None
            assert row.measure > 0
            assert all(active or c == 0 for active, c in
                       zip(evidence.reference.periodic_axes, row.anchor_shift))
            if row.reciprocal is not None:
                mate = table[row.reciprocal]
                assert mate.reciprocal == row.occurrence
                assert mate.anchor_shift == tuple(-v for v in row.anchor_shift)
                assert mate.effective_shift == tuple(-v for v in row.effective_shift)
    assert len(table.rows) == sum(len(g.boundaries) for g in evidence.generators)


def square_evidence():
    api, domain, _ = setup_case(2, 'box', (False, False))
    _, evidence = api._compute_with_native_evidence(
        [[.25, .5], [.75, .5]], domain=domain)
    return evidence


def test_one_sided_missing_counterpart_preserves_identity():
    ev = square_evidence()
    second = replace(ev.generators[1], computed=False, boundaries=(), local_vertices=())
    table = engine.attribute(replace(ev, generators=(ev.generators[0], second)))
    row = next(r for r in table if r.adjacent_cell == 1)
    assert row.anchor_shift == (0, 0) and row.reciprocal is None
    assert 'missing_counterpart' in row.issues
    assert table.is_complete(reference='effective')
    assert not table.is_complete(reference='effective', reciprocal=True)


def test_incompatible_counterpart_and_unequal_subdivision_are_not_missing():
    api, domain, _ = setup_case(3, 'box', (False,) * 3)
    _, ev = api._compute_with_native_evidence(
        [[.25, .5, .5], [.75, .5, .5]], domain=domain)
    g = ev.generators[1]
    face = next(b for b in g.boundaries if b.native_label == 0)
    points = g.local_vertices
    midpoint = tuple((a + b) / 2 for a, b in zip(points[face.vertices[0]],
                                                 points[face.vertices[1]]))
    replaced_face = replace(face, vertices=(
        face.vertices[0], len(points)) + face.vertices[1:])
    g = replace(g, local_vertices=points + (midpoint,),
                boundaries=tuple(replaced_face if b == face else b
                                 for b in g.boundaries))
    table = engine.attribute(replace(ev, generators=(ev.generators[0], g)))
    pair = [r for r in table if r.adjacent_cell is not None]
    assert len(pair) == 2
    assert all(r.reciprocal is None and 'incompatible_counterpart' in r.issues
               for r in pair)
    table.require_complete(reference='anchor')


def test_duplicate_mates_block_reciprocal_uniqueness_but_not_local_identity():
    ev = square_evidence()
    g = ev.generators[1]
    mate = next(b for b in g.boundaries if b.native_label == 0)
    g = replace(g, boundaries=g.boundaries +
                (replace(mate, ordinal=len(g.boundaries)),))
    table = engine.attribute(replace(ev, generators=(ev.generators[0], g)))
    contacts = [r for r in table if r.adjacent_cell is not None]
    assert len(contacts) == 3
    assert all(r.reciprocal is None for r in contacts)
    assert len(table.keys(reference='anchor')) == 1
    table.require_complete(reference='anchor')


def test_exhaustion_and_unknown_labels_preserve_unrelated_completed_rows(monkeypatch):
    ev = square_evidence()
    monkeypatch.setattr(engine, '_WORK_LIMIT', 0)
    table = engine.attribute(ev)
    assert all(r.wall or 'local_incomplete' in r.issues for r in table)
    assert not table.is_complete(reference='anchor')
    monkeypatch.setattr(engine, '_WORK_LIMIT', 100000)
    g = ev.generators[0]
    bad = replace(g.boundaries[0], native_label=921)
    g = replace(g, boundaries=(bad,) + g.boundaries[1:])
    table = engine.attribute(replace(ev, generators=(g, ev.generators[1])))
    assert 'unknown_label' in table[(0, 0)].issues
    assert any(r.wall for r in table)


def test_anchor_survives_failed_effective_transport_and_ownership():
    ev = square_evidence()
    arrays = list(ev._reference_arrays)
    submitted = ev.reference.submitted.copy()
    submitted[1, 0] += .125  # nonperiodic relative mismatch
    arrays[0] = _ArraySnapshot.capture(submitted)
    table = engine.attribute(replace(ev, _reference_arrays=tuple(arrays)))
    assert table.is_complete(reference='anchor', reciprocal=True)
    assert not table.is_complete(reference='effective')
    row = next(r for r in table if r.adjacent_cell == 1)
    assert row.reciprocal is not None and row.effective_shift is None
    assert 'effective_unavailable' in row.issues
    for copy in (deepcopy(table), pickle.loads(pickle.dumps(table))):
        assert copy.keys(reference='anchor') == table.keys(reference='anchor')
        assert copy.for_cell(0) == table.for_cell(0)
    with pytest.raises((AttributeError, TypeError)):
        row.anchor_shift = (9, 0)


def test_exact_degenerate_row_blocks_coverage_without_dropping_positives():
    ev = square_evidence()
    g = ev.generators[0]
    bad = NativeBoundary(len(g.boundaries), (0, 0), 1)
    table = engine.attribute(replace(ev, generators=(
        replace(g, boundaries=g.boundaries + (bad,)), ev.generators[1])))
    assert table.keys(reference='effective') == ((0, 1, (0, 0)),)
    assert 'degenerate_geometry' in table[(0, len(g.boundaries))].issues
    assert not table.is_complete(reference='anchor')


@pytest.mark.parametrize('dim', [2, 3])
def test_single_site_rectangular_self_images_and_walls(dim):
    for mask in product((False, True), repeat=dim):
        api, domain, _ = setup_case(dim, 'rectangle', mask)
        _, ev = api._compute_with_native_evidence([[.5] * dim], domain=domain)
        table = engine.attribute(ev, contact_tol=0)
        table.require_complete(reference='effective', reciprocal=True)
        assert len(table.keys(reference='anchor')) == sum(mask)
        assert sum(r.wall is not None for r in table) == 2 * (dim - sum(mask))
        assert all(r.wall or any(r.anchor_shift) for r in table)


def test_compatible_mates_with_ambiguous_endpoint_are_not_incompatible():
    ev = square_evidence()
    g = ev.generators[1]
    mate = next(b for b in g.boundaries if b.native_label == 0)
    g = replace(g, boundaries=g.boundaries + (replace(mate, ordinal=8),))
    table = engine.attribute(replace(ev, generators=(ev.generators[0], g)))
    rows = [r for r in table if r.adjacent_cell is not None]
    assert all('reciprocal_ambiguous' in r.issues for r in rows)
    assert all('incompatible_counterpart' not in r.issues for r in rows)


def test_reciprocal_identity_is_independent_of_occurrence_enumeration_order():
    evidence = square_evidence()
    reversed_evidence = replace(evidence, generators=tuple(
        replace(g, boundaries=g.boundaries[::-1]) for g in evidence.generators))

    def identities(table):
        return {r.occurrence: (r.adjacent_cell, r.anchor_shift, r.effective_shift,
                               r.reciprocal, r.slot_map, r.issues) for r in table}

    assert identities(engine.attribute(evidence)) == identities(
        engine.attribute(reversed_evidence))


def test_one_exhausted_relation_preserves_unrelated_completed_pairs(monkeypatch):
    from pyvoro2.planar import api
    from pyvoro2.planar import Box
    _, evidence = api._compute_with_native_evidence(
        [[.125, .5], [.375, .5], [.625, .5], [.875, .5]],
        domain=Box(((0., 1.),)*2))
    generators = list(evidence.generators)
    g = generators[1]
    invalid = tuple(NativeBoundary(20+k, (0, 0), 0) for k in range(10))
    generators[1] = replace(g, boundaries=g.boundaries+invalid)
    monkeypatch.setattr(engine, '_WORK_LIMIT', 4)
    table = engine.attribute(replace(evidence, generators=tuple(generators)))
    limited = next(r for r in table.for_cell(0) if r.adjacent_cell == 1)
    assert 'reciprocal_incomplete' in limited.issues
    assert limited.reciprocal is None and limited.anchor_shift == (0, 0)
    unaffected = next(r for r in table.for_cell(2) if r.adjacent_cell == 3)
    assert unaffected.reciprocal is not None
    assert table[unaffected.reciprocal].reciprocal == unaffected.occurrence


@pytest.mark.parametrize('different_geometry', [False, True])
def test_same_direction_multiplicity_is_explicit_without_invalidating_identity(
        different_geometry):
    ev = square_evidence()
    g, neighbor = ev.generators
    original = next(b for b in g.boundaries if b.native_label == 1)
    duplicate = replace(original, ordinal=99)
    if different_geometry:
        a, b = [g.local_vertices[k] for k in original.vertices]
        extra = tuple(tuple(x+t*(y-x) for x, y in zip(a, b)) for t in (.25, .75))
        duplicate = replace(duplicate, vertices=(len(g.local_vertices),
                                                 len(g.local_vertices)+1))
        g = replace(g, local_vertices=g.local_vertices+extra)
    g = replace(g, boundaries=g.boundaries+(duplicate,))
    neighbor = replace(neighbor, computed=False, boundaries=(), local_vertices=())
    table = engine.attribute(replace(ev, generators=(g, neighbor)))
    rows = [r for r in table if r.adjacent_cell == 1]
    assert len(rows) == 2
    assert all('duplicate_directed_identity' in r.issues for r in rows)
    assert all('missing_counterpart' in r.issues for r in rows)
    assert all(r.anchor_shift == (0, 0) for r in rows)
    assert (rows[0].measure != rows[1].measure) is different_geometry
    assert table.keys(reference='effective') == ((0, 1, (0, 0)),)
    table.require_complete(reference='effective')
    assert all('duplicate_directed_identity' not in r.issues for r in table if r.wall)


def test_reversal_other_images_and_walls_are_not_directed_duplicates():
    for dim in (2, 3):
        api, domain, _ = setup_case(dim, 'rectangle', (True,)*dim)
        _, ev = api._compute_with_native_evidence([[.5]*dim], domain=domain)
        assert all('duplicate_directed_identity' not in row.issues
                   for row in engine.attribute(ev))
    assert all('duplicate_directed_identity' not in row.issues
               for row in engine.attribute(square_evidence()))
