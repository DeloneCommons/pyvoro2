"""Discriminating retained-capture controls from the G1p-D0 research fixtures."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import pyvoro2 as pv
import pyvoro2.api as api
from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal.native_evidence import (
    NativeBoundary, NativeGenerator, _ArraySnapshot,
)
from test_contacts import square_evidence


def spatial_pair(halfwidth, crossed=False):
    _, template = api._compute_with_native_evidence(
        [[.25, .5, .5], [.75, .5, .5]], domain=pv.Box(((0., 1.),)*3))
    arrays = list(template._reference_arrays)
    arrays[0] = arrays[3] = _ArraySnapshot.capture([[0., 0., 0.], [1., 0., 0.]])
    vertices = tuple(product((-.5, .5), (-halfwidth, halfwidth),
                             (-halfwidth, halfwidth)))
    slots = ((4, 5, 6, 7), (0, 2, 1, 3)) if crossed else ((4, 5, 7, 6), (0, 2, 3, 1))
    generators = tuple(NativeGenerator(i, None, True, vertices,
                                       (NativeBoundary(0, seq, 1-i),))
                       for i, seq in enumerate(slots))
    return replace(template, generators=generators, _reference_arrays=tuple(arrays))


@pytest.mark.parametrize('exponent', [-600, 550])
def test_positive_unrepresentable_area_keeps_identity(exponent):
    table = engine.attribute(spatial_pair(2.**exponent), contact_tol=0)
    table.require_complete(reference='effective', reciprocal=True)
    assert all(row.measure is None and row.issues == ('measure_unavailable',)
               for row in table)
    assert all(row.anchor_shift == (0, 0, 0) for row in table)


def test_zero_vector_area_is_degenerate_even_with_distinct_vertices():
    table = engine.attribute(spatial_pair(1., crossed=True), contact_tol=0)
    assert all(row.measure == 0 and 'degenerate_geometry' in row.issues
               and row.anchor_shift is None for row in table)
    assert not table.is_complete(reference='anchor')


@pytest.mark.parametrize('tolerance', [0., 2.**-8])
def test_mutually_unique_mate_need_not_have_unique_slots(tolerance):
    table = engine.attribute(spatial_pair(2.**-10), contact_tol=tolerance)
    table.require_complete(reference='effective', reciprocal=True)
    for row in table:
        assert row.reciprocal == (1-row.occurrence[0], 0)
        assert (row.slot_map is None) == bool(tolerance)


def test_reflected_triclinic_zero_seed_retains_self_and_owner_zero_alternatives():
    basis = np.array([[1., 0., 0.], [.25, 1., 0.], [.125, .25, -1.]])
    points = np.array([[.25, .5, .5], [.5, .5, .5]]) @ basis
    _, evidence = api._compute_with_native_evidence(
        points, domain=pv.PeriodicCell(basis))
    owner = evidence.generators[1]
    seed = next(b for b in owner.boundaries if b.native_label == 1)
    owner = replace(owner, boundaries=tuple(replace(b, native_label=0) if b == seed
                                            else b for b in owner.boundaries))
    changed = replace(evidence, generators=(evidence.generators[0], owner))
    original, table = engine.attribute(evidence), engine.attribute(changed)
    assert evidence.reporting_parity == -1
    for a, b in zip(original, table):
        assert (a.adjacent_cell, a.anchor_shift, a.effective_shift) == (
            b.adjacent_cell, b.anchor_shift, b.effective_shift)
    assert {r.adjacent_cell for r in table.for_cell(1) if r.native_label == 0} == {0, 1}


@pytest.mark.parametrize('invalid', ['rank', 'nonfinite'])
def test_invalid_owner_geometry_preserves_original_occurrences(invalid):
    evidence = square_evidence()
    owner = evidence.generators[0]
    vertices = tuple((x, 0. if invalid == 'rank' else float('inf'))
                     for x, y in owner.local_vertices)
    owner = replace(owner, local_vertices=vertices)
    table = engine.attribute(replace(
        evidence, generators=(owner, evidence.generators[1])))
    assert [r.occurrence for r in table.for_cell(0)] == [
        (0, b.ordinal) for b in owner.boundaries]
    assert all(r.anchor_shift is None for r in table.for_cell(0))
    assert not table.is_complete(reference='anchor')
