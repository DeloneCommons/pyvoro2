"""Analytic crystals, source incompleteness and adversarial captured evidence."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal.native_evidence import (
    NativeBoundary,
    NativeGenerator,
    _ArraySnapshot,
)
from test_contacts import square_evidence


def roots_evidence(mate=True):
    # Plane x=2: D^2-4D+3=0 has TWO outward positive roots 1 and 3.
    ev = square_evidence()
    gi = NativeGenerator(0, 2., True, ((1., 0.), (2., 0.), (2., 1.), (1., 1.)),
                         (NativeBoundary(0, (1, 2), 1),))
    gj = NativeGenerator(1, 1., mate,
                         ((1., 0.), (2., 0.), (2., 1.), (1., 1.)) if mate else (),
                         (NativeBoundary(0, (3, 0), 0),) if mate else ())
    arrays = list(ev._reference_arrays)
    arrays[0] = arrays[3] = _ArraySnapshot.capture([[0., 0.], [1., 0.]])
    arrays[2] = _ArraySnapshot.capture([[2., 0.], [0., 10.]])
    return replace(ev, generators=(gi, gj), mode='power',
                   _reference_arrays=tuple(arrays), _periodic_axes=(True, False))


def test_two_positive_roots_are_ambiguous_locally_but_reciprocity_can_resolve():
    local = engine.attribute(roots_evidence(False), contact_tol=0)
    assert local.rows[0].adjacent_cell is None
    assert 'ambiguous_identity' in local.rows[0].issues
    mutual = engine.attribute(roots_evidence(True), contact_tol=0)
    assert mutual.rows[0].anchor_shift == (0, 0)
    assert mutual.rows[0].reciprocal == (1, 0)
    mutual.require_complete(reference='anchor', reciprocal=True)


def test_zero_compatible_candidates_is_not_incomplete():
    ev = roots_evidence(False)
    ev = replace(
        ev,
        generators=(
            replace(
                ev.generators[0],
                radius=10.),
            ev.generators[1]))
    row = engine.attribute(ev, contact_tol=0).rows[0]
    assert row.adjacent_cell is None
    assert 'no_compatible_identity' in row.issues
    assert 'local_incomplete' not in row.issues


def test_reciprocal_exhaustion_does_not_spend_local_allowance(monkeypatch):
    ev = square_evidence()
    g = ev.generators[1]
    invalid = tuple(NativeBoundary(10 + k, (0, 0), 0) for k in range(10))
    ev = replace(ev, generators=(ev.generators[0], replace(g, boundaries=invalid)))
    monkeypatch.setattr(engine, '_WORK_LIMIT', 4)
    table = engine.attribute(ev)
    row = next(r for r in table if r.adjacent_cell == 1)
    assert 'reciprocal_incomplete' in row.issues
    assert row.anchor_shift == (0, 0) and row.reciprocal is None
    assert row.search_work == (4, 3)


@pytest.mark.parametrize('structure', ['bcc', 'fcc'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_analytic_crystal_images_and_measures(structure, sign):
    basis = np.diag([1., 1., float(sign)])
    points = ([[0., 0., 0.], [.5, .5, .5]] if structure == 'bcc' else
              [[0., 0., 0.], [.5, .5, 0.], [.5, 0., .5], [0., .5, .5]])
    result = pv.compute(np.array(points) @ basis, domain=pv.PeriodicCell(basis),
                        contacts='reciprocal', boundary_measures=True)
    table = result.require_contacts()
    table.require_complete(reference='effective', reciprocal=True)
    for i, point in enumerate(points):
        rows = table.for_cell(i)
        assert len(rows) == (14 if structure == 'bcc' else 12)
        expected = set()
        for j, other in enumerate(points):
            for c in product(range(-1, 2), repeat=3):
                delta = np.array(other) - point + c
                norm = float(delta @ delta)
                if norm in ((.75, 1.) if structure == 'bcc' else (.5,)):
                    expected.add((j, c))
        assert {(r.adjacent_cell, r.anchor_shift) for r in rows} == expected
        if structure == 'bcc':
            # Six square faces of side sqrt(2)/4; eight hexagons area 3sqrt(3)/16.
            assert sorted(r.measure for r in rows) == pytest.approx(
                [1 / 8] * 6 + [3 * np.sqrt(3) / 16] * 8)
    np.testing.assert_allclose(
        result.cell_measures,
        1 / len(points),
        rtol=0,
        atol=1e-14)


def test_weighted_cross_observed_completeness_does_not_certify_source_facets():
    points = [[1., 0., .5], [-1., 0., .5], [0., 1., .5], [0., -1., .5]]
    domain = pv.Box(((-2., 2.), (-2., 2.), (0., 1.)))
    for exponent, observed in ((-20, True), (-52, False)):
        epsilon = 2.**exponent
        result = pv.compute(
            points,
            domain=domain,
            mode='power',
            radii=[2.0 ** (exponent // 2)] * 2 + [0.0, 0.0],
            contacts='reciprocal', boundary_measures=True,
        )
        table = result.require_contacts()
        table.require_complete(reference='effective')
        assert ((0, 1, (0, 0, 0)) in table.keys(reference='effective')) is observed
        if observed:
            row = next(r for r in table.for_cell(0) if r.adjacent_cell == 1)
            assert row.measure == pytest.approx(epsilon, rel=1e-7, abs=0)
        # Independent exact source equality on x=0: |y| <= epsilon/2; positive.
        assert F(epsilon) / 2 > 0


def test_wide_anchor_coefficient_and_effective_reversal():
    ev = roots_evidence(True)
    arrays = list(ev._reference_arrays)
    m = 2**80
    arrays[2] = _ArraySnapshot.capture([[2., 0.], [float(m), 10.]])
    # Translate neighbor anchor by row1 while preserving its source reference.
    anchors = [[0., 0.], [1., 10.]]
    arrays[0] = arrays[3] = _ArraySnapshot.capture(anchors)
    # For exact x delta 1, required shift (2**79,-1) cancels the shear.
    table = engine.attribute(replace(ev, _reference_arrays=tuple(arrays),
                                     _periodic_axes=(True, True)), contact_tol=0)
    assert table.rows[0].anchor_shift == (m // 2, -1)
    assert table.rows[1].anchor_shift == (-m // 2, 1)


def test_source_translation_covariance_and_raw_mutation():
    basis = np.array([[1., 0., 0.], [.25, 1., 0.], [.125, .25, 1.]])
    pts = np.array([[.25, .25, .25], [.75, .5, .5]]) @ basis
    domain = pv.PeriodicCell(basis)
    lifts = np.array([[2**20, -3, 7], [0, 5, -2]])
    a = pv.compute(pts, domain=domain, contacts='reciprocal',
                   boundary_measures=True).require_contacts()
    b = pv.compute(
        pts + lifts @ basis,
        domain=domain,
        contacts='reciprocal', boundary_measures=True).require_contacts()
    for r, s in zip(a, b):
        assert r.anchor_shift == s.anchor_shift
        assert s.effective_shift == tuple(
            x + int(y)
            for x, y in zip(
                r.effective_shift, lifts[r.occurrence[0]] - lifts[r.adjacent_cell]
            )
        )


def test_translated_periodic_square_keeps_exact_degenerate_observations():
    import pyvoro2.planar as pp
    points = np.array([[.125, .125], [.625, .125], [.125, .625], [.625, .625]])
    result = pp.compute(points + [[1., 0.], [0., -2.], [3., 1.], [-1., 1.]],
                        domain=pp.RectangularCell(
                            ((0., 1.),) * 2, periodic=(True, True)),
                        contacts='reciprocal', boundary_measures=True)
    table = result.require_contacts()
    degenerate = [r for r in table if 'degenerate_geometry' in r.issues]
    assert degenerate
    assert all(r.anchor_shift is not None for r in table if r not in degenerate)
    assert not table.is_complete(reference='anchor')


@pytest.mark.parametrize('dim', [2, 3])
def test_equal_large_stored_radii_cancel_exactly(dim):
    from test_native_evidence import setup_case
    api, domain, _ = setup_case(dim, 'rectangle', (True,) * dim)
    _, ev = api._compute_with_native_evidence([[.5] * dim], domain=domain,
                                              mode='power', radii=[1.])
    ev = replace(ev, generators=(replace(ev.generators[0], radius=1e200),))
    table = engine.attribute(ev)
    table.require_complete(reference='anchor', reciprocal=True)
    assert len(table.keys(reference='anchor')) == dim
