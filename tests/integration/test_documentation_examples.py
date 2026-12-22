"""Execute the small DOC-W3 recipes, with independent geometric oracles."""

from pathlib import Path
import re

import numpy as np
import pytest

import pyvoro2 as pv


DOCS = Path(__file__).resolve().parents[2] / 'docs'


def _run_recipe(path):
    source = DOCS / path
    assert source.exists(), f'missing documented recipe: {path}'
    blocks = re.findall(r'^```python\n(.*?)^```', source.read_text(), re.M | re.S)
    assert blocks, f'no Python recipe in {path}'
    namespace = {}
    for block in blocks:
        exec(compile(block, str(source), 'exec'), namespace)
    return namespace


def test_triclinic_quickstart_measure_and_image_geometry():
    recipe = _run_recipe('guide/forward/index.md')
    result, cell = recipe['result'], recipe['cell']
    np.testing.assert_array_equal(result.ids, [40, 10, 70, 20])
    assert not result.empty_mask.any()
    # Triangular lattice: 2 * 1.5 * 1 = 3, independently of tessellation.
    assert np.linalg.det(cell.vectors) == pytest.approx(3.0)
    assert result.cell_measures.sum() == pytest.approx(3.0, abs=1e-10)
    contacts = set()
    for site_id, faces in zip(result.ids, result.require_boundaries()):
        assert faces
        for face in faces:
            row = result.contacts[face.occurrence]
            assert row is face.contact
            shift = row.anchor_shift
            assert len(shift) == 3
            contacts.add((int(site_id), row.adjacent_cell, shift))
    assert any(any(shift) for _, _, shift in contacts)
    for i, j, shift in contacts:
        assert (j, i, tuple(-s for s in shift)) in contacts
    topology = recipe['topology']
    assert isinstance(topology, pv.NormalizedTopology)
    assert len(topology.global_vertices) > 0
    assert topology.global_edges and topology.global_faces
    assert not result.has_normalized_topology


def test_local_cell_guide():
    recipe = _run_recipe('guide/forward/local-cells.md')
    assert recipe['neighbor'].anchor == (-.5, 1., 1.)
    assert recipe['left'].effective_shift == (-2, 0, 0)
    assert recipe['start'].across(recipe['cut']).anchor == (3.5, 1.)


def test_inverse_quickstart_analytic_separator_and_weight_gauge():
    recipe = _run_recipe('guide/inverse/index.md')
    fit = recipe['fit']
    assert fit.status == 'optimal'
    # Equal powers at x=0.5 for sites x=0,2: 0.25-w0 = 2.25-w1.
    assert fit.weights[0] - fit.weights[1] == pytest.approx(-2.0)
    np.testing.assert_allclose(fit.predicted_fraction, [0.25], atol=1e-12)
    np.testing.assert_allclose(fit.predicted_position, [0.5], atol=1e-12)
    np.testing.assert_allclose(fit.residuals, 0.0, atol=1e-12)
    points = recipe['points']
    for weights in (fit.weights, fit.weights + 7.0):
        power = np.sum((points - [0.5, 0.0, 0.0]) ** 2, axis=1) - weights
        assert power[0] == pytest.approx(power[1])


def test_periodic_contact_recipe_preserves_self_images_and_multiple_shifts():
    recipe = _run_recipe('guide/periodic-contacts.md')
    # Two sites in the unit cube have two distinct x contacts and four
    # self-image pairs (two y/z pairs per site), hence six undirected edges.
    assert set(recipe['keys']) == {
        (0, 1, (-1, 0, 0)), (0, 1, (0, 0, 0)),
        (0, 0, (0, -1, 0)), (0, 0, (0, 0, -1)),
        (1, 1, (0, -1, 0)), (1, 1, (0, 0, -1)),
    }


def test_periodic_contact_recipe_requires_complete_observed_identity():
    from dataclasses import replace
    recipe = _run_recipe('guide/periodic-contacts.md')
    table = recipe['contacts']
    unknown = replace(table.rows[0], adjacent_cell=None, anchor_shift=None,
                      effective_shift=None, reciprocal=None, issues=('unknown_label',))
    partial = replace(table, rows=(unknown,)+table.rows[1:])
    with pytest.raises(ValueError, match='incomplete effective'):
        partial.require_complete(reference='effective')


def test_observed_complex_contract_workflows():
    recipe = _run_recipe('development/g1b-observed-complex.md')
    assert recipe['h'].site_ids == (37,)
    assert recipe['segments'].shape == (3, 2, 3)
    assert recipe['g'].site_ids == (91, 4)
    assert recipe['bad'].complex.issues[0].code == 'ambiguous_slots'


def test_observed_complex_guide():
    recipe = _run_recipe('guide/observed-complex.md')
    assert len(recipe['exterior']) == 10
    assert recipe['edge_xyz'].shape == (3, 2, 3)
