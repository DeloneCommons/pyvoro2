from __future__ import annotations

import importlib.util

import numpy as np
import pytest


if importlib.util.find_spec('pyvoro2._core2d') is None:
    pytest.skip('pyvoro2._core2d is not available', allow_module_level=True)

import pyvoro2.planar as pv2


def test_planar_compute_standard_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    result = pv2.compute(
        pts,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        return_vertices=True,
        return_edges=True,
    )
    cells = result.cells

    assert isinstance(result, pv2.TessellationResult)
    assert len(cells) == 2
    assert {int(cell['id']) for cell in cells} == {0, 1}
    assert all('area' in cell for cell in cells)


def test_planar_locate_standard_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    queries = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    out = pv2.locate(pts, queries, domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))))

    assert out['found'].tolist() == [True, True]
    assert out['owner_id'].tolist() == [0, 1]


def test_planar_ghost_cells_standard_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    queries = np.array([[0.5, 0.5]], dtype=float)
    cells = pv2.ghost_cells(
        pts,
        queries,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        return_vertices=True,
        return_edges=True,
    )

    assert len(cells) == 1
    assert cells[0]['query_index'] == 0
    assert cells[0]['empty'] is False


def test_planar_compute_default_result_metadata_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    result = pv2.compute(
        pts,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
    )

    assert isinstance(result, pv2.TessellationResult)
    assert result.tessellation_diagnostics is None
    assert result.normalized_vertices is None
    assert result.normalized_topology is None
    assert len(result.cells) == 2


def test_planar_locate_power_asymmetric_weights_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    radii = np.array([0.05, 0.15], dtype=float)
    queries = np.array([[0.15, 0.5], [0.9, 0.5]], dtype=float)
    out = pv2.locate(
        pts,
        queries,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        mode='power',
        radii=radii,
    )

    assert out['found'].tolist() == [True, True]
    assert out['owner_id'].tolist() == [0, 1]


def test_planar_ghost_cells_power_asymmetric_weights_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    radii = np.array([0.05, 0.15], dtype=float)
    queries = np.array([[0.5, 0.5]], dtype=float)
    cells = pv2.ghost_cells(
        pts,
        queries,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        mode='power',
        radii=radii,
        ghost_radius=0.1,
        return_vertices=True,
        return_edges=True,
    )

    assert len(cells) == 1
    assert cells[0]['query_index'] == 0
    assert cells[0]['empty'] is False
    assert float(cells[0]['area']) > 0.0


def test_planar_compute_result_vertices_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    result = pv2.compute(
        pts,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        return_vertices=False,
        return_adjacency=False,
        return_edges=False,
        normalize='vertices',
    )

    assert isinstance(result, pv2.TessellationResult)
    assert result.global_vertices is not None
    assert result.global_vertices.shape == (6, 2)
    assert set(result.cells[0].keys()) == {'id', 'area', 'site'}


def test_planar_compute_result_topology_periodic_smoke() -> None:
    pts = np.array([[0.2, 0.2], [0.8, 0.25], [0.4, 0.8]], dtype=float)
    domain = pv2.RectangularCell(((0.0, 1.0), (0.0, 1.0)), periodic=(True, True))
    result = pv2.compute(
        pts,
        domain=domain,
        return_vertices=False,
        return_adjacency=False,
        return_edges=False,
        return_diagnostics=True,
        normalize='topology',
    )

    assert isinstance(result, pv2.TessellationResult)
    assert result.require_tessellation_diagnostics().ok is True
    assert set(result.cells[0]) == {'id', 'area', 'site', '_contact_capture'}

    topo = result.require_normalized_topology()
    diag = pv2.validate_normalized_topology(topo, domain, level='strict')

    assert topo.global_vertices.shape == (6, 2)
    assert len(topo.global_edges) == 9
    assert diag.ok is True


def test_planar_compute_power_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    radii = np.array([0.1, 0.12], dtype=float)
    result = pv2.compute(
        pts,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        mode='power',
        radii=radii,
        include_empty=True,
        return_vertices=True,
        return_edges=True,
    )
    cells = result.cells

    assert isinstance(result, pv2.TessellationResult)
    assert len(cells) == 2
    assert all('area' in cell for cell in cells)


def test_planar_locate_power_return_owner_position_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    radii = np.array([0.1, 0.1], dtype=float)
    queries = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    out = pv2.locate(
        pts,
        queries,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        mode='power',
        radii=radii,
        return_owner_position=True,
    )

    assert out['found'].tolist() == [True, True]
    assert out['owner_id'].tolist() == [0, 1]
    assert out['owner_pos'].shape == (2, 2)


def test_planar_ghost_cells_power_with_ghost_radius_smoke() -> None:
    pts = np.array([[0.25, 0.5], [0.75, 0.5]], dtype=float)
    radii = np.array([0.1, 0.1], dtype=float)
    queries = np.array([[0.5, 0.5]], dtype=float)
    cells = pv2.ghost_cells(
        pts,
        queries,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        mode='power',
        radii=radii,
        ghost_radius=0.08,
        return_vertices=True,
        return_edges=True,
        include_empty=True,
    )

    assert len(cells) == 1
    assert cells[0]['query_index'] == 0
    assert 'area' in cells[0]


def test_planar_ghost_geometry_survives_attribution_retirement():
    pts = np.array([[.2, .2], [.8, .2], [.5, .8]])
    queries = [[1.15, .2]]
    domain = pv2.RectangularCell(((0., 1.),) * 2, periodic=(True, True))
    cells = pv2.ghost_cells(pts, queries, domain=domain)
    assert len(cells) == 1 and cells[0]['query_index'] == 0
    assert cells[0]['edges']
    assert all('adjacent_shift' not in e for e in cells[0]['edges'])
    # The documented interim workflow runs one independently augmented set.
    result = pv2.compute(np.vstack((pts, queries)), domain=domain,
                         ids=[10, 11, 12, 99], contacts='reciprocal',
                         boundary_measures=True)
    assert result.require_contacts().for_cell(99)
    assert result.require_contacts().is_complete(reference='anchor')


@pytest.mark.parametrize('mode', ['standard', 'power'])
@pytest.mark.parametrize('positions', [False, True])
@pytest.mark.parametrize('positive', [False, True])
def test_planar_locate_no_snap_seams(mode, positions, positive):
    from fractions import Fraction as F

    p = np.array([[.25, .5], [.75, .5]])
    xs = [-2.**-55]
    if positive:
        p[0, 0] += 2.**-41
        xs = [0., 2.**-41]
    owners = []
    for x in xs:
        distances = [min((F(x) - F(site) - image)**2
                         for image in (-1, 0, 1)) for site in p[:, 0]]
        assert distances[0] != distances[1]
        owners.append([11, 17][distances.index(min(distances))])
    kwargs = {'radii': [.125, .125]} if mode == 'power' else {}
    result = pv2.locate(p, [[x, .5] for x in xs], ids=[11, 17], mode=mode,
                        domain=pv2.RectangularCell(((0., 1.),) * 2),
                        return_owner_position=positions, **kwargs)
    assert result['found'].tolist() == [True] * len(xs)
    assert result['owner_id'].tolist() == owners
    assert ('owner_pos' in result) == positions


@pytest.mark.parametrize('periodic', [(True, False), (True, True)])
@pytest.mark.parametrize(('rp', 'rg', 'area'), [
    (0, None, .5), (.25, .25, .5), (0, .25, 2 / 3), (.5, 1, 1), (.5, 0, 0),
])
def test_planar_independent_ghost_power_slabs(periodic, rp, rg, area):
    domain = pv2.RectangularCell(((0, 1),) * 2, periodic=periodic)
    kwargs = {} if rg is None else dict(mode='power', radii=[rp], ghost_radius=rg)
    for queries in ([[3 / 8, .5], [7 / 8, .5]], [[7 / 8, .5], [3 / 8, .5]]):
        cells = pv2.ghost_cells(
            [[1 / 8, .5]], queries, domain=domain,
            blocks=(1, 1), init_mem=1, **kwargs)
        for query, cell in zip(queries, cells, strict=True):
            assert cell['area'] == pytest.approx(area, abs=2e-14, rel=0)
            assert cell['empty'] == (area == 0)
            if area:
                a = query[0] - 1 / 8
                delta = 0 if rg is None else rg * rg - rp * rp
                lo = max(-.5, -a / 2 - delta / (2 * a))
                hi = min(.5, (1 - a) / 2 + delta / (2 * (1 - a)))
                expected = [[lo, -.5], [lo, .5], [hi, -.5], [hi, .5]]
                vertices = np.asarray(cell['vertices']) - cell['site']
                assert len(vertices) == 4
                for vertex in expected:
                    assert np.min(np.max(abs(vertices - vertex), axis=1)) < 2e-14


@pytest.mark.parametrize(('rp', 'rg', 'area', 'left'), [
    (0, None, 1.5, .25), (.5, 0, 1, .5), (.5, 1, 3, -.5), (1, 0, 0, None),
])
def test_planar_finite_ghost_power_supports(rp, rg, area, left):
    kwargs = {} if rg is None else dict(mode='power', radii=[rp], ghost_radius=rg)
    cells = pv2.ghost_cells(
        [[0, 0]], [[.5, 0]] * 2, domain=pv2.Box(((-1, 1),) * 2),
        blocks=(1, 1), init_mem=1, **kwargs)
    assert len(cells) == 2
    for cell in cells:
        assert cell['area'] == pytest.approx(area, abs=2e-14, rel=0)
        assert cell['empty'] == (area == 0)
        if area:
            vertices = np.asarray(cell['vertices'])
            np.testing.assert_allclose(vertices.min(axis=0), [left, -1], atol=2e-14)
            np.testing.assert_allclose(vertices.max(axis=0), [1, 1], atol=2e-14)
