from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import pyvoro2.planar as pv2
import pyvoro2.planar.api as api2d


@dataclass
class FakeCore2D:
    last_call: tuple[str, tuple] | None = None

    @staticmethod
    def capture(cells, points, radii, evidence, local, opts):
        if not local and evidence is None:
            return cells
        if local:
            evidence = []
        by_id = {c['id']: c for c in cells}
        for i, point in enumerate(points):
            c = by_id.get(i)
            anchor = tuple(map(float, c['site'] if c else point))
            vertices = tuple(tuple(float(x - a) for x, a in zip(v, anchor))
                             for v in c['vertices']) if c else ()
            boundaries = tuple((b['adjacent_cell'], tuple(b['vertices']))
                               for b in c['edges']) if c else ()
            record = (i, anchor, None if radii is None else float(radii[i]),
                      c is not None)
            if local:
                adjacency = tuple(map(tuple, c['adjacency'])) if c and opts[1] else ()
                record += (vertices if opts[0] else (), boundaries if opts[2] else (),
                           adjacency, c['area'] if c else 0.)
            else:
                record += (vertices, boundaries)
            evidence.append(record)
        return evidence if local else cells

    def compute_box_standard(
        self,
        points,
        ids,
        bounds,
        blocks,
        periodic,
        init_mem,
        opts,
        evidence=None,
        local=False,
    ):
        self.last_call = (
            'compute_box_standard',
            (bounds, blocks, periodic, init_mem, opts),
        )
        cells = [
            {
                'id': 0,
                'area': 0.5,
                'site': [0.1, 0.5],
                'vertices': [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]],
                'adjacency': [[1, 3], [2, 0], [3, 1], [0, 2]],
                'edges': [
                    {'adjacent_cell': -3, 'vertices': [0, 1]},
                    {'adjacent_cell': 1, 'vertices': [1, 2]},
                    {'adjacent_cell': -4, 'vertices': [2, 3]},
                    {'adjacent_cell': 1 if periodic[0] else -1, 'vertices': [3, 0]},
                ],
            },
            {
                'id': 1,
                'area': 0.5,
                'site': [0.9, 0.5],
                'vertices': [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
                'adjacency': [[1, 3], [2, 0], [3, 1], [0, 2]],
                'edges': [
                    {'adjacent_cell': -3, 'vertices': [0, 1]},
                    {'adjacent_cell': 0 if periodic[0] else -2, 'vertices': [1, 2]},
                    {'adjacent_cell': -4, 'vertices': [2, 3]},
                    {'adjacent_cell': 0, 'vertices': [3, 0]},
                ],
            },
        ]
        return self.capture(cells, points, None, evidence, local, opts)

    def compute_box_power(
        self,
        points,
        ids,
        radii,
        bounds,
        blocks,
        periodic,
        init_mem,
        opts,
        evidence=None,
        local=False,
    ):
        self.last_call = ('compute_box_power', (radii.copy(), bounds, blocks, periodic))
        cells = [
            {
                'id': 1,
                'area': 1.0,
                'site': [0.7, 0.7],
                'vertices': [],
                'adjacency': [],
                'edges': [],
            }
        ]
        return self.capture(cells, points, radii, evidence, local, opts)

    def locate_box_standard(
        self,
        points,
        ids,
        bounds,
        blocks,
        periodic,
        init_mem,
        queries,
    ):
        self.last_call = ('locate_box_standard', (bounds, blocks, periodic, init_mem))
        return (
            np.array([True, False]),
            np.array([1, -1]),
            np.array([[1.0, 0.0], [np.nan, np.nan]]),
        )

    def locate_box_power(
        self,
        points,
        ids,
        radii,
        bounds,
        blocks,
        periodic,
        init_mem,
        queries,
    ):
        self.last_call = ('locate_box_power', (radii.copy(), bounds, blocks, periodic))
        return np.array([True]), np.array([0]), np.array([[0.0, 0.0]])

    def ghost_box_standard(
        self,
        points,
        ids,
        bounds,
        blocks,
        periodic,
        init_mem,
        opts,
        queries,
    ):
        self.last_call = (
            'ghost_box_standard',
            (bounds, blocks, periodic, init_mem, opts),
        )
        return [
            {
                'id': -1,
                'empty': False,
                'area': 0.25,
                'site': [0.25, 0.25],
                'vertices': [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
                'adjacency': [[1, 3], [2, 0], [3, 1], [0, 2]],
                'edges': [
                    {'adjacent_cell': 0, 'vertices': [0, 1]},
                    {'adjacent_cell': 1, 'vertices': [1, 2]},
                    {'adjacent_cell': -1, 'vertices': [2, 3]},
                    {'adjacent_cell': 2147483647, 'vertices': [3, 0]},
                ],
                'query_index': 0,
            },
            {
                'id': -1,
                'empty': True,
                'area': 0.0,
                'site': [0.0, 0.0],
                'vertices': [],
                'adjacency': [],
                'edges': [],
                'query_index': 1,
            },
        ]

    def ghost_box_power(
        self,
        points,
        ids,
        radii,
        bounds,
        blocks,
        periodic,
        init_mem,
        opts,
        queries,
        ghost_radii,
    ):
        self.last_call = (
            'ghost_box_power',
            (
                radii.copy(),
                ghost_radii.copy(),
                bounds,
                blocks,
                periodic,
                init_mem,
                opts,
            ),
        )
        return []


@pytest.fixture()
def fake_core(monkeypatch) -> FakeCore2D:
    fake = FakeCore2D()
    monkeypatch.setattr(api2d, '_core2d', fake, raising=False)
    monkeypatch.setattr(api2d, '_CORE2D_IMPORT_ERROR', None, raising=False)
    return fake


def test_planar_compute_remaps_ids_and_adds_edge_shifts(fake_core) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    domain = pv2.RectangularCell(((0.0, 1.0), (0.0, 1.0)), periodic=(True, False))
    result = pv2.compute(pts, domain=domain, ids=[10, 20], contacts='reciprocal',
                         boundary_measures=True)
    out = result.to_cells()

    assert fake_core.last_call is not None
    assert fake_core.last_call[0] == 'compute_box_standard'
    assert [cell['id'] for cell in out] == [10, 20]

    c0 = out[0]
    c1 = out[1]
    shifts01 = {
        tuple(int(v) for v in result.contacts[edge['occurrence']].anchor_shift)
        for edge in c0['edges']
        if result.contacts[edge['occurrence']].adjacent_cell == 20
    }
    shifts10 = {
        tuple(int(v) for v in result.contacts[edge['occurrence']].anchor_shift)
        for edge in c1['edges']
        if result.contacts[edge['occurrence']].adjacent_cell == 10
    }
    assert shifts01 == {(-1, 0), (0, 0)}
    assert shifts10 == {(0, 0), (1, 0)}


def test_planar_compute_power_inserts_empty_cells(fake_core) -> None:
    pts = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
    out = pv2.compute(
        pts,
        domain=pv2.RectangularCell(((0.0, 2.0), (0.0, 1.0)), periodic=(True, False)),
        mode='power',
        radii=np.array([1.0, 2.0]),
        include_empty=True,
        output='cells',
    )

    assert fake_core.last_call is not None
    assert fake_core.last_call[0] == 'compute_box_power'
    assert len(out) == 2
    assert out[0]['id'] == 0
    assert out[0]['empty'] is True
    assert out[0]['area'] == 0.0
    assert out[1]['id'] == 1


def test_planar_locate_remaps_owner_ids(fake_core) -> None:
    pts = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
    queries = np.array([[0.9, 0.0], [5.0, 5.0]], dtype=float)
    out = pv2.locate(
        pts,
        queries,
        domain=pv2.Box(((0.0, 2.0), (-1.0, 1.0))),
        ids=[100, 200],
        return_owner_position=True,
    )

    assert fake_core.last_call is not None
    assert fake_core.last_call[0] == 'locate_box_standard'
    assert out['found'].tolist() == [True, False]
    assert out['owner_id'].tolist() == [200, -1]
    assert out['owner_pos'].shape == (2, 2)


@pytest.mark.parametrize('external', [[10, 20], [2, 2147483647]])
def test_planar_ghost_cells_remap_neighbor_ids(fake_core, external) -> None:
    pts = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
    queries = np.array([[0.5, 0.5], [1.5, 0.5]], dtype=float)
    out = pv2.ghost_cells(
        pts,
        queries,
        domain=pv2.Box(((0.0, 2.0), (0.0, 1.0))),
        ids=external,
        include_empty=False,
    )

    assert fake_core.last_call is not None
    assert fake_core.last_call[0] == 'ghost_box_standard'
    assert len(out) == 1
    assert out[0]['edges'][0]['adjacent_cell'] == external[0]
    assert out[0]['edges'][1]['adjacent_cell'] == external[1]
    assert out[0]['id'] == -1
    assert out[0]['edges'][2]['adjacent_cell'] == -1
    assert out[0]['edges'][3]['adjacent_cell'] == 2147483647


def test_planar_contacts_also_support_nonperiodic_compute(fake_core) -> None:
    pts = np.array([[.1, .5], [.9, .5]])
    result = pv2.compute(pts, domain=pv2.Box(((0., 1.),) * 2),
                         contacts='reciprocal', boundary_measures=True)
    assert result.require_contacts().is_complete(reference='anchor', reciprocal=True)


def test_planar_compute_return_diagnostics(fake_core) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    cells, diag = pv2.compute(
        pts,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        return_diagnostics=True,
        output='cells',
        tessellation_check='diagnose',
    )

    assert fake_core.last_call is not None
    assert fake_core.last_call[0] == 'compute_box_standard'
    assert isinstance(cells, list)
    assert diag.ok is True
    assert diag.ok_area is True
    assert diag.area_ratio == pytest.approx(1.0)


def test_planar_compute_result_carries_diagnostics(fake_core) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    result = pv2.compute(
        pts,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        tessellation_check='diagnose',
    )

    assert isinstance(result, pv2.TessellationResult)
    assert result.has_tessellation_diagnostics is True
    assert result.require_tessellation_diagnostics().ok is True
    assert result.normalized_vertices is None
    assert result.normalized_topology is None


def test_planar_compute_normalize_vertices_returns_result(fake_core) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    result = pv2.compute(
        pts,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        return_geometry=False,
        normalize='vertices',
    )

    assert isinstance(result, pv2.TessellationResult)
    assert fake_core.last_call is not None
    assert fake_core.last_call[0] == 'compute_box_standard'
    assert fake_core.last_call[1][-1] == (True, False, False)
    assert set(result.to_cells()[0].keys()) == {'id', 'area', 'site'}
    assert result.has_normalized_vertices is True
    assert result.global_vertices is not None
    assert result.global_vertices.shape == (6, 2)
    assert result.global_edges is None
    with pytest.raises(ValueError, match='normalized topology'):
        result.require_normalized_topology()


def test_planar_compute_normalize_topology_periodic_returns_result(
    fake_core,
) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    domain = pv2.RectangularCell(((0.0, 1.0), (0.0, 1.0)), periodic=(True, False))
    result = pv2.compute(
        pts,
        domain=domain,
        return_geometry=False,
        normalize='topology',
    )

    assert isinstance(result, pv2.TessellationResult)
    assert fake_core.last_call is not None
    assert fake_core.last_call[0] == 'compute_box_standard'
    assert fake_core.last_call[1][-1] == (True, False, True)
    assert set(result.to_cells()[0]) == {'id', 'area', 'site', '_contact_capture'}
    assert result.has_normalized_vertices is True
    assert result.has_normalized_topology is True
    assert result.has_boundaries is False
    assert result.has_periodic_shifts is True
    assert result.global_edges is not None
    diag = pv2.validate_normalized_topology(
        result.require_normalized_topology(),
        domain,
        level='basic',
    )
    assert diag.is_periodic_domain is True
    assert diag.n_global_edges == len(result.global_edges)


def test_planar_compute_periodic_diagnostics_strip_internal_geometry(
    fake_core,
) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    result = pv2.compute(
        pts,
        domain=pv2.RectangularCell(
            ((0.0, 1.0), (0.0, 1.0)),
            periodic=(True, False),
        ),
        return_geometry=False,
        return_diagnostics=True,
        tessellation_check='diagnose',
    )

    assert fake_core.last_call is not None
    assert fake_core.last_call[0] == 'compute_box_standard'
    assert fake_core.last_call[1][-1] == (True, False, True)

    assert isinstance(result, pv2.TessellationResult)
    assert 'vertices' not in result.to_cells()[0]
    assert 'adjacency' not in result.to_cells()[0]
    assert 'edges' not in result.to_cells()[0]
    assert result.has_boundaries is False
    assert result.has_periodic_shifts is True
    diag = result.require_tessellation_diagnostics()
    assert diag.reciprocity_checked is True
    assert diag.ok_reciprocity is True


def test_planar_compute_tessellation_check_raise(fake_core) -> None:
    actual = fake_core.compute_box_standard

    def broken_compute_box_standard(*args, **kwargs):
        cells = actual(*args, **kwargs)
        cells[0] = cells[0][:-1] + (.25,)
        cells[1] = cells[1][:-1] + (0.,)
        return cells

    fake_core.compute_box_standard = broken_compute_box_standard

    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    with pytest.raises(pv2.TessellationError, match='tessellation_check failed'):
        pv2.compute(
            pts,
            domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            tessellation_check='raise',
        )


def test_planar_compute_invalid_tessellation_check(fake_core) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    with pytest.raises(ValueError, match='tessellation_check'):
        pv2.compute(
            pts,
            domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            tessellation_check='nope',  # type: ignore[arg-type]
        )


def test_planar_compute_invalid_normalize(fake_core) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    with pytest.raises(ValueError, match='normalize'):
        pv2.compute(
            pts,
            domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            normalize='nope',  # type: ignore[arg-type]
        )


def test_planar_compute_invalid_output_precedes_native_compute(fake_core) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    with pytest.raises(ValueError, match='output.*result.*cells'):
        pv2.compute(
            pts,
            domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            output='nope',  # type: ignore[arg-type]
        )
    assert fake_core.last_call is None


@pytest.mark.parametrize(
    ('output', 'expected_type'),
    (('result', pv2.TessellationResult), ('cells', list)),
)
def test_planar_output_selects_canonical_result_shape(
    fake_core,
    output: str,
    expected_type: type,
) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    value = pv2.compute(
        pts,
        domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
        output=output,  # type: ignore[arg-type]
    )
    assert isinstance(value, expected_type)


def test_planar_removed_return_result_argument_fails_before_compute(
    fake_core,
) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    with pytest.raises(TypeError, match='return_result'):
        pv2.compute(
            pts,
            domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            return_result=True,  # type: ignore[call-arg]
        )
    assert fake_core.last_call is None


def test_planar_explicit_raw_output_rejects_normalization(fake_core) -> None:
    pts = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=float)
    with pytest.raises(ValueError, match='output="cells".*normalization'):
        pv2.compute(
            pts,
            domain=pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            output='cells',
            normalize='vertices',
        )
    assert fake_core.last_call is None
