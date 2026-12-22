"""Focused contract tests for the common tessellation result."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError, replace
import pickle
import warnings
from typing import Any, Callable

import numpy as np
import pytest

import pyvoro2 as pv
import pyvoro2.api as api3d
import pyvoro2.planar as pv2
from pyvoro2._internal.native_evidence import _ArraySnapshot
from pyvoro2._internal.power_input import resolve_power_input
from pyvoro2.result import _build_tessellation_result


def test_public_types_are_shared_across_dimensions() -> None:
    assert pv.TessellationResult is pv2.TessellationResult
    assert pv.LocalCell is pv2.LocalCell
    for module, side in ((pv, 'LocalFace'), (pv2, 'LocalEdge')):
        assert {'TessellationResult', 'LocalCell', side} <= set(module.__all__)
        assert not hasattr(module, 'LocalSide')


def test_raw_cells_cannot_supply_a_structured_result_or_shift_capability():
    domain = pv2.RectangularCell(((0., 1.),)*2, periodic=(True,)*2)
    result = pv2.compute([[.5, .5]], domain=domain, ids=[7])
    cells = result.to_cells()
    cells[0]['edges'][0]['adjacent_shift'] = (1, 0)
    assert not result.has_periodic_shifts
    assert copy.copy(result).cells[0].edges[0].neighbor_status == 'not_requested'
    with pytest.raises(TypeError):
        pv.TessellationResult(cells=cells)
    with pytest.raises(TypeError):
        pv.TessellationResult()
    with pytest.raises(TypeError):
        _build_tessellation_result(cells)


@pytest.mark.parametrize(
    ('dimension', 'compute', 'domain', 'points', 'measure_key'),
    (
        (
            2,
            pv2.compute,
            pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            np.array([[0.2, 0.5], [0.5, 0.5], [0.8, 0.5]]),
            'area',
        ),
        (
            3,
            pv.compute,
            pv.Box(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
            np.array(
                [
                    [0.2, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [0.8, 0.5, 0.5],
                ]
            ),
            'volume',
        ),
    ),
    ids=('planar', 'spatial'),
)
def test_real_raw_computations_align_by_external_id_not_cell_order(
    dimension: int,
    compute: Callable[..., Any],
    domain: object,
    points: np.ndarray,
    measure_key: str,
) -> None:
    ids = np.array([30, 10, 20], dtype=np.int64)
    cells = compute(points, domain=domain, ids=ids, output='cells')
    expected_measures = {
        int(cell['id']): float(cell[measure_key]) for cell in cells
    }

    result = compute(points, domain=domain, ids=ids)
    assert [c.site_id for c in result.cells] == ids.tolist()
    assert [c['id'] for c in result.to_cells()] == ids.tolist()
    np.testing.assert_array_equal(result.sites, points)
    np.testing.assert_array_equal(result.ids, ids)
    np.testing.assert_allclose(
        result.cell_measures,
        [expected_measures[int(cell_id)] for cell_id in ids],
    )
    np.testing.assert_array_equal(result.empty_mask, [False, False, False])
    assert result.measure_kind == measure_key
    assert result.boundary_kind == ('edges' if dimension == 2 else 'faces')
    assert len(result.require_boundaries()) == len(points)


MATRIX_POINTS_2D = np.array(
    [[0.15, 0.2], [0.72, 0.22], [0.35, 0.75], [0.82, 0.8]]
)
MATRIX_POINTS_3D = np.array(
    [
        [0.15, 0.2, 0.25],
        [0.72, 0.22, 0.3],
        [0.35, 0.75, 0.4],
        [0.82, 0.8, 0.75],
    ]
)
MATRIX_WEIGHTS = np.array([-0.04, 0.0, 0.03, 0.07])


@pytest.mark.parametrize(
    ('dimension', 'compute', 'domain', 'points'),
    (
        (
            2,
            pv2.compute,
            pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            MATRIX_POINTS_2D,
        ),
        (
            3,
            pv.compute,
            pv.Box(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
            MATRIX_POINTS_3D,
        ),
    ),
    ids=('planar', 'spatial'),
)
def test_compute_defaults_to_common_structured_result(
    dimension: int,
    compute: Callable[..., Any],
    domain: object,
    points: np.ndarray,
) -> None:
    result = compute(points, domain=domain)

    assert type(result) is pv.TessellationResult
    assert result.dimension == dimension
    assert result.domain is domain
    assert result.mode == 'standard'
    assert len(result.cells) == len(points)


def test_spatial_invalid_output_precedes_native_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_core() -> Any:
        raise AssertionError('native core resolution must not be reached')

    monkeypatch.setattr(api3d, '_require_core', unexpected_core)
    with pytest.raises(ValueError, match='output.*result.*cells'):
        pv.compute(
            MATRIX_POINTS_3D,
            domain=pv.Box(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
            output='nope',  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ('compute', 'domain', 'points'),
    (
        (
            pv2.compute,
            pv2.RectangularCell(
                ((0.0, 1.0), (0.0, 1.0)), periodic=(True, True)
            ),
            np.array([[1.2, -0.8], [-0.3, 1.4]]),
        ),
        (
            pv.compute,
            pv.PeriodicCell(
                ((1.0, 0.0, 0.0), (0.2, 1.0, 0.0), (0.1, 0.1, 1.0))
            ),
            np.array([[1.2, -0.8, 0.3], [-0.3, 1.4, 1.7]]),
        ),
    ),
    ids=('planar', 'spatial'),
)
def test_periodic_results_keep_original_input_sites_and_ids(
    compute: Callable[..., Any],
    domain: object,
    points: np.ndarray,
) -> None:
    result = compute(points, domain=domain, ids=[91, 37])

    np.testing.assert_array_equal(result.sites, points)
    np.testing.assert_array_equal(result.ids, [91, 37])


@pytest.mark.parametrize(
    (
        'dimension',
        'compute',
        'domain',
        'points',
        'mode',
        'weights',
        'shift_option',
    ),
    (
        (
            2,
            pv2.compute,
            pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            MATRIX_POINTS_2D,
            'standard',
            None,
            None,
        ),
        (
            2,
            pv2.compute,
            pv2.RectangularCell(
                ((0.0, 1.0), (0.0, 1.0)), periodic=(True, False)
            ),
            MATRIX_POINTS_2D,
            'power',
            MATRIX_WEIGHTS,
            'boundary_measures',
        ),
        (
            3,
            pv.compute,
            pv.Box(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
            MATRIX_POINTS_3D,
            'standard',
            None,
            None,
        ),
        (
            3,
            pv.compute,
            pv.OrthorhombicCell(
                ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                periodic=(True, False, True),
            ),
            MATRIX_POINTS_3D,
            'power',
            MATRIX_WEIGHTS,
            'boundary_measures',
        ),
        (
            3,
            pv.compute,
            pv.PeriodicCell(
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            ),
            MATRIX_POINTS_3D,
            'standard',
            None,
            'boundary_measures',
        ),
        (
            3,
            pv.compute,
            pv.PeriodicCell(
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            ),
            MATRIX_POINTS_3D,
            'power',
            MATRIX_WEIGHTS,
            'boundary_measures',
        ),
    ),
    ids=(
        'planar-bounded-standard',
        'planar-partial-periodic-power',
        'spatial-bounded-standard',
        'spatial-partial-periodic-power',
        'spatial-periodic-standard',
        'spatial-periodic-power',
    ),
)
def test_forward_result_matrix_covers_domains_modes_and_diagnostics(
    dimension: int,
    compute: Callable[..., Any],
    domain: object,
    points: np.ndarray,
    mode: str,
    weights: np.ndarray | None,
    shift_option: str | None,
) -> None:
    ids = np.array([44, 11, 33, 22])
    compute_kwargs: dict[str, Any] = {'return_diagnostics': True}
    if shift_option is not None:
        compute_kwargs[shift_option] = True
    if weights is not None:
        compute_kwargs['weights'] = weights

    result = compute(
        points,
        domain=domain,
        ids=ids,
        mode=mode,
        output='result',
        **compute_kwargs,
    )

    assert isinstance(result, pv.TessellationResult)
    assert result.dimension == dimension
    assert result.domain is domain
    assert result.mode == mode
    np.testing.assert_array_equal(result.sites, points)
    np.testing.assert_array_equal(result.ids, ids)
    np.testing.assert_array_equal(
        result.empty_mask, np.zeros(len(points), dtype=bool)
    )
    assert np.all(result.cell_measures > 0.0)
    assert result.require_tessellation_diagnostics() is not None
    assert result.has_boundaries is True
    assert result.has_periodic_shifts is (shift_option is not None)
    boundaries = result.require_boundaries()
    assert len(boundaries) == len(points)
    if shift_option is not None:
        assert all(
            boundary.contact == result.contacts[boundary.occurrence]
            for collection in boundaries
            for boundary in collection
        )

    assert result.has_normalized_vertices is False
    assert result.has_normalized_topology is False
    if dimension == 3:
        with pytest.raises(ValueError, match='normalized vertices'):
            result.require_normalized_vertices()
        with pytest.raises(ValueError, match='normalized topology'):
            result.require_normalized_topology()


@pytest.mark.parametrize(
    ('dimension', 'compute', 'domain', 'points', 'measure_key', 'geometry'),
    (
        (
            2,
            pv2.compute,
            pv2.Box(((0.0, 1.0), (0.0, 1.0))),
            np.array([[0.25, 0.5], [0.75, 0.5]]),
            'area',
            {
                'return_vertices': False,
                'return_adjacency': False,
                'return_edges': False,
            },
        ),
        (
            3,
            pv.compute,
            pv.Box(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
            np.array([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]]),
            'volume',
            {
                'return_vertices': False,
                'return_adjacency': False,
                'return_faces': False,
            },
        ),
    ),
    ids=('planar', 'spatial'),
)
def test_omitted_and_explicit_hidden_power_cells_align_identically(
    dimension: int,
    compute: Callable[..., Any],
    domain: object,
    points: np.ndarray,
    measure_key: str,
    geometry: dict[str, bool],
) -> None:
    ids = np.array([20, 10])
    radii = np.array([1.0, 2.0])
    common = {
        'domain': domain,
        'ids': ids,
        'mode': 'power',
        'radii': radii,
        **geometry,
    }
    omitted_cells = compute(
        points, include_empty=False, output='cells', **common
    )
    explicit_cells = compute(
        points, include_empty=True, output='cells', **common
    )

    result = compute(points, domain=domain, ids=ids, mode='power',
                     radii=radii, return_geometry=False)
    assert result.dimension == dimension
    assert [cell['id'] for cell in omitted_cells] == [10]
    assert any(cell.get('empty') is True for cell in explicit_cells)
    np.testing.assert_array_equal(result.empty_mask, [True, False])
    assert result.to_cells() == explicit_cells
    assert [c.site_id for c in result.cells] == [20, 10]
    assert result.cell_measures[0] == 0.
    assert result.cell_measures[1] == pytest.approx(omitted_cells[0][measure_key])
    assert not result.has_boundaries


def test_spatial_tessellation_check_stores_computed_diagnostics() -> None:
    points = np.array([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]])
    result = pv.compute(
        points,
        domain=pv.Box(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
        tessellation_check='diagnose',
    )

    assert isinstance(result, pv.TessellationResult)
    assert result.has_tessellation_diagnostics is True
    assert result.require_tessellation_diagnostics().ok is True


def test_standard_compute_rejects_omitted_native_ids(monkeypatch) -> None:
    points = np.array([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]])
    domain = pv.Box(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))

    class MissingIDCore:
        @staticmethod
        def compute_box_standard(*args):
            return [{'id': 0}]

    monkeypatch.setattr(api3d, '_core', MissingIDCore())
    monkeypatch.setattr(api3d, '_CORE_IMPORT_ERROR', None)
    with pytest.raises(RuntimeError, match='every internal ID'):
        pv.compute(
            points,
            domain=domain,
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )


def test_power_representation_metadata_is_preserved() -> None:
    points = np.array([[0.25, 0.5], [0.75, 0.5]])
    domain = pv2.Box(((0.0, 1.0), (0.0, 1.0)))
    weights = np.array([-0.25, 0.75])
    resolved_weights = resolve_power_input(
        mode='power', weights=weights, radii=None, n=2
    )
    weighted = pv2.compute(
        points, domain=domain, mode='power', weights=weights
    )
    assert isinstance(weighted, pv.TessellationResult)
    np.testing.assert_array_equal(weighted.input_weights, weights)
    np.testing.assert_array_equal(
        weighted.backend_radii, resolved_weights.backend_radii
    )
    assert weighted.representation_shift == pytest.approx(0.25)

    radii = np.array([0.25, 0.75])
    radius_based = pv2.compute(
        points, domain=domain, mode='power', radii=radii
    )
    assert isinstance(radius_based, pv.TessellationResult)
    assert radius_based.input_weights is None
    np.testing.assert_array_equal(radius_based.backend_radii, radii)
    assert radius_based.representation_shift is None

    standard = pv2.compute(points, domain=domain)
    assert isinstance(standard, pv.TessellationResult)
    assert standard.input_weights is None
    assert standard.backend_radii is None
    assert standard.representation_shift is None

    with pytest.raises(ValueError, match='backend_radii do not match'):
        replace(weighted._data, backend_radii=_ArraySnapshot.capture([9., 9.]))


def test_optional_objects_and_capability_helpers_are_explicit() -> None:
    points = np.array([[0.25, 0.5], [0.75, 0.5]])
    domain = pv2.Box(((0.0, 1.0), (0.0, 1.0)))
    result = pv2.compute(
        points,
        domain=domain,
        output='result',
        return_diagnostics=True,
        normalize='topology',
    )

    assert result.has_tessellation_diagnostics is True
    assert result.has_normalized_vertices is True
    assert result.has_normalized_topology is True
    assert (
        result.require_tessellation_diagnostics()
        is result.tessellation_diagnostics
    )
    assert result.require_normalized_vertices() is result.normalized_vertices
    assert result.require_normalized_topology() is result.normalized_topology

    absent = pv2.compute(points, domain=domain, return_geometry=False)
    assert absent.has_tessellation_diagnostics is False
    assert absent.has_normalized_vertices is False
    assert absent.has_normalized_topology is False
    assert absent.has_boundaries is False
    with pytest.raises(ValueError, match='diagnostics are not available'):
        absent.require_tessellation_diagnostics()
    with pytest.raises(ValueError, match='normalized vertices are not available'):
        absent.require_normalized_vertices()
    with pytest.raises(ValueError, match='normalized topology is not available'):
        absent.require_normalized_topology()
    with pytest.raises(ValueError, match='return_geometry=True'):
        absent.require_boundaries()


def test_periodic_shift_capability_is_explicit_and_boundaries_are_aligned() -> None:
    points = np.array([[0.2, 0.5], [0.8, 0.5]])
    ids = np.array([20, 10])
    domain = pv2.RectangularCell(
        ((0.0, 1.0), (0.0, 1.0)), periodic=(True, True)
    )
    computed = pv2.compute(points, domain=domain, ids=ids,
                           contacts='reciprocal', boundary_measures=True)
    cells = computed.to_cells()
    cells.reverse()
    cells[0]['edges'].clear()
    assert computed.has_boundaries and computed.has_periodic_shifts
    groups = computed.require_boundaries()
    assert type(groups) is tuple and len(groups) == 2
    for pid, group in zip(ids, groups):
        assert type(group) is tuple and group
        assert all(edge.owner.site_id == pid for edge in group)
        assert all(edge.contact == computed.contacts[edge.occurrence]
                   for edge in group)
    with pytest.raises(AttributeError):
        groups[0].append([])


@pytest.mark.parametrize('copier', [
    copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
@pytest.mark.parametrize('d', [2, 3])
def test_owned_arrays_survive_editable_exports_and_copy(d, copier):
    api = pv2 if d == 2 else pv
    cls = pv2.RectangularCell if d == 2 else pv.OrthorhombicCell
    domain = cls(((0., 1.),)*d, periodic=(True,)*d)
    pts = np.array([[x]+[.5]*(d-1) for x in (.25, 1.75)])
    ids = np.array([20, 10])
    weights = np.array([-.125, 0.])
    result = api.compute(pts, domain=domain, ids=ids, weights=weights,
                         mode='power', contacts='reciprocal')
    pts[:] = 0.
    ids[:] = 0
    weights[:] = 0.
    raw = result.to_cells()
    raw[0][result.measure_kind] = 999.
    raw[0]['site'][:] = [99.]*d
    restored = copier(result)
    assert restored.cells is not result.cells
    assert restored.has_boundaries and restored.has_periodic_shifts
    assert restored.cells[0].site == (.25,)+(.5,)*(d-1)
    assert restored.ids.tolist() == [20, 10]
    assert restored.input_weights.tolist() == [-.125, 0.]
    assert restored.to_cells()[0][result.measure_kind] != 999.
    for attr in ('sites', 'anchors', 'site_shifts', 'ids', 'cell_measures',
                 'empty_mask', 'input_weights', 'backend_radii', 'translation_vectors'):
        a = getattr(restored, attr)
        expected = a.shape
        assert not a.flags.writeable
        with pytest.raises(ValueError):
            a.setflags(write=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            a.shape = (a.size, 1)
        assert getattr(restored, attr).shape == expected
        np.testing.assert_array_equal(getattr(restored, attr), getattr(result, attr))
    with pytest.raises((FrozenInstanceError, TypeError, AttributeError)):
        restored.mode = 'standard'


@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('mode', ['standard', 'power'])
def test_empty_input_shapes_and_available_but_empty_capabilities(dimension, mode):
    api = pv2 if dimension == 2 else pv
    sites = np.empty((0, dimension))
    domain = api.Box(((0., 1.),)*dimension)
    kwargs = dict(weights=[]) if mode == 'power' else {}
    result = api.compute(sites, domain=domain, mode=mode, **kwargs,
                         ids=[], complex='established')
    assert result.sites.shape == result.anchors.shape == (0, dimension)
    assert result.site_shifts.shape == (0, dimension)
    assert result.ids.shape == (0,) and result.ids.dtype == np.dtype(np.int64)
    assert result.cell_measures.shape == result.empty_mask.shape == (0,)
    assert result.has_boundaries and not result.has_periodic_shifts
    assert result.require_boundaries() == ()
    assert result.to_cells() == []
    assert len(result.cells) == len(result.complex.cells) == 0


def test_result_is_not_list_like() -> None:
    result = pv2.compute(np.empty((0, 2)), domain=pv2.Box(((0., 1.),)*2))
    assert not isinstance(result, list)
    with pytest.raises(TypeError):
        result[0]
    with pytest.raises(AttributeError):
        result.append({})


@pytest.mark.parametrize('updates, message', [
    (dict(periodic_axes=(True,)), 'dimension'),
    (dict(mode='other'), 'mode'),
    (dict(external_ids=(-1, 0)), 'non-negative'),
    (dict(external_ids=(1, 1)), 'unique'),
    (dict(sites=_ArraySnapshot.capture([[.1]*3]*2)), 'sites'),
    (dict(measures=_ArraySnapshot.capture([np.nan, 1.])), 'measures'),
    (dict(measures=_ArraySnapshot.capture([-1., 1.])), 'measures'),
    (dict(empty_mask=_ArraySnapshot.capture([1, 0])), 'empty mask'),
    (dict(empty_mask=_ArraySnapshot.capture([True, False])), 'empty mask'),
    (dict(backend_radii=_ArraySnapshot.capture([1., 1.])), 'standard mode'),
    (dict(mode='power'), 'backend_radii'),
    (dict(mode='power', representation_shift=1.,
          backend_radii=_ArraySnapshot.capture([0., 0.])), 'direct-radius'),
    (dict(mode='power', input_weights=_ArraySnapshot.capture([0., 0.]),
          backend_radii=_ArraySnapshot.capture([0., 0.])), 'representation shift'),
])
def test_private_local_data_rejects_inconsistent_snapshots(updates, message):
    result = pv2.compute([[.25, .5], [.75, .5]], domain=pv2.Box(((0., 1.),)*2))
    with pytest.raises(ValueError, match=message):
        replace(result._data, **updates)
    with pytest.raises(ValueError, match='BoundaryAttribution'):
        _build_tessellation_result(result._data, contacts=[])
