from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import pyvoro2
import pyvoro2.api as api3d


def _box() -> pyvoro2.Box:
    return pyvoro2.Box(bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))


def test_compute_rejects_nonfinite_points() -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [np.nan, 0.0, 0.0]], dtype=float)
    with pytest.raises(ValueError, match='finite'):
        pyvoro2.compute(
            pts,
            domain=dom,
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )


def test_locate_rejects_nonfinite_queries() -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.7, 0.6, 0.5]], dtype=float)
    q = np.array([[0.1, 0.2, np.inf]], dtype=float)
    with pytest.raises(ValueError, match='finite'):
        pyvoro2.locate(pts, q, domain=dom)


def test_power_mode_rejects_negative_radii() -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.7, 0.6, 0.5]], dtype=float)
    rr = np.array([0.1, -0.2], dtype=float)
    with pytest.raises(ValueError, match='non-negative'):
        pyvoro2.compute(
            pts,
            domain=dom,
            mode='power',
            radii=rr,
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )


def test_ghost_cells_rejects_negative_ghost_radius() -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.7, 0.6, 0.5]], dtype=float)
    q = np.array([[0.2, 0.2, 0.2]], dtype=float)
    rr = np.array([0.1, 0.2], dtype=float)
    with pytest.raises(ValueError, match='ghost_radius'):
        pyvoro2.ghost_cells(
            pts,
            q,
            domain=dom,
            mode='power',
            radii=rr,
            ghost_radius=-1.0,
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )


def test_ids_must_be_unique_and_nonnegative() -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.7, 0.6, 0.5]], dtype=float)

    with pytest.raises(ValueError, match='unique'):
        pyvoro2.compute(
            pts,
            domain=dom,
            ids=[0, 0],
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )

    with pytest.raises(ValueError, match='non-negative'):
        pyvoro2.compute(
            pts,
            domain=dom,
            ids=[-1, 2],
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )


def test_duplicate_check_argument_raises_before_cpp() -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]], dtype=float)

    with pytest.raises(pyvoro2.DuplicateError):
        pyvoro2.compute(
            pts,
            domain=dom,
            duplicate_check='raise',
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )

    # locate/ghost_cells also support the same pre-check.
    q = np.array([[0.3, 0.3, 0.3]], dtype=float)
    with pytest.raises(pyvoro2.DuplicateError):
        pyvoro2.locate(pts, q, domain=dom, duplicate_check='raise')
    with pytest.raises(pyvoro2.DuplicateError):
        pyvoro2.ghost_cells(
            pts,
            q,
            domain=dom,
            duplicate_check='raise',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )


def test_duplicate_check_argument_warns(monkeypatch) -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.1001, 0.2, 0.3]], dtype=float)

    # Isolate optional safe-above-floor warning behavior from native geometry.
    def fake_compute_box_standard(
        pts, ids_internal, bounds, blocks, periodic_flags, init_mem, opts
    ):
        # Minimal stub cells.
        return [{'id': int(i), 'volume': 0.0} for i in range(len(pts))]

    fake_core = SimpleNamespace(
        compute_box_standard=fake_compute_box_standard,
    )
    monkeypatch.setattr(api3d, '_core', fake_core)
    monkeypatch.setattr(api3d, '_CORE_IMPORT_ERROR', None)

    with pytest.warns(RuntimeWarning):
        pyvoro2.compute(
            pts,
            domain=dom,
            duplicate_check='warn',
            duplicate_threshold=1e-3,
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )


def test_compute_rejects_invalid_block_specification() -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.7, 0.6, 0.5]], dtype=float)

    with pytest.raises(ValueError, match='blocks'):
        pyvoro2.compute(
            pts,
            domain=dom,
            blocks=(2, 2),
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )

    with pytest.raises(ValueError, match='positive'):
        pyvoro2.compute(
            pts,
            domain=dom,
            blocks=(2, 0, 2),
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )

    with pytest.raises(ValueError, match='block_size'):
        pyvoro2.compute(
            pts,
            domain=dom,
            block_size=np.nan,
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )


@pytest.mark.parametrize(
    ('func', 'kwargs'),
    [
        (
            pyvoro2.compute,
            dict(
                output='cells',
                return_vertices=False,
                return_adjacency=False,
                return_faces=False,
            ),
        ),
        (pyvoro2.locate, dict(queries=np.array([[0.2, 0.2, 0.2]], dtype=float))),
        (
            pyvoro2.ghost_cells,
            dict(
                queries=np.array([[0.2, 0.2, 0.2]], dtype=float),
                return_vertices=False,
                return_adjacency=False,
                return_faces=False,
            ),
        ),
    ],
)
def test_public_wrappers_reject_invalid_duplicate_check(func, kwargs) -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.7, 0.6, 0.5]], dtype=float)

    with pytest.raises(ValueError, match='duplicate_check'):
        if func is pyvoro2.compute:
            func(pts, domain=dom, duplicate_check='bad', **kwargs)
        else:
            queries = kwargs.pop('queries')
            func(pts, queries, domain=dom, duplicate_check='bad', **kwargs)


def test_power_mode_rejects_nonfinite_radii_and_ghost_radius() -> None:
    dom = _box()
    pts = np.array([[0.1, 0.2, 0.3], [0.7, 0.6, 0.5]], dtype=float)
    rr = np.array([0.1, np.inf], dtype=float)
    q = np.array([[0.2, 0.2, 0.2]], dtype=float)

    with pytest.raises(ValueError, match='finite'):
        pyvoro2.compute(
            pts,
            domain=dom,
            mode='power',
            radii=rr,
            output='cells',
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )

    with pytest.raises(ValueError, match='finite'):
        pyvoro2.ghost_cells(
            pts,
            q,
            domain=dom,
            mode='power',
            radii=np.array([0.1, 0.2], dtype=float),
            ghost_radius=np.nan,
            return_vertices=False,
            return_adjacency=False,
            return_faces=False,
        )
