"""Optional matplotlib-based visualization helpers for planar tessellations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Protocol

from ._internal.validation import require_unmasked, unmasked_sequence, unmasked_view
from .result import TessellationResult

if TYPE_CHECKING:  # pragma: no cover - import only for annotations
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class _SupportsPlanarBounds(Protocol):
    """Protocol for simple 2D domains that expose rectangular bounds."""

    bounds: tuple[tuple[float, float], tuple[float, float]]


def plot_tessellation(
    cells: Iterable[dict] | TessellationResult,
    *,
    ax: Axes | None = None,
    domain: _SupportsPlanarBounds | None = None,
    show_sites: bool = False,
    annotate_ids: bool = False,
) -> tuple[Figure, Axes]:
    """Plot planar cells using matplotlib.

    Args:
        cells: A planar tessellation result with geometry, or an iterable of
            raw planar cell dictionaries including ghost cells.
        ax: Optional existing matplotlib axes.
        domain: Optional planar domain. When it exposes ``bounds``, the domain
            rectangle is drawn as a simple outline.
        show_sites: If True, draw the reported cell sites.
        annotate_ids: If True, label cell IDs at their reported sites.

    Returns:
        ``(fig, ax)``.
    """

    import matplotlib.pyplot as plt

    if isinstance(cells, TessellationResult):
        if cells.dimension != 2 or not cells.has_boundaries:
            raise ValueError('plotting requires a 2D result with return_geometry=True')
        cells = cells.to_cells()
    require_unmasked(show_sites, name='show_sites')
    require_unmasked(annotate_ids, name='annotate_ids')
    bounds = getattr(domain, 'bounds', None)
    require_unmasked(bounds, name='domain.bounds')

    # Stage coordinates in drawing order. The input and edge collections may
    # be one-shot iterables, and the supplied axes may already contain artwork.
    pending = []
    for cell in unmasked_sequence(cells, name='cells'):
        vertices = unmasked_view(cell.get('vertices'), name='cell.vertices')
        edges = unmasked_sequence(cell.get('edges'), name='cell.edges')
        segments = []
        if vertices is not None and edges is not None:
            for edge in edges:
                vids = unmasked_view(edge.get('vertices', ()), name='edge.vertices')
                if len(vids) != 2:
                    continue
                i, j = int(vids[0]), int(vids[1])
                if i < 0 or j < 0 or i >= len(vertices) or j >= len(vertices):
                    continue
                vi, vj = vertices[i], vertices[j]
                segments.append(([vi[0], vj[0]], [vi[1], vj[1]]))

        site = cell.get('site')
        if site is not None and (show_sites or annotate_ids):
            require_unmasked(site, name='cell.site')
        label = cell.get('id', '?')
        if site is not None and annotate_ids:
            require_unmasked(label, name='cell.id')
        pending.append((segments, site, label))

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if bounds is not None:
        try:
            (xmin, xmax), (ymin, ymax) = bounds
        except (TypeError, ValueError):  # pragma: no cover - defensive
            pass
        else:
            ax.plot(
                [xmin, xmax, xmax, xmin, xmin],
                [ymin, ymin, ymax, ymax, ymin],
            )

    for segments, site, label in pending:
        for x, y in segments:
            ax.plot(x, y)
        if site is not None and show_sites:
            ax.plot([float(site[0])], [float(site[1])], marker='o', linestyle='None')
        if site is not None and annotate_ids:
            ax.text(float(site[0]), float(site[1]), str(label))

    ax.set_aspect('equal', adjustable='box')
    return fig, ax
