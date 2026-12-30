"""Optional matplotlib-based visualization helpers for planar tessellations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Protocol

from ._internal.validation import iter_unmasked, require_unmasked, unmasked_view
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
    bounds = unmasked_view(getattr(domain, 'bounds', None), name='domain.bounds')
    outline = None
    if bounds is not None:
        try:
            (xmin, xmax), (ymin, ymax) = bounds
        except (TypeError, ValueError):  # pragma: no cover - defensive
            pass
        else:
            xmin, xmax, ymin, ymax = map(float, (xmin, xmax, ymin, ymax))
            outline = ([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin])

    # Each producer can reuse its buffers as soon as we ask for the next item.
    # Stage only independent drawing values, in the original command order.
    pending = []
    for cell in iter_unmasked(cells, name='cells'):
        site = cell.get('site') if show_sites or annotate_ids else None
        label = None
        if site is not None:
            site = unmasked_view(site, name='cell.site')
            site = float(site[0]), float(site[1])
            if annotate_ids:
                label = str(require_unmasked(cell.get('id', '?'), name='cell.id'))

        vertices = unmasked_view(cell.get('vertices'), name='cell.vertices')
        edges = cell.get('edges')
        segments = []
        if edges is not None:
            for edge in iter_unmasked(edges, name='cell.edges'):
                if vertices is None:
                    continue
                vids = unmasked_view(edge.get('vertices', ()), name='edge.vertices')
                if len(vids) != 2:
                    continue
                i, j = int(vids[0]), int(vids[1])
                if i < 0 or j < 0 or i >= len(vertices) or j >= len(vertices):
                    continue
                vi, vj = vertices[i], vertices[j]
                segments.append(([float(vi[0]), float(vj[0])],
                                 [float(vi[1]), float(vj[1])]))
        pending.append((segments, site, label))

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if outline is not None:
        ax.plot(*outline)

    for segments, site, label in pending:
        for x, y in segments:
            ax.plot(x, y)
        if site is not None and show_sites:
            ax.plot([site[0]], [site[1]], marker='o', linestyle='None')
        if label is not None:
            ax.text(*site, label)

    ax.set_aspect('equal', adjustable='box')
    return fig, ax
