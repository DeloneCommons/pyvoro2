"""High-level 2D API for planar Voronoi and power tessellations."""

from __future__ import annotations

from typing import Any, Literal, Sequence

import warnings

import numpy as np

from .._internal.boundary_attribution import attribute, bind_contacts, project_contacts
from ..contacts import BoundaryAttribution, _requested_products
from .._internal.native_evidence import (
    ContactCapture, LocalData, NativeEvidence, capture_native_evidence, collect_local,
)

from .._internal.cell_output import add_empty_cells_inplace, remap_ids_inplace
from .._internal.inputs import (
    coerce_native_block_parameters,
    coerce_nonnegative_scalar_or_vector,
    coerce_nonnegative_vector,
    coerce_point_array,
    validate_forward_mode,
    validate_duplicate_check_mode,
    validate_duplicate_options,
)
from .._internal.generator_preparation import (
    prepare_generators,
    prepare_temporary_generators,
    validate_compute_internal_ids,
)
from .._internal.power_input import ResolvedPowerInput, resolve_power_input
from .._internal.validation import (
    CPP_INT_MAX,
    require_bool,
    require_nonnegative_finite_real,
    require_optional_bool,
    require_optional_nonnegative_finite_real,
    require_positive_finite_real,
    require_positive_index,
    require_string_choice,
)
from ..result import (
    TessellationResult, _TypedResult, _build_tessellation_result, _local_contacts,
)
from .._internal.planar.domain_geometry import geometry2d
from .diagnostics import (
    TessellationDiagnostics,
    TessellationError,
    _analyze_tessellation,
)
from .domains import Box, RectangularCell
from .normalize import normalize_edges, normalize_vertices

_core2d = None
_CORE2D_IMPORT_ERROR: BaseException | None = None


Domain2D = Box | RectangularCell


class _DefaultOutput(str):
    """String sentinel whose public signature representation is ``'result'``."""


_DEFAULT_OUTPUT = _DefaultOutput('result')


def _strip_internal_geometry_inplace(
    cells: list[dict[str, Any]],
    *,
    keep_vertices: bool,
    keep_adjacency: bool,
    keep_edges: bool,
) -> None:
    """Drop internal geometry fields that were requested only for analysis.

    Normalization may require temporary raw vertices/edges even when those
    fields are not requested in the returned dictionaries.
    """

    for cell in cells:
        if not keep_vertices:
            cell.pop('vertices', None)
        if not keep_adjacency:
            cell.pop('adjacency', None)
        if not keep_edges:
            cell.pop('edges', None)
            cell.pop('_contacts', None)
            continue


def _require_core2d():
    """Return the compiled 2D extension module or raise a helpful ImportError."""

    global _core2d, _CORE2D_IMPORT_ERROR
    if _core2d is None and _CORE2D_IMPORT_ERROR is None:
        try:
            from importlib import import_module

            _core2d = import_module('.._core2d', __package__)
        except Exception as exc:  # pragma: no cover
            _CORE2D_IMPORT_ERROR = exc
    if _core2d is None:  # pragma: no cover
        raise ImportError(
            "pyvoro2 C++ extension module '_core2d' is not available. "
            'Install a prebuilt wheel with planar support or build from '
            'source to use pyvoro2.planar.compute/locate/ghost_cells.'
        ) from _CORE2D_IMPORT_ERROR
    return _core2d


def _warn_if_scale_suspicious(
    *, pts: np.ndarray, domain: Domain2D, stacklevel: int = 3,
) -> None:
    """Warn if the planar coordinate scale is likely to be problematic."""

    if pts.size == 0:
        return

    geom = geometry2d(domain)
    (lx, ly), _area = geom._lengths_and_area()
    length_scale = max(float(lx), float(ly), 0.0)
    if not np.isfinite(length_scale) or length_scale <= 0.0:
        return

    if length_scale < 1e-3:
        warnings.warn(
            'The planar domain length scale appears very small '
            f'(L≈{length_scale:.3g}). pyvoro2 reserves distances through '
            '1e-5 for backend safety, and Voro++ uses other fixed absolute '
            'tolerances. Consider rescaling your coordinates before calling '
            'pyvoro2.planar.',
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    elif length_scale > 1e9:
        warnings.warn(
            'The planar domain length scale appears very large '
            f'(L≈{length_scale:.3g}). Floating-point precision may be poor at '
            'this scale; consider rescaling your coordinates.',
            RuntimeWarning,
            stacklevel=stacklevel,
        )


def _resolve_compute_output(
    *,
    output: object,
    normalize: object,
) -> tuple[
    Literal['result', 'cells'],
    Literal['none', 'vertices', 'topology'],
]:
    """Validate and resolve the planar output selector."""

    output_value = require_string_choice(
        output,
        name='output',
        choices=('result', 'cells'),
    )
    normalize_value = require_string_choice(
        normalize,
        name='normalize',
        choices=('none', 'vertices', 'topology'),
    )

    resolved: Literal['result', 'cells'] = (
        'result' if output_value == 'result' else 'cells'
    )

    if normalize_value != 'none':
        if resolved == 'cells':
            raise ValueError(
                'output="cells" cannot be combined with normalization; '
                'use output="result"'
            )
        resolved = 'result'

    return resolved, normalize_value  # type: ignore[return-value]


def _finish_compute_output(
    *,
    output: Literal['result', 'cells'],
    return_diagnostics: bool,
    domain: Domain2D,
    mode: Literal['standard', 'power'],
    sites: np.ndarray,
    ids: np.ndarray | None,
    cells: list[dict[str, Any]],
    power_input: ResolvedPowerInput,
    diagnostics: TessellationDiagnostics | None,
    normalized_vertices: object | None,
    normalized_topology: object | None,
    boundaries_available: bool,
    contacts: BoundaryAttribution | None,
    contact_capture: ContactCapture | None,
) -> (
    TessellationResult
    | list[dict[str, Any]]
    | tuple[list[dict[str, Any]], TessellationDiagnostics]
):
    """Return structured output or the explicit raw output shape."""

    if output == 'cells':
        if contacts is not None:
            project_contacts(cells, contacts)
        if return_diagnostics:
            assert diagnostics is not None
            return cells, diagnostics
        return cells

    return _build_tessellation_result(
        dimension=2,
        domain=domain,
        mode=mode,
        sites=sites,
        ids=ids,
        cells=cells,
        power_input=power_input,
        tessellation_diagnostics=diagnostics,
        normalized_vertices=normalized_vertices,
        normalized_topology=normalized_topology,
        boundaries_available=boundaries_available,
        contacts=contacts,
        contact_capture=contact_capture,
    )


def compute(
    points: Sequence[Sequence[float]] | np.ndarray,
    *,
    domain: Domain2D,
    ids: Sequence[int] | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5,
    duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10,
    block_size: float | None = None,
    blocks: tuple[int, int] | None = None,
    init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_vertices: bool = True,
    return_adjacency: bool = True,
    return_edges: bool = True,
    contacts: Literal['retain', 'identity', 'reciprocal'] | None = None,
    boundary_measures: bool = False,
    complex: Literal['established'] | None = None,
    contact_tol: float | None = None,
    include_empty: bool = False,
    return_diagnostics: bool = False,
    output: Literal['result', 'cells'] = _DEFAULT_OUTPUT,
    normalize: Literal['none', 'vertices', 'topology'] = 'none',
    normalization_tol: float | None = None,
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_area_tol_rel: float = 1e-8,
    tessellation_area_tol_abs: float = 1e-12,
) -> (
    list[dict[str, Any]]
    | tuple[list[dict[str, Any]], TessellationDiagnostics]
    | TessellationResult
):
    """Compute planar Voronoi or power tessellation cells.

    Supported domains:
      - :class:`~pyvoro2.planar.domains.Box`
      - :class:`~pyvoro2.planar.domains.RectangularCell`

    By default, planar compute returns one
    :class:`~pyvoro2.TessellationResult`. Set ``output="cells"`` for the
    explicit raw cell list, or ``(cells, diagnostics)``
    when ``return_diagnostics=True``. Structured results always carry computed
    diagnostics inside ``result.tessellation_diagnostics`` and never return a
    tuple.

    Wrapper-level normalization convenience is also available via
    ``normalize='vertices'`` or ``'topology'``. Any request for normalized
    output returns a :class:`~pyvoro2.TessellationResult`.
    The normalized structures intentionally carry their own augmented cell
    copies, so the raw ``cells`` field can stay lightweight even when internal
    geometry was needed for diagnostics or normalization.

    ``contacts=None`` is plain compute. "retain" keeps immutable evidence for
    explicit later derivation; "identity" requests established images/walls;
    "reciprocal" also requests correspondence. ``boundary_measures=True``
    independently requests directed observed lengths. Explicit requests require
    structured output. ``complex="established"`` requests oriented observed
    incidence and reciprocal contacts. Check ``result.complex.ok`` before
    ``result.complex.metric.ok``. The default ``None`` skips assembly.
    ``contact_tol`` replaces the default owner distance
    allowance (1e-10 times the enclosed local box diagonal). Diagnostics promote
    reciprocity; topology and periodic vertex normalization promote identity. Private
    evidence is captured even when raw geometry is disabled; raw geometry flags
    still control returned dictionaries. Normalized copies retain their inputs.
    Captured structured edges expose ``native_label`` and ``occurrence`` for
    contact-table joins, without derived adjacency fields. Result derivation
    publishes cumulative products and replaces attached normalization selections
    without rebuilding geometry. Plain output retains low-level adjacency labels.

    ``tessellation_check='diagnose'`` attaches the completed diagnostics without
    acting on failure. ``'warn'`` emits one summary warning when the final
    diagnostic is not okay, and ``'raise'`` raises
    :class:`~pyvoro2.planar.TessellationError` in the same case.
    ``tessellation_require_reciprocity=None`` preserves the default requirement
    for periodic standard and power tessellations; ``False`` retains optional
    reciprocity findings without making them fatal.

    In ``mode='power'``, supply exactly one of ``weights`` or ``radii``.
    Mathematical weights follow the power convention
    ``||x - p_i||^2 - w_i`` and have squared-length units; positive, zero, and
    negative finite weights are valid when the common-shift conversion remains
    finite and representable. Non-finite input or overflow during conversion
    raises ``ValueError`` before native computation. Finite representability
    does not guarantee a numerically resolvable native tessellation. Voro++
    evaluates radical geometry with binary64 squared-radius arithmetic, so very
    large absolute ``radii**2`` values or genuine weight ranges relative to
    squared coordinate/domain scales can lose geometric resolution. There is no
    universal safe cutoff: the onset depends on scale, geometry, platform, and
    compiler, and periodic power tessellations are a particularly sensitive
    regime.
    pyvoro2 converts valid weights to non-negative backend radii with one common
    global shift, so adding the same constant to every weight does not change
    the diagram. Radii have length units and are a non-unique backend
    representation, not necessarily physical radii. Standard mode rejects both
    ``weights`` and ``radii`` because neither representation has meaning there.

    ``init_mem`` and explicit length-2 ``blocks`` must contain positive exact
    non-Boolean integers in the C++ ``int`` range. ``block_size``, when
    supplied, must be positive and finite. Points and radii are validated for
    shape and finiteness before construction, and the aggregate estimate of
    known eager native construction allocations may be at most exactly 1 GiB.
    Generators must lie in each non-periodic half-open interval ``[lo, hi)``;
    periodic axes are remapped before native dispatch. Backend-unsafe pairs at
    squared distance at most ``1e-10`` always raise. ``duplicate_check`` and
    its threshold/wrap options control only diagnostics above that floor.
    """

    result, _ = _compute(
        points,
        domain=domain,
        ids=ids,
        duplicate_check=duplicate_check,
        duplicate_threshold=duplicate_threshold,
        duplicate_wrap=duplicate_wrap,
        duplicate_max_pairs=duplicate_max_pairs,
        block_size=block_size,
        blocks=blocks,
        init_mem=init_mem,
        mode=mode,
        weights=weights,
        radii=radii,
        return_vertices=return_vertices,
        return_adjacency=return_adjacency,
        return_edges=return_edges,
        contacts=contacts,
        boundary_measures=boundary_measures,
        complex=complex,
        contact_tol=contact_tol,
        include_empty=include_empty,
        return_diagnostics=return_diagnostics,
        output=output,
        normalize=normalize,
        normalization_tol=normalization_tol,
        tessellation_check=tessellation_check,
        tessellation_require_reciprocity=tessellation_require_reciprocity,
        tessellation_area_tol_rel=tessellation_area_tol_rel,
        tessellation_area_tol_abs=tessellation_area_tol_abs,
    )
    if complex is not None:
        result.derive_complex(source=complex)
    return result


def _normalization_cells(data: LocalData):
    """Prepare editable input to the existing planar normalization stages."""
    cells = []
    anchors = data.anchors.view()
    measures = data.measures.view()
    for i, g in enumerate(data.generators):
        cell = dict(id=i, site=anchors[i].tolist(), area=float(measures[i]),
                    vertices=[(anchors[i]+v).tolist() for v in g.local_vertices],
                    edges=[dict(adjacent_cell=b.native_label, vertices=list(b.vertices))
                           for b in g.boundaries])
        if not g.computed:
            cell['empty'] = True
        cells.append(cell)
    remap_ids_inplace(cells, np.asarray(data.external_ids), boundary_key='edges')
    if data.capture is not None:
        bind_contacts(cells, data.capture)
    return cells


def _compute_typed(points, *, return_geometry=True, **kwargs) -> _TypedResult:
    """Private typed route using the normal request union and native solve."""
    geometry = require_bool(return_geometry, name='return_geometry')
    result, _ = _compute(points, _local_geometry=geometry, **kwargs)
    if kwargs.get('complex') is not None:
        result.derive_complex(source=kwargs['complex'])
    return result


def _compute_local(points, **kwargs) -> LocalData:
    """Read back the immutable operands of the private typed route."""
    return _compute_typed(points, **kwargs)._data


def _compute_with_native_evidence(points, **kwargs):
    """Compute once with owned native operands and local geometry for G1a."""
    return _compute(points, _capture_native=True, **kwargs)


def _compute(
    points: Sequence[Sequence[float]] | np.ndarray,
    *,
    domain: Domain2D,
    ids: Sequence[int] | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5,
    duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10,
    block_size: float | None = None,
    blocks: tuple[int, int] | None = None,
    init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_vertices: bool = True,
    return_adjacency: bool = True,
    return_edges: bool = True,
    contacts: Literal['retain', 'identity', 'reciprocal'] | None = None,
    boundary_measures: bool = False,
    complex: Literal['established'] | None = None,
    contact_tol: float | None = None,
    include_empty: bool = False,
    return_diagnostics: bool = False,
    output: Literal['result', 'cells'] = _DEFAULT_OUTPUT,
    normalize: Literal['none', 'vertices', 'topology'] = 'none',
    normalization_tol: float | None = None,
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_area_tol_rel: float = 1e-8,
    tessellation_area_tol_abs: float = 1e-12,
    _capture_native: bool = False,
    _local_geometry: bool | None = None,
) -> tuple[Any, NativeEvidence | None]:

    resolved_output, normalize = _resolve_compute_output(
        output=output,
        normalize=normalize,
    )
    reference = None
    mode = validate_forward_mode(mode)  # type: ignore[assignment]
    duplicate_check = validate_duplicate_check_mode(  # type: ignore[assignment]
        duplicate_check
    )
    tessellation_check = require_string_choice(  # type: ignore[assignment]
        tessellation_check,
        name='tessellation_check',
        choices=('none', 'diagnose', 'warn', 'raise'),
    )
    products = _requested_products(contacts, boundary_measures, retain=True)
    if complex is not None:
        require_string_choice(complex, name='complex', choices=('established',))
        products |= {'identity', 'reciprocal'}
    retain_contacts = contacts is not None or bool(products)
    contact_tol_value = require_optional_nonnegative_finite_real(
        contact_tol, name='contact_tol')
    if retain_contacts and resolved_output != 'result':
        raise ValueError(
            'contacts/boundary_measures/complex require structured output="result"')
    if return_diagnostics or tessellation_check != 'none':
        products |= {'identity', 'reciprocal'}
    contact_capture = None
    contacts = None
    duplicate_threshold_value, duplicate_wrap_value, duplicate_max_pairs_value = (
        validate_duplicate_options(
            threshold=duplicate_threshold,
            wrap=duplicate_wrap,
            max_pairs=duplicate_max_pairs,
        )
    )
    user_return_vertices = require_bool(
        return_vertices,
        name='return_vertices',
    )
    user_return_adjacency = require_bool(
        return_adjacency,
        name='return_adjacency',
    )
    user_return_edges = require_bool(return_edges, name='return_edges')
    include_empty_value = require_bool(include_empty, name='include_empty')
    return_diagnostics_value = require_bool(
        return_diagnostics,
        name='return_diagnostics',
    )
    tessellation_require_reciprocity_value = require_optional_bool(
        tessellation_require_reciprocity,
        name='tessellation_require_reciprocity',
    )
    normalization_tol_value = (
        None
        if normalization_tol is None
        else require_positive_finite_real(
            normalization_tol,
            name='normalization_tol',
        )
    )
    area_tol_rel_value = require_nonnegative_finite_real(
        tessellation_area_tol_rel,
        name='tessellation_area_tol_rel',
    )
    area_tol_abs_value = require_nonnegative_finite_real(
        tessellation_area_tol_abs,
        name='tessellation_area_tol_abs',
    )
    init_mem_value = require_positive_index(
        init_mem,
        name='init_mem',
        maximum=CPP_INT_MAX,
    )
    blocks_value, block_size_value = coerce_native_block_parameters(
        blocks=blocks,
        block_size=block_size,
        dim=2,
    )
    pts = coerce_point_array(points, name='points', dim=2)
    n = int(pts.shape[0])
    power_input = resolve_power_input(
        mode=mode,
        weights=weights,
        radii=radii,
        n=n,
    )
    rr = power_input.backend_radii

    geom = geometry2d(domain)
    bounds = geom.native_bounds
    prepared = prepare_generators(
        pts,
        geometry=geom,
        operation='compute',
        external_ids=ids,
        backend_radii=rr,
        duplicate_check=duplicate_check,
        duplicate_threshold=duplicate_threshold_value,
        duplicate_wrap=duplicate_wrap_value,
        duplicate_max_pairs=duplicate_max_pairs_value,
        warning_stacklevel=5,
    )
    pts = prepared.input_points_cart
    pts_native = prepared.native_points
    ids_internal = prepared.internal_ids
    ids_user = prepared.external_ids if ids is not None else None
    rr = prepared.backend_radii
    _warn_if_scale_suspicious(pts=pts, domain=domain, stacklevel=4)
    nx, ny = geom.resolve_block_counts(
        n_sites=n,
        blocks=blocks_value,
        block_size=block_size_value,
    )

    periodic = bool(geom.has_any_periodic_axis)
    if normalize == 'topology' or (periodic and normalize == 'vertices'):
        products |= {'identity'}
    capture_native = _capture_native or retain_contacts or bool(products)
    native_records = [] if capture_native else None
    capture_args = () if native_records is None else (native_records,)
    need_diag = return_diagnostics_value or tessellation_check != 'none'
    need_norm_vertices = normalize in ('vertices', 'topology')
    need_norm_topology = normalize == 'topology'

    need_periodic_norm_geometry = bool(need_norm_vertices and periodic)

    internal_return_vertices = (
        user_return_vertices or need_norm_vertices
    )
    internal_return_adjacency = user_return_adjacency
    internal_return_edges = (
        user_return_edges
        or need_norm_topology
        or need_periodic_norm_geometry
    )

    periodic_flags = geom.periodic_axes
    opts = (
        internal_return_vertices,
        internal_return_adjacency,
        internal_return_edges,
    )
    if _local_geometry is not None:
        payload = _local_geometry or capture_native
        opts = (payload or need_norm_vertices, _local_geometry, payload)
        capture_args = (None, True)

    core = _require_core2d()

    if mode == 'standard':
        cells = core.compute_box_standard(
            pts_native,
            ids_internal,
            bounds,
            (nx, ny),
            periodic_flags,
            init_mem_value,
            opts,
            *capture_args,
        )
    elif mode == 'power':
        assert rr is not None
        cells = core.compute_box_power(
            pts_native,
            ids_internal,
            rr,
            bounds,
            (nx, ny),
            periodic_flags,
            init_mem_value,
            opts,
            *capture_args,
        )
    else:
        raise ValueError(f'unknown mode: {mode}')
    if _local_geometry is not None:
        data = collect_local(
            prepared, cells, domain=domain, mode=mode, power_input=power_input,
            opts=opts, geometry=_local_geometry, retain=capture_native,
            contact_tol=contact_tol_value,
            lattice=np.diag([hi - lo for lo, hi in bounds]),
        )
        contacts = _local_contacts(data, products)
        vertices = topology = None
        if need_norm_vertices:
            editable = _normalization_cells(data)
            vertices = normalize_vertices(
                editable, domain=domain, tol=normalization_tol_value,
                contacts=contacts, copy_cells=True)
            if need_norm_topology:
                topology = normalize_edges(vertices, domain=domain,
                                           tol=normalization_tol_value,
                                           copy_cells=False)
        return _TypedResult(data, contacts, normalized_vertices=vertices,
                            normalized_topology=topology), None
    validate_compute_internal_ids(cells, n=n, mode=mode)

    if capture_native:
        reference = capture_native_evidence(
            prepared, native_records, cells, domain=domain, mode=mode,
            power_input=power_input,
            lattice=np.diag([hi - lo for lo, hi in bounds]),
        )

    if mode == 'power' and include_empty_value:
        add_empty_cells_inplace(
            cells,
            n=n,
            sites=prepared.primary_points_cart,
            opts=opts,
            measure_key='area',
            boundary_key='edges',
        )

    if ids_user is not None:
        remap_ids_inplace(cells, ids_user, boundary_key='edges')

    if retain_contacts or products:
        contact_capture = ContactCapture(reference, contact_tol_value)
        if products:
            contacts = attribute(reference, contact_tol_value, products=products,
                                 _capture=contact_capture)
        bind_contacts(cells, contact_capture)

    diag: TessellationDiagnostics | None = None
    if need_diag:
        expected = ids_user.tolist() if ids_user is not None else list(range(n))
        if tessellation_require_reciprocity_value is None:
            tessellation_require_reciprocity_value = bool(periodic) and mode in (
                'standard',
                'power',
            )
        diag = _analyze_tessellation(
            cells,
            domain,
            contacts=contacts,
            expected_ids=expected,
            mode=mode,
            area_tol_rel=area_tol_rel_value,
            area_tol_abs=area_tol_abs_value,
            check_reciprocity=True,
            reciprocity_required=bool(
                tessellation_require_reciprocity_value
            ),
            mark_edges=bool(periodic),
        )

        if tessellation_check in ('warn', 'raise'):
            if not diag.ok:
                msg = (
                    f'tessellation_check failed (mode={mode!r}): '
                    f'area_ratio={diag.area_ratio:g}, '
                    f'orphan_edges={diag.n_edges_orphan}, '
                    f'mismatched_edges={diag.n_edges_mismatched}'
                )
                if tessellation_check == 'raise':
                    raise TessellationError(msg, diag)
                warnings.warn(msg, stacklevel=3)

    normalized_vertices = None
    normalized_topology = None
    if need_norm_vertices:
        normalized_vertices = normalize_vertices(
            cells,
            domain=domain,
            tol=normalization_tol_value,
            contacts=contacts,
            copy_cells=True,
        )
        if need_norm_topology:
            normalized_topology = normalize_edges(
                normalized_vertices,
                domain=domain,
                tol=normalization_tol_value,
                copy_cells=False,
            )

    _strip_internal_geometry_inplace(
        cells,
        keep_vertices=user_return_vertices,
        keep_adjacency=user_return_adjacency,
        keep_edges=user_return_edges,
    )

    result = _finish_compute_output(
        output=resolved_output,
        return_diagnostics=return_diagnostics_value,
        domain=domain,
        mode=mode,
        sites=pts,
        ids=ids_user,
        cells=cells,
        power_input=power_input,
        diagnostics=diag,
        normalized_vertices=normalized_vertices,
        normalized_topology=normalized_topology,
        boundaries_available=user_return_edges,
        contacts=contacts,
        contact_capture=contact_capture,
    )
    return result, reference


def locate(
    points: Sequence[Sequence[float]] | np.ndarray,
    queries: Sequence[Sequence[float]] | np.ndarray,
    *,
    domain: Domain2D,
    ids: Sequence[int] | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5,
    duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10,
    block_size: float | None = None,
    blocks: tuple[int, int] | None = None,
    init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    radii: Sequence[float] | np.ndarray | None = None,
    return_owner_position: bool = False,
) -> dict[str, np.ndarray]:
    """Locate the owning generator for each planar query point.

    ``init_mem`` and explicit length-2 ``blocks`` use positive exact-integer
    semantics; ``block_size`` is positive and finite. Malformed or non-finite
    points, queries, radii, domains, and over-cap known eager native allocation
    estimates raise ``ValueError`` before construction.
    Generator points use the same half-open containment and mandatory duplicate
    safety as :func:`compute`; locate queries themselves are not inserted and
    retain their existing query semantics.
    The complete batch is checked before native construction for safe query
    remapping, worklist indices and integer owner-image corrections. Unsupported
    arithmetic raises ``ValueError`` naming the query row and operation, also
    for ID-only calls. Queries are not snapped or prepared as generators;
    admission does not guarantee accuracy for arbitrary remote queries.
    """

    mode = validate_forward_mode(mode)  # type: ignore[assignment]
    duplicate_check = validate_duplicate_check_mode(  # type: ignore[assignment]
        duplicate_check
    )
    duplicate_threshold_value, duplicate_wrap_value, duplicate_max_pairs_value = (
        validate_duplicate_options(
            threshold=duplicate_threshold,
            wrap=duplicate_wrap,
            max_pairs=duplicate_max_pairs,
        )
    )
    return_owner_position_value = require_bool(
        return_owner_position,
        name='return_owner_position',
    )
    init_mem_value = require_positive_index(
        init_mem,
        name='init_mem',
        maximum=CPP_INT_MAX,
    )
    blocks_value, block_size_value = coerce_native_block_parameters(
        blocks=blocks,
        block_size=block_size,
        dim=2,
    )
    pts = coerce_point_array(points, name='points', dim=2)
    q = coerce_point_array(queries, name='queries', dim=2)

    n = int(pts.shape[0])
    rr: np.ndarray | None = None
    if mode == 'power':
        if radii is None:
            raise ValueError('radii is required for mode="power"')
        rr = coerce_nonnegative_vector(radii, name='radii', n=n)
    geom = geometry2d(domain)
    bounds = geom.native_bounds
    prepared = prepare_generators(
        pts,
        geometry=geom,
        operation='locate',
        external_ids=ids,
        backend_radii=rr,
        duplicate_check=duplicate_check,
        duplicate_threshold=duplicate_threshold_value,
        duplicate_wrap=duplicate_wrap_value,
        duplicate_max_pairs=duplicate_max_pairs_value,
    )
    pts = prepared.input_points_cart
    pts_native = prepared.native_points
    ids_internal = prepared.internal_ids
    ids_user = prepared.external_ids if ids is not None else None
    rr = prepared.backend_radii
    _warn_if_scale_suspicious(pts=pts, domain=domain)
    nx, ny = geom.resolve_block_counts(
        n_sites=n,
        blocks=blocks_value,
        block_size=block_size_value,
    )

    periodic_flags = geom.periodic_axes
    core = _require_core2d()

    if mode == 'standard':
        found, owner_id, owner_pos = core.locate_box_standard(
            pts_native,
            ids_internal,
            bounds,
            (nx, ny),
            periodic_flags,
            init_mem_value,
            q,
        )
    elif mode == 'power':
        assert rr is not None
        found, owner_id, owner_pos = core.locate_box_power(
            pts_native,
            ids_internal,
            rr,
            bounds,
            (nx, ny),
            periodic_flags,
            init_mem_value,
            q,
        )
    else:
        raise ValueError(f'unknown mode: {mode}')

    owner_id = np.asarray(owner_id)
    found = np.asarray(found, dtype=bool)
    if ids_user is not None:
        out_ids = owner_id.astype(np.int64, copy=True)
        mask = out_ids >= 0
        if np.any(mask):
            out_ids[mask] = ids_user[out_ids[mask]]
        owner_id = out_ids

    out: dict[str, np.ndarray] = {
        'found': found,
        'owner_id': owner_id,
    }
    if return_owner_position_value:
        out['owner_pos'] = np.asarray(owner_pos, dtype=np.float64)
    return out


def ghost_cells(
    points: Sequence[Sequence[float]] | np.ndarray,
    queries: Sequence[Sequence[float]] | np.ndarray,
    *,
    domain: Domain2D,
    ids: Sequence[int] | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5,
    duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10,
    block_size: float | None = None,
    blocks: tuple[int, int] | None = None,
    init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    radii: Sequence[float] | np.ndarray | None = None,
    ghost_radius: float | Sequence[float] | np.ndarray | None = None,
    return_vertices: bool = True,
    return_adjacency: bool = True,
    return_edges: bool = True,
    include_empty: bool = True,
) -> list[dict[str, Any]]:
    """Compute ghost Voronoi/Laguerre cells at planar query points.

    ``init_mem`` and explicit length-2 ``blocks`` use positive exact-integer
    semantics; ``block_size`` is positive and finite. Malformed or non-finite
    points, queries, radii, domains, and over-cap known eager native allocation
    estimates raise ``ValueError`` before construction.
    Both persistent sites and each temporary ghost generator use half-open
    containment and mandatory duplicate safety. Periodic axes are remapped;
    an outside non-periodic ghost query raises instead of producing an empty
    ghost cell. Each query uses a fresh container with normal insertion of
    that ghost alone, with native ID INT_MAX and public record ID -1. Repeated
    queries (including different radii) remain independent. A dominated power
    cell is empty; include_empty=False omits it without renumbering queries.
    Missing primary insertion or sentinel selection raises ``RuntimeError``;
    only an inserted generator can produce a geometric empty cell.
    An empty persistent array leaves a domain/self-image-bounded cell.

    Nonempty query batches require n+1 to fit C++ int. Construction and
    persistent-site insertion repeat for every query; only one native container
    and cell workspace are live at once, with the existing per-construction
    1 GiB known eager allocation cap. Legacy neighbor labels remain limited:
    negative/seed labels need not identify walls or owners, and the positive
    INT_MAX marker can coincide with a legal external ID. Ghost boundary
    attribution is unavailable. For attributed queries, append one query with a
    fresh legal ID and appropriate power operand to ordinary G1a compute; repeat
    independently for other queries. This is an augmented tessellation, not a
    promise of bitwise identity with ghost_cells.
    """

    mode = validate_forward_mode(mode)  # type: ignore[assignment]
    duplicate_check = validate_duplicate_check_mode(  # type: ignore[assignment]
        duplicate_check
    )
    duplicate_threshold_value, duplicate_wrap_value, duplicate_max_pairs_value = (
        validate_duplicate_options(
            threshold=duplicate_threshold,
            wrap=duplicate_wrap,
            max_pairs=duplicate_max_pairs,
        )
    )
    return_vertices_value = require_bool(
        return_vertices,
        name='return_vertices',
    )
    return_adjacency_value = require_bool(
        return_adjacency,
        name='return_adjacency',
    )
    return_edges_value = require_bool(return_edges, name='return_edges')
    include_empty_value = require_bool(include_empty, name='include_empty')
    init_mem_value = require_positive_index(
        init_mem,
        name='init_mem',
        maximum=CPP_INT_MAX,
    )
    blocks_value, block_size_value = coerce_native_block_parameters(
        blocks=blocks,
        block_size=block_size,
        dim=2,
    )
    pts = coerce_point_array(points, name='points', dim=2)
    q = coerce_point_array(queries, name='queries', dim=2)

    n = int(pts.shape[0])
    m = int(q.shape[0])

    rr: np.ndarray | None = None
    gr: np.ndarray | None = None
    if mode == 'power':
        if radii is None:
            raise ValueError('radii is required for mode="power"')
        if ghost_radius is None:
            raise ValueError('ghost_radius is required for mode="power"')
        rr = coerce_nonnegative_vector(radii, name='radii', n=n)
        gr = coerce_nonnegative_scalar_or_vector(
            ghost_radius,
            name='ghost_radius',
            n=m,
            length_name='m',
        )
    geom = geometry2d(domain)
    bounds = geom.native_bounds
    prepared = prepare_generators(
        pts,
        geometry=geom,
        operation='ghost_cells',
        external_ids=ids,
        backend_radii=rr,
        duplicate_check=duplicate_check,
        duplicate_threshold=duplicate_threshold_value,
        duplicate_wrap=duplicate_wrap_value,
        duplicate_max_pairs=duplicate_max_pairs_value,
        reserve_ghost_id=True,
    )
    temporary = prepare_temporary_generators(
        q,
        persistent=prepared,
        geometry=geom,
        backend_radii=gr,
        duplicate_check=duplicate_check,
        duplicate_threshold=duplicate_threshold_value,
        duplicate_wrap=duplicate_wrap_value,
        duplicate_max_pairs=duplicate_max_pairs_value,
    )
    pts = prepared.input_points_cart
    pts_native = prepared.native_points
    q_native = temporary.native_points
    ids_internal = prepared.internal_ids
    ids_user = prepared.external_ids if ids is not None else None
    rr = prepared.backend_radii
    gr = temporary.backend_radii
    _warn_if_scale_suspicious(pts=pts, domain=domain)
    nx, ny = geom.resolve_block_counts(
        n_sites=n,
        blocks=blocks_value,
        block_size=block_size_value,
    )

    periodic_flags = geom.periodic_axes
    opts = (
        return_vertices_value,
        return_adjacency_value,
        return_edges_value,
    )

    core = _require_core2d()
    if mode == 'standard':
        cells = core.ghost_box_standard(
            pts_native,
            ids_internal,
            bounds,
            (nx, ny),
            periodic_flags,
            init_mem_value,
            opts,
            q_native,
        )
    elif mode == 'power':
        assert rr is not None
        assert gr is not None
        cells = core.ghost_box_power(
            pts_native,
            ids_internal,
            rr,
            bounds,
            (nx, ny),
            periodic_flags,
            init_mem_value,
            opts,
            q_native,
            gr,
        )
    else:
        raise ValueError(f'unknown mode: {mode}')

    if not include_empty_value:
        cells = [cell for cell in cells if not bool(cell.get('empty', False))]

    if ids_user is not None:
        remap_ids_inplace(cells, ids_user, boundary_key='edges')
    return cells
