"""High-level API for computing Voronoi tessellations."""

from __future__ import annotations

from typing import Any, Literal, Sequence, overload

import warnings

import numpy as np

from ._internal.boundary_attribution import attribute, project_contacts
from .contacts import BoundaryAttribution, _requested_products
from ._internal.native_evidence import (
    ContactCapture, NativeEvidence, capture_native_evidence, collect_local,
)

from .domains import Box, OrthorhombicCell, PeriodicCell
from ._internal.spatial.domain_utils import domain_length_scale
from ._internal.cell_output import (
    DEFAULT_FALSE, DEFAULT_TRUE, bind_contacts, diagnostic_rows, geometry_options,
)
from ._internal.inputs import (
    coerce_native_block_parameters,
    coerce_nonnegative_scalar_or_vector,
    coerce_nonnegative_vector,
    coerce_point_array,
    validate_forward_mode,
    validate_duplicate_check_mode,
    validate_duplicate_options,
)
from ._internal.generator_preparation import (
    prepare_generators,
    prepare_temporary_generators,
    validate_compute_internal_ids,
)
from ._internal.spatial.domain_geometry import _NativePeriodicSnapshot, geometry3d
from ._internal.power_input import resolve_power_input
from ._internal.validation import (
    CPP_INT_MAX,
    require_bool,
    require_nonnegative_finite_real,
    require_optional_bool,
    require_optional_nonnegative_finite_real,
    require_positive_index,
    require_string_choice,
    require_unmasked,
)
from .diagnostics import (
    TessellationDiagnostics,
    TessellationError,
    _analyze_tessellation,
)
from .result import (
    TessellationResult, _build_tessellation_result, _local_contacts,
)

# The compiled C++ extension is loaded only when a geometry operation needs it.
# Documentation builds and inverse-only imports therefore work without a
# compiled wheel and do not pay the native-import cost.
_core = None
_CORE_IMPORT_ERROR: BaseException | None = None


def _require_core():
    """Return the compiled extension module or raise a helpful ImportError."""
    global _core, _CORE_IMPORT_ERROR
    if _core is None and _CORE_IMPORT_ERROR is None:
        try:
            from importlib import import_module

            _core = import_module('._core', __package__)
        except Exception as exc:  # pragma: no cover
            _CORE_IMPORT_ERROR = exc
    if _core is None:  # pragma: no cover
        raise ImportError(
            'pyvoro2 C++ extension module \'_core\' is not available. '
            'Install a prebuilt wheel or build from source to use '
            'compute/locate/ghost_cells.'
        ) from _CORE_IMPORT_ERROR
    return _core


def _warn_if_scale_suspicious(
    *, pts: np.ndarray, length_scale: float, stacklevel: int = 3,
) -> None:
    """Warn if the coordinate scale is likely to be numerically problematic.

    Voro++ uses fixed absolute tolerances internally. pyvoro2 rejects every
    generator pair in the fixed backend-safety regime before insertion, but an
    extremely small or large coordinate system can still lose geometric
    accuracy.

    pyvoro2 intentionally does **not** rescale user inputs automatically.
    Instead we emit a warning to encourage explicit rescaling by the caller.
    """

    try:
        L = float(length_scale)
    except Exception:
        return
    if not np.isfinite(L) or L <= 0:
        return

    # Heuristic thresholds: conservative enough to avoid noisy warnings for
    # typical coordinate systems (~1..1e3), but still highlight the most common
    # failure mode (very small unit systems, e.g. SI meters for atomistic data).
    if L < 1e-3:
        warnings.warn(
            'The domain length scale appears very small (L≈{:.3g}). '
            'pyvoro2 reserves distances through 1e-5 for backend safety, and '
            'Voro++ uses other fixed absolute tolerances. Consider '
            'rescaling your coordinates (e.g. multiply by a constant) before '
            'calling pyvoro2.'.format(L),
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    elif L > 1e9:
        warnings.warn(
            'The domain length scale appears very large (L≈{:.3g}). '
            'Floating-point precision may be poor at this scale; consider '
            'rescaling your coordinates.'.format(L),
            RuntimeWarning,
            stacklevel=stacklevel,
        )


def _remap_ids_inplace(cells: list[dict[str, Any]], ids_user: np.ndarray) -> None:
    """Remap internal IDs (0..n-1) to user IDs in-place."""
    for c in cells:
        pid = int(c.get('id', -1))
        if 0 <= pid < ids_user.size:
            c['id'] = int(ids_user[pid])

        faces = c.get('faces')
        if faces is None:
            continue

        for f in faces:
            adj = int(f.get('adjacent_cell', -999999))
            # In Voro++, negative neighbor IDs can encode walls; keep them unchanged.
            if 0 <= adj < ids_user.size:
                f['adjacent_cell'] = int(ids_user[adj])


def _add_empty_cells_inplace(
    cells: list[dict[str, Any]],
    *,
    n: int,
    sites: np.ndarray,
    opts: tuple[bool, bool, bool],
) -> None:
    """Insert explicit empty-cell records for missing particle IDs.

    In power (Laguerre) diagrams, some sites may have empty cells and Voro++
    will omit them from iteration. This helper restores a full length-n
    output (IDs 0..n-1), marking missing entries as empty.

    The inserted records are intentionally minimal but include the same top-level
    keys as non-empty cells for the requested outputs.

    Args:
        cells: List of per-cell dictionaries returned by the C++ layer.
        n: Total number of input sites.
        sites: Site positions aligned with internal IDs (shape (n,3)).
        opts: (return_vertices, return_adjacency, return_faces)
    """
    if n <= 0:
        return

    present = {int(c.get('id', -1)) for c in cells}
    missing = [i for i in range(n) if i not in present]
    if not missing:
        return

    ret_vertices, ret_adjacency, ret_faces = opts
    for i in missing:
        rec: dict[str, Any] = {
            'id': int(i),
            'empty': True,
            'volume': 0.0,
            'site': np.asarray(sites[i], dtype=np.float64).reshape(3).tolist(),
        }
        if ret_vertices:
            rec['vertices'] = []
        if ret_adjacency:
            rec['adjacency'] = []
        if ret_faces:
            rec['faces'] = []
        cells.append(rec)

    # Deterministic order is convenient for debugging and testing.
    cells.sort(key=lambda cc: int(cc.get('id', 0)))


def _validate_output(output: object) -> Literal['result', 'cells']:
    """Validate and resolve the public compute output selector."""

    return require_string_choice(
        output,
        name='output',
        choices=('result', 'cells'),
    )  # type: ignore[return-value]


def _transport_periodic_cells_to_cart_inplace(
    cells: list[dict[str, Any]], snapshot: _NativePeriodicSnapshot,
) -> None:
    """Transform native cells into the public Cartesian reporting frame.

    Voro++ face cycles are inward under the existing Cartesian convention.
    An improper orthogonal transform reverses cross products, so reverse each
    exposed face cycle and each vertex's cyclic adjacency once. Keep all IDs,
    face/neighbor/image pairings, vertex indices and unsigned volumes intact.
    """
    for cell in cells:
        vertices = np.asarray(cell.get('vertices', []), dtype=np.float64)
        if vertices.size:
            cell['vertices'] = snapshot.internal_to_cart(vertices).tolist()
        site = np.asarray(cell.get('site', []), dtype=np.float64)
        if site.size == 3:
            cell['site'] = snapshot.internal_to_cart(site.reshape(1, 3))[0].tolist()
        if snapshot.parity < 0:
            for face in cell.get('faces', []):
                if 'vertices' in face:
                    face['vertices'] = list(reversed(face['vertices']))
            if 'adjacency' in cell:
                cell['adjacency'] = [list(reversed(row)) for row in cell['adjacency']]


_Cells = list[dict[str, Any]]
_RawOutput = _Cells | tuple[_Cells, TessellationDiagnostics]


@overload
def compute(
    points: Sequence[Sequence[float]] | np.ndarray, *,
    domain: Box | OrthorhombicCell | PeriodicCell,
    output: Literal['result'] = 'result',
    ids: Sequence[int] | np.ndarray | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5, duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10, block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None, init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_geometry: bool = True,
    contacts: Literal['retain', 'identity', 'reciprocal'] | None = None,
    boundary_measures: bool = False, complex: Literal['established'] | None = None,
    contact_tol: float | None = None, return_diagnostics: bool = False,
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_volume_tol_rel: float = 1e-8,
    tessellation_volume_tol_abs: float = 1e-12,
) -> TessellationResult: ...


@overload
def compute(
    points: Sequence[Sequence[float]] | np.ndarray, *,
    domain: Box | OrthorhombicCell | PeriodicCell,
    output: Literal['cells'],
    ids: Sequence[int] | np.ndarray | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5, duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10, block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None, init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_vertices: bool = True, return_adjacency: bool = True,
    return_faces: bool = True, include_empty: bool = False,
    contacts: None = None, boundary_measures: Literal[False] = False,
    complex: None = None, contact_tol: float | None = None,
    return_diagnostics: Literal[False] = False,
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_volume_tol_rel: float = 1e-8,
    tessellation_volume_tol_abs: float = 1e-12,
) -> _Cells: ...


@overload
def compute(
    points: Sequence[Sequence[float]] | np.ndarray, *,
    domain: Box | OrthorhombicCell | PeriodicCell,
    output: Literal['cells'],
    ids: Sequence[int] | np.ndarray | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5, duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10, block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None, init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_vertices: bool = True, return_adjacency: bool = True,
    return_faces: bool = True, include_empty: bool = False,
    contacts: None = None, boundary_measures: Literal[False] = False,
    complex: None = None, contact_tol: float | None = None,
    return_diagnostics: Literal[True],
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_volume_tol_rel: float = 1e-8,
    tessellation_volume_tol_abs: float = 1e-12,
) -> tuple[_Cells, TessellationDiagnostics]: ...


@overload
def compute(
    points: Sequence[Sequence[float]] | np.ndarray, *,
    domain: Box | OrthorhombicCell | PeriodicCell,
    output: Literal['cells'],
    ids: Sequence[int] | np.ndarray | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5, duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10, block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None, init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_vertices: bool = True, return_adjacency: bool = True,
    return_faces: bool = True, include_empty: bool = False,
    contacts: None = None, boundary_measures: Literal[False] = False,
    complex: None = None, contact_tol: float | None = None,
    return_diagnostics: bool,
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_volume_tol_rel: float = 1e-8,
    tessellation_volume_tol_abs: float = 1e-12,
) -> _RawOutput: ...


@overload
def compute(
    points: Sequence[Sequence[float]] | np.ndarray, *,
    domain: Box | OrthorhombicCell | PeriodicCell,
    output: str,
    ids: Sequence[int] | np.ndarray | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5, duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10, block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None, init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_geometry: bool = True,
    contacts: Literal['retain', 'identity', 'reciprocal'] | None = None,
    boundary_measures: bool = False, complex: Literal['established'] | None = None,
    return_vertices: bool = True, return_adjacency: bool = True,
    return_faces: bool = True, include_empty: bool = False,
    contact_tol: float | None = None, return_diagnostics: bool = False,
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_volume_tol_rel: float = 1e-8,
    tessellation_volume_tol_abs: float = 1e-12,
) -> TessellationResult | _RawOutput: ...


def compute(
    points: Sequence[Sequence[float]] | np.ndarray,
    *,
    domain: Box | OrthorhombicCell | PeriodicCell,
    ids: Sequence[int] | np.ndarray | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5,
    duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10,
    block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None,
    init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_geometry: bool = DEFAULT_TRUE,
    return_vertices: bool = DEFAULT_TRUE,
    return_adjacency: bool = DEFAULT_TRUE,
    return_faces: bool = DEFAULT_TRUE,
    contacts: Literal['retain', 'identity', 'reciprocal'] | None = None,
    boundary_measures: bool = False,
    complex: Literal['established'] | None = None,
    contact_tol: float | None = None,
    include_empty: bool = DEFAULT_FALSE,
    return_diagnostics: bool = False,
    output: str = 'result',
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_volume_tol_rel: float = 1e-8,
    tessellation_volume_tol_abs: float = 1e-12,
) -> (
    TessellationResult
    | list[dict[str, Any]]
    | tuple[list[dict[str, Any]], TessellationDiagnostics]
):
    """Compute Voronoi tessellation cells.

    Supported domains:
      - :class:`~pyvoro2.domains.Box` (non-periodic)
      - :class:`~pyvoro2.domains.OrthorhombicCell` (orthogonal with optional
        per-axis periodicity)
      - :class:`~pyvoro2.domains.PeriodicCell` (fully periodic triclinic)

    Supported modes:
      - ``mode='standard'``: classic Voronoi midplanes; both ``weights`` and
        ``radii`` must be ``None``
      - ``mode='power'``: power/Laguerre (radical) diagram using exactly one of
        mathematical power ``weights`` or backend-compatible ``radii``

    Notes:
        Internally, the C++ layer always uses point indices 0..n-1 as particle IDs.
        If `ids` is provided, results are remapped back to those user IDs on return.
        For PeriodicCell with at least two sites, every prepared coordinate must
        be certified unchanged by native insertion. Uncertain upper-endpoint
        stepping or subnormal scaling raises ValueError before construction.
        Zero/one-site calls are exempt from this pair hazard. Preparation and
        the duplicate-distance floor are unchanged.

    Args:
        points: Point coordinates, shape (n, 3).
        domain: Domain object.
        ids: Optional integer IDs returned in output. Defaults to `range(n)`.
        duplicate_check: Optional policy above the mandatory backend-safety
            distance. ``"off"`` skips that additional policy, ``"warn"`` emits
            a warning, and ``"raise"`` raises :class:`pyvoro2.DuplicateError`.
            Backend-unsafe pairs always raise before native insertion.
        duplicate_threshold: Absolute distance for the optional policy. Values
            at or below ``1e-5`` add no range above mandatory safety.
        duplicate_wrap: Whether the optional policy uses periodic minimum-image
            distance. Mandatory periodic safety always uses certified wrapping.
        duplicate_max_pairs: Maximum number of near-duplicate pairs reported.
        block_size: Positive finite approximate grid block size. If provided,
            block counts are derived unless explicit ``blocks`` are supplied.
        blocks: Explicit positive exact-integer ``(nx, ny, nz)`` grid counts.
            These select the counts instead of ``block_size`` derivation.
        init_mem: Positive exact-integer initial per-block particle capacity in
            Voro++. Known eager native construction allocations are subject to
            an aggregate cap of exactly 1 GiB.
        mode: 'standard' or 'power'.
        weights: Per-point mathematical power weights for ``mode='power'``,
            with shape ``(n,)`` and squared-length units. Positive, zero, and
            negative finite values are accepted when the common-shift
            conversion remains finite and representable. Non-finite input or
            overflow during conversion raises ``ValueError`` before native
            computation. One common global shift is applied before conversion
            to non-negative backend radii; adding a common constant
            to every weight therefore leaves the diagram unchanged. The
            convention is ``||x - p_i||^2 - w_i``. Supplying both ``weights``
            and ``radii`` is an error in power mode. Standard mode rejects both
            arguments.
        radii: Per-point non-negative backend radii for ``mode='power'``, with
            length units. This backend representation is not unique and
            should not be interpreted as physical radii. Radii are rejected in
            standard mode. Finite values do not guarantee a numerically
            resolvable native tessellation. Voro++ evaluates radical geometry
            with binary64 squared-radius arithmetic, so very large absolute
            ``radii**2`` values or genuine weight ranges relative to squared
            coordinate/domain scales can lose geometric resolution. There is no
            universal safe cutoff: the onset depends on scale, geometry,
            platform, and compiler, and periodic power tessellations are a
            particularly sensitive regime.
        return_geometry: Return typed local vertices, adjacency, faces and cell
            centroids on structured results. False keeps all inserted rows,
            coordinates, shifts, measures and empty states.
        return_vertices: Include raw vertex coordinates with ``output="cells"``.
        return_adjacency: Include raw vertex adjacency with ``output="cells"``.
        return_faces: Include raw face records with ``output="cells"``.
        contacts: None (plain), "retain" (immutable evidence only), "identity"
            (established images/walls), or "reciprocal" (also correspondence).
            Explicit requests require structured output. Implicit diagnostics
            request reciprocal evidence. Raw flags do not limit private capture.
        boundary_measures: Independently request directed observed areas. Requires
            structured output; does not by itself request identity or reciprocity.
        complex: "established" requests oriented observed incidence and reciprocal
            contacts on structured output. Check result.complex.ok for structural
            success and result.complex.metric.ok for coordinate agreement.
            None (default) skips assembly.
        contact_tol: Optional finite nonnegative owner distance allowance,
            replacing the default 1e-10 times the enclosed local box diagonal.
        include_empty: Include explicit empty records with ``output="cells"``.
            Structured results always include every input row.
        return_diagnostics: Attach diagnostics to the result or return the raw
            list together with diagnostics.
        tessellation_check: ``"none"`` disables diagnostic analysis;
            ``"diagnose"`` attaches it without acting on failure; ``"warn"``
            emits one summary warning when the final diagnostic is not okay;
            and ``"raise"`` raises :class:`~pyvoro2.TessellationError` in the
            same case.
        tessellation_require_reciprocity: Whether periodic reciprocity is a
            required invariant. ``None`` preserves the default requirement for
            periodic standard and power tessellations. Optional inspection still
            records missing-shift, orphan, and mismatch findings without making
            them fatal.

        output: ``"result"`` (the default) returns one
            :class:`~pyvoro2.TessellationResult`. ``"cells"`` selects the
            explicit raw cell list, or ``(cells, diagnostics)`` when
            ``return_diagnostics=True``.

    Returns:
        A :class:`~pyvoro2.TessellationResult` by default. The explicit
        ``output="cells"`` route returns raw cell dictionaries and is a
        supported low-level output mode. Use ``result.to_cells()`` for a fresh
        editable export of this operation in input order.

    Raises:
        ValueError: If inputs are inconsistent or an unknown mode is provided.

    Every generator must lie in each non-periodic half-open interval
    ``[lo, hi)``; periodic axes are remapped before native dispatch. Generator
    pairs at squared distance at most ``1e-10`` always raise before insertion.
    The public duplicate options control only additional diagnostics above this
    backend-safety floor.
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
        return_geometry=return_geometry,
        return_vertices=return_vertices,
        return_adjacency=return_adjacency,
        return_faces=return_faces,
        contacts=contacts,
        boundary_measures=boundary_measures,
        complex=complex,
        contact_tol=contact_tol,
        include_empty=include_empty,
        return_diagnostics=return_diagnostics,
        output=output,
        tessellation_check=tessellation_check,
        tessellation_require_reciprocity=tessellation_require_reciprocity,
        tessellation_volume_tol_rel=tessellation_volume_tol_rel,
        tessellation_volume_tol_abs=tessellation_volume_tol_abs,
    )
    if complex is not None:
        result.derive_complex(source=complex)
    return result


def _compute_with_native_evidence(points, **kwargs):
    """Compute once with owned native operands and local geometry for G1a."""
    kwargs.setdefault('output', 'cells')
    return _compute(points, _capture_native=True, **kwargs)


def _compute(
    points: Sequence[Sequence[float]] | np.ndarray,
    *,
    domain: Box | OrthorhombicCell | PeriodicCell,
    ids: Sequence[int] | np.ndarray | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5,
    duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10,
    block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None,
    init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    weights: Sequence[float] | np.ndarray | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    return_geometry: bool = DEFAULT_TRUE,
    return_vertices: bool = DEFAULT_TRUE,
    return_adjacency: bool = DEFAULT_TRUE,
    return_faces: bool = DEFAULT_TRUE,
    contacts: Literal['retain', 'identity', 'reciprocal'] | None = None,
    boundary_measures: bool = False,
    complex: Literal['established'] | None = None,
    contact_tol: float | None = None,
    include_empty: bool = DEFAULT_FALSE,
    return_diagnostics: bool = False,
    output: str = 'result',
    tessellation_check: Literal['none', 'diagnose', 'warn', 'raise'] = 'none',
    tessellation_require_reciprocity: bool | None = None,
    tessellation_volume_tol_rel: float = 1e-8,
    tessellation_volume_tol_abs: float = 1e-12,
    _capture_native: bool = False,
) -> tuple[Any, NativeEvidence | None]:
    resolved_output = _validate_output(output)
    structured = resolved_output == 'result'
    include_empty_value, opts = geometry_options(
        resolved_output, return_geometry=return_geometry, include_empty=include_empty,
        return_vertices=return_vertices, return_adjacency=return_adjacency,
        return_sides=return_faces, side_name='return_faces')
    return_diagnostics_value = require_bool(
        return_diagnostics, name='return_diagnostics')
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
    need_diag = return_diagnostics_value or tessellation_check != 'none'
    if need_diag:
        products |= {'identity', 'reciprocal'}
    table: BoundaryAttribution | None = None
    duplicate_threshold_value, duplicate_wrap_value, duplicate_max_pairs_value = (
        validate_duplicate_options(
            threshold=duplicate_threshold,
            wrap=duplicate_wrap,
            max_pairs=duplicate_max_pairs,
        )
    )
    tessellation_require_reciprocity_value = require_optional_bool(
        tessellation_require_reciprocity,
        name='tessellation_require_reciprocity',
    )
    volume_tol_rel_value = require_nonnegative_finite_real(
        tessellation_volume_tol_rel,
        name='tessellation_volume_tol_rel',
    )
    volume_tol_abs_value = require_nonnegative_finite_real(
        tessellation_volume_tol_abs,
        name='tessellation_volume_tol_abs',
    )
    init_mem_value = require_positive_index(
        init_mem,
        name='init_mem',
        maximum=CPP_INT_MAX,
    )
    blocks_value, block_size_value = coerce_native_block_parameters(
        blocks=blocks,
        block_size=block_size,
        dim=3,
    )
    pts = coerce_point_array(points, name='points', dim=3)
    n = int(pts.shape[0])
    power_input = resolve_power_input(
        mode=mode,
        weights=weights,
        radii=radii,
        n=n,
    )
    rr = power_input.backend_radii

    geom = geometry3d(domain)
    if isinstance(domain, (Box, OrthorhombicCell)):
        native_bounds = geom.native_bounds
        native_cell = None
        native_params = None
    else:
        native_bounds = None
        native_cell = geom.native_periodic_snapshot()
        native_params = native_cell.params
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
        periodic_snapshot=native_cell,
        warning_stacklevel=5,
    )
    pts = prepared.input_points_cart
    pts_native = prepared.native_points
    ids_internal = prepared.internal_ids
    ids_user = prepared.external_ids if ids is not None else None
    rr = prepared.backend_radii
    native_scale = (
        native_cell.length_scale
        if native_cell is not None
        else domain_length_scale(domain)
    )
    _warn_if_scale_suspicious(pts=pts, length_scale=native_scale, stacklevel=4)
    nx, ny, nz = geom.resolve_block_counts(
        n_sites=n,
        blocks=blocks_value,
        block_size=block_size_value,
        periodic_snapshot=native_cell,
    )

    capture_native = _capture_native or retain_contacts or bool(products)
    native_records = [] if capture_native and not structured else None
    capture_args = () if native_records is None else (native_records,)
    geometry = structured and opts[0]
    if structured:
        # Keep one owner pool. Requested products may need more than is exposed.
        payload = geometry or capture_native
        opts = (payload, geometry, payload)
        capture_args = (None, True)

    core = _require_core()

    # --- Rectangular containers (Box / OrthorhombicCell) ---
    if isinstance(domain, (Box, OrthorhombicCell)):
        assert native_bounds is not None
        bounds = native_bounds
        periodic_flags = geom.periodic_axes

        if mode == 'standard':
            cells = core.compute_box_standard(
                pts_native,
                ids_internal,
                bounds,
                (nx, ny, nz),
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
                (nx, ny, nz),
                periodic_flags,
                init_mem_value,
                opts,
                *capture_args,
            )

        else:
            raise ValueError(f'unknown mode: {mode}')
        lattice = np.diag([hi - lo for lo, hi in bounds])
    else:
        # PeriodicCell preparation supplies the internal half-open chart.
        assert native_cell is not None and native_params is not None
        bx, bxy, by, bxz, byz, bz = native_params
        lattice = ((bx, 0., 0.), (bxy, by, 0.), (bxz, byz, bz))
        if mode == 'standard':
            cells = core.compute_periodic_standard(
                pts_native,
                ids_internal,
                native_params,
                (nx, ny, nz),
                init_mem_value,
                opts,
                *capture_args,
            )

        elif mode == 'power':
            assert rr is not None
            cells = core.compute_periodic_power(
                pts_native,
                ids_internal,
                rr,
                native_params,
                (nx, ny, nz),
                init_mem_value,
                opts,
                *capture_args,
            )

        else:
            raise ValueError(f'unknown mode: {mode}')

    periodic = geom.has_any_periodic_axis

    data = None
    if structured:
        data = collect_local(
            prepared, cells, domain=domain, mode=mode, power_input=power_input,
            opts=opts, geometry=geometry, retain=capture_native,
            contact_tol=contact_tol_value, lattice=lattice, frame=native_cell,
        )
        table = _local_contacts(data, products)
        if _capture_native and data.capture is not None:
            reference = data.capture.evidence
    else:
        validate_compute_internal_ids(cells, n=n, mode=mode)
        if native_records is not None:
            reference = capture_native_evidence(
                prepared, native_records, cells, domain=domain, mode=mode,
                power_input=power_input, lattice=lattice, frame=native_cell,
            )
        if include_empty_value:
            sites = (prepared.primary_points_cart if native_cell is None
                     else pts_native)
            _add_empty_cells_inplace(cells, n=n, sites=sites, opts=opts)
        if ids_user is not None:
            _remap_ids_inplace(cells, ids_user)
        if native_cell is not None:
            _transport_periodic_cells_to_cart_inplace(cells, native_cell)
        if products:
            assert reference is not None
            capture = ContactCapture(reference, contact_tol_value)
            table = attribute(reference, contact_tol_value, products=products,
                              _capture=capture)
            bind_contacts(cells, capture)

    diag: TessellationDiagnostics | None = None
    if need_diag:
        if tessellation_require_reciprocity_value is None:
            tessellation_require_reciprocity_value = bool(periodic)
        diag = _analyze_tessellation(
            diagnostic_rows(data) if data is not None else cells,
            domain,
            contacts=table,
            expected_ids=prepared.external_ids.tolist(),
            mode=mode,
            volume_tol_rel=volume_tol_rel_value,
            volume_tol_abs=volume_tol_abs_value,
            check_reciprocity=True,
            reciprocity_required=tessellation_require_reciprocity_value,
            mark_faces=bool(periodic) and not structured,
        )

        if tessellation_check in ('warn', 'raise') and not diag.ok:
            msg = (
                f'tessellation_check failed (mode={mode!r}): '
                f'volume_ratio={diag.volume_ratio:g}, '
                f'orphan_faces={diag.n_faces_orphan}, '
                f'mismatched_faces={diag.n_faces_mismatched}'
            )
            if tessellation_check == 'raise':
                raise TessellationError(msg, diag)
            warnings.warn(msg, stacklevel=3)

    if data is None:
        if table is not None:
            project_contacts(cells, table)
        if return_diagnostics_value:
            assert diag is not None
            return (cells, diag), reference
        return cells, reference

    return _build_tessellation_result(data, table, diag), reference


def locate(
    points: Sequence[Sequence[float]] | np.ndarray,
    queries: Sequence[Sequence[float]] | np.ndarray,
    *,
    domain: Box | OrthorhombicCell | PeriodicCell,
    ids: Sequence[int] | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5,
    duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10,
    block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None,
    init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    radii: Sequence[float] | np.ndarray | None = None,
    return_owner_position: bool = False,
) -> dict[str, Any]:
    """Locate which generator owns each query point.

    This is a stateless wrapper around Voro++'s ``find_voronoi_cell``.
    Persistent generators use half-open containment and mandatory duplicate
    safety. Query points are not inserted and retain the existing query
    semantics, including queries outside a non-periodic domain.
    The complete batch is checked before native construction for safe query
    remapping, worklist indices and integer owner-image corrections. Unsupported
    arithmetic raises ``ValueError`` naming the query row and operation, also
    for ID-only calls. Queries are not snapped or prepared as generators;
    admission does not guarantee accuracy for arbitrary remote queries.
    For PeriodicCell with at least two persistent sites, all their prepared
    coordinates must also be certified unchanged by native insertion, even if
    the query array is empty. Uncertain upper-endpoint or subnormal scaling
    raises ValueError before construction. Zero/one-site calls retain their
    no-partner exemption. This insertion check does not apply to query points.

    Args:
        points: Generator coordinates, shape (n, 3).
        queries: Query coordinates, shape (m, 3).
        domain: Domain object (Box, OrthorhombicCell, or PeriodicCell).
        ids: Optional user IDs aligned with points. If provided, returned
            owner IDs are remapped to these values.
        duplicate_check: Optional off/warn/raise policy above the mandatory
            backend-safety distance. Backend-unsafe pairs always raise.
        duplicate_threshold: Absolute distance for the optional policy.
        duplicate_wrap: Whether the optional policy uses periodic minimum-image
            distance. Mandatory periodic safety always wraps.
        duplicate_max_pairs: Maximum number of near-duplicate pairs reported.
        block_size: Positive finite approximate grid block size. If provided,
            block counts are derived unless explicit ``blocks`` are supplied.
        blocks: Explicit positive exact-integer ``(nx, ny, nz)`` grid counts.
            These select the counts instead of ``block_size`` derivation.
        init_mem: Positive exact-integer initial per-block particle capacity in
            Voro++. Known eager native construction allocations are subject to
            an aggregate cap of exactly 1 GiB.
        mode: 'standard' or 'power'.
        radii: Per-point radii for `mode='power'`.
        return_owner_position: If True, also return the (possibly periodic-image)
            position of the owning generator as reported by Voro++.

    Returns:
        A dict with:
            - ``found``: (m,) boolean array
            - ``owner_id``: (m,) integer array (internal 0..n-1, or remapped to `ids`)
            - ``owner_pos``: (m, 3) float array (only if ``return_owner_position=True``)

    Notes:
        For periodic domains, Voro++ may return the owner position in a periodic
        image of the primary domain. This is useful when you need a consistent
        nearest-image geometry for a given query.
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
        dim=3,
    )
    pts = coerce_point_array(points, name='points', dim=3)
    q = coerce_point_array(queries, name='queries', dim=3)

    n = int(pts.shape[0])
    rr: np.ndarray | None = None
    if mode == 'power':
        if radii is None:
            raise ValueError('radii is required for mode="power"')
        rr = coerce_nonnegative_vector(radii, name='radii', n=n)
    elif radii is not None:
        require_unmasked(radii, name='radii')
    geom = geometry3d(domain)
    if isinstance(domain, (Box, OrthorhombicCell)):
        native_bounds = geom.native_bounds
        native_cell = None
        native_params = None
    else:
        native_bounds = None
        native_cell = geom.native_periodic_snapshot()
        native_params = native_cell.params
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
        periodic_snapshot=native_cell,
    )
    pts = prepared.input_points_cart
    pts_native = prepared.native_points
    ids_internal = prepared.internal_ids
    ids_user = prepared.external_ids if ids is not None else None
    rr = prepared.backend_radii
    native_scale = (
        native_cell.length_scale
        if native_cell is not None
        else domain_length_scale(domain)
    )
    _warn_if_scale_suspicious(pts=pts, length_scale=native_scale)
    nx, ny, nz = geom.resolve_block_counts(
        n_sites=n,
        blocks=blocks_value,
        block_size=block_size_value,
        periodic_snapshot=native_cell,
    )

    core = _require_core()

    # --- Rectangular containers (Box / OrthorhombicCell) ---
    if isinstance(domain, (Box, OrthorhombicCell)):
        assert native_bounds is not None
        bounds = native_bounds
        periodic_flags = geom.periodic_axes

        if mode == 'standard':
            found, owner_id, owner_pos = core.locate_box_standard(
                pts_native,
                ids_internal,
                bounds,
                (nx, ny, nz),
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
                (nx, ny, nz),
                periodic_flags,
                init_mem_value,
                q,
            )
        else:
            raise ValueError(f'unknown mode: {mode}')

    # --- PeriodicCell (triclinic) ---
    else:
        cell = native_cell
        assert cell is not None
        assert native_params is not None
        bx, bxy, by, bxz, byz, bz = native_params
        with np.errstate(over='ignore', invalid='ignore'):
            q_i = cell.cart_to_internal(q)
        pts_i = pts_native
        q_i = coerce_point_array(q_i, name='queries', dim=3)

        if mode == 'standard':
            found, owner_id, owner_pos = core.locate_periodic_standard(
                pts_i,
                ids_internal,
                (bx, bxy, by, bxz, byz, bz),
                (nx, ny, nz),
                init_mem_value,
                q_i,
            )
        elif mode == 'power':
            assert rr is not None
            found, owner_id, owner_pos = core.locate_periodic_power(
                pts_i,
                ids_internal,
                rr,
                (bx, bxy, by, bxz, byz, bz),
                (nx, ny, nz),
                init_mem_value,
                q_i,
            )
        else:
            raise ValueError(f'unknown mode: {mode}')

        # Convert owner positions back to Cartesian if requested.
        # Note: owner_pos may already be outside the primary cell due to
        # periodic images.
        if return_owner_position_value:
            owner_pos = cell.internal_to_cart(np.asarray(owner_pos, dtype=np.float64))

    # Remap owner IDs to user IDs if requested.
    owner_id = np.asarray(owner_id)
    found = np.asarray(found, dtype=bool)

    if ids_user is not None:
        out_ids = owner_id.astype(np.int64, copy=True)
        mask = out_ids >= 0
        if np.any(mask):
            out_ids[mask] = ids_user[out_ids[mask]]
        owner_id = out_ids

    out: dict[str, Any] = {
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
    domain: Box | OrthorhombicCell | PeriodicCell,
    ids: Sequence[int] | None = None,
    duplicate_check: Literal['off', 'warn', 'raise'] = 'off',
    duplicate_threshold: float = 1e-5,
    duplicate_wrap: bool = True,
    duplicate_max_pairs: int = 10,
    block_size: float | None = None,
    blocks: tuple[int, int, int] | None = None,
    init_mem: int = 8,
    mode: Literal['standard', 'power'] = 'standard',
    radii: Sequence[float] | np.ndarray | None = None,
    ghost_radius: float | Sequence[float] | np.ndarray | None = None,
    return_vertices: bool = True,
    return_adjacency: bool = True,
    return_faces: bool = True,
    include_empty: bool = True,
) -> list[dict[str, Any]]:
    """Compute ghost Voronoi/Laguerre cells at arbitrary query positions.

    Each query uses a fresh native container holding the prepared persistent
    generators plus that query alone, inserted with initialized native identity.
    Only its cell is computed. Queries do not compete, so repeated positions
    (including different radii) are independent. Each query uses the same
    containment and
    mandatory duplicate-safety rules as persistent generators. An outside
    non-periodic query therefore raises before native dispatch; a contained,
    distinct query may still have an empty cell geometrically.
    It is useful for probing the tessellation at positions that are not part of
    the generator set (e.g. along a line/trajectory, or at grid points).

    Compared to :func:`pyvoro2.compute`, ghost cells are *not* part of a global
    tessellation and therefore:

      - Ghost cells are returned with ``id = -1``.
      - Raw persistent neighbor labels in ``[0, n)`` are remapped to `ids`
        when supplied. The reserved positive native ghost marker ``INT_MAX``
        and negative labels remain unchanged. Legal external ``INT_MAX`` can
        coincide with the marker; seed boundaries can retain zero or negative
        labels. These legacy labels do not fully identify ghost images or walls.
      - No periodic face-shift annotation is performed.

    Args:
        points: Generator coordinates, shape (n, 3).
        queries: Query coordinates, shape (m, 3).
        domain: Domain (Box, OrthorhombicCell, or PeriodicCell).
        ids: Optional user IDs aligned with points. If provided, face neighbor
            IDs are remapped to these values.
        duplicate_check: Optional off/warn/raise policy above the mandatory
            backend-safety distance. Backend-unsafe persistent or temporary
            ghost generators always raise.
        duplicate_threshold: Absolute distance for the optional policy.
        duplicate_wrap: Whether the optional policy uses periodic minimum-image
            distance. Mandatory periodic safety always wraps.
        duplicate_max_pairs: Maximum number of near-duplicate pairs reported.
        block_size: Positive finite approximate grid block size. If provided,
            block counts are derived unless explicit ``blocks`` are supplied.
        blocks: Explicit positive exact-integer ``(nx, ny, nz)`` grid counts.
            These select the counts instead of ``block_size`` derivation.
        init_mem: Positive exact-integer initial per-block particle capacity in
            Voro++. Known eager native construction allocations are subject to
            an aggregate cap of exactly 1 GiB.
        mode: 'standard' or 'power'.
        radii: Per-point radii for `mode='power'`.
        ghost_radius: Radius (or array of radii) for each ghost query point in
            `mode='power'`. Must be provided for power mode.
        return_vertices: Include vertex coordinates.
        return_adjacency: Include vertex adjacency.
        return_faces: Include faces with adjacent generator IDs.
        include_empty: If True, retain geometrically empty inserted cells
            (for example, dominated power ghosts) with ``empty=True`` and
            volume 0.0. If False, omit them while retaining original query
            indices. Outside non-periodic queries raise before dispatch; a
            missing native insertion raises instead of becoming an empty cell.

    Returns:
        A list of cell dicts (length ``m`` unless ``include_empty=False``).

        Each element contains:
            - ``query_index``: index of the query in the input array
            - ``query``: original query coordinate (Cartesian)
            - ``site``: prepared query representative, reported in Cartesian
              coordinates; periodic queries use the native primary chart.
              This is not a capture of the particle's stored native anchor.
            - ``empty``: boolean
            - ``volume``: float
            - optional ``vertices``, ``adjacency``, ``faces``

    Notes:
        Setup repeats for every query: M containers and M*N persistent-site
        insertions for M queries and N sites. Only one native container and
        cell workspace are live at a time; the existing 1 GiB known eager
        allocation cap applies per construction, excluding dynamic growth and
        accumulated Python output. A nonempty query batch requires N+1 to fit
        C++ int. Empty persistent arrays produce domain/self-image-bounded cells.
        Nonempty PeriodicCell batches with persistent sites also require all
        prepared sites and queries to avoid further native insertion remapping.
        Uncertain stepping near an upper endpoint raises ValueError before
        construction, even for contained, well-separated inputs. Exact lower
        seams and ordinary internal block boundaries remain supported. This
        guard changes neither preparation nor the duplicate-distance floor.
        Compute and locate use the same criterion for at least two persistent
        sites, including locate with no queries. Empty ghost batches and
        sole-ghost calls remain exempt from this pair hazard.

    Raises:
        ValueError: if inputs or resource limits are invalid.
        RuntimeError: if primary insertion population is incomplete or the
            inserted ghost cannot be found in native storage.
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
    return_faces_value = require_bool(return_faces, name='return_faces')
    include_empty_value = require_bool(include_empty, name='include_empty')
    init_mem_value = require_positive_index(
        init_mem,
        name='init_mem',
        maximum=CPP_INT_MAX,
    )
    blocks_value, block_size_value = coerce_native_block_parameters(
        blocks=blocks,
        block_size=block_size,
        dim=3,
    )
    pts = coerce_point_array(points, name='points', dim=3)
    q = coerce_point_array(queries, name='queries', dim=3)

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
    else:
        # Standard queries ignore complete radius arguments.
        require_unmasked(radii, name='radii')
        require_unmasked(ghost_radius, name='ghost_radius')

    geom = geometry3d(domain)
    if isinstance(domain, (Box, OrthorhombicCell)):
        native_bounds = geom.native_bounds
        native_cell = None
        native_params = None
    else:
        native_bounds = None
        native_cell = geom.native_periodic_snapshot()
        native_params = native_cell.params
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
        periodic_snapshot=native_cell,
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
        periodic_snapshot=native_cell,
    )
    pts = prepared.input_points_cart
    pts_native = prepared.native_points
    q_native = temporary.native_points
    ids_internal = prepared.internal_ids
    ids_user = prepared.external_ids if ids is not None else None
    rr = prepared.backend_radii
    gr = temporary.backend_radii
    native_scale = (
        native_cell.length_scale
        if native_cell is not None
        else domain_length_scale(domain)
    )
    _warn_if_scale_suspicious(pts=pts, length_scale=native_scale)
    nx, ny, nz = geom.resolve_block_counts(
        n_sites=n,
        blocks=blocks_value,
        block_size=block_size_value,
        periodic_snapshot=native_cell,
    )

    opts = (
        return_vertices_value,
        return_adjacency_value,
        return_faces_value,
    )
    core = _require_core()

    # --- Rectangular containers (Box / OrthorhombicCell) ---
    if isinstance(domain, (Box, OrthorhombicCell)):
        assert native_bounds is not None
        bounds = native_bounds
        periodic_flags = geom.periodic_axes

        q_call = q_native

        if mode == 'standard':
            cells = core.ghost_box_standard(
                pts_native,
                ids_internal,
                bounds,
                (nx, ny, nz),
                periodic_flags,
                init_mem_value,
                opts,
                q_call,
            )

        elif mode == 'power':
            assert rr is not None
            assert gr is not None

            cells = core.ghost_box_power(
                pts_native,
                ids_internal,
                rr,
                bounds,
                (nx, ny, nz),
                periodic_flags,
                init_mem_value,
                opts,
                q_call,
                gr,
            )

        else:
            raise ValueError(f'unknown mode: {mode}')

    # --- PeriodicCell (triclinic) ---
    else:
        cell = native_cell
        assert cell is not None
        assert native_params is not None
        bx, bxy, by, bxz, byz, bz = native_params

        pts_i = pts_native
        q_i = q_native

        if mode == 'standard':
            cells = core.ghost_periodic_standard(
                pts_i,
                ids_internal,
                (bx, bxy, by, bxz, byz, bz),
                (nx, ny, nz),
                init_mem_value,
                opts,
                q_i,
            )

        elif mode == 'power':
            assert rr is not None
            assert gr is not None

            cells = core.ghost_periodic_power(
                pts_i,
                ids_internal,
                rr,
                (bx, bxy, by, bxz, byz, bz),
                (nx, ny, nz),
                init_mem_value,
                opts,
                q_i,
                gr,
            )

        else:
            raise ValueError(f'unknown mode: {mode}')

        _transport_periodic_cells_to_cart_inplace(cells, cell)

    # Remap generator IDs on faces to user IDs if requested.
    if ids_user is not None:
        _remap_ids_inplace(cells, ids_user)

    # Add original query coordinates (Cartesian) to each record.
    q_list = q.tolist()
    for c in cells:
        qi = int(c.get('query_index', -1))
        if 0 <= qi < m:
            c['query'] = q_list[qi]
        else:
            c['query'] = None

    if not include_empty_value:
        cells = [c for c in cells if not bool(c.get('empty', False))]

    return cells
