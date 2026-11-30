"""Private owned evidence from the same forward preparation and native run.

No attribution or geometric repair occurs here. Tuple positions preserve the
native vertex and boundary order; generators are indexed by actual internal ID.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .power_input import ResolvedPowerInput
from .realization_reference import RealizationReference


def _immutable_array(values, *, dtype=None) -> np.ndarray:
    """Own the bytes, with no writable base or re-enableable write flag."""
    array = np.asarray(values, dtype=dtype, order='C')
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True)
class NativeBoundary:
    ordinal: int
    vertices: tuple[int, ...]
    native_label: int


@dataclass(frozen=True, slots=True)
class NativeGenerator:
    internal_id: int
    radius: float | None
    computed: bool
    local_vertices: tuple[tuple[float, ...], ...]
    boundaries: tuple[NativeBoundary, ...]


@dataclass(frozen=True, slots=True)
class NativeEvidence:
    reference: RealizationReference
    generators: tuple[NativeGenerator, ...]
    external_ids: tuple[int, ...]
    source_points: np.ndarray
    domain: object
    mode: str
    power_input: ResolvedPowerInput
    # Row-vector reporting: origin + native @ reporting_matrix.
    reporting_matrix: tuple[tuple[float, ...], ...]
    reporting_origin: tuple[float, ...]
    reporting_parity: int


def capture_native_evidence(prepared, records, *, lattice, domain, mode,
                            power_input, frame=None) -> NativeEvidence:
    """Consume actual readback before synthetic cells or public reporting.

    The legacy realization path remains unchanged. Both consumers use the same
    RealizationReference fields and exact transport implementation; this path
    additionally has genuine anchors for inserted native-empty generators.
    """
    n, dim = prepared.native_points.shape
    anchors = np.empty((n, dim), dtype=np.float64)
    generators = [None] * n
    try:
        for pid, anchor, radius, computed, vertices, boundaries in records:
            if (type(pid) is not int or not 0 <= pid < n
                    or generators[pid] is not None or len(anchor) != dim
                    or type(computed) is not bool
                    or (radius is None) != (mode == 'standard')):
                raise ValueError('invalid generator record')
            local = tuple(tuple(v) for v in vertices)
            if any(len(v) != dim for v in local):
                raise ValueError('invalid local vertex shape')
            boundary_rows = tuple(
                NativeBoundary(ordinal, tuple(indices), label)
                for ordinal, (label, indices) in enumerate(boundaries))
            if any(type(b.native_label) is not int for b in boundary_rows):
                raise ValueError('invalid boundary label')
            if any(type(v) is not int or not 0 <= v < len(local)
                   for b in boundary_rows for v in b.vertices):
                raise ValueError('invalid boundary vertex index')
            if not computed and (local or boundary_rows):
                raise ValueError('native-empty generator has geometry')
            anchors[pid] = anchor
            generators[pid] = NativeGenerator(pid, radius, computed, local,
                                              boundary_rows)
        if any(g is None for g in generators):
            raise ValueError('missing inserted generator record')
    except (TypeError, ValueError, IndexError) as exc:
        raise RuntimeError(f'malformed native evidence: {exc}') from exc

    reference = RealizationReference(
        submitted=_immutable_array(prepared.native_points),
        preparation_shifts=_immutable_array(prepared.remap_shifts),
        lattice=_immutable_array(lattice, dtype=np.float64),
        anchors=_immutable_array(anchors),
        anchor_present=_immutable_array(np.ones(n, dtype=bool)),
        periodic_axes=tuple(prepared.periodic_axes),
    )
    power = ResolvedPowerInput(
        None if power_input.input_weights is None else
        _immutable_array(power_input.input_weights),
        None if power_input.backend_radii is None else
        _immutable_array(power_input.backend_radii),
        power_input.representation_shift,
    )
    matrix = np.eye(dim) if frame is None else frame.rotation_to_internal
    origin = np.zeros(dim) if frame is None else frame.origin
    return NativeEvidence(
        reference=reference, generators=tuple(generators),
        external_ids=tuple(int(i) for i in prepared.external_ids),
        source_points=_immutable_array(prepared.input_points_cart),
        domain=domain, mode=mode, power_input=power,
        reporting_matrix=tuple(tuple(float(v) for v in row) for row in matrix),
        reporting_origin=tuple(float(v) for v in origin),
        reporting_parity=1 if frame is None else frame.parity,
    )
