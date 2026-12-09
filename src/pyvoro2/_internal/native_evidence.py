"""Private owned evidence from the same forward preparation and native run.

No attribution or geometric repair occurs here. Tuple positions preserve the
native vertex and boundary order; generators are indexed by actual internal ID.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .power_input import ResolvedPowerInput
from .realization_reference import RealizationReference


@dataclass(frozen=True, slots=True)
class _ArraySnapshot:
    """Immutable bytes and interpretation; each reader gets a fresh header."""

    data: bytes
    dtype: str
    shape: tuple[int, ...]

    @classmethod
    def capture(cls, values, *, dtype=None):
        array = np.asarray(values, dtype=dtype, order='C')
        return cls(array.tobytes(), array.dtype.str, array.shape)

    def view(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype=self.dtype).reshape(self.shape)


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
    _reference_arrays: tuple[_ArraySnapshot, ...]
    _periodic_axes: tuple[bool, ...]
    generators: tuple[NativeGenerator, ...]
    external_ids: tuple[int, ...]
    _source_points: _ArraySnapshot
    domain: object
    mode: str
    _input_weights: _ArraySnapshot | None
    _backend_radii: _ArraySnapshot | None
    _representation_shift: float | None
    # Row-vector reporting: origin + native @ reporting_matrix.
    reporting_matrix: tuple[tuple[float, ...], ...]
    reporting_origin: tuple[float, ...]
    reporting_parity: int

    @property
    def reference(self) -> RealizationReference:
        # Reuse the existing transport, while keeping even ndarray dtype/shape
        # mutation confined to a disposable view, never authoritative storage.
        return RealizationReference(
            *(a.view() for a in self._reference_arrays), self._periodic_axes)

    @property
    def source_points(self) -> np.ndarray:
        return self._source_points.view()

    @property
    def power_input(self) -> ResolvedPowerInput:
        return ResolvedPowerInput(
            None if self._input_weights is None else self._input_weights.view(),
            None if self._backend_radii is None else self._backend_radii.view(),
            self._representation_shift,
        )


@dataclass(frozen=True, slots=True, eq=False)
class ContactCapture:
    """One operation's immutable operands and validated predicate policy.

    Identity of this handle, not equality of arrays or IDs, binds derivatives
    and raw occurrences. Ordinary copy/pickle memoization preserves that bond.
    """

    evidence: NativeEvidence
    contact_tol: float | None


def capture_native_evidence(prepared, records, cells, *, lattice, domain, mode,
                            power_input, frame=None) -> NativeEvidence:
    """Consume actual readback before synthetic cells or public reporting.

    Attribution and inverse consumers share the existing RealizationReference
    transport, including genuine anchors for inserted native-empty generators.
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
            if any(type(v) is not float or not math.isfinite(v) for v in anchor):
                raise ValueError('invalid stored anchor')
            if radius is not None and (
                    type(radius) is not float or not math.isfinite(radius)
                    or radius < 0):
                raise ValueError('invalid stored radius')
            local = tuple(tuple(v) for v in vertices)
            if any(len(v) != dim for v in local):
                raise ValueError('invalid local vertex shape')
            # Nonfinite/degenerate numeric geometry remains observed evidence;
            # mutable or nonnumeric scalar slots are malformed capture.
            if any(type(x) is not float for v in local for x in v):
                raise ValueError('invalid local vertex scalar')
            boundary_rows = tuple(
                NativeBoundary(ordinal, tuple(indices), label)
                for ordinal, (label, indices) in enumerate(boundaries))
            if any(type(b.native_label) is not int for b in boundary_rows):
                raise ValueError('invalid boundary label')
            if dim == 2 and any(len(b.vertices) != 2 for b in boundary_rows):
                raise ValueError('invalid edge endpoint count')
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
        if {g.internal_id for g in generators if g.computed} != {
                c['id'] for c in cells}:
            raise ValueError('cell disposition disagrees with native output')
    except (TypeError, ValueError, IndexError) as exc:
        raise RuntimeError(f'malformed native evidence: {exc}') from exc

    reference_arrays = (
        _ArraySnapshot.capture(prepared.native_points),
        _ArraySnapshot.capture(prepared.remap_shifts),
        _ArraySnapshot.capture(lattice, dtype=np.float64),
        _ArraySnapshot.capture(anchors),
        _ArraySnapshot.capture(np.ones(n, dtype=bool)),
    )
    matrix = np.eye(dim) if frame is None else frame.rotation_to_internal
    origin = np.zeros(dim) if frame is None else frame.origin
    return NativeEvidence(
        _reference_arrays=reference_arrays,
        _periodic_axes=tuple(prepared.periodic_axes), generators=tuple(generators),
        external_ids=tuple(int(i) for i in prepared.external_ids),
        _source_points=_ArraySnapshot.capture(prepared.input_points_cart),
        domain=domain, mode=mode,
        _input_weights=(None if power_input.input_weights is None else
                        _ArraySnapshot.capture(power_input.input_weights)),
        _backend_radii=(None if power_input.backend_radii is None else
                        _ArraySnapshot.capture(power_input.backend_radii)),
        _representation_shift=power_input.representation_shift,
        reporting_matrix=tuple(tuple(float(v) for v in row) for row in matrix),
        reporting_origin=tuple(float(v) for v in origin),
        reporting_parity=1 if frame is None else frame.parity,
    )
