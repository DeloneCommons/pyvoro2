"""Private owned evidence from the same forward preparation and native run.

No attribution or geometric repair occurs here. Tuple positions preserve the
native vertex and boundary order; generators are indexed by actual internal ID.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

import numpy as np

from .power_input import ResolvedPowerInput
from .realization_reference import RealizationReference
from .validation import require_string_choice
from .weight_transforms import weights_to_radii

if TYPE_CHECKING:
    from ..domains import Box, OrthorhombicCell, PeriodicCell
    from ..planar.domains import Box as PlanarBox, RectangularCell
    _Domain = Box | OrthorhombicCell | PeriodicCell | PlanarBox | RectangularCell
else:
    _Domain = object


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
    adjacency: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class NativeEvidence:
    _reference_arrays: tuple[_ArraySnapshot, ...]
    _periodic_axes: tuple[bool, ...]
    generators: tuple[NativeGenerator, ...]
    external_ids: tuple[int, ...]
    _source_points: _ArraySnapshot
    domain: _Domain
    mode: Literal['standard', 'power']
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
        submitted, shifts, lattice, anchors, present = self._reference_arrays
        return RealizationReference(
            submitted.view(), shifts.view(), lattice.view(), anchors.view(),
            present.view(), self._periodic_axes)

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
    _token: object = field(default_factory=object, init=False, repr=False)


@dataclass(frozen=True, slots=True)
class LocalData:
    """Input-aligned output of one insertion pass, before public reporting.

    Sharing the generator tuple and immutable array snapshots with an optional
    capture keeps one vertex pool per owner. The two permissions are distinct:
    a requested product can require more geometry than the caller selected.
    """

    domain: _Domain
    mode: Literal['standard', 'power']
    external_ids: tuple[int, ...]
    periodic_axes: tuple[bool, ...]
    sites: _ArraySnapshot
    shifts: _ArraySnapshot
    anchors: _ArraySnapshot
    measures: _ArraySnapshot
    empty_mask: _ArraySnapshot
    input_weights: _ArraySnapshot | None
    backend_radii: _ArraySnapshot | None
    representation_shift: float | None
    reporting_matrix: tuple[tuple[float, ...], ...]
    reporting_origin: tuple[float, ...]
    reporting_parity: int
    generators: tuple[NativeGenerator, ...]
    geometry: bool
    capture: ContactCapture | None

    def __post_init__(self):
        """Check alignment and provenance at the internal construction boundary.

        Input preparation validates scalar types and ranges. Native readback
        validates the payload of each generator. Check the assembled snapshots
        here, without rebuilding cells from mutable dictionaries.
        """
        mode = require_string_choice(
            self.mode, name='mode', choices=('standard', 'power'))
        object.__setattr__(self, 'mode', mode)
        n, d = len(self.generators), len(self.periodic_axes)
        if d not in (2, 3) or type(self.geometry) is not bool:
            raise ValueError('invalid local dimension or geometry selection')
        if (len(self.external_ids) != n or len(set(self.external_ids)) != n
                or any(type(i) is not int or i < 0 for i in self.external_ids)):
            raise ValueError('ids must be unique non-negative integers')
        if (self.sites.shape != (n, d) or self.anchors.shape != (n, d)
                or self.shifts.shape != (n, d)
                or self.shifts.view().dtype != np.int64
                or not np.isfinite(self.sites.view()).all()
                or not np.isfinite(self.anchors.view()).all()):
            raise ValueError('invalid sites, anchors or preparation shifts')
        measures, empty = self.measures.view(), self.empty_mask.view()
        if (empty.shape != (n,) or empty.dtype != np.bool_
                or measures.shape != (n,) or not np.isfinite(measures).all()
                or np.any(measures < 0.) or np.any(measures[empty] != 0.)):
            raise ValueError('invalid native measures or empty mask')
        if any(g.internal_id != i or g.computed == empty[i]
               for i, g in enumerate(self.generators)):
            raise ValueError('native disposition or input row mismatch')
        self._check_power(n)
        if self.capture is not None:
            e = self.capture.evidence
            if (e.generators is not self.generators
                    or e.external_ids != self.external_ids
                    or e._periodic_axes != self.periodic_axes
                    or e.domain != self.domain or e.mode != self.mode
                    or e._source_points != self.sites
                    or e._reference_arrays[1] != self.shifts
                    or e._reference_arrays[3] != self.anchors
                    or e._input_weights != self.input_weights
                    or e._backend_radii != self.backend_radii
                    or e._representation_shift != self.representation_shift
                    or e.reporting_matrix != self.reporting_matrix
                    or e.reporting_origin != self.reporting_origin
                    or e.reporting_parity != self.reporting_parity):
                raise ValueError('contact capture disagrees with local operands')

    def _check_power(self, n: int) -> None:
        weights, radii = self.input_weights, self.backend_radii
        shift = self.representation_shift
        if self.mode == 'standard':
            if weights is not None or radii is not None or shift is not None:
                raise ValueError('standard mode cannot carry power inputs')
            return
        if (radii is None or radii.shape != (n,)
                or not np.isfinite(radii.view()).all() or np.any(radii.view() < 0)):
            raise ValueError('power mode requires finite non-negative backend_radii')
        if weights is None:
            if shift is not None:
                raise ValueError('direct-radius input cannot have a weight shift')
            return
        if weights.shape != (n,) or shift is None:
            raise ValueError('expected one weight per row and a representation shift')
        expected, _ = weights_to_radii(weights.view(), weight_shift=shift)
        if not np.array_equal(expected, radii.view()):
            raise ValueError('backend_radii do not match the weight representation')


def _geometry(vertices, boundaries, adjacency, dim, include_adjacency):
    """Validate immutable local operands. Invalid numeric geometry stays observed."""
    local = tuple(vertices)
    count = len(local)
    for vertex in local:
        if type(vertex) is not tuple or len(vertex) != dim:
            raise ValueError('invalid local vertex shape')
        for x in vertex:
            if type(x) is not float:
                raise ValueError('invalid local vertex scalar')

    sides = []
    for ordinal, (label, indices) in enumerate(boundaries):
        if type(label) is not int:
            raise ValueError('invalid boundary label')
        slots = tuple(indices)
        if dim == 2 and len(slots) != 2:
            raise ValueError('invalid edge endpoint count')
        for v in slots:
            if type(v) is not int or not 0 <= v < count:
                raise ValueError('invalid boundary vertex index')
        sides.append(NativeBoundary(ordinal, slots, label))

    adjacency = tuple(adjacency)
    if len(adjacency) != (count if include_adjacency else 0):
        raise ValueError('invalid adjacency length')
    for row in adjacency:
        if type(row) is not tuple:
            raise ValueError('invalid adjacency row')
        for v in row:
            if type(v) is not int or not 0 <= v < count:
                raise ValueError('invalid adjacency index')
    return local, tuple(sides), adjacency


def _readback(prepared, records, *, domain, mode, power_input, lattice, frame,
              cells=None, opts=None, geometry=False, retain=False, contact_tol=None):
    """Check primary readback by internal ID, independently of block order.

    Raw calls pass their separate computed cells for a disposition cross-check.
    Local calls carry the native measure and requested adjacency in each row.
    """
    n, dim = prepared.native_points.shape
    anchors = np.empty((n, dim), dtype=np.float64)
    generators = [None] * n
    measures = None if opts is None else np.empty(n, dtype=np.float64)
    try:
        for row in records:
            if opts is None:
                pid, anchor, radius, computed, vertices, boundaries = row
                adjacency, measure = (), None
            else:
                (pid, anchor, radius, computed, vertices, boundaries,
                 adjacency, measure) = row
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
            local, boundary_rows, adjacency = _geometry(
                vertices, boundaries, adjacency, dim, opts is not None and opts[1])
            if not computed and (local or boundary_rows):
                raise ValueError('native-empty generator has geometry')
            if opts is not None:
                assert measures is not None
                if not computed and mode == 'standard':
                    raise ValueError('native standard compute omitted a cell')
                if (type(measure) is not float or not math.isfinite(measure)
                        or measure < 0 or (not computed and measure != 0)):
                    raise ValueError('invalid native cell measure')
                if (not opts[0] and local) or (not opts[2] and boundary_rows):
                    raise ValueError('unexpected geometry payload')
                measures[pid] = measure
            anchors[pid] = anchor
            generators[pid] = NativeGenerator(pid, radius, computed, local,
                                              boundary_rows, adjacency)
        if any(g is None for g in generators):
            raise ValueError('missing inserted generator record')
        if (cells is not None and
                {g.internal_id for g in generators if g.computed} !=
                {c['id'] for c in cells}):
            raise ValueError('cell disposition disagrees with native output')
    except (TypeError, ValueError, IndexError) as exc:
        raise RuntimeError(f'malformed native evidence: {exc}') from exc

    generators = tuple(generators)
    ids = tuple(map(int, prepared.external_ids))
    axes = tuple(prepared.periodic_axes)
    sites = _ArraySnapshot.capture(prepared.input_points_cart)
    shifts = _ArraySnapshot.capture(prepared.remap_shifts)
    anchors = _ArraySnapshot.capture(anchors)
    weights = (None if power_input.input_weights is None else
               _ArraySnapshot.capture(power_input.input_weights))
    radii = (None if power_input.backend_radii is None else
             _ArraySnapshot.capture(power_input.backend_radii))
    shift = power_input.representation_shift
    matrix = np.eye(dim) if frame is None else frame.rotation_to_internal
    origin = np.zeros(dim) if frame is None else frame.origin
    matrix = tuple(tuple(map(float, row)) for row in matrix)
    origin = tuple(map(float, origin))
    parity = 1 if frame is None else frame.parity

    capture = None
    if opts is None or retain:
        reference_arrays = (
            _ArraySnapshot.capture(prepared.native_points), shifts,
            _ArraySnapshot.capture(lattice, dtype=np.float64), anchors,
            _ArraySnapshot.capture(np.ones(n, dtype=bool)),
        )
        evidence = NativeEvidence(
            _reference_arrays=reference_arrays, _periodic_axes=axes,
            generators=generators, external_ids=ids, _source_points=sites,
            domain=domain, mode=mode, _input_weights=weights, _backend_radii=radii,
            _representation_shift=shift, reporting_matrix=matrix,
            reporting_origin=origin, reporting_parity=parity)
        if opts is None:
            return evidence
        capture = ContactCapture(evidence, contact_tol)

    empty = np.fromiter((not g.computed for g in generators), bool, count=n)
    return LocalData(
        domain=domain, mode=mode, external_ids=ids, periodic_axes=axes, sites=sites,
        shifts=shifts, anchors=anchors, measures=_ArraySnapshot.capture(measures),
        empty_mask=_ArraySnapshot.capture(empty), input_weights=weights,
        backend_radii=radii, representation_shift=shift, reporting_matrix=matrix,
        reporting_origin=origin, reporting_parity=parity, generators=generators,
        geometry=geometry, capture=capture)


def capture_native_evidence(prepared, records, cells, *, lattice, domain, mode,
                            power_input, frame=None) -> NativeEvidence:
    """Capture raw-route evidence before synthetic cells or public reporting."""
    return _readback(prepared, records, domain=domain, mode=mode,
                     power_input=power_input, lattice=lattice, frame=frame,
                     cells=cells)


def collect_local(prepared, records, *, lattice, domain, mode, power_input,
                  opts, geometry, retain, contact_tol, frame=None) -> LocalData:
    """Read the selected local payload without creating editable records."""
    return _readback(prepared, records, domain=domain, mode=mode,
                     power_input=power_input, lattice=lattice, frame=frame,
                     opts=opts, geometry=geometry, retain=retain,
                     contact_tol=contact_tol)
