"""Oriented periodic incidence of original observations.

Obtain an ObservedComplex through a TessellationResult. Images retain their
owning complex, independently of the mutable raw output and later publication.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Generic, Literal, NamedTuple, SupportsIndex, TypeVar, cast, overload

import numpy as np
from numpy.typing import NDArray

from .contacts import PhysicalWall
from .local import LocalEdge, LocalFace
from ._internal import complex_geometry as geo
from ._internal.complex_assembly import Member, assemble
from ._internal.complex_geometry import MetricCheck, MetricSummary, MetricWitness, add
from ._internal.complex_input import ComplexIssue, Refusal, established
from ._internal.contact_geometry import area_vector, observed_measure, sub, vector
from ._internal.native_evidence import ContactCapture, _ArraySnapshot
from ._internal.validation import (
    INT64_MAX, INT64_MIN, _as_original_array, require_index, require_unmasked,
)


__all__ = [
    'ObservedComplex', 'ComplexError', 'ComplexIssue', 'Attachment',
    'Vertex', 'Edge', 'Face', 'Cell', 'CellSequence',
    'VertexObservation', 'EdgeObservation',
    'BoundaryObservation', 'MetricSummary', 'MetricCheck', 'MetricWitness',
    'BoundaryArrays',
]


_Point = tuple[float, ...]


class BoundaryArrays(NamedTuple):
    """CSR slices of immediate uses, in the same order as view boundaries."""
    offsets: np.ndarray
    child_ids: np.ndarray
    shifts: np.ndarray
    signs: np.ndarray


def _readonly(array):
    # Every export is detached, including object arrays of wide coefficients.
    array.setflags(write=False)
    return array


def _vectors(values, shape):
    result = np.empty(shape, dtype=np.float64)
    for row, value in zip(result.reshape(-1, shape[-1]), values):
        row[:] = np.nan if value is None else value
    return _readonly(result)


class ComplexError(ValueError):
    """Access to refused incidence. The issues retain original keys."""

    def __init__(self, issues: tuple[ComplexIssue, ...]):
        self.issues = issues
        first = issues[0]
        super().__init__(f'{first.code} at {first.keys}: {first.message}')

    def __reduce__(self):
        return type(self), (self.issues,)


@dataclass(frozen=True, slots=True)
class _Data:
    capture: ContactCapture
    measures: _ArraySnapshot
    layers: tuple
    walls: tuple
    tolerances: tuple
    frame: geo.Frame
    means: tuple
    metric: MetricSummary
    index: MappingProxyType = field(repr=False)

    def __reduce__(self):
        return _restore_data, (self.capture, self.measures, self.layers, self.walls,
                               self.tolerances, self.frame, self.means, self.metric)

    def aligned(self, key, potential):
        return geo.aligned_vertex(self.frame, self.capture.evidence, self.index,
                                  key, potential)

    def edge_points(self, i):
        return tuple(self.frame.lift(self.means[u.child], u.shift)
                     for u in self.layers[1].boundaries[i])

    def difference(self, i):
        a, b = self.edge_points(i)
        return sub(b, a)

    def ring_points(self, i, shift=()):
        """Native lifts of the oriented starts in a rank-two boundary."""
        points = []
        for edge in self.layers[2].boundaries[i]:
            start = self.layers[1].boundaries[edge.child][int(edge.sign < 0)]
            lift = add(edge.shift, start.shift)
            if shift:
                lift = add(shift, lift)
            points.append(self.frame.lift(self.means[start.child], lift))
        return tuple(points)

    def face_vector(self, i):
        points = self.ring_points(i)
        return area_vector(self.frame.relative(points, points[0]))

    def face_centroid(self, i, shift):
        points = self.ring_points(i)
        offset = geo.projected_centroid(self.frame.relative(points, points[0]))
        return self.frame.offset_position(points[0], shift, offset)

    def cell_moments(self, i, *, first):
        """Use the anchor as reference, even if it lies outside the cell."""
        base = self.frame.anchors[i]
        if len(base) == 2:
            ring = self.frame.relative(self.ring_points(i), base)
            return geo.polygon_moments(ring, first=first)
        faces = ((u.sign, self.frame.relative(self.ring_points(u.child, u.shift), base))
                 for u in self.layers[3].boundaries[i])
        return geo.shell_moments(faces, first=first)

    def cell_centroid(self, i, shift):
        _, offset = self.cell_moments(i, first=True)
        return self.frame.offset_position(self.frame.anchors[i], shift, offset)


def _restore_data(capture, *fields):
    # The shared owner index is disposable. A complex can outlive its table.
    ids = capture.evidence.external_ids
    index = MappingProxyType({site: i for i, site in enumerate(ids)})
    return _Data(capture, *fields, index)


def _build_complex(capture, table, measures):
    axes = capture.evidence._periodic_axes
    try:
        charts = established(capture, table)
        layers = assemble(charts)
    except Refusal as exc:
        return ObservedComplex(axes, exc.issues, None)
    walls = tuple(charts.walls.get(group[0].key) for group in layers[-2].groups)
    frame = charts.frame
    means = []

    def members():
        for i, group in enumerate(layers[0].groups):
            aligned = tuple(geo.aligned_vertex(frame, capture.evidence,
                                               charts.index, m.key, m.potential)
                            for m in group)
            center = geo.mean(aligned)
            means.append(center)
            for m, q in zip(group, aligned):
                tau = charts.tolerances[charts.index[m.key[0]]]
                yield i, m.key, m.potential, center, q, tau

    metric = geo.audit(frame, charts.index, members())
    data = _Data(capture, measures, layers, walls, charts.tolerances, frame,
                 tuple(means), metric, charts.index)
    return ObservedComplex(axes, (), data)


@dataclass(frozen=True, slots=True, eq=False)
class ObservedComplex:
    """Immutable result of one attempt to glue observed owner charts."""
    periodic_axes: tuple[bool, ...]
    issues: tuple[ComplexIssue, ...]
    _data: _Data | None

    @property
    def source(self) -> Literal['established']:
        return 'established'

    @property
    def dimension(self) -> int:
        return len(self.periodic_axes)

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def status(self) -> Literal['assembled', 'refused']:
        return 'assembled' if self.ok else 'refused'

    def raise_for_status(self) -> None:
        """Check structure only, independently of the coordinate audit."""
        if self.issues:
            raise ComplexError(self.issues)

    @property
    def _store(self) -> _Data:
        self.raise_for_status()
        assert self._data is not None
        return self._data

    @property
    def metric(self) -> MetricSummary:
        return self._store.metric

    @property
    def native_lattice(self) -> tuple[_Point, ...]:
        return tuple(tuple(map(float, row)) for row in self._store.frame.lattice)

    @property
    def reporting_matrix(self) -> tuple[_Point, ...]:
        return self._store.capture.evidence.reporting_matrix

    @property
    def reporting_origin(self) -> _Point:
        return self._store.capture.evidence.reporting_origin

    @property
    def reporting_parity(self) -> int:
        return self._store.capture.evidence.reporting_parity

    @property
    def site_ids(self) -> tuple[int, ...]:
        return self._store.capture.evidence.external_ids

    def native_anchor(self, site_id) -> _Point:
        """Genuine stored anchor in native coordinates, including hidden sites."""
        data = self._store
        index = data.index[require_index(site_id, name='site_id')]
        return tuple(map(float, data.frame.anchors[index]))

    def _lookup(self, rank, key):
        data = self._store
        if isinstance(key, np.ma.MaskedArray):
            require_unmasked(key, name='occurrence')
        key = tuple(require_index(k, name='occurrence') for k in key)
        i, member = data.layers[rank].index[key]
        return self._image(rank, i, member.potential)

    def vertex_for(self, key) -> Vertex:
        """Image at (external site ID, original native vertex slot)."""
        return self._lookup(0, key)

    @overload
    def boundary_for(self, key: LocalFace) -> Face: ...

    @overload
    def boundary_for(self, key: LocalEdge) -> Edge: ...

    @overload
    def boundary_for(self, key: tuple[SupportsIndex, SupportsIndex]) -> Edge | Face: ...

    def boundary_for(
        self, key: LocalFace | LocalEdge | tuple[SupportsIndex, SupportsIndex],
    ) -> Edge | Face:
        """Look up a local boundary or (external owner ID, native ordinal).

        A local view must come from this operation. The returned image includes
        the original occurrence's lift. For an owner image ``c``, use
        ``g.boundary_for(side).translated(c.shift)``.
        """
        if isinstance(key, (LocalEdge, LocalFace)):
            data = self._store
            cls = LocalEdge if self.dimension == 2 else LocalFace
            evidence = data.capture.evidence
            owner = key.owner
            i, ordinal = owner.site_index, key.occurrence[1]
            if (not isinstance(key, cls)
                    or owner._token is not data.capture._token
                    or not 0 <= i < len(evidence.generators)
                    or evidence.external_ids[i] != owner.site_id
                    or evidence.generators[i] is not owner._generator
                    or not 0 <= ordinal < len(owner._generator.boundaries)
                    or owner._generator.boundaries[ordinal] is not key._native):
                raise ValueError('local boundary belongs to a different operation')
            key = key.occurrence
        return self._lookup(self.dimension-1, key)

    def edge_for(self, key) -> Edge:
        """Spatial edge image at (external site ID, smaller slot, larger slot)."""
        self.raise_for_status()
        if self.dimension != 3:
            raise KeyError(key)
        return self._lookup(1, key)

    def _image(self, rank, i, shift):
        kind = Cell if rank == self.dimension else (Vertex, Edge, Face)[rank]
        return kind(self, i, shift)

    def _sequence(self, rank):
        layers = self._store.layers
        return _Images(self, rank, 0 if rank is None else len(layers[rank].groups))

    @property
    def vertices(self) -> Sequence[Vertex]:
        return self._sequence(0)

    @property
    def edges(self) -> Sequence[Edge]:
        return self._sequence(1)

    @property
    def faces(self) -> Sequence[Face]:
        return self._sequence(2 if self.dimension == 3 else None)

    @property
    def cells(self) -> CellSequence:
        """One zero-image cell per input row, including native-empty sites."""
        return CellSequence(self, self.dimension, len(self.site_ids))

    def _shift(self, values):
        try:
            shift = tuple(require_index(v, name='shift') for v in values)
        except TypeError:
            raise ValueError('expected an integer shift vector') from None
        if len(shift) != self.dimension or any(
                n and not active for n, active in zip(shift, self.periodic_axes)):
            raise ValueError('invalid shift dimension or inactive component')
        return shift

    @property
    def vertex_positions(self) -> np.ndarray:
        """Zero-image reported coordinates, with all-NaN unavailable rows."""
        data = self._store
        zero = (0,) * self.dimension
        return _vectors((data.frame.position(q, zero) for q in data.means),
                        (len(data.means), self.dimension))

    def positions(self, vertex_ids, shifts) -> np.ndarray:
        """Export absolute vertex images with shapes S and S + (dimension,)."""
        data = self._store
        ids = _as_original_array(vertex_ids, name='vertex_ids')
        offsets = _as_original_array(shifts, name='shifts')
        if offsets.shape != ids.shape + (self.dimension,):
            raise ValueError('shifts must match vertex_ids.shape + (dimension,)')

        def values():
            for value, shift in zip(ids.flat, offsets.reshape(-1, self.dimension)):
                i = require_index(value, name='vertex ID', minimum=0,
                                  maximum=len(data.means)-1)
                yield data.frame.position(data.means[i], self._shift(shift))

        return _vectors(values(), offsets.shape)

    @property
    def edge_vectors(self) -> np.ndarray:
        data = self._store
        n = len(data.layers[1].groups)
        return _vectors((data.frame.vector(data.difference(i)) for i in range(n)),
                        (n, self.dimension))

    @property
    def edge_lengths(self) -> np.ndarray:
        data = self._store
        n = len(data.layers[1].groups)
        return _readonly(np.array([data.frame.length(data.difference(i))
                                   for i in range(n)], dtype=np.float64))

    @property
    def empty_mask(self) -> NDArray[np.bool_]:
        """Read-only native-empty flags in input order."""
        generators = self._store.capture.evidence.generators
        return _readonly(np.fromiter((not g.computed for g in generators),
                                     dtype=np.bool_, count=len(generators)))

    def boundary_arrays(self, k) -> BoundaryArrays:
        """All immediate uses at parent rank k, including both endpoint shifts."""
        data = self._store
        k = require_index(k, name='rank', minimum=1, maximum=self.dimension)
        rows = data.layers[k].boundaries
        offsets = np.empty(len(rows)+1, dtype=np.intp)
        offsets[0] = 0
        for i, row in enumerate(rows):
            offsets[i+1] = offsets[i] + len(row)
        wide = any(not INT64_MIN <= x <= INT64_MAX
                   for row in rows for u in row for x in u.shift)
        m = offsets[-1]
        ids = np.empty(m, dtype=np.intp)
        shifts = np.empty((m, self.dimension), dtype=object if wide else np.int64)
        signs = np.empty(m, dtype=np.int8)
        for i, use in enumerate(u for row in rows for u in row):
            ids[i], shifts[i], signs[i] = use
        return BoundaryArrays(*map(_readonly, (offsets, ids, shifts, signs)))

    def __repr__(self):
        if self.ok:
            generators = self._store.capture.evidence.generators
            active = sum(g.computed for g in generators)
            details = (f'sites={len(generators)}, active_regions={active}, '
                       f'vertices={len(self.vertices)}, edges={len(self.edges)}, '
                       f'faces={len(self.faces)}, metric_ok={self.metric.ok}')
        else:
            details = f'refused={self.issues[0].code}, issues={len(self.issues)}'
        return f'ObservedComplex({self.source}, {self.dimension}D, {details})'


_T = TypeVar('_T')
_ImageT = TypeVar('_ImageT', bound='_Image')
_ObservationT = TypeVar('_ObservationT', bound='_Observation')


@dataclass(frozen=True, slots=True)
class _Images(Sequence[_T]):
    owner: ObservedComplex
    rank: int | None
    size: int

    def __len__(self) -> int:
        return self.size

    @overload
    def __getitem__(self, i: SupportsIndex) -> _T: ...

    @overload
    def __getitem__(self, i: slice) -> tuple[_T, ...]: ...

    def __getitem__(self, i: SupportsIndex | slice) -> _T | tuple[_T, ...]:
        if isinstance(i, slice):
            i = slice(*(require_index(v, name='index') if v is not None else None
                        for v in (i.start, i.stop, i.step)))
            return tuple(self[j] for j in range(self.size)[i])
        i = range(self.size)[require_index(i, name='index')]
        return self.owner._image(self.rank, i, (0,) * self.owner.dimension)


class CellSequence(_Images['Cell']):
    """Read-only cells indexed by input row, with explicit external-ID lookup."""
    __slots__ = ()

    def by_id(self, site_id: SupportsIndex) -> Cell:
        """Return the zero image for an inserted external site ID."""
        site = require_index(site_id, name='site_id')
        return self[self.owner._store.index[site]]


@dataclass(frozen=True, slots=True)
class Attachment:
    """One oriented use, addressed by its ordinal in the parent boundary."""
    parent: _Image
    child: _Image
    ordinal: int
    sign: int


def _order(image):
    return image.id, image.shift


@dataclass(frozen=True, slots=True)
class _Image:
    _g: ObservedComplex = field(repr=False)
    id: int
    shift: tuple[int, ...]

    def __hash__(self):
        return hash((self._g, type(self), self.id, self.shift))

    @property
    def _rank(self) -> int:
        """Cells have top rank. Lower images override this with a fixed rank."""
        return self._g.dimension

    def _require_dimension(self, dimension: int, name: str) -> None:
        if self._g.dimension != dimension:
            raise AttributeError(f'{name} is only available in {dimension}D')

    def translated(self: _ImageT, delta: Sequence[SupportsIndex]) -> _ImageT:
        """Add a lattice coefficient vector without wrapping."""
        return type(self)(self._g, self.id, add(self.shift, self._g._shift(delta)))

    @property
    def boundary(self) -> tuple[Attachment, ...]:
        """Every immediate signed use, in parent order."""
        uses = self._g._store.layers[self._rank].boundaries[self.id]
        result = []
        for ordinal, u in enumerate(uses):
            child = self._g._image(self._rank-1, u.child, add(self.shift, u.shift))
            result.append(Attachment(self, child, ordinal, u.sign))
        return tuple(result)

    @property
    def coboundary(self) -> tuple[Attachment, ...]:
        """Every reverse use, including repeated uses by one parent."""
        if self._rank == self._g.dimension:
            return ()
        layer = self._g._store.layers[self._rank+1]
        uses = []
        for i, ordinal in layer.reverse[self.id]:
            u = layer.boundaries[i][ordinal]
            parent = self._g._image(self._rank+1, i, sub(self.shift, u.shift))
            uses.append(Attachment(parent, self, ordinal, u.sign))
        return tuple(sorted(uses, key=lambda a: (_order(a.parent), a.ordinal)))

    def _up(self, rank):
        images = {self}
        for _ in range(self._rank, rank):
            images = {a.parent for image in images for a in image.coboundary}
        return tuple(sorted(images, key=_order))

    def _children(self):
        return tuple(a.child for a in self.boundary)

    def _cycle(self):
        return tuple(a.child.vertices[0 if a.sign > 0 else 1] for a in self.boundary)


class _Lower(_Image, Generic[_ObservationT]):
    __slots__ = ()

    @property
    def cells(self) -> tuple[Cell, ...]:
        return self._up(self._g.dimension)

    def _observation(self, member: Member) -> _ObservationT:
        kind: type[_Observation]
        if self._rank == 0:
            kind = VertexObservation
        elif self._rank == self._g.dimension-1:
            kind = BoundaryObservation
        else:
            kind = EdgeObservation
        row = self._g._store.index[member.key[0]]
        cell = Cell(self._g, row, sub(self.shift, member.potential))
        obs = kind(member.key, member.potential, member.sign, cell)
        return cast(_ObservationT, obs)

    @property
    def observations(self) -> tuple[_ObservationT, ...]:
        """Original occurrences ordered by input row, then native slots or ordinal."""
        group = self._g._store.layers[self._rank].groups[self.id]
        return tuple(self._observation(m) for m in group)

    @property
    def representative(self) -> _ObservationT:
        return self._observation(self._g._store.layers[self._rank].groups[self.id][0])


class Vertex(_Lower['VertexObservation']):
    """A vertex image. Distinct lattice images may have equal coordinates."""
    __slots__ = ()
    _rank = 0

    @property
    def position(self) -> _Point | None:
        data = self._g._store
        return data.frame.position(data.means[self.id], self.shift)

    @property
    def metric(self) -> MetricSummary:
        data = self._g._store
        return geo.audit(data.frame, data.index, (
            (self.id, m.key, m.potential, data.means[self.id],
             data.aligned(m.key, m.potential), data.tolerances[data.index[m.key[0]]])
            for m in data.layers[0].groups[self.id]))

    @property
    def edges(self) -> tuple[Edge, ...]:
        return self._up(1)

    @property
    def faces(self) -> tuple[Face, ...]:
        return self._up(2) if self._g.dimension == 3 else ()


class Edge(_Lower['BoundaryObservation | EdgeObservation']):
    """Oriented edge with ordered tail and head images."""
    __slots__ = ()
    _rank = 1

    @property
    def endpoints(self) -> tuple[_Point | None, _Point | None]:
        tail, head = self.vertices
        return tail.position, head.position

    @property
    def vector(self) -> _Point | None:
        data = self._g._store
        return data.frame.vector(data.difference(self.id))

    @property
    def length(self) -> float | None:
        data = self._g._store
        return data.frame.length(data.difference(self.id))

    @property
    def centroid(self) -> _Point | None:
        """Midpoint of the unrounded lifted endpoints in this image."""
        data = self._g._store
        return data.frame.position(geo.mean(data.edge_points(self.id)), self.shift)

    @property
    def normal(self) -> _Point | None:
        """Right unit normal of the directed planar edge, if nonzero."""
        self._require_dimension(2, 'normal')
        data = self._g._store
        return data.frame.right_normal(data.difference(self.id))

    @property
    def vertices(self) -> tuple[Vertex, ...]:
        return self._children()

    @property
    def faces(self) -> tuple[Face, ...]:
        return self._up(2) if self._g.dimension == 3 else ()

    @property
    def wall(self) -> PhysicalWall | None:
        return self._g._store.walls[self.id] if self._g.dimension == 2 else None


class Face(_Lower['BoundaryObservation']):
    """Spatial face with the representative owner's outward orientation."""
    __slots__ = ()
    _rank = 2

    @property
    def area_vector(self) -> _Point | None:
        """Oriented vector area of the shared ring in reporting coordinates."""
        return geo.export_vector(self._g._store.face_vector(self.id))

    @property
    def area(self) -> float | None:
        """Magnitude of the unrounded shared area vector."""
        return geo.magnitude(self._g._store.face_vector(self.id))

    @property
    def normal(self) -> _Point | None:
        """Unit direction of the shared area vector, if nonzero."""
        return geo.unit_direction(self._g._store.face_vector(self.id))

    @property
    def centroid(self) -> _Point | None:
        """Centroid of the signed projection onto the plane through the vertex mean."""
        return self._g._store.face_centroid(self.id, self.shift)

    @property
    def edges(self) -> tuple[Edge, ...]:
        return self._children()

    @property
    def vertices(self) -> tuple[Vertex, ...]:
        return self._cycle()

    @property
    def wall(self) -> PhysicalWall | None:
        return self._g._store.walls[self.id]


class Cell(_Image):
    """One input site in a specified lattice image, possibly native-empty."""
    __slots__ = ()

    @property
    def site_index(self) -> int:
        """Input row, identical to the top-rank ID in every image."""
        return self.id

    @property
    def site_id(self) -> int:
        return self._g.site_ids[self.id]

    @property
    def faces(self) -> tuple[Face, ...]:
        return self._children() if self._rank == 3 else ()

    @property
    def _generator(self):
        return self._g._store.capture.evidence.generators[self.id]

    @property
    def is_empty(self) -> bool:
        """True only when the inserted generator had no native cell."""
        return not self._generator.computed

    @property
    def anchor(self) -> _Point | None:
        frame = self._g._store.frame
        return frame.position(frame.anchors[self.id], self.shift)

    def _shared_measure(self) -> float | None:
        content, _ = self._g._store.cell_moments(self.id, first=False)
        return geo.export_measure(content)

    @property
    def area(self) -> float | None:
        """Area of the shared planar walk, unavailable for negative content."""
        self._require_dimension(2, 'area')
        return self._shared_measure()

    @property
    def volume(self) -> float | None:
        """Signed volume of the shared mean fans, unavailable for negative content."""
        self._require_dimension(3, 'volume')
        return self._shared_measure()

    @property
    def centroid(self) -> _Point | None:
        """Centroid of the same shared walk or shell for positive signed content."""
        return self._g._store.cell_centroid(self.id, self.shift)

    @property
    def local_area(self) -> float:
        """Original input-aligned native area of this planar cell."""
        self._require_dimension(2, 'local_area')
        return float(self._g._store.measures.view()[self.id])

    @property
    def local_volume(self) -> float:
        """Original input-aligned native volume of this spatial cell."""
        self._require_dimension(3, 'local_volume')
        return float(self._g._store.measures.view()[self.id])

    @property
    def local_centroid(self) -> _Point | None:
        """Signed simplex centroid of this original chart in this image."""
        if self.is_empty:
            return None
        frame = self._g._store.frame
        z = geo.cell_centroid(self._generator, self._rank)
        if z is None:
            return None
        return frame.position(add(frame.anchors[self.id], z), self.shift)

    def observation(self, boundary: Edge | Face) -> BoundaryObservation:
        """Return the original directed observation in this exact owner image."""
        expected = Edge if self._rank == 2 else Face
        if not isinstance(boundary, expected) or boundary._g is not self._g:
            raise ValueError('expected a boundary of this complex and dimension')
        if self.is_empty:
            raise ValueError('empty cells have no incident boundaries')
        for obs in boundary.observations:
            if isinstance(obs, BoundaryObservation) and obs.cell == self:
                return obs
        raise ValueError('boundary is not incident to this cell image')

    def outward_normal(self, boundary: Edge | Face) -> _Point | None:
        """Orient the shared normal for this exact incident cell image.

        Raise ValueError for the same invalid incidences as observation().
        """
        sign = self.observation(boundary).sign
        normal = boundary.normal
        return normal if normal is None or sign > 0 else geo.neg(normal)

    def across(self, boundary: Edge | Face) -> Cell | None:
        """Follow one lifted incidence, returning None on an established wall."""
        self.observation(boundary)
        if boundary.wall is not None:
            return None
        # Reverse uses preserve both images even for a periodic self-interface.
        other, = (use.parent for use in boundary.coboundary if use.parent != self)
        assert isinstance(other, Cell)
        return other

    def _through_faces(self, attr):
        result = {}
        for use in self.boundary:
            polygon = getattr(use.child, attr)
            for image in polygon[::use.sign]:
                result.setdefault(image, None)
        return tuple(result)

    @property
    def edges(self) -> tuple[Edge, ...]:
        return self._children() if self._rank == 2 else self._through_faces('edges')

    @property
    def vertices(self) -> tuple[Vertex, ...]:
        return self._cycle() if self._rank == 2 else self._through_faces('vertices')


@dataclass(frozen=True, slots=True)
class _Observation:
    key: tuple[int, ...]
    potential: tuple[int, ...]
    sign: int
    cell: Cell


class VertexObservation(_Observation):
    """An original owner slot, with residuals at the two fixed audit lifts."""
    __slots__ = ()

    @property
    def local_position(self) -> _Point:
        return self.cell._generator.local_vertices[self.key[1]]

    @property
    def position(self) -> _Point | None:
        frame = self.cell._g._store.frame
        native = add(frame.anchors[self.cell.id], vector(self.local_position))
        return frame.position(native, self.cell.shift)

    @property
    def tolerance(self) -> Fraction:
        return self.cell._g._store.tolerances[self.cell.id]

    def _residuals(self):
        data = self.cell._g._store
        i, _ = data.layers[0].index[self.key]
        return geo.residuals(data.frame, self.potential, data.means[i],
                             data.aligned(self.key, self.potential))

    @property
    def native_residual_squared(self) -> Fraction:
        return self._residuals()[0]

    @property
    def reported_residual_squared(self) -> Fraction | None:
        return self._residuals()[1]


class EdgeObservation(_Observation):
    """Spatial local edge, once across its two incident faces."""
    __slots__ = ()

    @property
    def local_vertices(self) -> tuple[_Point, ...]:
        pool = self.cell._generator.local_vertices
        return tuple(pool[i] for i in self.key[1:])


class BoundaryObservation(_Observation):
    """One original directed planar edge or spatial face."""
    __slots__ = ()
    key: tuple[int, int]

    @property
    def _boundary(self):
        return self.cell._generator.boundaries[self.key[1]]

    @property
    def native_label(self) -> int:
        return self._boundary.native_label

    @property
    def vertex_indices(self) -> tuple[int, ...]:
        return self._boundary.vertices

    @property
    def local_vertices(self) -> tuple[_Point, ...]:
        pool = self.cell._generator.local_vertices
        return tuple(pool[i] for i in self.vertex_indices)

    @property
    def measure(self) -> float | None:
        """Original directed measure, independent of contact-table selection."""
        return observed_measure(self.local_vertices)

    @property
    def area(self) -> float | None:
        """Original spatial vector-area magnitude."""
        self.cell._require_dimension(3, 'area')
        return self.measure

    @property
    def length(self) -> float | None:
        """Original planar segment length."""
        self.cell._require_dimension(2, 'length')
        return self.measure

    @property
    def normal(self) -> _Point | None:
        return geo.reported_normal(self.cell._g._store.frame, self.local_vertices)

    @property
    def centroid(self) -> _Point | None:
        """Original midpoint or unsigned native-root fan centroid in this image."""
        frame = self.cell._g._store.frame
        z = geo.local_centroid(self.local_vertices)
        if z is None:
            return None
        return frame.position(add(frame.anchors[self.cell.id], z), self.cell.shift)
