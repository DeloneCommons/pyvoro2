"""Read-only local observations. A saved view owns only its own chart."""
from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal, NamedTuple, SupportsIndex, overload

import numpy as np

from . import contacts as ct
from ._internal import complex_geometry as geo
from ._internal.contact_geometry import observed_measure, vector
from ._internal.native_evidence import (
    LocalData, NativeBoundary, NativeGenerator, _ArraySnapshot,
)
from ._internal.validation import require_index


__all__ = ['LocalCell', 'LocalCellSequence', 'LocalFace', 'LocalEdge']

_Point = tuple[float, ...]
_Shift = tuple[int, ...]
_Status = Literal['not_requested', 'neighbor', 'wall', 'unresolved']


class _Selection(NamedTuple):
    """Owner-sized snapshot. Neither a table nor a back-reference to the result."""
    identity: bool
    rows: tuple[ct.ContactBoundary, ...]
    indices: tuple[int | None, ...]


def _select(table: ct.BoundaryAttribution | None, site_id: int,
            generator: NativeGenerator) -> _Selection | None:
    if table is None:
        return None
    rows = tuple(table[site_id, b.ordinal] for b in generator.boundaries)
    indices = tuple(None if row.adjacent_cell is None
                    else table._owner_index[row.adjacent_cell] for row in rows)
    return _Selection('identity' in table.products, rows, indices)


@dataclass(frozen=True, slots=True, eq=False)
class LocalCell:
    """One inserted generator and its native cell in the stored anchor image.

    The input row and external ID are distinct. An empty generator retains its
    coordinates and zero measure. For computed rows, geometry is available only
    when selected at compute time.
    """

    site_index: int
    site_id: int
    site: _Point
    site_shift: _Shift
    anchor: _Point | None
    _native_anchor: _Point = field(repr=False)
    _measure: float = field(repr=False)
    _generator: NativeGenerator = field(repr=False)
    _frame: geo.Frame = field(repr=False)
    _geometry: bool = field(repr=False)
    _token: object = field(repr=False)
    _selection: _Selection | None = field(repr=False)
    _identity_reporting: bool = field(default=False, init=False, repr=False)

    @property
    def is_empty(self) -> bool:
        """Whether the native engine reported no cell, independent of rounding."""
        return not self._generator.computed

    def _dimension(self, dimension: int, name: str) -> None:
        if len(self.site) != dimension:
            raise AttributeError(f'{name} is only available in {dimension}D')

    def _require_geometry(self) -> None:
        if not self._geometry and not self.is_empty:
            raise ValueError('geometry omitted, compute with return_geometry=True')

    @property
    def volume(self) -> float:
        """Native volume of this spatial cell."""
        self._dimension(3, 'volume')
        return self._measure

    @property
    def area(self) -> float:
        """Native area of this planar cell."""
        self._dimension(2, 'area')
        return self._measure

    def _position(self, offset) -> _Point | None:
        if offset is None:
            return None
        if self._identity_reporting and all(type(x) is float for x in offset):
            # For original binary64 slots the entire expression is one
            # nearest-even addition. With gradual underflow every nonzero
            # sum is at least one subnormal step, so only exact zero is
            # canonicalized. Nonfinite offsets and overflow both fail below.
            point = tuple((a + u) or 0. for a, u in zip(self._native_anchor, offset))
            return point if all(map(isfinite, point)) else None
        # Keep rational centroid offsets exact through the final rounding.
        if any(type(x) is float and not isfinite(x) for x in offset):
            return None
        native = geo.add(vector(self._native_anchor), vector(offset))
        return self._frame.position(native, ())

    @property
    def vertices(self) -> tuple[_Point | None, ...]:
        """Reported Cartesian positions in native slot order."""
        self._require_geometry()
        return tuple(self._position(v) for v in self._generator.local_vertices)

    @property
    def adjacency(self) -> tuple[tuple[int, ...], ...]:
        """Neighbors of each local vertex, in the original native order."""
        self._require_geometry()
        return self._generator.adjacency

    @property
    def centroid(self) -> _Point | None:
        """Signed simplex moment of the original shell in the anchor image."""
        self._require_geometry()
        g = self._generator
        if (self.is_empty or not g.boundaries
                or any(not b.vertices for b in g.boundaries)
                or not all(isfinite(x) for v in g.local_vertices for x in v)):
            return None
        return self._position(geo.cell_centroid(g, len(self.site)))

    @property
    def faces(self) -> tuple[LocalFace, ...]:
        """Original directed spatial faces."""
        self._dimension(3, 'faces')
        self._require_geometry()
        return tuple(LocalFace(self, b) for b in self._generator.boundaries)

    @property
    def edges(self) -> tuple[LocalEdge, ...]:
        """Original directed planar edges."""
        self._dimension(2, 'edges')
        self._require_geometry()
        return tuple(LocalEdge(self, b) for b in self._generator.boundaries)


@dataclass(frozen=True, slots=True)
class _Boundary:
    owner: LocalCell
    _native: NativeBoundary = field(repr=False)

    def __copy__(self):
        # A separately copied side keeps the selection current at copy time.
        return type(self)(copy(self.owner), self._native)

    @property
    def occurrence(self) -> tuple[int, int]:
        """External owner ID and original native boundary ordinal."""
        return self.owner.site_id, self._native.ordinal

    @property
    def native_label(self) -> int:
        """Original label before remapping, without an identity claim."""
        return self._native.native_label

    @property
    def vertex_indices(self) -> tuple[int, ...]:
        """Original slots into the owner's vertex pool."""
        return self._native.vertices

    @property
    def vertices(self) -> tuple[_Point | None, ...]:
        """Reported Cartesian positions in original directed order."""
        return tuple(self.owner._position(v) for v in self._offsets())

    def _offsets(self) -> tuple[_Point, ...]:
        pool = self.owner._generator.local_vertices
        return tuple(pool[i] for i in self.vertex_indices)

    @property
    def normal(self) -> _Point | None:
        """Outward unit direction transformed as a polar vector."""
        return geo.reported_normal(self.owner._frame, self._offsets())

    @property
    def centroid(self) -> _Point | None:
        """Reported segment midpoint or original-root fan centroid."""
        offsets = self._offsets()
        if not offsets or not all(isfinite(x) for v in offsets for x in v):
            return None
        return self.owner._position(geo.local_centroid(offsets))

    @property
    def contact(self) -> ct.ContactBoundary | None:
        """Currently selected immutable contact row, if a table was requested."""
        selected = self.owner._selection
        return None if selected is None else selected.rows[self._native.ordinal]

    @property
    def neighbor_status(self) -> _Status:
        """Availability of identity, independent of measures or reciprocity."""
        selected = self.owner._selection
        if selected is None or not selected.identity:
            return 'not_requested'
        row = selected.rows[self._native.ordinal]
        if row.wall is not None:
            return 'wall'
        if row.adjacent_cell is not None and row.anchor_shift is not None:
            return 'neighbor'
        return 'unresolved'

    def _identity(self) -> ct.ContactBoundary:
        status = self.neighbor_status
        if status == 'not_requested':
            raise ValueError('request contacts="identity" at compute time or '
                             'derive_contacts("identity") on retained evidence')
        row = self.contact
        assert row is not None
        if status == 'unresolved':
            reason = ', '.join(row.issues) or 'identity not established'
            raise ValueError(f'unresolved contact {self.occurrence}: {reason}')
        return row

    @property
    def neighbor_index(self) -> int | None:
        """Adjacent input row, or None for a verified wall."""
        self._identity()
        selected = self.owner._selection
        assert selected is not None
        return selected.indices[self._native.ordinal]

    @property
    def neighbor_id(self) -> int | None:
        """Adjacent external ID, or None for a verified wall."""
        return self._identity().adjacent_cell

    @property
    def anchor_shift(self) -> _Shift | None:
        """Adjacent anchor image used by observed traversal."""
        return self._identity().anchor_shift

    @property
    def effective_shift(self) -> _Shift | None:
        """Input-relative transport when established, otherwise None."""
        return self._identity().effective_shift

    @property
    def wall(self) -> ct.PhysicalWall | None:
        """Verified physical wall, or None for a neighbor."""
        return self._identity().wall


class LocalFace(_Boundary):
    """An original directed face of a three-dimensional local cell."""
    __slots__ = ()

    @property
    def area(self) -> float | None:
        """Vector-area magnitude on the original offsets."""
        return observed_measure(self._offsets())


class LocalEdge(_Boundary):
    """An original directed edge of a two-dimensional local cell."""
    __slots__ = ()

    @property
    def length(self) -> float | None:
        """Segment length on the original offsets."""
        return observed_measure(self._offsets())


@dataclass(frozen=True, slots=True, eq=False)
class LocalCellSequence(Sequence[LocalCell]):
    """Read-only input rows with external-ID lookup and lazy owner views.

    A shallow copy aliases this live sequence. Copy the result instead to
    publish contact selections independently.
    """

    _data: LocalData = field(repr=False)
    _table: ct.BoundaryAttribution | None = field(repr=False)
    _token: object = field(repr=False)
    _index: dict[int, int] = field(init=False, repr=False)
    _frame: geo.Frame = field(init=False, repr=False)
    _identity_reporting: bool = field(init=False, repr=False)
    _views: dict[int, LocalCell] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        data = self._data
        if self._table is not None and self._table._capture is not data.capture:
            raise ValueError('contact table belongs to a different operation')
        # Only the constant-sized reporting map is reachable from a local view.
        frame = geo.Frame((), tuple(map(vector, data.reporting_matrix)),
                          vector(data.reporting_origin), ())
        object.__setattr__(self, '_frame', frame)
        identity = not any(data.reporting_origin) and all(
            x == (1. if i == j else 0.)
            for i, row in enumerate(data.reporting_matrix) for j, x in enumerate(row))
        object.__setattr__(self, '_identity_reporting', identity)
        object.__setattr__(self, '_index',
                           {site: i for i, site in enumerate(data.external_ids)})

    def __copy__(self) -> LocalCellSequence:
        # The owner cache and its current contact selection must stay together.
        return self

    def __len__(self) -> int:
        return len(self._data.generators)

    @overload
    def __getitem__(self, i: SupportsIndex) -> LocalCell: ...

    @overload
    def __getitem__(self, i: slice) -> tuple[LocalCell, ...]: ...

    def __getitem__(
        self, i: SupportsIndex | slice,
    ) -> LocalCell | tuple[LocalCell, ...]:
        if isinstance(i, slice):
            i = slice(*(require_index(v, name='index') if v is not None else None
                        for v in (i.start, i.stop, i.step)))
            return tuple(self[j] for j in range(len(self))[i])
        i = range(len(self))[require_index(i, name='index')]
        if i not in self._views:
            data = self._data
            site_id = data.external_ids[i]
            generator = data.generators[i]
            native = tuple(map(float, data.anchors.view()[i]))
            anchor = (tuple(x or 0. for x in native) if self._identity_reporting
                      else self._frame.position(vector(native), ()))
            cell = LocalCell(
                site_index=i, site_id=site_id,
                site=tuple(map(float, data.sites.view()[i])),
                site_shift=tuple(map(int, data.shifts.view()[i])),
                anchor=anchor,
                _native_anchor=native, _measure=float(data.measures.view()[i]),
                _generator=generator, _frame=self._frame, _geometry=data.geometry,
                _token=self._token, _selection=_select(self._table, site_id, generator))
            object.__setattr__(cell, '_identity_reporting', self._identity_reporting)
            self._views[i] = cell
        return self._views[i]

    def by_id(self, site_id: SupportsIndex) -> LocalCell:
        """Look up an external ID, even when the inserted site is hidden."""
        return self[self._index[require_index(site_id, name='site_id')]]

    def _stage(self, table: ct.BoundaryAttribution):
        if table._capture is not self._data.capture:
            raise ValueError('contact table belongs to a different operation')
        return tuple((c, _select(table, c.site_id, c._generator))
                     for c in self._views.values())

    def _publish(self, table: ct.BoundaryAttribution, staged) -> None:
        for cell, selection in staged:
            object.__setattr__(cell, '_selection', selection)
        object.__setattr__(self, '_table', table)

    def _anchors(self) -> np.ndarray:
        data = self._data
        if hasattr(data.domain, 'bounds'):
            return data.anchors.view()
        result = np.empty(data.anchors.shape, dtype=np.float64)
        for i, anchor in enumerate(data.anchors.view()):
            position = self._frame.position(vector(anchor), ())
            result[i] = position if position is not None else np.nan
        return _ArraySnapshot.capture(result).view()
