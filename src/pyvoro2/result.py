"""Common structured result contract for 2D and 3D tessellations."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._internal.cell_output import export_cells
from ._internal.native_evidence import (
    ContactCapture, LocalData, _ArraySnapshot, _Domain,
)
from ._internal.validation import require_string_choice
from .complex import ObservedComplex, _build_complex
from .contacts import BoundaryAttribution, _derive_capture, _requested_products
from .domains import PeriodicCell
from .local import LocalCellSequence, LocalEdge, LocalFace

if TYPE_CHECKING:
    from .diagnostics import TessellationDiagnostics
    from .planar.diagnostics import TessellationDiagnostics as PlanarDiagnostics
    from .planar.normalize import NormalizedTopology, NormalizedVertices
    _Diagnostics = TessellationDiagnostics | PlanarDiagnostics


@dataclass(frozen=True, slots=True, eq=False, init=False)
class TessellationResult:
    """Input-aligned output of spatial or planar ``compute``.

    Each entry in ``cells`` has the same row as ``sites``, ``ids``, ``anchors``,
    ``site_shifts``, ``cell_measures`` and ``empty_mask``. These arrays are
    read-only snapshots. Local views can outlive the result. Use ``to_cells()``
    for editable records, or ``output="cells"`` for low-level flags and order.

    Capturing evidence permits explicit cumulative contact requests. Only
    ``derive_complex()`` or a compute-time complex request attempts assembly.
    A shallow copy publishes independently. Copy or pickle related objects
    together to preserve associations within the copy.
    """

    _data: LocalData = field(repr=False)
    _ids: _ArraySnapshot = field(repr=False)
    cells: LocalCellSequence
    contacts: BoundaryAttribution | None = field(repr=False)
    tessellation_diagnostics: _Diagnostics | None = field(repr=False)
    normalized_vertices: NormalizedVertices | None = field(repr=False)
    normalized_topology: NormalizedTopology | None = field(repr=False)
    complex: ObservedComplex | None = field(repr=False)

    def __init__(self) -> None:
        raise TypeError('use compute() to create a tessellation result')

    def __copy__(self) -> TessellationResult:
        # Share immutable operands and existing products, fork future publication.
        fork = _build_tessellation_result(
            self._data, self.contacts, self.tessellation_diagnostics,
            self.normalized_vertices, self.normalized_topology)
        object.__setattr__(fork, 'complex', self.complex)
        return fork

    def to_cells(self) -> list[dict[str, Any]]:
        """Export fresh editable records in input order, including empty sites.

        Honors ``return_geometry``. Captured records keep immutable occurrence
        references for joins with this operation's contact tables. No derived
        identity is projected into the records. Plain records remap native
        labels to user IDs using the raw output convention.
        """
        return export_cells(self._data)

    @property
    def dimension(self) -> Literal[2, 3]:
        """Cartesian dimension, either 2 or 3."""
        return 2 if len(self._data.periodic_axes) == 2 else 3

    @property
    def domain(self) -> _Domain:
        """Domain of the original operation."""
        return self._data.domain

    @property
    def mode(self) -> Literal['standard', 'power']:
        """Forward tessellation mode."""
        return self._data.mode

    @property
    def sites(self) -> np.ndarray:
        """Original Cartesian input in row order."""
        return self._data.sites.view()

    @property
    def ids(self) -> np.ndarray:
        """External IDs in input order."""
        return self._ids.view()

    @property
    def anchors(self) -> np.ndarray:
        """Stored generators in Cartesian coordinates, NaN if unreportable."""
        return self.cells._anchors()

    @property
    def site_shifts(self) -> np.ndarray:
        """Preparation coefficients K in input order, including empty sites."""
        return self._data.shifts.view()

    @property
    def periodic_axes(self) -> tuple[bool, ...]:
        """Active translation directions in basis order."""
        return self._data.periodic_axes

    @property
    def periodic_dimension(self) -> int:
        """Number of active translation directions."""
        return sum(self.periodic_axes)

    @property
    def origin(self) -> tuple[float, ...]:
        """Lower rectangular bounds or the supplied lattice origin."""
        domain = self.domain
        if isinstance(domain, PeriodicCell):
            return self._data.reporting_origin
        return tuple(lo for lo, _ in domain.bounds)

    @property
    def translation_vectors(self) -> np.ndarray | None:
        """User Cartesian row basis, with translations only on active axes."""
        if not self.periodic_dimension:
            return None
        domain = self.domain
        if isinstance(domain, PeriodicCell):
            basis = domain.vectors
        else:
            basis = np.diag([hi-lo for lo, hi in domain.bounds])
        return _ArraySnapshot.capture(basis, dtype=np.float64).view()

    @property
    def cell_measures(self) -> np.ndarray:
        """Native measures in input order, with zeros for empty cells."""
        return self._data.measures.view()

    @property
    def empty_mask(self) -> np.ndarray:
        """Native empty disposition, independent of the measure."""
        return self._data.empty_mask.view()

    @property
    def input_weights(self) -> np.ndarray | None:
        """Original power weights when supplied."""
        weights = self._data.input_weights
        return None if weights is None else weights.view()

    @property
    def backend_radii(self) -> np.ndarray | None:
        """Radii used by the power backend, otherwise None."""
        radii = self._data.backend_radii
        return None if radii is None else radii.view()

    @property
    def representation_shift(self) -> float | None:
        """Common weight shift, present only for a weight input."""
        return self._data.representation_shift

    @property
    def _contact_capture(self) -> ContactCapture | None:
        return self._data.capture

    def require_boundaries(self) -> tuple[tuple[LocalFace | LocalEdge, ...], ...]:
        """Directed sides in input order, with an empty tuple for hidden cells."""
        if not self.has_boundaries:
            raise ValueError('boundaries omitted, compute with return_geometry=True')
        return tuple(c.edges if self.dimension == 2 else c.faces for c in self.cells)

    @property
    def measure_kind(self) -> Literal['area', 'volume']:
        """Dimension-specific name of the values in ``cell_measures``."""

        return 'area' if self.dimension == 2 else 'volume'

    @property
    def boundary_kind(self) -> Literal['edges', 'faces']:
        """Name of the dimension-specific local boundary collection."""

        return 'edges' if self.dimension == 2 else 'faces'

    @property
    def has_tessellation_diagnostics(self) -> bool:
        """Whether dimension-specific tessellation diagnostics are present."""

        return self.tessellation_diagnostics is not None

    @property
    def has_normalized_vertices(self) -> bool:
        """Whether dimension-specific vertex normalization is present."""

        return self.normalized_vertices is not None

    @property
    def has_normalized_topology(self) -> bool:
        """Whether dimension-specific topology normalization is present."""

        return self.normalized_topology is not None

    @property
    def global_vertices(self) -> np.ndarray | None:
        """Global planar vertices from the available normalized output.

        It is ``None`` when no planar normalization output is available.
        """

        if self.normalized_topology is not None:
            return self.normalized_topology.global_vertices
        if self.normalized_vertices is not None:
            return self.normalized_vertices.global_vertices
        return None

    @property
    def global_edges(self) -> list[dict[str, Any]] | None:
        """Global planar edges when topology normalization is available."""

        if self.normalized_topology is None:
            return None
        return self.normalized_topology.global_edges

    @property
    def has_boundaries(self) -> bool:
        """Whether this result includes local geometry, even for zero inputs."""

        return self._data.geometry

    @property
    def has_periodic_shifts(self) -> bool:
        """Whether a periodic result has complete authoritative anchor identities."""

        return (self.contacts is not None
                and any(self.contacts._evidence._periodic_axes)
                and self.contacts.is_complete(reference='anchor'))

    @property
    def has_contact_evidence(self) -> bool:
        """Whether immutable evidence was retained; never initiates derivation."""
        return self._contact_capture is not None

    @property
    def has_contacts(self) -> bool:
        """Table availability, including measures-only; independent of completeness."""
        return self.contacts is not None

    def require_contacts(self) -> BoundaryAttribution:
        """Return partial observed evidence; coverage is a separate explicit gate."""
        if self.contacts is None:
            raise ValueError(
                'contacts table is not available; explicitly derive retained evidence '
                'or request contacts/boundary_measures at compute time')
        return self.contacts

    def derive_contacts(
        self, product: Literal['identity', 'reciprocal'] | None = None, *,
        measures: bool = False,
    ) -> BoundaryAttribution:
        """Publish and return cumulative immutable products of this operation.

        The original tolerance is fixed. Saved local boundaries observe the
        new selection. Earlier tables and editable exports remain unchanged.
        Calls on the table stay detached. Serialize upgrades on one result.
        Plain results without retained evidence cannot be upgraded.
        """
        products = _requested_products(product, measures)
        current = self.contacts
        if current is not None:
            candidate = current.derive_contacts(product, measures=measures)
            if candidate is current:
                return current
        else:
            if self._contact_capture is None:
                raise ValueError(
                    'no retained contact evidence; compute with contacts="retain"')
            candidate = _derive_capture(self._contact_capture, products)
        self._publish_contacts(candidate)
        return candidate

    def derive_complex(
        self, *, source: Literal['established'] = 'established'
    ) -> ObservedComplex:
        """Publish reciprocal contacts, then a complete assembly or refusal.

        Uses only retained evidence. Check the returned object's structural
        status separately from coordinate agreement. Repeated calls reuse
        either outcome. Serialize updates to this result.
        """
        require_string_choice(source, name='source', choices=('established',))
        if self.complex is not None:
            return self.complex
        if self._contact_capture is None:
            raise ValueError('compute with contacts="retain" or complex="established"')
        contacts = self.derive_contacts('reciprocal')
        candidate = _build_complex(self._contact_capture, contacts,
                                   self._data.measures)
        object.__setattr__(self, 'complex', candidate)
        return candidate

    def _publish_contacts(self, candidate: BoundaryAttribution) -> None:
        """Stage attached planar selections before the non-failing slot writes."""
        vertices, topology = self.normalized_vertices, self.normalized_topology
        if self.dimension == 2:
            if vertices is not None:
                vertices = replace(vertices, _contacts=candidate)
            if topology is not None:
                topology = replace(topology, _contacts=candidate)
        staged = self.cells._stage(candidate)
        self.cells._publish(candidate, staged)
        object.__setattr__(self, 'normalized_vertices', vertices)
        object.__setattr__(self, 'normalized_topology', topology)
        object.__setattr__(self, 'contacts', candidate)

    def require_tessellation_diagnostics(self) -> _Diagnostics:
        """Return tessellation diagnostics or raise if none were computed."""

        if self.tessellation_diagnostics is None:
            raise ValueError(
                'tessellation diagnostics are not available; request '
                'diagnostics or enable a tessellation check'
            )
        return self.tessellation_diagnostics

    def require_normalized_vertices(self) -> NormalizedVertices:
        """Return normalized vertices or raise if none were computed."""

        if self.normalized_vertices is None:
            raise ValueError(
                'normalized vertices are not available; request vertex or '
                'topology normalization'
            )
        return self.normalized_vertices

    def require_normalized_topology(self) -> NormalizedTopology:
        """Return normalized topology or raise if none was computed."""

        if self.normalized_topology is None:
            raise ValueError(
                'normalized topology is not available; request topology '
                'normalization'
            )
        return self.normalized_topology


def _local_contacts(data: LocalData, products) -> BoundaryAttribution | None:
    if not products:
        return None
    assert data.capture is not None
    return _derive_capture(data.capture, products)


def _build_tessellation_result(
    data: LocalData,
    contacts: BoundaryAttribution | None = None,
    diagnostics: _Diagnostics | None = None,
    normalized_vertices: NormalizedVertices | None = None,
    normalized_topology: NormalizedTopology | None = None,
) -> TessellationResult:
    """Publish only the validated, owned operands of a single native readback."""
    if not isinstance(data, LocalData):
        raise TypeError('expected validated local tessellation data')
    if contacts is not None and not isinstance(contacts, BoundaryAttribution):
        raise ValueError('contacts must be a BoundaryAttribution')
    token = data.capture._token if data.capture is not None else object()
    cells = LocalCellSequence(data, contacts, token)
    result = object.__new__(TessellationResult)
    object.__setattr__(result, '_data', data)
    object.__setattr__(result, '_ids', _ArraySnapshot.capture(
        data.external_ids, dtype=np.int64))
    object.__setattr__(result, 'cells', cells)
    object.__setattr__(result, 'contacts', contacts)
    object.__setattr__(result, 'tessellation_diagnostics', diagnostics)
    object.__setattr__(result, 'normalized_vertices', normalized_vertices)
    object.__setattr__(result, 'normalized_topology', normalized_topology)
    object.__setattr__(result, 'complex', None)
    return result
