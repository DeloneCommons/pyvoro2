# Local cells and periodic neighbors

`compute` returns one read-only local cell per input site in 3D and 2D.
Start with the input row or the external site ID. You can measure a face
immediately, request its neighbor later and cross that exact interface.

## Find a cell and inspect a face

Two sites can share several periodic interfaces. In this example the box has
period 4 along X. The second input is at 7.5 and its stored generator is at
3.5. We want the neighbor on the **left** of the first site.

```python
import pyvoro2 as pv

box = pv.OrthorhombicCell(
    ((0., 4.), (0., 2.), (0., 2.)), periodic=(True, True, True))
r = pv.compute([[.5, 1., 1.], [7.5, 1., 1.]], domain=box,
               ids=[37, 91], contacts="retain")
owner = r.cells.by_id(37)
other = r.cells[1]
assert owner.site_index == 0 and other.site_id == 91
assert other.site == (7.5, 1., 1.) and other.anchor == (3.5, 1., 1.)
assert other.site_shift == (1, 0, 0)

faces = owner.faces
assert r.contacts is None and r.complex is None
assert all(f.neighbor_status == "not_requested" for f in faces)
assert owner.volume == 8.
for face in faces:
    print(face.occurrence, face.area, face.normal, face.centroid)
```

A plain result supports the same local geometry. Here `contacts="retain"`
also keeps the evidence needed for later requests. Reading a face never
starts a search. Request identity explicitly, then select **both** the
neighbor ID and the image.

```python
table = r.derive_contacts("identity")
left, = (f for f in faces if f.neighbor_id == 91 and f.anchor_shift == (-1, 0, 0))
assert left.neighbor_index == 1 and left.contact == table[left.occurrence]
assert left.effective_shift == (-2, 0, 0)
assert left.normal == (-1., 0., 0.)
assert left.area == 4. and left.contact.measure is None
```

| Coefficients along X | Reference in this example |
| --- | --- |
| `other.site_shift[0] == 1` | From the anchor at 3.5 to the submitted source at 7.5. |
| `left.anchor_shift[0] == -1` | From the anchor at 3.5 to the neighbor at −0.5. Use this for traversal. |
| `left.effective_shift[0] == -2` | From the source at 7.5 to the neighbor at −0.5. Use this for source-indexed constraints. |

With ordinary aligned anchors the effective shift is
\(E = H + K_i - K_j\), where \(H\) is the anchor shift and \(K\)
is the preparation shift. The general [realization reference](../periodic-contacts.md)
also accounts for differences between prepared submissions and actual stored
anchors. Effective transport can be unavailable even for a proven neighbor.
Inspect `left.contact.issues` in that case.

## Cross the chosen interface

```python
g = r.derive_complex()
g.raise_for_status()
cell = g.cells[owner.site_index]
interface = g.boundary_for(left)
neighbor = cell.across(interface)
assert neighbor == g.cells[1].translated((-1, 0, 0))
assert neighbor.anchor == (-.5, 1., 1.)
assert neighbor.across(interface) == cell
side = cell.observation(interface)
assert side.key == left.occurrence and side.area == left.area
assert r.contacts[side.key].measure is None
assert cell.outward_normal(interface) == (-1., 0., 0.)
assert neighbor.outward_normal(interface) == (1., 0., 0.)
assert cell.local_volume == owner.volume
assert g.cells[1].translated(other.site_shift).anchor == other.site
```

Measure the shared ring with `interface.area` and the assembled shell
with `cell.volume`. The original observation and the local volume above
can differ from those [shared measurements](../observed-complex.md#measure-a-shared-boundary-or-an-original-side).
The complex preserves the occurrence's original lift. To start at another
image, translate the interface by the same amount as the owner. The planar
version uses `edges`, `length` and cell `area`.

```python
from pyvoro2 import planar

rectangle = planar.RectangularCell(((0., 4.), (0., 2.)), periodic=(True, True))
p = planar.compute([[.5, 1.], [7.5, 1.]], domain=rectangle,
                   ids=[37, 91], complex="established")
edge, = (e for e in p.cells[0].edges
         if e.neighbor_id == 91 and e.anchor_shift == (-1, 0))
assert p.cells[0].area == 4. and edge.length == 2.
graph = p.complex
graph.raise_for_status()
start = graph.cells[0].translated((1, 0))
cut = graph.boundary_for(edge).translated(start.shift)
assert start.across(cut) == graph.cells[1]
assert start.observation(cut).key == edge.occurrence
assert start.observation(cut).length == edge.length
assert start.area == start.local_area == 4. and cut.length == 2.
assert start.outward_normal(cut) == (-1., 0.)
```

At a physical wall, `across` returns `None`. A self-neighbor may have the
same ID and a different lift. A boundary from a different operation, an
incorrectly translated boundary and an empty owner cannot be used for a walk.
Check structural status first. A failed coordinate audit still allows
[incidence traversal](../observed-complex.md).

## Migrate a structured call

| Earlier code or intent | Current API |
| --- | --- |
| `include_empty=True` | Omit the option. Every input has a slot, including hidden power sites. |
| Omit hidden cells | Iterate over `c for c in r.cells if not c.is_empty`. |
| `return_vertices=True`, `return_adjacency=True`, `return_faces=True` or `return_edges=True` | Omit the flags for full geometry. |
| All geometry flags false | Use `return_geometry=False`. Anchors, shifts, measures and empty state remain available. |
| Some geometry flags false | Select fields from a full local cell, or pass the individual flags with `output="cells"`. |
| `cell["id"]`, `cell.get("empty", False)` | Use `cell.site_id`, `cell.is_empty`. A computed cell can have zero measure. |
| `face["vertices"]` | Use `face.vertex_indices` for indices and `face.vertices` for positions. |
| Look up a captured occurrence | Use `face.contact` or `table[face.occurrence]`. |
| Mutable `result.cells` or direct result construction | Obtain the result from `compute`. Use `result.to_cells()` for editable records of that operation. |

Explicit raw flags on a structured call, even values equal to their defaults,
raise before native work. The same applies to `return_geometry` on a raw call.
Raw `output="cells"` preserves native output order and the low-level flag
defaults. With `return_diagnostics=True` it returns a pair. A structured call
always returns one result with computed diagnostics attached.

```python
records = r.to_cells()
pv.annotate_face_properties(records, box, contacts=r.contacts)
assert "normal" in records[0]["faces"][0]
assert "normal" not in r.to_cells()[0]["faces"][0]

reduced = pv.compute(r.sites, domain=box, ids=r.ids, return_geometry=False)
assert not reduced.has_boundaries
assert reduced.cells[1].anchor == other.anchor
raw = pv.compute(r.sites, domain=box, ids=r.ids, output="cells",
                 return_adjacency=False, include_empty=True)
assert "adjacency" not in raw[0]
```

Every export has fresh nested lists and dictionaries in input order. Captured
exports retain immutable occurrence references. Pass a table from the same
operation when annotating, marking diagnostics or normalizing in place.
Reordering faces with their references intact preserves the join. Consumers
reject changed coordinates when they use them and reject foreign evidence.
See the [result reference](../../reference/result.md) for availability and
copy semantics.
