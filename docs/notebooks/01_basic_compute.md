<!-- This file is generated from the matching notebook. -->
<!-- Regenerate with: python tools/export_notebooks.py -->
[Open the original notebook on GitHub](https://github.com/DeloneCommons/pyvoro2/blob/main/notebooks/01_basic_compute.ipynb)
# Basic tessellations in pyvoro2

This notebook is a compact tour of the most common `pyvoro2.compute(...)` workflows.
It is written as a narrative: each section introduces the geometric idea first, and then shows
the minimal code needed to reproduce it.

We cover:
- Voronoi cells in a non-periodic **bounding box** (`Box`)
- Voronoi cells in a **triclinic periodic unit cell** (`PeriodicCell`)
- Power/Laguerre tessellation (`mode='power'`) and its weight/radius metadata
- What geometry is returned (`vertices`, `faces`, `adjacency`)
- Periodic face shifts (`ContactBoundary.anchor_shift`) and basic diagnostics
- Global enumeration utilities (`normalize_topology`) and per-face descriptors

> Tip: If you are new to Voronoi terminology, the short conceptual background is in
> the docs section [Concepts](../guide/concepts.md).

`compute(...)` returns a `TessellationResult`. Look up a read-only local cell by
input position or by external ID, including hidden sites. Use `result.to_cells()`
for a separate editable copy of this computation.
```python
import numpy as np
from pprint import pprint

import pyvoro2 as pv
from pyvoro2 import Box, OrthorhombicCell, PeriodicCell, compute
```
## Voronoi tessellation in a bounding box (Box)

In a non-periodic domain, the Voronoi cell of a site is the region of space that is closer
to that site than to any other site. In practice, we also need a finite *domain* to cut
the unbounded cells — here we use a rectangular `Box`.
```python
pts = np.array(
    [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 2.0],
    ],
    dtype=float,
)

box = Box(bounds=((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)))

result = compute(
    pts,
    domain=box,
    mode='standard',
)

print(f'Total number of cells: {len(result.cells)}\n')
first = result.cells[0]
print(first.site_id, first.volume, first.centroid)
```
**Output**

```text
Total number of cells: 4

0 216.0 (-2.0, -2.0, -2.0)
```
## Periodic tessellation in a triclinic unit cell (PeriodicCell)

For crystals and other periodic systems, the natural domain is a unit cell with periodic boundary
conditions. `PeriodicCell` supports fully triclinic (skew) cells by representing the cell with
three lattice vectors.

A useful sanity check: in a fully periodic Voronoi tessellation, the sum of all cell volumes
should equal the unit cell volume (up to numerical tolerance).
```python
cell = PeriodicCell(
    vectors=(
        (10.0, 0.0, 0.0),
        (2.0, 9.5, 0.0),
        (1.0, 0.5, 9.0),
    )
)

pts_pbc = np.array(
    [
        [1.0, 1.0, 1.0],
        [5.0, 5.0, 5.0],
        [8.0, 2.0, 7.0],
        [3.0, 9.0, 4.0],
    ],
    dtype=float,
)

periodic_result = compute(
    pts_pbc,
    domain=cell,
    mode='standard',
    return_geometry=False,
)

# In periodic mode, all Voronoi volumes should sum to the unit cell volume.
cell_volume = abs(np.linalg.det(np.array(cell.vectors, dtype=float)))
sum_vol = float(periodic_result.cell_measures.sum())
cell_volume, sum_vol
```
**Output**

```text
(np.float64(855.0000000000013), 855.0)
```
## Power/Laguerre tessellation (mode="power")

A power (Laguerre) tessellation generalizes Voronoi cells by assigning each site a mathematical
weight. pyvoro2 accepts these through `weights=` and converts them to non-negative backend radii
without changing the diagram. The result records `input_weights`, the exact `backend_radii`, and
the common `representation_shift`; direct `radii=` input remains available when needed.

Intuitively: increasing a site's radius tends to expand its cell at the expense of neighbors.
Unlike standard Voronoi cells, **empty cells are possible** in power mode.
```python
# Re-define the periodic cell and points (self-contained example)
cell = PeriodicCell(
    vectors=(
        (10.0, 0.0, 0.0),
        (2.0, 9.5, 0.0),
        (1.0, 0.5, 9.0),
    )
)

pts_pbc = np.array(
    [
        [1.0, 1.0, 1.0],
        [5.0, 5.0, 5.0],
        [8.0, 2.0, 7.0],
        [3.0, 9.0, 4.0],
    ],
    dtype=float,
)

weights = np.array([0.0, 0.0, 4.0, 0.0], dtype=float)

standard_result = compute(
    pts_pbc,
    domain=cell,
    mode='standard',
    return_geometry=False,
)

power_result = compute(
    pts_pbc,
    domain=cell,
    mode='power',
    weights=weights,
    return_geometry=False,
)

# Measures and power metadata stay aligned with the original input order.
vols_std = standard_result.cell_measures.tolist()
vols_pow = power_result.cell_measures.tolist()
assert np.array_equal(power_result.input_weights, weights)

vols_std, vols_pow
```
**Output**

```text
([204.52350840152917,
  243.35630134069405,
  231.409081979397,
  175.71110827837984],
 [177.66314170369014,
  213.6503389726455,
  307.3025551674562,
  156.38396415620826])
```
## Inspecting vertices, faces and adjacency

Each cell has its own vertex pool. A face's `vertex_indices` address that pool in
the original directed order. The area, centroid and outward unit normal come
from offsets measured at the stored generator, so no search is needed. A label
alone cannot tell us which periodic neighbor was observed.

The earlier volume examples used `return_geometry=False` to skip this data.
The default includes all three collections. Request `output="cells"` for
individual raw output flags such as `return_adjacency=False`.
```python
# Re-define the 3D box system (self-contained example)
pts = np.array(
    [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 2.0],
    ],
    dtype=float,
)

box = Box(bounds=((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)))

geometry_result = compute(
    pts,
    domain=box,
    mode='standard',
)

assert geometry_result.has_boundaries
owner = geometry_result.cells.by_id(0)
face = owner.faces[0]
assert face.vertices == tuple(owner.vertices[i] for i in face.vertex_indices)
assert face.neighbor_status == 'not_requested'
pprint((face.vertices, face.area, face.normal, owner.adjacency[0]))
```
**Output**

```text
(((1.0, -5.0, -5.0), (1.0, -5.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, -5.0)),
 36.0,
 (1.0, 0.0, 0.0),
 (1, 4, 2))
```
## Empty cells in power mode

A dominated generator can have no cell. Its row still appears in the structured
result, with its stored anchor and zero volume. Test `is_empty` to distinguish it
from a computed cell with zero measure. The raw route uses `include_empty=True`
when empty dictionaries are needed.
```python
cell_u = PeriodicCell(vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
pts_u = np.array([[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]], dtype=float)
radii_u = np.array([1.0, 2.0], dtype=float)

hidden_result = compute(pts_u, domain=cell_u, mode='power', radii=radii_u)

[(c.site_id, c.is_empty, c.volume) for c in hidden_result.cells]
```
**Output**

```text
[(0, True, 0.0), (1, False, 0.9999999999999997)]
```
## Crossing a periodic face

Two sites can meet at more than one interface. Here we request diagnostics
and select the face one period to the left of the neighbor's anchor.
`boundary_for` carries that exact observation into the complex. The return
walk crosses the same face in reverse.

Measure the shared ring on the complex and the original side on the local
cell. Here their areas agree. Each incident cell gives the same face an
opposite outward normal. Reading either area leaves the contact table's
optional measures unrequested.
```python
cell_u = PeriodicCell(vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
pts_u = np.array([[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]], dtype=float)

diagnosed_result = compute(pts_u, domain=cell_u, contacts='reciprocal',
                           tessellation_check='diagnose')
diagnostics = diagnosed_result.require_tessellation_diagnostics()
owner = diagnosed_result.cells[0]
face01, = (f for f in owner.faces
           if f.neighbor_id == 1 and f.anchor_shift == (-1, 0, 0))
graph = diagnosed_result.derive_complex()
graph.raise_for_status()
boundary = graph.boundary_for(face01)
image = graph.cells[0]
neighbor = image.across(boundary)
assert neighbor == graph.cells[1].translated((-1, 0, 0))
assert neighbor.across(boundary) == image
n = image.outward_normal(boundary)
assert n is not None and neighbor.outward_normal(boundary) == tuple(-x for x in n)
side = image.observation(boundary)
assert side.area == face01.area and np.isclose(boundary.area, side.area)
assert diagnosed_result.contacts[side.key].measure is None
assert image.local_volume == owner.volume
(diagnostics.ok, diagnostics.volume_ratio), (side.key, neighbor.anchor), (boundary.area, n)
```
**Output**

```text
((True, 1.0),
 ((0, 2), (-0.09999999999999998, 0.5, 0.5)),
 (1.0, (-1.0, 0.0, 0.0)))
```
## Normalization: global vertices / edges / faces

Each local cell in `result.cells` has its own local vertex indexing. For graph and topology work,
it is often helpful to build a **global** pool of vertices/edges/faces with stable IDs that are
consistent across cells.

`normalize_topology(...)` gives us editable records with global indices such as
`vertex_global_id` and `face_global_id`. To edit existing records, export them with
`to_cells()` first and pass the associated contact table.


Merging requires matching normalized vertex IDs and relative lattice shifts. Reciprocal contacts can
remain separate normalized faces when those representations differ; this is not G1b global-complex
certification. Normalization refuses coordinate reconstructions beyond its requested tolerance.

Ordinary strict validation accepts separate coherent boundaries and checks their local mappings.
Shared vertex sets and cross-face image transport are optional requirements: select
`check_face_vertex_sets=True` and `check_vertex_face_shift=True` to request them. An unavailable
shared representation can then fail strict validation without invalidating the local geometry.
Unchecked diagnostic counts/statuses are `None`; strict mode raises for errors in the selected
checks and does not enable extra checks or certify a global periodic complex.
```python
from pyvoro2 import normalize_topology, validate_normalized_topology

cell_n = PeriodicCell(vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
pts_n = np.array([[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]], dtype=float)

topology_result = compute(pts_n, domain=cell_n, contacts='reciprocal')
nt = normalize_topology(topology_result, domain=cell_n)
normalization_diagnostics = validate_normalized_topology(nt, cell_n, level='strict')
assert normalization_diagnostics.ok
assert normalization_diagnostics.ok_face_vertex_sets is None

face, = (f for f in topology_result.cells[0].faces
         if f.neighbor_id == 1 and f.anchor_shift == (-1, 0, 0))
record = nt.cells[0]
idx = next(i for i, f in enumerate(record['faces'])
           if f['occurrence'] == face.occurrence)
fid = int(record['face_global_id'][idx])
print('Global counts', len(nt.global_vertices), len(nt.global_edges), len(nt.global_faces))
pprint(nt.global_faces[fid])
```
**Output**

```text
Global counts 16 24 12
{'cell_shifts': ((0, 0, 0), (-1, 0, 0)),
 'cells': (0, 1),
 'vertex_shifts': [(0, 0, 0), (0, 1, 0), (0, 1, -1), (0, 0, -1)],
 'vertices': [1, 5, 4, 6]}
```
## Additional face properties on an editable export

Use `face.normal` and `face.centroid` directly for local geometry. For the
intersection with the site-to-site line, annotate an editable copy and provide
the same operation's table. The original cell and its faces stay read-only.
```python
from pyvoro2 import annotate_face_properties

cell_f = PeriodicCell(vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
pts_f = np.array([[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]], dtype=float)

face_result = compute(pts_f, domain=cell_f, contacts='reciprocal',
                      boundary_measures=True, return_diagnostics=True)
face = next(f for f in face_result.cells[0].faces
            if f.neighbor_id == 1 and f.anchor_shift == (-1, 0, 0))
face_cells = face_result.to_cells()
annotate_face_properties(face_cells, domain=cell_f, contacts=face_result.contacts,
                         diagnostics=face_result.require_tessellation_diagnostics())
f = next(f for f in face_cells[0]['faces'] if f['occurrence'] == face.occurrence)
{
    'centroid': face.centroid,
    'normal': face.normal,
    'intersection': f.get('intersection'),
    'intersection_inside': f.get('intersection_inside'),
    'intersection_centroid_dist': f.get('intersection_centroid_dist'),
    'intersection_edge_min_dist': f.get('intersection_edge_min_dist'),
}
```
**Output**

```text
{'centroid': (-1.3877787807814457e-16, 0.5, 0.5),
 'normal': (-1.0, 0.0, 0.0),
 'intersection': [-1.3877787807814457e-16, 0.5, 0.5],
 'intersection_inside': True,
 'intersection_centroid_dist': 0.0,
 'intersection_edge_min_dist': 0.5}
```
