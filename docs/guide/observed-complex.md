# Follow images through an observed complex

A periodic cell can meet another copy of itself. To follow a path or combine
several cells, keep both the element ID and the lattice image at every step.
The optional **observed complex** joins original local boundaries using
[established reciprocal contacts](periodic-contacts.md). It works in 2D and
3D, in finite and periodic domains, for standard and power diagrams. This
development API is provisional and awaits independent acceptance.

## Choose when to assemble

```python
import numpy as np
import pyvoro2 as pv
from pyvoro2 import planar

cube = pv.OrthorhombicCell(((0., 1.),)*3, periodic=(True,)*3)
r = pv.compute([[.5, .5, .5]], domain=cube, ids=[37], complex="established")
g = r.complex
g.raise_for_status()
assert g is r.derive_complex()
assert (len(g.vertices), len(g.edges), len(g.faces), len(g.cells)) == (1, 3, 3, 1)
assert r.contacts.products == {"identity", "reciprocal"}
```

For deferred work, request `contacts="retain"` and call
`result.derive_complex()` later. Any structured result with
`has_contact_evidence` also supports that call. Reading `result.complex`
does no work. It stays `None` until a request finishes. Explicit assembly
requires structured output. It works even with raw geometry disabled or
later edited. A plain result without capture requires a fresh compute.

A request first publishes reciprocal contacts. It then publishes either the
complete incidence structure or a **refusal**. Inspect `g.ok` before using
structure, or call `g.raise_for_status()` to raise `pv.ComplexError` on
refusal. The exception carries the same `issues`. For example, an oversized
absolute tolerance can leave one mate but several plausible corner matches.

```python
box = pv.Box(((0., 1.),)*3)
points = [[.25, .5, .5], [.75, .5, .5]]
bad = pv.compute(points, domain=box, contact_tol=2., complex="established")
assert bad.complex.status == "refused"
assert any(issue.code == "ambiguous_slots" for issue in bad.complex.issues)
assert bad.contacts.is_complete(reference="anchor", reciprocal=True)
assert bad.cell_measures.tolist() == [.5, .5]
```

Refusal keeps local measures and contacts available. Inspect original
`issue.keys`, `issue.roles` and `issue.witness` to locate the obstruction.
Deriving again returns the same attempt, including a refusal. A tolerance
change requires a new computation. Normalization remains independent, and
`result.global_vertices` and `result.global_edges` still refer to planar
normalization alone.

## Find a cell by input row or external ID

After assembly, row `i` refers to the same site in `result.sites`, `result.ids`,
`result.cell_measures`, `result.empty_mask` and `result.complex.cells`. A hidden
power generator keeps its slot and anchor. Its slot has no boundary or
centroid. Use the mask to count regions or select generators of a
top-dimensional chain. Only computed sites supply local charts.

```python
power = pv.compute([[x, .5, .5] for x in (.25, .5, .75)], domain=box,
                   mode="power", radii=[.5, 0., .5], ids=[91, 37, 4],
                   contacts="retain")
grid = power.derive_complex()
grid.raise_for_status()
assert grid.site_ids == (91, 37, 4)
assert [c.site_id for c in grid.cells] == [91, 37, 4]
assert grid.cells[1].is_empty and grid.cells.by_id(37) == grid.cells[1]
assert grid.cells[-1].id == grid.cells.by_id(4).site_index == 2
assert grid.empty_mask.tolist() == [False, True, False]
assert grid.boundary_arrays(3).offsets.tolist() == [0, 6, 6, 12]
assert np.count_nonzero(~grid.empty_mask) == 2
active = [grid.cells[i] for i in np.flatnonzero(~grid.empty_mask)]
by_label = sorted(active, key=lambda c: c.site_id)
assert [c.site_id for c in by_label] == [4, 91]
```

**Migrating from the earlier provisional API.** Replace `g.cell_for_site(k)`
with `g.cells.by_id(k)` and test `c.is_empty` in place of testing for `None`.
Use `g.site_ids` for all labels. To recover the former `g.cell_site_ids` array,
use `np.asarray([c.site_id for c in by_label], dtype=np.int64)` as above.
Reindex stored top rows and reverse parent IDs by owner. With labels
`[1, 0]`, `g.cells[0]` selects the first input and `g.cells.by_id(0)` the second.

Use `result.cells[i]` and `grid.cells[i]` for the same input row.
Only `output="cells"` can omit hidden sites or follow native block order.
Use `result.to_cells()` for detached editable records in input order.

## Cross a local boundary

```python
local = r.cells.by_id(37).faces[0]
wall_or_face = g.boundary_for(local)
owner_image = g.cells[0]
across = owner_image.across(wall_or_face)
assert across.site_id == 37 and across.shift == local.anchor_shift
assert across.across(wall_or_face) == owner_image
assert owner_image.observation(wall_or_face).key == local.occurrence
```

This single-site torus meets a translated copy of itself. On a physical
wall `across` returns `None`. Use the original local object to check
provenance, or the existing tuple-key lookup for a known occurrence.
For a [translated starting image](forward/local-cells.md), translate the
boundary by the owner's shift before crossing it.

## Measure a shared boundary or an original side

The face keeps one orientation when you cross it. Ask the incident cell
image for the outward direction. Here both images have the same cell ID.

```python
f = wall_or_face
c = owner_image
assert len(g.faces) == 3 and len(c.faces) == 6
assert c.volume == c.local_volume == r.cells[0].volume == 1.
assert c.centroid == c.local_centroid == (.5, .5, .5)
assert f.area == 1. and f.centroid is not None
assert f.area_vector == f.normal  # unit area here
n = c.outward_normal(f)
assert n is not None and across.outward_normal(f) == tuple(-x for x in n)
o = c.observation(f)
assert o.area == o.measure == local.area == 1.
assert r.contacts[o.key].measure is None
```

Use `f.area` once per shared interface and `c.volume` for the shell of
shared faces. The complex measures its aligned mean vertices before export
rounding. A warped face has a vector area and a centroid in its projection
plane. For the cell moments each face fans from its vertex mean, so both
owners use the same triangles with opposite signs.

Use `c.local_volume` for the native scalar in `r.cell_measures` and
`c.local_centroid` for the original signed moment in this image. Read
`o.area`, `o.normal` and `o.centroid` to inspect the original directed side.
These happen to agree with the shared measurements in the cube. They can
differ even on a successful complex. The contact table only publishes
measures on request.

### Migrate earlier development code

| Retired expression | Current measurement |
| --- | --- |
| `edge.midpoint` | `edge.centroid` in either dimension, still the midpoint. |
| `c.native_measure` | `c.local_area` in 2D or `c.local_volume` in 3D. |
| `c.observed_centroid` | `c.local_centroid` for the original boundary. Use `c.centroid` for the shared one. |
| `f.observed_area`, `f.observed_normal`, `f.observed_centroid` | The averages of original sides have been removed. Use `f.area`, `f.normal`, `f.centroid` for the shared ring or inspect each side in `f.observations`. |

## Relabel sites without reorienting the geometry

The shared face below points out of the first input cell towards negative X.
Exchanging the labels leaves that choice and the physical worst observation
unchanged. All errors are zero, so the tie rule determines the witness.

```python
for labels in ([0, 1], [1, 0]):
    split = pv.compute([[.75, .5, .5], [.25, .5, .5]], domain=box,
                       blocks=(2, 1, 1), ids=labels,
                       complex="established").complex
    split.raise_for_status()
    shared = next(f for f in split.faces if f.wall is None)
    assert shared.representative.cell == split.cells[0]
    assert shared.normal == (-1., 0., 0.)
    witness = split.metric.reported.worst
    assert witness.vertex_id == 0 and witness.key == (labels[0], 0)
    assert split.cells.by_id(witness.key[0]).site_index == 0
```

For fixed input rows, equivalent native observations and the same admitted
matches, changing external IDs preserves the ordered geometry, attachments
and metric summaries after mapping the labels. Contact keys, observation
lookups and witnesses still use external IDs. Contact pairs keep their
external-ID canonical order. This guarantee does not extend to permuting
input rows, changing native slots or reproducing diagnostic wording.

**Migrating stored geometry.** Earlier builds chose the smallest external
ID first. Rebuild lower IDs, signs and shifts from the original occurrence
keys for the same capture. A different representative can move the zero lift
or reverse an orientation. To compare a face from the same owner image, apply
the attachment sign to its normal and reverse the walk for a negative use.
Allow the polygon to start at a different corner. The original owner-local
geometry and directed measures retain their meaning.

The reported audit includes the zero lift. Moving that lift can change
binary64 rounding near a large origin and turn a pass into a failure or
vice versa. Recheck `g.metric` after migrating. The exact mean still gives
each occurrence one vote. The audit checks the zero lift and each
occurrence's original owner lift against that owner's tolerance.

## Walk through a periodic seam

```python
square = planar.RectangularCell(((0., 1.),)*2, periodic=(True, True))
later = planar.compute([[.5, .5]], domain=square, contacts="retain",
                       return_geometry=False)
s = later.derive_complex()
s.raise_for_status()
edge = s.edges[0]
start, junction = edge.vertices
assert junction.id == start.id and junction != start
assert len(junction.edges) == 4
step = next(e for e in junction.edges if e.id == edge.id and e.vertices[0] == junction)
finish = step.vertices[1]
winding = tuple(b-a for a, b in zip(start.shift, finish.shift))
assert sum(map(abs, winding)) == 2
tile = s.cells[0]
cut = tile.edges[0]
other = tile.across(cut)
assert other.id == tile.id and other.shift != tile.shift
assert other.across(cut) == tile
assert tile.area == tile.local_area == 1.
assert tile.centroid == tile.local_centroid == (.5, .5)
assert cut.length == tile.observation(cut).length == 1.
assert cut.centroid is not None and cut.normal is not None
n = tile.outward_normal(cut)
assert n is not None and other.outward_normal(cut) == tuple(-x for x in n)
assert later.contacts[tile.observation(cut).key].measure is None
```

The complex keeps the captured geometry even though `return_geometry=False`
limits local views on `later.cells`. Each shared edge has its own right
normal. Its sign for a cell depends on the way that cell uses the edge.

The square has one vertex orbit. Its images distinguish the start, junction
and finish. `translated(delta)` adds integer coefficients without wrapping.
In the reporting frame a shift moves a point by
`(shift @ native_lattice) @ reporting_matrix`. Shifts are relative to the stored
native anchors. Keep them separate from effective contact shifts.

## Combine two lifted cubes

Each entry of `boundary` is one oriented use. Reverse uses in `coboundary`
identify the parent and the original ordinal. For a common face the two signs
oppose each other. Accumulate by full image so that only a shared face cancels.

```python
from collections import Counter

cell = g.cells.by_id(37)
coefficients = Counter()
for image in (cell, cell.translated((1, 0, 0))):
    for use in image.boundary:
        coefficients[use.child] += use.sign
exterior = [(f, n) for f, n in coefficients.items() if n]
assert len(exterior) == 10 and all(abs(n) == 1 for f, n in exterior)
for face, n in exterior:
    outward = face.vertices if n > 0 else face.vertices[::-1]
    assert len(outward) == 4
```

In general retain nonunit coefficients. Cavity walls also contribute.
The planar analogue gives oriented edge images. To export segments, use both
endpoint shifts in the rank-one boundary arrays.

```python
uses = g.boundary_arrays(1)
edge_xyz = g.positions(uses.child_ids.reshape(-1, 2),
                       uses.shifts.reshape(-1, 2, g.dimension))
finite = np.isfinite(edge_xyz).all(axis=(1, 2))
assert np.array_equal(edge_xyz[0], g.edges[0].endpoints)
```

## Compare agreed positions and original observations

The graph places each vertex at the equal-weight mean of its aligned original
slots. Inspect `g.metric.native` for displacement before reporting and
`g.metric.reported` for the actual rounded positions against the unrounded
observations. The checks use each owner's own tolerance. A failed check
leaves incidence available. Use `v.metric` and `v.observations` to trace
disagreement. Check availability even when translating a successful graph
to a distant image. The fixed checks cover the zero and original owner lifts.

```python
pair = pv.compute(points, domain=box, ids=[91, 4], complex="established")
graph = pair.complex
face = next(f for f in graph.faces if f.wall is None)
for side in face.observations:
    row = pair.contacts[side.key]
    assert graph.boundary_for(row.occurrence).translated(side.cell.shift) == face
    assert row.measure is None and side.area == side.measure == 1.
    assert side.centroid == (.5, .5, .5)
assert face.centroid == (.5, .5, .5)
assert graph.cells.by_id(91).local_volume == .5
```

Original directed measures, centroids and normals remain independent of
averaging graph coordinates. These properties use the captured local geometry
on demand and leave the contact products unchanged. Even exact agreement can
miss a positive source facet. Successful assembly alone gives no guarantee of
an embedded mesh, conservation or source completeness.

See the [API reference](../reference/complex.md) for precise indexing, array
types, metric and property definitions, and the [production contract](../development/g1b-observed-complex.md)
for mathematical checks and additional executable examples.
