<!-- This file is generated from the matching notebook. -->
<!-- Regenerate with: python tools/export_notebooks.py -->
[Open the original notebook on GitHub](https://github.com/DeloneCommons/pyvoro2/blob/main/notebooks/02_periodic_graph.ipynb)
# Periodic tessellation and observed neighbor graphs

An observed periodic contact needs a neighbor ID and an image coefficient.
Retain the evidence, then derive an immutable table. Faces saved before
the request see the new selection. The table covers the same observations
as an eager `contacts='reciprocal', boundary_measures=True` call. It preserves directed occurrences, partial identities and independent
reciprocal correspondence. This notebook checks observed coverage explicitly,
then extracts graph keys without inventing zero shifts or discarding self-images.
```python
import numpy as np
import pyvoro2 as pv

rng = np.random.default_rng(0)

# Random points in Cartesian coordinates (not necessarily wrapped)
points = rng.random((30, 3))

cell = pv.PeriodicCell(
    vectors=((10.0, 0.0, 0.0), (2.0, 9.0, 0.0), (1.0, 0.5, 8.0)),
    origin=(0.0, 0.0, 0.0),
)

result = pv.compute(points, domain=cell, contacts='retain')
faces = result.cells[0].faces
assert all(face.neighbor_status == 'not_requested' for face in faces)
contacts = result.derive_contacts('reciprocal', measures=True)

# The structured result records which optional geometry was requested.
assert result.dimension == 3 and result.mode == 'standard'
assert result.has_boundaries and result.has_periodic_shifts
len(result.cells)
```
**Output**

```text
30
```
## Inspecting directed evidence

Anchor coefficients refer to stored native generators. Effective coefficients
transport these labels into the operation's source-indexed numerical image
family in the original basis. They do not certify source/native Cartesian
equality. A one-sided identity can be valid without a reciprocal polygon.
```python
face = next(f for f in faces if f.neighbor_status == 'neighbor')
row = face.contact
assert row is contacts[face.occurrence]
(row.occurrence, row.adjacent_cell, row.anchor_shift,
 row.effective_shift, row.reciprocal, row.issues)
```
**Output**

```text
((0, 0), 8, (0, 0, -1), (0, 0, -1), (8, 6), ())
```
## Extracting the observed neighbor graph

Require complete effective identity accounting before treating missing keys as
not observed. Reciprocity is a separate optional requirement. No missing key
certifies mathematical absence in the original source diagram.
```python
contacts.require_complete(reference='effective', reciprocal=False)
directed = [(r.occurrence[0], r.adjacent_cell, r.effective_shift)
            for r in contacts if r.wall is None]
print('n_directed:', len(directed))
print('sample:', directed[:5])
```
**Output**

```text
n_directed: 436
sample: [(0, 8, (0, 0, -1)), (0, 20, (0, 0, 0)), (0, 6, (0, 0, 0)), (0, 19, (0, 0, 0)), (0, 10, (0, 0, 0))]
```
```python
# Lexicographic reversal canonicalization preserves nonzero self-images.
# Only identities are deduplicated; geometry and measures remain directed rows.
undirected = contacts.keys(reference='effective')
verified = contacts.keys(reference='effective', reciprocal=True)
print('n_undirected:', len(undirected))
print('n_verified:', len(verified))
print('sample:', undirected[:5])
```
**Output**

```text
n_undirected: 218
n_verified: 218
sample: ((0, 3, (0, 0, 0)), (0, 6, (0, 0, 0)), (0, 8, (0, 0, -1)), (0, 10, (0, 0, 0)), (0, 14, (0, 0, 0)))
```
## Building an adjacency list

Many downstream workflows prefer an adjacency list:

- `adj[i] = [(j, shift), ...]`

Here we build it from the directed edges.
```python
from collections import defaultdict

adj = defaultdict(list)
for (i, j, s) in directed:
    adj[i].append((j, s))

# Show the neighbors of site 0
adj[0][:10]
```
**Output**

```text
[(8, (0, 0, -1)),
 (20, (0, 0, 0)),
 (6, (0, 0, 0)),
 (19, (0, 0, 0)),
 (10, (0, 0, 0)),
 (14, (0, 0, 0)),
 (3, (0, 0, 0))]
```
## Limits and partial evidence

- `result.ids` preserves input ID order; raw list positions are not IDs.
- Inactive-axis coefficients are zero. Nonzero self-images are retained.
- Inspect `contacts.incomplete(reference='effective')` when coverage fails.
- Invalid or exactly degenerate rows block strict coverage independently of
  attributable positive rows. Native-empty sites with no boundaries do not.
- Measures are directed segment lengths or vector-area magnitudes; graph
  deduplication does not combine them.
- Complete observed accounting cannot recover a facet omitted by the native
  producer. Global incidence assembly and typed ghost attribution are separate.
