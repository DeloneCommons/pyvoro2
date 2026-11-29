<!-- This file is generated from the matching notebook. -->
<!-- Regenerate with: python tools/export_notebooks.py -->
[Open the original notebook on GitHub](https://github.com/DeloneCommons/pyvoro2/blob/main/notebooks/03_locate_and_ghost.ipynb)
# Point queries: locate(...) and ghost_cells(...)

A full tessellation (`compute`) gives you all cells at once. In many workflows you only need
**local queries**:

- **Owner lookup**: *which site owns this point?* → `locate(...)`
- **Probe/ghost cell**: *what cell would a query point have if it were inserted?* → `ghost_cells(...)`

Both operations are **stateless** in pyvoro2 and return plain Python/NumPy outputs.
`locate` constructs and loads one container for the query batch. `ghost_cells`
constructs and loads a fresh container for each probe, so queries are independent.

This notebook demonstrates both operations in a non-periodic `Box`.
```python
import numpy as np
from pprint import pprint

import pyvoro2 as pv

rng = np.random.default_rng(0)

# Generator sites
points = rng.uniform(-1.0, 1.0, size=(25, 3))

box = pv.Box(((-2, 2), (-2, 2), (-2, 2)))
```
## 1) Owner lookup with locate(...)

`locate(points, queries, domain=...)` returns, for each query point, whether it was located and
which generator site owns it.

- For a non-periodic `Box`, admitted outside queries are reported as `found=False`.
  Extreme query coordinates can instead raise `ValueError` during native admission.
```python
queries = np.array(
    [
        [0.0, 0.0, 0.0],   # inside
        [1.5, 1.5, 1.5],   # inside (near boundary)
        [5.0, 0.0, 0.0],   # outside
    ],
    dtype=float,
)

res = pv.locate(
    points,
    queries,
    domain=box,
    return_owner_position=True,
)

pprint(res)
```
**Output**

```text
{'found': array([ True,  True, False]),
 'owner_id': array([14,  9, -1], dtype=int32),
 'owner_pos': array([[ 0.18860006, -0.32417755, -0.216762  ],
       [ 0.96167068,  0.37108397,  0.30091855],
       [        nan,         nan,         nan]])}
```
## 2) Probe cells with ghost_cells(...)

`ghost_cells(points, queries, domain=...)` computes the Voronoi cell **around each query point**
by temporarily inserting that point alongside the persistent sites in a fresh container.
Each query is evaluated alone; repeated queries or different probe radii do not
compete with one another. Only the probe cell is computed, although container
construction and persistent-site insertion repeat for every query.

This is useful for:
- sampling free volume at probe points,
- inspecting local environments,
- building “what-if” analyses without recomputing the entire tessellation.

A ghost query is temporarily inserted. On every non-periodic axis it must lie in the half-open interval `lo <= x < hi`; an outside query raises before native dispatch. A contained query may still yield an empty cell geometrically; a missing spatial insertion raises an error instead.
```python
ghost_queries = queries[:2]  # both lie inside the non-periodic box
ghost = pv.ghost_cells(
    points,
    ghost_queries,
    domain=box,
    include_empty=True,
    return_vertices=True,
    return_faces=True,
)

# Show a compact summary
summary = [(g['query_index'], bool(g.get('empty', False)), float(g.get('volume', 0.0))) for g in ghost]

try:
    pv.ghost_cells(points, queries[2:], domain=box)
except ValueError as exc:
    outside_error = str(exc)

summary, outside_error
```
**Output**

```text
([(0, False, 0.21887577215282997), (1, False, 3.3710997729938335)],
 'ghost_cells temporary ghost generator index 0 (external ID 0) is outside the native primary domain on axis 0: value=5.0, required interval [-2.0, 2.0)')
```
## Notes

- In a periodic domain, persistent and ghost generators are prepared in a native primary chart. `locate` queries are not snapped or inserted; their native arithmetic is checked separately.
- Fully periodic spatial insertion with possible duplicate partners also requires unchanged native insertion coordinates; uncertain stepping can conservatively refuse even a contained point. See the operation guide for the admission conditions.
- In power mode (`mode='power'`), supply persistent `radii` and the probe's radius (`ghost_radius`); these are radii, not mathematical weights. Spatial and planar legacy ghost boundary labels do not establish complete periodic image or wall identity.
