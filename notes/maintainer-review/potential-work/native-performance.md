# Native query performance and reusable contexts

**Status:** priorities selected for **research triage only**, not implementation or a release: P-03a reusable read-only context **`deferred`** (low priority, likely post-v1.0); P-03b 2D ghost batch **`selected for research`** (medium–high priority, v0.9–v1.0 candidate after profiling); P-03c structured-grid locate **`selected for research`** (low priority, no version). Vendor patches follow the per-defect triage and separate approval in [ADR 0028](../../../docs/development/decisions/0028-upstream-voro-vendor-policy.md); unrelated binding work does not depend on resolving R-O02b/R-O03.

## Existing behavior before proposing optimizations

| Workflow | What is already reused? | Possible cost |
| --- | --- | --- |
| One `locate(points, queries, ...)` call | **One** container and insertion of the permanent sites for the full query batch; Voro++'s block/worklist nearest-site search prunes blocks | Repeating separate public calls repeats Python preparation and container construction |
| One 2D or 3D `ghost_cells(points, queries, ...)` call | No container reuse **between ghost queries**: each query creates a fresh container, reinserts persistent sites, inserts an initialized ghost and computes only that ghost cell | Repeated construction/insertion within one batch; fully periodic spatial insertion also repeats within-block duplicate checks |
| One `compute(...)` call | One loaded container, cells computed independently | Full geometry extraction costs extra memory/time; existing selective `return_*` options address this ([measurements](../documentation-notes/geometry-export.md)) |

Sources: [3D locate](../../../cpp/bindings.cpp#L541-L808), [3D ghost](../../../cpp/bindings.cpp#L811-L1065), [2D locate and ghost](../../../cpp/bindings2d.cpp#L259-L505), [Voro++ worklist search](../../../vendor/voro++/src/v_compute.cc#L76-L226).

F2-A1 ([PR #171](https://github.com/DeloneCommons/pyvoro2/pull/171)) measured conservative locate-admission overhead; F2-A2 ([PR #172](https://github.com/DeloneCommons/pyvoro2/pull/172)) measured the cost of the corrected independent spatial ghost lifecycle. Their acceptance records contain bounded timing samples and limitations. The historical faster shared-container spatial ghost path is not a scientifically correct optimization baseline. Compare against current admitted results, including the shared insertion guard; no timing threshold or optimization is required for acceptance.

**Do not confuse the native spatial block search with the separate sparse safety-bucket scans** in [`native_preconditions.hpp`](../../../cpp/native_preconditions.hpp). Nor does `locate` test preconstructed convex cell membership: it minimizes ordinary/weighted distance to site candidates and prunes spatial blocks.

## Candidate A: reusable read-only native context

A possible class/context could own a prepared Voro++ container and serve repeated `locate`/`ghost`/possibly `compute` calls for **unchanged generators**. Motivation: interactive/adaptive numerical integration, adaptive query grids, geometric optimization experiments, and other workloads whose next queries are not known in advance.

- Benefits should be compared to **existing batched calls**: locate already amortizes construction for known queries; ghost batches amortize validation/preparation but repeat native construction. An isolated timing of a single `locate` query is insufficient.
- Python/native lifetime, ownership of generators and buffers, thread safety, periodic-image caches, and consistency with validation must be specified before any public API proposal.
- Keep the current stateless API available if any context is later introduced.
- **Not** a proposal for a generally mutable container or incremental tessellation: Voro++'s insertion/clear and periodic-image caching do not provide a straightforward safe arbitrary remove/update interface. Reweighting a fixed site set may require rebuilding, erasing the expected benefit.

This is a **deferred post-v1.0 possibility**, not an approved context API or timeline. Compare against existing batching before design.

## Candidate B: 2D ghost batch overhead

**Research priority: medium–high; potential v0.9–v1.0 API-soaking candidate, contingent on profiling.** No native implementation is approved.

Quantify the cost of reconstructing the native container for every ghost query, starting with the selected 2D research question. Since F2-A2 the same repeated setup occurs in 3D; compare spatial workloads when useful, without treating this as approval of another optimization project. This does **not** mean recomputing the N persistent Voronoi cells. Investigate any reusable setup only if profiling warrants it, preserving initialized identity, independent image/radius state and native admission. Do not assume arbitrary removal/update is safe or restore the former spatial temporary-insertion path.

## Candidate C: locate on regular/adaptive query grids

**Research priority: low; no release assigned.** No demonstrated performance gain or implementation decision.

A suggestion worth measuring: axis-ordered scanning, sweep-line style locality, reuse of previous winning site or different spatial indices might help some structured grids. **No superiority has been established**. Voro++ already scans the query's block, uses a precomputed worklist and geometric lower bounds to avoid examining distant blocks. Convexity of the final Voronoi cells does not by itself make a simple x/y/z sort a proven faster point-location algorithm.

Distinguish **few queries** (construction may dominate), **many known queries** (current native batching already helps), **dense regular query grids** (spatial coherence might be exploitable), and **adaptive sequential queries** (a reusable context might help). Test both `standard` and `power`, nonperiodic and periodic layouts, 2D and 3D, and a range of block counts and site distributions.

## Evidence needed before design work

1. Measure Python validation/preparation, native preflight, container creation/`put`, per-query search or clipping, and Python result packaging separately where feasible.
2. Compare total wall time, memory/peak RSS and scaling in site count `N` and query count `M`; keep build/compiler and geometry fixed for fair comparisons.
3. Compare naive exact/small-oracle ownership to Voro++ results (ordinary and power distances, periodic images, ties/boundaries); do not accept benchmark speed at the cost of wrong owners.
4. Benchmark current batched `locate` as a strong baseline, and report the cost of many separate calls explicitly.
5. Only then decide whether an internal optimization, a read-only context, a 2D ghost enhancement, or just better usage examples are warranted.

A separate [geometry-output preset idea](geometry-output-presets.md) addresses API ergonomics, not native point-location search.

**No new algorithmic win, optimization implementation or milestone is claimed by this note.** Any actual native changes require separately approved work. Apply ADR 0028's per-defect policy to vendor changes; no blanket upstream prerequisite applies to unrelated binding work.
