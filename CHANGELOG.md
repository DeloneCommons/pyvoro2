# Changelog

All notable changes to this project are documented in this file.

The format is based on *Keep a Changelog*, and this project follows *Semantic Versioning*.

## [Unreleased]

### Added

- Squared-loss separator fits now accept row-wise `lower`, `upper` and
  `strength` and a keyword-only `space` on `ExponentialBoundaryPenalty`
  and `ReciprocalBoundaryPenalty` (#253). Bind row vectors to the full
  observations. Use zero strength to skip a row. The default unit is the
  source measurement. See how to [give each periodic image a different
  penalty](docs/guide/inverse/separator-fitting.md#give-each-image-a-different-boundary-penalty).

- Per-site L2 strengths for squared-loss separator models (#242). Use
  `L2Regularization(strength=[0., .1, 10.], reference=[1.44, 2.25, 3.24])`
  to leave one site free and weight two reference power weights differently.
  Both vectors follow point order through fixed fits, active selections,
  refits and trials. Only observation vectors require explicit `bind(obs)`.
  See the [worked example](docs/guide/inverse/separator-fitting.md#fit-two-images-of-one-pair).

- Separator observations and term spaces accept `"f"` and `"p"` as
  shorthand for `"fraction"` and `"position"` (#224). `FitModel.bind(obs)`
  checks units and row parameters against the ordered observations.
  Fixed and active fits now support a squared loss in one unit, row-wise
  hard units and applicability, and ordered soft intervals with row-wise
  parameters. Equal hard endpoints specify an equality. Inspect
  `problem.loss_target`, `fit.objective.hard_by_space` and
  `fit.objective.hard_worst_row` alongside source-space diagnostics.
  See the [two-image example](docs/guide/inverse/separator-fitting.md#fit-two-images-of-one-pair).

- Typed local cells, original directed faces and planar edges, stored generator
  anchors and preparation shifts (#198). Measure local geometry without
  contact capture. Join an observed side with `g.boundary_for(side)` and
  use `cell.observation(interface)` or `cell.across(interface)` in its
  incident image.

- Provisional 2D and 3D observed complexes (#190). Request
  `complex="established"` on structured compute or call `derive_complex()`
  with retained evidence. Inspect reciprocal contacts, oriented image
  attachments, original observations, coordinate agreement and NumPy exports.
  Structural refusal preserves contact evidence. Coordinate disagreement
  preserves incidence. Independent acceptance remains pending.

- Unified observed-boundary attribution in 2D/3D standard and power compute:
  `return_contacts`, `contact_tol`, immutable occurrence rows, anchor/effective
  identities, reciprocal correspondence, directed measures and explicit coverage.
  Exact reciprocal-first and complete one-sided search retain partial evidence.
  Independently accepted and integrated through PRs #174/#175 (ADR 0035).

- Provisional 3D `PeriodicCell.cart_to_fractional`, `fractional_to_cart`,
  `wrap_fractional` and `wrap_cart`: exact decisions on validated binary64
  operands, nearest-even owned coordinate views, and optional checked int64
  user-basis shifts. Unreturned shifts are not int64-limited (A1, #155).

### Changed

- Development v5 stores each boundary endpoint and strength as a number
  or a row array according to its input form (#253). Existing scalar
  snapshots and fingerprints are unchanged. Scalar-only readers may reject
  arrays. [Replay the saved unit and fields](docs/guide/inverse/separator-fitting.md#replay-a-model-on-its-observations).

- On a squared-loss problem with zero observations, a positive scalar
  strength in any of the three penalties now enables zero rows, just like
  `[]` (#253). The direct solver and quadratic operator remain available.
  Active fits still check method compatibility on every candidate.

- Development v5 reports now retain vector L2 input with `scalar_strength: null`
  and the full `strength` array (#242). Earlier scalar-only v5 readers may
  reject these reports. [Replay by checking for null](docs/guide/inverse/separator-fitting.md#replay-a-model-on-its-observations)
  to preserve scalar zero and constant vectors. Scalar snapshots, their model
  fingerprints and v1 source, observation and row identities are unchanged.

- **Separator report migration (#217, #224).** Fixed, realized, active
  and nested reports now use v5. Fixed and active reports retain the exact
  model and site axis. Active reports include the candidate model, final
  mask and selected model even when the last fit fails. Keep v4 files
  with their reader. Rerun with the original observations and model to
  [produce and replay v5](docs/guide/inverse/separator-fitting.md#migrating-a-reader-to-v5).
  Observation identities stay at v1. Numerical nulls have local
  `unavailable_diagnostics` entries. Structural nulls have no range reason.
  Both JSON writers validate repeated values, model parameters, nested
  selections, row identities and availability before writing.

- Fixed and active ADMM fits share one coordinate per enabled row and
  unit (#224). The solver checks primal residuals by unit and combines
  dual contributions at the sites. Each active selection, including the
  final refit, uses the original row parameters. The method must support
  every candidate. Only selected applicable hard conditions participate
  in contradiction checks. Unconstrained squared-plus-L2 components
  retain their final objective-gap certificate.

- Each new separator fit checks the source and ordered rows of each
  distinct observation set once during binding and assembly (#224).

- **Observed-complex measurements (#205).** Shared edges, faces and cells
  now use the same lifted mean vertices. Use `edge.centroid` for the former
  `midpoint`, `cell.local_area` or `cell.local_volume` for `native_measure`,
  and `cell.local_centroid` for `cell.observed_centroid`. The provisional
  face summaries `observed_area`, `observed_normal` and `observed_centroid`
  are removed. A face's `area_vector`, `area`, `normal` and projected
  `centroid` measure its shared ring. Get original sides from `observations`.
  Cell `area` (2D), `volume` (3D) and `centroid` use signed shared moments.
  Use `cell.outward_normal(boundary)` for the incident image and `observation.length`
  or `observation.area` for the original measure. See the
  [migration guide](docs/guide/observed-complex.md#migrate-earlier-development-code).

- **Forward API migration (#198).** Both compute functions now return
  read-only `result.cells` in input order, including hidden rows. Structured
  diagnostics count all slots. Replace individual geometry flags with the
  full default or `return_geometry=False`. Reserve `include_empty` and
  individual flags for `output="cells"`, whose order and schema are unchanged.
  Use `result.to_cells()` for editable records of the same operation and pass
  `contacts=result.contacts` to attributed consumers. Direct construction
  from arbitrary dictionaries is retired. See the
  [migration examples](docs/guide/forward/local-cells.md).

- Choose observed-complex representatives and break equal metric errors by
  input row while preserving external occurrence keys (#195). Relabeling
  equivalent observations at fixed rows now preserves geometry and incidence.
  Rebuild cached lower IDs, signs and lifts from older development builds.
  The changed zero lift can affect reported rounding and metric verdicts.

- Align provisional observed-complex cells, top boundary rows and reverse
  parent IDs with input positions in 2D and 3D (#195). Hidden generators
  retain slots with empty incidence. Use `g.cells.by_id(k)` and `c.is_empty`
  in place of `g.cell_for_site(k)`. Use `g.site_ids` and `g.empty_mask`
  in place of `g.cell_site_ids`. Raw result ordering is unchanged.

- Consolidate the provisional result lifecycle (#186): result derivation publishes
  cumulative immutable contact products; table derivation remains detached.
  Add `has_contact_evidence`, preserve shallow-copy forks and joint restoration,
  and require same-operation capture on construction. Captured structured raw
  boundaries now expose `native_label` and `occurrence` for table joins instead
  of projected adjacency. Normalized wrappers retain explicit selection and
  attached planar views follow publication without rebuilding geometry. Plain
  raw labels, raw-only diagnostic projections and inverse returned-cell anchor
  projections remain supported. Accepted and integrated through PR #187.
  See the contact migration guide.

- Reuse exact owner/boundary operands and raw reciprocal eligibility within one
  contact attribution call (#181, G1p-P3). Preserve selected-product demand,
  rational predicates, tolerance boundaries, occurrence order and logical work.
  Prepared geometry is released after each call. Independently accepted and
  integrated through PR #184.

- Select contact evidence with `contacts=None | "retain" | "identity" |
  "reciprocal"` and request directed scalars independently with
  `boundary_measures=True` in both dimensions (#179). This replaces the
  pre-v0.9 `return_contacts=True` with `contacts="reciprocal",
  boundary_measures=True`, without an alias. Results/tables explicitly derive
  immutable same-capture upgrades, expose requested `products`, and check
  optional unique slots. Consumers request their required products; retained
  raw occurrences remain associated with later derivatives. Finite identity
  validates only image zero; periodic identity retains the accepted schedule.
  P1 was independently accepted and integrated through PR #180.

- Accelerate full observed-boundary attribution with exact integer owner rank,
  projection, directed support, whole-boundary distance and measure rounding
  kernels (#177). Preserve the G1a API, original occurrence rows, directed
  measures, reciprocal-first search, tolerance policy and work accounting.
  Plain compute continues to bypass optional attribution and capture.

- Ordinary 2D/3D normalization validation, including `level='strict'`, accepts
  coherent separate reciprocal representations and still rejects inconsistent
  local boundary maps and consumed identities. Shared vertex-set/shift and
  incidence checks now default to `False`; request the existing `check_*`
  options explicitly for stronger correspondence. Unchecked/inapplicable
  counts and statuses are `None`, not zero/True. Requested but unavailable
  reciprocal correspondence fails honestly, using original occurrence evidence.
  Image-qualified checks permit distinct periodic images of one vertex ID.
  Strict mode continues to raise on errors, with warnings nonfatal. Normalization
  construction and its exact finite-reconstruction checks are unchanged (I3-V).
- Correct structured in-place normalization and stable raw occurrence association.
  Attributed consumers reject stale/foreign consumed evidence; boundary-list
  reordering remains supported. Normalization preserves separate incompatible
  vertex/shift representations and refuses finite reconstruction beyond `tol`.
- Reuse successful exact reciprocal relation evaluations within one operation,
  preserving every search-work charge and completeness requirement. Annotate
  same-direction occurrence multiplicity as `duplicate_directed_identity`.
- Forward `contact_tol=None` through `match_realized_pairs` and all realizations
  of `solve_self_consistent_power_weights`, without changing the default or
  mandatory effective-coverage gate. Document near-symmetric support failures,
  strict planar degeneracy and retained performance costs. Targeted corrections
  received independent closure acceptance in PR #175.

- Diagnostics, normalization, properties and separator realization consume the
  shared contact table. Inverse Boolean matching requires complete effective
  observed accounting and refuses ambiguous directional scalar measures.
- Remove old face/edge shift requests, fixed searches, validation/repair bypasses,
  shift tolerances, planar ghost attribution, normalization shift bypasses and
  diagnostic plane/line matching controls. Use the new structured contacts API;
  raw `adjacent_shift` is anchor-only and unavailable identities are `None`.
  See the observed-contact guide for migration and attributed-query workflow.

- Backend-primary remapping now requires exact `2*eps < D` on every active
  periodic axis, including empty batches, retaining existing scale-relative
  defaults. Some native-admissible anisotropic cells now refuse default
  remapping; helpers exposing epsilon permit smaller explicit values.
  Rectangular remapping uses the existing represented `float(hi-lo)` period
  and explicitly refuses incompatible numerical representatives outside the
  declared half-open bounds. Final int64 shifts are checked after exact wide
  arithmetic, including calls that do not return shifts (F1-A3-R; ADR 0032).

- Fully periodic 3D native operations now support numerically admissible user
  lattices of either handedness through one qualified, sign-normalized QR
  frame. This fixes the gross near-parallel Gram–Schmidt nonisometry and
  preserves Cartesian face/adjacency winding under reflections. The exact
  image and duplicate-safety kernel admits signed full-periodic 3D bases;
  planar/partial-periodic admission and A1 source semantics remain unchanged
  (A2, #159; ADR 0031).

- `PeriodicCell` construction accepts exactly nonsingular finite binary64
  row lattices of either handedness, preserving rows and origin. The existing
  floating geometry and conditioning safeguards now apply on native/backend
  use; ill-conditioning warnings move from construction
  to native-frame preparation. `from_params` retains positive diagonals.
  ADR 0030 records the accepted A1 contract; numerical native execution remains
  separate from exact user-lattice validity.

- Organize documentation into seven sections with geometry-first and inverse
  entry paths, an annotated Examples catalogue, and one shared result reference.
  Move periodic contacts, separator fitting, notebook maintenance and project
  metadata to their task-oriented destinations. Correct the periodic-contact
  recipe to preserve self-image contacts and distinct lattice shifts.

- Migrate documentation builds to Zensical's classic theme using the existing
  `mkdocs.yml`, navigation, URLs, API references and notebook exports. Local,
  CI and release builds use `zensical build --clean --strict`; GitHub Pages
  publication remains main-only. Building docs requires Python 3.11+, while
  pyvoro2 and its optional-extra installations retain Python 3.10 support.

- Maintain the GitHub/PyPI README independently from the site landing page;
  retire README generation and its synchronization checks while preserving
  notebook export and package/distribution validation.
- Bootstrap the v0.9 operational reboot from published v0.8.0: faster routine CI
  with a required fail-closed gate and optional extended matrix, standard
  editable-development guidance, simplified agent policy, version/tag checks,
  and main-only documentation deployment. Development metadata is `0.9.0.dev0`;
  numerical behavior and public API are unchanged.
- Supersede the former release sequence in ADR 0027. Historical v0.9 designs
  remain unadopted; prescribed-measure and mixed inversion are research
  candidates without committed implementation or release targets.

### Fixed

- Huber separator fits can now preserve weight differences that rounding
  would erase when setting a component's mean. This can prevent a larger
  loss or a failed convergence check after renumbering sites (#215).

- Separator observations now reject nonzero `confidence` entries that round
  to either signed zero in binary64 (#248). The same check applies to
  `strength` in `L2Regularization`, `SoftIntervalPenalty`,
  `ExponentialBoundaryPenalty` and `ReciprocalBoundaryPenalty`. Exact zeros
  and the smallest positive binary64 value remain valid.

- Both separator JSON writers reject stale offset-identification flags,
  even when changing a zero-cost L2 anchor leaves weights and residuals
  unchanged. Active reports use the actual final selection (#242).

- Protect the separator problem's L2 reference against writes through
  NumPy `setflags`, including through a quadratic operator or after
  copying or unpickling. Such writes could change the objective and
  normal right-hand side while leaving the model unchanged (#242).

- Both separator JSON writers reject v5 reports whose signed diagnostics,
  summaries or range markers contradict the observations and reported
  weights, including inactive candidates. They also check every backend
  radius against the weights and saved shift (#240).

- Prevent premature ADMM convergence in separator fits when a norm or
  tolerance overflows, or when rounded edge products hide a nonzero
  dual residual (#224). The stopping tolerances are unchanged.

- Preserve the zero contrast of equal separator weights when the fractional
  slope overflows (#230). At these extreme separations, evaluation with
  unequal weights can still raise `OverflowError`.

- Reject missing NumPy entries before they can affect 2D or 3D geometry,
  bind separator observations, change editable cells or plots, or become
  JSON nulls in reports (#234). Complete masked arrays follow the same rules
  as ordinary arrays. Cell validation retains its existing diagnostic codes.

- Reject missing entries in masked separator confidence, selection masks,
  model parameters and L2 references before NumPy can use the underlying
  values (#224). Arrays without missing entries remain valid.

- Preserve finite separator Laplacian and L2-regularized matrix-vector
  products when individual coefficients, contrasts or intermediate sums
  exceed binary64 range or round to zero (#218). Dense NumPy and sparse
  SciPy conversions now round each complete entry once, including L2.
  They raise `FloatingPointError` on an unresolved nonfinite contribution
  or a nonzero entry that rounds to zero or infinity. The error identifies
  the entry and suggests the corresponding matrix-free product.

- Preserve the accepted active fit and real geometry when individual
  separator diagnostics exceed binary64 range (#217). History uses the
  actual aligned and relaxed evaluations. Reconstruction checks the ordered
  path, terminal counters and geometry against the accepted fit and backend
  radii. A failed mandatory refit still leaves final weights and geometry absent.

- Evaluate each separator diagnostic and summary independently on the
  original measurements and fitted weights (#217). Use `diagnostic_masks`
  to select available array entries and `unavailable_diagnostics` to look
  up range exits. The fit keeps usable weights, other finite statistics
  and small residuals hidden by rounded differences. Descriptive slopes
  round once, even for subnormals. Changing BLAS thread counts preserves
  both descriptive RMS values on reconstruction. Observation views protect
  row identity, and external fits reject stale working coefficients.
  Public field type hints remain usable on Python 3.10.

- Preserve valid separator fits under strict NumPy error policies when
  individual products, affine prefixes or edge differences overflow (#217).
  Checking redundant connector geometry also keeps the same tolerance for
  very small distances without raising underflow.

- Align caller-supplied separator weights even when the intermediate
  component shift overflows (#214). If a final weight is out of range,
  `canonicalize_gauge` and the default `build_power_fit_result` now raise
  `ValueError` before computing predictions.

- Bound the search for hard separator projection endpoints (#211).
  Fixed values and intervals near the absolute tolerance could stall
  problem construction and ADMM setup. The row test and the selected
  endpoints are unchanged.

- Require a verified negative cycle before rejecting hard separator
  restrictions (#208). `hard_feasible=True` leaves feasibility undecided.
  Conflict terms now expose the conservative bounds used for the proof.
  Public difference bounds keep their nominal values and can exclude valid
  rounded predictions if imposed exactly. An incomplete precheck without a
  contradiction adds one warning.

- Prevent a finite component mean from overflowing during separator
  gauge alignment (#211). ADMM now reports the longest completed component
  run even when the last shift returns nonfinite weights. A required shift
  that breaks primal convergence or materially increases a retained Huber
  objective now gives `numerical_failure`. Direct and ADMM fits also retain
  completed work if the default shift overflows during radius conversion.

- Preserve the incomplete hard-precheck warning when reconstructing an
  unchanged separator problem (#211). Clarify how to match conflict indices
  in an active refit to the full input using `row_id` or `input_index`.

- Certify the quadratic separator fit on the weights returned after gauge
  and mean alignment (#208). With very small energies, rounding could let
  both direct and ADMM fits report `optimal` outside the objective-gap
  limit. If the bound cannot be proved, the fit returns `numerical_failure`
  without weights or an objective breakdown.

- Check hard separator rows on the final weights (#192). A failed required
  shift now yields `numerical_failure`. An unsafe optional active alignment
  keeps the valid final refit with a warning. If alignment prevents radius
  conversion during an outer step, the solver warns and retries the same
  relaxation without alignment, preserving the caller's radius settings.
  To inspect a violating external
  candidate, pass a non-optimal status and `converged=False`. Isolated sites
  retain their reference even at zero L2 strength, which can change realized
  cells.

- Preserve small separator residuals in active-set diagnostics, history and
  reports (#192). Each evaluation uses the complete affine expression, as in
  fixed fits. Read `residuals` or each record's `residual` directly. Subtracting
  the target from a rounded prediction can give zero. Report schema v1 is
  unchanged.

- Correct contained rectangular generators whose inactive-axis block index
  rounds to the excluded upper block, in both dimensions and standard/power
  compute, locate and ghost operations. The narrow upstream backport changes
  the block index without moving coordinates or relaxing half-open bounds.
  All 18 native routes now validate actual primary population before cell
  computation/owner search, raising `RuntimeError` on missing insertion rather
  than returning false-empty power/ghost cells or missing owners. Genuine
  native-empty cells and F2 safety/lifecycle semantics remain intact.
  Optional private same-operation capture supplies actual stored operands and
  original local boundary evidence for the attribution engine and consumer
  migration integrated through PR #175 (ADR 0035).


- Spatial ghost queries now use independent fresh native containers and ordinary
  insertion with initialized `INT_MAX` identity, eliminating retained periodic
  image/radius contamination and the uninitialized temporary-ID path (F2-A2,
  #170). Preserve public `id=-1`, external neighbor remapping, original query
  indices, prepared-site reporting and genuine empty power cells. Missing
  spatial ghost insertion raises an error. Both dimensions check the augmented
  particle count; setup repeats per query under the existing eager allocation
  cap. Legacy seed/self-image/wall labels and external-`INT_MAX` ambiguity remain;
  this is not complete periodic ghost-contact certification.
  The targeted R1 correction additionally refuses nonempty fully periodic 3D
  ghost batches with persistent sites when outward interval bounds cannot
  exclude additional native insertion remapping of any site/query. This closes
  a fatal duplicate path caused by rounding near upper endpoints. Exact lower
  seams, ordinary block boundaries and the duplicate floor are preserved;
  empty ghost batches and sole ghosts are exempt. The I1 extension applies the
  same criterion to fully periodic standard/power compute and locate with at
  least two persistent sites, including locate with no queries. Zero/one-site
  calls remain exempt from this pair hazard; uninserted locate queries retain
  F2-A1 admission. Null inserted-query pointers and empty ghost arrays remain
  distinct. Conservative endpoint/subnormal refusals and other separately
  scoped native limits remain; no numerical criterion or lifecycle is changed.

- Guard uninserted `locate` queries before native construction on all six
  spatial/planar standard/power routes (F2-A1, #169). Check the complete batch
  for unsafe remapping, quotient products, worklist indices and integer
  owner-image corrections, raising `ValueError` with the query row and failed
  operation. Admitted queries retain the existing numerical path, seam behavior,
  IDs and native owner positions. This conservative admission does not recover
  remote queries or certify inherited triclinic image or extreme-power numerics.

- Stabilize `PeriodicCell` Cartesian remapping and inserted generators by
  removing exact source-lattice lifts before a once-rounded local projection.
  Admitted exactly represented translations preserve native submissions with
  the same frame/epsilon, including remote R1 volume, owner and singleton-ghost
  controls. Check only final combined preparation shifts at int64 boundaries.
  Literal compositions of separately rounded helpers can differ; standalone
  helpers, native admission, mandatory safety and uninserted locate-query
  semantics remain unchanged (F1-A3-P, #166; accepted ADR 0034).

- Separator connectors now use original source coordinates and original-basis
  image shifts. Inference preserves the certified source problem; explicit
  affine displacements round once, avoiding endpoint and large-shift rounding
  losses. Re-resolve cached remapped-reference observations from their original
  points/raw observations, interpreting explicit shifts in the source reference.
- Realization diagnostics transport raw contact labels and measure keys through
  same-operation native anchors into an effective source-indexed convention.
  Translated sites match coherently; missing or incompatible observed-reference
  evidence raises `ValueError` before classification or active-state publication.
  Raw cell labels and ordinary compute remain unchanged. This does not certify
  source/native geometry equivalence or contact completeness (F1-A3-S).

- Share one exact-dyadic reduction path across planar/spatial rectangular and
  native triangular remapping. Preserve remainders from large quotients and
  shear translations, finalize coupled z/y/x coordinates once, and advance
  rounded upper endpoints even with zero epsilon. Negative subnormals now
  produce valid numerical primary representatives. Public composite
  `PeriodicCell.remap_cart` prepares one frame and issues at most one
  conditioning warning per call. A1 exact wrapping, A2 QR, source-connector
  semantics and pre-projection arithmetic remain unchanged (F1-A3-R).

- Preserve genuine x/y remainders introduced by coupled native-primary
  remapping: upper snapping now requires a two-sided epsilon neighborhood.
  This prevents valid QR rounding from silently changing source geometry in
  ordinary periodic compute, locate and ghost operations (PR #160, Pro R1).
  This maintainer-authorized narrow A3 prerequisite retains QR qualification,
  epsilon defaults, zero-epsilon behavior and safety checks at that revision;
  F1-A3-R above subsequently replaces the remapping arithmetic.

## [0.8.0] - 2026-08-17

### Added

- A complete installed-distribution license payload: project `LICENSE` and
  `COPYING`, `NOTICE.md`, and a root `LICENSE.voro++` byte-identical to the
  vendored upstream Voro++ license. Distribution and installed-package checks
  now reject missing or mutated license content.
- Standard GIL-enabled CPython 3.14 source-build and package-metadata support,
  while retaining Python 3.10–3.13 support. The isolated build toolchain now
  uses Python-3.14-compatible pybind11 3 and scikit-build-core releases.
- Source-install CI qualification for Python 3.14 on Linux, macOS, and Windows,
  with explicit installed-module provenance and forward/inverse smoke tests.
  Distribution CI now rebuilds and installs a wheel from the generated sdist
  in a fresh no-SciPy environment.
- Complete standard CPython 3.10–3.14 binary wheels for manylinux x86_64,
  Windows AMD64, macOS arm64, and macOS x86_64, with native installed-wheel
  checks and aggregate validation of exactly 20 wheels plus one source
  distribution.

### Changed

- Synchronized current API/lifecycle, R1–R9 correctness, capability-boundary,
  ADR-0017 roadmap, release-note traceability, fuzz-execution, and qualification
  handoff documentation for the final v0.8 source-contract review. The
  OS-independent package classifier was removed; supported platforms are the
  explicit v0.8 release wheel matrix.
- Reorganized tests by forward, inverse, integration, tooling, and fuzz
  responsibility, and moved private pure-Python helpers under
  `pyvoro2._internal` with explicit shared, spatial, and planar ownership.
  Root-owned `_core` and `_core2d` remain lazy internal native extensions;
  public imports, signatures, and numerical behavior are unchanged.
- Finalized the v0.8 public API inventory, canonical API-selection and migration
  guidance, architecture and contributor documentation, notebook references,
  generated README, reference navigation, and v0.8.0 release notes against the
  exact current exports and distribution workflows.

### Removed

- Completed the announced v0.7 compatibility lifecycle by removing the
  temporary `pyvoro2.powerfit` facade and submodules, the lazy top-level
  package attribute, broad top-level separator exports, the five historical
  separator core aliases, `PlanarComputeResult`, and planar `return_result=`.
  Canonical separator APIs remain under `pyvoro2.inverse` and
  `pyvoro2.inverse.separator`; numerical behavior is unchanged.

### Fixed

- Made spatial and planar tessellation diagnostics severity-complete. Missing
  expected standard IDs, malformed/non-finite/negative cell measures, valid-
  measure closure gaps/overlaps, and required reciprocity defects now produce
  explicit errors and fail one final `diagnostics.ok`; hidden power IDs and
  optional reciprocity remain informative and nonfatal. Strict validation and
  public compute warning/raising now consume that final policy, marked
  reanalysis clears stale boundary flags, stable measure sums replace broad
  conversion swallowing, and warning-only planar normalized-topology findings
  no longer fail strict validation.
- Made the experimental separator active-set final state atomic. Final
  `optimal` and weighted `max_iter` refits now recompute realization,
  candidate diagnostics, residual summaries, and requested tessellation
  diagnostics from the exact accepted weights. A no-weights final refit keeps
  its inner fit status without replacing an established outer
  `self_consistent`, `cycle_detected`, or `max_outer_iter` stop, and exposes
  weights-dependent result layers and records as `None` instead of reusing
  stale geometry or fabricating NaN rows. Active results add computed
  availability/final-refit convergence properties, and active reports add an
  `availability` block plus JSON-null unavailable sections while preserving
  the schema-1 envelope, source provenance, row IDs, and strict exact JSON
  round trips.
- Replaced bounded periodic nearest-image inference with one private certified
  2D/3D geometry primitive. Orthogonal and partially periodic domains use exact
  per-axis choices; fully periodic non-orthogonal 3D cells exact-enumerate a
  proof-derived finite box over the dyadic rational values represented by the
  supplied binary64 data. The known skewed-cell regression now selects
  `(2, -1, -1)` instead of `(1, 0, -1)`. Exact ties are deterministic under
  lattice translation and pair reversal, explicit user shifts remain
  authoritative, and resource exhaustion fails structurally without an
  approximate fallback. `image_search` keeps its public default and signature
  as a correctness-neutral incumbent-seeding hint. Separator inference and
  periodic duplicate pair-distance evaluation share the primitive. Mandatory
  forward safety always wraps; disabling optional wrapping preserves the
  established unwrapped Cartesian user-threshold check.
- Centralized spatial and planar generator preparation for `compute`, `locate`,
  and `ghost_cells`. Inserted generators now use half-open non-periodic
  containment and primary periodic coordinates, including temporary ghost
  generators. A fixed inclusive squared-distance floor of `1e-10` is mandatory
  under every public duplicate option; safe pairs above it retain optional
  off/warn/raise policy. Exact source-binary64 triclinic keys and inverse-basis
  bounds make the local candidate scan complete across bucket boundaries and
  periodic seams without unconditional all-pairs work on ordinary clouds;
  sparse bin counts retain radius locality across large spans, and positive
  subnormal triclinic thresholds remain valid duplicate-check inputs.
  `DuplicateError` preserves its positional contract while adding safety,
  policy, truncation, operation, and external-ID provenance. Direct native
  calls repeat containment and duplicate checks before insertion, using
  outward-rounded binary64 intervals for triclinic keys, shift ranges, and
  squared-distance lower bounds rather than relying on extended `long double`
  precision. Raw standard/power compute IDs are validated before result
  packaging.
- Completed strict Python input adoption across spatial and planar forward
  APIs, domains, duplicate checks, normalization and diagnostics, and separator
  inverse workflows. Exact integer and Boolean fields no longer accept lossy
  conversion or truthiness; string modes reject arrays, bytes, numeric values,
  and arbitrary equality objects before choice comparison; NumPy string
  scalars are retained only as canonical built-in strings; and numerical
  inputs and tolerances reject non-real or non-finite values before reductions,
  casts, linear algebra, or solver loops.
  Domains now own canonical nested float/Boolean tuples, retained observation,
  regularization, mask, and problem arrays are owned and read-only,
  left-handed `PeriodicCell` inputs fail at construction, and remapping checks
  signed-int64 shift representability before conversion. Normalization now
  revalidates exact integer metadata in mutable raw cell records and rejects
  coordinate/tolerance quantization outside its finite signed-int64 key range
  before topology construction or in-place annotation. Public signatures,
  defaults, result schemas, valid numerical behavior, R1/R2 mathematics, and
  the R3-A native resource policy are unchanged.
- Hardened all 12 spatial and 6 planar native container-construction routes.
  Native grid controls now use strict positive exact-integer semantics,
  point/query/radius and domain values are rejected when malformed or
  non-finite, derived C++ integer and floating-point constructor arithmetic is
  checked, and a source-derived aggregate 1-GiB cap guards known eager native
  allocations before construction. The spatial periodic resource estimate now
  bounds Voro++'s source extents `max(v_y + ||v||)` and
  `max(v_z + ||v||)` with an outward-rounded checked componentwise L1 bound,
  closing an under-estimate that could bypass the exact cap. Direct internal
  native calls receive the same converted-value defense; valid in-cap
  tessellation behavior and public signatures/defaults are unchanged.
- Normalized vectorized `numpy.ldexp` exponents to NumPy's platform C-`int`
  dtype at the ufunc boundary, preserving wide internal exponent accumulation
  and restoring separator inverse workflows on Windows with Python 3.10 and
  NumPy 1.26.
- Corrected and centralized the separator inverse objective contract:
  squared mismatch and the Huber quadratic branch now use
  `0.5 * residual**2`; L2 uses
  `0.5 * strength * ||weights - reference||**2`; reciprocal boundary
  penalties use a finite convex tangent continuation below `epsilon`; and
  zero-strength penalties are exact no-ops across evaluation, coupling,
  backend selection, and quadratic-operator availability. The existing direct
  dense/sparse normal system and ordinary squared-loss/L2 fitted weights
  remain unchanged, while inconsistent ADMM scaling is corrected. Weighted
  mismatch/L2 values and quadratic row curvature/RHS construction now preserve
  finite binary64 results without overflowing unweighted intermediates.
- Hard separator restrictions now use a shared scale-aware float64
  absolute-plus-relative measurement predicate. Its accepted interval is
  mapped into difference constraints without reapplying measurement tolerance
  to Bellman–Ford path values. Objective breakdowns and fit reports add
  `hard_max_tolerance` while retaining raw `hard_max_violation`; ADMM success
  additionally requires final hard-row satisfaction.
- Non-finite reported soft objectives can no longer be packaged or returned as
  optimal/converged solver results, and supported linear-algebra failure of
  the optional direct ADMM warm start now falls back to the safe
  reference/zero initialization. Residual and ADMM convergence summaries use
  scale-safe norm, sum-of-squares, RMS, and mean-absolute reductions.
- Completed universal certification of final quadratic binary64 weights after
  public gauge canonicalization. Exact-zero proof now checks source residuals
  exactly, and every nonzero direct or quadratic-ADMM candidate requires a
  conservative source-gradient/singular-value forward-gap bound; an
  uncertifiable candidate returns structured `numerical_failure`. Bounded
  exact helpers use the same continuous-objective certificate rather than an
  output-resolution floor or an unproved coordinatewise-rounding certificate,
  so private helper thresholds cannot change the meaning of `optimal`.
- Separated separator solver method from linear backend. The default is now
  `solver='direct', linear_backend='dense'`; explicit ADMM really iterates
  whenever a component solve is required, dense routes never import SciPy, and
  sparse direct/ADMM routes require it. Results, termination views, and
  fit-report JSON record `solver` and `linear_backend` separately; no-work fits
  report `solver='none'` and `linear_backend=None`. ADMM numerical failures
  retain completed iteration counts, including failures raised during final
  quadratic certification. The earlier development-only values `auto`,
  `analytic`, and solver value `sparse`, along with the old ADMM keyword names,
  are removed.
- Replaced the unbracketed scalar ADMM proximal Newton loop with a certified
  private bounded solver. One compiled term kernel now gives private solving,
  public evaluation, objective breakdowns, reports, and JSON the same complete-
  expression semantics. Positive-strength penalty rows use rigorous one-sided
  derivative enclosures, exact point signs or adjacent numeric-float sign
  brackets, direct termwise endpoint differences, and a binary64/scaled common
  path with exact algebraic fallback signs and bounded outward transcendental
  intervals. Derived twofold-ball radii now remain authoritative through
  cancellation, base-two accumulation, certified `ln(2)` range reduction, and
  polynomial exponential bounds; Huber endpoint comparisons use direct branch
  partitions instead of subtracting complete values. Heterogeneous ordinary
  penalty rows share a vectorized form of the same ball algebra, with every
  exceptional or unresolved row routed to the certified scalar path. Batch
  routing is invariant under caller NumPy exception policy, excludes
  unsupported reciprocal rows before array arithmetic, and preserves ordinary
  neighbor lanes when one row is exceptional. Scalar and batch certificates
  retain common endpoint enclosures and signs plus reconstructable direct-
  difference selection and fallback provenance. Exhaustion and unresolved
  evaluation return the existing structured
  `numerical_failure` with complete candidate/bracket/fallback detail and
  completed-iteration accounting; ordinary mismatch-only and zero-strength
  rows retain their vectorized fast path.
- Active-set final refits no longer shift positive-L2 solutions toward the
  previous outer iterate. Zero-L2 component alignment is retained only when
  exact binary64-input checks prove that all within-component differences are
  unchanged, preserving the low-level optimality certificate.
- Separator external IDs and raw observation endpoints now enforce the
  documented non-negative integer contract consistently, accepting Python and
  NumPy integers while rejecting lossy float, string, and boolean conversions.
- Bound separator rows, fits, realizations, active diagnostics, and reports to
  one canonical two-layer identity contract. Every valid observation set now
  has deterministic source-independent row IDs and an ordered set fingerprint;
  resolver-backed observations additionally retain exact caller-order points,
  domain representation, and ID provenance, while valid direct observations
  remain honestly unbound until a source-aware use verifies and binds them.
  Shape-only and bound/unbound associations now fail. Direct construction
  recomputes and validates redundant geometry/measurement fields and preserves
  owned read-only arrays. Observation-aligned records add `row_id`, and all
  report families add schema version 1, producer, authoritative source, and
  observation-set records with strict finite JSON serialization. The public
  row-only builder chain and existing public signatures remain unchanged.
- Distribution metadata checks now discover wheel and sdist artifacts in
  Python, so local and GitHub Actions Twine validation no longer depends on
  shell glob expansion.

## [0.7.0] - 2026-07-23

### Added

- Direct mathematical `weights=` input for spatial and planar power diagrams,
  with the supplied weights, backend radii, and one common representation shift
  recorded in the result. Existing valid `radii=` calls remain supported.
- One frozen, dimension-neutral `TessellationResult` for both forward
  namespaces. Stable input-aligned fields cover sites, IDs, measures, empty
  cells, representation metadata, diagnostics, and normalization while raw
  nested cell records remain deliberately mutable.
- The stable high-level `pyvoro2.inverse` separator API and canonical
  implementation ownership under `pyvoro2.inverse.separator`. Provisional
  layered fit/identification/realization views and graph, incidence, Laplacian,
  and quadratic-operator access make solver and gauge behavior inspectable.
- A provisional explicit SciPy-backed `solver='sparse'` path for static,
  unconstrained quadratic separator fits. SciPy remains optional, `auto`
  remains dense, backend reporting is explicit, and unsupported Huber,
  hard-constrained, penalty, and active-set branches reject sparse selection.
- Repository-owned preferred-API workflows, deterministic paper-style
  regressions, and static sparse benchmark inputs covering external IDs,
  disconnected components, infeasibility witnesses, periodic wrong-image
  realization, active-set diagnostics, dense/sparse agreement, and a large
  sparse-only case that does not allocate the dense global normal matrix.
- Reproducible notebook execution and validation with real Jupyter kernels,
  committed reviewed outputs, deterministic non-executing Markdown export, and
  notebook-only dependencies outside the ordinary runtime requirements.
- A maintainer-approved v0.7 lifecycle inventory, migration and API-choice
  guides, glossary, architecture decisions, contributor workflow, and release
  checklist. v0.8 is fixed as a cleanup-only compatibility-removal release;
  prescribed measures and mixed fitting move to v0.9 and v0.10 respectively.

### Changed

- Spatial and planar `compute(...)` now return `TessellationResult` by default;
  `output='result'` selects it explicitly and `output='cells'` preserves the
  historical raw list or `(cells, diagnostics)` tuple as a one-line migration
  for v0.6.3 callers. Structured diagnostics stay inside the result.
- `match_realized_pairs(...)` now accepts preferred mathematical `weights=` as
  an alternative to its retained backend-compatible `radii=` route.
- Historical separator names are identity aliases to canonical definitions.
  `pyvoro2.powerfit` is a one-way shim, so preferred and compatibility imports
  share one numerical implementation and compatible object identity.
- Documented the Voro++ radical/power dynamic-range limitation: finite backend
  radii or a successful weight conversion do not guarantee numerical resolution
  when absolute squared radii or genuine weight ranges dwarf squared geometric
  scales; no universal safe radius cutoff is promised.

### Fixed

- Made the spatial and planar native extensions genuinely lazy so plain and
  canonical inverse imports neither require nor eagerly load `_core` or
  `_core2d`; forward operations still load their backend on first use.
- Restored the historical top-level `pyvoro2.powerfit` package attribute
  through lazy resolution, without eagerly importing the compatibility package
  or adding it to `pyvoro2.__all__`.
- Improved numerical stability of periodic 2D edge-shift and 3D face-shift
  reconstruction for large backend-resolvable power inputs.
- Standard spatial and planar `compute(...)` calls now reject `radii=` rather
  than silently ignoring it; radius-based power computation remains unchanged.
- Weight/radius transforms now reject non-finite `r_min` values and finite
  inputs whose squaring or representation-shift arithmetic overflows, so
  successful conversions and inverse-fit results cannot contain NaN or
  infinite radii, weights, or shifts through this path.

### Deprecated

- `pyvoro2.powerfit`, broad top-level separator exports, five historical
  separator core aliases, `PlanarComputeResult`, and planar `return_result=`
  remain tested compatibility-only routes for v0.7 and are removed in v0.8.
  The explicit `output='cells'` raw route remains supported.

## [0.6.3] - 2026-03-19

### Added

- Public power-fit problem export via `pyvoro2.powerfit.build_power_fit_problem(...)`, including stable `PowerFitProblem`, `PowerFitBounds`, and `PowerFitPredictions` objects for external evaluation or solver experiments.
- Public result packaging via `pyvoro2.powerfit.build_power_fit_result(...)`, so externally computed candidate weights can be turned back into a normal `PowerWeightFitResult` with standard residuals, reports, and algebraic diagnostics.
- `PowerFitObjectiveBreakdown` and `PowerWeightFitResult.objective_breakdown`, including explicit hard-bound satisfaction and per-penalty summaries for debugging or research workflows.
- A small advanced problem-API regression suite covering problem export, read-only arrays, result repackaging, and status-detail reporting.

### Changed

- Shared public power-fit dataclasses now live in `pyvoro2.powerfit.types`, while pure public weight/radius conversions live in `pyvoro2.powerfit.transforms`.
- Mathematical formulas for prediction, algebraic diagnostics, hard-bound conversion, gauge canonicalization, and objective evaluation are now centralized in `pyvoro2.powerfit.problem` instead of being split across solver/report helpers.
- The standalone native solver, active-set layer, and report layer now consume that shared problem/evaluation machinery instead of maintaining their own private copies of the same formulas.
- `PairBisectorConstraints` and the new problem-definition objects now expose read-only NumPy arrays to match their frozen-dataclass semantics more honestly.
- `PowerWeightFitResult.status` is now open-ended and pairs with `status_detail` so externally packaged results can preserve solver-specific termination text without expanding the native status vocabulary.

### Fixed

- Internal formula drift risks between low-level fitting, active-set post-processing, and report serialization were removed by routing them all through one public problem/evaluation layer.

## [0.6.2] - 2026-03-19

### Added

- `PowerWeightFitResult.edge_diagnostics` with theorem-facing edge-space arrays and summaries: `alpha`, `beta`, `z_obs`, `z_fit`, algebraic residuals, and weighted/unweighted algebraic inconsistency metrics.
- Fit reports and per-constraint record exporters now serialize the new algebraic edge diagnostics alongside the existing measurement-space predictions and residuals.
- A medium-size robust-fit regression test that checks the native Huber/ADMM path on a deterministic sparse-outlier benchmark rather than only on tiny two-point cases.

### Changed

- The iterative `solver='admm'` backend now splits on the predicted measurement variable itself (`y = beta + alpha (w_i - w_j)`) instead of on raw weight differences, so the linear solve uses the scientifically natural `alpha^2` scaling of the graph Laplacian.
- The ADMM backend now warm-starts from the quadratic analytic fit when that warm start is identifiable, improving convergence on robust Huber fits without expanding the public optimizer API.

### Fixed

- Native Huber fitting via `FitModel(mismatch=HuberLoss(...))` and `solver='admm'` no longer stalls or blows up on the medium-size sparse-outlier benchmark family used during the JCAM paper work; the corrected native path now matches the expected measurement-space residual quality and converges in a small number of iterations on the representative failure case.

## [0.6.1] - 2026-03-16

### Added

- Explicit realized-but-unaccounted pair diagnostics in both 3D and planar 2D power-fit realization, including public `UnaccountedRealizedPair` / `UnaccountedRealizedPairError` types and JSON/report export support.
- Structured connectivity diagnostics for low-level fits and self-consistent active-set solves, covering unconstrained points, isolated points, connected components of candidate and active graphs, and whether relative offsets are identified by the data or only by gauge policy.
- Active-set path diagnostics via `result.path_summary` and richer per-iteration `history` rows, so downstream code can distinguish final disconnectedness from transient component splits or transient candidate-absent realized pairs during optimization.
- Repo-root notebook sources plus notebook-export / notebook-check tooling, distribution-content checks, and a one-shot `tools/release_check.py` helper for local publishability validation.

### Changed

- Disconnected standalone fits no longer inherit arbitrary anchor-order gauges: each effective component is centered to mean zero by default, or aligned to the regularization-reference mean when a zero-strength reference is supplied.
- Self-consistent active-set fitting now preserves offsets per connected component of the current active effective graph by aligning each component to the previous iterate, including the final recomputed fit returned to the user.
- `weights_to_radii(...)` and the fitting APIs now support an explicit `weight_shift=` gauge, while keeping `r_min=` as a backward-compatible convenience rather than the primary convention.
- Power-fit reports now serialize connectivity diagnostics, unaccounted realized pairs, realized-diagnostics warnings, and active-set path summaries through the plain-Python report helpers.
- The example notebooks now live in a repo-root `notebooks/` directory and are exported into generated docs pages, while `README.md` and docs deployment are checked for sync in CI.
- The package metadata now includes a convenience `pyvoro2[all]` extra for contributors who want the full optional notebook/docs/release-check stack.
- The optional planar `plot_tessellation(...)` helper now accepts `domain=` and `show_sites=` to match the published guide examples.

### Fixed

- Active-set reports now nest the final low-level fit against the final active constraint subset rather than the full candidate table.
- Periodic self-image boundaries are excluded from the new unaccounted-pair diagnostics, so wrong-shift reporting does not misclassify self-adjacencies as missing candidate pairs.

## [0.6.0] - 2026-03-16

### Added

- New `pyvoro2.planar` namespace with the first 2D public surface: `Box`, `RectangularCell`, `compute`, `locate`, `ghost_cells`, duplicate checking, edge-property annotation, and optional matplotlib visualization helpers.
- Vendored legacy Voro++ 2D backend is now wired into the build as a separate `_core2d` extension target.
- New planar edge-shift reconstruction helper and pre-wheel integration tests that skip cleanly until `_core2d` wheels are available.
- New planar tessellation diagnostics and strict validation helpers: `analyze_tessellation(...)` and `validate_tessellation(...)`.
- New planar normalization helpers: `normalize_vertices(...)`, `normalize_topology(...)`, and `validate_normalized_topology(...)`.
- New `pyvoro2.planar.PlanarComputeResult` for structured wrapper-level compute results carrying raw cells, optional tessellation diagnostics, and optional normalized outputs.
- `pyvoro2.powerfit` realized-boundary matching and self-consistent active-set refinement now support planar 2D domains in addition to the original 3D path.

### Changed

- `pyvoro2.planar.compute(...)` now supports wrapper-level tessellation diagnostics (`return_diagnostics=...`, `tessellation_check=...`) and structured normalization convenience (`normalize='vertices'|'topology'`, `return_result=True`), automatically computing temporary periodic edge shifts/geometry when needed and stripping the temporary fields back out of the raw returned cells unless they were explicitly requested.
- `tools/install_wheel_overlay.py` now understands both `_core` and `_core2d`, so the editable-style wheel-overlay workflow can carry planar support once new wheels are built.
- Package metadata, release notes, and top-level documentation now describe the frozen 0.6.0 release rather than the earlier development snapshot.
- `resolve_pair_bisector_constraints(...)` now accepts both planar (2D) and spatial (3D) point sets, with dimension-aware shift validation and nearest-image resolution.
- Power-fit reports now serialize both 2D and 3D tessellation diagnostics through a shared measure-oriented schema while preserving the existing area/volume-specific fields.

### Fixed

- Periodic 2D edge reconstruction now resolves hidden periodic adjacencies that the legacy backend can surface as negative neighbor ids, so fully periodic planar tessellations expose consistent neighbor/shift data to diagnostics and normalization utilities.

## [0.5.1] - 2026-03-15


### Added

- `tools/install_wheel_overlay.py` to support a wheel-core + repository-source
  development workflow, so the compiled extension can come from an installed
  wheel while Python imports resolve to `src/pyvoro2`.
- `DEV_PLAN.md` in the repository root with the planned 0.6.x refactoring and
  2D implementation roadmap, including the current decision to ship planar 2D
  against the existing dedicated 2D backend before considering a later
  `voro-dev` migration.

### Changed

- Public API validation and block-grid resolution are now routed through shared
  internal helpers (`_inputs.py`, `_domain_geometry.py`) so 3D wrappers and the
  power-fit layer no longer duplicate the same coercion and geometry logic.
- Project status metadata is now consistently marked as **beta** across the
  package metadata and top-level documentation.

### Fixed

- Power-fit input validation now rejects non-finite point coordinates,
  constraint values, confidence weights, and non-finite radius/weight
  conversion inputs.
- `resolve_pair_bisector_constraints(...)` now validates external `ids`
  consistently, including shape/length and uniqueness checks.
- The quadratic/analytic power-fit solver no longer crashes on zero-confidence
  constraints that would otherwise create singular gauge coupling.
- Empty resolved constraint sets now respect L2 regularization and return the
  regularization-only solution instead of silently dropping the reference.
- `fit_power_weights(...)` and the active-set driver now return the documented
  `numerical_failure` status for linear-algebra and non-finite-iterate failures
  instead of surfacing them as uncaught exceptions or misclassified active-set
  infeasibility.
- Triclinic nearest-image resolution now warns when a chosen image touches the
  `image_search` boundary, making the search-window sensitivity explicit for
  skewed periodic cells.

## [0.5.0] - 2026-03-14

### Added

- New `pyvoro2.powerfit` API for inverse power fitting from generic pairwise bisector constraints.
- Power-fitting results now export plain-Python record rows for downstream reporting and diagnostics.
- Hard infeasibility reporting is simplified around explicit contradiction witnesses.
- `resolve_pair_bisector_constraints(...)` as a reusable low-level constraint-resolution primitive.
- `fit_power_weights(...)` with configurable mismatch, hard feasibility, soft penalties, and explicit infeasibility reporting.
- `match_realized_pairs(...)` for purely geometric realized-face matching with optional tessellation diagnostics.
- `solve_self_consistent_power_weights(...)` for hysteretic active-set refinement driven by realized faces.
- Rich per-constraint diagnostics, marginal-pair reporting, and optional final tessellation diagnostics.

### Changed

- The inverse-fitting surface is now math-oriented and chemistry-agnostic.
- Documentation and examples now describe the unified power-fitting workflow.
- The 0.5.x objective-model scope is explicitly documented around the current built-in convex model family.

## [0.4.2] - 2026-03-04

### Changed

- Vendored Voro++: updated the vendored snapshot to include the upstream numeric robustness fix for
  power/Laguerre (radical) pruning (fixes rare cross-platform edge cases in fully periodic power
  tessellations).
- Removed the previously vendored local `nextafter`-based `max_radius` inflation patch (no longer needed).

## [0.4.1] - 2026-02-16

### Fixed

- Vendored Voro++: inflate the stored global `max_radius` by 1 ULP (via `nextafter`) in
  power/Laguerre mode to make radical pruning robust across platforms.
- Removed a Python-side workaround that recomputed fully periodic orthorhombic power tessellations
  via the periodic (triclinic) backend when periodic face-shift assignment failed.
- Updated documentation to reflect the patched vendored Voro++ snapshot.

## [0.4.0] - 2026-02-15

Initial public release.

pyvoro2 wraps **unmodified Voro++** and provides a Python-first interface for **3D Voronoi** and
**power/Laguerre (radical Voronoi)** tessellations, with practical utilities for periodic boundary
conditions and topology/graph workflows.

### Added

- Tessellation computation:
    - `compute(..., mode='standard')` for standard Voronoi tessellations.
    - `compute(..., mode='power')` for power/Laguerre tessellations (per-site radii).
- Domains (containers):
    - `Box`: finite axis-aligned bounding box.
    - `OrthorhombicCell`: axis-aligned cell with per-axis periodicity (useful for 1D/2D periodic
      systems such as wires and slabs).
    - `PeriodicCell`: fully periodic triclinic cell, including `PeriodicCell.from_params(...)` for
      Voro++ lower-triangular parameters.
- Periodic neighbor-image support:
    - `return_face_shifts=True` to annotate faces with `adjacent_shift=(na, nb, nc)` lattice-image
      indices (for `PeriodicCell` and periodic `OrthorhombicCell`).
- Point-query operations:
    - `locate(...)`: batched ownership queries via Voro++ `find_voronoi_cell`.
    - `ghost_cells(...)`: batched probe cells via Voro++ `compute_ghost_cell`.
- Pre-processing utilities:
    - `duplicate_check(...)` near-duplicate point detection (Python-side).
    - `compute(...)`, `locate(...)`, and `ghost_cells(...)` can optionally run the near-duplicate
      pre-check via `duplicate_check='raise'|'warn'`.
    - `PeriodicCell` performs validation of lattice vectors, including near-degeneracy
      detection (ill-conditioned bases warn; nearly degenerate cells raise).
    - Additional input validation: non-finite coordinates are rejected; user `ids` must be unique
      and non-negative; power-mode radii are required to be finite and non-negative.
- Post-processing utilities:
    - `analyze_tessellation(...)` sanity checks.
    - `validate_tessellation(...)` strict validation (raises on failure).
    - `annotate_face_properties(...)` helpers.
    - `normalize.*` helpers for reproducible periodic topology work.
    - `validate_normalized_topology(...)` strict validation for normalized topology.
- Inverse fitting utilities (`pyvoro2.inverse`) to fit power weights/radii from desired
  separating plane positions.
- Optional visualization helpers (`pyvoro2.viz3d`, extra `pyvoro2[viz]`) based on `py3Dmol`.
- Documentation site (MkDocs Material) with a narrative guide, API reference, and example notebooks.
- Test suite with deterministic unit tests, opt-in fuzz/property tests, and opt-in cross-checks
  against `pyvoro`.
