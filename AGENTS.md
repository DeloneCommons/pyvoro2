# Agent entry point

## Establish scope

- Check the current branch, base commit, linked issue, and approved task scope.
  The protected reboot integration branch is `dev`, restarted from published
  v0.8.0. `main` remains the published baseline; the former v0.9 attempt is
  frozen under `legacy/v0.9-attempt-2026-10-08` and the protected archive tag.
- Read [ADR 0027](docs/development/decisions/0027-v0.9-reboot-from-v0.8.md),
  the applicable decision records, and any approved plan before editing.
  Source and tests describe implemented behavior; approved decisions describe
  authorized changes. A proposal or historical implementation is not approval.
- Preserve v0.8 behavior unless the task explicitly changes it. Historical
  ADRs 0018–0026 and the former v0.9 release sequence do not govern the reboot.
  [ADR 0029](docs/development/decisions/0029-image-qualified-geometry-and-optional-global-complex.md)
  selects the geometry-layering direction; [ADR 0035](docs/development/decisions/0035-unified-observed-boundary-attribution.md)
  selects the G1a design. Both packages, including the final consumer and
  validator corrections, are independently accepted and integrated through
  PRs #174/#175. P2 is accepted at `27d4b7a`. P1 (ADR 0036/#179) was
  independently accepted at `9a111307`; final PR #180 HEAD `e2352632` adds
  only the minor container-compatibility correction and focused tests, and
  squash `5b34f8f0` integrates it. Historical evidence retains its original pins.
- P3 is independently accepted at `9fd17c197532b7958b9681f744a0dbe8b61c90c0`
  (tree `fa7bd6b6d03ae514bf65642c07051d0bf59125e3`) and integrated through
  PR #184 as `3cfbb945879427945c24edaa2a53fa69f579abff`. The
  [acceptance report and evidence](https://github.com/DeloneCommons/pyvoro2/pull/184#issuecomment-7562745932)
  record no Blocking, Important or Minor production findings. Issue #181 is
  closed; the selected shared-contact performance campaign is complete. Do not
  select another optimization package from the completed D1 research.
- G1b-D0 admission research is complete. The selected direction is
  established-input G1b first, with one common initial 2D/3D assembly architecture and a clean
  input boundary for a later native-origin provider. See ADR 0029's dated
  disposition and [sequencing revision 0.10](docs/development/plans/functional-sequencing.md#g1b-d0-completed-admission-research-and-selected-direction).
  Detailed public result, metric and failure-policy choices and the implementation
  issue remain unapproved. [Proposal #182](https://github.com/DeloneCommons/pyvoro2/issues/182)
  remains open: prefer separately scoped native-lineage implementation after G1b
  and before realization-heavy inverse development. Concrete I0 correctness and
  algebraic I1 work remain technically independent; native lineage is no mandatory
  dependency of G1b or any inverse track. No production G1b/native-lineage work,
  release scope or milestone is authorized by this documentation disposition.
- Issue #186 authorizes the bounded Python-only result lifecycle correction
  before G1b. Result derivation publishes cumulative immutable tables; table
  derivation stays detached. Captured structured cells use occurrence joins,
  with fixed projections only on raw-only diagnostic and inverse-cell returns.
  Normalized wrappers own selection. Follow ADR 0036's dated supersession;
  this implementation awaits independent acceptance. No G1b, native lineage,
  new optimization campaign or release scope is activated.
- Before v0.9.0 publication, make justified, approved API changes directly;
  do not add compatibility-only layers or redundant safeguards/algorithms.
  See ADR 0035 and the API lifecycle. Existing scientific and native-safety
  requirements remain in force; document intentional changes and migration.
- Escalate unresolved architectural/public-API choices, new mandatory
  dependencies, or scope contradictions; do not hide them in implementation.

## Implement and validate

- Prefer focused changes and regression tests. For numerical correctness,
  prefer independent analytic or mathematical oracles over implementation
  self-consistency alone. Do not silently accept unexplained numerical changes.
- Preserve external site IDs, periodic-image meaning, units, and public
  semantics unless an approved contract explicitly changes them.
- Use the standard editable setup: `python -m pip install -e ".[dev]"`.
  Start with a focused test, then broaden validation as appropriate; native
  geometry tests still require compiled extensions. See the
  [development workflow](docs/development/development-workflow.md).
- Do not repeatedly launch broader CI after a deterministic local failure is
  established. Resolve the cause or report the blocker and stop that test family.
- Maintain `README.md` independently as the GitHub/PyPI introduction and
  `docs/index.md` as the site landing page. Keep their claims consistent;
  mechanical synchronization is not required. Edit source notebooks, then
  follow the execution and export process in [CONTRIBUTING.md](CONTRIBUTING.md)
  to keep `notebooks/*.ipynb` and `docs/notebooks/*.md` synchronized.
- Report actual commands, outcomes, skips, and environment limitations. Local
  checks do not establish remote CI success or maintainer acceptance.

## Keep authority understandable

Use existing issues, tests, documentation, and changelog entries; avoid extra
plans, handoffs, and status artifacts when they add no necessary information.
Keep implemented behavior, approved work, historical evidence, and research
candidates distinct. Do not mark a decision, checkpoint, or release accepted
without explicit maintainer authority.

Detailed guidance:

- [Architecture and repository responsibilities](docs/development/architecture.md)
- [API lifecycle](docs/development/api-lifecycle.md) and
  [v0.8 API inventory](docs/development/api-inventory.md)
- [Development workflow](docs/development/development-workflow.md)
- [Documentation conventions](docs/development/documentation-conventions.md)
- [Plans](docs/development/plans/index.md) and
  [roadmap](docs/project/roadmap.md)
