# Development plans

Development plans connect the long-term [roadmap](../../project/roadmap.md) to
concrete GitHub issues. A plan defines the outcome, boundaries, dependencies,
validation, and release gates for one release or substantial workstream.

Plans are not daily task trackers. Current progress belongs in GitHub issues and
milestones.

## Current plans

The operational reboot under [issue #120](https://github.com/DeloneCommons/pyvoro2/issues/120)
and [ADR 0027](../decisions/0027-v0.9-reboot-from-v0.8.md) has completed its
bootstrap, historical knowledge migration and branch cutover. Subsequent work
remains v0.8-based; no future release scope or qualification has been fixed.

Published v0.8.0 is the source baseline. The completed
[v0.8 technical-maintenance plan](archive/v0.8.md),
[v0.8 remediation plan](archive/v0.8-remediation.md), and
[v0.7 stabilization plan](archive/v0.7.md) remain archived history.

The former v0.9 attempt is preserved at the protected archive named in ADR
0027. Its Checkpoint C remains pending/unaccepted, and pre-Phase-D recovery,
WP12, and WP13 remain unfinished. Its plans and ADRs 0018–0026 are not active
reboot authority. The [historical knowledge guide](../reboot/index.md) maps
their capabilities, acceptance boundaries, evidence and unreviewed adoption
candidates. It is a reading resource, not a replacement release plan.

ADR 0017's future v0.9/1.0/v1.1/v1.2 sequence is superseded without reviving
ADR 0006's earlier sequence. Prescribed measures and mixed inversion are
possible research candidates only, with no implementation, API, architectural
relationship, release target, or pre-1.0 inclusion approved. Promotion requires
separate mathematical analysis, representative use cases, validation strategy,
and maintainer approval.

## Draft workstreams

- [Functional research and implementation sequencing](functional-sequencing.md)
  — Revision 0.12 records completed G0/P0 research and acceptance of F1-A,
  bounded F2-A1/A2, both G1a packages, G1p-P2/P1/P3 and the result lifecycle (#187).
  The selected shared-contact performance campaign is complete. The
  [G1b contract](../g1b-observed-complex.md) is selected for common 2D/3D
  assembly with established input first. The implementation under #190
  awaits independent acceptance. Revisit #188 after G1b acceptance.
  Prefer separately scoped native lineage after G1b and before realization-heavy
  inverse development; [#182](https://github.com/DeloneCommons/pyvoro2/issues/182)
  remains open, with production scope and API unapproved. Concrete I0 correctness
  and algebraic I1 work remain technically independent. Actual dependencies remain explicit;
  confirmed correctness defects can be reprioritized. **Not** an activated
  v0.9 release scope or approval to implement every candidate.
  [ADR 0028](../decisions/0028-upstream-voro-vendor-policy.md) governs the
  transitional Voro++ patch-triage policy.
- [Documentation refresh](documentation-refresh.md) — **Draft** workstream with agreed initial DOC-W1–W4 (README, Zensical, navigation, landing page), an evolving intermediate backlog, and reserved DOC-W99 for the final audit. It is not an activated v0.9 release plan or gate. The [maintainer-review notebook](https://github.com/DeloneCommons/pyvoro2/tree/dev/notes/maintainer-review) holds research and candidate details.

## Plan lifecycle

- **Draft** — scope and design are being reviewed, or activation mechanics remain.
- **Active** — approved for implementation and linked to a milestone.
- **Completed** — final release source approved, outcome recorded, and moved to the archive; external publication checks may remain in a versioned release checklist.
- **Superseded** — replaced by another named plan.

See [Development workflow](../development-workflow.md) for the complete process.

## Starting a plan

1. Copy the [plan template](template.md).
2. Use a version or descriptive workstream name.
3. Define outcome, scope, non-goals, decisions, work packages, validation, and
   release acceptance criteria.
4. Review the draft before creating the full issue set.
5. Activate it only after explicit maintainer approval and milestone linkage.

## Archive

Completed and superseded plans are kept in the [plan archive](archive/index.md),
under **Historical records → Completed release plans** in the navigation.
They complement the changelog by preserving intent, dependencies, decisions,
and deferrals.
