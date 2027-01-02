# 0015 — Atomic separator active-set final state

- **Status:** Accepted
- **Date:** 2026-08-15
- **Related issue:** [#43 — Make the separator active-set final state atomic and self-consistent](https://github.com/DeloneCommons/pyvoro2/issues/43)
- **Related plan:** [v0.8 remediation execution plan](../plans/archive/v0.8-remediation.md)
- **Depends on:** [ADR 0014](0014-separator-observation-and-source-identity.md)

## Context

The experimental separator active-set solver evaluates a sequence of weighted
states, stops for an outer-loop reason, and then refits the accepted active
subset. Before R7, a post-loop refit without weights could be combined with the
realization from the preceding outer evaluation and synthetic NaN candidate
diagnostics. A numerical final refit also replaced an already established
outer stop reason. The returned mask, fit, geometry, records, and termination
could therefore describe different state generations even though ADR 0014
correctly associated them with the same source observations.

Observation identity alone cannot prove weight-state identity. The active
result needs one atomic assembly boundary that consumes ADR 0014 provenance
and distinguishes historical path evidence from final weights-dependent data.

## Decision

### One private accepted state

Every return from `solve_self_consistent_power_weights(...)` is constructed
through one private accepted-state representation. Its private origin records:

- the full candidate observation/source identity from ADR 0014;
- the ordered active row IDs and exact active mask;
- the accepted outer iteration; and
- whether the state was created by an outer failure or a post-loop final refit.

The accepted state validates that the final fit originates from exactly
`constraints.subset(active_mask)`. Candidate realization and diagnostics, when
present, originate from the full candidate observations. Their active mask,
row IDs, realization arrays, final weights, and optional tessellation
diagnostics must agree before the public result is built. Active reports
reconstitute and validate the same private state from the public result before
serialization.

This consumes the ADR 0014 association and row-ID helpers. It adds no UUID,
public state fingerprint, or alternative source identity.

### Model selection ([#224](https://github.com/DeloneCommons/pyvoro2/issues/224))

Bind the full candidate model before the loop. Check the requested method
against all candidates, including those absent from the initial mask.
At each fit and the mandatory refit, project the current mask from that
owner in local order. Site strengths and references always follow the
complete input point order. Build the coupling components and hard
contradiction graph only for the selected problem. Use that same problem
for the fixed solve, optional alignment and outgoing candidate checks.

The fixed result retains its selected model on every exit. The path
summary binds the full model to the accepted state even without detailed
history. Reconstruction verifies the selected terms by value, including
their order, disabled parameters and both site fields. A history step keeps
only a compact association with the full model. A selected fit cannot
be substituted from a different model with equal weights and cost.
A positive-strength penalty still couples its endpoints at zero cost.
Switching back to a purely quadratic component restores the required
final objective-gap check. A zero-L2 alignment must preserve exact
contrasts throughout each coupled component.

For [#253](https://github.com/DeloneCommons/pyvoro2/issues/253), project
every vector endpoint and strength of each boundary penalty from the
full candidate model. Retain scalar inputs, shape parameters, units and
declaration order through empty selections, re-entry and refits. Check
the selected projection even on rows with zero strength or a failed refit.

### Site strengths ([#242](https://github.com/DeloneCommons/pyvoro2/issues/242))

Use the same loop and accepted state with scalar or vector L2 strength
in the squared-loss family. Strengths and references alone need no explicit
`bind(obs)`. Check the source, exact IDs and both site vectors before the first
fit. Keep the complete site parameters through every selection, including
the empty mask and later re-entry. Verify the full and nested models in
[v5 reports](0014-separator-observation-and-source-identity.md) against the
actual final selection even when the refit fails or history is absent.
A constant vector keeps its form. An omitted reference remains distinct
from an explicit vector of zeros.

Recompute both graphs on the fitted mask. Positive-confidence data
identify relative offsets when connected. With disconnected data, L2
determines all offsets only if every data component, including every
isolate, has an anchor. Hard conditions and flat penalties alone provide
no such guarantee.

For alignment, also include applicable hard rows and enabled penalties,
even at zero cost. One positive site strength protects the entire coupled
component. First enforce the standalone convention of
[ADR 0007](0007-separator-objective-contract.md) on the selected fit.
Only free components may then move toward their previous evaluated mean.
A free isolate takes its previous weight directly. For a larger block
use the uniform translation calculation from ADR 0007, with the previous
weights as the target. Rounding the translation separately can erase
that mean when a newly free block has extreme disabled references.

Require every exact contrast to survive the proposed translation. This
preserves the original pure objective and its C1 proof on that block.
Anchored blocks retain their certified weights. A change of selection
requires a fresh fit and fresh checks, including where a dropped term
restores purity. Rebuild predictions and recheck the original hard rows
after an optional final shift. If it invalidates a successful refit, keep
the unshifted refit and its warning.

### Outer stop and final inner status remain separate

`SelfConsistentPowerFitResult.termination` remains the outer-loop stop reason.
A failure confined to the post-loop final refit does not replace an established
`self_consistent`, `cycle_detected`, or `max_outer_iter` stop.

`result.fit.status` and `result.fit.converged` describe the final accepted
inner fit/refit. `result.converged` remains true exactly when the outer
termination is `self_consistent`. The computed property
`final_refit_converged` exposes `bool(result.fit.converged)` without changing
either meaning.

### Available and unavailable final layers

A final `optimal` or `max_iter` fit with complete finite weights and backend
radii is available. Existing certified zero-L2 gauge alignment may be applied,
after which the fit is rebuilt and all candidate predictions, residuals,
realization, diagnostics, summaries, marginal state, and requested
tessellation diagnostics are recomputed from that exact final vector. A
weighted `max_iter` fit remains non-converged at the inner layer.

When the final fit has no usable weights, the fit and active subset remain, but
these weights-dependent result fields are `None`:

```text
realized
diagnostics
rms_residual_all
max_residual_all
tessellation_diagnostics
```

The corresponding `final_realization`, `candidate_diagnostics`, and
`to_records()` views also return `None`. Path history, path summary,
connectivity, warnings, cycle metadata, and path-derived marginal indices
remain available. No earlier realization is reused and no NaN diagnostic row
is fabricated.

`final_state_available` is true exactly for a coherent available state.
`final_state_unavailable_reason` is `None` when available and otherwise is the
existing final `fit.status`. No second failure vocabulary or stored public
availability field is introduced.

A fit claiming a weighted status without a complete finite weight/radius
vector is normalized to the existing structured `numerical_failure` boundary
where safe. Other inconsistent combinations fail clearly rather than producing
a misleading active result.

### Numerical availability under [#217](https://github.com/DeloneCommons/pyvoro2/issues/217)

Classify each diagnostic under [ADR 0007](0007-separator-objective-contract.md).
An unavailable row value or summary preserves an otherwise usable final
state. Use the final accepted weights for both candidate and selected
calculations. Match repeated columns by the selected row IDs. Recompute
each summary with its own row count, including zero-confidence rows.

For requested history, record each summary and reason at the actual
evaluation after alignment, any radius fallback and relaxation. Retain
the source, step, scalar fields and compact associations with the fitted,
realized and post-toggle masks and evaluated weights. A digest covers
these associations in evaluation order. The outer loop stores no extra
weight trajectory. A mandatory refit creates no history row. If it fails,
keep history and source-only diagnostics and leave every weights-dependent
final layer absent.

The producer binds this ordered path to the terminal mask, counts, refit,
weights and geometry through the path summary. This binding also covers
runs without detailed history. Realization records the actual backend
radii and matching output, including unobserved pairs. Two fits can have
the same observed boundary length and different unobserved lengths.
Reconstruction checks these associations by value, even when the fields
were serialized independently. It never requires the final refit to equal
the last relaxed evaluation.

### Active report availability

Use the v5 envelope in [ADR 0014](0014-separator-observation-and-source-identity.md)
for the active report and both nested reports. Keep
`kind="self_consistent_power_fit"` and the state-level availability block.
Retain the full `model`, accepted Boolean `active_mask` and projected
`fit.model`, including when history and final weights are absent. The
selection applies only to the observation axis. The nested site axis
must match the full model in input order.

```json
"availability": {
  "weights": true,
  "realization": true,
  "records": true,
  "reason": null
}
```

All three flags are false for an unavailable state and `reason` is the final
fit status. The nested fit report remains present. Unavailable realization,
candidate diagnostics, marginal records, tessellation diagnostics, and final
realization/residual summary values are JSON null. The active summary retains
the outer stop while the nested fit retains the final inner status and
convergence.

Numerical reasons in the active report cover its own model diagnostics
and final summaries.
Candidate, marginal and history records and the nested fit each have local
paths. A failed refit leaves no numerical marker for a missing final summary.

Every active report, including a no-weights failure, round-trips exactly
through strict JSON with no NaN or infinity.

### Algorithm boundary

This decision changes final-state assembly, not the active-set algorithm. It
does not change hysteresis, add/drop rules, cycle detection, relaxation,
weight-step termination, connectivity policy, gauge-alignment certification,
the fixed-row objective, or solver mathematics. Positive-L2 components remain
ineligible for final gauge alignment. The outer loop remains experimental and
has no new global-convergence claim.

## Consequences

- Callers can distinguish outer self-consistency from final inner convergence.
- A no-weights result is inspectable and serializable without implying that
  final geometry exists.
- Existing successful field names remain. A diagnostic null can be a
  numerical range exit or structural absence. Only the former has a local
  reason.
- Active report consumers must accept the additive `availability` block and
  JSON null in unavailable weights-dependent sections.
- ADR 0014 provenance remains the only observation/source identity system.

## Alternatives considered

### Reuse the last successful realization

Rejected. Source identity can match while the accepted weight vector or active
mask differs, so the result would still mix state generations.

### Fabricate empty geometry and NaN records

Rejected. This presents unavailable geometry as computed data and violates the
strict finite-JSON report contract.

### Replace the outer stop with the final fit status

Rejected. Outer-loop termination and fixed-fit termination answer different
questions and both are needed for diagnosis.

### Add a public state ID or new failure reason vocabulary

Rejected. Private ADR 0014 identity plus invariant checks are sufficient, and
the existing final fit status already states why weights are unavailable.
