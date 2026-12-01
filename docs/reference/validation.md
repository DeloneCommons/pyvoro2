# Validation

`validate_tessellation(level='strict')` raises exactly when the completed
`TessellationDiagnostics.ok` is false. `require_reciprocity=False` still
inspects periodic reciprocity but reports missing shifts as info and
orphan/mismatched faces as warnings.

## Normalization validation

`validate_normalized_topology(normalized, domain, level='strict')` checks local
vertex ID/shift metadata, consumed attribution and, for `NormalizedTopology`,
the mapping of each local face to its assigned global face. Contradictions are
errors. Coherent separate reciprocal representations are allowed. The normalizer
still performs its exact finite-reconstruction check against its requested
`tol`; this validator does not replay that tolerance check or certify arbitrary
mutations of every stored field.

The following existing options now default to **False**:

| Option | Explicitly requested check |
|---|---|
| `check_vertex_face_shift=True` | Shared vertex ID/image multisets transported by the anchor shift across verified reciprocal occurrences |
| `check_face_vertex_sets=True` | Equal vertex ID multisets across verified reciprocal occurrences |
| `check_incidence=True` | Minimum image-qualified cell incidence in fully periodic topology without walls |

Missing shared IDs or unavailable verified reciprocity are errors only when
the corresponding shared check is selected. Those findings report an unmet
requirement, not a contradiction in the local finite representation. Equal
contact keys alone never establish an occurrence pairing. Multiple images of
one global vertex ID are legitimate and counted separately for transport and
incidence. Vertex-set mismatch counts count each reciprocal face pair once;
shift mismatch counts count unmatched vertex images across directed occurrences.

Unchecked or inapplicable counts and `ok_*` subchecks are `None`, including checks
skipped after an invalid representation is found. Checked shared subchecks are
`False` when correspondence is unavailable, even if the numeric mismatch count
is zero; inspect `RECIPROCAL_BOUNDARY_UNAVAILABLE`. `INVALID_NORMALIZED_REPRESENTATION`
identifies an internal mapping/consumed-evidence error. `ok` means no error-level
issue under the selected checks. `level='strict'` raises exactly when `ok` is
false; it does not enable additional checks. Warning-only Euler/incidence
findings remain nonfatal even when their descriptive subcheck is false.
`check_euler=True` remains the default. Example limits never suppress findings.

Neither ordinary validation nor these optional checks establishes a globally
coherent periodic complex, G1b incidence, equivalence or winding. See the
[normalization examples and migration](../guide/periodic-contacts.md#normalization-validation).

::: pyvoro2.validation
:::
