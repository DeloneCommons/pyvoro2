# Common tessellation result

`TessellationResult` is the shared structured data contract for spatial and
planar tessellations. Both public `compute()` functions return it by default;
`output='result'` selects it explicitly. `output='cells'` is the supported
explicit low-level route for raw cell dictionaries and, when requested, the
raw diagnostics tuple.

Structured output is always one object. Diagnostics computed because of
`return_diagnostics=True` or `tessellation_check` are stored in
`tessellation_diagnostics`. Planar normalized objects are stored in
`normalized_vertices` and `normalized_topology`.

Direct construction is provisional. It validates documented ID, measure,
empty-state, representation, and capability metadata, including the exact
weight/shift-to-radius relationship for weight-first power input. Normal
application code should obtain results from `compute(...)`; the complete
cross-field direct-construction contract may still be refined before 1.0.
Construction does not normalize arbitrary hand-written backend-style
dictionaries, recompute derived geometry, or geometrically verify the records.
The aligned measure and empty-state arrays are snapshots: later mutation of the
shared raw dictionaries does not update those arrays, while boundary access
revalidates mutable boundary records against the snapshot before returning
them. Empty cells always expose empty boundary collections; adding edge or face
records to a shared empty raw cell makes boundary access raise. Deep copies and
same-version pickle round trips retain the read-only aligned-array and
capability contracts without reinterpreting later permitted raw-record
mutation. Pickles are not promised to restore across arbitrary pyvoro2
versions.

The provisional `global_vertices` and `global_edges` conveniences forward to
available normalized planar objects.

::: pyvoro2.result.TessellationResult
:::

## Observed incidence

The provisional `complex` field holds an [ObservedComplex](complex.md)
or `None`. Use `complex="established"` on either compute function or
`derive_complex(*, source="established")` on a captured result. Derivation
publishes reciprocal contacts first, then a completed assembly or refusal.
The constructor does not take this field. Captured results retain an immutable
snapshot of native cell measures for deferred use, independent of public
array headers and raw dictionaries.
On successful assembly `result.complex.cells[i]` follows the same input row as
`result.ids[i]` and `result.empty_mask[i]`. The raw `result.cells` list retains
its own ordering and `include_empty` behavior.

## Observed-boundary attribution

::: pyvoro2.contacts


## Contact products

The common `TessellationResult.derive_contacts(product=None, *, measures=False)`
publishes and returns the current cumulative immutable `BoundaryAttribution`.
The frozen result protects all fields from user reassignment; upgrades replace
only the table and selections of attached planar normalized wrappers, reusing
geometry and mappings. Earlier tables/views are unchanged. Table derivation is
detached. Satisfied requests return the current object, including partial attempts.
`has_contact_evidence` tests capture presence; `require_contacts` only checks table
availability and `has_contacts` includes measures-only tables. Raw captured
boundaries expose `native_label` and `occurrence` for joins, without derived
adjacency fields. Callers serialize upgrades; shallow copies fork publication
while sharing raw cells and immutable evidence. Constructors require identical
capture association, including for empty results.
See [product selection, coverage and migration](../guide/periodic-contacts.md).
