"""Small controlled corruptions of operation-local evidence and incidence."""
from dataclasses import replace

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2._internal import complex_assembly as assembly
from pyvoro2._internal import complex_input as provider
from pyvoro2._internal.boundary_attribution import attribute
from pyvoro2._internal.native_evidence import _ArraySnapshot
from pyvoro2.complex import _build_complex
from test_result_lifecycle import case


def split(d=3, periodic=False):
    api, domain, points = case(d, periodic)
    return api.compute(points, domain=domain, ids=[91, 4], contacts='reciprocal')


def build(table):
    measures = _ArraySnapshot.capture([.5 if g.computed else 0.
                                       for g in table._evidence.generators])
    return _build_complex(table._capture, table, measures)


def with_array(ev, index, values):
    arrays = list(ev._reference_arrays)
    arrays[index] = _ArraySnapshot.capture(values)
    return replace(ev, _reference_arrays=tuple(arrays))


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('fault', [
    'one', 'both', 'swapped', 'shift', 'inverse', 'order', 'label', 'wall'])
def test_partition_is_over_original_keys_and_pool_slots(d, fault):
    r = split(d)
    table = r.contacts
    a, b = [row for row in table if row.reciprocal is not None]
    rows = list(table)
    if fault in ('one', 'both'):
        rows.remove(a)
        if fault == 'both':
            rows.remove(b)
    elif fault == 'wall':
        w = next(row for row in rows if row.wall)
        rows[rows.index(w)] = replace(w, wall=replace(w.wall, coordinate=-5.))
    elif fault == 'shift':
        rows[rows.index(a)] = replace(a, anchor_shift=(1,)*d)
        rows[rows.index(b)] = replace(b, anchor_shift=(-1,)*d)
    elif fault == 'swapped':
        rows[rows.index(a)] = replace(a, adjacent_cell=91)
    elif fault == 'label':
        rows[rows.index(a)] = replace(a, native_label=-80)
    elif fault == 'order':
        for row in (a, b):
            slots = tuple(range(len(row.slot_map)))
            rows[rows.index(row)] = replace(row, slot_map=slots)
    else:
        rows[rows.index(a)] = replace(a, slot_map=a.slot_map[::-1])
    corrupt = replace(table, rows=tuple(rows))
    g = build(corrupt)
    assert not g.ok and g.issues[0].keys and g.issues[0].roles
    assert r.contacts is table and r.derive_complex().ok


def test_distinct_pairs_for_same_directed_interface_are_refused():
    table = split().contacts
    rows = list(table)
    gens = []
    for site, gen in zip(table._evidence.external_ids, table._evidence.generators):
        r = next(r for r in table.for_cell(site) if r.reciprocal)
        n = len(gen.boundaries)
        extra = replace(gen.boundaries[r.occurrence[1]], ordinal=n)
        gens.append(replace(gen, boundaries=gen.boundaries + (extra,)))
        rows.append(replace(r, occurrence=(site, n), reciprocal=(r.adjacent_cell, n)))
    ev = replace(table._evidence, generators=tuple(gens))
    capture = replace(table._capture, evidence=ev)
    table = replace(table, rows=tuple(rows), _capture=capture)
    assert table.is_complete(reference='anchor', slots=True)
    assert build(table).issues[0].code == 'duplicate_interface'


@pytest.mark.parametrize('d', [2, 3])
def test_coincident_modulo_active_lattice_and_missing_genuine_anchor(d):
    t = split(d, True).contacts
    for index in (3, 4):
        anchors = t._evidence.reference.anchors.copy()
        anchors[1] = anchors[0] + np.ones(d)
        ev = with_array(t._evidence, index, anchors if index == 3 else [True, False])
        altered = replace(t, _capture=replace(t._capture, evidence=ev))
        assert build(altered).issues[0].code == (
            'coincident_owners' if index == 3 else 'missing_anchor')


@pytest.mark.parametrize('d', [2, 3])
def test_unused_slot_and_unclassified_label(d):
    ev = split(d).contacts._evidence
    a, b = ev.generators
    changed = replace(a, local_vertices=a.local_vertices + ((0.,)*d,))
    table = attribute(replace(ev, generators=(changed, b)))
    assert table.is_complete(reference='anchor', slots=True)
    assert build(table).issues[0].code == 'unused_vertex'
    changed = replace(a, boundaries=(replace(a.boundaries[0], native_label=-88),
                                     *a.boundaries[1:]))
    g = build(attribute(replace(ev, generators=(changed, b))))
    assert not g.ok and any('unknown_label' in i.witness for i in g.issues)


def test_anchor_only_is_sufficient_and_foreign_table_is_an_error():
    t = split().contacts
    submitted = t._evidence.reference.submitted.copy()
    submitted[1, 0] += .125
    t = attribute(with_array(t._evidence, 0, submitted))
    assert not t.is_complete(reference='effective') and build(t).ok
    with pytest.raises(ValueError, match='capture'):
        _build_complex(t._capture, split().contacts, None)


def test_foreign_rows_cannot_supply_a_missing_slot_proof():
    args = dict(points=[[.25, .5, .5], [.75, .5, .5]],
                domain=pv.Box(((0., 1.),)*3), contacts='reciprocal')
    receiver = pv.compute(**args, contact_tol=2.)
    donor = pv.compute(**args, contact_tol=0.)
    refused = receiver.derive_complex()
    assert not refused.ok and all(i.code == 'ambiguous_slots' for i in refused.issues)
    assert donor.derive_complex().ok

    # Transplant only the intact reciprocal pair, leaving the capture in place.
    rows = tuple(donor.contacts[o.occurrence] if o.reciprocal else o
                 for o in receiver.contacts)
    from pyvoro2.result import _build_tessellation_result
    mixed = _build_tessellation_result(
        receiver._data, replace(receiver.contacts, rows=rows))
    key = next(o.occurrence for o in rows if o.reciprocal)
    with pytest.raises(ValueError, match='pool') as exc:
        mixed.derive_complex()
    assert str(key) in str(exc.value)
    assert mixed.complex is None


@pytest.mark.parametrize('sign,shift,code', [
    (1, (0, 1), 'translation_cycle'), (-1, (0, 0), 'orientation_cycle')])
def test_conflicting_relation_retains_original_cycle(sign, shift, code):
    a, b, c = (10, 0), (12, 0), (14, 0)
    relations = [(a, b, (1, 0), 1), (b, c, (-1, 0), 1), (c, a, shift, sign)]
    with pytest.raises(provider.Refusal) as exc:
        tuple(assembly._solve([c, b, a], relations, (0, 0), 'edge',
                              {10: 0, 12: 1, 14: 2}))
    issue, = exc.value.issues
    assert issue.code == code and set(issue.keys) == {a, b, c}
    assert issue.keys[0] == issue.keys[-1]
    assert issue.witness in ((0, 1), (0, -1)) if sign == 1 else issue.witness == -1


@pytest.mark.parametrize('d,rank', [(3, 1), (3, 2), (3, 3), (2, 2)])
def test_boundary_squared_distinguishes_translation_despite_id_cancellation(d, rank):
    t = split(d, True).contacts
    charts = provider.established(t._capture, t)
    layers = list(assembly.assemble(charts))
    layer = layers[rank]
    rows = list(layer.boundaries)
    first, *rest = rows[0]
    rows[0] = (first._replace(shift=(37, 1, -3)[:d]), *rest)
    layers[rank] = replace(layer, boundaries=tuple(rows))
    with pytest.raises(provider.Refusal) as exc:
        assembly._check_squared(layers, charts.site_ids)
    assert exc.value.issues[0].code == 'boundary_squared'
    if rank == d:
        assert exc.value.issues[0].keys == ((91,),)
    with pytest.raises(provider.Refusal) as exc:
        assembly._reconstruct(charts, layers)
    assert exc.value.issues[0].code == 'attachment_mismatch'
    if rank == d:
        assert exc.value.issues[0].keys == ((91,),)


def test_strict_polygons_and_disconnected_planar_cycles():
    # A collinear subdivision, a crossing and two disjoint triangles.
    for vertices, ends in [
        (((0, 0), (1, 0), (2, 0), (1, 1)), (1, 2, 3, 0)),
        (((0, 0), (1, 1), (0, 1), (1, 0)), (1, 2, 3, 0)),
        (((0, 0), (1, 0), (0, 1), (2, 0), (3, 0), (2, 1)), (1, 2, 0, 4, 5, 3)),
    ]:
        with pytest.raises(provider.Refusal):
            provider._planar_cycle(7, vertices, tuple(enumerate(ends)))


def test_spatial_strict_support_and_link_even_when_euler_passes():
    # All consecutive turns of the pentagram agree, but a chord crosses.
    ring = ((0, 0, 0), (3, 0, 0), (4, 3, 0), (2, 4, 0), (0, 3, 0))
    flat = ((0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0))
    for polygon in (ring[::2] + ring[1::2], flat):
        with pytest.raises(provider.Refusal) as exc:
            provider._strict_face((7, 0), polygon[::-1], (0, 0, 1))
        assert exc.value.issues[0].code == 'non_strict_polygon'

    # Two octahedral surfaces share both poles. V=10, E=24, F=16,
    # connected and opposite edge uses, but two cycles in each polar link.
    faces = []
    for k in (2, 6):
        ring = list(range(k, k+4))
        for i, j in zip(ring, ring[1:] + ring[:1]):
            faces.extend(((0, i, j), (1, j, i)))
    with pytest.raises(provider.Refusal) as exc:
        provider._check_shell(7, 10, faces)
    assert exc.value.issues[0].code == 'invalid_link'


def test_unequal_subdivision_breaks_reciprocity_without_changing_directed_validity():
    ev = split().contacts._evidence
    a, b = ev.generators
    interior = next(f for f in a.boundaries if f.native_label == 1)
    i, j, *rest = interior.vertices
    v = tuple((x+y)/2 for x, y in zip(a.local_vertices[i], a.local_vertices[j]))
    face = replace(interior, vertices=(i, len(a.local_vertices), j, *rest))
    a = replace(a, local_vertices=(*a.local_vertices, v),
                boundaries=tuple(face if f == interior else f for f in a.boundaries))
    table = attribute(replace(ev, generators=(a, b)))
    assert table.is_complete(reference='anchor')
    assert not table.is_complete(reference='anchor', slots=True)
    assert build(table).status == 'refused'


def test_inverse_cyclic_maps_must_match_the_selected_observed_slots():
    t = split().contacts
    rows = []
    for row in t:
        if row.reciprocal is not None:
            # Rotating both reversed maps leaves inverse bijections but
            # sends each corner of the common square to a different one.
            row = replace(row, slot_map=row.slot_map[1:] + row.slot_map[:1])
        rows.append(row)
    corrupt = replace(t, rows=tuple(rows))
    assert corrupt.is_complete(reference='anchor', slots=True)
    assert build(corrupt).issues[0].code == 'invalid_slots'


def test_known_incomplete_rows_cannot_supply_a_partition():
    t = split().contacts
    row = next(r for r in t if r.reciprocal)
    broken = replace(row, issues=('reciprocal_incomplete',))
    table = replace(t, rows=tuple(broken if r is row else r for r in t))
    assert build(table).issues[0].witness == broken.issues


def test_native_empty_site_can_share_a_computed_anchor():
    r = pv.compute([[.25, .5, .5], [.75, .5, .5]], domain=pv.Box(((0., 1.),)*3),
                   mode='power', radii=[1., 2.], contacts='reciprocal')
    ev = with_array(r.contacts._evidence, 3, [[.75, .5, .5]]*2)
    g = build(attribute(ev))
    assert g.ok and g.cells.by_id(0).is_empty and len(g.cells) == 2
    assert g.cells[0].anchor == g.cells[1].anchor and not g.cells[1].is_empty
