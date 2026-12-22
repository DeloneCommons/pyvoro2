"""Owner-sized retention, publication, partial identity and checked joins."""
from copy import copy, deepcopy
from dataclasses import replace
import gc
import pickle
from types import FunctionType, ModuleType

import numpy as np
import pytest

import pyvoro2 as pv
import pyvoro2.complex as views
import pyvoro2.result as results
from pyvoro2 import _local
from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal.native_evidence import _ArraySnapshot
from test_local_views import api, magnitude, pair, sides, unit


def roundtrip(value):
    return pickle.loads(pickle.dumps(value))


def finite(d, **kwargs):
    return api(d)._compute_typed([[x]+[.5]*(d-1) for x in (.25, .75)],
                                 domain=unit(d), ids=[91, 4], **kwargs)


def unexpected(*args, **kwargs):
    pytest.fail('unexpected geometry, attribution or assembly work')


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('start', [{}, {'contacts': 'retain'},
                                   {'boundary_measures': True}])
def test_properties_and_availability_never_do_product_work(d, start, monkeypatch):
    r = pair(d, **start)
    before = r.contacts
    monkeypatch.setattr(api(d), '_require_core2d' if d == 2 else '_require_core',
                        unexpected)
    monkeypatch.setattr(engine, 'attribute', unexpected)
    monkeypatch.setattr(views, 'assemble', unexpected)
    for c in r.cells:
        assert c.centroid and c.vertices and c.adjacency
        for side in sides(c):
            assert side.normal and side.centroid and magnitude(side) > 0
            assert side.neighbor_status == 'not_requested'
            if before is None:
                assert side.contact is None
            else:
                assert side.contact is before[side.occurrence]
                assert side.contact.measure == magnitude(side)
            for name in ('neighbor_id', 'neighbor_index', 'anchor_shift',
                         'effective_shift', 'wall'):
                with pytest.raises(ValueError, match='contacts="identity"'):
                    getattr(side, name)
    assert r.contacts is before and r.complex is None


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('start, product', [
    ({'contacts': 'retain'}, 'identity'),
    ({'boundary_measures': True}, 'identity'),
    ({'contacts': 'identity'}, 'reciprocal'),
])
@pytest.mark.parametrize('copy_first', [True, False])
def test_sequence_copy_keeps_both_owners_current(d, start, product, copy_first):
    r = finite(d, **start)
    alias = copy(r.cells)
    first, second = (alias, r.cells) if copy_first else (r.cells, alias)
    cached = sides(second[1])
    if product == 'reciprocal':
        assert r.derive_complex().ok
    else:
        r.derive_contacts(product)
    table = r.require_contacts()

    # A first read through either sequence must use the published selection.
    owner = first[0]
    assert second.by_id(91) is owner
    assert r.derive_contacts(product) is table
    current = sides(r.cells[0])
    for side in cached + current:
        assert side.contact is table[side.occurrence]
    neighbor, = (s for s in current if s.neighbor_status == 'neighbor')
    assert neighbor.neighbor_index == 1 and neighbor.neighbor_id == 4
    if product == 'reciprocal':
        assert neighbor.contact.reciprocal is not None
    walls = [s for s in current if s.neighbor_status == 'wall']
    assert len(walls) == 2*d - 1
    assert all(s.wall is not None and s.neighbor_id is None for s in walls)
    assert alias is r.cells


@pytest.mark.parametrize('d', [2, 3])
def test_saved_sides_cumulative_products_and_shallow_forks(d, monkeypatch):
    r = pair(d, boundary_measures=True)
    old = r.contacts
    alias = r
    fork = copy(r)
    first, *rest = sides(r.cells.by_id(37))
    prior = first.contact
    separately = copy(first)
    shallow_owner = copy(first.owner)
    detached = old.derive_contacts('identity')
    assert first.contact is prior and r.contacts is fork.contacts is old
    earlier = alias.derive_contacts('identity')
    assert earlier.rows == detached.rows
    assert prior is old[first.occurrence] and prior.adjacent_cell is None
    assert earlier is r.contacts and first.contact is earlier[first.occurrence]
    assert all(f.neighbor_status == 'neighbor' for f in rest)
    assert separately.contact is sides(shallow_owner)[0].contact is prior
    assert sides(fork.cells[0])[0].contact is prior
    assert separately.neighbor_status == 'not_requested'
    assert earlier.products == {'measures', 'identity'}
    newer = r.derive_contacts('reciprocal')
    assert r.derive_contacts('identity') is newer
    assert earlier[first.occurrence].reciprocal is None
    assert first.contact is newer[first.occurrence] and first.contact.reciprocal
    assert fork.contacts is old
    g = fork.derive_complex()
    assert g._boundary_for(first) == g.boundary_for(first.occurrence)
    assert r.complex is None and r.contacts is newer
    assert fork.contacts is not newer and fork.contacts.rows == newer.rows
    with monkeypatch.context() as m:
        m.setattr(engine, 'attribute', unexpected)
        assert r.derive_contacts(measures=True) is newer
        assert r.derive_complex().ok
        assert r.derive_complex() is r.complex
    assert copy(r).complex is r.complex


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('copier', [deepcopy, roundtrip])
def test_joint_copy_preserves_associations_with_fresh_provenance(d, copier):
    r = pair(d, contacts='identity')
    cell = r.cells[0]
    side = sides(cell)[0]
    prior = side.contact
    clone, previous, c, other = copier((r, prior, cell, side))
    assert other.contact is previous and previous == prior and previous is not prior
    assert other.owner is c is clone.cells[0]
    g = clone.derive_complex()
    assert other.contact is clone.contacts[side.occurrence]
    assert prior is side.contact and r.complex is None
    with pytest.raises(ValueError, match='operation'):
        g._boundary_for(side)
    assert g._boundary_for(other) == g.boundary_for(side.occurrence)
    image = g.cells[0]
    new, graph, local, global_cell = copier((clone, g, other, image))
    assert new.complex is graph and global_cell == graph.cells[0]
    assert new.cells[0] is local.owner
    assert global_cell._observation(graph._boundary_for(local)).key == side.occurrence
    with pytest.raises(ValueError, match='operation'):
        graph._boundary_for(other)
    separate = copier(local)
    assert separate.neighbor_id == local.neighbor_id
    with pytest.raises(ValueError, match='operation'):
        graph._boundary_for(separate)
    assert new.derive_contacts(measures=True) is new.contacts
    assert local.contact.measure == magnitude(local)
    assert separate.contact.measure is None
    assert not new.anchors.flags.writeable and not new.site_shifts.flags.writeable


@pytest.mark.parametrize('failure', ['select', 'wrappers', 'assembly'])
def test_publication_staging_and_assembly_failure(monkeypatch, failure):
    r = pair(2, normalize='topology')
    nv, nt, old = r.normalized_vertices, r.normalized_topology, r.contacts
    saved = [side for c in r.cells for side in c.edges]
    assert all(s.contact is old[s.occurrence] for s in saved)
    assert nv._contacts is nt._contacts is old
    calls = []
    obj, name = {'select': (_local, '_select'), 'wrappers': (results, 'replace'),
                 'assembly': (views, 'assemble')}[failure]
    original = getattr(obj, name)

    def injected(*args, **kwargs):
        calls.append(True)
        if failure == 'assembly' or len(calls) == 2:
            raise RuntimeError('injected')
        return original(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(obj, name, injected)
        with pytest.raises(RuntimeError, match='injected'):
            r.derive_complex()
    assert r.complex is None
    if failure == 'assembly':
        assert 'reciprocal' in r.contacts.products and r.contacts is not old
        monkeypatch.setattr(engine, 'attribute', unexpected)
    else:
        assert r.contacts is old and r.normalized_vertices is nv
        assert r.normalized_topology is nt
    assert all(s.contact is r.contacts[s.occurrence] for s in saved)
    assert r.derive_complex().ok
    assert all(s.contact is r.contacts[s.occurrence] for s in saved)
    assert r.normalized_vertices._contacts is r.normalized_topology._contacts
    assert r.normalized_topology._contacts is r.contacts
    assert nv._contacts is nt._contacts is old
    assert nv.cells is r.normalized_vertices.cells
    assert nt.global_edges is r.global_edges


@pytest.mark.parametrize('d', [2, 3])
def test_unresolved_identity_and_explicit_guidance(d, monkeypatch):
    monkeypatch.setattr(engine, '_WORK_LIMIT', 0)
    r = finite(d, contacts='identity')
    side, = (b for b in sides(r.cells[0]) if b.neighbor_status == 'unresolved')
    assert side.contact.issues and side.native_label == 1
    for name in ('neighbor_id', 'neighbor_index', 'anchor_shift',
                 'effective_shift', 'wall'):
        with pytest.raises(ValueError) as err:
            getattr(side, name)
        assert str(side.occurrence) in str(err.value)
        assert side.contact.issues[0] in str(err.value)
    assert not r.derive_complex().ok
    with pytest.raises(pv.ComplexError):
        r.complex._boundary_for(side)


@pytest.mark.parametrize('d', [2, 3])
def test_missing_counterpart_preserves_established_neighbor(d, monkeypatch):
    m = api(d)
    original = m.collect_local

    def missing(*args, **kwargs):
        data = original(*args, **kwargs)
        a, b = data.generators
        # The second owner's chart has been lost, but its stored operands remain.
        generators = (a, replace(b, boundaries=()))
        ev = replace(data.capture.evidence, generators=generators)
        return replace(data, generators=generators,
                       capture=replace(data.capture, evidence=ev))

    monkeypatch.setattr(m, 'collect_local', missing)
    r = finite(d, complex='established')
    side, = (s for s in sides(r.cells[0]) if s.neighbor_status == 'neighbor')
    assert side.contact.reciprocal is None
    assert 'missing_counterpart' in side.contact.issues
    assert side.neighbor_index == 1 and side.neighbor_id == 4
    assert side.anchor_shift == (0,)*d and side.wall is None
    assert not r.complex.ok


@pytest.mark.parametrize('d', [2, 3])
def test_anchor_survives_unavailable_effective_transport(d, monkeypatch):
    m = api(d)
    original = m.collect_local

    def mismatch(*args, **kwargs):
        data = original(*args, **kwargs)
        ev = data.capture.evidence
        submitted = ev.reference.submitted.copy()
        submitted[1, 0] += .125
        arrays = (_ArraySnapshot.capture(submitted),) + ev._reference_arrays[1:]
        ev = replace(ev, _reference_arrays=arrays)
        return replace(data, capture=replace(data.capture, evidence=ev))

    monkeypatch.setattr(m, 'collect_local', mismatch)
    r = finite(d, complex='established')
    side, = (s for s in sides(r.cells[0]) if s.neighbor_status == 'neighbor')
    assert side.anchor_shift == (0,)*d and side.neighbor_id == 4
    assert side.effective_shift is None
    assert 'effective_unavailable' in side.contact.issues
    g = r.complex
    assert g.cells[0]._across(g._boundary_for(side)) == g.cells[1]


def test_ambiguous_slots_refuse_assembly_without_erasing_identity():
    r = finite(3, contact_tol=2., complex='established')
    side, = (s for s in r.cells[0].faces if s.neighbor_status == 'neighbor')
    assert side.contact.reciprocal and side.contact.slot_map is None
    assert side.neighbor_id == 4
    assert not r.complex.ok and r.complex.issues[0].code == 'ambiguous_slots'


def reachable(root):
    """Traverse stored values, excluding classes, modules and function globals."""
    pending = [root]
    seen = {}
    while pending:
        obj = pending.pop()
        if id(obj) in seen or isinstance(obj, (type, ModuleType, FunctionType)):
            continue
        seen[id(obj)] = obj
        pending.extend(gc.get_referents(obj))
    return seen


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('copier', [lambda x: x, copy, deepcopy, roundtrip])
def test_saved_side_retains_only_one_owner_before_first_reads(d, copier):
    sizes = []
    for n in (4, 64):
        points = np.full((n, d), .5)
        points[:, 0] = (np.arange(n)+.5)/n
        r = api(d)._compute_typed(points, domain=unit(d), ids=np.arange(n)+91,
                                  complex='established')
        cell = r.cells[0]
        side = next(f for f in sides(cell) if f.native_label == 1)
        graph = reachable(side)
        for obj in (r, r.cells, r._data, r._contact_capture,
                    r._contact_capture.evidence,
                    r._data.anchors, r._data.shifts, r._data.sites, r._data.measures,
                    r.cells[1], r.cells._index, r.contacts, r.complex,
                    r._data.generators[1], r.contacts._owner_index):
            assert id(obj) not in graph
        saved = copier(side)
        del r, cell, side, graph, obj
        gc.collect()
        sizes.append(len(pickle.dumps(saved)))
        assert saved.neighbor_id == 92 and saved.neighbor_index == 1
        assert saved.contact.reciprocal and saved.owner.centroid
        assert saved.owner.vertices and saved.vertices and saved.normal
        assert magnitude(saved) == pytest.approx(1.)
        assert not any(isinstance(v, (np.ndarray, _ArraySnapshot))
                       for v in reachable(saved).values())
    assert sizes[1] < sizes[0]*1.3


@pytest.mark.parametrize('d', [2, 3])
def test_late_selection_and_result_deletion_before_first_property_read(d):
    r = pair(d, contacts='retain')
    c = r.cells[0]
    r.derive_contacts('identity')
    x = sides(c)[0]
    old = x.contact
    r.derive_contacts('reciprocal', measures=True)
    del r
    gc.collect()
    assert x.contact.measure == magnitude(x)
    assert x.contact.reciprocal is not None and old.reciprocal is None
    assert x.neighbor_index == (0 if x.neighbor_id == 37 else 1)
    assert x.neighbor_status == 'neighbor'
    assert not any(isinstance(v, (np.ndarray, _ArraySnapshot))
                   for v in reachable(c).values())


@pytest.mark.parametrize('d', [2, 3])
def test_occurrence_lookup_ignores_table_iteration_order(d, monkeypatch):
    original = engine.attribute

    def reordered(*args, **kwargs):
        table = original(*args, **kwargs)
        return replace(table, rows=table.rows[::-1])

    monkeypatch.setattr(engine, 'attribute', reordered)
    r = pair(d, contacts='retain')
    saved = sides(r.cells[0])
    # Reverse only the final table. The engine requires its own previous
    # input in catalogue order when preserving proofs across upgrades.
    t = r.derive_contacts('reciprocal')
    assert all(f.contact is t[f.occurrence] for f in saved)
    g = r.derive_complex()
    for c in r.cells:
        for f in sides(c):
            assert f.contact is r.contacts[f.occurrence]
            assert g.cells[c.site_index]._observation(g._boundary_for(f)).key == (
                f.occurrence)
