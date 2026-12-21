"""Publication, work elimination and detached ownership for observed assembly."""
import copy
from dataclasses import FrozenInstanceError, replace
import importlib
from itertools import product
import pickle

import numpy as np
import pytest

import pyvoro2 as pv
import pyvoro2.complex as views
import pyvoro2.result as result
from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal import contact_geometry
from pyvoro2._internal.native_evidence import _ArraySnapshot
from test_contact_products import constrained_duplicate_capture
from test_result_lifecycle import case, public


def fail(*args, **kwargs):
    pytest.fail('unrequested or repeated work')


@pytest.mark.parametrize('d', [2, 3])
def test_plain_retain_and_validation_before_hit_or_native_work(d, monkeypatch):
    api, domain, points = case(d)
    module = importlib.import_module(api.__name__ + '.api')
    core = '_require_core2d' if d == 2 else '_require_core'
    with monkeypatch.context() as m:
        m.setattr(module, 'capture_native_evidence', fail)
        m.setattr(module, 'attribute', fail)
        m.setattr(views, 'assemble', fail)
        for opts in ({}, {'contact_tol': 0.}):
            r = api.compute(points, domain=domain, **opts)
            assert not r.has_contact_evidence
            assert r.complex is r._native_measures is None
            with pytest.raises(ValueError, match='contacts="retain".*complex='):
                r.derive_complex()
    with monkeypatch.context() as m:
        m.setattr(module, 'attribute', fail)
        m.setattr(views, 'assemble', fail)
        retained = api.compute(points, domain=domain, contacts='retain')
        assert retained.contacts is retained.complex is None
    with monkeypatch.context() as m:
        for name in (core, 'prepare_generators', 'capture_native_evidence'):
            m.setattr(module, name, fail)
        m.setattr(contact_geometry, 'ldexp', fail)
        for value in (True, False, 'native', 'reciprocal', [], 1):
            with pytest.raises(ValueError):
                api.compute(points, domain=domain, complex=value)
        for opts in ({'contacts': True}, {'contacts': 'all'}, {'output': 'cells'},
                     {'boundary_measures': 1}, {'contact_tol': -1}):
            with pytest.raises(ValueError):
                api.compute(points, domain=domain, complex='established', **opts)
        g = retained.derive_complex()
        assert g.ok
        m.setattr(engine, 'attribute', fail)
        m.setattr(views, 'assemble', fail)
        assert retained.derive_complex() is g
        for bad in (None, 'native', False, [], 'identity'):
            with pytest.raises(ValueError):
                retained.derive_complex(source=bad)
    assert retained.complex is g
    with pytest.raises(FrozenInstanceError):
        retained.complex = None
    # dataclasses.replace raises ValueError on Python 3.12 and TypeError on 3.14.
    with pytest.raises((ValueError, TypeError), match='complex.*init=False'):
        replace(retained, complex=g)
    assert replace(retained).complex is None


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('opts', [
    {'contacts': 'retain'}, {'boundary_measures': True}, {'contacts': 'identity'},
    {'contacts': 'reciprocal'}, {'return_diagnostics': True},
    {'contacts': 'retain', 'boundary_measures': True}])
def test_product_union_raw_suppression_and_late_measures(d, opts, monkeypatch):
    api, domain, points = case(d, True)
    kind = 'edges' if d == 2 else 'faces'
    raw = {'return_vertices': False, 'return_adjacency': False, 'return_'+kind: False}
    r = api.compute(points, domain=domain, **raw, **opts)
    before = public(r.cells)
    assert r.complex is None and all(kind not in c and 'vertices' not in c
                                     for c in r.cells)
    eager = api.compute(points, domain=domain, complex='established', **raw, **opts)
    with monkeypatch.context() as m:
        if opts.get('contacts') == 'reciprocal' or opts.get('return_diagnostics'):
            m.setattr(engine, 'attribute', fail)
        m.setattr(engine, 'observed_measure', fail)
        g = r.derive_complex()
    assert g.ok and r.contacts.rows == eager.contacts.rows
    assert np.array_equal(g.vertex_positions, eager.complex.vertex_positions)
    expected = {'identity', 'reciprocal'}
    if opts.get('boundary_measures'):
        expected.add('measures')
    assert eager.contacts.products == r.contacts.products == expected
    assert public(r.cells) == public(eager.cells) == before
    first = r.contacts
    o = g.cells[0].boundary[0].child.representative
    measure = o.measure
    assert (first[o.key].measure is not None) == ('measures' in expected)
    with monkeypatch.context() as m:
        m.setattr(views, 'assemble', fail)
        m.setattr(engine, 'OwnerGeometry', fail)
        current = r.derive_contacts(measures=True)
        assert r.derive_complex() is g
        assert current[o.key].measure == measure == o.measure


@pytest.mark.parametrize('failure', ['contacts', 'staging', 'assembly', 'audit'])
def test_publication_exception_isolation(monkeypatch, failure):
    api, domain, points = case(2, True)
    r = api.compute(points, domain=domain, normalize='topology')
    old, normalized = r.contacts, r.normalized_topology
    vertices, edges = r.global_vertices, r.global_edges

    def unexpected(*args, **kwargs):
        raise RuntimeError('injected')

    target, name = {'contacts': (engine, 'attribute'), 'staging': (result, 'replace'),
                    'assembly': (views, 'assemble'), 'audit': (views.geo, 'audit')
                    }[failure]
    with monkeypatch.context() as m:
        m.setattr(target, name, unexpected)
        with pytest.raises(RuntimeError, match='injected'):
            r.derive_complex()
        assert r.complex is None
    if failure in ('contacts', 'staging'):
        assert r.contacts is old and r.normalized_topology is normalized
    else:
        assert r.contacts is not old and 'reciprocal' in r.contacts.products
        assert r.normalized_topology._contacts is r.contacts
        assert r.normalized_vertices._contacts is r.contacts
        assert normalized._contacts is old
        monkeypatch.setattr(engine, 'attribute', fail)
    assert r.derive_complex().ok
    assert r.global_vertices is vertices and r.global_edges is edges


@pytest.mark.parametrize('d', [2, 3])
def test_constrained_attempt_preserves_actual_work_and_does_not_retry(d, monkeypatch):
    capture = constrained_duplicate_capture(d, False)
    direct = result._restore_tessellation_result(result.TessellationResult, dict(
        dimension=d, contacts=None, _contact_capture=capture, complex=None,
        normalized_vertices=None, normalized_topology=None,
        _native_measures=_ArraySnapshot.capture([1., 1.])))
    staged = result._restore_tessellation_result(type(direct), dict(
        dimension=d, contacts=None, _contact_capture=capture, complex=None,
        normalized_vertices=None, normalized_topology=None,
        _native_measures=direct._native_measures))
    monkeypatch.setattr(engine, '_WORK_LIMIT', 1)
    staged.derive_contacts('identity')
    assert not direct.derive_complex().ok and not staged.derive_complex().ok
    monkeypatch.setattr(engine, 'attribute', fail)
    monkeypatch.setattr(views, 'assemble', fail)
    for r, count in [(direct, 0), (staged, 3)]:
        assert sum(o.anchor_shift is not None for o in r.contacts) == count
        assert all(o.reciprocal is None and o.search_work == (1, 1) for o in r.contacts)
        assert r.derive_complex() is r.complex


@pytest.mark.parametrize('copier', [
    copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
@pytest.mark.parametrize('d', [2, 3])
def test_joint_copy_edited_raw_snapshot_and_detached_lifetime(d, copier):
    api, domain, points = case(d)
    r = api.compute(points, domain=domain, contacts='retain', ids=[91, 4])
    fork = copy.copy(r)
    r.cells.reverse()
    for c in r.cells:
        c['id'] = 999
        c['vertices'].reverse()
        c['edges' if d == 2 else 'faces'].clear()
    r.cell_measures.setflags(write=True)
    r.cell_measures[:] = 0.
    r.cell_measures.resize((2, 1))
    r.cells.clear()
    g = r.derive_complex()
    assert g.ok and g.cells.by_id(91).native_measure == .5
    assert fork.cells is r.cells and fork.contacts is fork.complex is None
    assert copy.copy(r).complex is g
    assert fork.derive_complex().vertices[0] != g.vertices[0]
    table = r.contacts
    r.derive_contacts(measures=True)
    v = g.vertices[0]
    o = v.representative
    other, new, vertex, obs, prior = copier((r, g, v, o, table))
    assert other.derive_complex() is new and new.vertices[0] == vertex != v
    assert prior._capture is other._contact_capture is new._store.capture
    assert new._store.measures is other._native_measures
    assert obs.cell == vertex.representative.cell
    assert not new.vertex_positions.flags.writeable
    assert other.cells == [] and other.complex.cells[0].native_measure == .5
    with pytest.raises((FrozenInstanceError, TypeError)):
        v.id = 7
    a = g.vertex_positions
    a.resize(a.size)
    a.setflags(write=True)
    a[:] = 100
    del r, fork, g, table
    assert v.position == vertex.position == o.position
    assert o.cell.native_measure == .5


def test_structural_refusal_is_published_without_partial_access(monkeypatch):
    api, domain, points = case(3)
    r = api.compute(points, domain=domain, contact_tol=2., complex='established')
    assert r.contacts.is_complete(reference='anchor', reciprocal=True)
    assert not r.contacts.is_complete(reference='anchor', slots=True)
    monkeypatch.setattr(views, 'assemble', fail)
    g = r.derive_complex()
    assert g is r.complex and not g.ok and g.status == 'refused'
    assert g.source == 'established' and g.periodic_axes == (False,)*3
    assert all(i.code == 'ambiguous_slots' for i in g.issues)
    assert 'ambiguous_slots' in repr(g)
    for read in (g.raise_for_status, lambda: g.vertices, lambda: g.site_ids,
                 lambda: g.metric, lambda: g.cells, lambda: g.empty_mask,
                 lambda: g.faces, lambda: g.native_anchor(0),
                 lambda: g.boundary_arrays(1), lambda: g.positions([], [])):
        with pytest.raises(pv.ComplexError) as err:
            read()
        assert err.value.issues is g.issues
    assert r.cell_measures.tolist() == [.5, .5]


@pytest.mark.parametrize('copier', [
    copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
def test_complex_error_preserves_issues_and_message(copier):
    api, domain, points = case(3)
    g = api.compute(points, domain=domain, contact_tol=2.,
                    complex='established').complex
    with pytest.raises(pv.ComplexError) as caught:
        g.raise_for_status()
    other = copier(caught.value)
    assert type(other) is pv.ComplexError
    assert other.issues == g.issues and str(other) == str(caught.value)


def test_difficult_captured_refusal_uses_observed_contacts():
    motif = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    points = np.concatenate([motif+o for o in product((0, 1), repeat=3)])
    points += np.random.default_rng(0).normal(size=points.shape)*1e-8
    r = pv.compute(points, domain=pv.PeriodicCell(np.eye(3)*2), contacts='reciprocal')
    table = r.contacts
    # Native near-degeneracies are platform-sensitive. Use the actual evidence.
    g = r.derive_complex()
    missing = table.incomplete(reference='anchor', slots=True)
    if missing:
        assert not g.ok and {i.keys[0] for i in g.issues} == {
            o.occurrence for o in missing}
    assert r.contacts is table and g is r.derive_complex()


@pytest.mark.parametrize('d,kind,mask', [
    (2, 'rectangle', (False, True)), (3, 'box', (False,)*3), (3, 'periodic', -1)])
def test_eager_single_operation_and_exceptions_propagate(monkeypatch, d, kind, mask):
    from test_native_evidence import setup_case
    api, domain, points = setup_case(d, kind, mask)
    core = api._require_core2d() if d == 2 else api._require_core()
    calls = []

    def track(module, name):
        function = getattr(module, name)

        def call(*args, **kwargs):
            calls.append(name)
            return function(*args, **kwargs)
        monkeypatch.setattr(module, name, call)

    native = ('compute_periodic_standard' if kind == 'periodic'
              else 'compute_box_standard')
    track(api, 'prepare_generators')
    track(core, native)
    track(api, 'capture_native_evidence')
    track(api, 'attribute')
    track(views, 'assemble')
    monkeypatch.setattr(engine, 'attribute', fail)
    monkeypatch.setattr(contact_geometry, 'ldexp', fail)
    r = api.compute(points, domain=domain, contacts='identity', complex='established')
    assert r.derive_complex() is r.complex
    assert calls == ['prepare_generators', native, 'capture_native_evidence',
                     'attribute', 'assemble']

    def error(*args):
        raise RuntimeError('assembly error')

    monkeypatch.setattr(views, 'assemble', error)
    with pytest.raises(RuntimeError, match='assembly error'):
        api.compute(points, domain=domain, complex='established')
