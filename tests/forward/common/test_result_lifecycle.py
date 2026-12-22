"""Issue #186: publication, explicit selection and same-operation lifetime."""
import copy
from dataclasses import FrozenInstanceError, fields, replace
import importlib
import pickle

import numpy as np
import pytest

from pyvoro2._internal import boundary_attribution as engine
from pyvoro2.result import _build_tessellation_result
from test_contact_products import constrained_duplicate_capture, result_from_capture


def case(dim, periodic=False):
    api = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    cls = api.RectangularCell if dim == 2 else api.OrthorhombicCell
    domain = cls(((0., 1.),)*dim, periodic=(periodic,)*dim)
    return api, domain, [[.25]+[.5]*(dim-1), [.75]+[.5]*(dim-1)]


def public(value):
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items() if not k.startswith('_')}
    if isinstance(value, list):
        return [public(v) for v in value]
    return value


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('product,measures', [
    ('identity', False), ('reciprocal', False), (None, True), ('reciprocal', True)])
@pytest.mark.parametrize('raw', [False, True])
def test_eager_deferred_public_content(dim, periodic, product, measures, raw):
    api, domain, points = case(dim, periodic)
    kind = 'edges' if dim == 2 else 'faces'
    opts = dict(ids=[37, 91], return_geometry=raw)
    r = api.compute(points, domain=domain, contacts='retain', **opts)
    before = public(r.to_cells())
    eager = api.compute(points, domain=domain, contacts=product,
                        boundary_measures=measures, **opts)
    table = r.derive_contacts(product, measures=measures)
    assert r.contacts is table and table.rows == eager.contacts.rows
    assert table.products == eager.contacts.products
    assert public(r.to_cells()) == before == public(eager.to_cells())
    assert r.derive_contacts(product, measures=measures) is table
    for cell in r.to_cells():
        assert '_contacts' not in cell and '_selected_contacts' not in cell
        for boundary in cell.get(kind, ()):
            assert {'native_label', 'occurrence'} <= boundary.keys()
            assert not {'adjacent_cell', 'adjacent_shift', 'attribution',
                        '_contact_occurrence'} & boundary.keys()
            row = table[boundary['occurrence']]
            assert row.native_label == boundary['native_label']


@pytest.mark.parametrize('dim', [2, 3])
def test_cumulative_publication_forks_and_detached_lifetime(dim, monkeypatch):
    api, domain, points = case(dim)
    r = api.compute(points, domain=domain, contacts='retain')
    assert r.has_contact_evidence and not r.has_contacts
    alias = r
    fork = copy.copy(r)
    before = pickle.dumps(r.to_cells())
    first = r.derive_contacts('identity')
    old_rows = first.rows
    detached = first.derive_contacts('reciprocal')
    assert r.contacts is alias.contacts is first
    assert fork.contacts is None and fork.cells is not r.cells
    after_first = copy.copy(r)
    current = r.derive_contacts('reciprocal')
    assert current.rows == detached.rows
    assert first.rows is old_rows and first.products == {'identity'}
    assert after_first.contacts is first
    with monkeypatch.context() as m:
        m.setattr(engine, 'OwnerGeometry',
                  lambda *a, **k: pytest.fail('identity repeated'))
        full = r.derive_contacts(measures=True)
    assert full.products == {'identity', 'reciprocal', 'measures'}
    assert pickle.dumps(r.to_cells()) == before
    with monkeypatch.context() as m:
        m.setattr(engine, 'attribute', lambda *a, **k: pytest.fail('satisfied retry'))
        assert r.derive_contacts('identity') is full
        for kwargs in ({}, {'product': 'retain'}, {'measures': 1}):
            with pytest.raises(ValueError):
                r.derive_contacts(**kwargs)
    for name in ('contacts', 'normalized_vertices', 'cells', 'has_contact_evidence'):
        with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
            setattr(r, name, None)
    del r, alias, fork, after_first
    assert first.derive_contacts('reciprocal', measures=True).rows == full.rows


@pytest.mark.parametrize('normalize', ['vertices', 'topology'])
@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('geometry', [False, True])
def test_attached_planar_selection_replacement_without_geometry_work(
        normalize, periodic, geometry, monkeypatch):
    api, domain, points = case(2, periodic)
    opts = dict(normalize=normalize, return_geometry=geometry)
    r = api.compute(points, domain=domain, contacts='retain', **opts)
    eager = api.compute(points, domain=domain, contacts='reciprocal', **opts)
    before = r.normalized_vertices, r.normalized_topology
    standalone = api.normalize_vertices(r.normalized_vertices.cells, domain=domain,
                                        contacts=r.contacts)
    with monkeypatch.context() as m:
        module = importlib.import_module('pyvoro2.planar.normalize')
        for name in ('_prepare_vertex_cells', '_prepare_topology_cells'):
            m.setattr(module, name, lambda *a, **k: pytest.fail('rebuild'))
        current = r.derive_contacts('reciprocal')
    for old, new in zip(before, (r.normalized_vertices, r.normalized_topology)):
        if old is not None:
            assert old is not new and old._contacts is not current
            assert new._contacts is current and new.cells is old.cells
            for f in fields(old):
                if not f.name.startswith('_'):
                    assert getattr(new, f.name) is getattr(old, f.name)
    assert standalone._contacts is not current
    if r.normalized_topology is not None:
        assert r.normalized_vertices.cells is r.normalized_topology.cells
        assert api.validate_normalized_topology(
            r.normalized_topology, domain, check_vertex_edge_shift=True) == (
                api.validate_normalized_topology(eager.normalized_topology, domain,
                                                 check_vertex_edge_shift=True))
    elif not periodic and not geometry:
        # Finite vertex-only normalization has no need for hidden edge data.
        for vertices in (r.normalized_vertices, eager.normalized_vertices):
            with pytest.raises(ValueError, match='include edges'):
                api.normalize_edges(vertices, domain=domain)
    else:
        staged = api.normalize_edges(r.normalized_vertices, domain=domain)
        expected = api.normalize_edges(eager.normalized_vertices, domain=domain)
        assert staged.global_edges == expected.global_edges
    saved = r.normalized_vertices, r.normalized_topology
    assert r.derive_contacts('identity') is current
    assert r.normalized_vertices is saved[0] and r.normalized_topology is saved[1]


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('copy_cells', [False, True])
def test_normalization_selection_never_leaks_into_raw_lists(dim, copy_cells):
    api, domain, points = case(dim, True)
    r = api.compute(points, domain=domain, contacts='retain')
    first = r.derive_contacts('identity')
    current = r.derive_contacts('reciprocal', measures=True)
    annotate = (api.annotate_edge_properties if dim == 2
                else api.annotate_face_properties)
    kind = 'edges' if dim == 2 else 'faces'
    cells = r.to_cells()
    annotate(cells, domain, contacts=current)
    snapshots = public(cells)
    normalized = api.normalize_topology(cells, domain=domain, contacts=first,
                                        copy_cells=copy_cells)
    assert normalized._contacts is first and r.contacts is current
    assert all('_selected_contacts' not in c for c in cells)
    # Publication did not write the explicit property annotations.
    for old, cell in zip(snapshots, cells):
        assert old[kind] == public(cell[kind])
    annotate(cells, domain)
    assert all(b['other_site'] is None for c in cells for b in c[kind])
    annotate(cells, domain, contacts=current)
    assert any(b['other_site'] is not None for c in cells for b in c[kind])
    with pytest.raises(ValueError, match='anchor identity'):
        api.normalize_topology(normalized.cells, domain=domain)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('empty', [False, True])
def test_constructor_requires_identical_capture(dim, empty):
    api, domain, points = case(dim)
    if empty:
        points = np.empty((0, dim))
    plain = api.compute(points, domain=domain)
    r = api.compute(points, domain=domain, contacts='identity')
    other = api.compute(points, domain=domain, contacts='identity')
    for source in (plain, r):
        with pytest.raises(ValueError, match='different operation'):
            _build_tessellation_result(source._data, other.contacts)
    assert _build_tessellation_result(r._data, r.contacts).contacts is r.contacts
    if not empty:
        with pytest.raises(ValueError, match='capture'):
            replace(r._data, capture=other._contact_capture)


@pytest.mark.parametrize('copier', [
    copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
def test_joint_restore_preserves_older_current_views_and_edited_geometry(copier):
    api, domain, points = case(2, True)
    r = api.compute(points, domain=domain, normalize='topology')
    old, view = r.contacts, r.normalized_topology
    current = r.derive_contacts('reciprocal')
    cells = r.to_cells()
    cells[0]['vertices'][0][0] += .125
    restored, older, prior, latest, edited = copier((r, old, view, current, cells))
    assert restored.contacts is latest
    assert older._capture is latest._capture is restored._contact_capture
    assert prior._contacts is older
    assert restored.normalized_topology._contacts is latest
    assert restored.normalized_vertices.cells is restored.normalized_topology.cells
    assert not restored.sites.flags.writeable
    assert not restored.cell_measures.flags.writeable
    assert edited[0]['vertices'] == cells[0]['vertices']
    assert edited[0]['_contact_capture'] is latest._capture
    assert restored.cells[0].vertices == r.cells[0].vertices
    assert restored.to_cells()[0]['vertices'] != edited[0]['vertices']
    assert restored.derive_contacts(measures=True).products == {
        'identity', 'reciprocal', 'measures'}
    with pytest.raises(ValueError, match='attribution'):
        api.annotate_edge_properties(edited, domain, contacts=current)


@pytest.mark.parametrize('failure', ['derive', 'views', 'conflict'])
def test_failed_publication_preserves_all_previous_state(failure, monkeypatch):
    api, domain, points = case(2)
    r = api.compute(points, domain=domain, normalize='topology')
    old = r.contacts
    views = r.normalized_vertices, r.normalized_topology
    state = pickle.dumps(r)

    def fail(*args, **kwargs):
        raise RuntimeError('staging failed')
    if failure == 'derive':
        monkeypatch.setattr(engine, 'attribute', fail)
    elif failure == 'views':
        module = importlib.import_module('pyvoro2.result')
        actual = module.replace

        def fail_second(view, **kwargs):
            if view is views[1]:
                fail()
            return actual(view, **kwargs)
        monkeypatch.setattr(module, 'replace', fail_second)
    else:
        actual = engine._preserve_identity

        def conflicting(previous, new):
            if previous.anchor_shift is not None:
                new = replace(new, anchor_shift=(99, 99))
            return actual(previous, new)
        monkeypatch.setattr(engine, '_preserve_identity', conflicting)
    with pytest.raises(RuntimeError):
        r.derive_contacts('reciprocal')
    assert r.contacts is old and r.normalized_vertices is views[0]
    assert r.normalized_topology is views[1] and pickle.dumps(r) == state


@pytest.mark.parametrize('dim', [2, 3])
def test_constrained_monotone_exception_and_partial_satisfied_hit(dim, monkeypatch):
    # Synthetic original observations isolate the accepted resource exception.
    capture = constrained_duplicate_capture(dim, False)
    direct, staged = result_from_capture(capture), result_from_capture(capture)
    monkeypatch.setattr(engine, '_WORK_LIMIT', 1)
    one = staged.derive_contacts('identity')
    strong = staged.derive_contacts('reciprocal')
    full = direct.derive_contacts('reciprocal')
    assert sum(r.anchor_shift is not None for r in one) == 3
    assert sum(r.anchor_shift is not None for r in strong) == 3
    assert sum(r.anchor_shift is not None for r in full) == 0
    assert all(r.reciprocal is None and r.search_work == (1, 1) for r in strong)
    monkeypatch.setattr(engine, 'attribute',
                        lambda *a, **k: pytest.fail('partial retry'))
    assert staged.derive_contacts('reciprocal') is strong
    assert direct.derive_contacts('reciprocal') is full


@pytest.mark.parametrize('dim', [2, 3])
def test_terminal_projection_joins_reordered_original_occurrences(dim):
    api, domain, points = case(dim, True)
    r = api.compute(points, domain=domain, ids=[37, 91], contacts='reciprocal',
                    return_diagnostics=True)
    kind = 'edges' if dim == 2 else 'faces'
    cells = r.to_cells()
    cells.reverse()
    for cell in cells:
        cell[kind].reverse()
    before = public(cells)
    engine.project_contacts(cells, r.contacts)
    for original, cell in zip(before, cells):
        for old, boundary in zip(original[kind], cell[kind]):
            row = r.contacts[boundary['occurrence']]
            assert boundary['attribution'] is row
            assert boundary['adjacent_shift'] == row.anchor_shift
            assert boundary['adjacent_cell'] == (
                row.native_label if row.wall else row.adjacent_cell)
            assert all(boundary[key] == value for key, value in old.items())


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('key', ['adjacent_cell', 'adjacent_shift', 'attribution'])
def test_unprojected_reserved_fields_cannot_impersonate_evidence(dim, key):
    api, domain, points = case(dim)
    r = api.compute(points, domain=domain, contacts='identity')
    kind = 'edges' if dim == 2 else 'faces'
    cells = r.to_cells()
    cells[0][kind][0][key] = None
    annotate = (api.annotate_edge_properties if dim == 2
                else api.annotate_face_properties)
    with pytest.raises(ValueError, match='unexpected projected'):
        annotate(cells, domain, contacts=r.contacts)


@pytest.mark.parametrize('dim', [2, 3])
def test_publication_preserves_property_snapshots_until_explicit_reannotation(dim):
    api, domain, points = case(dim)
    r = api.compute(points, domain=domain, contacts='retain')
    annotate = (api.annotate_edge_properties if dim == 2
                else api.annotate_face_properties)
    cells = r.to_cells()
    annotate(cells, domain)
    before = public(cells)
    r.derive_contacts('reciprocal', measures=True)
    assert public(cells) == before
    annotate(cells, domain, contacts=r.contacts)
    kind = 'edges' if dim == 2 else 'faces'
    assert any(b['other_site'] is not None for c in cells for b in c[kind])


@pytest.mark.parametrize('dim', [2, 3])
def test_finite_vertex_only_normalization_checks_consumed_capture_geometry(dim):
    api, domain, points = case(dim)
    r = api.compute(points, domain=domain, contacts='retain')
    cells = r.to_cells()
    for cell in cells:
        del cell[r.boundary_kind]
    view = api.normalize_vertices(cells, domain=domain)
    assert view._contacts is None
    cells[0]['vertices'][0][0] += .125
    with pytest.raises(ValueError, match='geometry disagrees'):
        api.normalize_vertices(cells, domain=domain)
    assert r.derive_contacts('identity').products == {'identity'}


@pytest.mark.parametrize('dim', [2, 3])
def test_normalized_private_selection_and_empty_association(dim):
    api, domain, _ = case(dim)
    r = api.compute(np.empty((0, dim)), domain=domain, contacts='identity')
    other = api.compute(np.empty((0, dim)), domain=domain, contacts='identity')
    for view in (api.normalize_vertices(r, domain=domain),
                 api.normalize_topology(r, domain=domain)):
        selection = next(f for f in fields(view) if f.name == '_contacts')
        assert selection.default is None and selection.kw_only
        assert not selection.repr and not selection.compare
        assert view._contacts is r.contacts
        with pytest.raises(ValueError, match='normalized attribution'):
            api.normalize_vertices(view, domain=domain, contacts=other.contacts)
