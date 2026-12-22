"""Selected products, immutable upgrades and their actual execution boundaries."""
import copy
from dataclasses import replace
import importlib
import pickle
from unittest.mock import patch

import numpy as np
import pytest

from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal import contact_geometry as geometry
from pyvoro2._internal import native_evidence
from pyvoro2._internal.native_evidence import NativeBoundary
from pyvoro2._internal.realization_reference import RealizationReference
from test_native_evidence import VARIANTS, setup_case
from test_contacts import square_evidence
from test_contact_science import roots_evidence


FULL = frozenset({'identity', 'reciprocal', 'measures'})


def fail(*args, **kwargs):
    pytest.fail('unrequested computation')


@pytest.mark.parametrize('dim,kind,mask', VARIANTS)
@pytest.mark.parametrize('power', ['standard', 'weights', 'radii'])
def test_product_matrix_and_eager_deferred_parity(dim, kind, mask, power):
    api, domain, points = setup_case(dim, kind, mask)
    opts = {} if power == 'standard' else dict(
        mode='power', **{power: [.001, .002, 0.]})
    result = api.compute(points, domain=domain, contacts='retain', **opts)
    source = result._contact_capture
    before = pickle.dumps(result)
    full = api.compute(points, domain=domain, contacts='reciprocal',
                       boundary_measures=True, **opts).contacts
    identity = copy.copy(result).derive_contacts('identity')
    measures = copy.copy(result).derive_contacts(measures=True)
    reciprocal = result.derive_contacts('reciprocal')
    assert identity.products == {'identity'}
    assert measures.products == {'measures'}
    assert reciprocal.products == {'identity', 'reciprocal'}
    assert all(r.reciprocal is None and r.slot_map is None and r.measure is None
               for r in identity)
    assert all(r.adjacent_cell is None and r.wall is None and r.search_work == (0, 0)
               for r in measures)
    for first, last in zip(identity, full):
        for field in ("adjacent_cell", "anchor_shift", "effective_shift", "wall"):
            assert getattr(first, field) == getattr(last, field)
    for upgraded in (identity.derive_contacts('reciprocal', measures=True),
                     measures.derive_contacts('reciprocal'),
                     reciprocal.derive_contacts(measures=True),
                     measures.derive_contacts('identity').derive_contacts(
                         'reciprocal')):
        assert upgraded.products == FULL
        assert upgraded.rows == full.rows
        assert upgraded._capture is source
        assert upgraded.derive_contacts('identity', measures=True) is upgraded
    assert pickle.dumps(result) != before
    assert result.require_contacts() is reciprocal
    assert result.derive_contacts('identity') is reciprocal


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('product, counts', [
    (None, (0, 0)), ('retain', (1, 0)), ('identity', (1, 1)),
])
def test_structured_capture_and_attribution_work(dim, product, counts):
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    with (
        patch.object(native_evidence, 'ContactCapture',
                     wraps=native_evidence.ContactCapture) as capture,
        patch.object(engine, 'attribute', wraps=engine.attribute) as attribute,
    ):
        api.compute(points, domain=domain, contacts=product)
    assert (capture.call_count, attribute.call_count) == counts


@pytest.mark.parametrize('dim', [2, 3])
def test_plain_retain_measure_and_identity_work_boundaries(dim, monkeypatch):
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    with monkeypatch.context() as m:
        m.setattr(api, 'capture_native_evidence', fail)
        m.setattr(api, 'bind_contacts', fail)
        m.setattr(api, 'attribute', fail)
        api.compute(points, domain=domain, output='cells', contact_tol=0)
        api.compute(points, domain=domain, contact_tol=0)
    with monkeypatch.context() as m:
        m.setattr(api, 'attribute', fail)
        m.setattr(engine, 'OwnerGeometry', fail)
        m.setattr(engine, 'observed_measure', fail)
        retained = api.compute(points, domain=domain, contacts='retain')
    assert retained.contacts is None
    with monkeypatch.context() as m:
        for name in ('OwnerGeometry', '_eligible', '_wall', '_local_box',
                     '_whole_match', 'directed', 'enumerate_box'):
            m.setattr(engine, name, fail)
        m.setattr(RealizationReference, 'shift_offset', fail)
        measured = api.compute(points, domain=domain, boundary_measures=True)
        measures = copy.copy(retained).derive_contacts(measures=True)
        assert measures.products == {'measures'}
        assert measured.contacts.rows == measures.rows
        assert measured.has_contacts and not measured.has_periodic_shifts
    assert retained.contacts is None
    with monkeypatch.context() as m:
        m.setattr(engine, 'observed_measure', fail)
        m.setattr(geometry, 'ldexp', fail)
        m.setattr(engine, '_local_box', fail)
        m.setattr(engine, '_whole_match', fail)
        m.setattr(engine, 'enumerate_box', fail)
        table = retained.derive_contacts('identity')
        assert table.products == {'identity'}
        assert any(r.anchor_shift is not None for r in table)
        assert all(r.search_work[0] == 0 and r.search_work[1] <= 1 for r in table)
    with monkeypatch.context() as m:
        m.setattr(api, 'prepare_generators', fail)
        m.setattr(api, 'capture_native_evidence', fail)
        m.setattr(api, '_require_core2d' if dim == 2 else '_require_core', fail)
        m.setattr(api, 'bind_contacts', fail)
        m.setattr(api, 'project_contacts', fail)
        assert retained.contacts.products == {'identity'}
        full = retained.derive_contacts('reciprocal', measures=True)
        assert full is not table and full.products == FULL
        assert table.derive_contacts('reciprocal', measures=True).rows == full.rows
    assert measures.products == {'measures'}
    with monkeypatch.context() as m:
        m.setattr(engine, 'observed_measure', fail)
        identity = measures.derive_contacts('identity')
        assert identity.products == {'identity', 'measures'}
        assert identity.derive_contacts('reciprocal').rows == full.rows


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('empty', [False, True])
def test_product_gates_and_strict_flags(dim, empty):
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    points = np.empty((0, dim)) if empty else [[.5] * dim]
    plain = api.compute(points, domain=domain)
    with pytest.raises(ValueError, match='retained'):
        plain.derive_contacts('identity')
    measured = api.compute(points, domain=domain, boundary_measures=True).contacts
    for reciprocal, slots in ((False, False), (True, False), (False, True)):
        assert not measured.is_complete(reference='anchor', reciprocal=reciprocal,
                                        slots=slots)
        for name in ('incomplete', 'require_complete'):
            with pytest.raises(ValueError, match='not requested'):
                getattr(measured, name)(reference='anchor', reciprocal=reciprocal,
                                        slots=slots)
    with pytest.raises(ValueError, match='not requested'):
        measured.keys(reference='anchor')
    identity = measured.derive_contacts('identity')
    assert identity.is_complete(reference='anchor')
    assert not identity.is_complete(reference='anchor', slots=True)
    for product in ('retain', 'quick', True, 1, [], {}):
        with pytest.raises((ValueError, TypeError)):
            measured.derive_contacts(product)
    for bad in (1, 0, 'yes', None):
        with pytest.raises(ValueError):
            measured.derive_contacts(measures=bad)
        with pytest.raises(ValueError):
            api.compute(points, domain=domain, boundary_measures=bad)
    for product in ('quick', True, 1, [], {}):
        with pytest.raises((ValueError, TypeError)):
            api.compute(points, domain=domain, contacts=product)
    for source in (plain, measured, identity):
        with pytest.raises(ValueError):
            source.derive_contacts()
    for opts in ({'contacts': 'retain'}, {'contacts': 'identity'},
                 {'contacts': 'reciprocal'}, {'boundary_measures': True}):
        with pytest.raises(ValueError, match='structured'):
            api.compute(points, domain=domain, output='cells', **opts)
    with pytest.raises(TypeError):
        api.compute(points, domain=domain, return_contacts=True)
    with pytest.raises(TypeError):
        identity.derive_contacts('reciprocal', contact_tol=0)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('product', ['retain', 'identity', 'reciprocal', None])
@pytest.mark.parametrize('copier', [lambda x: x, copy.deepcopy,
                                    lambda x: pickle.loads(pickle.dumps(x))])
def test_derived_raw_association_and_lifetime(dim, product, copier):
    api, domain, points = setup_case(dim, 'rectangle', (True,) * dim)
    result = api.compute(points, domain=domain, contacts=product,
                         boundary_measures=product is None)
    derived = result.derive_contacts('reciprocal', measures=True)
    result, derived = copier((result, derived))
    assert derived._capture is result._contact_capture
    original = pickle.dumps(result)
    assert derived.derive_contacts('identity') is derived
    assert pickle.dumps(result) == original
    kind = 'edges' if dim == 2 else 'faces'
    annotate = importlib.import_module('pyvoro2.' + (
        'edge_properties' if dim == 2 else 'face_properties'))
    annotate = getattr(annotate, 'annotate_' + (
        'edge_properties' if dim == 2 else 'face_properties'))
    cells = result.to_cells()
    for cell in cells:
        cell[kind].reverse()
    annotate(cells, domain, contacts=derived)
    annotate(cells[:1], domain, contacts=derived)
    for cell in cells:
        for boundary in cell[kind]:
            assert boundary['length' if dim == 2 else 'area'] == derived[
                boundary['occurrence']].measure
    namespace = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    normalized = namespace.normalize_topology(cells, domain=domain, contacts=derived)
    assert normalized.cells
    other = api.compute(points, domain=domain, contacts='identity')
    with pytest.raises(ValueError, match='contacts|attribution'):
        annotate(cells, domain, contacts=other.contacts)
    cell = cells[0]
    boundary = cell[kind][0]
    boundary['adjacent_shift'] = (99,) * dim
    with pytest.raises(ValueError, match='attribution'):
        annotate(cells, domain, contacts=derived)
    del boundary['adjacent_shift']
    cell['vertices'][boundary['vertices'][0]][0] += .01
    with pytest.raises(ValueError, match='geometry'):
        annotate(cells, domain, contacts=derived)
    assert derived.derive_contacts('identity') is derived


@pytest.mark.parametrize('dim', [2, 3])
def test_implicit_diagnostics_and_planar_normalization_products(dim):
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    points = [[.25] + [.5] * (dim-1), [.75] + [.5] * (dim-1)]
    result = api.compute(points, domain=domain, contacts='retain',
                         return_diagnostics=True)
    assert result.contacts.products == {'identity', 'reciprocal'}
    cells, diag = api.compute(points, domain=domain,
                              output='cells', return_diagnostics=True)
    assert isinstance(cells, list) and diag is not None
    if dim == 2:
        result = api.compute(points, domain=domain, normalize='vertices')
        assert result._contact_capture is None
        result = api.compute(points, domain=domain, normalize='topology')
        assert result.contacts.products == {'identity'}
        api, domain, points = setup_case(dim, 'rectangle', (True,) * dim)
        result = api.compute(points, domain=domain, normalize='vertices')
        assert result.contacts.products == {'identity'}
    namespace = importlib.import_module('pyvoro2.planar' if dim == 2 else 'pyvoro2')
    identity = api.compute(points, domain=domain, contacts='identity')
    diag = namespace.analyze_tessellation(identity, domain)
    assert any(i.code == 'CONTACTS_UNAVAILABLE' for i in diag.issues)


def test_joint_roots_nonunique_slots_zero_and_budget_upgrade(monkeypatch):
    evidence = roots_evidence(True)
    full = engine.attribute(evidence, 0)
    identity = engine.attribute(evidence, 0, products={'identity'})
    assert [(r.adjacent_cell, r.anchor_shift) for r in identity] == [
        (r.adjacent_cell, r.anchor_shift) for r in full]
    assert identity.derive_contacts('reciprocal', measures=True).rows == full.rows
    ev = square_evidence()
    g = ev.generators[0]
    zero = replace(ev, generators=(
        replace(g, boundaries=(NativeBoundary(0, (0, 0), 0),)),))
    for product in ({'identity'}, FULL):
        row = engine.attribute(zero, products=product).rows[0]
        assert 'degenerate_geometry' in row.issues and row.anchor_shift is None
        assert row.measure == (0. if 'measures' in product else None)
    from test_contact_integer_controls import spatial_pair
    table = engine.attribute(spatial_pair(2.**-10), 2.**-8,
                             products={'identity', 'reciprocal'})
    assert table.is_complete(reference='anchor', reciprocal=True)
    assert not table.is_complete(reference='anchor', slots=True)
    with pytest.raises(ValueError, match='incomplete'):
        table.require_complete(reference='anchor', slots=True)
    # A finite direct proof survives exhaustion of later joint work.
    api, domain, points = setup_case(2, 'box', (False, False))
    original = api.compute([[.25, .5], [.75, .5]], domain=domain,
                           contacts='identity').contacts
    monkeypatch.setattr(engine, '_WORK_LIMIT', 0)
    upgraded = original.derive_contacts('reciprocal')
    assert upgraded.is_complete(reference='effective')
    assert not upgraded.is_complete(reference='effective', reciprocal=True)
    assert any('reciprocal_incomplete' in r.issues for r in upgraded)
    wrong = replace(original.rows[0], adjacent_cell=123)
    with pytest.raises(RuntimeError, match='conflicts'):
        engine._preserve_identity(wrong, replace(wrong, adjacent_cell=124))


@pytest.mark.parametrize('dim', [2, 3])
def test_capture_lifetime_without_raw_output(dim):
    import gc
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    result = api.compute(points, domain=domain, contacts='retain',
                         return_geometry=False)
    table = result.derive_contacts('identity')
    capture_id = id(result._contact_capture)
    del result
    gc.collect()
    assert any(id(obj) == capture_id for obj in gc.get_objects())
    full = table.derive_contacts('reciprocal', measures=True)
    assert full.rows
    del full, table
    gc.collect()
    assert not any(id(obj) == capture_id for obj in gc.get_objects())


@pytest.mark.parametrize('dim', [2, 3])
def test_boolean_inverse_requests_only_consumed_products(dim, monkeypatch):
    from pyvoro2.inverse.separator import (
        match_realized_pairs, resolve_separator_observations,
    )
    import pyvoro2.inverse.separator.realize as realize
    api, domain, _ = setup_case(dim, 'box', (False,) * dim)
    points = [[.25] + [.5] * (dim-1), [.75] + [.5] * (dim-1)]
    observations = resolve_separator_observations(points, [(0, 1, .5)], domain=domain)
    actual = realize.compute2d if dim == 2 else realize.compute3d
    seen = []

    def compute(*args, **kwargs):
        value = actual(*args, **kwargs)
        seen.append(value)
        return value

    monkeypatch.setattr(realize, 'compute2d' if dim == 2 else 'compute3d', compute)
    with monkeypatch.context() as m:
        m.setattr(engine, 'observed_measure', fail)
        m.setattr(engine, '_whole_match', fail)
        answer = match_realized_pairs(points, domain=domain, constraints=observations,
                                      weights=[0., 0.], tessellation_check='none')
    assert answer.realized.tolist() == [True]
    assert seen[-1].contacts.products == {'identity'}
    assert not seen[-1].has_boundaries
    for cell in seen[-1].cells:
        with pytest.raises(ValueError, match='return_geometry'):
            _ = cell.vertices
    answer = match_realized_pairs(points, domain=domain, constraints=observations,
                                  weights=[0., 0.], tessellation_check='none',
                                  return_boundary_measure=True)
    assert answer.boundary_measure.tolist() == [1.]
    assert seen[-1].contacts.products == {'identity', 'measures'}


@pytest.mark.parametrize('dim', [2, 3])
def test_property_scalar_uses_captured_local_operands_without_identity(
        dim, monkeypatch):
    api, _, _ = setup_case(dim, 'box', (False,) * dim)
    offset = 2.**30
    domain_class = importlib.import_module(
        'pyvoro2.planar' if dim == 2 else 'pyvoro2').Box
    domain = domain_class(((offset, offset+1.),)*dim)
    points = offset + np.random.default_rng(77).uniform(.1, .9, (6, dim))
    result = api.compute(points, domain=domain, contacts='retain')
    measured = copy.copy(result).derive_contacts(measures=True)
    assert measured.products == {'measures'}
    assert result.has_contact_evidence and result.contacts is None
    from pyvoro2._internal import boundary_properties
    computed = []
    actual_measure = boundary_properties.observed_measure

    def observe(vertices):
        computed.append(vertices)
        return actual_measure(vertices)

    monkeypatch.setattr(boundary_properties, 'observed_measure', observe)
    module = importlib.import_module('pyvoro2.' + (
        'edge_properties' if dim == 2 else 'face_properties'))
    annotate = getattr(module, 'annotate_' + (
        'edge_properties' if dim == 2 else 'face_properties'))
    cells = result.to_cells()
    annotate(cells, domain)
    assert result.contacts is None
    kind, scalar = ('edges', 'length') if dim == 2 else ('faces', 'area')
    assert computed == [measured[b['occurrence']].local_vertices
                        for cell in cells for b in cell[kind]]
    rounded_differs = False
    for cell in cells:
        for boundary in cell[kind]:
            value = measured[boundary['occurrence']].measure
            assert boundary[scalar] == value
            assert boundary['other_site'] is None
            raw = tuple(tuple(cell['vertices'][i]) for i in boundary['vertices'])
            rounded_differs |= geometry.observed_measure(raw) != value
    assert rounded_differs  # The absolute-coordinate fallback would fail this control.


class ExactTypeOnly(str):
    def __eq__(self, other):
        return type(other) is type(self) and str.__eq__(self, other)


class EqualToAllStrings(str):
    def __eq__(self, other):
        return isinstance(other, str)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('string', [str, np.str_, ExactTypeOnly, EqualToAllStrings])
@pytest.mark.parametrize('entry', ['compute', 'result', 'table'])
@pytest.mark.parametrize('product', ['identity', 'reciprocal'])
def test_product_dispatch_uses_canonical_string(dim, string, entry, product):
    api, domain, points = setup_case(dim, 'box', (False,)*dim)
    expected = {'identity'} | ({'reciprocal'} if product == 'reciprocal' else set())
    if entry == 'compute':
        result = api.compute(points, domain=domain, contacts=string(product))
        table = result.require_contacts()
    else:
        result = api.compute(points, domain=domain, contacts='retain')
        source = result if entry == 'result' else result.derive_contacts(measures=True)
        table = source.derive_contacts(string(product))
        if entry == 'table':
            expected.add('measures')
    assert table.products == expected


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('string', [np.str_, ExactTypeOnly, EqualToAllStrings])
def test_canonical_retain_never_materializes_products(dim, string):
    api, domain, points = setup_case(dim, 'box', (False,)*dim)
    result = api.compute(points, domain=domain, contacts=string('retain'))
    assert result.contacts is None and result._contact_capture is not None
    for source in (result, result.derive_contacts('identity')):
        with pytest.raises(ValueError):
            source.derive_contacts(string('retain'))


def result_from_capture(capture, contacts=None):
    """Provide unit measures for synthetic charts in publication controls."""
    from pyvoro2._internal.native_evidence import LocalData, _ArraySnapshot
    from pyvoro2.result import _build_tessellation_result

    e = capture.evidence
    empty = np.array([not g.computed for g in e.generators])
    data = LocalData(
        domain=e.domain, mode=e.mode, external_ids=e.external_ids,
        periodic_axes=e._periodic_axes, sites=e._source_points,
        shifts=e._reference_arrays[1], anchors=e._reference_arrays[3],
        measures=_ArraySnapshot.capture((~empty).astype(float)),
        empty_mask=_ArraySnapshot.capture(empty), input_weights=e._input_weights,
        backend_radii=e._backend_radii, representation_shift=e._representation_shift,
        reporting_matrix=e.reporting_matrix, reporting_origin=e.reporting_origin,
        reporting_parity=e.reporting_parity, generators=e.generators,
        geometry=False, capture=capture)
    return _build_tessellation_result(data, contacts)


def constrained_duplicate_capture(dim, bad_reference):
    # Audit analytic control: outward +/-x separator at x=1/2, plus a
    # second original directed occurrence; no native roundoff is involved.
    from itertools import product
    from pyvoro2._internal.native_evidence import (
        ContactCapture, NativeEvidence, NativeGenerator, _ArraySnapshot)
    api, domain, _ = setup_case(dim, 'box', (False,)*dim)
    vertices = tuple(product((-.5, .5), repeat=dim))
    slots = ((2, 3), (1, 0)) if dim == 2 else ((4, 5, 7, 6), (0, 2, 3, 1))
    generators = []
    for owner, face in enumerate(slots):
        boundary = NativeBoundary(0, face, 1-owner)
        boundaries = ((boundary, replace(boundary, ordinal=1))
                      if owner == 0 else (boundary,))
        generators.append(NativeGenerator(owner, None, True, vertices, boundaries))
    anchors = np.zeros((2, dim))
    anchors[1, 0] = 1.
    submitted = anchors.copy()
    if bad_reference:
        submitted[1, -1] += .125
    arrays = tuple(_ArraySnapshot.capture(a) for a in (
        submitted, np.zeros((2, dim), np.int64), np.eye(dim), anchors,
        np.ones(2, bool)))
    evidence = NativeEvidence(
        arrays, (False,)*dim, tuple(generators), (7, 11),
        _ArraySnapshot.capture(submitted), domain, 'standard', None, None, None,
        tuple(map(tuple, np.eye(dim))), (0.,)*dim, 1)
    return ContactCapture(evidence, 0.)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('bad_reference', [False, True])
def test_constrained_upgrade_reconciles_identity_reasons_before_multiplicity(
        dim, bad_reference, monkeypatch):
    capture = constrained_duplicate_capture(dim, bad_reference)
    monkeypatch.setattr(engine, '_WORK_LIMIT', 1)
    previous = engine.attribute(capture.evidence, 0., _capture=capture,
                                products={'identity', 'measures'})
    assert [r.search_work for r in previous] == [(0, 1)]*3
    with monkeypatch.context() as m:
        m.setattr(engine, 'observed_measure', fail)
        updated = previous.derive_contacts('reciprocal')
    assert updated._capture is previous._capture
    for old, new in zip(previous, updated):
        assert (new.adjacent_cell, new.anchor_shift,
                new.effective_shift, new.measure) == (
            old.adjacent_cell, old.anchor_shift, old.effective_shift, old.measure)
        assert new.search_work == (1, 1) and new.reciprocal is None
        assert {'reciprocal_incomplete', 'local_incomplete'} <= set(new.issues)
        assert ('duplicate_directed_identity' in new.issues) == (new.occurrence[0] == 7)
        assert ('effective_unavailable' in new.issues) == bad_reference
    assert updated.is_complete(reference='anchor')
    assert updated.is_complete(reference='effective') == (not bad_reference)
    assert not updated.is_complete(reference='anchor', reciprocal=True)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('reverse', [False, True])
def test_upgrade_rejects_wall_intercell_conflicts(dim, reverse):
    api, domain, points = setup_case(dim, 'box', (False,)*dim)
    table = api.compute(points, domain=domain, contacts='identity').contacts
    wall = next(r for r in table if r.wall is not None)
    contact = next(r for r in table if r.anchor_shift is not None)
    intercell = replace(contact, occurrence=wall.occurrence)
    old, new = (intercell, wall) if reverse else (wall, intercell)
    with pytest.raises(RuntimeError, match='conflict'):
        engine._preserve_identity(old, new)
