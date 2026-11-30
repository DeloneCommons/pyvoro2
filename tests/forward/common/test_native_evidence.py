"""Same-operation, privately owned native operands and local boundary evidence."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import product

import numpy as np
import pytest


VARIANTS = [(2, 'box', (False,) * 2), (3, 'box', (False,) * 3)]
VARIANTS += [(d, 'rectangle', m) for d in (2, 3)
             for m in product((False, True), repeat=d)]
VARIANTS += [(3, 'periodic', sign) for sign in (-1, 1)]


def setup_case(dim, kind, mask):
    import pyvoro2.api as spatial
    import pyvoro2.planar.api as planar
    from pyvoro2 import Box, OrthorhombicCell, PeriodicCell
    from pyvoro2.planar import Box as Box2, RectangularCell

    api = planar if dim == 2 else spatial
    points = np.array([[.75] * dim, [.25] * dim, [.5, .125] + [.375] * (dim - 2)])
    if kind == 'periodic':
        basis = np.array([[0., 1., 0.], [-1., .25, 0.], [0., .125, float(mask)]])
        domain = PeriodicCell(basis, origin=(3., -2., .125))
        points = points @ basis + domain.origin
    else:
        cls = (Box2 if dim == 2 else Box) if kind == 'box' else (
            RectangularCell if dim == 2 else OrthorhombicCell)
        domain = cls(((0., 1.),) * dim,
                     **({'periodic': mask} if kind == 'rectangle' else {}))
    return api, domain, points


@pytest.mark.parametrize('dim,kind,mask', VARIANTS)
@pytest.mark.parametrize('representation', ['standard', 'weights', 'radii'])
def test_native_evidence_matrix_one_operation(
    monkeypatch, dim, kind, mask, representation,
):
    api, domain, points = setup_case(dim, kind, mask)
    core = api._require_core2d() if dim == 2 else api._require_core()
    mode = 'standard' if representation == 'standard' else 'power'
    name = f'compute_{"periodic" if kind == "periodic" else "box"}_{mode}'
    actual = getattr(core, name)
    prepare = api.prepare_generators
    native_calls, preparations = [], []

    def native(*args):
        cells = actual(*args)
        native_calls.append((args, deepcopy(cells)))
        return cells[::-1]  # Association must never depend on output/block order.

    def preparation(*args, **kwargs):
        value = prepare(*args, **kwargs)
        preparations.append(value)
        return value

    monkeypatch.setattr(core, name, native)
    monkeypatch.setattr(api, 'prepare_generators', preparation)
    kwargs = dict(mode=mode)
    if mode == 'power':
        kwargs[representation] = [1/1024, 2/1024, 0.]
    output, evidence = api._compute_with_native_evidence(
        points, domain=domain, ids=[91, 4, 37], blocks=(2,) * dim,
        output='cells', **kwargs)
    assert len(native_calls) == len(preparations) == 1
    assert evidence.external_ids == (91, 4, 37)
    assert evidence.domain == domain
    assert evidence.mode == mode
    np.testing.assert_array_equal(evidence.source_points, points)
    np.testing.assert_array_equal(evidence.reference.submitted,
                                  preparations[0].native_points)
    np.testing.assert_array_equal(evidence.reference.preparation_shifts,
                                  preparations[0].remap_shifts)
    assert evidence.reference.anchor_present.tolist() == [True] * 3
    assert tuple(g.internal_id for g in evidence.generators) == (0, 1, 2)
    native_cells = {c['id']: c for c in native_calls[0][1]}
    for g in evidence.generators:
        assert g.computed
        cell = native_cells[g.internal_id]
        anchor = evidence.reference.anchors[g.internal_id]
        np.testing.assert_array_equal(anchor, cell['site'])
        expected_radius = (None if mode == 'standard' else
                           native_calls[0][0][2][g.internal_id])
        assert g.radius == expected_radius
        np.testing.assert_allclose(np.array(g.local_vertices) + anchor,
                                   cell['vertices'], rtol=0, atol=2e-16)
        boundaries = cell['edges' if dim == 2 else 'faces']
        assert len(g.boundaries) == len(boundaries)
        for ordinal, (b, raw) in enumerate(zip(g.boundaries, boundaries)):
            assert b.ordinal == ordinal
            assert b.native_label == raw['adjacent_cell']
            assert b.vertices == tuple(raw['vertices'])
    assert {c['id'] for c in output} == {91, 4, 37}
    assert evidence.reporting_parity == (mask if kind == 'periodic' else 1)
    if kind == 'periodic':
        # Reporting reverses each reflected face cycle, evidence stays native.
        for raw in output:
            g = evidence.generators[evidence.external_ids.index(raw['id'])]
            expected = g.boundaries[0].vertices
            if mask < 0:
                expected = expected[::-1]
            assert tuple(raw['faces'][0]['vertices']) == expected


@pytest.mark.parametrize('dim,kind,mask', VARIANTS)
@pytest.mark.parametrize('representation', ['weights', 'radii'])
def test_native_empty_sites_retain_stored_operands(dim, kind, mask, representation):
    api, domain, points = setup_case(dim, kind, mask)
    power = {representation: [0., 16. if representation == 'weights' else 4.]}
    cells, evidence = api._compute_with_native_evidence(
        points[:2], domain=domain, mode='power', **power,
        include_empty=True, output='cells')
    assert evidence.reference.anchor_present.tolist() == [True, True]
    np.testing.assert_array_equal(evidence.reference.anchors,
                                  evidence.reference.submitted)
    hidden, visible = evidence.generators
    assert hidden.radius == 0. and not hidden.computed
    assert hidden.local_vertices == hidden.boundaries == ()
    assert visible.radius == 4. and visible.computed
    assert next(c for c in cells if c['id'] == 0)['empty']


@pytest.mark.parametrize('dim', [2, 3])
def test_direct_local_vertices_survive_large_reporting_origin(dim):
    api, _, _ = setup_case(dim, 'box', (False,) * dim)
    origin = 2.**40
    domain = api.Box(((origin, origin + 2.),) * dim)
    points = np.full((2, dim), origin + .25)
    points[1, 0] = origin + 1. + 2.**-12
    cells, evidence = api._compute_with_native_evidence(
        points, domain=domain, blocks=(1,) * dim, output='cells')
    g = evidence.generators[0]
    face = next(b for b in g.boundaries if b.native_label == 1)
    expected = float((Fraction(points[1, 0]) - Fraction(points[0, 0])) / 2)
    assert {g.local_vertices[v][0] for v in face.vertices} == {expected}
    raw = next(c for c in cells if c['id'] == 0)
    # An offset reconstructed from the public global vertices has lost a bit.
    assert any(raw['vertices'][v][0] - points[0, 0] != expected
               for v in face.vertices)


@pytest.mark.parametrize('dim', [2, 3])
def test_evidence_ownership_and_capture_without_raw_geometry(monkeypatch, dim):
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    radii = np.array([.125, .25, 0.])
    boundary_flag = 'return_edges' if dim == 2 else 'return_faces'
    kwargs = dict(domain=domain, output='cells', mode='power', radii=radii,
                  return_vertices=False, return_adjacency=False,
                  **{boundary_flag: False})
    cells, evidence = api._compute_with_native_evidence(points, **kwargs)
    assert all(g.local_vertices and g.boundaries for g in evidence.generators)
    assert all('vertices' not in c for c in cells)
    saved = evidence.reference.anchors.copy()
    points[:] = 100
    radii[:] = 100
    cells[0]['site'][:] = [100] * dim
    np.testing.assert_array_equal(evidence.reference.anchors, saved)
    assert evidence.power_input.backend_radii.tolist() == [.125, .25, 0.]
    for a in (evidence.reference.anchors, evidence.reference.submitted,
              evidence.reference.preparation_shifts, evidence.reference.lattice,
              evidence.reference.anchor_present, evidence.source_points,
              evidence.power_input.backend_radii):
        with pytest.raises(ValueError):
            a.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        evidence.generators[0].computed = False

    def forbidden(*args, **kwargs):
        pytest.fail('ordinary compute must not allocate optional evidence')

    monkeypatch.setattr(api, 'capture_native_evidence', forbidden)
    core = api._require_core2d() if dim == 2 else api._require_core()
    actual = core.compute_box_power

    def ordinary(*args):
        assert len(args) == 8  # No native capture consumer passed.
        return actual(*args)

    monkeypatch.setattr(core, 'compute_box_power', ordinary)
    kwargs['radii'] = [.125, .25, 0.]
    api.compute(saved, **kwargs)


@pytest.mark.parametrize('dim', [2, 3])
def test_empty_evidence(dim):
    api, domain, _ = setup_case(dim, 'box', (False,) * dim)
    cells, evidence = api._compute_with_native_evidence(
        np.empty((0, dim)), domain=domain, output='cells')
    assert cells == [] and evidence.generators == ()
    assert evidence.reference.anchors.shape == (0, dim)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('damage', [
    'missing', 'duplicate', 'index', 'label', 'radius', 'vertex', 'anchor',
    'endpoints', 'disposition',
])
def test_malformed_capture_fails_operation(monkeypatch, dim, damage):
    if damage == 'endpoints' and dim == 3:
        pytest.skip('fixed endpoint arity is planar')
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    core = api._require_core2d() if dim == 2 else api._require_core()
    name = 'compute_box_power' if damage == 'radius' else 'compute_box_standard'
    actual = getattr(core, name)

    def damaged(*args):
        cells = actual(*args)
        records = args[-1]
        if damage == 'missing':
            records.pop()
        elif damage == 'duplicate':
            records.append(records[0])
        else:
            pid, anchor, radius, computed, vertices, boundaries = records[0]
            label, indices = boundaries[0]
            if damage == 'radius':
                radius = [0.]
            elif damage == 'vertex':
                vertices = (([0.],) + vertices[0][1:],) + vertices[1:]
            elif damage == 'anchor':
                anchor = (None,) + anchor[1:]
            elif damage == 'disposition':
                computed, vertices, boundaries = False, (), ()
            else:
                broken = (('bad', indices) if damage == 'label' else
                          (label, indices[:1]) if damage == 'endpoints' else
                          (label, (-1,)))
                boundaries = (broken,) + boundaries[1:]
            records[0] = (pid, anchor, radius, computed, vertices,
                          boundaries)
        return cells

    monkeypatch.setattr(core, name, damaged)
    with pytest.raises(RuntimeError, match='malformed native evidence'):
        kwargs = dict(mode='power', radii=[.1] * 3) if damage == 'radius' else {}
        api._compute_with_native_evidence(points, domain=domain, **kwargs)


@pytest.mark.parametrize('dim', [2, 3])
def test_power_representation_snapshot(dim):
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    weights = np.array([-2., -1.])
    _, evidence = api._compute_with_native_evidence(
        points[:2], domain=domain, mode='power', weights=weights)
    weights[:] = 0
    assert evidence.power_input.input_weights.tolist() == [-2., -1.]
    assert evidence.power_input.representation_shift == 2.
    assert [g.radius for g in evidence.generators] == [0., 1.]
    with pytest.raises(ValueError):
        evidence.power_input.input_weights.setflags(write=True)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('mutation', ['dtype', 'shape'])
@pytest.mark.filterwarnings('ignore:Setting the .* on a NumPy array:DeprecationWarning')
def test_array_metadata_mutation_cannot_change_evidence(dim, mutation):
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    _, evidence = api._compute_with_native_evidence(
        points[:2], domain=domain, mode='power', weights=[-1., -1.])
    getters = [
        lambda: evidence.reference.anchors,
        lambda: evidence.reference.submitted,
        lambda: evidence.reference.preparation_shifts,
        lambda: evidence.reference.lattice,
        lambda: evidence.reference.anchor_present,
        lambda: evidence.source_points,
        lambda: evidence.power_input.input_weights,
        lambda: evidence.power_input.backend_radii,
    ]
    for get in getters:
        original = get().copy()
        exposed = get()
        if mutation == 'dtype':
            exposed.dtype = np.uint8
        else:
            exposed.shape = (1, exposed.size)
        # A view's header is disposable, even though the bytes stay readonly.
        np.testing.assert_array_equal(get(), original)
        assert get().dtype == original.dtype
    assert evidence.reference.shift_offset(0, 1) == (0,) * dim


@pytest.mark.parametrize('dim', [2, 3])
def test_numeric_invalid_geometry_is_retained_without_repair(monkeypatch, dim):
    api, domain, points = setup_case(dim, 'box', (False,) * dim)
    core = api._require_core2d() if dim == 2 else api._require_core()
    actual = core.compute_box_standard

    def invalid_geometry(*args):
        cells = actual(*args)
        records = args[-1]
        pid, anchor, radius, computed, vertices, boundaries = records[0]
        vertices = ((float('nan'),) + vertices[0][1:],) + vertices[1:]
        label, indices = boundaries[0]
        boundaries = ((label, (indices[0],) * len(indices)),) + boundaries[1:]
        records[0] = pid, anchor, radius, computed, vertices, boundaries
        return cells

    monkeypatch.setattr(core, 'compute_box_standard', invalid_geometry)
    _, evidence = api._compute_with_native_evidence(points, domain=domain)
    generator = evidence.generators[0]
    assert np.isnan(generator.local_vertices[0][0])
    assert len(set(generator.boundaries[0].vertices)) == 1
