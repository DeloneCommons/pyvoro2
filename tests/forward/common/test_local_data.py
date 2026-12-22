"""Private same-solve local output, independent of optional contact work."""
import itertools

import numpy as np
import pytest

from test_native_evidence import setup_case, VARIANTS


@pytest.mark.parametrize('d,kind,mask', VARIANTS)
@pytest.mark.parametrize('power', ['standard', 'radii', 'weights'])
def test_local_input_rows_and_original_slots(monkeypatch, d, kind, mask, power):
    api, domain, points = setup_case(d, kind, mask)
    kwargs = dict(ids=[91, 4, 37], blocks=(2,)*d, domain=domain)
    if power != 'standard':
        kwargs.update(mode='power', **{power: [.01, .02, 0.]})
    raw, ev = api._compute_with_native_evidence(points, output='cells', **kwargs)
    by_id = {c['id']: c for c in raw}
    core = api._require_core2d() if d == 2 else api._require_core()
    name = 'compute_' + ('periodic' if kind == 'periodic' else 'box')
    name += '_' + kwargs.get('mode', 'standard')
    original = getattr(core, name)
    calls = []

    def reverse(*args):
        rows = original(*args)
        calls.append(len(rows))
        return rows[::-1]

    monkeypatch.setattr(core, name, reverse)
    for geometry, retain in itertools.product((False, True), repeat=2):
        data = api._compute_local(points, return_geometry=geometry,
                                  contacts='retain' if retain else None, **kwargs)
        assert data.external_ids == (91, 4, 37)
        np.testing.assert_array_equal(data.sites.view(), points)
        np.testing.assert_array_equal(data.anchors.view(), ev.reference.anchors)
        np.testing.assert_array_equal(data.shifts.view(),
                                      ev.reference.preparation_shifts)
        assert data.reporting_matrix == ev.reporting_matrix
        assert data.reporting_origin == ev.reporting_origin
        assert data.reporting_parity == ev.reporting_parity
        assert data.periodic_axes == ev._periodic_axes
        assert data.geometry is geometry
        assert (data.capture is not None) is retain
        if retain:
            evidence = data.capture.evidence
            assert evidence.generators is data.generators
            assert evidence._source_points is data.sites
            assert evidence._reference_arrays[3] is data.anchors
            assert evidence._reference_arrays[1] is data.shifts
        for i, g in enumerate(data.generators):
            c = by_id[data.external_ids[i]]
            assert g.internal_id == i and g.computed
            assert data.measures.view()[i] == c['area' if d == 2 else 'volume']
            if geometry or retain:
                assert g.local_vertices == ev.generators[i].local_vertices
                assert g.boundaries == ev.generators[i].boundaries
                assert g.radius == ev.generators[i].radius
            else:
                assert g.local_vertices == g.boundaries == ()
            if geometry:
                step = data.reporting_parity
                assert g.adjacency == tuple(tuple(a[::step]) for a in c['adjacency'])
            else:
                assert g.adjacency == ()
    assert calls == [len(points)]*4


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('geometry', [True, False])
def test_plain_local_work_and_hidden_anchors(monkeypatch, d, geometry):
    api, box, _ = setup_case(d, 'box', (False,)*d)

    def unexpected(*args, **kwargs):
        pytest.fail('plain local output must skip optional contact capture/search')

    monkeypatch.setattr(api, 'capture_native_evidence', unexpected)
    monkeypatch.setattr(api, 'attribute', unexpected)
    core = api._require_core2d() if d == 2 else api._require_core()
    original = core.compute_box_power

    def inspect(*args):
        assert args[-3:] == ((geometry,)*3, None, True)
        rows = original(*args)
        if not geometry:
            assert all(row[4:7] == ((), (), ()) for row in rows)
        return rows

    monkeypatch.setattr(core, 'compute_box_power', inspect)
    for hidden in range(3):
        xs = [.75, .25]
        xs.insert(hidden, .5)
        points = np.array([[x]+[.5]*(d-1) for x in xs])
        data = api._compute_local(
            points, domain=box, mode='power', ids=[91, 37, 4], blocks=(2,)+(1,)*(d-1),
            radii=[0. if x == .5 else .5 for x in xs], return_geometry=geometry)
        points[:] = 99
        np.testing.assert_array_equal(data.anchors.view()[:, 0], xs)
        assert tuple(data.sites.view()[:, 0]) == tuple(xs)
        assert data.measures.view()[hidden] == 0.
        assert data.empty_mask.view().tolist() == [i == hidden for i in range(3)]
        g = data.generators[hidden]
        assert not g.computed and not g.boundaries and not g.local_vertices
        assert data.capture is None
        for snapshot in (data.measures, data.sites, data.anchors, data.shifts,
                         data.empty_mask, data.backend_radii):
            with pytest.raises(ValueError):
                snapshot.view().setflags(write=True)
    empty = api._compute_local(np.empty((0, d)), domain=box, return_geometry=geometry)
    assert empty.anchors.shape == empty.sites.shape == empty.shifts.shape == (0, d)
    assert empty.measures.shape == empty.empty_mask.shape == (0,)
    assert empty.generators == ()


def test_native_disposition_not_measure():
    api, box, _ = setup_case(2, 'box', (False, False))
    data = api._compute_local([[x, .5] for x in (.25, .5, .75)], domain=box,
                              mode='power', radii=[.25, 0., .25])
    assert data.measures.view()[1] == 0.
    assert data.generators[1].computed and not data.empty_mask.view()[1]


def test_plain_native_offsets_survive_reporting_rounding():
    from pyvoro2 import PeriodicCell, api
    origin = (2.**54,)*3
    data = api._compute_local([origin], domain=PeriodicCell(np.eye(3), origin=origin))
    g, = data.generators
    assert len(set(g.local_vertices)) == 8
    assert np.abs(g.local_vertices) == pytest.approx(np.full((8, 3), .5))
    assert data.capture is None and data.reporting_origin == origin
    assert len(g.boundaries) == 6


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('damage', ['missing', 'duplicate', 'index', 'anchor',
                                    'disposition', 'measure', 'adjacency', 'slot'])
def test_checked_local_readback(monkeypatch, d, damage):
    api, box, points = setup_case(d, 'box', (False,)*d)
    core = api._require_core2d() if d == 2 else api._require_core()
    original = core.compute_box_standard

    def damaged(*args):
        rows = original(*args)
        if damage == 'missing':
            return rows[1:]
        if damage == 'duplicate':
            return rows + rows[:1]
        row = list(rows[0])
        if damage == 'index':
            row[0] = len(rows)
        elif damage == 'anchor':
            row[1] = (float('nan'),)*d
        elif damage == 'disposition':
            row[3] = False
        elif damage == 'measure':
            row[7] = -1.
        elif damage == 'adjacency':
            row[6] = ((-1,),) + row[6][1:]
        else:
            row[5] = ((0, (0, -1)),) + row[5][1:]
        rows[0] = tuple(row)
        return rows

    monkeypatch.setattr(core, 'compute_box_standard', damaged)
    with pytest.raises(RuntimeError, match='malformed native'):
        api._compute_local(points, domain=box)


@pytest.mark.parametrize('d', [2, 3])
def test_preparation_sign_and_single_stored_power_image(monkeypatch, d):
    api, box, _ = setup_case(d, 'rectangle', (True,)*d)
    points = np.full((17, d), .5)
    points[:, 0] = np.arange(1, 18)/32 + np.arange(-8, 9)
    weights = np.zeros(17)
    weights[8] = 16.
    count = []
    prepare = api.prepare_generators

    def once(*args, **kwargs):
        count.append(1)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(api, 'prepare_generators', once)
    data = api._compute_local(points, domain=box, mode='power', weights=weights,
                              contacts='retain', return_geometry=False)
    assert count == [1]
    assert data.shifts.view()[:, 0].tolist() == list(range(-8, 9))
    np.testing.assert_array_equal(data.anchors.view() + data.shifts.view(), points)
    assert np.flatnonzero(~data.empty_mask.view()).tolist() == [8]
    assert data.measures.view()[8] == pytest.approx(1.)
    assert data.input_weights is data.capture.evidence._input_weights
    assert data.backend_radii is data.capture.evidence._backend_radii
    assert data.generators[8].boundaries and not data.generators[8].adjacency
