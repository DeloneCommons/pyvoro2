"""Input rows, native disposition and top incidence of the observed complex."""
from collections import Counter
import copy
import pickle

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar
from test_complex import rectangular


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('include', [False, True])
@pytest.mark.parametrize('hidden', [0, 1, 2])
@pytest.mark.parametrize('ids', [None, [91, 37, 4]])
def test_input_rows_survive_hidden_generators_and_native_block_order(
        d, include, hidden, ids):
    api = planar if d == 2 else pv
    xs = [.75, .25]  # The left block is visited first, independently of labels.
    xs.insert(hidden, .5)
    points = [[x]+[.5]*(d-1) for x in xs]
    r = api.compute(points, domain=api.Box(((0., 1.),)*d), ids=ids,
                    blocks=(2,)+(1,)*(d-1), mode='power', contacts='retain',
                    radii=[0. if x == .5 else .5 for x in xs])
    labels = tuple(range(3) if ids is None else ids)
    raw_order = labels if include else (labels[xs.index(.25)], labels[xs.index(.75)])
    raw = api.compute(points, domain=r.domain, ids=ids, mode='power',
                      blocks=(2,)+(1,)*(d-1), output='cells', include_empty=include,
                      radii=[0. if x == .5 else .5 for x in xs])
    assert tuple(c['id'] for c in raw) == raw_order
    assert tuple(c.site_id for c in r.cells) == labels
    g = r.derive_complex()
    g.raise_for_status()
    assert tuple(c.site_id for c in r.cells) == labels
    assert g.site_ids == tuple(r.ids) == labels
    assert [c.site_id for c in g.cells] == list(labels)
    assert g.empty_mask.dtype == np.bool_ and g.empty_mask.shape == (3,)
    assert not g.empty_mask.flags.writeable
    assert g.empty_mask.tolist() == r.empty_mask.tolist() == [
        i == hidden for i in range(3)]
    assert np.count_nonzero(~g.empty_mask) == 2
    assert 'sites=3' in repr(g) and 'active_regions=2' in repr(g)
    top = g.boundary_arrays(d)
    offsets = [0, 2*d, 4*d]
    offsets.insert(hidden, offsets[hidden])
    assert top.offsets.tolist() == offsets
    for i, c in enumerate(g.cells):
        assert c.id == c.site_index == i
        assert c == g.cells.by_id(r.ids[i])
        assert c.anchor == g.native_anchor(c.site_id) == tuple(points[i])
        assert c.is_empty is (i == hidden)
        local = c.local_area if d == 2 else c.local_volume
        shared = c.area if d == 2 else c.volume
        assert local == r.cell_measures[i]
        if c.is_empty:
            assert local == shared == 0.
            assert c.local_centroid is c.centroid is None
            assert not r.contacts.for_cell(c.site_id)
            assert c.boundary == c.coboundary == c.vertices == c.edges == c.faces == ()
            continue
        assert local == pytest.approx(.5, abs=1e-15)
        assert shared == pytest.approx(.5, abs=1e-15)
        assert c.local_centroid == pytest.approx(points[i], abs=1e-15)
        assert c.centroid == pytest.approx(points[i], abs=1e-15)
        uses = slice(*top.offsets[i:i+2])
        assert list(zip(top.child_ids[uses], map(tuple, top.shifts[uses]),
                        top.signs[uses])) == [
            (a.child.id, a.child.shift, a.sign) for a in c.boundary]
        assert all(a in a.child.coboundary for a in c.boundary)
    shared, = (f for f in (g.edges if d == 2 else g.faces) if f.wall is None)
    active = tuple(c for c in g.cells if not c.is_empty)
    assert tuple(a.parent for a in shared.coboundary) == shared.cells == active
    assert sorted(a.sign for a in shared.coboundary) == [-1, 1]
    assert all(v.cells == active for v in shared.vertices)


def test_positions_and_external_ids_are_distinct_exact_addresses():
    r = planar.compute([[.75, .5], [.25, .5]], domain=planar.Box(((0., 1.),)*2),
                       ids=[1, 0], complex='established')
    g = r.complex
    cells = g.cells
    assert cells[0] != cells.by_id(0)
    assert cells[-1] == cells[np.uint64(1)] == cells.by_id(np.int64(0))
    assert cells[::-1] == (cells[1], cells[0])
    assert cells[np.int64(-2):1] == (cells[0],)
    with pytest.raises(TypeError):
        cells[0] = cells[1]
    for bad in (True, np.bool_(False), 0., '1', None, np.array(1)):
        with pytest.raises(ValueError):
            cells[bad]
        with pytest.raises(ValueError):
            cells.by_id(bad)
    for i in (-3, 2, 2**100):
        with pytest.raises(IndexError):
            cells[i]
        with pytest.raises(KeyError):
            cells.by_id(i)
    assert not hasattr(g, 'cell_for_site') and not hasattr(g, 'cell_site_ids')


@pytest.mark.parametrize('d', [2, 3])
def test_one_active_periodic_owner_keeps_repeated_uses_and_winding(d):
    api, domain = rectangular((True,)*d)
    points = np.full((17, d), .5)
    points[:, 0] = np.arange(1, 18)/32
    weights = np.zeros(17)
    weights[8] = 16.
    r = api.compute(points, domain=domain, ids=np.arange(17)[::-1]+91,
                    mode='power', weights=weights, complex='established')
    g = r.complex
    assert np.flatnonzero(~g.empty_mask).tolist() == [8]
    assert g.boundary_arrays(d).offsets.tolist() == [0]*9 + [2*d]*9
    assert {p.id for v in g.vertices for p in v.cells} == {8}
    assert len(g.vertices[0].cells) == 2**d
    cell = g.cells[8].translated((2, -3, 1)[:d])
    assert len(set(a.child for a in cell.boundary)) == 2*d
    assert len({a.child.id for a in cell.boundary}) == d
    unshifted, squared = Counter(), Counter()
    for a in cell.boundary:
        assert a in a.child.coboundary
        assert len(a.child.coboundary) == 2 and a.child.wall is None
        unshifted[a.child.id] += a.sign
        for b in a.child.boundary:
            squared[b.child] += a.sign*b.sign
    assert not any(unshifted.values()) and not any(squared.values())


@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('copier', [
    copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
def test_hidden_images_outlive_raw_records_and_result(d, copier):
    api, domain = rectangular((False,)+(True,)*(d-1))
    r = api.compute([[x]+[.5]*(d-1) for x in (.25, .5, .75)], domain=domain,
                    mode='power', radii=[.5, 0., .5], ids=[91, 37, 4],
                    contacts='retain', return_geometry=False)
    raw = r.to_cells()
    raw.clear()
    with pytest.raises(ValueError):
        r.empty_mask.setflags(write=True)
    g = r.derive_complex()
    delta = (0, -3, 1)[:d]
    image = g.cells.by_id(37).translated(delta)
    other, graph, cells, hidden = copier((r, g, g.cells, image))
    assert other.derive_complex() is graph
    assert hidden == cells[1].translated(delta)
    assert hidden == graph.cells.by_id(37).translated(delta)
    assert hidden != image
    mask = graph.empty_mask
    assert not mask.flags.writeable
    mask.setflags(write=True)
    mask.resize((1, 3))
    mask[:] = False
    del r, g, other, cells
    assert graph.empty_mask.tolist() == [False, True, False]
    del graph
    for c in (image, hidden):
        assert c.is_empty and c.id == c.site_index == 1 and c.site_id == 37
        assert c.anchor == tuple(.5+x for x in delta)
        assert (c.local_area if d == 2 else c.local_volume) == 0.
        assert (c.area if d == 2 else c.volume) == 0.
        assert c.local_centroid is c.centroid is None
        assert c.vertices == c.edges == c.faces == c.boundary == c.coboundary == ()
        assert len({c, c.translated((0,)*d), c.translated(delta)}) == 2


@pytest.mark.parametrize('d', [2, 3])
def test_exact_power_collapse_preserves_native_disposition_and_refuses(d):
    # Both cuts of the middle generator coincide at x=.5. The planar native
    # cell has zero area but was computed. The 3D pair lacks reciprocal sides.
    api = planar if d == 2 else pv
    r = api.compute([[x]+[.5]*(d-1) for x in (.25, .5, .75)],
                    domain=api.Box(((0., 1.),)*d), mode='power',
                    radii=[.25, 0., .25], ids=[91, 37, 4], complex='established')
    assert r.cell_measures[1] == 0.
    assert r._contact_capture.evidence.generators[1].computed is (d == 2)
    assert r.empty_mask.tolist() == [False, d == 3, False]
    g = r.complex
    assert g.status == 'refused'
    if d == 3:
        assert all(issue.code == 'missing_reciprocal' for issue in g.issues)
    for read in (lambda: g.cells, lambda: g.empty_mask, lambda: g.boundary_arrays(d),
                 lambda: g.metric, lambda: g.native_anchor(37)):
        with pytest.raises(pv.ComplexError):
            read()
