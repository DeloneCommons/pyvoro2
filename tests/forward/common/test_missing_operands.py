"""Both native backends must see only complete scientific operands."""

from collections.abc import Sequence
from fractions import Fraction

import numpy as np
import pytest

import pyvoro2 as pv
from pyvoro2 import planar


@pytest.fixture(params=[2, 3])
def case(request):
    d = request.param
    api, cell = ((planar, planar.RectangularCell) if d == 2
                 else (pv, pv.OrthorhombicCell))
    box = api.Box(((0., 1.),) * d)
    points = np.array([[.25] + [.5] * (d-1), [.75] + [.5] * (d-1)])
    return api, box, cell(box.bounds), points


def complete(data):
    return np.asarray(data), np.ma.array(data), np.ma.array(data, mask=False)


def missing(data, index):
    array = np.ma.array(data, mask=False, copy=True)
    array.mask[index] = True
    return array


class Rows:
    """NumPy accepts integer indexing without Sequence registration."""

    def __init__(self, *rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class OptionalRows(Rows):
    @property
    def __array_interface__(self):
        return self.rows.__array_interface__


class SequenceRows(OptionalRows, Sequence):
    pass


@pytest.mark.parametrize('rows', [Rows, OptionalRows, SequenceRows])
@pytest.mark.parametrize('x,owner', [(.375, 11), (.625, 22)])
def test_indexable_queries_checked_before_native_dispatch(
    case, monkeypatch, rows, x, owner,
):
    api, box, _, points = case
    d = points.shape[1]
    query = [x] + [.5] * (d-1)
    for row in complete(query):
        queries = rows(row)
        out = api.locate(points, queries, domain=box, ids=[11, 22])
        assert out['owner_id'].tolist() == [owner]

    def dispatch():
        pytest.fail('must reject missing coordinates before loading the native core')

    monkeypatch.setattr(api.api, '_require_core2d' if d == 2 else '_require_core',
                        dispatch)
    row.mask[0] = True
    for bad in (queries, [rows(missing(x, ()), *query[1:])]):
        with pytest.raises(ValueError, match='queries.*masked'):
            api.locate(points, bad, domain=box, ids=[11, 22])
    assert row.mask[0] and row.data[0] == x


@pytest.mark.parametrize('rows', [Rows, OptionalRows])
@pytest.mark.parametrize('storage', [list, np.ma.array])
def test_indexable_rows_are_frozen_as_the_producer_advances(case, rows, storage):
    api, box, _, points = case

    class Reused(rows):
        def __getitem__(self, index):
            x = super().__getitem__(index)
            assert index not in seen
            seen.add(index)
            buffer[0] = x
            return buffer

    seen = set()
    buffer = storage(points[0].copy())
    out = api.locate(points, Reused(.375, .625), domain=box, ids=[11, 22])
    assert out['owner_id'].tolist() == [11, 22]
    seen.clear()
    with pytest.raises(ValueError, match='queries.*masked'):
        api.locate(points, Reused(.375, np.ma.masked), domain=box, ids=[11, 22])


@pytest.mark.parametrize('protocol', [
    '__array_struct__', '__array_interface__', '__array__',
])
def test_instance_array_export_takes_priority_over_indexing(case, protocol):
    api, box, _, points = case
    tail = [.5] * (points.shape[1] - 1)

    class Query(Rows):
        def __getitem__(self, k):
            pytest.fail('indexing would read unrelated metadata')

    query = Query([.625, *tail])
    coords = np.array([[.375, *tail]])
    setattr(query, protocol, getattr(coords, protocol))
    out = api.locate(points, query, domain=box, ids=[11, 22])
    assert out['owner_id'].tolist() == [11]


def test_query_export_is_resolved_once_per_call(case):
    api, box, _, points = case

    class Query(Rows):
        reads = 0

        @property
        def __array_interface__(self):
            self.reads += 1
            return self.rows[self.reads - 1].__array_interface__

        def __len__(self):
            pytest.fail('a working array export takes priority over rows')

    query = Query(*(np.array([[x, *points[0, 1:]]]) for x in (.375, .625)))
    for count, owner in enumerate((11, 22), 1):
        out = api.locate(points, query, domain=box, ids=[11, 22])
        assert out['owner_id'].tolist() == [owner]
        assert query.reads == count


@pytest.mark.parametrize('dtype', ['i8', '>i8'])
def test_forward_id_buffers_match_arrays(case, dtype):
    api, box, _, points = case
    ids = np.array([11, 22], dtype=dtype)
    expected = api.compute(points, domain=box, ids=ids)
    actual = api.compute(points, domain=box, ids=ids.data)
    assert actual.ids.tolist() == expected.ids.tolist() == [11, 22]
    np.testing.assert_array_equal(actual.cell_measures, expected.cell_measures)


@pytest.mark.parametrize('x,w,owner', [(.375, 0., 11), (.625, .125, 22)])
def test_two_sites_have_known_owners_and_measures(case, x, w, owner):
    api, box, _, points = case
    queries = [[x] + [.5] * (points.shape[1]-1)]
    for q, weights in zip(complete(queries), complete([0., w])):
        located = api.locate(points, q, domain=box, ids=[11, 22])
        assert located['owner_id'].tolist() == [owner]
        result = api.compute(points, domain=box, mode='power', weights=weights)
        np.testing.assert_allclose(result.cell_measures, [.5-w, .5+w], atol=1e-14)
    with pytest.raises(ValueError, match='queries.*masked'):
        api.locate(points, missing(queries, (0, 0)), domain=box, ids=[11, 22])
    with pytest.raises(ValueError, match='weights.*masked'):
        api.compute(points, domain=box, mode='power', weights=missing([0., w], 1))


@pytest.mark.parametrize('operation', ['compute', 'locate', 'ghost_cells'])
@pytest.mark.parametrize('power', [False, True])
@pytest.mark.parametrize('hidden', [0, 1])
def test_preflight_before_native_dispatch(case, monkeypatch, operation, power, hidden):
    api, box, cell, points = case
    d = points.shape[1]
    points[0, 0] += hidden / 16
    args = dict(points=points, ids=[2**53+1+hidden, 2**53+4], blocks=[2+hidden]*d)
    if operation != 'compute':
        args['queries'] = [[.375 + hidden / 4] + [.5] * (d-1)]
    if operation != 'compute' or power:
        args['radii'] = [0., hidden / 8]
    if operation == 'ghost_cells':
        args['ghost_radius'] = [hidden / 8]

    def dispatch():
        pytest.fail('must reject missing entries before loading the native core')

    monkeypatch.setattr(api.api, '_require_core2d' if d == 2 else '_require_core',
                        dispatch)
    if operation == 'compute' and power:
        with pytest.raises(ValueError, match='weights.*masked'):
            api.compute(points, domain=cell, mode='power',
                        weights=missing([0., hidden / 8], 1))
    for name, value in args.items():
        bad = missing(value, -1)
        for domain in (box, cell):
            with pytest.raises(ValueError, match=name + '.*masked'):
                getattr(api, operation)(**{**args, name: bad}, domain=domain,
                                        mode='power' if power else 'standard')
        np.testing.assert_array_equal(bad.data, value)
        assert np.all(bad.mask[-1])


@pytest.mark.parametrize('power', [False, True])
@pytest.mark.parametrize('r', [0., .125])
def test_ghost_scalar_and_empty_broadcast_and_ignored_radii(case, power, r):
    api, box, _, points = case
    d = points.shape[1]
    options = dict(domain=box, mode='power' if power else 'standard')
    for radii, ghost in zip(complete([0., r]), complete(r)):
        options['radii'] = radii
        records = api.ghost_cells(points, [[.5]*d], ghost_radius=ghost, **options)
        # Each of the two bisectors moves by the weight difference / (2 * .25).
        measure = records[0]['area' if d == 2 else 'volume']
        assert measure == pytest.approx(.25 + (2*r*r if power else 0.))
        assert api.ghost_cells(points, np.empty((0, d)), ghost_radius=ghost,
                               **options) == []
    assert api.ghost_cells(points, np.empty((0, d)),
                           ghost_radius=np.ma.array([], mask=True), **options) == []
    with pytest.raises(ValueError, match='ghost_radius.*masked'):
        api.ghost_cells(points, np.empty((0, d)), ghost_radius=missing(r, ()),
                        **options)
    if not power:
        # Shape and sign remain irrelevant for complete ignored arguments.
        ignored = np.ma.array([-1.], mask=False)
        out = api.locate(points, [[.375]+[.5]*(d-1)], domain=box, radii=ignored)
        assert out['owner_id'].tolist() == [0]
        api.ghost_cells(points, [[.5]*d], domain=box, radii=ignored,
                        ghost_radius=ignored)


@pytest.mark.parametrize('offset', [0., 1.])
def test_recheck_caller_mask_including_nested_rows_and_periodic_images(case, offset):
    api, box, cell, points = case
    d = points.shape[1]
    points[0, 0] += offset
    for data, ids in zip(complete(points), complete([2**53+1, 2**53+3])):
        assert api.duplicate_check(data, domain=cell) == ()
        assert api.Box.from_points(data).bounds[0][0] == min(points[:, 0])-2
        located = api.locate(data, [[.375]+[.5]*(d-1)], domain=cell, ids=ids)
        assert located['owner_id'].tolist() == [2**53+1]
    data.mask[0, 0] = True
    for bad in (data, [data[0], data[1]]):
        with pytest.raises(ValueError, match='points.*masked'):
            api.duplicate_check(bad, domain=cell)
        with pytest.raises(ValueError, match='points.*masked'):
            api.Box.from_points(bad)
        with pytest.raises(ValueError, match='points.*masked'):
            api.locate(bad, [[.375]+[.5]*(d-1)], domain=cell)
        with pytest.raises(ValueError, match='points.*masked'):
            cell.remap_cart(bad)
    for cls in (api.Box, type(cell)):
        with pytest.raises(ValueError, match='bounds.*masked'):
            cls(missing(box.bounds, (-1, 1)))
    with pytest.raises(ValueError, match='periodic.*masked'):
        type(cell)(box.bounds, periodic=missing([bool(offset)] * d, -1))


@pytest.mark.parametrize('method,field', [
    ('cart_to_fractional', 'points'), ('fractional_to_cart', 'fractional'),
    ('cart_to_internal', 'points'), ('internal_to_cart', 'points_internal'),
    ('wrap_cart', 'points'), ('wrap_fractional', 'fractional'),
    ('remap_cart', 'points'), ('remap_internal', 'points_internal'),
    ('wrap_internal', 'points_internal'),
])
@pytest.mark.parametrize('x', [-.25, 1.25])
def test_user_and_internal_coordinate_routes(method, field, x):
    cell = pv.PeriodicCell(np.eye(3))
    fn = getattr(cell, method)
    for data in complete([[x, .5, .5]]):
        expected = x % 1 if method.startswith(('wrap', 'remap')) else x
        np.testing.assert_array_equal(fn(data), [[expected, .5, .5]])
    with pytest.raises(ValueError, match=field + '.*masked'):
        fn(missing(data, (0, 0)))


@pytest.mark.parametrize('x', [1., 2.])
def test_periodic_vectors_and_origin(x):
    for vectors, origin in zip(complete(x*np.eye(3)), complete([x, 0., 0.])):
        cell = pv.PeriodicCell(vectors, origin=origin)
        assert cell.vectors[0] == (x, 0., 0.)
        assert cell.origin == (x, 0., 0.)
    for keyword, source in [('vectors', vectors), ('origin', origin)]:
        with pytest.raises(ValueError, match=keyword + '.*masked'):
            pv.PeriodicCell(**{'vectors': np.eye(3), keyword: missing(source, 0)})


@pytest.mark.parametrize('shift', [1, 2**53+1])
def test_exact_image_addresses_and_empty_batches(case, shift):
    api, _, cell, points = case
    d = points.shape[1]
    g = api.compute(points, domain=cell, complex='established').complex
    vertex = next(v for v in g.vertices if v.position[0] == .5)
    delta = [shift]+[0]*(d-1)
    expected = float(Fraction(1, 2) + shift)
    for index, vector in zip(complete(vertex.id), complete(delta)):
        assert g.positions(index, vector)[0] == expected
        assert vertex.translated(vector).shift[0] == shift
    for i in (0, 1):
        with pytest.raises(ValueError, match='vertex_ids.*masked'):
            g.positions(missing(i, ()), delta)
    with pytest.raises(ValueError, match='shifts.*masked'):
        g.positions([[0]], [[missing(delta, 0)]])
    with pytest.raises(ValueError, match='shift'):
        vertex.translated(missing(delta, 0))
    assert g.positions(np.ma.empty((0, 2), int),
                       np.ma.empty((0, 2, d), int)).shape == (0, 2, d)


def test_recovered_domain_fields_cannot_reach_a_backend(case, monkeypatch):
    import copy
    from dataclasses import fields
    import pickle

    api, box, cell, points = case
    d = points.shape[1]

    def dispatch():
        pytest.fail('must reject missing domain fields before native dispatch')

    monkeypatch.setattr(api.api, '_require_core2d' if d == 2 else '_require_core',
                        dispatch)
    domains = [box, cell]
    if d == 3:
        domains.append(pv.PeriodicCell(np.eye(d)))
    for domain in domains:
        assert copy.copy(domain) == pickle.loads(pickle.dumps(domain)) == domain
        for field in fields(domain):
            name = field.name
            data = getattr(domain, name)
            object.__setattr__(domain, name, missing(data, -1))
            for call in (
                lambda: copy.copy(domain),
                lambda: pickle.loads(pickle.dumps(domain)),
                lambda: api.compute(points, domain=domain),
                lambda: api.locate(points, [[.5]*d], domain=domain),
                lambda: api.ghost_cells(points, [[.5]*d], domain=domain),
                lambda: api.duplicate_check(points, domain=domain),
                lambda: api.duplicate_check(points[:0], domain=domain, wrap=False),
            ):
                with pytest.raises(ValueError, match=name):
                    call()
            if domain is not box:
                with pytest.raises(ValueError, match=name):
                    domain.remap_cart(points)
            if isinstance(domain, pv.PeriodicCell):
                for call in (domain.cart_to_fractional, domain.fractional_to_cart,
                             domain.cart_to_internal, domain.internal_to_cart,
                             domain.wrap_cart, domain.remap_internal):
                    with pytest.raises(ValueError, match=name):
                        call(points)
            object.__setattr__(domain, name, data)


def test_occurrence_lookup_rejects_a_missing_key_before_iteration(case):
    api, _, cell, points = case
    g = api.compute(points, domain=cell, complex='established').complex
    boundary = g.edges[0] if points.shape[1] == 2 else g.faces[0]
    cases = [(g.vertex_for, g.vertices[0]), (g.boundary_for, boundary)]
    if points.shape[1] == 3:
        cases.append((g.edge_for, g.edges[0]))
    for lookup, element in cases:
        key = element.representative.key
        for bad in (np.ma.masked, missing(key, 0), missing(key, -1)):
            with pytest.raises(ValueError, match='occurrence'):
                lookup(bad)
        for value in complete(key):
            assert lookup(value) == lookup(key)
