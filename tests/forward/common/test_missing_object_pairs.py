"""Incidence and plotting must consume the pair checked in each object slot."""
from types import SimpleNamespace

import numpy as np
import pytest

import pyvoro2 as spatial
from pyvoro2 import planar
from pyvoro2._internal.validation import require_unmasked


class Pair:
    """Expose a different first coordinate on a second read, or forbid it."""

    def __init__(self, x, y, *, offset=None):
        self.xy = x, y
        self.offset = offset
        self.reads = []

    def __len__(self):
        return 2

    def __getitem__(self, k):
        value = self.xy[k]
        if k in self.reads:
            if self.offset is None:
                pytest.fail('pair consumed twice')
            if k == 0:
                value += self.offset
        self.reads.append(k)
        return value


class ExportPair(Pair):
    """Indexing and the export agree, but another pair can reuse the storage."""

    def __init__(self, xy, buffer):
        super().__init__(*xy)
        self.buffer = buffer
        self.exports = 0

    def export(self):
        self.exports += 1
        self.buffer[0], self.buffer[1] = self.xy
        return self.buffer

    def __array__(self, dtype=None, copy=None):
        data = np.asarray(self.export(), dtype=dtype)
        return data.copy() if copy else data


class InterfacePair(ExportPair):
    @property
    def __array_interface__(self):
        return self.export().__array_interface__


@pytest.mark.parametrize('container', [list, tuple])
def test_query_exports_survive_the_next_pair_and_refresh_on_a_new_call(container):
    buffer = np.empty(2, dtype=object)
    p, q = (ExportPair((x, .5), buffer) for x in (.375, .625))
    queries = container((p, q))
    box = planar.Box(((0., 1.),) * 2)
    for count, expected in enumerate(([11, 22], [22, 11]), 1):
        result = planar.locate(
            [[.25, .5], [.75, .5]], queries, domain=box, ids=[11, 22],
        )
        assert result['owner_id'].tolist() == expected
        assert p.exports == q.exports == count and not (p.reads or q.reads)
        p.xy, q.xy = q.xy, p.xy


def test_nested_export_freezes_mutable_slots_and_preserves_provider_aliases():
    class MutablePair(ExportPair):
        def export(self):
            self.exports += 1
            self.buffer[0].data[()] = self.xy[0]
            self.buffer[1] = self.xy[1]
            return self.buffer

    buffer = np.empty(2, dtype=object)
    buffer[0] = coordinate = np.ma.array(0., mask=False)
    ids = 2**53 + 7, 2**80 + 17
    p, q = (MutablePair(xy, buffer) for xy in zip((.25, .75), ids))
    first, second, again = require_unmasked([p, q, p], name='rows')
    assert first is again and p.exports == q.exports == 1
    assert (first[0].item(), second[0].item()) == (.25, .75)
    assert (first[1], second[1]) == ids
    assert buffer[0] is coordinate and not coordinate.mask
    coordinate.mask = True
    with pytest.raises(ValueError, match='rows.*masked'):
        require_unmasked([p, q], name='rows')


@pytest.mark.parametrize('wrapped', [False, True])
def test_export_aliases_last_for_one_row_of_an_advancing_producer(wrapped):
    pair = ExportPair((.25, .5), np.empty(2, dtype=object))
    row = (pair, pair)
    if wrapped:
        row = ExportPair(row, np.empty(2, dtype=object))

    class Rows:
        def __len__(self):
            return 2

        def __getitem__(self, k):
            pair.xy = ((.25, .5), (.75, .5))[k]
            return row

    first, second = require_unmasked(Rows(), name='rows')
    assert pair.exports == 2 and not pair.reads
    assert first[0] is first[1] and second[0] is second[1]
    assert (first[0][0], second[0][0]) == (.25, .75)


def test_nested_export_cycle_still_checks_the_next_slot():
    class Once(ExportPair):
        def export(self):
            assert self.exports == 0, 'cyclic provider was read again'
            return super().export()

    row = []
    pair = Once((row, np.ma.masked), np.empty(2, dtype=object))
    row.append(pair)
    try:
        with pytest.raises(ValueError, match='rows.*masked'):
            require_unmasked(row, name='rows')
        assert pair.exports == 1 and row[0] is pair
    finally:
        row.clear()


def test_checked_rows_propagate_through_nested_fields_and_readonly_views():
    ids = 2**53 + 7, 2**80 + 17
    pair = Pair(*ids)
    data = np.empty(1, dtype=object)
    data[0] = pair
    records = np.empty(1, dtype=[('index', 'i8'), ('nested', [('rows', object, 2)])])
    records['index'] = 7
    slots = records['nested']['rows'][0]
    with data.data.toreadonly() as view:
        slots[0], slots[1] = view, pair
        checked = require_unmasked(records, name='ids')
        first, second = checked['nested']['rows'][0]
        assert first[0] is second and second == list(ids)
        assert pair.reads == [0, 1] and checked['index'][0] == 7
        assert slots[0] is view and slots[1] is data[0] is pair


@pytest.fixture
def edge_sample():
    box = spatial.OrthorhombicCell(((0., 1.),) * 3)
    result = spatial.compute([[.25]*3, [.75]*3], domain=box, contacts='reciprocal')
    topology = spatial.normalize_topology(result, domain=box)
    original = topology.cells[0]['edges']
    data = np.empty(len(original), dtype=object)
    for k, edge in enumerate(original):
        data[k] = edge
    return box, topology, data


def wrap_edges(data, form):
    if form == 'readonly':
        return data.data.toreadonly()
    if form == 'raw':
        return data
    return np.ma.array(data, mask=np.ma.nomask if form == 'nomask' else False)


@pytest.mark.parametrize('form', ['raw', 'nomask', 'false', 'readonly'])
@pytest.mark.parametrize('shared', [False, True])
def test_incidence_retains_both_exported_edges(edge_sample, form, shared):
    box, topology, data = edge_sample
    cell = topology.cells[0]
    buffer = np.empty(2, dtype=object)
    data[0] = p = ExportPair(data[0], buffer)
    data[3] = q = ExportPair(data[3], buffer if shared else np.empty_like(buffer))
    cell['edges'] = wrap_edges(data, form)
    diag = spatial.validate_normalized_topology(topology, box, check_incidence=True)
    assert diag.ok and diag.n_edges_low_incidence == 0 and not diag.issues
    assert data[0] is p and data[3] is q
    for pair in (p, q):
        assert (pair.exports, pair.reads) == ((0, [0, 1]) if form == 'raw' else (1, []))


@pytest.mark.parametrize('form', ['raw', 'nomask', 'false', 'readonly'])
@pytest.mark.parametrize('mode', ['changing', 'once', 'missing', 'strict'])
def test_incidence_uses_the_checked_pair(edge_sample, form, mode):
    box, topology, data = edge_sample
    cell = topology.cells[0]
    original = cell['edges']
    assert original[0][0] == 0
    missing = mode in ('missing', 'strict')
    x = np.ma.array(0, mask=True) if missing else 0
    pair = Pair(x, original[0][1], offset=1 if mode == 'changing' else None)
    data[0] = pair
    edges = wrap_edges(data, form)
    cell['edges'] = edges
    assert spatial.validate_normalized_topology(topology, box).ok
    assert pair.reads == []
    if mode == 'strict':
        with pytest.raises(spatial.NormalizationError, match='cell.edges') as exc:
            spatial.validate_normalized_topology(
                topology, box, check_incidence=True, level='strict',
            )
        diag = exc.value.diagnostics
    else:
        diag = spatial.validate_normalized_topology(topology, box, check_incidence=True)

    if missing:
        assert not diag.ok and diag.ok_incidence is None
        assert diag.n_edges_low_incidence is diag.n_vertices_low_incidence is None
        assert any(issue.code == 'INVALID_NORMALIZED_REPRESENTATION'
                   and 'cell.edges' in issue.message for issue in diag.issues)
        assert pair.reads == [0] and x.mask and x.data == 0
    else:
        assert diag.ok and diag.n_edges_low_incidence == 0
        assert all(issue.code != 'EDGE_INCIDENCE_LOW' for issue in diag.issues)
        assert pair.reads == [0, 1]
    assert cell['edges'] is edges and data[0] is pair and pair.xy[0] is x
    assert all(a is b for a, b in zip(data[1:], original[1:]))
    if form == 'false':
        assert not edges.mask.any()
    elif form == 'nomask':
        assert edges.mask is np.ma.nomask


def object_pairs(form, first, last):
    if form == 'record':
        values = np.empty(1, dtype=[('a', object), ('b', object)])[0]
    else:
        values = np.empty(2, dtype=object)
    values[0], values[1] = first, last
    return values


@pytest.mark.parametrize('form', ['record', 'array'])
@pytest.mark.parametrize('provider,dtype', [
    (ExportPair, object), (InterfacePair, float),
])
def test_plot_retains_each_vertex_export(form, provider, dtype):
    plt = pytest.importorskip('matplotlib.pyplot')
    buffer = np.empty(2, dtype=dtype)
    assert buffer.flags.owndata
    first, last = (provider((x, .5), buffer) for x in (.25, .75))
    vertices = object_pairs(form, first, last)
    fig, ax = plt.subplots()
    try:
        cell = dict(vertices=vertices, edges=[dict(vertices=[0, 1])])
        planar.plot_tessellation([cell], ax=ax)
        assert ax.lines[0].get_xdata().tolist() == [.25, .75]
        assert first.exports == last.exports == 1 and not (first.reads or last.reads)
        assert vertices[0] is first and vertices[1] is last
    finally:
        plt.close(fig)


def axes_state(ax):
    return (list(ax.lines), list(ax.texts), ax.get_xlim(), ax.get_ylim(),
            ax.get_xlabel(), ax.get_ylabel(), ax.get_aspect(), ax.dataLim.bounds)


@pytest.mark.parametrize('names', [('a', 'b'), ('b', 'a')])
@pytest.mark.parametrize('case', ['range', 'unchanged', 'nested', 'outer'])
def test_plot_preserves_masked_scalar_record_fields(names, case):
    plt = pytest.importorskip('matplotlib.pyplot')
    x = np.ma.array(.25, mask=case == 'nested')
    first = (x, .5)
    last = range(2)
    if case == 'unchanged':
        last = (0., 1.)
    elif case == 'outer':
        last = Pair(0., 1.)

    data = np.empty(1, dtype=[(name, object) for name in names])
    data['a'][0], data['b'][0] = first, last
    records = np.ma.array(data, mask=False)
    records.mask['a'][0] = case == 'outer'
    record = records[0]
    mask = record.mask.copy()
    indices = [names.index('a'), names.index('b')]
    cell = dict(vertices=record, edges=[dict(vertices=indices)])
    fig, ax = plt.subplots()
    try:
        ax.plot([4, 8], [2, 1])
        ax.text(4, 2, 'keep')
        ax.set(xlabel='x', ylabel='y', aspect=.75)
        if case in ('nested', 'outer'):
            before = axes_state(ax)
            with pytest.raises(ValueError, match=r'cell\.vertices.*masked'):
                planar.plot_tessellation([cell], ax=ax)
            assert axes_state(ax) == before
            if case == 'outer':
                assert last.reads == []
        else:
            planar.plot_tessellation([cell], ax=ax)
            assert ax.lines[-1].get_xdata().tolist() == [.25, 0.]
            assert ax.lines[-1].get_ydata().tolist() == [.5, 1.]
        assert cell['vertices'] is record and record.mask == mask
        assert data['a'][0] is first and data['b'][0] is last
        assert first[0] is x and x.mask == (case == 'nested') and x.data == .25
    finally:
        plt.close(fig)


@pytest.mark.parametrize('field', ['vertices', 'bounds'])
@pytest.mark.parametrize('form', ['record', 'array'])
@pytest.mark.parametrize('missing', [False, True])
def test_plot_uses_checked_object_pairs_without_editing_them(field, form, missing):
    plt = pytest.importorskip('matplotlib.pyplot')
    x0, x1 = (.25, .75) if field == 'vertices' else (.125, .25)
    y = np.ma.array(.5, mask=missing)
    first, last = Pair(x0, .5, offset=.125), Pair(x1, y, offset=.125)
    values = object_pairs(form, first, last)
    cells = [dict(vertices=values, edges=[dict(vertices=[0, 1])])]
    options = dict(cells=cells) if field == 'vertices' else dict(
        cells=[], domain=SimpleNamespace(bounds=values),
    )
    fig, ax = plt.subplots()
    try:
        ax.plot([4, 8], [2, 1])
        ax.text(4, 2, 'keep')
        ax.set(xlabel='x', ylabel='y', aspect=.75)

        if missing:
            before = axes_state(ax)
            with pytest.raises(ValueError, match=field):
                planar.plot_tessellation(ax=ax, **options)
            assert axes_state(ax) == before
        else:
            planar.plot_tessellation(ax=ax, **options)
            assert first.reads == last.reads == [0, 1]
            line = ax.lines[-1]
            if field == 'vertices':
                assert line.get_xdata().tolist() == [.25, .75]
            else:
                assert (line.get_xdata()[0], line.get_ydata()[0]) == (.125, .25)
        assert values[0] is first and values[1] is last
        assert last.xy[1] is y and y.mask == missing and y.data == .5
    finally:
        plt.close(fig)
