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


@pytest.mark.parametrize('form', ['raw', 'nomask', 'false', 'readonly'])
@pytest.mark.parametrize('mode', ['changing', 'once', 'missing', 'strict'])
def test_incidence_uses_the_checked_pair(form, mode):
    box = spatial.OrthorhombicCell(((0., 1.),) * 3)
    result = spatial.compute([[.25]*3, [.75]*3], domain=box, contacts='reciprocal')
    topology = spatial.normalize_topology(result, domain=box)
    cell = topology.cells[0]
    original = cell['edges']
    assert original[0][0] == 0
    missing = mode in ('missing', 'strict')
    x = np.ma.array(0, mask=True) if missing else 0
    pair = Pair(x, original[0][1], offset=1 if mode == 'changing' else None)
    data = np.empty(len(original), dtype=object)
    data[0] = pair
    for i, edge in enumerate(original[1:], 1):
        data[i] = edge
    if form == 'readonly':
        edges = data.data.toreadonly()
    elif form == 'raw':
        edges = data
    else:
        edges = np.ma.array(data, mask=np.ma.nomask if form == 'nomask' else False)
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


@pytest.mark.parametrize('field', ['vertices', 'bounds'])
@pytest.mark.parametrize('form', ['record', 'array'])
@pytest.mark.parametrize('missing', [False, True])
def test_plot_uses_checked_object_pairs_without_editing_them(field, form, missing):
    plt = pytest.importorskip('matplotlib.pyplot')
    x0, x1 = (.25, .75) if field == 'vertices' else (.125, .25)
    y = np.ma.array(.5, mask=missing)
    first, last = Pair(x0, .5, offset=.125), Pair(x1, y, offset=.125)
    if form == 'record':
        values = np.empty(1, dtype=[('a', object), ('b', object)])[0]
    else:
        values = np.empty(2, dtype=object)
    values[0], values[1] = first, last
    cells = [dict(vertices=values, edges=[dict(vertices=[0, 1])])]
    options = dict(cells=cells) if field == 'vertices' else dict(
        cells=[], domain=SimpleNamespace(bounds=values),
    )
    fig, ax = plt.subplots()
    try:
        ax.plot([4, 8], [2, 1])
        ax.text(4, 2, 'keep')
        ax.set(xlabel='x', ylabel='y', aspect=.75)

        def state():
            return (list(ax.lines), list(ax.texts), ax.get_xlim(), ax.get_ylim(),
                    ax.get_xlabel(), ax.get_ylabel(), ax.get_aspect(),
                    ax.dataLim.bounds)

        if missing:
            before = state()
            with pytest.raises(ValueError, match=field):
                planar.plot_tessellation(ax=ax, **options)
            assert state() == before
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
