"""Drawing must start only after all selected geometry and labels are checked."""
from types import SimpleNamespace

import numpy as np
import pytest

from pyvoro2 import NormalizedVertices, OrthorhombicCell, planar, viz3d


class Once:
    def __init__(self, values):
        self.values = values

    def __iter__(self):
        assert self.values is not None, 'iterable consumed twice'
        values, self.values = self.values, None
        return iter(values)


class View:
    def __init__(self):
        self.commands = []

    def __getattr__(self, key):
        return lambda *args: self.commands.append((key, args))


@pytest.fixture
def view(monkeypatch):
    spy = View()
    monkeypatch.setattr(viz3d, '_py3Dmol', SimpleNamespace(view=lambda **_: spy))
    return spy


def missing(values):
    data = np.ma.array(values, copy=True, mask=False)
    data.mask.flat[-1] = True
    return data


def complete(values):
    return np.asarray(values), np.ma.array(values), np.ma.array(values, mask=False)


@pytest.mark.parametrize('x', [.25, .75])
def test_planar_plot_leaves_existing_axes_unchanged(x):
    plt = pytest.importorskip('matplotlib.pyplot')
    fig, ax = plt.subplots()
    try:
        ax.plot([4, 8], [2, 1])
        ax.text(4, 2, 'keep')
        before = (list(ax.lines), list(ax.texts), ax.get_aspect(), ax.dataLim.bounds)
        box = planar.Box(((0., 1.),)*2)
        site, vertices = [x, .5], [[0., 0.], [1., x]]

        def plot(cells, domain=box):
            return planar.plot_tessellation(
                Once(cells), ax=ax, domain=domain, show_sites=True, annotate_ids=True,
            )

        good = dict(vertices=vertices, site=site, edges=[dict(vertices=[0, 1])], id=1)
        for key in ('site', 'vertices', 'id', 'indices', 'bounds'):
            domain = box
            last = dict(good, id=2)
            if key == 'indices':
                last['edges'] = [dict(vertices=missing([0, 1]))]
            elif key == 'bounds':
                domain = SimpleNamespace(bounds=missing(box.bounds))
            else:
                last[key] = missing(last[key])
            match = 'vertices' if key == 'indices' else key
            with pytest.raises(ValueError, match=match):
                plot([good, last], domain)
            assert (list(ax.lines), list(ax.texts), ax.get_aspect(),
                    ax.dataLim.bounds) == before

        for points, center in zip(complete(vertices), complete(site)):
            plot([dict(good, vertices=points, site=center, edges=Once(good['edges']))])
            np.testing.assert_array_equal(ax.lines[-2].get_ydata(), [0., x])
            assert ax.lines[-1].get_xdata().tolist() == [x]
            assert ax.texts[-1].get_text() == '1'
    finally:
        plt.close(fig)


@pytest.mark.parametrize('x', [.25, .75])
@pytest.mark.parametrize('fn,key', [(viz3d.add_sites, 'points'),
                                    (viz3d.add_vertices, 'vertices')])
def test_markers_and_labels_precede_first_sphere(view, x, fn, key):
    points = [[0., 0., 0.], [.5, .5, x]]
    labels = ['one', 'two']
    for data in (missing(points), [points[0], missing(points[1])]):
        with pytest.raises(ValueError, match=key):
            fn(view, data)
    objects = np.array(['one', np.ma.masked], dtype=object)
    for bad in (missing(labels), objects, Once([labels[0], np.ma.masked])):
        with pytest.raises(ValueError, match='labels'):
            fn(view, points, labels=bad)
    assert not view.commands
    for data, text in zip(complete(points), complete(labels)):
        fn(view, data, labels=text)
        assert [name for name, _ in view.commands] == ['addSphere', 'addLabel'] * 2
        assert view.commands[-2][1][0]['center']['z'] == x
        assert view.commands[-1][1][0] == 'two'
        view.commands.clear()
    if fn is viz3d.add_vertices:
        fn(view, points, labels=Once(['one', None]))
        assert [k for k, _ in view.commands] == ['addSphere', 'addLabel', 'addSphere']


@pytest.mark.parametrize('x', [.25, .75])
def test_axes_coordinates_and_lengths_checked_before_drawing(view, x):
    origin = [0., 0., x]
    for key, bad in [('origin', missing(origin)), ('length', missing(x))]:
        with pytest.raises(ValueError, match=key):
            viz3d.add_axes(view, **{key: bad})
    with pytest.raises(ValueError, match='axes_length'):
        viz3d.view_tessellation([], axes_length=missing(x))
    assert not view.commands
    for coordinates in complete(origin):
        viz3d.add_axes(view, origin=coordinates, length=x)
        assert view.commands[2][1][0]['end']['z'] == 2*x
        view.commands.clear()


def triangle(x, cid=22):
    return dict(id=cid, site=[.5, .5, x],
                vertices=[[0., 0., 0.], [1., 0., 0.], [0., 1., x]],
                faces=[dict(vertices=[0, 1, 2])], vertex_global_id=[1, 2, 2**53+1])


@pytest.mark.parametrize('x', [.25, .75])
def test_wireframes_check_last_cell_and_selection_before_first_line(view, x):
    first = triangle(x, 11)
    for key in ('vertices', 'indices', 'id', 'cell_ids'):
        last = triangle(x)
        ids = {11, 22}
        if key == 'indices':
            last['faces'][0]['vertices'] = missing([0, 1, 2])
        elif key == 'cell_ids':
            ids = missing([11, 22])
        else:
            last[key] = missing(last[key])
        match = 'vertices' if key == 'indices' else key
        if key in ('vertices', 'indices'):
            with pytest.raises(ValueError, match=match):
                viz3d.add_cell_wireframe(view, last)
        with pytest.raises(ValueError, match=match):
            viz3d.add_tessellation_wireframe(view, Once([first, last]), cell_ids=ids)
        with pytest.raises(ValueError, match=match):
            viz3d.view_tessellation(Once([first, last]), cell_ids=ids)
        assert not view.commands
    for ids, points in zip(complete([22]), complete(first['vertices'])):
        last = dict(triangle(x), vertices=points, faces=Once(first['faces']))
        viz3d.add_tessellation_wireframe(view, Once([first, last]), cell_ids=ids)
        assert [name for name, _ in view.commands] == ['addLine']*3
        assert max(args[0]['end']['z'] for _, args in view.commands) == x
        view.commands.clear()


@pytest.mark.parametrize('x', [.25, .75])
def test_high_level_wrapping_and_marker_ids_before_background(view, x):
    box = OrthorhombicCell(((0., 1.),)*3)
    first = triangle(x, 11)
    pool = np.asarray(first['vertices'])
    for field in ('site', 'query_index', 'vertices', 'vertex_global_id',
                  'global_vertices'):
        last = triangle(x)
        if field == 'global_vertices':
            global_vertices = missing(pool)
        else:
            global_vertices = pool
            if field == 'query_index':
                last[field] = last.pop('id')
            last[field] = missing(last[field])
        cells = NormalizedVertices(global_vertices, [first, last])
        with pytest.raises(ValueError, match=field):
            viz3d.view_tessellation(cells, show_vertices=True, wrap_cells=True,
                                    domain=box)
        assert not view.commands

    for ids in complete(first['vertex_global_id']):
        last = dict(triangle(x), vertex_global_id=ids)
        cells = NormalizedVertices(pool, [first, last])
        viz3d.view_tessellation(cells, show_vertices=True, cell_ids={22})
        assert ('addLabel', 'v9007199254740993') in [
            (key, args[0]) for key, args in view.commands if key == 'addLabel'
        ]
        view.commands.clear()


def test_selected_geometry_only_and_one_shot_ids(view):
    first, last = triangle(.25, 11), triangle(.75, 22)
    first['vertices'] = missing(first['vertices'])
    first['notes'] = np.ma.masked
    viz3d.add_tessellation_wireframe(view, Once([first, last]), cell_ids=Once([22]))
    assert len(view.commands) == 3
    view.commands.clear()
    with pytest.raises(ValueError, match='cell_ids'):
        viz3d.add_tessellation_wireframe(view, [], cell_ids=Once([np.ma.masked]))
    with pytest.raises(ValueError, match='cells'):
        viz3d.view_tessellation(missing([last]))
    assert not view.commands


@pytest.mark.parametrize('name', ['bounds', 'periodic', 'origin', 'vectors'])
def test_domain_operands_precede_wireframe_and_background(view, name):
    from pyvoro2 import PeriodicCell

    if name in ('bounds', 'periodic'):
        box = OrthorhombicCell(((0., 1.),)*3)
    else:
        box = PeriodicCell(np.eye(3))
    data = getattr(box, name)
    object.__setattr__(box, name, missing(data))
    with pytest.raises(ValueError, match=name):
        viz3d.add_domain_wireframe(view, box)
    with pytest.raises(ValueError, match=name):
        viz3d.view_tessellation([], domain=box, wrap_cells=True)
    assert not view.commands
    for value in complete(data):
        object.__setattr__(box, name, value)
        viz3d.add_domain_wireframe(view, box)
        assert [command for command, _ in view.commands] == ['addLine']*12
        view.commands.clear()


def test_one_shot_missing_cell_precedes_any_view_command(view):
    for operation in (viz3d.view_tessellation,
                      lambda cells: viz3d.add_tessellation_wireframe(view, cells)):
        with pytest.raises(ValueError, match='cells'):
            operation(Once([triangle(.25), np.ma.masked]))
        assert not view.commands


@pytest.mark.parametrize('field', ['cells', 'edges'])
def test_one_shot_planar_records_checked_before_drawing(field):
    plt = pytest.importorskip('matplotlib.pyplot')
    fig, ax = plt.subplots()
    try:
        good = dict(vertices=[[0., 0.], [1., 1.]], edges=[dict(vertices=[0, 1])])
        last = np.ma.masked if field == 'cells' else dict(
            good, edges=Once([*good['edges'], np.ma.masked]),
        )
        with pytest.raises(ValueError, match=field):
            planar.plot_tessellation(Once([good, last]), ax=ax)
        assert not ax.lines and ax.get_aspect() == 'auto'
    finally:
        plt.close(fig)


def reused(values, index, replacement, missing_at=None):
    """Reuse one buffer. Assignment on the next yield also clears the mask."""
    buffer = np.ma.array(values, mask=False)
    buffer.mask[index] = missing_at == 0
    yield buffer
    buffer[index] = replacement
    if missing_at == 1:
        buffer.mask[index] = True
    yield buffer


@pytest.mark.parametrize('missing_at', [None, 0, 1])
@pytest.mark.parametrize('field', ['site', 'vertices'])
def test_planar_plot_snapshots_each_site_label_and_edge(field, missing_at):
    plt = pytest.importorskip('matplotlib.pyplot')
    fig, ax = plt.subplots()
    try:
        ax.plot([.125], [.5])
        ax.text(.125, .5, 'keep')
        ax.set(xlabel='x', ylabel='y', aspect=.75)

        def state():
            return (list(ax.lines), list(ax.texts), ax.get_xlim(), ax.get_ylim(),
                    ax.get_xlabel(), ax.get_ylabel(), ax.get_aspect(),
                    ax.get_adjustable(), ax.dataLim.bounds)

        before = state()
        if field == 'site':
            sites = reused([.25, .5], 0, .75, missing_at)
            labels = reused(11, (), 22)
            cells = (dict(site=p, id=i) for p, i in zip(sites, labels))
        else:
            indices = reused([0, 1], 0, 2, missing_at)
            edges = (dict(vertices=pair) for pair in indices)
            cells = [dict(vertices=[[0., 0.], [1., 0.], [2., 0.]], edges=edges)]
        options = dict(ax=ax, show_sites=True, annotate_ids=True)
        if missing_at is not None:
            with pytest.raises(ValueError, match=field):
                planar.plot_tessellation(cells, **options)
            assert state() == before
            return
        planar.plot_tessellation(cells, **options)
        expected = [[.25], [.75]] if field == 'site' else [[0., 1.], [2., 1.]]
        assert [line.get_xdata().tolist() for line in ax.lines] == [[.125], *expected]
        if field == 'site':
            assert [text.get_text() for text in ax.texts] == ['keep', '11', '22']
    finally:
        plt.close(fig)


@pytest.mark.parametrize('x', [.25, .75])
def test_structured_object_points_cannot_emit_a_hidden_coordinate(view, x):
    points = np.empty((2, 3), dtype=[('coord', object)])
    points['coord'].fill(.25)
    points['coord'][1, 0] = x
    for data in complete(points):
        viz3d.add_sites(view, data)
        assert view.commands[-1][1][0]['center']['x'] == x
    view.addSphere({'radius': .1})
    before = view.commands.copy()
    points['coord'][1, 0] = missing(x)
    with pytest.raises(ValueError, match='points.*masked'):
        viz3d.add_sites(view, points, labels=['one', 'two'])
    assert view.commands == before


@pytest.mark.parametrize('missing_at', [None, 0, 1])
@pytest.mark.parametrize('fn', [viz3d.add_sites, viz3d.add_vertices])
def test_streamed_labels_are_saved_before_advancing(view, fn, missing_at):
    labels = reused('one', (), 'two', missing_at)
    points = np.eye(3)[:2]
    if missing_at is not None:
        with pytest.raises(ValueError, match='labels'):
            fn(view, points, labels=labels)
        assert not view.commands
        return
    fn(view, points, labels=labels)
    assert [a[0] for k, a in view.commands if k == 'addLabel'] == ['one', 'two']


@pytest.mark.parametrize('structured', [False, True])
def test_indexed_object_rows_snapshot_the_coordinates_inside_each_field(
    view, structured,
):
    class Points:
        def __len__(self):
            return 2

        def __getitem__(self, k):
            coordinate[()] = (.25, .75)[k]
            coordinate.mask = k == missing_at
            return row

    row = np.empty(3, dtype=[('x', object)] if structured else object)
    coordinate = np.ma.array(.25)
    values = row['x'] if structured else row
    values[:] = [coordinate, .5, .5]
    missing_at = None
    viz3d.add_sites(view, Points())
    assert [a[0]['center']['x'] for _, a in view.commands] == [.25, .75]
    before = view.commands.copy()
    for missing_at in (0, 1):
        with pytest.raises(ValueError, match='points.*masked'):
            viz3d.add_sites(view, Points())
        assert view.commands == before
    assert values[0] is coordinate


@pytest.mark.parametrize('missing_at', [None, 0, 1])
@pytest.mark.parametrize('layer', ['wireframe', 'view'])
def test_spatial_cells_freeze_geometry_selection_and_markers(view, layer, missing_at):
    high = layer == 'view'
    offset = float(high)
    points = [[1., 0., offset], [0., 1., offset], [0., 0., offset + .25]]
    vertices = reused(points, (2, 2), offset + .75, missing_at)
    sites = reused([0., 0., offset + .25], 2, offset + .75)
    wide = 2**53 + 1
    markers = reused([1, 2, wide], 2, wide + 2)

    def cells():
        for cid, v, p, ids in zip((11, 22), vertices, sites, markers):
            yield dict(triangle(.25, cid), site=p, vertices=v, vertex_global_id=ids)

    def draw():
        selection = reused(11, (), 22)
        if high:
            viz3d.view_tessellation(
                NormalizedVertices(np.eye(3), cells()), cell_ids=selection,
                domain=OrthorhombicCell(((0., 1.),)*3), wrap_cells=True,
                show_vertices=True, show_axes=False, show_domain=False,
            )
        else:
            viz3d.add_tessellation_wireframe(view, cells(), cell_ids=selection)

    view.addSphere({'radius': .1})
    before = view.commands.copy()
    if missing_at is not None:
        with pytest.raises(ValueError, match='vertices'):
            draw()
        assert view.commands == before
        return
    draw()
    heights = [args[0][key]['z'] for name, args in view.commands if name == 'addLine'
               for key in ('start', 'end')]
    assert (heights.count(.25), heights.count(.75)) == (2, 2)
    if high:
        labels = [(a[0], a[1]['position']['z'])
                  for k, a in view.commands if k == 'addLabel']
        assert labels[:2] == [('p11', .25), ('p22', .75)]
        assert (f'v{wide}', .25) in labels and (f'v{wide + 2}', .75) in labels


@pytest.mark.parametrize('missing_at', [None, 0, 1])
@pytest.mark.parametrize('field', ['id', 'query_index', 'vertex_global_id'])
def test_streamed_marker_ids_and_site_labels(view, field, missing_at):
    def cells():
        if field == 'vertex_global_id':
            values = reused([1, 2, 11], 2, 22, missing_at)
        else:
            values = reused(11, (), 22, missing_at)
        for value, z in zip(values, [.25, .75]):
            cell = triangle(z)
            del cell['id']
            cell[field] = value
            yield cell

    data = NormalizedVertices(np.eye(3), cells())
    if missing_at is not None:
        with pytest.raises(ValueError, match=field):
            viz3d.view_tessellation(data, show_vertices=True)
        assert not view.commands
        return
    viz3d.view_tessellation(data, show_vertices=True, show_axes=False)
    prefix = 'v' if field == 'vertex_global_id' else 'p'
    labels = [args[0] for name, args in view.commands if name == 'addLabel']
    assert [s for s in labels if s in (prefix+'11', prefix+'22')] == [
        prefix+'11', prefix+'22',
    ]


@pytest.mark.parametrize('missing_at', [None, 0, 1])
def test_wireframe_snapshots_each_face_before_the_next_yield(view, missing_at):
    indices = reused([0, 1, 2], 0, 3, missing_at)
    cell = dict(vertices=[[0., 0., 0.], *np.eye(3)],
                faces=Once(dict(vertices=ids) for ids in indices))
    view.addSphere({'radius': .1})
    before = view.commands.copy()
    if missing_at is not None:
        with pytest.raises(ValueError, match='vertices'):
            viz3d.add_cell_wireframe(view, cell)
        assert view.commands == before
        return
    viz3d.add_cell_wireframe(view, cell)
    assert [k for k, _ in view.commands] == ['addSphere'] + ['addLine']*5


@pytest.mark.parametrize('site', [{}, {'site': None}, {'site': [.25]*3}])
@pytest.mark.parametrize('wrap', [False, True])
def test_unselected_vertices_only_matter_for_wrapping_a_site(view, site, wrap):
    good = triangle(.25, 11)
    bad = dict(id=22, vertices=missing(np.eye(3)), **site)
    options = dict(domain=OrthorhombicCell(((0., 1.),)*3), wrap_cells=wrap,
                   show_domain=False, show_axes=False, show_sites=False)
    with pytest.raises(ValueError, match='vertices'):
        viz3d.view_tessellation([good, bad], cell_ids={22}, **options)
    assert not view.commands
    if wrap and site.get('site') is not None:
        with pytest.raises(ValueError, match='vertices'):
            viz3d.view_tessellation([good, bad], cell_ids={11}, **options)
        assert not view.commands
    else:
        viz3d.view_tessellation([good, bad], cell_ids={11}, **options)
        assert [k for k, _ in view.commands].count('addLine') == 3
