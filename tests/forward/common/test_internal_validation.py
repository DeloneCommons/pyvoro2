from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from pyvoro2._internal.inputs import (
    owned_readonly_array,
    require_internal_id_range,
    require_ghost_site_id_range,
    require_query_index_range,
)
from pyvoro2._internal.validation import (
    CPP_INT_MAX,
    require_bool,
    require_bool_mask,
    require_bool_tuple,
    require_finite_real,
    require_index,
    require_nonnegative_finite_real,
    require_nonnegative_index,
    require_optional_bool,
    require_ordered_bounds,
    require_positive_finite_real,
    require_positive_index,
    require_real_in_interval,
    require_optional_string,
    require_string,
    require_string_choice,
    require_string_tuple,
)


@dataclass(frozen=True)
class IndexValue:
    value: int

    def __index__(self) -> int:
        return self.value


class EqualAny:
    def __init__(self) -> None:
        self.comparisons = 0

    def __eq__(self, other: object) -> bool:
        self.comparisons += 1
        return True

    def __ne__(self, other: object) -> bool:
        self.comparisons += 1
        return False


class StringSubclass(str):
    pass


class TupleSubclass(tuple):
    pass


@pytest.mark.parametrize(
    'value',
    [1, np.int32(2), np.uint64(3), IndexValue(4)],
)
def test_require_positive_index_accepts_exact_index_scalars(value: object) -> None:
    assert require_positive_index(value, name='count', maximum=CPP_INT_MAX) >= 1


@pytest.mark.parametrize(
    'value',
    [True, np.bool_(False), 1.0, 1.5, '1', 1 + 0j, np.array(1)],
)
def test_require_index_rejects_non_exact_integer_scalars(value: object) -> None:
    with pytest.raises(ValueError, match='count.*exact integer'):
        require_index(value, name='count')


def test_index_helpers_enforce_sign_and_destination_range() -> None:
    assert require_index(-2, name='offset') == -2
    assert require_nonnegative_index(0, name='offset') == 0
    assert require_positive_index(1, name='count') == 1

    with pytest.raises(ValueError, match='count.*positive'):
        require_positive_index(0, name='count')
    with pytest.raises(ValueError, match='count.*positive'):
        require_positive_index(-1, name='count')
    with pytest.raises(ValueError, match='offset.*non-negative'):
        require_nonnegative_index(-1, name='offset')
    with pytest.raises(ValueError, match='count.*destination range'):
        require_positive_index(
            CPP_INT_MAX + 1,
            name='count',
            maximum=CPP_INT_MAX,
        )


def test_internal_id_range_is_checked_before_int32_id_construction() -> None:
    require_internal_id_range(CPP_INT_MAX + 1)
    with pytest.raises(ValueError, match=r'points length.*C\+\+ int range'):
        require_internal_id_range(CPP_INT_MAX + 2)


def test_ghost_query_index_range_has_exact_cpp_int_boundary() -> None:
    require_query_index_range(CPP_INT_MAX + 1)
    with pytest.raises(
        ValueError,
        match=r'queries length.*query indices.*destination range',
    ):
        require_query_index_range(CPP_INT_MAX + 2)


def test_ghost_site_range_reserves_cpp_int_max() -> None:
    require_ghost_site_id_range(CPP_INT_MAX)
    with pytest.raises(
        ValueError,
        match=r'points/site length.*destination range.*reserved.*ghost ID',
    ):
        require_ghost_site_id_range(CPP_INT_MAX + 1)


def test_exact_boolean_helpers_accept_only_python_and_numpy_booleans() -> None:
    assert require_bool(True, name='flag') is True
    assert require_bool(np.bool_(False), name='flag') is False
    assert require_optional_bool(None, name='flag') is None
    assert require_optional_bool(np.bool_(True), name='flag') is True
    assert require_bool_tuple(
        (True, np.bool_(False)),
        name='flags',
        length=2,
    ) == (True, False)

    for value in (0, 1, 'False', None):
        with pytest.raises(ValueError, match='flag.*Boolean'):
            require_bool(value, name='flag')
    with pytest.raises(ValueError, match='flags.*length-2'):
        require_bool_tuple((True,), name='flags', length=2)
    with pytest.raises(ValueError, match=r'flags\[1\].*Boolean'):
        require_bool_tuple((True, 1), name='flags', length=2)


def test_scalar_string_helpers_canonicalize_only_scalar_string_categories() -> None:
    assert type(require_string('mode', name='value')) is str
    assert type(require_string(np.str_('mode'), name='value')) is str
    assert require_optional_string(None, name='detail') is None
    assert type(require_optional_string(np.str_('detail'), name='detail')) is str
    assert require_string_choice(
        np.str_('warn'),
        name='mode',
        choices=('warn', 'raise'),
    ) == 'warn'
    assert require_string_tuple(
        (np.str_('first'), 'second'),
        name='messages',
    ) == ('first', 'second')


def test_require_string_tuple_preserves_exact_canonical_tuple_identity() -> None:
    empty = ()
    warnings = ('first', 'second')

    assert require_string_tuple(empty, name='messages') is empty
    assert require_string_tuple(warnings, name='messages') is warnings


def test_require_string_tuple_canonicalizes_string_and_tuple_subclasses() -> None:
    np_strings = (np.str_('first'), np.str_('second'))
    result = require_string_tuple(np_strings, name='messages')

    assert result == ('first', 'second')
    assert type(result) is tuple
    assert all(type(item) is str for item in result)

    subclass_values = TupleSubclass(
        (StringSubclass('first'), StringSubclass('second'))
    )
    result = require_string_tuple(subclass_values, name='messages')

    assert result == ('first', 'second')
    assert type(result) is tuple
    assert all(type(item) is str for item in result)
    assert result is not subclass_values


def test_require_string_tuple_rejects_without_comparing_arbitrary_objects() -> None:
    value = EqualAny()

    with pytest.raises(ValueError, match=r'messages\[0\].*scalar string'):
        require_string_tuple((value,), name='messages')

    assert value.comparisons == 0


@pytest.mark.parametrize(
    'value',
    [
        np.array('warn'),
        np.array(['warn']),
        np.array(['warn', 'warn']),
        np.array('warn', dtype=object),
        b'warn',
        bytearray(b'warn'),
        1,
        True,
        None,
    ],
)
def test_scalar_string_helpers_reject_non_string_categories(value: object) -> None:
    with pytest.raises(
        ValueError,
        match="mode.*'warn'.*'raise'.*scalar string",
    ):
        require_string_choice(
            value,
            name='mode',
            choices=('warn', 'raise'),
        )


def test_scalar_string_choice_rejects_without_comparing_arbitrary_objects() -> None:
    value = EqualAny()

    with pytest.raises(ValueError, match='mode.*scalar string'):
        require_string_choice(
            value,
            name='mode',
            choices=('warn', 'raise'),
        )

    assert value.comparisons == 0


def test_scalar_string_choice_preserves_exact_case_sensitive_choices() -> None:
    with pytest.raises(ValueError, match="mode.*'warn'.*'raise'"):
        require_string_choice(
            'WARN',
            name='mode',
            choices=('warn', 'raise'),
        )


def test_bool_mask_is_exact_owned_and_read_only() -> None:
    source = np.array([True, False], dtype=np.bool_)
    mask = require_bool_mask(source, name='mask', length=2)

    assert mask.tolist() == [True, False]
    assert mask.flags.owndata
    assert not mask.flags.writeable
    source[0] = False
    assert mask.tolist() == [True, False]

    for values in ([1, 0], ['True', 'False'], [True, 0]):
        with pytest.raises(ValueError, match='mask.*Boolean'):
            require_bool_mask(values, name='mask', length=2)
    with pytest.raises(ValueError, match='mask.*shape'):
        require_bool_mask([True], name='mask', length=2)


@pytest.mark.parametrize(
    'value',
    [1, -2, 0.5, np.int64(3), np.float32(1.25)],
)
def test_require_finite_real_accepts_python_and_numpy_reals(value: object) -> None:
    assert np.isfinite(require_finite_real(value, name='value'))


@pytest.mark.parametrize(
    'value',
    [True, np.bool_(False), 1 + 0j, np.complex128(1), '1.0', np.array(1.0)],
)
def test_require_finite_real_rejects_non_real_scalar_kinds(value: object) -> None:
    with pytest.raises(ValueError, match='value.*real numeric scalar'):
        require_finite_real(value, name='value')


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_require_finite_real_rejects_nonfinite_values(value: float) -> None:
    with pytest.raises(ValueError, match='value.*finite'):
        require_finite_real(value, name='value')


def test_finite_real_range_helpers_have_explicit_boundaries() -> None:
    assert require_positive_finite_real(0.5, name='scale') == 0.5
    assert require_nonnegative_finite_real(0.0, name='tol') == 0.0
    assert require_real_in_interval(
        1.0,
        name='fraction',
        lower=0.0,
        upper=1.0,
    ) == 1.0

    with pytest.raises(ValueError, match='scale.*positive'):
        require_positive_finite_real(0.0, name='scale')
    with pytest.raises(ValueError, match='tol.*non-negative'):
        require_nonnegative_finite_real(-1.0, name='tol')
    with pytest.raises(ValueError, match=r'fraction.*\[0.0, 1.0\]'):
        require_real_in_interval(
            1.5,
            name='fraction',
            lower=0.0,
            upper=1.0,
        )


def test_require_ordered_bounds_accepts_integer_values() -> None:
    bounds = require_ordered_bounds(
        [[0, 2], [-1, 3]],
        name='bounds',
        dim=2,
    )
    assert bounds == ((0.0, 2.0), (-1.0, 3.0))


@pytest.mark.parametrize(
    ('values', 'message'),
    [
        ([[0.0, 1.0]], 'shape'),
        ([[False, 1.0], [0.0, 1.0]], 'real numeric'),
        ([['0', '1'], ['0', '1']], 'real numeric'),
        ([[0 + 0j, 1 + 0j], [0, 1]], 'real numeric'),
        ([[0.0, np.nan], [0.0, 1.0]], 'finite'),
        ([[0.0, 0.0], [0.0, 1.0]], 'strictly ordered'),
        ([[-np.finfo(float).max, np.finfo(float).max], [0, 1]], 'finite'),
    ],
)
def test_require_ordered_bounds_rejects_invalid_values(
    values: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        require_ordered_bounds(values, name='bounds', dim=2)


def test_owned_readonly_array_detaches_from_caller_storage() -> None:
    source = np.array([1.0, 2.0])
    owned = owned_readonly_array(source, dtype=np.float64)
    source[0] = 10.0

    assert owned.tolist() == [1.0, 2.0]
    assert owned.flags.owndata
    assert not owned.flags.writeable


@pytest.mark.parametrize('hidden', [0, 1])
def test_original_masks_survive_until_validation(hidden):
    from pyvoro2._internal import inputs
    from pyvoro2._internal.validation import _as_original_array

    missing = np.ma.array(hidden, mask=True)
    row = np.ma.array([hidden, 2, 3, 4], mask=[True, False, False, False])[::2]
    for data in ([row, row], np.ma.array([row.data], mask=[row.mask])):
        with pytest.raises(ValueError, match='points.*masked'):
            inputs.coerce_point_array(data, dim=2, name='points')
    for rank in range(4):
        objects = np.empty((1,) * rank, dtype=object)
        objects.flat[0] = missing
        with pytest.raises(ValueError, match='samples.*masked'):
            _as_original_array(objects, name='samples')
    with pytest.raises(ValueError, match='radius.*masked'):
        inputs.coerce_nonnegative_scalar_or_vector(
            missing, name='radius', n=0, length_name='m',
        )
    with pytest.raises(ValueError, match='ids.*masked'):
        inputs.coerce_external_id_array(row)
    for mask in ([True, np.ma.array(bool(hidden), mask=True)],
                 np.ma.array([True, bool(hidden)], mask=[False, True])):
        with pytest.raises(ValueError, match='keep.*masked'):
            require_bool_mask(mask, name='keep')


def test_validation_handles_cycles_repeated_rows_and_structured_masks():
    from pyvoro2._internal.validation import require_unmasked

    cycle = np.empty(2, dtype=object)
    nested = [cycle]
    cycle[0] = nested
    cycle[1] = None
    require_unmasked([nested, nested], name='samples')
    cycle[1] = np.ma.masked
    with pytest.raises(ValueError, match='samples.*masked'):
        require_unmasked(nested, name='samples')

    records = np.ma.zeros(4, dtype=[('x', 'f8'), ('y', [('z', 'i4', 2)])])
    records.mask['y']['z'][1, 0] = True
    for data in (records[1::2], records[1]):
        with pytest.raises(ValueError, match='records.*masked'):
            require_unmasked(data, name='records')
    for complete in (records[::2], records[:0], np.ma.array([], mask=True)):
        require_unmasked(complete, name='records')


@pytest.fixture
def object_buffer(monkeypatch):
    """Bound the reproducer even if a back-reference starts a new visit."""
    data = np.array([11, 22], dtype=object)
    asarray = np.asarray
    visits = 0

    def bounded(value, *args, **kwargs):
        nonlocal visits
        if value is data or isinstance(value, memoryview):
            visits += 1
            if visits > 8:
                pytest.fail('repeated conversion of a cyclic object buffer')
        return asarray(value, *args, **kwargs)

    monkeypatch.setattr(np, 'asarray', bounded)
    with memoryview(data) as view:
        try:
            yield data, view
        finally:
            data[0] = None  # Break the object array cycle.


@pytest.mark.parametrize('through_view', [False, True])
@pytest.mark.parametrize('missing', [False, True])
def test_cyclic_ids_still_check_the_next_slot(object_buffer, through_view, missing):
    from pyvoro2 import planar

    ids, view = object_buffer
    ids[0] = view if through_view else ids
    if missing:
        ids[1] = np.ma.masked
    box = planar.Box(((0., 1.),) * 2)
    with pytest.raises(ValueError, match='ids.*masked' if missing else 'ids.*integer'):
        planar.compute([[.25, .5], [.75, .5]], domain=box, ids=ids)


def test_nested_buffer_slices_are_distinct_on_each_call(object_buffer):
    from pyvoro2._internal.validation import require_unmasked

    data, view = object_buffer
    first = view[:1]
    data[0] = view[1:]
    require_unmasked(first, name='ids')
    data[1] = np.ma.array(22, mask=True)
    with pytest.raises(ValueError, match='ids.*masked'):
        require_unmasked(first, name='ids')


def test_unchanged_buffer_cycle_keeps_its_borrowed_view(object_buffer):
    from pyvoro2._internal.validation import require_unmasked

    data, view = object_buffer
    data[0] = view
    checked = require_unmasked(view, name='ids')
    assert checked[0] is view and np.shares_memory(checked, data)
    data[1] = np.ma.masked
    with pytest.raises(ValueError, match='ids.*masked'):
        require_unmasked(view, name='ids')


def test_reused_buffer_back_reference_points_to_each_snapshot(object_buffer):
    from pyvoro2._internal.validation import require_unmasked

    data, view = object_buffer
    data[0] = view

    class Rows:
        def __len__(self):
            return 2

        def __getitem__(self, k):
            data[1] = (11, 22)[k]
            return view

    rows = require_unmasked(Rows(), name='ids')
    try:
        assert [row[1] for row in rows] == [11, 22]
        assert all(row[0] is row for row in rows)
        assert data[0] is view
    finally:
        for row in rows:
            row[0] = None


def test_structured_object_fields_include_nested_subarrays_and_cycles():
    from pyvoro2._internal.validation import require_unmasked

    records = np.empty(2, dtype=[('x', 'f8'), ('nested', [('data', object, 2)])])
    data = records['nested']['data']
    data[1, 0] = records[1]
    data[1, 1] = np.ma.array(0, mask=False)
    for array in (records, records[1], records.data):
        require_unmasked(array, name='samples')
    data[1, 1].mask = True
    for array in (records[1:], [records[1]], records.data,
                  np.ma.array(records, mask=False)):
        with pytest.raises(ValueError, match='samples.*masked'):
            require_unmasked(array, name='samples')


def test_numeric_masked_record_stays_scalar_but_structured_arrays_keep_their_rank():
    from pyvoro2._internal.validation import require_unmasked, unmasked_view

    data = np.zeros(1, dtype=[('xy', float, 2), ('id', 'i8')])
    data[0] = ((.25, .75), 2**53 + 7)
    records = np.ma.array(data, mask=False)
    record = records[0]
    checked = require_unmasked(record, name='samples')
    assert isinstance(checked, np.void)
    assert checked[0].tolist() == [.25, .75] and checked[1] == 2**53 + 7
    for array in (records, records.reshape(())):
        assert require_unmasked(array, name='samples') is array
        view = unmasked_view(array, name='samples')
        assert isinstance(view, np.ndarray) and view.shape == array.shape
    records.mask['xy'][0, 1] = True
    with pytest.raises(ValueError, match='samples.*masked'):
        require_unmasked(record, name='samples')


def test_masked_record_back_reference_uses_the_original_visit_key(monkeypatch):
    from pyvoro2._internal.validation import require_unmasked

    data = np.empty(1, dtype=[('x', object), ('link', object)])
    data['x'][0] = np.ma.masked
    record = np.ma.array(data, mask=False)[0]
    data['link'][0] = record
    asarray = np.asarray
    visits = 0

    def bounded(value, *args, **kwargs):
        nonlocal visits
        if value is record:
            visits += 1
            assert visits <= 4, 'repeated conversion of a cyclic record'
        return asarray(value, *args, **kwargs)

    monkeypatch.setattr(np, 'asarray', bounded)
    try:
        with pytest.raises(ValueError, match='samples.*masked'):
            require_unmasked(record, name='samples')
        assert data['link'][0] is record
    finally:
        data['link'][0] = None


def test_original_value_walk_handles_a_deep_cycle_without_recursion():
    from pyvoro2._internal.validation import require_unmasked

    cycle = []
    row = cycle
    for _ in range(1500):
        row.append([])
        row = row[0]
    row.append(cycle)
    require_unmasked(cycle, name='samples')
    row.append(np.ma.masked)
    with pytest.raises(ValueError, match='samples.*masked'):
        require_unmasked(cycle, name='samples')


def test_array_conversion_uses_checked_items_without_promotion_or_rereading():
    from collections.abc import Sequence
    from pyvoro2._internal.inputs import coerce_external_id_array, coerce_point_array

    class Once(Sequence):
        def __init__(self, *items):
            self.items = items
            self.seen = set()

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            assert index not in self.seen
            self.seen.add(index)
            return self.items[index]

    ids = coerce_external_id_array(Once(2**53 + 7, 11))
    assert ids.tolist() == [2**53 + 7, 11]
    assert require_bool_mask(Once(False, True), name='keep').tolist() == [False, True]
    for row in (Once(False, 1.), np.array([1, 2], dtype='timedelta64[ns]')):
        with pytest.raises(ValueError, match='points.*real numeric'):
            coerce_point_array(Once(row), dim=2, name='points')
    with pytest.raises(ValueError, match='points.*shape'):
        coerce_point_array(Once(1., 2.), dim=2, name='points')
    cycle = Once()
    cycle.items = (cycle,)
    with pytest.raises(ValueError, match='points'):
        coerce_point_array(cycle, dim=2, name='points')


def test_row_protocol_does_not_inspect_mappings_or_array_provider_metadata():
    from pyvoro2._internal.inputs import coerce_point_array
    from pyvoro2._internal.validation import require_unmasked

    class ArrayProvider:
        def __array__(self, dtype=None, copy=None):
            return np.array([[.25, .5]], dtype=dtype)

        def __len__(self):
            pytest.fail('the array protocol supplies the coordinates')

        def __getitem__(self, key):
            pytest.fail('must not inspect unrelated data')

    require_unmasked({'metadata': np.ma.masked}, name='record')
    points = coerce_point_array(ArrayProvider(), name='points', dim=2)
    np.testing.assert_array_equal(points, [[.25, .5]])


def test_array_export_priority_and_provider_errors():
    from array import array
    from pyvoro2._internal.validation import require_unmasked

    class Buffer(array):
        @property
        def __array_struct__(self):
            pytest.fail('the buffer takes precedence')

    class Provider:
        def __init__(self):
            self.values = np.array([2**53 + 7, 22], dtype=object)
            self.__array_struct__ = self.values.__array_struct__

        @property
        def __array_interface__(self):
            raise RuntimeError('export failed')

        def __array__(self, dtype=None, copy=None):
            pytest.fail('a failed export must not select a lower-priority source')

        def __len__(self):
            pytest.fail('unexpected row access')

        def __getitem__(self, k):
            pytest.fail('unexpected row access')

    assert require_unmasked(Buffer('q', [11, 22]), name='ids').tolist() == [11, 22]
    source = Provider()
    checked = require_unmasked(source, name='ids')
    assert checked.tolist() == [2**53 + 7, 22]
    source.values[1] = np.ma.masked
    with pytest.raises(ValueError, match='ids.*masked'):
        require_unmasked(source, name='ids')
    del source.__array_struct__
    with pytest.raises(RuntimeError, match='export failed'):
        require_unmasked(source, name='ids')


def test_array_method_preserves_original_categories_and_visible_masks():
    from pyvoro2._internal.inputs import coerce_point_array

    class Source:
        def __array__(self, dtype=None, copy=None):
            if isinstance(data, np.ndarray):
                return data
            return np.array(data, dtype=dtype)

        def __len__(self):
            return 1

        def __getitem__(self, index):
            pytest.fail('unexpected row access')

    for data, reason in (
        ([[False, .5]], 'real numeric'),
        (np.array([[1, 2]], dtype='timedelta64[ns]'), 'real numeric'),
        (np.ma.array([[.25, .5]], mask=[[True, False]]), 'masked'),
    ):
        with pytest.raises(ValueError, match=f'points.*{reason}'):
            coerce_point_array(Source(), dim=2, name='points')


def test_mask_work_is_local_to_one_call_and_skips_plain_storage(monkeypatch):
    from pyvoro2._internal.validation import require_unmasked

    def unexpected(*args):
        pytest.fail('must not expand nomask or visit numeric array entries')

    class Numeric(np.ndarray):
        __iter__ = unexpected
        flat = property(unexpected)

    getmask = np.ma.getmask
    masks = []

    def counted(array):
        masks.append(array)
        return getmask(array)

    monkeypatch.setattr(np.ma, 'getmaskarray', unexpected)
    monkeypatch.setattr(np.ma, 'getmask', counted)
    plain = np.zeros(128).view(Numeric)
    assert require_unmasked(plain, name='values') is plain
    assert not masks
    complete = np.ma.array([0, 1])
    assert require_unmasked(complete, name='values') is complete
    assert complete.mask is np.ma.nomask
    row = np.ma.array([0, 1], mask=False)
    require_unmasked([row, row], name='values')
    assert sum(item is row for item in masks) == 1
    row.mask[0] = True
    with pytest.raises(ValueError, match='values.*masked'):
        require_unmasked(row, name='values')
