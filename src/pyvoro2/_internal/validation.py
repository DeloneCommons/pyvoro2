"""Small strict validators shared by private Python entry-point helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from numbers import Real
import operator
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np


CPP_INT_MAX = int(np.iinfo(np.intc).max)
PY_SSIZE_T_MAX = sys.maxsize
INT64_MIN = int(np.iinfo(np.int64).min)
INT64_MAX = int(np.iinfo(np.int64).max)


def _index_value(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or isinstance(value, np.ndarray):
        raise ValueError(
            f'{name} must be an exact integer; Boolean and array values '
            'are not accepted'
        )
    try:
        return int(operator.index(value))
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f'{name} must be an exact integer') from None


def _check_index_maximum(value: int, *, name: str, maximum: int | None) -> None:
    if maximum is not None and value > maximum:
        raise ValueError(
            f'{name} must fit the destination range (maximum {maximum})'
        )


def require_index(
    value: object,
    *,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Return an exact non-Boolean index-protocol scalar within a range."""

    result = _index_value(value, name=name)
    if minimum is not None and result < minimum:
        raise ValueError(
            f'{name} must fit the destination range (minimum {minimum})'
        )
    _check_index_maximum(result, name=name, maximum=maximum)
    return result


def require_positive_index(
    value: object,
    *,
    name: str,
    maximum: int | None = None,
) -> int:
    """Return a positive exact non-Boolean index-protocol scalar."""

    result = _index_value(value, name=name)
    if result <= 0:
        raise ValueError(f'{name} must be a positive exact integer')
    _check_index_maximum(result, name=name, maximum=maximum)
    return result


def require_nonnegative_index(
    value: object,
    *,
    name: str,
    maximum: int | None = None,
) -> int:
    """Return a non-negative exact non-Boolean index-protocol scalar."""

    result = _index_value(value, name=name)
    if result < 0:
        raise ValueError(f'{name} must be a non-negative exact integer')
    _check_index_maximum(result, name=name, maximum=maximum)
    return result


def require_bool(value: object, *, name: str) -> bool:
    """Return an exact Python or NumPy Boolean scalar."""

    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a Boolean scalar')
    return bool(value)


def require_optional_bool(value: object | None, *, name: str) -> bool | None:
    """Return ``None`` or an exact Python/NumPy Boolean scalar."""

    if value is None:
        return None
    return require_bool(value, name=name)


def require_string(value: object, *, name: str) -> str:
    """Return a canonical built-in string from a scalar string value."""

    if not issubclass(type(value), (str, np.str_)):
        raise ValueError(
            f'{name} must be a scalar string; array and non-string values '
            'are not accepted'
        )
    # Calling the built-in descriptor avoids invoking an overridden ``__str__``
    # on a string subclass while still returning an exact built-in ``str``.
    return str.__str__(value)


def require_optional_string(value: object | None, *, name: str) -> str | None:
    """Return ``None`` or a canonical built-in scalar string."""

    if value is None:
        return None
    return require_string(value, name=name)


def require_string_choice(
    value: object,
    *,
    name: str,
    choices: Sequence[str],
) -> str:
    """Return a canonical scalar string exactly matching an allowed choice."""

    allowed = tuple(str.__str__(choice) for choice in choices)
    if len(allowed) == 2:
        requirement = f'{allowed[0]!r} or {allowed[1]!r}'
    else:
        requirement = 'one of: ' + ', '.join(
            repr(choice) for choice in allowed
        )
    try:
        result = require_string(value, name=name)
    except ValueError:
        raise ValueError(
            f'{name} must be {requirement}; value must be a scalar string'
        ) from None
    if result not in allowed:
        raise ValueError(f'{name} must be {requirement}')
    return result


def require_string_tuple(values: Sequence[object], *, name: str) -> tuple[str, ...]:
    """Return a tuple whose elements are canonical built-in strings."""

    if type(values) is tuple and all(type(item) is str for item in values):
        return values
    values = require_unmasked(values, name=name)
    try:
        items = tuple(values)
    except TypeError:
        raise ValueError(f'{name} must be a sequence of scalar strings') from None
    return tuple(
        require_string(item, name=f'{name}[{index}]')
        for index, item in enumerate(items)
    )


def require_bool_tuple(
    values: Sequence[object],
    *,
    name: str,
    length: int,
) -> tuple[bool, ...]:
    """Return a fixed-length tuple of exact Python/NumPy Booleans."""

    values = require_unmasked(values, name=name)
    try:
        items = tuple(values)
    except TypeError:
        raise ValueError(
            f'{name} must be a length-{length} sequence of Boolean values'
        ) from None
    if len(items) != length:
        raise ValueError(
            f'{name} must be a length-{length} sequence of Boolean values'
        )
    return tuple(
        require_bool(item, name=f'{name}[{index}]')
        for index, item in enumerate(items)
    )


def require_bool_mask(
    values: Sequence[object] | np.ndarray,
    *,
    name: str,
    length: int | None = None,
) -> np.ndarray:
    """Return an owned read-only one-dimensional exact-Boolean mask."""

    values = require_unmasked(values, name=name)
    try:
        arr = np.asarray(values)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a one-dimensional Boolean mask') from None
    if arr.ndim != 1 or (length is not None and arr.shape != (length,)):
        if length is None:
            expected = 'one-dimensional'
        else:
            expected = f'have shape ({length},)'
        raise ValueError(f'{name} must {expected} and contain Boolean values')
    if arr.dtype.kind != 'b':
        if arr.dtype.kind != 'O' or not all(
            isinstance(item, (bool, np.bool_)) for item in arr.tolist()
        ):
            raise ValueError(f'{name} must contain only Boolean values')
    result = np.array(arr, dtype=np.bool_, copy=True, order='C')
    result.setflags(write=False)
    return result


def _is_real_numeric(value: object) -> bool:
    return (
        isinstance(value, (Real, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_, np.datetime64, np.timedelta64))
    )


def _require_real_scalar_kind(value: object, *, name: str) -> object:
    if (
        isinstance(value, (bool, np.bool_, complex, np.complexfloating, str, bytes))
        or isinstance(value, np.ndarray)
        or not _is_real_numeric(value)
    ):
        raise ValueError(
            f'{name} must be a real numeric scalar; Boolean, complex, string, '
            'and array values are not accepted'
        )
    return value


def _require_exact_zero(value: object, *, name: str) -> None:
    """Check a converted zero against the original real, without narrowing it."""
    if value != 0:
        raise ValueError(f'{name} contains a nonzero value rounded to zero')


def require_finite_real(
    value: object, *, name: str, preserve_nonzero: bool = False,
) -> float:
    """Return a finite float from a non-Boolean real numeric scalar."""

    real_value = _require_real_scalar_kind(value, name=name)
    try:
        result = float(real_value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f'{name} must be finite real numeric scalar') from None
    if not np.isfinite(result):
        raise ValueError(f'{name} must be finite real numeric scalar')
    if preserve_nonzero and result == 0.0:
        _require_exact_zero(real_value, name=name)
    return result


def require_positive_finite_real(value: object, *, name: str) -> float:
    """Return a strictly positive finite real scalar."""

    result = require_finite_real(value, name=name)
    if result <= 0.0:
        raise ValueError(f'{name} must be a positive finite real scalar')
    return result


def require_nonnegative_finite_real(
    value: object, *, name: str, preserve_nonzero: bool = False,
) -> float:
    """Return a non-negative finite real scalar."""

    result = require_finite_real(value, name=name, preserve_nonzero=preserve_nonzero)
    if result < 0.0:
        raise ValueError(f'{name} must be a non-negative finite real scalar')
    return result


def require_optional_nonnegative_finite_real(
    value: object | None,
    *,
    name: str,
) -> float | None:
    """Return ``None`` or a non-negative finite real scalar."""

    if value is None:
        return None
    return require_nonnegative_finite_real(value, name=name)


def require_real_in_interval(
    value: object,
    *,
    name: str,
    lower: float,
    upper: float,
) -> float:
    """Return a finite real scalar in the closed interval ``[lower, upper]``."""

    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError('validator interval must be finite and ordered')
    result = require_finite_real(value, name=name)
    if result < lower or result > upper:
        raise ValueError(
            f'{name} must be a finite real scalar in [{lower}, {upper}]'
        )
    return result


def _mask_any(mask) -> bool:
    # Structured masks (including subarray fields) cannot be reduced directly.
    if mask.dtype.names is not None:
        return any(_mask_any(mask[field]) for field in mask.dtype.names)
    return bool(mask.any())


def _checked_array(value, name: str, reject_temporal: bool) -> np.ndarray | np.void:
    """Check the original mask before exposing a scalar record's fields."""
    if isinstance(value, np.ma.MaskedArray) and value.size:
        mask = np.ma.getmask(value)
        if mask is not np.ma.nomask and _mask_any(mask):
            raise ValueError(f'{name} must not contain masked values')
        if isinstance(value, np.ma.mvoid):
            # Extract the scalar from the 0-D view so indexing and copying
            # still operate on a record.
            value = np.asarray(value)[()]
    if reject_temporal and value.dtype.kind in 'mM':
        raise ValueError(f'{name} must contain only real numeric values')
    return value


def _indexed_rows(value: object) -> bool:
    # NumPy also accepts the sequence protocol without ABC registration.
    cls = type(value)
    return (
        hasattr(cls, '__len__') and hasattr(cls, '__getitem__')
        and not isinstance(value, (str, bytes, Mapping, np.generic))
    )


def _array_export(value):
    """Resolve an indexable object's array protocols before reading any rows."""
    try:
        buffer = memoryview(value)
    except TypeError:
        pass
    else:
        return np.asarray(buffer)

    for key in ('__array_struct__', '__array_interface__', '__array__'):
        try:
            export = getattr(value, key)
        except AttributeError:
            continue
        if key == '__array__':
            # Request original scalar categories, then check what the method
            # returned before a cast can erase a mask or a temporal dtype.
            array = export(np.dtype(object))
            if not isinstance(array, np.ndarray):
                raise TypeError('__array__ must return an ndarray')
            return array
        # Give NumPy the captured export, keeping its owner alive. Looking up
        # the descriptor again could select different coordinates.
        return np.asarray(SimpleNamespace(owner=value, **{key: export}))
    return None


def require_unmasked(
    values: Any, *, name: str, reject_temporal: bool = False,
) -> Any:
    """Check original operands and return the values to use for conversion.

    Indexable producers may reuse a row, and distinct array providers may
    overwrite the same buffer. Capture each nested export before the next.
    Keep visits local to this call, since even a read-only array can have
    a mutable mask. Never expand nomask to the shape of the data.
    """
    if isinstance(values, np.ndarray) and not values.dtype.hasobject:
        return _checked_array(values, name, reject_temporal)
    if values is None or type(values) in (str, bytes, int, float, bool):
        return values
    # Finish each child before requesting its next sibling. An explicit stack
    # keeps deeply nested lists and cycles in object storage off the call stack.
    pending = [_checked_operand(values, name, reject_temporal, active={}, seen={})]
    checked = None
    while pending:
        try:
            child = pending[-1].send(checked)
        except StopIteration as done:
            checked = done.value
            pending.pop()
        else:
            pending.append(child)
            checked = None
    return checked


def _object_fields(array):
    """Yield only views containing object slots, including subarray fields."""
    pending = [np.asarray(array)]
    while pending:
        field = pending.pop()
        if field.dtype.names is None:
            yield field
        else:
            pending.extend(field[k] for k in field.dtype.names
                           if field.dtype[k].hasobject)


def _checked_operand(value, name, reject_temporal, active, seen, *, freeze=False):
    """Share active cycle keys across the walk and completed visits within a row."""
    if value is None or type(value) in (str, bytes, int, float, bool):
        return value
    key = id(value)
    if key in active:
        return active[key]
    if key in seen:
        return seen[key]
    nested_export = False
    plain = type(value) in (list, tuple)
    if isinstance(value, (np.ndarray, np.void)):
        result = value
    elif isinstance(value, memoryview):
        result = np.asarray(value)
    elif plain:
        result = None
    elif _indexed_rows(value):
        try:
            result = _array_export(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name} has an invalid array export') from exc
        # Even owning storage can be shared scratch space between exports.
        nested_export = bool(active) and result is not None
    else:
        return value

    if result is not None:
        # Key visits by the original object, including distinct buffer slices.
        result = _checked_array(result, name, reject_temporal)
        snapshot = freeze or nested_export
        if snapshot:
            if isinstance(result, np.ma.MaskedArray):
                result = np.asarray(result)
            result = result.copy()
        if result.dtype.hasobject:
            # A shallow copy still aliases mutable coordinates. Those slots
            # can be reused by the next export, even from a different owner.
            active[key] = result
            children = {} if nested_export else seen
            detached = None
            for index, field in enumerate(_object_fields(result)):
                for k, item in enumerate(field.flat):
                    checked = yield _checked_operand(
                        item, name, reject_temporal, active, children, freeze=snapshot,
                    )
                    if checked is item:
                        continue
                    # A borrowed NumPy view still describes the original
                    # buffer, including any back-reference. A copy can hold
                    # checked rows that the buffer itself does not contain.
                    if (not snapshot and isinstance(item, memoryview)
                            and not checked.flags.owndata):
                        continue
                    # Keep checked rows for the consumer without writing into
                    # caller-owned slots. Frozen rows already own their copy.
                    if not snapshot and detached is None:
                        result = result.copy()
                        active[key] = result
                        detached = tuple(_object_fields(result))
                    target = field if snapshot else detached[index]
                    target.flat[k] = checked
            del active[key]
        if (result is not value or result.dtype.hasobject
                or isinstance(result, np.ma.MaskedArray)):
            seen[key] = result
        return result

    items = []
    # A cycle back to a producer must point at the snapshot. Otherwise NumPy
    # can call the producer again while discovering the array shape.
    active[key] = value if plain and not freeze else items
    rows = value if isinstance(value, Iterable) else (
        value[k] for k in range(len(value))
    )
    changed = freeze or not plain
    for item in rows:
        # A producer may reuse the entire row, including its providers.
        checked = yield _checked_operand(
            item, name, reject_temporal, active, seen if plain else {},
            freeze=freeze or not plain,
        )
        if checked is not item:
            changed = True
        items.append(checked)
    del active[key]
    result = value
    if changed:
        result = tuple(items) if type(value) is tuple else items
    seen[key] = result
    return result


def unmasked_view(values: Any, *, name: str) -> Any:
    """Detach a checked mask without copying ordinary array storage."""
    values = require_unmasked(values, name=name)
    return np.asarray(values) if isinstance(values, np.ma.MaskedArray) else values


def iter_unmasked(values, *, name: str):
    """Check arrays before iteration and individual yields before advancing."""
    if isinstance(values, (np.ndarray, np.void, memoryview)):
        yield from require_unmasked(values, name=name)
    else:
        for item in values:
            yield require_unmasked(item, name=name)


def unmasked_sequence(values: Any, *, name: str) -> Any:
    """Materialize one-shot inputs once, preserving any visible array mask."""
    if (isinstance(values, Iterable)
            and not isinstance(values, (np.ndarray, Sequence, set, frozenset))):
        values = tuple(values)
    return unmasked_view(values, name=name)


def _as_original_array(values: Any, *, name: str) -> np.ndarray:
    # Temporal ndarrays can turn into Python integers on object conversion.
    values = require_unmasked(values, name=name, reject_temporal=True)
    try:
        # Object conversion preserves the element categories of mixed Python
        # sequences. A normal NumPy coercion could otherwise turn ``[False,
        # 1.0]`` into floats before Boolean rejection.
        return np.asarray(values, dtype=object)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be an array of real numeric values') from None


def _require_real_array_kind(arr: np.ndarray, *, name: str) -> None:
    if arr.dtype.kind in 'iuf':
        return
    if arr.dtype.kind == 'O' and all(
        _is_real_numeric(item)
        for item in arr.flat
    ):
        return
    raise ValueError(
        f'{name} must contain only real numeric values; Boolean, complex, '
        'and string values are not accepted'
    )


def _real_float64_array(arr: np.ndarray, *, name: str) -> np.ndarray:
    """Convert a validated original real-numeric array to float64."""

    _require_real_array_kind(arr, name=name)
    try:
        # Canonicalization may round to a subnormal, zero or infinity. The
        # finite-input wrapper decides whether the converted value is allowed;
        # derived-real consumers deliberately retain nonfinite intermediates.
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            result = np.asarray(arr, dtype=np.float64)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(
            f'{name} must contain real numeric values representable as float64'
        ) from None
    return result


def _finite_float64_array(
    arr: np.ndarray, *, name: str, preserve_nonzero: bool = False,
) -> np.ndarray:
    result = _real_float64_array(arr, name=name)
    if not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must contain only finite values')
    if preserve_nonzero:
        for value in arr[result == 0.0]:
            _require_exact_zero(value, name=name)
    return result


def require_ordered_bounds(
    values: Sequence[Sequence[object]] | np.ndarray,
    *,
    name: str,
    dim: int,
) -> tuple[tuple[float, float], ...]:
    """Return finite strictly ordered bounds with finite interval lengths."""

    arr = _as_original_array(values, name=name)
    if arr.shape != (dim, 2):
        raise ValueError(f'{name} must have shape ({dim}, 2)')
    converted = _finite_float64_array(arr, name=name)
    result: list[tuple[float, float]] = []
    for axis, (lo, hi) in enumerate(converted):
        with np.errstate(over='ignore', invalid='ignore'):
            length = float(hi - lo)
        if not hi > lo or not np.isfinite(length):
            raise ValueError(
                f'{name}[{axis}] must be strictly ordered with a finite '
                'positive length'
            )
        result.append((float(lo), float(hi)))
    return tuple(result)


def require_index_array(
    values: Sequence[object] | np.ndarray,
    *,
    name: str,
    shape: tuple[int, ...] | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
) -> np.ndarray:
    """Return an owned C-contiguous exact-integer array, optionally checking shape."""

    arr = _as_original_array(values, name=name)
    if shape is not None and arr.shape != shape:
        raise ValueError(f'{name} must have shape {shape}')
    values_exact = [
        require_index(
            item,
            name=f'{name}[{position}]',
            minimum=minimum,
            maximum=maximum,
        )
        for position, item in enumerate(arr.flat)
    ]
    try:
        reshaped = np.array(
            values_exact,
            dtype=np.int64,
            copy=True,
            order='C',
        ).reshape(arr.shape)
        return np.array(reshaped, dtype=np.int64, copy=True, order='C')
    except (OverflowError, TypeError, ValueError):
        raise ValueError(
            f'{name} must contain exact integers representable as signed int64'
        ) from None
