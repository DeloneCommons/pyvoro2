"""Immutable local projections of producer-owned diagnostic evidence."""

from __future__ import annotations

from dataclasses import fields
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..._internal.validation import require_unmasked, unmasked_view
from ._diagnostics import (
    _Diagnostics,
    _EDGE_COLUMNS,
    _FIT_COLUMNS,
    _immutable_array,
    _REASON,
)
from ._identity import _ObservationBoundResult, _require_observation_association


def _check_fields(owner, *, initializing=False, skip=()):
    """Check a record's own operands, without walking into child objects.

    A constructor may detach a complete mask. Rechecking an existing record
    before a comparison or export must leave it untouched.
    """
    for f in fields(owner):
        if f.name in skip:
            continue
        value = getattr(owner, f.name)
        if value is None or type(value) in (str, bool, int, float):
            continue
        if initializing:
            plain = unmasked_view(value, name=f.name)
            if plain is not value:
                object.__setattr__(owner, f.name, plain)
        else:
            require_unmasked(value, name=f.name)


class _DiagnosticInit:
    """Carry the producer snapshot through dataclass replacement."""

    def __get__(self, instance, owner=None):
        return getattr(instance, '_diagnostics', None)


def _require_same(name, actual, expected, *, equal_nan=False):
    require_unmasked(actual, name=name)
    if expected is not actual:
        require_unmasked(expected, name=name)
    if isinstance(expected, np.ndarray):
        valid = (
            isinstance(actual, np.ndarray)
            and actual.dtype == expected.dtype
            and np.array_equal(actual, expected, equal_nan=equal_nan)
        )
    else:
        valid = type(actual) is type(expected) and actual == expected
    if not valid:
        raise ValueError(f'inconsistent or unavailable separator diagnostic {name}')


def _restore_projection(cls, values, snapshot):
    return cls(**values, _diagnostics_init=snapshot)


def _projection_reduce(owner):
    values = {f.name: getattr(owner, f.name) for f in fields(owner)}
    return _restore_projection, (type(owner), values, owner._diagnostics)


class _DiagnosticOwner(_ObservationBoundResult):
    """Project only fields belonging to this object, in its own row order."""

    __slots__ = ('_diagnostics',)
    _diagnostic_fields: tuple[str, ...]

    @staticmethod
    def _key(name):
        return 'predicted' if name == 'predictions' else name

    def _bind_diagnostics(self, snapshot: _Diagnostics | None, *, view=False):
        if snapshot is not None and not isinstance(snapshot, _Diagnostics):
            raise ValueError('invalid separator diagnostic evidence')
        object.__setattr__(self, '_diagnostics', snapshot)
        if snapshot is not None:
            self._check_diagnostics(snapshot)
        for name in self._diagnostic_fields:
            value = getattr(self, name)
            if snapshot is not None and not view:
                # A verified copy should share the producer's immutable array.
                value = snapshot.values[self._key(name)]
            elif value is not None:
                if snapshot is None and not np.all(np.isfinite(value)):
                    raise ValueError(f'non-finite {name} has no diagnostic evidence')
                if self._key(name) in _FIT_COLUMNS + _EDGE_COLUMNS:
                    value = _immutable_array(value, np.float64)
            object.__setattr__(self, name, value)

    def _check_diagnostics(self, expected: _Diagnostics):
        actual = self._diagnostics
        if actual is not None:
            actual.check_origin()
        if actual is not None and actual is not expected:
            _require_observation_association(
                expected.observations, actual.observations, context='diagnostics',
            )
            _require_same('weights', actual.weights, expected.weights)
            if actual.missing != expected.missing or actual.masks.keys() != (
                expected.masks.keys()
            ):
                raise ValueError('inconsistent diagnostic availability')
            for name, mask in expected.masks.items():
                _require_same(name, actual.masks[name], mask)
        for name in self._diagnostic_fields:
            _require_same(name, getattr(self, name), expected.values[self._key(name)])

    @property
    def diagnostic_masks(self) -> Mapping[str, np.ndarray]:
        """Immutable masks by array field. True denotes an available row."""

        snapshot = self._diagnostics
        if snapshot is None:
            return MappingProxyType({
                name: _immutable_array(np.ones_like(value, dtype=bool))
                for name in self._diagnostic_fields
                if isinstance(value := getattr(self, name), np.ndarray)
            })
        return MappingProxyType({
            name: snapshot.masks[self._key(name)]
            for name in self._diagnostic_fields if self._key(name) in snapshot.masks
        })

    @property
    def unavailable_diagnostics(self) -> Mapping[str, str]:
        """Local field paths for numerical range exits, excluding absent state."""

        missing = {
            f'/{name}/{k}': _REASON
            for name, mask in self.diagnostic_masks.items()
            for k in np.flatnonzero(~mask)
        }
        if self._diagnostics is not None:
            for name in self._diagnostic_fields:
                if self._key(name) in self._diagnostics.missing:
                    missing[f'/{name}'] = _REASON
        return MappingProxyType(missing)


def _record_columns(owner, names, aliases):
    """Associate each exported name with its own column and proof mask."""

    masks = owner.diagnostic_masks
    return {
        aliases.get(name, name): (getattr(owner, name), masks.get(name))
        for name in names
    }


def _row_diagnostics(columns, k):
    """Project an independently interpretable diagnostic record."""

    row = {}
    missing = {}
    for key, (values, mask) in columns.items():
        if values is None:
            row[key] = None
        elif mask[k]:
            row[key] = float(values[k])
        else:
            row[key] = None
            missing[f'/{key}'] = _REASON
    if missing:
        row['unavailable_diagnostics'] = missing
    return row
