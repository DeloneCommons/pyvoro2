"""Compact evidence for evaluated active steps, separate from the final fit."""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
from types import MappingProxyType

import numpy as np

from ._availability import _require_same
from ._diagnostics import _Diagnostics, _FIT_SUMMARIES, _immutable_array, _REASON
from ._identity import _observation_identity, _source_identity


def _summary_reasons(diagnostics):
    return MappingProxyType({
        f'/{name}_all': _REASON
        for name in _FIT_SUMMARIES if name in diagnostics.missing
    })


@dataclass(frozen=True, slots=True)
class _Step:
    """Immutable scalar results and associations, with no weight trajectory."""

    observations: object
    source: object
    fitted_mask: bytes
    next_mask: bytes
    evaluated_weights: bytes
    fields: tuple[tuple[str, object], ...]
    reasons: tuple[tuple[str, str], ...]

    def check(self, row):
        for name, value in self.fields:
            _require_same(name, getattr(row, name), value)
        if self.reasons != tuple(
            (f'/{name}_all', _REASON) for name in _FIT_SUMMARIES
            if getattr(row, name + '_all') is None
        ):
            raise ValueError('inconsistent active history diagnostic evidence')


def _mask_id(mask):
    return sha256(np.asarray(mask, dtype=bool).tobytes()).digest()


def _evaluated_step(cls, observations, weights, active, new_active, **values):
    """Measure once at the vector sent to realization, after any fallback."""

    diagnostics = _Diagnostics(observations, weights)
    values.update(
        n_active_fit=int(np.count_nonzero(active)),
        n_active=int(np.count_nonzero(new_active)),
        n_added=int(np.count_nonzero(~active & new_active)),
        n_removed=int(np.count_nonzero(active & ~new_active)),
        rms_residual_all=diagnostics.values['rms_residual'],
        max_residual_all=diagnostics.values['max_residual'],
    )
    step = _Step(
        _observation_identity(observations), _source_identity(observations),
        _mask_id(active), _mask_id(new_active),
        sha256(np.asarray(weights, dtype='<f8').tobytes()).digest(),
        tuple(values.items()), tuple(_summary_reasons(diagnostics).items()),
    )
    return cls(**values, _history_init=step)


@dataclass(frozen=True, slots=True)
class _Trace:
    active_mask: bytes
    marginal: tuple[int, ...]
    steps: tuple[_Step, ...] | None
    summary: tuple | None


class _HistoryInit:
    def __get__(self, instance, owner=None):
        return getattr(instance, '_evidence', None)


def _restore(cls, values, evidence):
    return cls(**values, _history_init=evidence)


class _HistoryBound:
    """Keep immutable associations through copy, replacement and pickle."""

    __slots__ = ('_evidence',)

    def __reduce__(self):
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return _restore, (type(self), values, self._evidence)


def _trace(mask, marginal, history, summary):
    steps = None if history is None else tuple(row._evidence for row in history)
    if steps:
        previous = None
        for iteration, (row, step) in enumerate(zip(history, steps), start=1):
            if not isinstance(step, _Step) or row.iteration != iteration:
                raise ValueError('missing or misplaced active history step')
            step.check(row)
            if previous is not None and previous != step.fitted_mask:
                raise ValueError('inconsistent active history fit mask')
            previous = step.next_mask
        if previous != _mask_id(mask):
            raise ValueError('active history does not end at the accepted mask')
    path = None if summary is None else tuple(
        getattr(summary, f.name) for f in fields(summary)
    )
    return _Trace(_mask_id(mask), tuple(marginal), steps, path)


def _bind_trace(owner, marginal, summary, evidence):
    if owner.history is not None:
        object.__setattr__(owner, 'history', tuple(owner.history))
    mask = _immutable_array(owner.active_mask)
    trace = _trace(mask, marginal, owner.history, summary)
    if evidence is not None and trace != evidence:
        raise ValueError('inconsistent active history or final mask')
    object.__setattr__(owner, 'active_mask', mask)
    object.__setattr__(owner, '_evidence', trace)


def _check_path(summary, rows, attempts, termination, cycle_length):
    """Check repeated path facts on the bound result and its plain projection."""

    if termination == 'cycle_detected':
        if type(cycle_length) is not int or not 1 <= cycle_length <= attempts:
            raise ValueError('inconsistent active cycle length')
    elif cycle_length is not None:
        raise ValueError('unexpected active cycle length')

    # A failed outer solve has no evaluation for its last attempt. A
    # mandatory refit never creates another outer history row.
    failed = termination in ('infeasible_active_set', 'numerical_failure')
    expected = attempts - int(failed)
    if rows is not None and len(rows) != expected:
        raise ValueError('inconsistent active history length')
    if summary is None:
        return

    def read(owner, name):
        return owner[name] if isinstance(owner, dict) else getattr(owner, name)

    if read(summary, 'n_iterations') != expected:
        raise ValueError('inconsistent active path length')
    if rows is not None:
        unidentified = any(
            read(row, 'fit_active_offsets_identified_by_data') is False for row in rows
        )
        field = 'ever_fit_active_offsets_unidentified_by_data'
        if read(summary, field) != unidentified:
            raise ValueError('inconsistent active offset history')
    for count, event, high, threshold in (
        ('fit_active_graph_n_components', 'fit_active_graph_disconnected',
         'max_fit_active_graph_components', 1),
        ('fit_active_effective_graph_n_components',
         'fit_active_effective_graph_disconnected',
         'max_fit_active_effective_graph_components', 1),
        ('n_unaccounted_pairs', 'unaccounted_pairs', 'max_n_unaccounted_pairs', 0),
    ):
        first = read(summary, 'first_' + event + '_iter')
        ever = read(summary, 'ever_' + event)
        maximum = read(summary, high)
        if ever != (first is not None) or ever != (maximum > threshold):
            raise ValueError(f'inconsistent active path event {event}')
        if rows is not None:
            counts = [read(row, count) for row in rows]
            initial = next((k for k, n in enumerate(counts, 1) if n > threshold), None)
            if first != initial or maximum != max(counts, default=0):
                raise ValueError(f'inconsistent active history event {event}')


def _check_history(result):
    trace = _trace(result.active_mask, result.marginal_constraints,
                   result.history, result.path_summary)
    if trace != result._evidence:
        raise ValueError('inconsistent active history or final mask')
    _check_path(result.path_summary, result.history, result.n_outer_iter,
                result.termination, result.cycle_length)
    if trace.steps is None:
        return
    for step in trace.steps:
        if step.observations != _observation_identity(result.constraints) or (
            step.source != _source_identity(result.constraints)
        ):
            raise ValueError('active history has different source observations')
