"""Compact evidence for evaluated active steps, separate from the final fit."""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields
from hashlib import sha256
from types import MappingProxyType

import numpy as np

from ._availability import _check_fields, _require_same
from ._diagnostics import _Diagnostics, _FIT_SUMMARIES, _immutable_array, _REASON
from ._identity import (
    _fingerprint_payload,
    _observation_identity,
    _source_identity,
    _vector_id,
)
from .model import _ModelState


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
    model_id: str
    fitted_mask: bytes
    next_mask: bytes
    evaluated_weights: bytes
    realized_mask: bytes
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
    return _vector_id(mask, dtype=bool)


def _evaluated_step(
    cls, observations, weights, active, new_active, realized, model_id, **values,
):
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
        _observation_identity(observations), _source_identity(observations), model_id,
        _mask_id(active), _mask_id(new_active),
        _vector_id(weights), _mask_id(realized),
        tuple(values.items()), tuple(_summary_reasons(diagnostics).items()),
    )
    return cls(**values, _history_init=step)


@dataclass(frozen=True, slots=True)
class _Trace:
    candidate: _ModelState | None
    active_mask: bytes
    marginal: tuple[int, ...]
    sequence: bytes | None
    summary: tuple | None


@dataclass(frozen=True, slots=True)
class _Acceptance:
    """Producer binding carried by the path summary, even without history."""

    trace: _Trace
    observations: str
    source: str
    termination: tuple
    fit: tuple
    counters: tuple[bytes, ...]
    realization: object | None


def _acceptance(state, trace=None):
    """Join the evaluated path to the separately accepted terminal refit."""

    origin = state.origin
    observations = origin.candidate_observations
    if trace is None:
        trace = _trace(
            origin.active_mask, state.marginal_constraints, state.history,
            state.path_summary, _ModelState(origin.candidate_model),
        )
    fit = state.fit
    objective = fit.objective_breakdown
    if objective is not None:
        _check_fields(objective)
    counters = ()
    if state.diagnostics is not None:
        counters = tuple(
            _vector_id(getattr(state.diagnostics, key), dtype='<i8')
            for key in ('toggle_count', 'realized_toggle_count',
                        'first_realized_iter', 'last_realized_iter')
        )
    return _Acceptance(
        trace, _observation_identity(observations).fingerprint,
        _source_identity(observations).fingerprint,
        (state.n_outer_iter, state.termination, state.converged, state.cycle_length),
        (fit._model_state.parameters, fit.status, fit.n_iter, fit.solver,
         fit.linear_backend, fit.converged,
         fit.hard_feasible, None if objective is None else astuple(objective),
         fit.conflicting_constraint_indices, _vector_id(fit.weights),
         _vector_id(fit.radii), fit.weight_shift),
        counters, None if state.realized is None else state.realized._realization,
    )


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


def _trace(mask, marginal, history, summary, candidate=None):
    if candidate is None and summary is not None and summary._evidence is not None:
        candidate = summary._evidence.trace.candidate
    sequence = None
    if history is not None:
        # Hash fixed-length step components in evaluation order. The
        # producer retains this digest on the path summary, so even direct
        # construction from public fields must match the original sequence.
        chain = sha256()
        previous = None
        model_id = None if candidate is None else _fingerprint_payload(
            {'model': candidate.parameters},
        )
        for iteration, row in enumerate(history, start=1):
            _check_fields(row)
            step = row._evidence
            if not isinstance(step, _Step) or row.iteration != iteration:
                raise ValueError('missing or misplaced active history step')
            step.check(row)
            if model_id is not None and step.model_id != model_id:
                raise ValueError('active history belongs to a different model')
            if previous is not None and previous != step.fitted_mask:
                raise ValueError('inconsistent active history fit mask')
            previous = step.next_mask
            chain.update(step.observations.fingerprint.encode('ascii'))
            chain.update(step.source.fingerprint.encode('ascii'))
            chain.update(step.fitted_mask + step.next_mask + step.realized_mask)
            chain.update(step.evaluated_weights)
            chain.update(_fingerprint_payload(dict(step.fields)).encode('ascii'))
        if previous is not None and previous != _mask_id(mask):
            raise ValueError('active history does not end at the accepted mask')
        sequence = chain.digest()
    if summary is not None:
        _check_fields(summary)
    path = None if summary is None else tuple(
        getattr(summary, f.name) for f in fields(summary)
    )
    return _Trace(candidate, _mask_id(mask), tuple(marginal), sequence, path)


def _bind_trace(owner, marginal, summary, evidence):
    if owner.history is not None:
        object.__setattr__(owner, 'history', tuple(owner.history))
    mask = _immutable_array(owner.active_mask)
    trace = _trace(mask, marginal, owner.history, summary)
    if summary is not None and summary._evidence is not None:
        if trace != summary._evidence.trace:
            raise ValueError('active history does not match the evaluated path')
    if evidence is not None and trace != evidence:
        raise ValueError('inconsistent active history or final mask')
    object.__setattr__(owner, 'active_mask', mask)
    object.__setattr__(owner, '_evidence', trace)


def _check_path(summary, rows, attempts, termination, cycle_length):
    """Check repeated path facts on the bound result and its plain projection."""

    if type(attempts) is not int or attempts < 1:
        raise ValueError('invalid outer iteration count')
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
    observations = _observation_identity(result.constraints)
    source = _source_identity(result.constraints)
    if source is None:
        raise ValueError('active result requires a bound geometry source')
    for row in result.history or ():
        step = row._evidence
        if step.observations != observations or step.source != source:
            raise ValueError('active history has different source observations')
