"""Structural checks on finite separator exports.

Producers verify numerical provenance on bound objects before projecting.
Here we can still check presence, local reasons, ordering and repeated fields.
No computation on a flattened report can establish the original range proof.
"""

from __future__ import annotations

import re
import sys

from ._diagnostics import _EDGE_COLUMNS, _EDGE_SUMMARIES, _REASON
from ._history import _check_path
from ._identity import (
    _IDENTITY_VERSION,
    _SOURCE_TYPE,
    _fingerprint_payload,
    _set_fingerprint,
)


_SCHEMA = {'name': 'pyvoro2.inverse.separator.report', 'version': 4}
_FIT = 'power_weight_fit'
_REALIZED = 'realized_pair_diagnostics'
_ACTIVE = 'self_consistent_power_fit'
_REASONS = 'unavailable_diagnostics'
_MEASUREMENTS = ('predicted', 'predicted_fraction', 'predicted_position', 'residual')
_DEPENDENT = ('z_fit', 'algebraic_residual') + _MEASUREMENTS
_GEOMETRY_FLAGS = (
    'realized', 'realized_same_shift', 'realized_other_shift',
    'endpoint_i_empty', 'endpoint_j_empty',
)
_ROW_ID = re.compile(r'pyvoro2-separator-row-v1:([0-9a-f]{64}):([0-9]+):[0-9a-f]{64}')


def _require(condition, field):
    if not condition:
        raise ValueError(f'inconsistent separator report field {field}')


def _number(value, name):
    _require(type(value) in (float, int) and abs(value) <= sys.float_info.max, name)


def _length(values, size, name):
    _require(type(values) is list and len(values) == size, name)


def _same(left, right, names):
    for name in names:
        _require(left[name] == right[name], name)


class _Local:
    """Collect exactly the numerical nulls belonging to a single owner."""

    def __init__(self):
        self.missing = {}

    def diagnostic(self, value, path, *, present=True):
        if not present:
            _require(value is None, path)
        elif value is None:
            self.missing[path] = _REASON
        else:
            _number(value, path)

    def summary(self, value, path, *, present=True):
        self.diagnostic(value, path, present=present)
        if value is not None:
            _require(value >= 0., path)

    def finish(self, owner):
        if self.missing:
            _require(owner.get(_REASONS) == self.missing, _REASONS)
        else:
            _require(_REASONS not in owner, _REASONS)


def _ordered_rows(report, rows):
    observations = report['observation_set']
    ids = observations['row_ids']
    n = observations['n_rows']
    _require(type(n) is int and n == report['summary']['n_constraints'], 'n_rows')
    _length(ids, n, 'row_ids')
    _length(rows, n, 'records')
    _require(len(set(ids)) == n, 'row_ids')
    namespace = None
    for k, row in enumerate(rows):
        match = _ROW_ID.fullmatch(ids[k])
        _require(match and row['row_id'] == ids[k], 'row_id')
        _require(type(row['constraint_index']) is int and row['constraint_index'] == k,
                 'constraint_index')
        namespace = namespace or match[1]
        _require(namespace == match[1], 'row_id')
        if 'input_index' in row:
            _require(type(row['input_index']) is int and str(row['input_index']) == (
                match[2]
            ), 'input_index')
    if namespace:
        _require(observations['fingerprint'] == _set_fingerprint(
            'sha256:' + namespace, ids,
        ), 'observation_set fingerprint')


def _observation(row, measurement):
    for name in (
        'target', 'confidence', 'distance', 'target_fraction', 'target_position',
    ):
        _number(row[name], name)
    _require(row['measurement'] == measurement, 'measurement')
    _require(row['target'] == row['target_' + measurement], 'target')
    _require(type(row['explicit_shift']) is bool, 'explicit_shift')
    _require(_REASONS not in row, _REASONS)


def _labels(row, dimension=None):
    for name in ('site_i', 'site_j', 'constraint_index'):
        _require(type(row[name]) is int, name)
    if dimension is not None:
        _length(row['shift'], dimension, 'shift')
    _require(all(type(v) is int for v in row['shift']), 'shift')


def _row(row, *, present, fit, measurement):
    local = _Local()
    _labels(row)
    _number(row['target'], 'target')
    for name in _MEASUREMENTS:
        local.diagnostic(row[name], f'/{name}', present=present)
    if measurement is not None:
        _require(row['predicted'] == row['predicted_' + measurement], 'predicted')
    if fit:
        for name in _EDGE_COLUMNS:
            key = 'algebraic_residual' if name == 'residual' else name
            if key == 'beta':
                _number(row[key], key)
            else:
                local.diagnostic(row[key], f'/{key}', present=present or (
                    key not in _DEPENDENT
                ))
    else:
        _number(row['confidence'], 'confidence')
        for name in ('active', 'marginal'):
            _require(type(row[name]) is bool, name)
        for name in ('toggle_count', 'realized_toggle_count', 'first_realized_iter',
                     'last_realized_iter'):
            _require(type(row[name]) is int, name)
        _geometry(row)
    local.finish(row)


def _geometry(row):
    if row['boundary_measure'] is not None:
        _number(row['boundary_measure'], 'boundary_measure')
    for name in _GEOMETRY_FLAGS:
        _require(type(row[name]) is bool, name)
    for shift in row['realized_shifts']:
        _require(all(type(value) is int for value in shift), 'realized_shifts')


def _measurement_summary(local, report, rows, present, suffix=''):
    summary = report['summary']
    for name in ('rms_residual', 'max_residual'):
        key = name + suffix
        local.summary(summary[key], f'/summary/{key}', present=present)
    if present:
        residuals = [row['residual'] for row in rows]
        maximum = None
        if None not in residuals:
            maximum = max(map(abs, residuals), default=0.)
            _require(summary['rms_residual' + suffix] is not None, 'rms_residual')
        _require(maximum == summary['max_residual' + suffix], 'max_residual')


def _fit_state(report):
    present = report['weights'] is not None
    n = report['source']['n_points']
    _require(n == report['summary']['n_points'], 'n_points')
    for name in ('weights', 'radii'):
        if present:
            _length(report[name], n, name)
            for value in report[name]:
                _number(value, name)
        else:
            _require(report[name] is None, name)
    objective = report['objective_breakdown']
    if present:
        _number(report['weight_shift'], 'weight_shift')
        for name in ('total', 'mismatch', 'regularization', 'penalties_total',
                     'hard_max_violation', 'hard_max_tolerance'):
            _number(objective[name], name)
        for term in objective['penalty_terms']:
            _number(term['value'], 'penalty_terms')
    else:
        _require(report['weight_shift'] is objective is None, 'absent fit')
        _require(not report['summary']['converged'], 'converged')
    return present


def _fit(report, measurement):
    local = _Local()
    present = _fit_state(report)
    _require(report['summary']['measurement'] == measurement, 'measurement')
    rows = report['fit_records']
    _ordered_rows(report, rows)
    _length(report['used_shifts'], len(rows), 'used_shifts')
    for k, (row, obs) in enumerate(zip(rows, report['constraints'])):
        _row(row, present=present, fit=True, measurement=measurement)
        _same(obs, row, ('site_i', 'site_j', 'shift', 'measurement', 'target'))
        _require(report['used_shifts'][k] == row['shift'], 'used_shifts')
    edge = report['edge_diagnostics']
    for name in _EDGE_COLUMNS:
        values = edge[name]
        if not present and name in ('z_fit', 'residual'):
            _require(values is None, name)
            continue
        _length(values, len(rows), name)
        key = 'algebraic_residual' if name == 'residual' else name
        for k, value in enumerate(values):
            local.diagnostic(value, f'/edge_diagnostics/{name}/{k}')
            _require(value == rows[k][key], name)
    for name in _EDGE_SUMMARIES:
        local.summary(edge[name], f'/edge_diagnostics/{name}', present=present)
    if present:
        # Even without the original operands these implications hold for
        # exact nonnegative sums. Never infer a mixed mean from rounded rows.
        if None not in edge['residual']:
            _require(edge['rmse'] is not None and edge['mae'] is not None,
                     'algebraic means')
        if edge['weighted_l2'] is not None:
            _require(edge['weighted_rmse'] is not None, 'weighted_rmse')
        if all(row['confidence'] == 0 for row in report['constraints']):
            _require(edge['weighted_l2'] == edge['weighted_rmse'] == 0., 'zero weight')
    _measurement_summary(local, report, rows, present)
    local.finish(report)


def _realized(report):
    rows = report['records']
    _ordered_rows(report, rows)
    for row in rows:
        _labels(row, report['source']['dimension'])
        _geometry(row)
        shifts = row['realized_shifts']
        same = row['shift'] in shifts
        _require(row['realized'] == bool(shifts), 'realized')
        _require(row['realized_same_shift'] == same, 'realized_same_shift')
        _require(row['realized_other_shift'] == (bool(shifts) and not same),
                 'realized_other_shift')
        _require(_REASONS not in row, _REASONS)
    absent = [k for k, row in enumerate(rows) if not row['realized']]
    _require(report['unrealized'] == absent, 'unrealized')
    summary = report['summary']
    _require(summary['n_unrealized'] == len(absent), 'n_unrealized')
    for key in ('realized', 'same_shift', 'other_shift'):
        flag = 'realized' if key == 'realized' else 'realized_' + key
        _require(summary['n_' + key] == sum(row[flag] for row in rows), flag)
    _length(report['unaccounted_pairs'], summary['n_unaccounted_pairs'],
            'unaccounted_pairs')
    for row in report['unaccounted_pairs']:
        if row['boundary_measure'] is not None:
            _number(row['boundary_measure'], 'boundary_measure')
    _require(_REASONS not in report, _REASONS)


def _step(row):
    local = _Local()
    for name in ('rms_residual_all', 'max_residual_all'):
        local.summary(row[name], '/' + name)
    _number(row['weight_step_norm'], 'weight_step_norm')
    _require(type(row['fit_active_offsets_identified_by_data']) is bool,
             'fit_active_offsets_identified_by_data')
    for name in ('fit_active_graph_n_components',
                 'fit_active_effective_graph_n_components', 'n_unaccounted_pairs'):
        _require(type(row[name]) is int, name)
    for name in ('iteration', 'n_active', 'n_active_fit', 'n_realized',
                 'n_added', 'n_removed'):
        _require(type(row[name]) is int, name)
    _require(row['n_active_fit'] + row['n_added'] - row['n_removed'] == (
        row['n_active']
    ), 'n_active')
    local.finish(row)


def _history(report):
    summary = report['summary']
    history = report['history']
    _check_path(report['path_summary'], history, summary['n_outer_iter'],
                summary['termination'], summary['cycle_length'])
    if history is None:
        return
    for k, row in enumerate(history):
        _step(row)
        _require(row['iteration'] == k + 1, 'iteration')
        if k:
            _require(row['n_active_fit'] == history[k - 1]['n_active'], 'n_active_fit')
    if history:
        _require(history[-1]['n_active'] == summary['n_active_final'], 'n_active_final')


def _active(report, measurement):
    local = _Local()
    fit = report['fit']
    _report(fit, _FIT)
    _same(report, fit, ('source', 'producer'))
    summary = report['summary']
    constraints = report['constraints']
    present = fit['weights'] is not None
    availability = report['availability']
    for name in ('weights', 'records', 'realization'):
        _require(availability[name] is present, name)
    _require(availability['reason'] == (
        None if present else fit['summary']['status']
    ), 'availability')
    ids = fit['observation_set']['row_ids']
    selected = set(ids)
    subset = [row for row in constraints if row['row_id'] in selected]
    _require(len(subset) == len(ids) == summary['n_active_final'], 'active rows')
    for k, obs in enumerate(subset):
        expected = dict(obs, constraint_index=k)
        _require(fit['constraints'][k] == expected, 'active subset')
    rows = report['diagnostics']
    if present:
        realized = report['realized']
        _report(realized, _REALIZED)
        _same(report, realized, ('source', 'producer', 'observation_set',
                                 'tessellation_diagnostics'))
        _require(summary['n_realized_final'] == realized['summary']['n_realized'],
                 'n_realized_final')
        _ordered_rows(report, rows)
        fitted = iter(fit['fit_records'])
        for row, obs, geometry in zip(rows, constraints, realized['records']):
            _row(row, present=True, fit=False, measurement=measurement)
            _same(row, obs, ('site_i', 'site_j', 'shift', 'target', 'confidence'))
            _same(row, geometry, geometry.keys())
            _require(row['active'] == (row['row_id'] in selected), 'active')
            if row['active']:
                _same(row, next(fitted), _MEASUREMENTS + ('row_id',))
        marginal = [row for row in rows if row['marginal']]
        _require(report['marginal_records'] == marginal, 'marginal_records')
        _require(summary['marginal_constraint_indices'] == [
            row['constraint_index'] for row in marginal
        ], 'marginal_constraint_indices')
    else:
        for name in ('diagnostics', 'marginal_records', 'realized',
                     'tessellation_diagnostics'):
            _require(report[name] is None, name)
        _require(summary['n_realized_final'] is None, 'n_realized_final')
    _history(report)
    _measurement_summary(local, report, rows, present, '_all')
    local.finish(report)


def _numeric_metadata(value, field):
    """Check graph, certificate, path and geometry data outside diagnostics."""

    if isinstance(value, dict):
        for key, child in value.items():
            if key in ('issues', 'message', 'messages', 'gauge_policy', 'relation',
                       'kind'):
                continue
            if child is None and key in (
                'active_graph', 'active_effective_graph',
                'active_offsets_identified_by_data', 'boundary_measure',
                'first_fit_active_graph_disconnected_iter',
                'first_fit_active_effective_graph_disconnected_iter',
                'first_unaccounted_pairs_iter',
            ):
                continue
            _numeric_metadata(child, key)
    elif isinstance(value, list):
        for child in value:
            _numeric_metadata(child, field)
    else:
        _require(type(value) in (float, int, bool), field)


def _source(source):
    dimension, count = source['dimension'], source['n_points']
    _require(type(dimension) is int and dimension in (2, 3), 'dimension')
    _require(type(count) is int and count >= 0, 'n_points')
    if source['binding'] == 'unbound':
        for name in ('points', 'ids', 'domain', 'fingerprint'):
            _require(source[name] is None, name)
        return
    _require(source['binding'] == 'bound', 'binding')
    _length(source['points'], count, 'points')
    for point in source['points']:
        _length(point, dimension, 'point')
        for x in point:
            _number(x, 'coordinate')
    if source['ids'] is not None:
        _length(source['ids'], count, 'ids')
        _require(all(type(v) is int for v in source['ids']), 'ids')
    _numeric_metadata(source['domain'], 'domain')
    expected = _fingerprint_payload({
        'type': _SOURCE_TYPE, 'version': _IDENTITY_VERSION,
        'dimension': dimension, 'n_points': count, 'points': source['points'],
        'ids': source['ids'], 'domain': source['domain'],
    })
    _require(source['fingerprint'] == expected, 'source fingerprint')


def _report(report, kind):
    _require(report['schema'] == _SCHEMA and report['kind'] == kind, 'schema')
    _require(type(report['schema']['version']) is int, 'schema version')
    _source(report['source'])
    for name in (
        'connectivity', 'conflict', 'path_summary', 'tessellation_diagnostics',
        'unaccounted_pairs', 'unrealized', 'used_shifts',
    ):
        if report.get(name) is not None:
            _numeric_metadata(report[name], name)
    for name, value in report['summary'].items():
        if name.startswith('n_') and name != 'n_realized_final':
            _require(type(value) is int, name)
        if name.endswith('_indices'):
            _require(all(type(v) is int for v in value), name)
    measurement = report['observation_set']['measurement']
    _require(measurement in ('fraction', 'position'), 'measurement')
    if kind == _REALIZED:
        _realized(report)
        return
    _ordered_rows(report, report['constraints'])
    for row in report['constraints']:
        _labels(row, report['source']['dimension'])
        _observation(row, measurement)
    if kind == _FIT:
        _fit(report, measurement)
    elif kind == _ACTIVE:
        _active(report, measurement)
    else:
        raise ValueError('unknown separator report kind')


# Only these report children own separate sets of numerical nulls.
_CHILDREN = {
    _FIT: {'fit_records': 'row'},
    _ACTIVE: {
        'fit': _FIT, 'diagnostics': 'row', 'marginal_records': 'row', 'history': 'step',
    },
}


def _check_locations(value, owner):
    if isinstance(value, dict):
        if _REASONS in value:
            _require(owner in (_FIT, _ACTIVE, 'row', 'step'), _REASONS)
        children = _CHILDREN.get(owner, {})
        for key, child in value.items():
            _check_locations(child, children.get(key))
    elif isinstance(value, list):
        for child in value:
            _check_locations(child, owner)


def _projection(value):
    if isinstance(value, list):
        for item in value:
            _projection(item)
    elif isinstance(value, dict):
        kind = value.get('kind')
        if kind in (_FIT, _ACTIVE, _REALIZED) or 'observation_set' in value:
            _check_locations(value, kind)
            _report(value, kind)
        elif 'constraint_index' in value and 'predicted' in value:
            _check_locations(value, 'row')
            _require(_ROW_ID.fullmatch(value['row_id']), 'row_id')
            fit = 'algebraic_residual' in value
            markers = value.get(_REASONS, {})
            present = not fit or any(
                value[name] is not None or '/' + name in markers for name in _DEPENDENT
            )
            _row(value, present=present, fit=fit, measurement=value.get('measurement'))
        elif 'iteration' in value and 'rms_residual_all' in value:
            _check_locations(value, 'step')
            _step(value)
        else:
            _require(_REASONS not in value, _REASONS)
            for item in value.values():
                _projection(item)


def _validate_projection(value):
    """Check known separator shapes while retaining plain JSON traversal."""

    try:
        _projection(value)
    except (KeyError, IndexError, TypeError, StopIteration) as error:
        raise ValueError('invalid separator report structure') from error
