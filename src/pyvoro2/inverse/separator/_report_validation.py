"""Check separator exports against the operands retained in each payload.

Complete fits and active reports can replay source diagnostics. Extracted
rows and history retain only local structure and consistency checks.
"""

from __future__ import annotations

import math
import re
import sys

import numpy as np

from ..._internal.weight_transforms import weights_to_radii
from ._diagnostics import (
    _Diagnostics, _EDGE_COLUMNS, _EDGE_SUMMARIES, _FIT_COLUMNS, _FIT_SUMMARIES, _REASON,
)
from ._history import _check_path
from ._report_model import _verified_model
from .model import _model_parameters
from .problem import (
    _assemble_power_fit_problem, _build_active_set_connectivity_diagnostics,
)
from .realize import _require_realization_domain
from ._identity import (
    _CanonicalDomain,
    _IDENTITY_VERSION,
    _SOURCE_TYPE,
    _canonical_domain,
    _canonical_json_value,
    _domain_object,
    _fingerprint_payload,
    _originating_observations,
    _set_fingerprint,
)


_SCHEMA = {'name': 'pyvoro2.inverse.separator.report', 'version': 5}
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
    if namespace:
        _require(observations['fingerprint'] == _set_fingerprint(
            'sha256:' + namespace, ids,
        ), 'observation_set fingerprint')


def _observation(row, measurement):
    _require(measurement in ('fraction', 'position'), 'measurement')
    _require(type(row['input_index']) is int and str(row['input_index']) == (
        _ROW_ID.fullmatch(row['row_id'])[2]
    ), 'input_index')
    for name in (
        'target', 'confidence', 'distance', 'target_fraction', 'target_position',
    ):
        _number(row[name], name)
    _require(row['confidence'] >= 0. and row['distance'] > 0., 'observation')
    _require(row['measurement'] == measurement, 'measurement')
    _require(row['target'] == row['target_' + measurement], 'target')
    _require(type(row['explicit_shift']) is bool, 'explicit_shift')
    _require(_REASONS not in row, _REASONS)


def _pair(row):
    for name in ('site_i', 'site_j'):
        _require(type(row[name]) is int and row[name] >= 0, name)
    _require(row['site_i'] != row['site_j'], 'site pair')


def _shift(values, dimension=None):
    _require(type(values) is list and len(values) in (2, 3), 'shift')
    if dimension is not None:
        _length(values, dimension, 'shift')
    _require(all(type(v) is int for v in values), 'shift')


def _labels(row, dimension=None):
    _pair(row)
    index = row['constraint_index']
    _require(type(index) is int and index >= 0, 'constraint_index')
    _require(_ROW_ID.fullmatch(row['row_id']), 'row_id')
    _shift(row['shift'], dimension)


def _site_bounds(report):
    """The report uses either zero-based indices or external site IDs."""

    sites = []

    def pairs(rows):
        for row in rows:
            sites.extend((row['site_i'], row['site_j']))

    if report['kind'] == _REALIZED:
        pairs(report['records'])
        pairs(report['unaccounted_pairs'])
    else:
        pairs(report['constraints'])
    conflict = report.get('conflict')
    if conflict is not None:
        sites.extend(conflict['component_nodes'])
        sites.extend(conflict['cycle_nodes'])
        pairs(conflict['terms'])
    connectivity = report.get('connectivity')
    if connectivity is not None:
        sites.extend(connectivity['unconstrained_points'])
        for key in ('candidate_graph', 'effective_graph', 'active_graph',
                    'active_effective_graph'):
            graph = connectivity[key]
            if graph is not None:
                sites.extend(graph['isolated_points'])
                for nodes in graph['connected_components']:
                    sites.extend(nodes)
    _require(all(type(k) is int and k >= 0 for k in sites), 'site label')
    source = report['source']
    geometry = report.get('tessellation_diagnostics')
    if geometry is not None:
        # The realization backend receives the source points in index order.
        # External labeling only applies to the reported pairs and graphs.
        for name in ('empty_ids', 'missing_ids'):
            _require(all(type(k) is int and 0 <= k < source['n_points']
                         for k in geometry[name]), name)
    if not report['use_ids']:
        _require(all(k < source['n_points'] for k in sites), 'site label')
    elif source['binding'] == 'bound':
        _require(source['ids'] is not None and set(sites) <= set(source['ids']),
                 'site label')
    elif report['kind'] != _REALIZED:
        ids = report['model']['sites']['ids']
        _require(ids is not None and set(sites) <= set(ids), 'site label')


def _row(row, *, present, fit, measurement):
    local = _Local()
    _labels(row)
    _number(row['target'], 'target')
    for name in _MEASUREMENTS:
        local.diagnostic(row[name], f'/{name}', present=present)
    if measurement is not None:
        _require(measurement in ('fraction', 'position'), 'measurement')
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
        for name in ('alpha', 'beta'):
            _require(row[name] is None or row[name] > 0., name)
        weight = row['edge_weight']
        _require(weight is None or weight >= 0., 'edge_weight')
    else:
        _number(row['confidence'], 'confidence')
        _require(row['confidence'] >= 0., 'confidence')
        for name in ('active', 'marginal'):
            _require(type(row[name]) is bool, name)
        for name in ('toggle_count', 'realized_toggle_count', 'first_realized_iter',
                     'last_realized_iter'):
            _require(type(row[name]) is int, name)
        _geometry(row)
    local.finish(row)


def _boundaries(row, dimension):
    measure = row['boundary_measure']
    if measure is not None:
        _number(measure, 'boundary_measure')
        _require(measure >= 0., 'boundary_measure')
    shifts = row['realized_shifts']
    _require(type(shifts) is list, 'realized_shifts')
    for shift in shifts:
        _shift(shift, dimension)
        dimension = len(shift)


def _geometry(row):
    _boundaries(row, len(row['shift']))
    for name in _GEOMETRY_FLAGS:
        _require(type(row[name]) is bool, name)
    shifts = row['realized_shifts']
    same = row['shift'] in shifts
    _require(row['realized'] == bool(shifts), 'realized')
    _require(row['realized_same_shift'] == same, 'realized_same_shift')
    _require(row['realized_other_shift'] == (bool(shifts) and not same),
             'realized_other_shift')
    _require(shifts or row['boundary_measure'] is None, 'boundary_measure')


def _unaccounted(row, dimension=None):
    _pair(row)
    _boundaries(row, dimension)
    _require(row['realized_shifts'] and _REASONS not in row, 'unaccounted pair')


def _counters(row, attempts):
    first, last = row['first_realized_iter'], row['last_realized_iter']
    _require((first == last == -1) or 1 <= first <= last <= attempts,
             'realized iterations')
    _require(0 <= row['toggle_count'] <= attempts, 'toggle_count')
    _require(0 <= row['realized_toggle_count'] < attempts, 'realized_toggle_count')


def _check_rms_availability(summary, count, suffix):
    # A single magnitude is both the maximum and the RMS. With multiple
    # rows the maximum can exceed the range even when the RMS fits.
    key = 'rms_residual' + suffix
    if summary['max_residual' + suffix] is not None:
        _require(summary[key] is not None, key)
    elif count == 1:
        _require(summary[key] is None, key)


def _column_value(expected: _Diagnostics, name: str, k: int) -> float | None:
    """Project one source value using its own range decision."""
    if expected.values[name] is None or not expected.masks[name][k]:
        return None
    return float(expected.values[name][k])


def _measurements(row, expected, k):
    for name in _FIT_COLUMNS:
        key = 'residual' if name == 'residuals' else name
        _require(row[key] == _column_value(expected, name, k), key)


def _measurement_summary(local, report, expected, suffix=''):
    present = expected is not None and expected.weights is not None
    for name in _FIT_SUMMARIES:
        key = name + suffix
        value = report['summary'][key]
        local.summary(value, f'/summary/{key}', present=present)
        if present:
            _require(value == expected.values[name], key)


def _fit_state(report):
    present = report['weights'] is not None
    n = report['source']['n_points']
    _require(n == report['summary']['n_points'], 'n_points')
    for name in ('weights', 'radii'):
        if present:
            _length(report[name], n, name)
            for value in report[name]:
                _number(value, name)
                if name == 'radii':
                    _require(value >= 0., name)
        else:
            _require(report[name] is None, name)
    objective = report['objective_breakdown']
    if present:
        _number(report['weight_shift'], 'weight_shift')
        radii, _ = weights_to_radii(
            report['weights'], weight_shift=report['weight_shift'],
        )
        _require(report['radii'] == radii.tolist(), 'radii')
        for name in ('total', 'mismatch', 'regularization', 'penalties_total'):
            _number(objective[name], name)
        _length(objective['penalty_terms'], len(report['model']['penalties']),
                'penalty_terms')
        for term in objective['penalty_terms']:
            _number(term['value'], 'penalty_terms')
    else:
        _require(report['weight_shift'] is objective is None, 'absent fit')
        _require(not report['summary']['converged'], 'converged')
    return present


def _loss_map(report, local):
    for k, alpha in enumerate(report['model']['mismatch']['alpha']):
        local.diagnostic(alpha, f'/model/mismatch/alpha/{k}')


def _objective(report, local, problem):
    """Re-evaluate the reported model at the outgoing weights, without a solve."""
    data = report['objective_breakdown']
    summary = report['summary']
    success = summary['is_optimal'] or summary['converged']
    if success:
        # A zero contrast can give a finite trial cost even at an infinite slope.
        enabled = problem.confidence > 0.
        _require(np.all(np.isfinite(problem.alpha[enabled])), 'active loss slope')
    evaluated = problem.objective_breakdown(report['weights'])
    for name in ('total', 'mismatch', 'regularization', 'penalties_total'):
        _require(data[name] == getattr(evaluated, name), name)
    _require([(p['name'], p['value']) for p in data['penalty_terms']]
             == list(evaluated.penalty_terms), 'penalty_terms')
    groups, worst = evaluated.hard_by_space, evaluated.hard_worst_row
    passed = evaluated.hard_constraints_satisfied
    _require(data['hard_constraints_satisfied'] is passed, 'hard_constraints_satisfied')
    if success:
        _require(passed and problem.hard_feasible, 'hard success')

    def check(value, actual, path):
        if actual is None:
            _require(value is None, path)
        else:
            local.summary(value, '/objective_breakdown/' + path)
            _require(value == (None if math.isinf(actual) else actual), path)

    for name in ('max_violation', 'max_tolerance'):
        key = 'hard_' + name
        check(data[key], getattr(evaluated, key), key)
    _length(data['hard_by_space'], len(groups), 'hard_by_space')
    for k, group in enumerate(groups):
        saved = data['hard_by_space'][k]
        _require(saved['space'] == group.space, 'hard space')
        _require(saved['satisfied'] is group.satisfied, 'hard status')
        for name in ('max_violation', 'max_tolerance'):
            check(saved[name], getattr(group, name), f'hard_by_space/{k}/{name}')
    row = data['hard_worst_row']
    if worst is None:
        _require(row is None, 'hard_worst_row')
    else:
        _require(type(row['constraint_index']) is int, 'hard_worst_row')
        for name in ('constraint_index', 'row_id', 'space'):
            _require(row[name] == getattr(worst, name), 'hard_worst_row')
        for name in ('violation', 'tolerance'):
            check(row[name], getattr(worst, name), 'hard_worst_row/' + name)


def _term(term):
    _pair(term)
    index = term['constraint_index']
    _require(type(index) is int and index >= 0, 'constraint_index')
    _require(term['relation'] in ('<=', '>='), 'relation')
    _number(term['bound_value'], 'bound_value')
    _require(_REASONS not in term, _REASONS)


def _conflict(report, problem):
    indices = report['summary']['conflicting_constraint_indices']
    conflict = report['conflict']
    witness = problem.hard_conflict
    _require(report['summary']['hard_feasible'] is problem.hard_feasible,
             'hard_feasible')
    _require((conflict is None) == (witness is None), 'hard conflict')
    if conflict is None:
        _require(indices == [], 'conflicting_constraint_indices')
        return
    data = report['model']
    ids = data['sites']['ids'] if report['use_ids'] else None
    terms = witness.to_records(ids=ids)
    _length(conflict['terms'], len(terms), 'conflict terms')
    for name in ('component_nodes', 'cycle_nodes'):
        expected = [k if ids is None else ids[k] for k in getattr(witness, name)]
        _require(conflict[name] == expected, name)
    local = conflict['constraint_indices']
    _require(all(type(i) is int for i in local) and indices == local,
             'constraint_indices')
    rows = report['constraints']
    referenced = set()
    for term, expected in zip(conflict['terms'], terms):
        _term(term)
        _same(term, expected, expected)
        index = term['constraint_index']
        _require(index < len(rows), 'constraint_index')
        _same(term, rows[index], ('site_i', 'site_j', 'row_id'))
        _require(term['space'] == data['feasible']['space'][index], 'hard space')
        referenced.add(index)
    _require(local == sorted(referenced), 'constraint_indices')


def _identification(record, expected):
    """Zero-cost anchors can change identification without changing a fit."""
    for name in (
        'candidate_offsets_identified_by_data', 'active_offsets_identified_by_data',
        'offsets_identified_in_objective',
    ):
        # Identity distinguishes Boolean flags from 0/1 and the fixed-fit null.
        _require(record[name] is getattr(expected, name), name)


def _fit(report, measurement, model):
    local = _Local()
    present = _fit_state(report)
    summary = report['summary']
    _require(summary['measurement'] == measurement, 'measurement')
    for name in ('status', 'solver'):
        _require(type(summary[name]) is str, name)
    for name in ('linear_backend', 'status_detail'):
        _require(summary[name] is None or type(summary[name]) is str, name)
    for name in ('is_optimal', 'is_infeasible', 'hard_feasible', 'converged'):
        _require(type(summary[name]) is bool, name)
    _require(summary['is_optimal'] == (summary['status'] == 'optimal'), 'is_optimal')
    _require(summary['is_infeasible'] == (
        summary['status'] == 'infeasible_hard_constraints'
    ), 'is_infeasible')
    rows = report['fit_records']
    _ordered_rows(report, rows)
    _loss_map(report, local)
    problem = _assemble_power_fit_problem(model)
    if report.get('connectivity') is not None:
        _identification(report['connectivity'], problem.connectivity)
    _conflict(report, problem)
    # External evaluations supply weights and can use custom statuses.
    # Without weights the solver has exactly two failure exits.
    if summary['is_infeasible']:
        _require(problem.hard_conflict is not None, 'infeasible status without witness')
    elif not present:
        _require(summary['status'] == 'numerical_failure' and problem.hard_feasible,
                 'weightless fit status')
    if present:
        _objective(report, local, problem)
    # Use the source observations even when the working loss has another unit.
    expected = _Diagnostics(problem.constraints, report['weights'])
    _length(report['used_shifts'], len(rows), 'used_shifts')
    for k, (row, obs) in enumerate(zip(rows, report['constraints'])):
        _row(row, present=present, fit=True, measurement=measurement)
        _measurements(row, expected, k)
        _same(obs, row, ('site_i', 'site_j', 'shift', 'measurement', 'target'))
        _shift(report['used_shifts'][k], len(row['shift']))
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
            _require(value == rows[k][key] == _column_value(expected, name, k), name)
    for name in _EDGE_SUMMARIES:
        local.summary(edge[name], f'/edge_diagnostics/{name}', present=present)
        _require(edge[name] == expected.values[name], name)
    _measurement_summary(local, report, expected)
    local.finish(report)


def _realized(report):
    rows = report['records']
    _ordered_rows(report, rows)
    for row in rows:
        _labels(row, report['source']['dimension'])
        _geometry(row)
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
        _unaccounted(row, report['source']['dimension'])
    _require(_REASONS not in report, _REASONS)


def _step(row, *, n_candidates=None):
    local = _Local()
    for name in ('rms_residual_all', 'max_residual_all'):
        local.summary(row[name], '/' + name)
    _check_rms_availability(row, n_candidates, '_all')
    _number(row['weight_step_norm'], 'weight_step_norm')
    _require(row['weight_step_norm'] >= 0., 'weight_step_norm')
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
    _require(history is None or type(history) is list, 'history')
    _check_path(report['path_summary'], history, summary['n_outer_iter'],
                summary['termination'], summary['cycle_length'])
    if history is None:
        return
    for k, row in enumerate(history):
        _step(row, n_candidates=len(report['constraints']))
        _require(row['iteration'] == k + 1, 'iteration')
        if k:
            _require(row['n_active_fit'] == history[k - 1]['n_active'], 'n_active_fit')
    if history:
        _require(history[-1]['n_active'] == summary['n_active_final'], 'n_active_final')


def _active_outcome(summary, fit):
    """Only early failures determine the outer stop from the inner status."""
    inner = fit['summary']
    if fit['weights'] is not None:
        expected = 'optimal' if inner['converged'] else 'max_iter'
        _require(inner['status'] == expected and fit['conflict'] is None,
                 'weighted active fit')

    stop = summary['termination']
    _require(summary['converged'] is (stop == 'self_consistent'), 'converged')
    if stop == 'infeasible_active_set':
        _require(inner['is_infeasible'], 'infeasible_active_set')
    elif stop == 'numerical_failure':
        _require(inner['status'] == 'numerical_failure', 'numerical_failure')
    else:
        _require(stop in ('self_consistent', 'cycle_detected', 'max_outer_iter'),
                 'termination')


def _active(report, measurement, model):
    local = _Local()
    fit = report['fit']
    nested = _report(fit, _FIT)
    _same(report, fit, ('source', 'producer', 'use_ids'))
    # A subset has its own fingerprint and may have no rows to compare.
    _require(fit['observation_set']['measurement'] == measurement,
             'selected measurement')
    _loss_map(report, local)
    summary = report['summary']
    _active_outcome(summary, fit)
    constraints = report['constraints']
    marginal = summary['marginal_constraint_indices']
    _require(marginal == sorted(set(marginal)) and all(
        0 <= k < len(constraints) for k in marginal
    ), 'marginal_constraint_indices')
    present = fit['weights'] is not None
    availability = report['availability']
    for name in ('weights', 'records', 'realization'):
        _require(availability[name] is present, name)
    _require(availability['reason'] == (
        None if present else fit['summary']['status']
    ), 'availability')
    ids = fit['observation_set']['row_ids']
    mask = report['active_mask']
    _length(mask, len(constraints), 'active_mask')
    _require(all(type(b) is bool for b in mask), 'active_mask')
    selection = np.asarray(mask, dtype=bool)
    projected = _model_parameters(model, selection)
    _require(projected == _model_parameters(nested), 'selected model')
    selected = set(ids)
    subset = [row for row, keep in zip(constraints, mask) if keep]
    _require([row['row_id'] for row in subset] == ids, 'active_mask')
    _require(len(subset) == len(ids) == summary['n_active_final'], 'active rows')
    for k, obs in enumerate(subset):
        selected_row = dict(obs, constraint_index=k)
        _require(fit['constraints'][k] == selected_row, 'active subset')
    candidates = _originating_observations(model, context='active report')
    if report.get('connectivity') is not None:
        # The outer record describes both the candidates and the final mask,
        # even after a failed refit. Never infer the selection from history.
        facts = _build_active_set_connectivity_diagnostics(
            candidates, selection, model=model, gauge_policy='',
        )
        _identification(report['connectivity'], facts)
    rows = report['diagnostics']
    expected = None
    if present:
        # The nested fit covers only selected rows. Replay all candidates at
        # its final weights, independently of any earlier history evaluations.
        expected = _Diagnostics(candidates, fit['weights'])
        if len(subset) == len(constraints):
            for name in ('rms_residual', 'max_residual'):
                _require(summary[name + '_all'] == fit['summary'][name], name)
        realized = report['realized']
        _report(realized, _REALIZED)
        _same(report, realized, ('source', 'producer', 'use_ids', 'observation_set',
                                 'tessellation_diagnostics'))
        _require(summary['n_realized_final'] == realized['summary']['n_realized'],
                 'n_realized_final')
        _ordered_rows(report, rows)
        fitted = iter(fit['fit_records'])
        aligned = zip(rows, constraints, realized['records'])
        for k, (row, obs, geometry) in enumerate(aligned):
            _row(row, present=True, fit=False, measurement=measurement)
            _measurements(row, expected, k)
            _counters(row, summary['n_outer_iter'])
            _same(row, obs, ('site_i', 'site_j', 'shift', 'target', 'confidence'))
            _same(row, geometry, geometry.keys())
            _require(row['active'] == (row['row_id'] in selected), 'active')
            if row['active']:
                _same(row, next(fitted), _MEASUREMENTS + ('row_id',))
        marginal = [row for row in rows if row['marginal']]
        _require(report['marginal_records'] == marginal, 'marginal_records')
        # Dictionary equality alone would allow a Boolean in place of 0 or 1.
        for row in report['marginal_records']:
            _row(row, present=True, fit=False, measurement=measurement)
        _require(summary['marginal_constraint_indices'] == [
            row['constraint_index'] for row in marginal
        ], 'marginal_constraint_indices')
    else:
        for name in ('diagnostics', 'marginal_records', 'realized',
                     'tessellation_diagnostics'):
            _require(report[name] is None, name)
        _require(summary['n_realized_final'] is None, 'n_realized_final')
    _history(report)
    _measurement_summary(local, report, expected, '_all')
    local.finish(report)


def _numeric_metadata(value, field):
    """Check graph, certificate, path and geometry data outside diagnostics."""

    if isinstance(value, dict):
        for key, child in value.items():
            if key in ('issues', 'message', 'messages', 'gauge_policy', 'relation',
                       'kind', 'space', 'row_id'):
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


def _source(source, kind):
    """Verify provenance and return the domain used for connector checks."""
    dimension, count = source['dimension'], source['n_points']
    _require(type(dimension) is int and dimension in (2, 3), 'dimension')
    _require(type(count) is int and count >= 0, 'n_points')
    if source['binding'] == 'unbound':
        _require(kind == _FIT, 'geometry source binding')
        for name in ('points', 'ids', 'domain', 'fingerprint'):
            _require(source[name] is None, name)
        return None
    _require(source['binding'] == 'bound', 'binding')
    _length(source['points'], count, 'points')
    for point in source['points']:
        _length(point, dimension, 'point')
        for x in point:
            _number(x, 'coordinate')
    if source['ids'] is not None:
        _length(source['ids'], count, 'ids')
        _require(all(type(v) is int and v >= 0 for v in source['ids']), 'ids')
        _require(len(set(source['ids'])) == count, 'ids')
    # Realizations have no model to reconstruct. Check the domain here even
    # when no fit rows or weights are available.
    record = source['domain']
    domain = _domain_object(_CanonicalDomain(**record))
    if kind in (_ACTIVE, _REALIZED):
        _require_realization_domain(dimension, domain)
    canonical = _canonical_domain(domain, dimension=dimension).payload()
    _require(_canonical_json_value(record) == _canonical_json_value(canonical),
             'source domain')
    expected = _fingerprint_payload({
        'type': _SOURCE_TYPE, 'version': _IDENTITY_VERSION,
        'dimension': dimension, 'n_points': count, 'points': source['points'],
        'ids': source['ids'], 'domain': source['domain'],
    })
    _require(source['fingerprint'] == expected, 'source fingerprint')
    return domain


def _report(report, kind):
    _require(report['schema'] == _SCHEMA and report['kind'] == kind, 'schema')
    _require(type(report['schema']['version']) is int, 'schema version')
    _require(type(report['use_ids']) is bool, 'use_ids')
    _require(type(report['summary']) is dict, 'summary')
    producer = report['producer']
    _require(producer['name'] == 'pyvoro2' and type(producer['version']) is str,
             'producer')
    _require(type(report['warnings']) is list and all(
        type(warning) is str for warning in report['warnings']
    ), 'warnings')
    domain = _source(report['source'], kind)
    _site_bounds(report)
    for name in (
        'connectivity', 'conflict', 'path_summary', 'tessellation_diagnostics',
        'unaccounted_pairs', 'unrealized', 'used_shifts',
    ):
        if report.get(name) is not None:
            _numeric_metadata(report[name], name)
    for name, value in report['summary'].items():
        if name.startswith('n_') and not (name == 'n_realized_final' and value is None):
            _require(type(value) is int and value >= 0, name)
        if name.endswith('_indices'):
            _require(all(type(v) is int for v in value), name)
    measurement = report['observation_set']['measurement']
    _require(measurement in ('fraction', 'position'), 'measurement')
    if kind == _REALIZED:
        _require('model' not in report and 'model_fingerprint' not in report, 'model')
        _realized(report)
        return
    _ordered_rows(report, report['constraints'])
    for row in report['constraints']:
        _labels(row, report['source']['dimension'])
        _observation(row, measurement)
    model = _verified_model(report, domain)
    _require(report['model']['measurement'] == measurement, 'model measurement')
    if kind == _FIT:
        _fit(report, measurement, model)
    elif kind == _ACTIVE:
        _active(report, measurement, model)
    else:
        raise ValueError('unknown separator report kind')
    return model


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
            fit = 'algebraic_residual' in value
            markers = value.get(_REASONS, {})
            present = not fit or any(
                value[name] is not None or '/' + name in markers for name in _DEPENDENT
            )
            _row(value, present=present, fit=fit, measurement=value.get('measurement'))
        elif 'realized_shifts' in value or 'realized_same_shift' in value:
            _check_locations(value, None)
            if 'row_id' in value or 'constraint_index' in value or 'realized' in value:
                _labels(value)
                _geometry(value)
            else:
                _unaccounted(value)
        elif 'constraint_index' in value and 'target_fraction' in value:
            _labels(value)
            _observation(value, value['measurement'])
        elif 'constraint_index' in value and 'bound_value' in value:
            _term(value)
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
    except (KeyError, IndexError, TypeError, StopIteration, OverflowError) as error:
        raise ValueError('invalid separator report structure') from error
