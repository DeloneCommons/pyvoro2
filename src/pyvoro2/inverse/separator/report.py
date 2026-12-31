"""Plain-Python report helpers for power-fitting results.

These helpers sit one layer above the numerical result objects. They keep the
solver API array-oriented while making it easy to export nested diagnostics into
JSON-friendly dictionaries and row lists for downstream packages.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from ...__about__ import __version__
from ..._internal.validation import (
    require_bool,
    require_index,
    require_nonnegative_index,
    unmasked_view,
)
from ._availability import _check_fields
from ._diagnostics import _EDGE_COLUMNS, _EDGE_SUMMARIES, _REASON
from ._report_model import _model_record
from ._report_validation import _SCHEMA, _validate_projection
from .constraints import SeparatorObservations
from .realize import RealizedPairDiagnostics
from .types import (
    ConnectivityDiagnostics,
    ConstraintGraphDiagnostics,
    HardConstraintConflict,
    SeparatorFitResult,
)
from ._identity import (
    _observation_set_report,
    _originating_observations,
    _require_observation_association,
    _source_report,
)


def _report_envelope(
    observations: SeparatorObservations, use_ids: bool,
) -> dict[str, object]:
    return {
        'schema': dict(_SCHEMA),
        'use_ids': use_ids,
        'producer': {
            'name': 'pyvoro2',
            'version': __version__,
        },
        'source': _source_report(observations),
        'observation_set': _observation_set_report(observations),
    }


def _label_nodes(nodes: tuple[int, ...], ids: np.ndarray | None) -> list[object]:
    labeled: list[object] = []
    for node in nodes:
        index = require_nonnegative_index(
            node, name='node', maximum=None if ids is None else len(ids) - 1,
        )
        if ids is None:
            labeled.append(index)
            continue
        value = ids[index]
        labeled.append(value.item() if hasattr(value, 'item') else value)
    return labeled


def _graph_record(
    graph: ConstraintGraphDiagnostics | None,
    *,
    ids: np.ndarray | None,
) -> dict[str, object] | None:
    if graph is None:
        return None
    _check_fields(graph)
    return {
        'n_points': graph.n_points,
        'n_constraints': graph.n_constraints,
        'n_edges': graph.n_edges,
        'isolated_points': _label_nodes(graph.isolated_points, ids),
        'connected_components': [
            _label_nodes(component, ids)
            for component in graph.connected_components
        ],
        'n_components': graph.n_components,
        'fully_connected': graph.fully_connected,
    }


def _connectivity_record(
    diagnostics: ConnectivityDiagnostics | None,
    *,
    ids: np.ndarray | None,
) -> dict[str, object] | None:
    if diagnostics is None:
        return None
    _check_fields(diagnostics)
    return {
        'unconstrained_points': _label_nodes(diagnostics.unconstrained_points, ids),
        'candidate_graph': _graph_record(diagnostics.candidate_graph, ids=ids),
        'effective_graph': _graph_record(diagnostics.effective_graph, ids=ids),
        'active_graph': _graph_record(diagnostics.active_graph, ids=ids),
        'active_effective_graph': _graph_record(
            diagnostics.active_effective_graph,
            ids=ids,
        ),
        'candidate_offsets_identified_by_data': (
            diagnostics.candidate_offsets_identified_by_data
        ),
        'active_offsets_identified_by_data': (
            diagnostics.active_offsets_identified_by_data
        ),
        'offsets_identified_in_objective': (
            diagnostics.offsets_identified_in_objective
        ),
        'gauge_policy': diagnostics.gauge_policy,
        'messages': list(diagnostics.messages),
    }


def _path_summary_record(summary: Any | None) -> dict[str, object] | None:
    if summary is None:
        return None
    return {
        'n_iterations': int(summary.n_iterations),
        'ever_fit_active_graph_disconnected': bool(
            summary.ever_fit_active_graph_disconnected
        ),
        'ever_fit_active_effective_graph_disconnected': bool(
            summary.ever_fit_active_effective_graph_disconnected
        ),
        'ever_fit_active_offsets_unidentified_by_data': bool(
            summary.ever_fit_active_offsets_unidentified_by_data
        ),
        'ever_unaccounted_pairs': bool(summary.ever_unaccounted_pairs),
        'max_fit_active_graph_components': int(
            summary.max_fit_active_graph_components
        ),
        'max_fit_active_effective_graph_components': int(
            summary.max_fit_active_effective_graph_components
        ),
        'max_n_unaccounted_pairs': int(summary.max_n_unaccounted_pairs),
        'first_fit_active_graph_disconnected_iter': (
            None
            if summary.first_fit_active_graph_disconnected_iter is None
            else int(summary.first_fit_active_graph_disconnected_iter)
        ),
        'first_fit_active_effective_graph_disconnected_iter': (
            None
            if summary.first_fit_active_effective_graph_disconnected_iter is None
            else int(summary.first_fit_active_effective_graph_disconnected_iter)
        ),
        'first_unaccounted_pairs_iter': (
            None
            if summary.first_unaccounted_pairs_iter is None
            else int(summary.first_unaccounted_pairs_iter)
        ),
    }


def _tessellation_record(diagnostics: Any | None) -> dict[str, object] | None:
    if diagnostics is None:
        return None
    issue_rows = []
    for issue in diagnostics.issues:
        issue_rows.append(
            {
                'code': issue.code,
                'message': issue.message,
                'severity': issue.severity,
                'examples': list(issue.examples),
            }
        )

    if hasattr(diagnostics, 'domain_volume'):
        return {
            'dimension': 3,
            'n_sites_expected': diagnostics.n_sites_expected,
            'n_cells_returned': diagnostics.n_cells_returned,
            'sum_cell_measure': diagnostics.sum_cell_volume,
            'domain_measure': diagnostics.domain_volume,
            'measure_ratio': diagnostics.volume_ratio,
            'measure_gap': diagnostics.volume_gap,
            'measure_overlap': diagnostics.volume_overlap,
            'sum_cell_volume': diagnostics.sum_cell_volume,
            'domain_volume': diagnostics.domain_volume,
            'volume_ratio': diagnostics.volume_ratio,
            'volume_gap': diagnostics.volume_gap,
            'volume_overlap': diagnostics.volume_overlap,
            'missing_ids': list(diagnostics.missing_ids),
            'empty_ids': list(diagnostics.empty_ids),
            'boundary_shift_available': diagnostics.face_shift_available,
            'face_shift_available': diagnostics.face_shift_available,
            'reciprocity_checked': diagnostics.reciprocity_checked,
            'n_boundaries_total': diagnostics.n_faces_total,
            'n_boundaries_orphan': diagnostics.n_faces_orphan,
            'n_boundaries_mismatched': diagnostics.n_faces_mismatched,
            'n_faces_total': diagnostics.n_faces_total,
            'n_faces_orphan': diagnostics.n_faces_orphan,
            'n_faces_mismatched': diagnostics.n_faces_mismatched,
            'ok_measure': diagnostics.ok_volume,
            'ok_volume': diagnostics.ok_volume,
            'ok_reciprocity': diagnostics.ok_reciprocity,
            'ok': diagnostics.ok,
            'issues': issue_rows,
        }

    if hasattr(diagnostics, 'domain_area'):
        return {
            'dimension': 2,
            'n_sites_expected': diagnostics.n_sites_expected,
            'n_cells_returned': diagnostics.n_cells_returned,
            'sum_cell_measure': diagnostics.sum_cell_area,
            'domain_measure': diagnostics.domain_area,
            'measure_ratio': diagnostics.area_ratio,
            'measure_gap': diagnostics.area_gap,
            'measure_overlap': diagnostics.area_overlap,
            'sum_cell_area': diagnostics.sum_cell_area,
            'domain_area': diagnostics.domain_area,
            'area_ratio': diagnostics.area_ratio,
            'area_gap': diagnostics.area_gap,
            'area_overlap': diagnostics.area_overlap,
            'missing_ids': list(diagnostics.missing_ids),
            'empty_ids': list(diagnostics.empty_ids),
            'boundary_shift_available': diagnostics.edge_shift_available,
            'edge_shift_available': diagnostics.edge_shift_available,
            'reciprocity_checked': diagnostics.reciprocity_checked,
            'n_boundaries_total': diagnostics.n_edges_total,
            'n_boundaries_orphan': diagnostics.n_edges_orphan,
            'n_boundaries_mismatched': diagnostics.n_edges_mismatched,
            'n_edges_total': diagnostics.n_edges_total,
            'n_edges_orphan': diagnostics.n_edges_orphan,
            'n_edges_mismatched': diagnostics.n_edges_mismatched,
            'ok_measure': diagnostics.ok_area,
            'ok_area': diagnostics.ok_area,
            'ok_reciprocity': diagnostics.ok_reciprocity,
            'ok': diagnostics.ok,
            'issues': issue_rows,
        }

    raise TypeError('unsupported tessellation diagnostics object')


def _conflict_record(
    conflict: HardConstraintConflict | None,
    *,
    model: dict,
    ids: np.ndarray | None,
) -> dict[str, object] | None:
    if conflict is None:
        return None
    return {
        'message': conflict.message,
        'component_nodes': _label_nodes(conflict.component_nodes, ids),
        'cycle_nodes': _label_nodes(conflict.cycle_nodes, ids),
        'constraint_indices': list(conflict.constraint_indices),
        'terms': [
            dict(term, row_id=model['row_ids'][term['constraint_index']],
                 space=model['feasible']['space'][term['constraint_index']])
            for term in conflict.to_records(ids=ids)
        ],
    }


def _objective_breakdown_record(
    breakdown: object | None,
) -> dict[str, object] | None:
    if breakdown is None:
        return None
    _check_fields(breakdown)
    return {
        'total': breakdown.total,
        'mismatch': breakdown.mismatch,
        'penalties_total': breakdown.penalties_total,
        'penalty_terms': [
            {'name': name, 'value': value}
            for name, value in breakdown.penalty_terms
        ],
        'regularization': breakdown.regularization,
        'hard_constraints_satisfied': breakdown.hard_constraints_satisfied,
        'hard_max_violation': breakdown.hard_max_violation,
        'hard_max_tolerance': breakdown.hard_max_tolerance,
        'hard_by_space': [asdict(group) for group in breakdown.hard_by_space],
        'hard_worst_row': (
            None if breakdown.hard_worst_row is None
            else asdict(breakdown.hard_worst_row)
        ),
    }


def _model_availability(report, missing):
    """Mark only computed range exits. Mixed maxima have no common unit."""
    for k, alpha in enumerate(report['model']['mismatch']['alpha']):
        if alpha is None:
            missing[f'/model/mismatch/alpha/{k}'] = _REASON
    objective = report.get('objective_breakdown')
    if objective is not None:
        def mark(mapping, path, *names):
            for name in names:
                if mapping[name] is not None and math.isinf(mapping[name]):
                    mapping[name] = None
                    missing[f'/objective_breakdown/{path}{name}'] = _REASON

        mark(objective, '', 'hard_max_violation', 'hard_max_tolerance')
        for k, group in enumerate(objective['hard_by_space']):
            mark(group, f'hard_by_space/{k}/', 'max_violation', 'max_tolerance')
        worst = objective['hard_worst_row']
        if worst is not None:
            mark(worst, 'hard_worst_row/', 'violation', 'tolerance')
    if missing:
        report['unavailable_diagnostics'] = missing


def _edge_diagnostics_record(diagnostics) -> dict[str, object]:
    record = {key: getattr(diagnostics, key) for key in _EDGE_SUMMARIES}
    masks = diagnostics.diagnostic_masks
    for name in _EDGE_COLUMNS:
        values = getattr(diagnostics, name)
        if values is None:
            record[name] = None
        else:
            column = values.tolist()
            for k in np.flatnonzero(~masks[name]):
                column[k] = None
            record[name] = column
    return record


def build_fit_report(
    result: SeparatorFitResult,
    constraints: SeparatorObservations,
    *,
    use_ids: bool = False,
) -> dict[str, object]:
    """Return a JSON-friendly report for a low-level fit result."""

    from .problem import _edge_diagnostics_for_result

    use_ids_value = require_bool(use_ids, name='use_ids')
    originating = _originating_observations(
        result,
        context='fit report result',
    )
    _require_observation_association(
        originating,
        constraints,
        context='fit report',
    )
    ids = originating.ids if use_ids_value else None
    _check_fields(result)
    state = result.state
    identification = result.identification
    termination = result.solver_termination
    records = result.to_records(constraints, use_ids=use_ids_value)
    edge = _edge_diagnostics_for_result(result, originating)
    owner = _model_record(result.model)
    report = {
        **_report_envelope(originating, use_ids_value),
        'kind': 'power_weight_fit',
        **owner,
        'summary': {
            'status': termination.status,
            'is_optimal': bool(result.is_optimal),
            'is_infeasible': bool(result.is_infeasible),
            'hard_feasible': termination.hard_feasible,
            'solver': termination.solver,
            'linear_backend': termination.linear_backend,
            'measurement': result.measurement,
            'n_constraints': int(originating.n_constraints),
            'n_points': int(originating.n_points),
            'converged': termination.converged,
            'status_detail': termination.status_detail,
            'n_iter': termination.n_iter,
            'rms_residual': (
                None if result.rms_residual is None else float(result.rms_residual)
            ),
            'max_residual': (
                None if result.max_residual is None else float(result.max_residual)
            ),
            'conflicting_constraint_indices': list(
                result.conflicting_constraint_indices
            ),
        },
        'constraints': list(originating.to_records(use_ids=use_ids_value)),
        'fit_records': list(records),
        'edge_diagnostics': _edge_diagnostics_record(edge),
        'objective_breakdown': _objective_breakdown_record(
            result.objective
        ),
        'weights': (
            None
            if state.mathematical_weights is None
            else state.mathematical_weights.tolist()
        ),
        'radii': (
            None if state.backend_radii is None else state.backend_radii.tolist()
        ),
        'weight_shift': (
            None
            if state.global_representation_shift is None
            else float(state.global_representation_shift)
        ),
        'used_shifts': [
            tuple(int(v) for v in shift_row) for shift_row in result.used_shifts
        ],
        'warnings': list(termination.warnings),
        'conflict': _conflict_record(
            termination.conflict, model=owner['model'], ids=ids,
        ),
        'connectivity': _connectivity_record(
            identification.connectivity,
            ids=ids,
        ),
    }
    missing = {
        f'/edge_diagnostics{path}': reason
        for path, reason in edge.unavailable_diagnostics.items()
    }
    for path, reason in result.unavailable_diagnostics.items():
        if path in ('/rms_residual', '/max_residual'):
            missing[f'/summary{path}'] = reason
    _model_availability(report, missing)
    return _checked_projection(report)


def build_realized_report(
    diagnostics: RealizedPairDiagnostics,
    constraints: SeparatorObservations,
    *,
    use_ids: bool = False,
) -> dict[str, object]:
    """Return a JSON-friendly report for realized-face matching."""

    use_ids_value = require_bool(use_ids, name='use_ids')
    originating = _originating_observations(
        diagnostics,
        context='realized report diagnostics',
    )
    _require_observation_association(
        originating,
        constraints,
        context='realized report',
    )
    ids = originating.ids if use_ids_value else None
    _check_fields(diagnostics, skip=('cells',))
    matching = diagnostics.requested_image_matching
    geometry = diagnostics.geometry
    report = {
        **_report_envelope(originating, use_ids_value),
        'kind': 'realized_pair_diagnostics',
        'summary': {
            'n_constraints': int(originating.n_constraints),
            'n_realized': int(np.count_nonzero(matching.any_realization)),
            'n_same_shift': int(np.count_nonzero(matching.same_requested_shift)),
            'n_other_shift': int(
                np.count_nonzero(matching.another_periodic_shift)
            ),
            'n_unrealized': int(len(matching.unrealized_observation_indices)),
            'n_unaccounted_pairs': int(
                len(geometry.realized_but_unaccounted_pairs)
            ),
        },
        'records': list(
            diagnostics.to_records(originating, use_ids=use_ids_value)
        ),
        'unrealized': [
            int(idx) for idx in matching.unrealized_observation_indices
        ],
        'unaccounted_pairs': list(diagnostics.unaccounted_records(ids=ids)),
        'warnings': list(geometry.warnings),
        'tessellation_diagnostics': _tessellation_record(
            geometry.tessellation_diagnostics
        ),
    }
    return _checked_projection(report)


def build_active_set_report(
    result: Any,
    *,
    use_ids: bool = False,
) -> dict[str, object]:
    """Return a JSON-friendly report for a self-consistent active-set result."""

    use_ids_value = require_bool(use_ids, name='use_ids')

    # Import lazily to avoid a module cycle during package initialization.
    from .active import (
        _accepted_state_from_result,
        SelfConsistentPowerFitResult,
    )

    if not isinstance(result, SelfConsistentPowerFitResult):
        raise TypeError(
            'build_active_set_report expects a SelfConsistentPowerFitResult'
        )

    state = _accepted_state_from_result(result)
    inner_fit = state.fit
    final_realization = state.realized
    outer_termination = result.outer_termination
    path = result.path
    originating = state.origin.candidate_observations
    fit_origin = _originating_observations(
        inner_fit,
        context='active report fit',
    )
    _require_observation_association(
        originating.subset(path.active_mask),
        fit_origin,
        context='active report fit',
    )
    if final_realization is not None:
        realized_origin = _originating_observations(
            final_realization,
            context='active report realization',
        )
        _require_observation_association(
            originating,
            realized_origin,
            context='active report realization',
        )

    history_rows: list[dict[str, object]] | None = None
    if path.history is not None:
        history_rows = []
        for row in path.history:
            history_rows.append(
                {
                    'iteration': int(row.iteration),
                    'n_active': int(row.n_active),
                    'n_realized': int(row.n_realized),
                    'n_added': int(row.n_added),
                    'n_removed': int(row.n_removed),
                    'rms_residual_all': row.rms_residual_all,
                    'max_residual_all': row.max_residual_all,
                    'weight_step_norm': float(row.weight_step_norm),
                    'n_active_fit': (
                        None
                        if row.n_active_fit is None
                        else int(row.n_active_fit)
                    ),
                    'fit_active_graph_n_components': (
                        None
                        if row.fit_active_graph_n_components is None
                        else int(row.fit_active_graph_n_components)
                    ),
                    'fit_active_effective_graph_n_components': (
                        None
                        if row.fit_active_effective_graph_n_components is None
                        else int(row.fit_active_effective_graph_n_components)
                    ),
                    'fit_active_offsets_identified_by_data': (
                        None
                        if row.fit_active_offsets_identified_by_data is None
                        else bool(row.fit_active_offsets_identified_by_data)
                    ),
                    'n_unaccounted_pairs': (
                        None
                        if row.n_unaccounted_pairs is None
                        else int(row.n_unaccounted_pairs)
                    ),
                }
            )

            if row.unavailable_diagnostics:
                history_rows[-1]['unavailable_diagnostics'] = dict(
                    row.unavailable_diagnostics,
                )

    diagnostic_rows = None
    if state.diagnostics is not None:
        ids = originating.ids if use_ids_value else None
        diagnostic_rows = list(state.diagnostics.to_records(ids=ids))
    marginal_rows = (
        None
        if diagnostic_rows is None
        else [
            diagnostic_rows[int(idx)]
            for idx in path.marginal_constraint_indices
        ]
    )
    available = result.final_state_available

    report = {
        **_report_envelope(originating, use_ids_value),
        'kind': 'self_consistent_power_fit',
        **_model_record(state.origin.candidate_model),
        'active_mask': path.active_mask.tolist(),
        'availability': {
            'weights': available,
            'realization': available,
            'records': available,
            'reason': result.final_state_unavailable_reason,
        },
        'summary': {
            'termination': outer_termination.status,
            'converged': outer_termination.converged,
            'n_outer_iter': outer_termination.n_outer_iter,
            'cycle_length': outer_termination.cycle_length,
            'n_constraints': int(result.constraints.n_constraints),
            'n_active_final': int(np.count_nonzero(path.active_mask)),
            'n_realized_final': (
                None
                if final_realization is None
                else int(
                    np.count_nonzero(
                        final_realization.requested_image_matching.any_realization
                    )
                )
            ),
            'rms_residual_all': (
                None
                if state.rms_residual_all is None
                else float(state.rms_residual_all)
            ),
            'max_residual_all': (
                None
                if state.max_residual_all is None
                else float(state.max_residual_all)
            ),
            'marginal_constraint_indices': [
                int(idx) for idx in path.marginal_constraint_indices
            ],
        },
        'constraints': list(
            result.constraints.to_records(use_ids=use_ids_value)
        ),
        'fit': build_fit_report(
            inner_fit,
            result.constraints.subset(path.active_mask),
            use_ids=use_ids_value,
        ),
        'realized': (
            None
            if final_realization is None
            else build_realized_report(
                final_realization,
                originating,
                use_ids=use_ids_value,
            )
        ),
        'diagnostics': diagnostic_rows,
        'marginal_records': marginal_rows,
        'history': history_rows,
        'path_summary': _path_summary_record(path.summary),
        'tessellation_diagnostics': _tessellation_record(
            result.tessellation_diagnostics
        ),
        'warnings': list(outer_termination.warnings),
        'connectivity': _connectivity_record(
            result.connectivity,
            ids=(result.constraints.ids if use_ids_value else None),
        ),
    }
    _model_availability(report, {
        f'/summary{path}': reason
        for path, reason in result.unavailable_diagnostics.items()
    })
    return _checked_projection(report)


def _jsonable_report_value(value: Any, path: str = 'report') -> Any:
    """Convert nested payloads to finite JSON-native values or fail closed."""

    if isinstance(value, dict):
        return {
            str(key): _jsonable_report_value(item, f'{path}.{key}')
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _jsonable_report_value(item, f'{path}[{i}]')
            for i, item in enumerate(value)
        ]
    if isinstance(value, np.ndarray):
        # MaskedArray.tolist() turns a missing entry into an ordinary None.
        array = unmasked_view(value, name=path)
        return _jsonable_report_value(array.tolist(), path)
    if isinstance(value, np.generic):
        item = value.item()
        if isinstance(item, np.generic):
            raise TypeError('separator reports require JSON-native scalars')
        return _jsonable_report_value(item, path)
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not np.isfinite(value):
            raise ValueError(
                'separator reports cannot contain NaN or infinite values'
            )
        return value
    raise TypeError(
        'separator reports require JSON-native values; received '
        f'{type(value).__name__}'
    )


def _checked_projection(value):
    native = _jsonable_report_value(value)
    _validate_projection(native)
    return native


def dumps_report_json(
    report: dict[str, object],
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> str:
    """Serialize a separator-fit report into a JSON string."""

    indent_value = require_index(
        indent,
        name='indent',
        maximum=sys.maxsize,
    )
    sort_keys_value = require_bool(sort_keys, name='sort_keys')
    return json.dumps(
        _checked_projection(report),
        indent=indent_value,
        sort_keys=sort_keys_value,
        allow_nan=False,
    )


def write_report_json(
    report: dict[str, object],
    path: str | Path,
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> None:
    """Write a separator-fit report to a JSON file."""

    indent_value = require_index(
        indent,
        name='indent',
        maximum=sys.maxsize,
    )
    sort_keys_value = require_bool(sort_keys, name='sort_keys')
    output_path = Path(path)
    text = dumps_report_json(
        report,
        indent=indent_value,
        sort_keys=sort_keys_value,
    )
    if indent_value > 0 and not text.endswith('\n'):
        text += '\n'
    output_path.write_text(text, encoding='utf-8')


__all__ = [
    'build_fit_report',
    'build_realized_report',
    'build_active_set_report',
    'dumps_report_json',
    'write_report_json',
]
