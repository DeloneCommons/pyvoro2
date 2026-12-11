from __future__ import annotations

import copy
import math
import sys
import warnings
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import pyvoro2
import pyvoro2.api as api3d
import pyvoro2.planar as planar
import pyvoro2.planar.api as api2d
from pyvoro2._internal.boundary_attribution import project_contacts


@dataclass(frozen=True)
class DimensionCase:
    api: ModuleType
    domain: object
    periodic_domain: object
    points: np.ndarray
    measure: str
    boundary: str
    shift_dim: int
    compute_geometry: dict[str, bool]
    mark_option: str


def _case(dim: int) -> DimensionCase:
    if dim == 3:
        return DimensionCase(
            api=pyvoro2,
            domain=pyvoro2.Box(((0, 1), (0, 1), (0, 1))),
            periodic_domain=pyvoro2.OrthorhombicCell(
                ((0, 1), (0, 1), (0, 1)),
                periodic=(True, True, True),
            ),
            points=np.array(
                [[0.2, 0.2, 0.2], [0.7, 0.25, 0.3], [0.4, 0.75, 0.8]],
            ),
            measure='volume',
            boundary='faces',
            shift_dim=3,
            compute_geometry={
                'return_vertices': True,
                'return_faces': True,
                'contacts': 'reciprocal', 'boundary_measures': True,
            },
            mark_option='mark_faces',
        )
    return DimensionCase(
        api=planar,
        domain=planar.Box(((0, 1), (0, 1))),
        periodic_domain=planar.RectangularCell(
            ((0, 1), (0, 1)),
            periodic=(True, True),
        ),
        points=np.array([[0.2, 0.2], [0.8, 0.25], [0.4, 0.8]]),
        measure='area',
        boundary='edges',
        shift_dim=2,
        compute_geometry={
            'return_vertices': True,
            'return_edges': True,
            'contacts': 'reciprocal', 'boundary_measures': True,
        },
        mark_option='mark_edges',
    )


def _closed_cell(case: DimensionCase) -> dict[str, Any]:
    return {'id': 0, case.measure: 1.0, 'empty': False}


def _measure_codes(diag: object) -> list[str]:
    measure_codes = {
        'MISSING_CELL_MEASURE',
        'INVALID_CELL_MEASURE',
        'NONFINITE_CELL_MEASURE',
        'NEGATIVE_CELL_MEASURE',
        'EMPTY_CELL_NONZERO_MEASURE',
    }
    return [
        issue.code
        for issue in diag.issues
        if issue.code in measure_codes
    ]


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize(
    ('mode', 'code', 'severity', 'ok', 'hidden'),
    [
        ('standard', 'MISSING_IDS', 'error', False, False),
        ('power', 'HIDDEN_IDS', 'info', True, True),
        (None, 'MISSING_IDS', 'warning', True, False),
    ],
)
def test_expected_id_policy_matrix(
    dim: int,
    mode: str | None,
    code: str,
    severity: str,
    ok: bool,
    hidden: bool,
) -> None:
    case = _case(dim)
    cells = [_closed_cell(case)]

    diag = case.api.analyze_tessellation(
        cells,
        case.domain,
        expected_ids=[0, 1],
        mode=mode,
        check_reciprocity=False)

    issue = next(issue for issue in diag.issues if issue.code == code)
    assert issue.severity == severity
    assert diag.missing_ids == (1,)
    assert diag.empty_ids == ((1,) if hidden else ())
    assert diag.ok is ok
    basic = case.api.validate_tessellation(
        cells,
        case.domain,
        expected_ids=[0, 1],
        mode=mode,
        level='basic',
    )
    assert basic == diag
    if ok:
        strict = case.api.validate_tessellation(
            cells,
            case.domain,
            expected_ids=[0, 1],
            mode=mode,
            level='strict',
        )
        assert strict.ok is True
    else:
        with pytest.raises(case.api.TessellationError) as exc_info:
            case.api.validate_tessellation(
                cells,
                case.domain,
                expected_ids=[0, 1],
                mode=mode,
                level='strict',
            )
        assert exc_info.value.diagnostics.ok is False
        assert code in str(exc_info.value)


_MISSING = object()


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize(
    ('value', 'expected_code'),
    [
        (_MISSING, 'MISSING_CELL_MEASURE'),
        ('oops', 'INVALID_CELL_MEASURE'),
        (None, 'INVALID_CELL_MEASURE'),
        (True, 'INVALID_CELL_MEASURE'),
        (np.bool_(False), 'INVALID_CELL_MEASURE'),
        (1 + 2j, 'INVALID_CELL_MEASURE'),
        (np.array([1.0, 2.0]), 'INVALID_CELL_MEASURE'),
        (np.nan, 'NONFINITE_CELL_MEASURE'),
        (np.inf, 'NONFINITE_CELL_MEASURE'),
        (-np.inf, 'NONFINITE_CELL_MEASURE'),
        (-1.0, 'NEGATIVE_CELL_MEASURE'),
    ],
)
def test_nonempty_measure_category_matrix(
    dim: int,
    value: object,
    expected_code: str,
) -> None:
    case = _case(dim)
    cell = _closed_cell(case)
    if value is _MISSING:
        del cell[case.measure]
    else:
        cell[case.measure] = value

    diag = case.api.analyze_tessellation([cell], case.domain, check_reciprocity=False)

    assert _measure_codes(diag) == [expected_code]
    issue = next(issue for issue in diag.issues if issue.code == expected_code)
    assert issue.severity == 'error'
    assert not any(issue.code in ('GAP', 'OVERLAP') for issue in diag.issues)
    assert getattr(diag, f'ok_{case.measure}') is False
    assert diag.ok is False


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize(
    ('value', 'expected_codes'),
    [
        (_MISSING, []),
        (0.0, []),
        (0, []),
        (0.25, ['EMPTY_CELL_NONZERO_MEASURE']),
        (-0.25, ['NEGATIVE_CELL_MEASURE', 'EMPTY_CELL_NONZERO_MEASURE']),
        ('oops', ['INVALID_CELL_MEASURE']),
        (None, ['INVALID_CELL_MEASURE']),
        (np.nan, ['NONFINITE_CELL_MEASURE']),
        (np.inf, ['NONFINITE_CELL_MEASURE']),
        (-np.inf, ['NONFINITE_CELL_MEASURE']),
    ],
)
def test_empty_measure_category_matrix(
    dim: int,
    value: object,
    expected_codes: list[str],
) -> None:
    case = _case(dim)
    empty = {'id': 1, 'empty': True}
    if value is not _MISSING:
        empty[case.measure] = value
    cells = [_closed_cell(case), empty]

    diag = case.api.analyze_tessellation(cells, case.domain, check_reciprocity=False)

    assert _measure_codes(diag) == expected_codes
    assert all(
        issue.severity == 'error'
        for issue in diag.issues
        if issue.code in expected_codes
    )
    assert diag.ok is (not expected_codes)


@pytest.mark.parametrize('dim', [2, 3])
def test_valid_nonempty_zero_is_measure_valid_but_not_closed(dim: int) -> None:
    case = _case(dim)
    cell = _closed_cell(case)
    cell[case.measure] = np.float64(0.0)

    diag = case.api.analyze_tessellation([cell], case.domain, check_reciprocity=False)

    assert _measure_codes(diag) == []
    assert [(issue.code, issue.severity) for issue in diag.issues] == [
        ('GAP', 'error')
    ]
    assert diag.ok is False


@pytest.mark.parametrize('dim', [2, 3])
def test_stable_measure_sum_uses_test_local_fsum_oracle(dim: int) -> None:
    case = _case(dim)
    tiny = math.ldexp(1.0, -54)
    values = [1.0, tiny, tiny, tiny, tiny]
    expected = math.fsum(values)
    if dim == 3:
        domain = pyvoro2.Box(((0, expected), (0, 1), (0, 1)))
        tolerance = {'volume_tol_rel': 0.0, 'volume_tol_abs': 0.0}
    else:
        domain = planar.Box(((0, expected), (0, 1)))
        tolerance = {'area_tol_rel': 0.0, 'area_tol_abs': 0.0}
    cells = [
        {'id': index, case.measure: value, 'empty': False}
        for index, value in enumerate(values)
    ]

    diag = case.api.analyze_tessellation(
        cells, domain, **tolerance, check_reciprocity=False)

    assert getattr(diag, f'sum_cell_{case.measure}') == expected
    assert diag.ok is True


@pytest.mark.parametrize('dim', [2, 3])
def test_finite_measure_sum_range_overflow_is_closure_overlap(dim: int) -> None:
    case = _case(dim)
    values = [1e308, 1e308]
    assert all(math.isfinite(value) for value in values)
    cells = [
        {'id': index, case.measure: value, 'empty': False}
        for index, value in enumerate(values)
    ]

    diag = case.api.analyze_tessellation(cells, case.domain, check_reciprocity=False)

    assert _measure_codes(diag) == []
    total = getattr(diag, f'sum_cell_{case.measure}')
    assert math.isinf(total) and total > 0.0
    overlap = next(issue for issue in diag.issues if issue.code == 'OVERLAP')
    assert overlap.severity == 'error'
    assert getattr(diag, f'ok_{case.measure}') is False
    assert diag.ok is False

    with pytest.raises(case.api.TessellationError) as exc_info:
        case.api.validate_tessellation(
            cells,
            case.domain,
            level='strict',
        )
    strict_diag = exc_info.value.diagnostics
    strict_overlap = next(
        issue for issue in strict_diag.issues if issue.code == 'OVERLAP'
    )
    assert strict_overlap.severity == 'error'
    assert _measure_codes(strict_diag) == []
    assert math.isinf(getattr(strict_diag, f'sum_cell_{case.measure}'))
    assert strict_diag.ok is False


@pytest.mark.parametrize('dim', [2, 3])
def test_aggregate_overflow_precedes_infinite_derived_tolerance(dim: int) -> None:
    case = _case(dim)
    values = [1e308, 1e308]
    assert all(math.isfinite(value) for value in values)
    if dim == 3:
        domain = pyvoro2.Box(((0, 2), (0, 1), (0, 1)))
        tolerance = {'volume_tol_rel': sys.float_info.max}
    else:
        domain = planar.Box(((0, 2), (0, 1)))
        tolerance = {'area_tol_rel': sys.float_info.max}
    cells = [
        {'id': index, case.measure: value, 'empty': False}
        for index, value in enumerate(values)
    ]

    diag = case.api.analyze_tessellation(
        cells, domain, **tolerance, check_reciprocity=False)

    total = getattr(diag, f'sum_cell_{case.measure}')
    overlap_value = getattr(diag, f'{case.measure}_overlap')
    assert math.isinf(total) and total > 0.0
    assert math.isinf(overlap_value) and overlap_value > 0.0
    assert _measure_codes(diag) == []
    overlap = next(issue for issue in diag.issues if issue.code == 'OVERLAP')
    assert overlap.severity == 'error'
    assert getattr(diag, f'ok_{case.measure}') is False
    assert diag.ok is False

    with pytest.raises(case.api.TessellationError) as exc_info:
        case.api.validate_tessellation(
            cells,
            domain,
            level='strict',
            **tolerance,
        )
    strict_diag = exc_info.value.diagnostics
    strict_overlap = next(
        issue for issue in strict_diag.issues if issue.code == 'OVERLAP'
    )
    assert strict_overlap.severity == 'error'
    assert _measure_codes(strict_diag) == []
    assert strict_diag.ok is False


@pytest.mark.parametrize('dim', [2, 3])
def test_valid_measure_closure_within_tolerance_is_ok(dim: int) -> None:
    case = _case(dim)
    cell = _closed_cell(case)
    cell[case.measure] = 1.0 - 5e-9

    diag = case.api.analyze_tessellation([cell], case.domain, check_reciprocity=False)

    assert not any(issue.code in ('GAP', 'OVERLAP') for issue in diag.issues)
    assert getattr(diag, f'ok_{case.measure}') is True
    assert diag.ok is True


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize(('measure', 'code'), [(0.5, 'GAP'), (1.5, 'OVERLAP')])
def test_valid_closure_failures_are_errors(
    dim: int,
    measure: float,
    code: str,
) -> None:
    case = _case(dim)
    cell = _closed_cell(case)
    cell[case.measure] = measure

    diag = case.api.analyze_tessellation([cell], case.domain, check_reciprocity=False)

    assert (code, 'error') in [
        (issue.code, issue.severity) for issue in diag.issues
    ]
    assert diag.ok is False


def _periodic_result(case):
    return case.api.compute(case.points, domain=case.periodic_domain,
                            **case.compute_geometry)


def _periodic_cells(case):
    return _periodic_result(case).cells


@pytest.mark.parametrize('dim', [2, 3])
def test_required_and_optional_unavailable_identity_policy(dim):
    from dataclasses import replace
    case = _case(dim)
    result = _periodic_result(case)
    table = result.require_contacts()
    row = table.rows[0]
    partial = replace(table, rows=(replace(
        row, adjacent_cell=None, anchor_shift=None, effective_shift=None,
        reciprocal=None, issues=('local_incomplete',)),) + table.rows[1:])
    project_contacts(result.cells, partial)
    for value, code in ((result.cells, 'CONTACTS_UNAVAILABLE'),
                        (replace(result, contacts=partial),
                         'CONTACT_IDENTITY_UNAVAILABLE')):
        required = case.api.analyze_tessellation(value, case.periodic_domain)
        optional = case.api.validate_tessellation(
            value, case.periodic_domain, require_reciprocity=False)
        assert next(i for i in required.issues if i.code == code).severity == 'error'
        assert next(i for i in optional.issues if i.code == code).severity == 'info'
        assert not required.ok and not required.ok_reciprocity
        assert optional.ok and not optional.ok_reciprocity


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('reason,code', [
    ('missing_counterpart', 'MISSING_RECIPROCAL'),
    ('incompatible_counterpart', 'RECIPROCAL_MISMATCH'),
])
def test_required_and_optional_observed_reciprocity_policy(dim, reason, code):
    from dataclasses import replace
    case = _case(dim)
    result = _periodic_result(case)
    table = result.require_contacts()
    row = replace(table.rows[0], reciprocal=None, slot_map=None, issues=(reason,))
    result = replace(result, contacts=replace(table, rows=(row,) + table.rows[1:]))
    project_contacts(result.cells, result.contacts)
    required = case.api.analyze_tessellation(result, case.periodic_domain)
    optional = case.api.validate_tessellation(
        result, case.periodic_domain, require_reciprocity=False)
    assert next(i for i in required.issues if i.code == code).severity == 'error'
    assert next(i for i in optional.issues if i.code == code).severity == 'warning'
    assert not required.ok and optional.ok


@pytest.mark.parametrize('dim', [2, 3])
def test_repeated_marked_analysis_clears_owned_annotations(dim):
    from dataclasses import replace
    case = _case(dim)
    result = _periodic_result(case)
    table = result.require_contacts()
    row = replace(table.rows[0], reciprocal=None, slot_map=None,
                  issues=('missing_counterpart',))
    broken = replace(result, contacts=replace(table, rows=(row,) + table.rows[1:]))
    project_contacts(broken.cells, broken.contacts)
    first = case.api.analyze_tessellation(broken, case.periodic_domain)
    boundary = result.cells[0][case.boundary][0]
    assert boundary['orphan'] and boundary['reciprocal_missing']
    assert not first.ok_reciprocity
    for cell in result.cells:
        for b in cell[case.boundary]:
            b['reciprocal_mismatch'] = True
    project_contacts(result.cells, result.contacts)
    second = case.api.analyze_tessellation(result, case.periodic_domain)
    assert second.ok_reciprocity
    assert not any(b[field] for c in result.cells for b in c[case.boundary]
                   for field in ('orphan', 'reciprocal_missing', 'reciprocal_mismatch'))


@pytest.mark.parametrize('dim', [2, 3])
def test_raw_projection_edits_and_disabled_marking_preserve_authority(dim):
    case = _case(dim)
    result = _periodic_result(case)
    boundary = result.cells[0][case.boundary][0]
    boundary['adjacent_shift'] = (99,)*dim
    boundary.update(orphan=True, reciprocal_missing=True, reciprocal_mismatch=True)
    diag = case.api.analyze_tessellation(
        result, case.periodic_domain, **{case.mark_option: False})
    assert diag.ok and diag.ok_reciprocity
    assert boundary['orphan'] and boundary['reciprocal_missing']
    assert boundary['reciprocal_mismatch']


def test_planar_warning_only_normalized_topology_is_nonfatal() -> None:
    case = _case(2)
    topology = planar.normalize_topology(
        _periodic_result(case),
        domain=case.periodic_domain,
    )
    bad_polygon = copy.deepcopy(topology)
    bad_polygon.cells[0]['edges'].pop()
    bad_polygon.cells[0]['edge_global_id'].pop()

    polygon_diag = planar.validate_normalized_topology(
        bad_polygon,
        case.periodic_domain,
        level='strict',
        check_vertex_edge_shift=False,
        check_edge_vertex_sets=False,
        check_incidence=False,
    )

    polygon_issue = next(
        issue for issue in polygon_diag.issues if issue.code == 'BAD_POLYGON_COUNT'
    )
    assert polygon_issue.severity == 'warning'
    assert polygon_diag.ok_polygon is False
    assert polygon_diag.ok is True

    # Separate but coherent representations need not meet shared incidence.
    from test_normalization_validation_policy import witness
    _, domain, _, low_incidence = witness(2, 2e-16)
    incidence_diag = planar.validate_normalized_topology(
        low_incidence,
        domain,
        level='strict',
        check_vertex_edge_shift=False,
        check_edge_vertex_sets=False,
        check_incidence=True,
        check_polygon=False,
    )
    incidence_issue = next(
        issue
        for issue in incidence_diag.issues
        if issue.code == 'LOW_VERTEX_INCIDENCE'
    )
    assert incidence_issue.severity == 'warning'
    assert incidence_diag.ok_incidence is False
    assert incidence_diag.ok is True


def test_planar_normalized_error_findings_remain_fatal() -> None:
    case = _case(2)
    topology = planar.normalize_topology(
        _periodic_result(case),
        domain=case.periodic_domain,
    )

    shift_mismatch = copy.deepcopy(topology)
    shift_location = next(
        (cell_index, vertex_index)
        for cell_index, cell in enumerate(shift_mismatch.cells)
        for vertex_index, shift in enumerate(cell['vertex_shift'])
        if tuple(shift) != (0, 0)
    )
    cell_index, vertex_index = shift_location
    shift_mismatch.cells[cell_index]['vertex_shift'][vertex_index] = (0, 0)
    shift_diag = planar.validate_normalized_topology(
        shift_mismatch,
        case.periodic_domain,
        level='basic',
    )
    shift_issue = next(
        issue
        for issue in shift_diag.issues
        if issue.code == 'INVALID_NORMALIZED_REPRESENTATION'
    )
    assert shift_issue.severity == 'error'
    assert shift_diag.ok is False
    with pytest.raises(planar.NormalizationError):
        planar.validate_normalized_topology(
            shift_mismatch,
            case.periodic_domain,
            level='strict',
        )

    set_mismatch = copy.deepcopy(topology)
    original_gid = int(set_mismatch.cells[0]['vertex_global_id'][0])
    replacement_gid = (original_gid + 1) % len(set_mismatch.global_vertices)
    set_mismatch.cells[0]['vertex_global_id'][0] = replacement_gid
    set_diag = planar.validate_normalized_topology(
        set_mismatch,
        case.periodic_domain,
        level='basic',
        check_vertex_edge_shift=False,
    )
    set_issue = next(
        issue
        for issue in set_diag.issues
        if issue.code == 'INVALID_NORMALIZED_REPRESENTATION'
    )
    assert set_issue.severity == 'error'
    assert set_diag.ok is False


def _spatial_periodic_topology() -> tuple[object, object]:
    domain = pyvoro2.OrthorhombicCell(
        ((0, 9), (0, 9), (0, 9)),
        periodic=(True, True, True),
    )
    points = np.random.default_rng(2408).uniform(0.0, 9.0, size=(30, 3))
    topology = pyvoro2.normalize_topology(
        (pyvoro2.compute(points, domain=domain, return_vertices=True,
         return_faces=True, contacts='reciprocal', boundary_measures=True)),
        domain=domain,
    )
    return domain, topology


def test_spatial_warning_only_euler_mismatch_remains_nonfatal() -> None:
    domain, topology = _spatial_periodic_topology()
    topology.cells[0]['faces'].pop()
    topology.cells[0]['face_global_id'].pop()

    diag = pyvoro2.validate_normalized_topology(
        topology,
        domain,
        level='strict',
        check_vertex_face_shift=False,
        check_face_vertex_sets=False,
        check_incidence=False,
    )

    issue = next(
        issue
        for issue in diag.issues
        if issue.code == 'EULER_CHARACTERISTIC_MISMATCH'
    )
    assert issue.severity == 'warning'
    assert diag.ok_euler is False
    assert diag.ok is True


def test_spatial_normalized_error_finding_remains_fatal() -> None:
    domain, topology = _spatial_periodic_topology()
    shift_location = next(
        (cell_index, vertex_index)
        for cell_index, cell in enumerate(topology.cells)
        for vertex_index, shift in enumerate(cell['vertex_shift'])
        if tuple(shift) != (0, 0, 0)
    )
    cell_index, vertex_index = shift_location
    topology.cells[cell_index]['vertex_shift'][vertex_index] = (0, 0, 0)

    diag = pyvoro2.validate_normalized_topology(
        topology,
        domain,
        level='basic',
        check_face_vertex_sets=False,
        check_incidence=False,
        check_euler=False,
    )

    issue = next(
        issue
        for issue in diag.issues
        if issue.code == 'INVALID_NORMALIZED_REPRESENTATION'
    )
    assert issue.severity == 'error'
    assert diag.ok is False
    with pytest.raises(pyvoro2.NormalizationError):
        pyvoro2.validate_normalized_topology(
            topology,
            domain,
            level='strict',
            check_face_vertex_sets=False,
            check_incidence=False,
            check_euler=False,
        )


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('invalid', [-1.0, np.nan, np.inf, -np.inf])
def test_all_diagnostic_tolerances_reject_negative_or_nonfinite(
    dim: int,
    invalid: float,
) -> None:
    case = _case(dim)
    if dim == 3:
        options = (
            'volume_tol_rel',
            'volume_tol_abs',
        )
    else:
        options = (
            'area_tol_rel',
            'area_tol_abs',
        )
    for option in options:
        with pytest.raises(ValueError, match=option):
            case.api.analyze_tessellation(
                [_closed_cell(case)],
                case.domain,
                **{option: invalid},
            )


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('invalid', [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_normalization_tolerance_remains_positive_and_finite(
    dim: int,
    invalid: float,
) -> None:
    case = _case(dim)
    with pytest.raises(ValueError, match='tol'):
        case.api.normalize_vertices([], domain=case.domain, tol=invalid)


def _diagnostics_with_error_and_passing_subchecks(dim: int) -> object:
    if dim == 3:
        issue = pyvoro2.TessellationIssue('SENTINEL_ERROR', 'error', 'sentinel')
        return pyvoro2.TessellationDiagnostics(
            1.0, 1.0, 1.0, 0.0, 0.0, 2, 2, (), (), False, False,
            0, 0, 0, (issue,), True, True, False,
        )
    issue = planar.TessellationIssue('SENTINEL_ERROR', 'error', 'sentinel')
    return planar.TessellationDiagnostics(
        1.0, 1.0, 1.0, 0.0, 0.0, 2, 2, (), (), False, False,
        0, 0, 0, (issue,), True, True, False,
    )


@pytest.mark.parametrize('dim', [2, 3])
def test_compute_warn_and_raise_consume_final_diag_ok(
    dim: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(dim)
    diagnostic = _diagnostics_with_error_and_passing_subchecks(dim)
    module = api3d if dim == 3 else api2d
    monkeypatch.setattr(module, '_analyze_tessellation', lambda *a, **k: diagnostic)

    with warnings.catch_warnings(record=True) as diagnosed_warnings:
        diagnosed = case.api.compute(
            case.points[:2],
            domain=case.domain,
            tessellation_check='diagnose',
        )
    assert diagnosed_warnings == []
    assert diagnosed.tessellation_diagnostics is diagnostic

    with pytest.warns(UserWarning, match='tessellation_check failed') as records:
        case.api.compute(
            case.points[:2],
            domain=case.domain,
            tessellation_check='warn',
        )
    assert len(records) == 1

    with pytest.raises(case.api.TessellationError) as exc_info:
        case.api.compute(
            case.points[:2],
            domain=case.domain,
            tessellation_check='raise',
        )
    assert exc_info.value.diagnostics is diagnostic
