"""Public integration without dependence on raw geometry or legacy controls."""
from copy import deepcopy
import pickle

import pytest

from test_native_evidence import setup_case


@pytest.mark.parametrize('dim', [2, 3])
def test_contacts_are_optional_and_independent_of_raw_geometry(dim):
    api, domain, _ = setup_case(dim, 'rectangle', (True,) * dim)
    points = [[.5] * dim]
    plain = api.compute(points, domain=domain)
    assert plain.contacts is None and not plain.has_contacts
    with pytest.raises(ValueError, match='contacts'):
        plain.require_contacts()
    result = api.compute(points, domain=domain, contacts='reciprocal',
                         boundary_measures=True,
                         return_vertices=False,
                         **{'return_edges' if dim == 2 else 'return_faces': False})
    table = result.require_contacts()
    table.require_complete(reference='effective', reciprocal=True)
    assert result.has_contacts and result.has_periodic_shifts
    assert not result.has_boundaries
    result.cells.clear()
    points[0][0] = 100
    for copy in (deepcopy(result), pickle.loads(pickle.dumps(result))):
        assert copy.require_contacts().keys(
            reference='anchor') == table.keys(
            reference='anchor')


@pytest.mark.parametrize('dim', [2, 3])
def test_explicit_contacts_need_structured_output_and_validate_tolerance(dim):
    api, domain, _ = setup_case(dim, 'box', (False,) * dim)
    for value in (float('nan'), float('inf'), -1, True, '1'):
        with pytest.raises((ValueError, TypeError)):
            api.compute([[.5] * dim], domain=domain, contact_tol=value)
    with pytest.raises(ValueError, match='structured|result'):
        api.compute([[.5] * dim], domain=domain, contacts='reciprocal',
                    boundary_measures=True, output='cells')
    for name in ('return', 'validate', 'repair'):
        with pytest.raises(TypeError):
            api.compute(
                [[0.5] * dim],
                domain=domain,
                **{name + ('_edge_shifts' if dim == 2 else '_face_shifts'): True},
            )


def test_planar_ghost_shift_options_are_removed():
    api, domain, _ = setup_case(2, 'rectangle', (True, True))
    with pytest.raises(TypeError):
        api.ghost_cells([[.25, .25]], [[.75, .75]], domain=domain,
                        return_edge_shifts=True)


@pytest.mark.parametrize('dim', [2, 3])
def test_raw_occurrence_joins_authoritative_rows(dim):
    api, domain, _ = setup_case(dim, 'box', (False,) * dim)
    result = api.compute([[.25] * dim, [.75] * dim],
                         domain=domain, contacts='reciprocal', boundary_measures=True)
    table = result.require_contacts()
    key = 'edges' if dim == 2 else 'faces'
    for cell in result.cells:
        for ordinal, boundary in enumerate(cell[key]):
            row = table[(cell['id'], ordinal)]
            assert table[boundary['occurrence']] is row
            assert boundary['native_label'] == row.native_label
            assert 'attribution' not in boundary and 'adjacent_shift' not in boundary
    result.cells[0][key][0]['adjacent_shift'] = (99,) * dim
    assert all(r.anchor_shift is None or r.anchor_shift == (0,) * dim for r in table)


def test_result_rejects_contacts_from_different_power_operands():
    from dataclasses import replace
    from pyvoro2.planar import compute, Box
    points = [[.25, .5], [.75, .5]]
    domain = Box(((0., 1.),) * 2)
    first = compute(points, domain=domain, mode='power', weights=[0., .1],
                    contacts='reciprocal', boundary_measures=True)
    second = compute(points, domain=domain, mode='power', weights=[0., .2])
    with pytest.raises(ValueError, match='contacts do not belong'):
        replace(second, contacts=first.contacts)
