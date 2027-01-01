"""A masked entry is missing even when its backing value would be admissible."""

from dataclasses import replace

import numpy as np
import pytest

from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import problem
from pyvoro2.planar import Box


POINTS = [(0., 0.), (1., 0.), (2., 0.)]
BOX = Box(((-1., 3.), (-1., 1.)))
ROWS = [(0, 1, .5), (1, 2, .5), (0, 2, .5)]
TARGETS = [(0, 1, .25), (0, 1, .75)]


def _duplicates():
    return sep.resolve_separator_observations(
        POINTS[:2], [ROWS[0]] * 2, confidence=[0., 0.],
    )


@pytest.mark.parametrize('hidden', [False, True])
def test_masked_mismatch_cannot_change_predictions(hidden):
    values = [1., float(hidden)]
    missing = np.ma.array(values, mask=[False, True])
    assert missing.tolist() == [1., None]
    with pytest.raises(ValueError, match='confidence.*masked'):
        sep.fit_weights_from_separators(POINTS[:2], TARGETS, confidence=missing)

    for confidence in (values, np.ma.array(values), np.ma.array(values, mask=False)):
        fit = sep.fit_weights_from_separators(
            POINTS[:2], TARGETS, confidence=confidence,
        )
        assert fit.is_optimal
        expected = [.5, .5] if hidden else [.25, .25]
        np.testing.assert_array_equal(fit.predicted, expected)


@pytest.mark.parametrize('resolved', [False, True])
@pytest.mark.parametrize('hidden', [False, True])
def test_masked_initial_selection_cannot_choose_feasibility(resolved, hidden):
    rows = (sep.resolve_separator_observations(POINTS, ROWS, domain=BOX)
            if resolved else ROWS)

    def solve(initial):
        return sep.solve_self_consistent_power_weights(
            POINTS, rows, domain=BOX, model=sep.FitModel(feasible=sep.FixedValue(.75)),
            active0=initial, fit_solver='admm',
        )

    values = [True, True, hidden]
    missing = np.ma.array(values, mask=[False, False, True])
    assert missing.tolist() == [True, True, None]
    with pytest.raises(ValueError, match='active0.*masked'):
        solve(missing)
    for initial in (values, np.ma.array(values), np.ma.array(values, mask=False)):
        result = solve(initial)
        expected = (('infeasible_active_set', 'infeasible_hard_constraints')
                    if hidden else ('self_consistent', 'optimal'))
        assert (result.termination, result.fit.status) == expected


@pytest.mark.parametrize('hidden', [False, True])
def test_masked_applicability_cannot_change_a_hard_only_conflict(hidden):
    obs = _duplicates()

    def bind(mask):
        return sep.FitModel(
            feasible=sep.FixedValue([.25, .75], applicable=mask),
        ).bind(obs)

    values = [True, hidden]
    with pytest.raises(ValueError, match='applicable.*masked'):
        bind(np.ma.array(values, mask=[False, True]))
    for mask in (values, np.ma.array(values, mask=False)):
        bound = bind(mask)
        _, hard = problem._prepare_rows(bound)
        passed, conflict, _ = problem._hard_precheck(hard)
        assert passed is not hidden
        assert (conflict is not None) is hidden
        fit = sep.fit_weights_from_separators(
            POINTS[:2], obs, model=bound, solver='admm',
        )
        assert fit.is_infeasible is hidden
        assert fit.to_report(obs)['model']['feasible']['applicable'] == values


@pytest.mark.parametrize('where', ['resolver', 'constructor', 'fixed', 'active'])
def test_confidence_is_checked_at_raw_and_resolved_boundaries(where):
    obs = sep.resolve_separator_observations(POINTS[:2], TARGETS, domain=BOX)
    missing = np.ma.array([1., 0.], mask=[False, True])
    with pytest.raises(ValueError, match='confidence.*masked'):
        if where == 'resolver':
            sep.resolve_separator_observations(POINTS[:2], TARGETS, confidence=missing)
        elif where == 'constructor':
            replace(obs, confidence=missing)
        elif where == 'fixed':
            sep.fit_weights_from_separators(POINTS[:2], obs, confidence=missing)
        else:
            sep.solve_self_consistent_power_weights(
                POINTS[:2], obs, domain=BOX, confidence=missing,
            )


@pytest.mark.parametrize('select_model', [False, True])
@pytest.mark.parametrize('mask', [
    np.ma.array([True, False], mask=[False, True]),
    np.ma.array([False, True], mask=[False, True]),
    np.ma.array([(True, False)] * 2, dtype=[('a', '?'), ('b', '?')], mask=True),
    [True, np.ma.masked],
    [True, np.ma.array(False, mask=True)],
    np.array([True, np.ma.masked], dtype=object),
])
def test_missing_selection_never_discards_a_row(select_model, mask):
    obs = _duplicates()
    bound = sep.FitModel(feasible=sep.FixedValue([.25, .75])).bind(obs)
    select = bound._select if select_model else obs.subset
    with pytest.raises(ValueError, match='mask.*masked'):
        select(mask)


@pytest.mark.parametrize('field, make', [
    ('Interval.lower', lambda x: sep.Interval(x, .25, applicable=False)),
    ('Interval.upper', lambda x: sep.Interval(.25, x, applicable=False)),
    ('FixedValue.value', lambda x: sep.FixedValue(x, applicable=False)),
    ('SoftIntervalPenalty.lower', lambda x: sep.SoftIntervalPenalty(x, 1., 0.)),
    ('SoftIntervalPenalty.upper', lambda x: sep.SoftIntervalPenalty(0., x, 0.)),
    ('SoftIntervalPenalty.strength', lambda x: sep.SoftIntervalPenalty(0., 1., x)),
    ('L2Regularization.strength', lambda x: sep.L2Regularization(x)),
    ('L2Regularization.reference', lambda x: sep.L2Regularization(0., x)),
])
@pytest.mark.parametrize('hidden', [.25, np.nan])
def test_missing_numeric_inputs_even_on_disabled_rows(field, make, hidden):
    with pytest.raises(ValueError, match=field + '.*masked'):
        make(np.ma.array([.25, hidden], mask=[False, True]))


@pytest.mark.parametrize('term', [sep.Interval(.25, .25), sep.FixedValue(.25)])
def test_missing_unit_is_not_inheritance(term):
    obs = _duplicates()
    model = sep.FitModel(feasible=replace(term, space=None)).bind(obs)
    assert model.feasible.space == obs.measurement
    with pytest.raises(ValueError, match='space.*masked'):
        replace(term, space=np.ma.array(['f', 'p'], mask=[False, True]),
                applicable=[True, False])
    with pytest.raises(ValueError, match='space'):
        replace(term, space=['f', None])
    with pytest.raises(ValueError, match='applicable.*masked'):
        replace(term, applicable=np.ma.masked)


@pytest.mark.parametrize('empty', [False, True])
@pytest.mark.parametrize('mask', [np.ma.nomask, False])
def test_complete_masked_arrays_preserve_types_rows_and_site_reference(empty, mask):
    def array(values, dtype=float):
        return np.ma.array([] if empty else values, dtype=dtype, mask=mask)

    obs = sep.resolve_separator_observations(
        POINTS[:2], [] if empty else TARGETS, allow_empty=True,
        confidence=array([1., 0.]),
    )
    obs = replace(obs, confidence=array([1., 0.]))
    fixed = array([.25, .75])
    model = sep.FitModel(
        feasible=sep.Interval(fixed, fixed, applicable=array([False, True], bool),
                              space=array(['f', 'p'], 'U1')),
        penalties=[sep.SoftIntervalPenalty(array([0., .1]), array([.9, 1.]),
                                           array([0., 2.]))],
        regularization=sep.L2Regularization(0., np.ma.array([4., 7.], mask=mask)),
    ).bind(obs)
    keep = array([False, True], bool)
    selected, local = model._select(keep)
    assert selected.to_records() == obs.subset(keep).to_records()
    assert selected.confidence.tolist() == ([] if empty else [0.])
    assert local.feasible.lower.tolist() == ([] if empty else [.75])
    assert local.feasible.space.tolist() == ([] if empty else ['position'])
    assert local.penalties[0].strength.tolist() == ([] if empty else [2.])
    assert local.regularization.reference.tolist() == [4., 7.]
    with pytest.raises(ValueError, match='applicable'):
        sep.FixedValue(.25, applicable=np.ma.array([], dtype=int, mask=mask))
