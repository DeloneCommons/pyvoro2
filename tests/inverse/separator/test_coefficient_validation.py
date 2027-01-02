"""Zero disables a separator contribution. Conversion must preserve that choice."""

from dataclasses import asdict, replace
from fractions import Fraction
import json

import numpy as np
import pytest

from pyvoro2.inverse import separator as sep
from pyvoro2.planar import Box


POINTS = [(0., 0.), (1., 0.)]
ROW = [(0, 1, .25)]
BOX = Box(((-1., 2.), (-1., 1.)))
TINY = Fraction(1, 2**1100)
HALF = Fraction(1, 2**1075)
ABOVE_HALF = Fraction(3, 2**1076)
MINIMUM = float.fromhex('0x1p-1074')


def _observations(confidence=None):
    return sep.resolve_separator_observations(POINTS, ROW * 2, confidence=confidence)


def _reconstruct(confidence):
    fields = asdict(_observations())
    fields['confidence'] = confidence
    return sep.SeparatorObservations(**fields).confidence


STRENGTHS = [
    ('L2Regularization.strength', lambda x: sep.L2Regularization(x).strength),
    ('SoftIntervalPenalty.strength',
     lambda x: sep.SoftIntervalPenalty(0., 1., x).strength),
    ('ExponentialBoundaryPenalty.strength',
     lambda x: sep.ExponentialBoundaryPenalty(strength=x).strength),
    ('ReciprocalBoundaryPenalty.strength',
     lambda x: sep.ReciprocalBoundaryPenalty(strength=x).strength),
]
VECTORS = STRENGTHS + [
    ('confidence', lambda x: _observations(x).confidence),
    ('SeparatorObservations.confidence', _reconstruct),
    ('SeparatorObservations.confidence', lambda x: replace(
        _observations(), confidence=x,
    ).confidence),
]
CASES = pytest.mark.parametrize('value, expected', [
    (TINY, None), (-TINY, None), (HALF, None), (-HALF, None),
    (ABOVE_HALF, MINIMUM), (-ABOVE_HALF, None),
    (0., 0.), (-0., -0.), (MINIMUM, MINIMUM), (-MINIMUM, None),
    (Fraction(1, 3), 1/3), (2., 2.),
])


@CASES
@pytest.mark.parametrize('field, store', STRENGTHS)
def test_scalar_strength(field, store, value, expected):
    if expected is None:
        with pytest.raises(ValueError, match=field):
            store(value)
    else:
        assert store(value) == expected


@CASES
@pytest.mark.parametrize('field, store', VECTORS)
def test_vector_coefficient(field, store, value, expected):
    for source in ([0., value], np.array([0., value], dtype=object)):
        if expected is None:
            with pytest.raises(ValueError, match=field):
                store(source)
        else:
            assert store(source).tolist() == [0., expected]


@pytest.mark.skipif(np.finfo(np.longdouble).minexp >= -1074,
                    reason='longdouble needs a wider exponent range')
def test_wide_real_before_narrowing():
    tiny = np.longdouble(MINIMUM) / 4
    assert tiny != 0 and float(tiny) == 0.
    for value in (tiny, -tiny):
        for field, store in STRENGTHS:
            with pytest.raises(ValueError, match=field):
                store(value)
        for field, store in VECTORS:
            with pytest.raises(ValueError, match=field):
                store(np.array([1., value], dtype=np.longdouble))


@pytest.mark.parametrize('field, store', VECTORS)
def test_vector_uses_one_checked_input(field, store):
    class Provider(list):
        def __array__(self, dtype=None, copy=None):
            assert self, 'array requested twice'
            return np.array([1., self.pop()], dtype=object)

    with pytest.raises(ValueError, match=field):
        store(Provider([TINY]))
    assert store(Provider([ABOVE_HALF])).tolist() == [1., MINIMUM]
    for bad in ([1., False], [[1., 0.]], np.ma.array([1., 0.], mask=[False, True])):
        with pytest.raises(ValueError, match=field):
            store(bad)
    # A zero already supplied as binary64 has no recoverable history.
    assert store(np.array([float(TINY), MINIMUM])).tolist() == [0., MINIMUM]


def _anchor(value):
    model = sep.FitModel(regularization=sep.L2Regularization(value, [1., 1.]))
    return sep.fit_weights_from_separators(POINTS, [(0, 1, .5)], model=model)


def _edge(value):
    return sep.fit_weights_from_separators(
        POINTS, ROW, confidence=[value], connectivity_check='diagnose',
    )


def _active(value):
    return sep.solve_self_consistent_power_weights(
        POINTS, ROW, domain=BOX, confidence=[value], active0=[False],
        options=sep.ActiveSetOptions(max_iter=1, add_after=2),
        connectivity_check='diagnose', unaccounted_pair_check='none',
    )


@pytest.mark.parametrize('fit, field', [
    (_anchor, 'L2Regularization.strength'),
    (_edge, 'confidence'),
    (_active, 'confidence'),
])
def test_nonzero_cannot_disappear_before_fitting_or_selection(fit, field):
    with pytest.raises(ValueError, match=field):
        fit(TINY)


@pytest.mark.parametrize('value, weights, prediction, edges', [
    (0., [0., 0.], .5, 0), (MINIMUM, [1., 1.], .25, 1),
])
def test_anchor_and_only_informative_edge(value, weights, prediction, edges):
    left, right = _anchor(value), _edge(value)
    assert left.status == right.status == 'optimal'
    assert left.weights.tolist() == weights
    assert right.predicted.tolist() == [prediction]
    obs = sep.resolve_separator_observations(POINTS, ROW, confidence=[value])
    assert right.observation_view(obs).confidence.tolist() == [value]
    assert right.connectivity.effective_graph.n_edges == edges


def test_minimum_confidence_survives_empty_selection(tmp_path):
    result = _active(MINIMUM)
    assert result.active_mask.tolist() == [False]
    report = result.to_report()
    assert report['schema']['version'] == 5
    assert report['model']['confidence'] == [MINIMUM]
    assert report['fit']['model']['confidence'] == []
    path = tmp_path / 'active.json'
    sep.write_report_json(report, path, sort_keys=True)
    assert json.loads(path.read_text(encoding='utf-8')) == report
    assert json.loads(sep.dumps_report_json(report, sort_keys=True)) == report


@pytest.mark.parametrize('penalty', [
    sep.SoftIntervalPenalty(0., 1., [0., 0.]),
    sep.ExponentialBoundaryPenalty(strength=[0., 0.]),
    sep.ReciprocalBoundaryPenalty(strength=[0., 0.]),
])
def test_bind_rechecks_recovered_strength_even_on_a_zero_confidence_row(penalty):
    obs = _observations([1., 0.])
    model = sep.FitModel(penalties=[penalty]).bind(obs)
    object.__setattr__(model.penalties[0], 'strength', np.array([0., TINY], object))
    with pytest.raises(ValueError, match=type(penalty).__name__ + '.strength'):
        model.bind(obs)


@pytest.mark.parametrize('cls', [
    sep.ExponentialBoundaryPenalty, sep.ReciprocalBoundaryPenalty,
])
def test_minimum_boundary_strength_still_couples_without_confidence(cls):
    obs = _observations([0., 0.])
    term = cls(strength=[-0., ABOVE_HALF])
    assert np.signbit(term.strength[0]) and term.strength[1] == MINIMUM
    model = sep.FitModel(penalties=[term]).bind(obs)
    built = sep.build_power_fit_problem(obs, model=model)
    assert built.offset_identifying_constraint_mask.tolist() == [False, True]
    with pytest.raises(ValueError, match='penalties'):
        _ = built.quadratic_operator
    with pytest.raises(ValueError, match="solver='admm'"):
        sep.fit_weights_from_separators(POINTS, obs, model=model)


def test_ordinary_parameters_and_redundant_confidence_keep_their_policy():
    assert sep.SoftIntervalPenalty(-TINY, 1., 0.).lower == 0.
    assert sep.SoftIntervalPenalty([TINY], 1., 0.).lower.tolist() == [0.]
    assert sep.ExponentialBoundaryPenalty(margin=TINY).margin == 0.
    for cls in (sep.ExponentialBoundaryPenalty, sep.ReciprocalBoundaryPenalty):
        assert cls(lower=[-TINY, TINY]).lower.tolist() == [0., 0.]
    assert sep.L2Regularization(0., [TINY, 0.]).reference.tolist() == [0., 0.]
    obs = sep.resolve_separator_observations(POINTS, ROW)
    fit = sep.fit_weights_from_separators(POINTS, obs, confidence=[TINY])
    assert fit.observation_view(obs).confidence.tolist() == [1.]
