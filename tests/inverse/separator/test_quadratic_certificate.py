"""Independent checks of the continuous gap on the returned binary64 vector."""

from fractions import Fraction
import math

import numpy as np
import pytest

from pyvoro2.inverse import separator as sep
from pyvoro2.inverse.separator import _quadratic as quad


ETA = 2.0**-1074


@pytest.fixture(params=['dense', 'sparse'])
def backend(request):
    if request.param == 'sparse':
        pytest.importorskip('scipy.sparse.linalg')
    return request.param


def _q(value):
    return Fraction(float(value))


def _assert_refusal(fit, solver, backend):
    assert (fit.solver, fit.linear_backend) == (solver, backend)
    assert fit.status == 'numerical_failure'
    assert not fit.converged
    assert fit.weights is fit.radii is fit.objective_breakdown is None
    if solver == 'admm':
        assert fit.n_iter > 0


@pytest.mark.parametrize('solver', ['direct', 'admm'])
@pytest.mark.parametrize('measurement', ['fraction', 'position'])
@pytest.mark.parametrize('extreme', [True, False])
@pytest.mark.parametrize('reduced', [False, True])
def test_component_gap_after_alignment(backend, solver, measurement, extreme, reduced):
    d = 2.0**-508 if extreme and measurement == 'position' else 1.0
    c = 8 * ETA if extreme and measurement == 'fraction' else 1.0
    if measurement == 'fraction':
        b1, b2, x = 0.5, 0.5, 0.375
        y = (4 if reduced else 5) * 2.0**-24
        a1, a2 = 8 / _q(d)**2, 1 / (2 * _q(d)**2)
    else:
        b1, b2, x = d / 8, d / 2, 9 * d * 2.0**-32
        y = (12 if reduced else 15) * d * 2.0**-53
        a1, a2 = 2 / _q(d), 1 / (2 * _q(d))
    mean = 2.0**35 * d * d
    fit = sep.fit_weights_from_separators(
        [(0, 0), (d / 4, 0), (d, 0), (2 * d, 0)],
        [(0, 1, b1 + x), (0, 1, b1 - x), (0, 2, b2 + y)],
        measurement=measurement, confidence=[c] * 3, solver=solver,
        model=sep.FitModel(regularization=sep.L2Regularization(0., [mean] * 3 + [0.])),
        linear_backend=backend, connectivity_check='none',
    )
    if not reduced and fit.status != 'optimal':
        _assert_refusal(fit, solver, backend)
        return
    assert fit.converged and fit.status == 'optimal'
    assert (fit.solver, fit.linear_backend) == (solver, backend)
    w0, w1, w2, isolated = map(_q, fit.weights)
    assert isolated == 0
    # The repeated edge has irreducible energy c*x^2. The two contrasts
    # are independent, and all the geometry in this example is dyadic.
    minimum = _q(c) * _q(x)**2
    gap = _q(c) * ((a1 * (w0 - w1))**2 + (a2 * (w0 - w2) - _q(y))**2 / 2)
    assert 0 <= gap * 2**42 <= minimum + gap


@pytest.mark.parametrize('solver', ['direct', 'admm'])
@pytest.mark.parametrize('distance', [1., 3.])
def test_representability_of_zero_depends_on_stored_alpha(backend, solver, distance):
    fit = sep.fit_weights_from_separators(
        [(0, 0), (distance, 0)], [(0, 1, 0.625)],
        solver=solver, linear_backend=backend,
    )
    a = _q(0.5 / distance**2)
    z = _q(0.125) / a
    if distance == 3:
        # A difference of binary64 numbers cannot have an odd denominator.
        assert z.denominator > 1 and z.denominator % 2 == 1
        _assert_refusal(fit, solver, backend)
    else:
        assert fit.converged and _q(fit.weights[0]) - _q(fit.weights[1]) == z


@pytest.mark.parametrize('solver', ['direct', 'admm'])
@pytest.mark.parametrize('lam', [8 * ETA, 2.0**-46, 2.0**-40])
def test_weak_l2_including_positive_energy_reported_as_zero(backend, solver, lam):
    ref = 0.0 if lam == 8 * ETA else 2.0**35
    fit = sep.fit_weights_from_separators(
        [(0, 0), (1, 0)], [(0, 1, 0.625)], solver=solver, linear_backend=backend,
        model=sep.FitModel(regularization=sep.L2Regularization(lam, [ref, ref])),
    )
    if fit.status != 'optimal':
        assert lam == 2.0**-40
        _assert_refusal(fit, solver, backend)
        return

    def energy(left, right):
        e = (left - right) / 2 - _q(0.125)
        penalty = _q(lam) * ((left - _q(ref))**2 + (right - _q(ref))**2)
        return (e**2 + penalty) / 2

    # Minimize analytically in the mean and half-difference.
    offset = _q(0.125) / (1 + 2 * _q(lam))
    minimum = energy(_q(ref) + offset, _q(ref) - offset)
    value = energy(*map(_q, fit.weights))
    assert 0 < minimum <= value
    assert (value - minimum) * 2**42 <= value
    if lam == 8 * ETA:
        assert fit.objective_breakdown.total == 0


@pytest.mark.parametrize('n', [16, 17])
@pytest.mark.parametrize('m', [256, 257])
@pytest.mark.parametrize('distance', [1., 3.])
def test_zero_on_either_side_of_tiny_helper_limits(n, m, distance):
    rows = [(0, 1, 0.625)] * (m - n + 2)
    rows.extend((i, i + 1, 0.5) for i in range(1, n - 1))
    fit = sep.fit_weights_from_separators(
        [(i * distance, 0) for i in range(n)], rows,
    )
    if distance == 3:
        _assert_refusal(fit, 'direct', 'dense')
    else:
        assert fit.converged
        weights = list(map(_q, fit.weights))
        assert all(1 + weights[i] - weights[j] == 2 * _q(t) for i, j, t in rows)


def test_mandatory_alignment_after_exact_replacement_is_rechecked(monkeypatch):
    from pyvoro2.inverse.separator import solver

    # Force recovery of a completed ADMM iterate. The real tiny solve gives
    # (2**53, 1, -2**53), a perfect fit. Its floating mean is zero, so the
    # mandatory shift by 1/3 changes only the middle coordinate.
    monkeypatch.setattr(
        solver, '_solve_component_admm', lambda *args, **kw: (np.zeros(3), 11, True),
    )
    attempts = []
    certify = solver.certify_quadratic_component_candidate

    def trace(*args, **kwargs):
        attempts.append((kwargs['allow_recovery'], args[-1].copy()))
        return certify(*args, **kwargs)

    monkeypatch.setattr(solver, 'certify_quadratic_component_candidate', trace)
    fit = sep.fit_weights_from_separators(
        [(0, 0), (1, 0), (2, 0), (3, 0)], [(0, 1, 2.0**52), (2, 1, -2.0**52)],
        solver='admm', connectivity_check='none',
        model=sep.FitModel(regularization=sep.L2Regularization(0., [1., 0., 0., 0.])),
    )
    assert [attempt[0] for attempt in attempts] == [True, False]
    np.testing.assert_array_equal(attempts[1][1], [2.0**53, 4 / 3, -2.0**53])
    _assert_refusal(fit, 'admm', 'dense')
    assert fit.n_iter == 11


def test_upward_step_on_old_quotient_is_still_too_small():
    g = float.fromhex('0x1.8e0da9498a107p+0')
    s = float.fromhex('0x1.a014656bec20cp-1')
    old = math.nextafter(0.5 * g * g / s / s, math.inf)
    gap = _q(g)**2 / (2 * _q(s)**2)
    assert _q(old) < gap
    assert not quad._gap_certified(g, _q(s)**2, _q(2.0**-43), 0, _q(old) * 2**43)


@pytest.mark.parametrize('exponent', [-1100, 0, 1100])
def test_exact_allowance_includes_equality_but_never_rounds_up(exponent):
    limit = _q(2.0**-43)
    equality = Fraction(2)**(42 + 2 * exponent)
    smaller = equality * (1 - _q(2.0**-55))
    larger = equality * (1 + _q(2.0**-54))
    if not exponent:
        assert float(smaller) == float(equality) == float(larger)
    for lower in (smaller, equality, larger):
        assert quad._gap_certified(
            1., Fraction(1), limit, exponent, lower,
        ) is (lower >= equality)
    assert not quad._gap_certified(0., Fraction(1), limit, exponent, Fraction(0))


def _parallel(target, strength=None, reference=(0., 0.), lam=0.):
    m = len(target)
    return quad._prepare_quadratic(
        np.zeros(m, dtype=int), np.ones(m, dtype=int), np.ones(m),
        np.zeros(m), np.asarray(target), np.ones(m) if strength is None else strength,
        np.asarray(reference), lam,
    )


@pytest.mark.parametrize('use_l2', [False, True])
def test_normal_energy_with_subnormal_contributions(monkeypatch, use_l2):
    if use_l2:
        p = _parallel([1.], [2.0**-1021], [0.375, -0.375] * 2, 8 * ETA)
    else:
        p = _parallel([1.] + [0.375, -0.375] * 2, [2.0**-1021] + [8 * ETA] * 4)
    w = np.zeros(p.n_sites)
    exact = (2**52 + Fraction(9, 4)) * _q(ETA)
    if not use_l2:
        reported = _q(quad._quadratic_objective(p, w))
        assert reported == (2**52 + 4) * _q(ETA)
        assert _q(math.nextafter(float(reported), 0.)) > exact
    monkeypatch.setattr(quad, '_ENERGY_BLOCK_SIZE', 2)
    with np.errstate(all='raise'):
        blocks = list(quad._energy_lower_blocks(p, w))
    assert len(blocks) == 3
    assert exact * (1 - _q(2.0**-46)) < sum(blocks) <= exact


def test_source_singular_bound_uses_exact_l2_and_accounts_for_tree_rounding():
    p = _parallel([1.0], lam=0.5)
    scale = Fraction(2)**(2 * (p.variable_exponent - p.design_exponent))
    stored = p.smallest_singular_lower_bound()
    assert _q(stored)**2 > scale / 2
    assert quad._source_singular_square(p, stored) == scale / 2

    # The gauge-fixed tree is diagonal with a subnormal bottleneck.
    p = quad._prepare_quadratic(
        np.array([0, 0]), np.array([1, 2]), np.array([1., 129 * ETA]),
        np.zeros(2), np.ones(2), np.array([1., 0.5]), np.zeros(3), 0.,
    )
    scale = Fraction(2)**(2 * (p.variable_exponent - p.design_exponent))
    exact = _q(p.alpha[1])**2 * scale / 2
    lower = quad._source_singular_square(p, p.smallest_singular_lower_bound())
    assert 0 < lower <= exact


def _energy_and_gradient_square(p, w):
    """Expand every source term independently of the scaled solver."""
    gradient = [Fraction(0)] * p.n_sites
    value = Fraction(0)
    for i, j, a, b, t, c in zip(p.I, p.J, p.alpha, p.beta, p.target, p.strength):
        e = _q(b) - _q(t) + _q(a) * (_q(w[i]) - _q(w[j]))
        value += _q(c) * e**2 / 2
        gradient[i] += _q(c) * _q(a) * e
        gradient[j] -= _q(c) * _q(a) * e
    for i, ref in enumerate(p.reference):
        displacement = _q(w[i]) - _q(ref)
        value += _q(p.lambda_regularize) * displacement**2 / 2
        gradient[i] += _q(p.lambda_regularize) * displacement
    if not p.lambda_regularize:
        gradient[p.anchor] = Fraction(0)
    power = p.variable_exponent - 2 * p.design_exponent
    return value, sum(x**2 for x in gradient) * Fraction(2)**(2 * power)


@pytest.mark.parametrize('lam', [0., 0.3])
def test_estimates_enclose_exact_source_with_cancellation_and_range(lam):
    rng = np.random.default_rng(208)
    for exponent in (-510, 0, 480):
        scale = 2.0**exponent
        for sign in (-1, 1):
            p = quad._prepare_quadratic(
                np.array([0, 0, 1, 0]), np.array([1, 2, 2, 1]),
                rng.uniform(0.25, 2, 4) / scale, rng.normal(size=4),
                rng.normal(size=4), np.array([0.3, 2.0**-500, 4., 7.]),
                rng.normal(size=3) * scale, lam,
            )
            w = (sign * 2.0**44 + rng.normal(size=3)) * scale
            energy, square = _energy_and_gradient_square(p, w)
            with np.errstate(all='raise'):
                lower = sum(quad._energy_lower_blocks(p, w))
                ordinary = quad._floating_gradient_norm_upper(p, w)
                extended = quad._extended_gradient_norm_upper(p, w)
                exact = quad._exact_gradient_norm_upper(p, w)
            assert 0 < lower <= energy
            for bound in (ordinary, extended, exact):
                if bound is not None and math.isfinite(bound):
                    assert square <= _q(bound)**2
            assert _q(math.nextafter(exact, 0.))**2 < square <= _q(exact)**2


@pytest.mark.parametrize('tier', [0, 1, 2])
def test_all_estimates_use_same_comparison_and_stop_early(monkeypatch, tier):
    p = _parallel([1., -1.] * 200)
    w = np.zeros(2)
    levels = (
        '_floating_gradient_norm_upper',
        '_extended_gradient_norm_upper',
        '_exact_gradient_norm_upper',
    )
    estimate = getattr(quad, levels[tier])(p, w)
    if tier == 1 and estimate is None:
        pytest.skip('no supported wider arithmetic')
    assert estimate is not None

    def unexpected(*args):
        pytest.fail('refined a sufficient certificate')

    for name in levels[:tier]:
        monkeypatch.setattr(quad, name, lambda *_: None)
    monkeypatch.setattr(quad, levels[tier], lambda *_: estimate)
    for name in levels[tier + 1:]:
        monkeypatch.setattr(quad, name, unexpected)
    monkeypatch.setattr(quad, '_exact_source_energy', unexpected)
    monkeypatch.setattr(quad, '_ENERGY_BLOCK_SIZE', 2)
    blocks = quad._energy_lower_blocks

    def first_only(*args):
        yield next(blocks(*args))
        unexpected()

    monkeypatch.setattr(quad, '_energy_lower_blocks', first_only)
    np.testing.assert_array_equal(quad._certify(p, quad._CertificationFactor(p), w), w)


def test_tight_cancellation_uses_bounded_exact_energy_once(monkeypatch):
    p = _parallel([1 + 2.0**-52, 1 - 2.0**-52] * 129)
    w = np.array([1., 0.])
    energy, square = _energy_and_gradient_square(p, w)
    assert energy > 0 and square == 0
    assert not list(quad._energy_lower_blocks(p, w))
    calls = []
    exact = quad._exact_source_energy

    def count(*args):
        calls.append(exact(*args))
        return calls[-1]

    monkeypatch.setattr(quad, '_exact_source_energy', count)
    monkeypatch.setattr(np, 'longdouble', np.float64)
    assert quad._extended_gradient_norm_upper(p, w) is None
    factor = quad._CertificationFactor(p)
    np.testing.assert_array_equal(quad._certify(p, factor, w), w)
    assert calls == [energy]
    monkeypatch.setattr(quad, '_EXACT_GRADIENT_MAX_ROWS', 257)
    with pytest.raises(quad.QuadraticNumericalError, match='forward objective-gap'):
        quad._certify(p, factor, w)
    assert calls == [energy]


def test_unrepresentable_difference_does_not_authorize_an_estimate():
    p = _parallel([1., -1.], [ETA, ETA])
    w = np.array([1.5e308, -1.5e308])
    energy, square = _energy_and_gradient_square(p, w)
    assert 0 < energy <= _q(np.finfo(float).max)
    with np.errstate(all='raise'):
        assert not list(quad._energy_lower_blocks(p, w))
        assert quad._floating_gradient_norm_upper(p, w) is None
        assert _q(quad._exact_gradient_norm_upper(p, w))**2 == square
        with pytest.raises(quad.QuadraticNumericalError, match='binary64 output'):
            quad._certify(p, quad._CertificationFactor(p), w, allow_recovery=False)


def test_finite_rounded_diagnostic_never_relaxes_the_bound(monkeypatch):
    p = _parallel([1., -1.] * 129)
    factor = quad._CertificationFactor(p)
    w = np.array([1., 0.])
    # F = 258, F* = 129. Even an arbitrarily large reported value cannot
    # compensate for a real gap on any estimate path.
    monkeypatch.setattr(quad, '_quadratic_objective', lambda *_: 1.0e100)
    with pytest.raises(quad.QuadraticNumericalError, match='forward objective-gap'):
        quad._certify(p, factor, w)
