"""Closed-form model quantities and the building blocks of the splitting scheme."""

import math

import numpy as np
import pytest

from src import model, scheme
from src.solver import parabolic_peak

MARKET = model.benchmark_market()


def test_benchmark_merton_shares_and_ratios():
    shares = [model.merton_share(risk, MARKET) for risk in (0.5, 1.0, 3.0)]
    np.testing.assert_allclose(shares, [4.0, 2.0, 2.0 / 3.0])
    for risk, share in zip((0.5, 1.0, 3.0), shares):
        assert model.merton_ratio(risk, MARKET) == pytest.approx((1.0 - share) / share)


def test_cutoffs_of_section_8():
    assert model.last_buy_cutoff(1.07, MARKET) == pytest.approx(0.84573, abs=1e-5)
    assert model.critical_spread(1.5, MARKET) == pytest.approx(math.exp(0.12))
    assert model.separation_threshold(1.0, 1.5, MARKET) == pytest.approx(math.exp(0.06))


def test_risky_share_and_compactification_handle_infinite_boundary():
    boundary = np.array([-0.5, 0.0, 1.0, np.inf])
    np.testing.assert_allclose(model.risky_share(boundary), [2.0, 1.0, 0.5, 0.0])
    np.testing.assert_allclose(model.compactified_boundary(boundary), [-1.0, 0.0, 0.5, 1.0])


@pytest.mark.parametrize("gamma", [0.5, 0.0, -2.0])
def test_bank_only_value_starts_at_zero(gamma):
    assert model.bank_only_value(0.0, gamma, MARKET) == pytest.approx(0.0, abs=1e-9)


def test_bank_only_value_is_continuous_at_logarithmic_utility():
    near = model.bank_only_value(1.5, 1e-5, MARKET)
    assert model.bank_only_value(1.5, 0.0, MARKET) == pytest.approx(near, abs=1e-4)


def test_implicit_matrix_is_an_m_matrix():
    xi = np.linspace(-4.8, 4.8, 101)
    diffusion, drift = scheme.linear_coefficients(xi, -2.0, MARKET)
    sub, main, sup = scheme.implicit_tridiagonal(diffusion, drift, xi[1] - xi[0], 0.01)
    assert np.all(main > 0.0)
    assert np.all(sub <= 0.0) and np.all(sup <= 0.0)
    row_sums = main.copy()
    row_sums[1:] += sub
    row_sums[:-1] += sup
    assert np.all(row_sums >= -1e-12)


def test_linear_solver_matches_dense_solve():
    xi = np.linspace(-2.0, 2.0, 21)
    diffusion, drift = scheme.linear_coefficients(xi, 0.5, MARKET)
    sub, main, sup = scheme.implicit_tridiagonal(diffusion, drift, 0.2, 0.05)
    dense = np.diag(main) + np.diag(sub, -1) + np.diag(sup, 1)
    rhs = np.sin(xi)
    np.testing.assert_allclose(
        scheme.linear_solver(sub, main, sup)(rhs), np.linalg.solve(dense, rhs), atol=1e-12
    )


@pytest.mark.parametrize("theta", [1.01, 1.07, 1.45])
def test_intervention_enforces_both_gradient_bounds(theta):
    xi = np.linspace(-4.8, 4.8, 201)
    values = np.random.default_rng(1).normal(scale=0.05, size=xi.size)
    potential = scheme.spread_potential(xi, theta)
    result, sells, buys = scheme.intervention(values, potential)
    assert np.all(np.diff(result) <= 1e-12)
    assert np.all(np.diff(result + potential) >= -1e-12)
    assert np.all(result >= values - 1e-12)
    assert not np.any(sells & buys)


def test_intervention_is_idempotent():
    xi = np.linspace(-3.0, 3.0, 121)
    potential = scheme.spread_potential(xi, 1.05)
    values = np.exp(-((xi - 0.5) ** 2))
    once = scheme.intervention(values, potential)[0]
    twice = scheme.intervention(once, potential)[0]
    np.testing.assert_allclose(twice, once, atol=1e-13)


def test_parabolic_peak_is_exact_for_a_parabola():
    xi = np.linspace(-1.0, 1.0, 21)
    values = -((xi - 0.137) ** 2)
    assert parabolic_peak(xi, values, int(np.argmax(values))) == pytest.approx(0.137)


def test_nonpositive_marginal_value_is_reported():
    xi = np.linspace(-1.0, 1.0, 11)
    with pytest.raises(FloatingPointError):
        scheme.explicit_hamiltonian(-2.0 * xi, np.expm1(-xi) ** 2, 0.2, 0.5, -1.0, MARKET)
