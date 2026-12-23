"""Closed-form quantities of the finite-horizon CRRA problem with proportional costs."""

import math
from typing import NamedTuple

import numpy as np

from src import config


class Market(NamedTuple):
    """Market and preference-independent parameters (annual units)."""

    alpha: float
    rate: float
    sigma: float
    beta: float
    horizon: float


class ScreenDraw(NamedTuple):
    """One parameter draw of the randomized screen (Section 9.4)."""

    index: int
    risk_aversion: float
    theta_high: float
    market: Market


def benchmark_market() -> Market:
    """Benchmark calibration of Section 9."""
    return Market(config.ALPHA, config.RATE, config.SIGMA, config.BETA, config.HORIZON)


def excess_return(market: Market) -> float:
    """m = alpha - r."""
    return market.alpha - market.rate


def annuity_weight(tau: float, beta: float) -> float:
    """G(tau) = int_0^tau exp(-beta u) du + exp(-beta tau)."""
    if abs(beta) < 1.0e-14:
        return 1.0 + tau
    return -math.expm1(-beta * tau) / beta + math.exp(-beta * tau)


def merton_share(risk_aversion: float, market: Market) -> float:
    """Frictionless risky share pi_M = (alpha - r) / (R sigma^2)."""
    return excess_return(market) / (risk_aversion * market.sigma**2)


def merton_ratio(risk_aversion: float, market: Market) -> float:
    """Frictionless cash-to-stock ratio x_M = -1 + R sigma^2 / (alpha - r)."""
    return -1.0 + risk_aversion * market.sigma**2 / excess_return(market)


def last_buy_cutoff(theta: float, market: Market) -> float:
    """tau_0(theta) = log(theta) / (alpha - r); no purchases for tau <= tau_0."""
    return math.log(theta) / excess_return(market)


def critical_spread(tau: float, market: Market) -> float:
    """theta_c = exp(m tau), the last-buy spread ratio at time to maturity tau."""
    return math.exp(excess_return(market) * tau)


def separation_threshold(risk_aversion: float, tau: float, market: Market) -> float:
    """exp(d tau) with d = m - R sigma^2 (Theorem 8.3 sell plateau for d > 0)."""
    d = excess_return(market) - risk_aversion * market.sigma**2
    return math.exp(d * tau)


def risky_share(boundary: np.ndarray) -> np.ndarray:
    """1/(1+x) for an adjusted cash-to-stock boundary; x = +inf gives a zero share."""
    boundary = np.asarray(boundary, dtype=float)
    return np.where(np.isposinf(boundary), 0.0, 1.0 / (1.0 + boundary))


def compactified_boundary(boundary: np.ndarray) -> np.ndarray:
    """zeta = x/(1+x), with x = +inf mapped to 1 (Section 9.2)."""
    boundary = np.asarray(boundary, dtype=float)
    finite = np.where(np.isposinf(boundary), 0.0, boundary)
    return np.where(np.isposinf(boundary), 1.0, finite / (1.0 + finite))


def bank_only_value(tau: float, gamma: float, market: Market) -> float:
    """Recentered reduced value J of a bank-only investor as z grows without bound.

    With consumption from cash x, Phi = x^gamma h^(1-gamma) / gamma, where
    h = exp(kappa tau) + (exp(kappa tau) - 1)/kappa and kappa = (gamma r - beta)/(1-gamma),
    so J = ((1-gamma) log h - log G) / gamma. The logarithmic case is the gamma -> 0 limit.
    """
    log_weight = math.log(annuity_weight(tau, market.beta))

    def scaled_value(power: float) -> float:
        kappa = (power * market.rate - market.beta) / (1.0 - power)
        if abs(kappa) < 1.0e-12:
            annuity = 1.0 + tau
        else:
            annuity = math.exp(kappa * tau) + math.expm1(kappa * tau) / kappa
        return (1.0 - power) * math.log(annuity) - log_weight

    if abs(gamma) >= 1.0e-7:
        return scaled_value(gamma) / gamma
    step = config.LOG_UTILITY_GAMMA_STEP
    return (scaled_value(step) - scaled_value(-step)) / (2.0 * step)


def perturbed_market(market: Market, relative: float) -> Market:
    """Market with sigma scaled by 1 + relative (floating-point sensitivity checks)."""
    return market._replace(sigma=market.sigma * (1.0 + relative))
