"""Operators of the constraint-preserving splitting scheme (Section 9.1).

State: xi = log(1+z) on a uniform grid, tau = T - t, and the recentered reduced value
J(xi, tau) = w(e^xi - 1, T - tau) - xi - log G(tau)/gamma (no log G term for log utility).
Writing q = 1 + J_xi and a = 1 - e^{-xi}, the chain rule turns the no-trade equation
-w_t - L0 w + C0(w, w_z) = 0 into

    J_tau = D J_xixi + b J_xi + b + gamma sigma^2 a^2 q^2 / 2 - C(J, q),

with D = sigma^2 a^2 / 2, b = -D - (m - (1-gamma) sigma^2) a and
C = -alpha + (1-gamma) sigma^2/2 - expm1(d)/(gamma G),
d = log(1-gamma) - gamma/(1-gamma) (log G + J + log q).
"""

import math
from typing import Callable

import numpy as np
from scipy.linalg.lapack import dgttrf, dgttrs

from src import config
from src.model import Market, annuity_weight, excess_return

EXPONENT_BOUND = 700.0


def linear_coefficients(xi: np.ndarray, gamma: float, market: Market) -> tuple[np.ndarray, np.ndarray]:
    """Diffusion D and drift b of the linear convection-diffusion part."""
    state = -np.expm1(-xi)
    diffusion = 0.5 * market.sigma**2 * state**2
    drift_scale = excess_return(market) - (1.0 - gamma) * market.sigma**2
    return diffusion, -diffusion - drift_scale * state


def implicit_tridiagonal(
    diffusion: np.ndarray, drift: np.ndarray, dxi: float, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bands (lower, main, upper) of I - dt (D d_xx + b d_x) with upwinded d_x.

    Row 0 imposes J_0 = J_1 (sell region) and the last row prescribes the
    bank-only value, so the matrix is an M-matrix for every dt > 0.
    """
    lower = diffusion / dxi**2 + np.maximum(-drift, 0.0) / dxi
    upper = diffusion / dxi**2 + np.maximum(drift, 0.0) / dxi
    main = 1.0 + dt * (lower + upper)
    sub = -dt * lower[1:]
    sup = -dt * upper[:-1]
    main[0], sup[0] = 1.0, -1.0
    main[-1], sub[-1] = 1.0, 0.0
    return sub, main, sup


def linear_solver(
    sub: np.ndarray, main: np.ndarray, sup: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """Factorize a tridiagonal matrix once (LAPACK gttrf) and return its solve function."""
    dl, d, du, du2, ipiv, info = dgttrf(sub, main, sup)
    if info != 0:
        raise np.linalg.LinAlgError(f"Tridiagonal factorization failed (info={info}).")

    def solve(rhs: np.ndarray) -> np.ndarray:
        solution, solve_info = dgttrs(dl, d, du, du2, ipiv, rhs)
        if solve_info != 0:
            raise np.linalg.LinAlgError(f"Tridiagonal solve failed (info={solve_info}).")
        return solution

    return solve


def consumption_term(
    values: np.ndarray, q: np.ndarray, tau: float, gamma: float, market: Market
) -> tuple[np.ndarray, np.ndarray]:
    """Consumption term C(J, q) of the recentered equation and its derivative dC/dq."""
    weight = annuity_weight(tau, market.beta)
    log_level = math.log(weight) + values + np.log(q)
    if abs(gamma) < config.LOG_UTILITY_TOLERANCE:
        term = -market.alpha + 0.5 * market.sigma**2 + (1.0 + log_level) / weight
        return term, 1.0 / (weight * q)
    exponent = np.clip(
        math.log1p(-gamma) - gamma / (1.0 - gamma) * log_level, -EXPONENT_BOUND, EXPONENT_BOUND
    )
    term = (
        -market.alpha
        + 0.5 * (1.0 - gamma) * market.sigma**2
        - np.expm1(exponent) / (gamma * weight)
    )
    return term, np.exp(exponent) / ((1.0 - gamma) * weight * q)


def one_sided_q(values: np.ndarray, dxi: float) -> tuple[np.ndarray, np.ndarray]:
    """Backward and forward differences of q = 1 + J_xi (end values copied inward)."""
    difference = 1.0 + np.diff(values) / dxi
    return (
        np.concatenate((difference[:1], difference)),
        np.concatenate((difference, difference[-1:])),
    )


def central_derivatives(values: np.ndarray, dxi: float) -> tuple[np.ndarray, np.ndarray]:
    """Central first and second differences, one-sided at the two end nodes."""
    first = np.empty_like(values)
    second = np.empty_like(values)
    first[1:-1] = (values[2:] - values[:-2]) / (2.0 * dxi)
    second[1:-1] = (values[2:] - 2.0 * values[1:-1] + values[:-2]) / dxi**2
    first[0] = (values[1] - values[0]) / dxi
    first[-1] = (values[-1] - values[-2]) / dxi
    second[0], second[-1] = second[1], second[-2]
    return first, second


def explicit_hamiltonian(
    previous: np.ndarray, state_sq: np.ndarray, dxi: float, tau: float, gamma: float, market: Market
) -> np.ndarray:
    """Local Lax-Friedrichs flux of H(q) = gamma sigma^2 a^2 q^2/2 - C(J, q) at the old level."""
    q_minus, q_plus = one_sided_q(previous, dxi)
    q = 0.5 * (q_minus + q_plus)
    if np.min(q) <= 0.0:
        raise FloatingPointError("The discrete marginal value became nonpositive.")
    term, term_q = consumption_term(previous, q, tau, gamma, market)
    hamiltonian = 0.5 * gamma * market.sigma**2 * state_sq * q**2 - term
    viscosity = np.abs(gamma * market.sigma**2 * state_sq * q - term_q)
    return hamiltonian + 0.5 * viscosity * (q_plus - q_minus)


def spread_potential(xi: np.ndarray, theta: float) -> np.ndarray:
    """psi_theta(xi) = xi - log(e^xi + theta - 1) (Section 9.1)."""
    return xi - np.log(np.exp(xi) + theta - 1.0)


def gradient_lower_bound(xi: np.ndarray, theta: float) -> np.ndarray:
    """-(theta-1)/(e^xi + theta - 1) <= J_xi <= 0."""
    return -(theta - 1.0) / (np.exp(xi) + theta - 1.0)


def intervention(values: np.ndarray, potential: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact discrete intervention operator M_theta in linear time.

    M J(xi) = max{ sup_{x >= xi} J(x), sup_{x <= xi} (J + psi)(x) - psi(xi) }.
    Returns M J and boolean masks of the nodes that sell and that buy.
    """
    sell_value = np.maximum.accumulate(values[::-1])[::-1]
    core = values + potential
    core_maximum = np.maximum.accumulate(core)
    buy_value = core_maximum - potential
    sell_wins = sell_value >= buy_value
    result = np.where(sell_wins, sell_value, buy_value)
    sells = sell_wins & (sell_value > values)
    buys = ~sell_wins & (core_maximum > core)
    return result, sells, buys


def complementarity_residual(
    values: np.ndarray,
    previous: np.ndarray,
    xi: np.ndarray,
    dxi: float,
    dt: float,
    tau: float,
    gamma: float,
    theta: float,
    market: Market,
) -> np.ndarray:
    """Interior-node residual min{F, -J_xi forward, J_xi backward - lower bound}.

    F is the implicit, centrally differenced continuation residual at the new level.
    The paper does not define the residual; this is the definition of the ancillary
    routine crra_free_boundaries.py.
    """
    first, second = central_derivatives(values, dxi)
    q = 1.0 + first
    if np.min(q) <= 0.0:
        raise FloatingPointError("The discrete marginal value became nonpositive.")
    diffusion, drift = linear_coefficients(xi, gamma, market)
    state_sq = np.expm1(-xi) ** 2
    term, _ = consumption_term(values, q, tau, gamma, market)
    operator = (
        diffusion * second
        + drift * q
        + 0.5 * gamma * market.sigma**2 * state_sq * q**2
    )
    continuation = (values - previous) / dt - operator + term
    step = np.diff(values) / dxi
    sell_gap = -step[1:]
    buy_gap = step[:-1] - gradient_lower_bound(xi[1:-1], theta)
    return np.minimum(np.minimum(continuation[1:-1], sell_gap), buy_gap)
