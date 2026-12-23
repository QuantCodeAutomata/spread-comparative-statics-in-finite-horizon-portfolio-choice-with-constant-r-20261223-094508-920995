"""Time marching of the splitting scheme and subgrid free-boundary extraction."""

import math
from typing import NamedTuple

import numpy as np

from src import config, scheme
from src.model import Market, bank_only_value


class BoundaryPaths(NamedTuple):
    """Solution of one calibration on the dates tau = dt, 2 dt, ..., T.

    sell_bid is xhat_s (NaN if unresolved); buy_bid is xhat_b (+inf if no resolved
    buy region). Both are cash-to-stock ratios with the stock valued at the bid.
    """

    risk_aversion: float
    theta: float
    market: Market
    tau: np.ndarray
    sell_bid: np.ndarray
    buy_bid: np.ndarray
    max_residual: float
    final_value: np.ndarray
    xi: np.ndarray

    @property
    def buy_ask(self) -> np.ndarray:
        """Ask-adjusted buy boundary xbar_b = xhat_b / theta."""
        return self.buy_bid / self.theta


def parabolic_peak(xi: np.ndarray, values: np.ndarray, index: int) -> float:
    """Vertex of the parabola through the discrete maximum and its two neighbours."""
    if index <= 0 or index >= len(xi) - 1:
        return float(xi[index])
    left, centre, right = values[index - 1 : index + 2]
    curvature = left - 2.0 * centre + right
    if curvature >= -1.0e-14:
        return float(xi[index])
    offset = min(max(0.5 * (left - right) / curvature, -1.0), 1.0)
    return float(xi[index] + offset * (xi[1] - xi[0]))


def sell_boundary(
    xi: np.ndarray, continuation: np.ndarray, sells: np.ndarray, lowest_xi: float
) -> float:
    """xhat_s from the peak of J^c that the leftmost selling block trades to (NaN if none)."""
    if not sells.any():
        return math.nan
    start = int(np.argmax(sells))
    gaps = np.flatnonzero(~sells[start:])
    after_block = start + int(gaps[0]) if gaps.size else len(sells)
    peak = after_block + int(np.argmax(continuation[after_block:]))
    location = parabolic_peak(xi, continuation, peak)
    return math.expm1(location) if location > lowest_xi else math.nan


def buy_boundary(
    xi: np.ndarray, core: np.ndarray, buys: np.ndarray, highest_xi: float
) -> float:
    """xhat_b from the peak of J^c + psi preceding the first buying node (+inf if unresolved)."""
    if not buys.any():
        return math.inf
    first = int(np.argmax(buys))
    peak = int(np.argmax(core[: first + 1]))
    location = parabolic_peak(xi, core, peak)
    return math.expm1(location) if location < highest_xi else math.inf


def solve(
    risk_aversion: float,
    theta: float,
    market: Market,
    nodes: int,
    steps: int,
    xi_min: float = config.XI_MIN,
    xi_max: float = config.XI_MAX,
    record_residual: bool = True,
) -> BoundaryPaths:
    """Solve the bid-normalized double-obstacle problem and extract both boundaries.

    Each step is a backward-Euler continuation substep (Lax-Friedrichs Hamiltonian
    explicit) followed by the exact intervention operator M_theta (Section 9.1).
    """
    if risk_aversion <= 0.0 or theta <= 1.0:
        raise ValueError("Require R > 0 and theta > 1.")
    if nodes < 5 or steps < 1 or xi_max <= xi_min:
        raise ValueError("Invalid grid.")
    if market.alpha <= market.rate or market.sigma <= 0.0 or market.horizon <= 0.0:
        raise ValueError("Require alpha > r, sigma > 0 and T > 0.")
    gamma = 1.0 - risk_aversion
    xi = np.linspace(xi_min, xi_max, nodes)
    dxi = xi[1] - xi[0]
    dt = market.horizon / steps
    diffusion, drift = scheme.linear_coefficients(xi, gamma, market)
    solve_implicit = scheme.linear_solver(*scheme.implicit_tridiagonal(diffusion, drift, dxi, dt))
    state_sq = np.expm1(-xi) ** 2
    potential = scheme.spread_potential(xi, theta)
    lowest_xi = xi_min + config.SELL_UNRESOLVED_MARGIN
    highest_xi = xi_max - config.BUY_UNRESOLVED_MARGIN

    tau = dt * np.arange(1, steps + 1)
    sell = np.full(steps, np.nan)
    buy = np.full(steps, np.inf)
    value = np.zeros(nodes)  # J(xi, 0) = 0 from w(z, T) = log(z + 1)
    max_residual = 0.0

    for step, time_to_maturity in enumerate(tau):
        previous = value
        flux = scheme.explicit_hamiltonian(previous, state_sq, dxi, time_to_maturity, gamma, market)
        rhs = previous + dt * (drift + flux)
        rhs[0] = 0.0
        rhs[-1] = bank_only_value(time_to_maturity, gamma, market)
        continuation = solve_implicit(rhs)
        value, sells, buys = scheme.intervention(continuation, potential)
        sell[step] = sell_boundary(xi, continuation, sells, lowest_xi)
        buy[step] = buy_boundary(xi, continuation + potential, buys, highest_xi)
        if record_residual:
            residual = scheme.complementarity_residual(
                value, previous, xi, dxi, dt, time_to_maturity, gamma, theta, market
            )
            max_residual = max(max_residual, float(np.max(np.abs(residual))))

    return BoundaryPaths(
        risk_aversion=risk_aversion,
        theta=theta,
        market=market,
        tau=tau,
        sell_bid=sell,
        buy_bid=buy,
        max_residual=max_residual if record_residual else math.nan,
        final_value=value,
        xi=xi,
    )
