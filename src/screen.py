"""Randomized screen of the complementary boundary orders (Section 9.4)."""

import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import NamedTuple

import numpy as np

from src import config
from src.model import Market, ScreenDraw, last_buy_cutoff, merton_ratio
from src.solver import BoundaryPaths, solve


_LOCATIONS = ("common_no_buy", "one_finite", "two_finite")


class ScreenGrid(NamedTuple):
    """Spatial grid and time-step rule dt <= cfl dxi^2 / (sigma^2/2)."""

    nodes: int
    xi_min: float
    xi_max: float
    cfl: float
    min_steps: int


def screen_grid() -> ScreenGrid:
    """Grid of the production screen."""
    return ScreenGrid(
        config.SCREEN_NODES,
        config.SCREEN_XI_MIN,
        config.SCREEN_XI_MAX,
        config.SCREEN_CFL,
        config.SCREEN_MIN_STEPS,
    )


def time_steps(market: Market, grid: ScreenGrid) -> int:
    """Number of backward-Euler steps for one draw."""
    dxi = (grid.xi_max - grid.xi_min) / (grid.nodes - 1)
    maximum_dt = grid.cfl * dxi**2 / (0.5 * market.sigma**2)
    return max(grid.min_steps, math.ceil(market.horizon / maximum_dt))


def _inside_margins(boundary: np.ndarray, grid: ScreenGrid) -> np.ndarray:
    """Finite estimates whose bid xi-coordinate is inside the truncation margins."""
    lowest = math.expm1(grid.xi_min + config.SELL_UNRESOLVED_MARGIN)
    highest = math.expm1(grid.xi_max - config.BUY_UNRESOLVED_MARGIN)
    return np.isfinite(boundary) & (boundary > lowest) & (boundary < highest)


def tested_statistic(low: BoundaryPaths, high: BoundaryPaths, grid: ScreenGrid) -> dict | None:
    """Largest signed reversal over eligible dates, or None if no date is eligible.

    R < 1: increase of the bid-adjusted sell boundary xhat_s as theta rises.
    R > 1: decrease of the ask-adjusted buy boundary xbar_b = xhat_b / theta.
    """
    if low.risk_aversion == 1.0:
        raise ValueError("The screen excludes logarithmic utility.")
    if not np.array_equal(low.tau, high.tau):
        raise ValueError("The two solutions must share the same dates.")
    target = merton_ratio(low.risk_aversion, low.market)
    tolerance = config.SCREEN_MERTON_TOLERANCE
    if low.risk_aversion < 1.0:
        side = "sell"
        left, right = low.sell_bid, high.sell_bid
        eligible = _inside_margins(left, grid) & _inside_margins(right, grid)
        eligible &= (left <= target + tolerance) & (right <= target + tolerance)
        first, second = right, left
    else:
        side = "buy"
        left, right = low.buy_ask, high.buy_ask
        eligible = _inside_margins(low.buy_bid, grid) & _inside_margins(high.buy_bid, grid)
        eligible &= (left >= target - tolerance) & (right >= target - tolerance)
        first, second = left, right
    eligible &= low.tau >= config.SCREEN_MIN_TAU_FRACTION * low.market.horizon
    if not eligible.any():
        return None
    reversal = np.full(low.tau.shape, -np.inf)
    reversal[eligible] = first[eligible] - second[eligible]
    index = int(np.argmax(reversal))
    estimated_finite = int(np.isfinite(low.buy_bid[index])) + int(
        np.isfinite(high.buy_bid[index])
    )
    # A buy boundary is finite exactly when tau exceeds its last-buy cutoff (Section 8).
    cutoffs = [last_buy_cutoff(paths.theta, paths.market) for paths in (low, high)]
    analytic_finite = sum(float(low.tau[index]) > cutoff for cutoff in cutoffs)
    both_estimated = np.isfinite(low.buy_bid) & np.isfinite(high.buy_bid)
    return {
        "side": side,
        "statistic": float(reversal[index]),
        "tau": float(low.tau[index]),
        "boundary_low_theta": float(left[index]),
        "boundary_high_theta": float(right[index]),
        "eligible_dates": int(eligible.sum()),
        "max_location": _LOCATIONS[analytic_finite],
        "max_location_estimated": _LOCATIONS[estimated_finite],
        "has_two_finite_buy_dates": low.market.horizon > max(cutoffs),
        "has_two_finite_buy_estimates": bool(both_estimated.any()),
    }


def run_draw(draw: ScreenDraw, grid: ScreenGrid) -> dict | None:
    """Solve both spread ratios of one draw and return its statistic record."""
    steps = time_steps(draw.market, grid)
    low, high = (
        solve(
            draw.risk_aversion,
            theta,
            draw.market,
            grid.nodes,
            steps,
            grid.xi_min,
            grid.xi_max,
            record_residual=False,
        )
        for theta in (config.SCREEN_THETA_LOW, draw.theta_high)
    )
    record = tested_statistic(low, high, grid)
    if record is None:
        return None
    market = draw.market
    return {
        "draw": draw.index,
        "risk_aversion": draw.risk_aversion,
        "theta_high": draw.theta_high,
        "alpha": market.alpha,
        "rate": market.rate,
        "sigma": market.sigma,
        "beta": market.beta,
        "horizon": market.horizon,
        "nodes": grid.nodes,
        "steps": steps,
        **record,
    }


def run_screen(draws: list[ScreenDraw], grid: ScreenGrid, workers: int) -> list[dict]:
    """Records of all draws with at least one eligible date, in draw order."""
    if not draws:
        raise ValueError("No parameter draws were supplied.")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(partial(run_draw, grid=grid), draws, chunksize=1))
    return [record for record in records if record is not None]


def refinement_candidates(records: list[dict], threshold: float, top: int) -> list[dict]:
    """Up to ``top`` largest sell-side statistics strictly above ``threshold``."""
    above = [r for r in records if r["side"] == "sell" and r["statistic"] > threshold]
    return sorted(above, key=lambda r: r["statistic"], reverse=True)[:top]


def refine_cases(records: list[dict], draws: list[ScreenDraw]) -> list[dict]:
    """Re-solve the sell cases above the threshold on the finer refinement grids."""
    by_index = {draw.index: draw for draw in draws}
    selected = refinement_candidates(
        records, config.REFINEMENT_THRESHOLD, config.REFINEMENT_TOP
    )
    refined = []
    for record in selected:
        for nodes, xi_min, xi_max in config.REFINEMENT_GRIDS:
            grid = ScreenGrid(
                nodes, xi_min, xi_max, config.REFINEMENT_CFL, config.REFINEMENT_MIN_STEPS
            )
            result = run_draw(by_index[record["draw"]], grid)
            refined.append(
                {"draw": record["draw"], "nodes": nodes, "xi_max": xi_max,
                 "statistic": math.nan if result is None else result["statistic"]}
            )
    return refined


def summarize_screen(records: list[dict], threshold: float) -> dict:
    """Aggregate statistics reported in Section 9.4."""
    buy = [r for r in records if r["side"] == "buy"]
    sell = [r for r in records if r["side"] == "sell"]
    return {
        "retained": len(records),
        "buy_draws": len(buy),
        "buy_positive": sum(r["statistic"] > 0.0 for r in buy),
        "buy_maximum": max((r["statistic"] for r in buy), default=math.nan),
        "sell_draws": len(sell),
        "sell_positive": sum(r["statistic"] > 0.0 for r in sell),
        "sell_maximum": max((r["statistic"] for r in sell), default=math.nan),
        "above_threshold": sum(r["statistic"] > threshold for r in records),
        "sell_max_in_common_no_buy": sum(r["max_location"] == "common_no_buy" for r in sell),
        "sell_max_one_finite": sum(r["max_location"] == "one_finite" for r in sell),
        "sell_max_two_finite": sum(r["max_location"] == "two_finite" for r in sell),
        "sell_horizons_with_two_finite": sum(r["has_two_finite_buy_dates"] for r in sell),
        "sell_max_in_common_no_buy_estimated": sum(
            r["max_location_estimated"] == "common_no_buy" for r in sell
        ),
        "sell_max_one_finite_estimated": sum(
            r["max_location_estimated"] == "one_finite" for r in sell
        ),
        "sell_horizons_with_two_finite_estimates": sum(
            r["has_two_finite_buy_estimates"] for r in sell
        ),
    }
