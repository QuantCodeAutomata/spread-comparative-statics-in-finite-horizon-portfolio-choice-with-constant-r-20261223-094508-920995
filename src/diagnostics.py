"""Accuracy and comparative-static diagnostics of computed boundaries (Sections 9.1-9.3)."""

import numpy as np

from src.model import compactified_boundary, last_buy_cutoff, merton_ratio, risky_share
from src.solver import BoundaryPaths


def value_at_tau(paths: BoundaryPaths, tau: float) -> tuple[float, float]:
    """Bid-adjusted sell and ask-adjusted buy boundary at the grid date nearest to tau."""
    if not paths.tau[0] <= tau <= paths.tau[-1] + 1.0e-12:
        raise ValueError(f"tau={tau} lies outside the computed dates.")
    index = int(np.argmin(np.abs(paths.tau - tau)))
    return float(paths.sell_bid[index]), float(paths.buy_ask[index])


def merton_violation(paths: BoundaryPaths) -> float:
    """Largest violation of xhat_s <= x_M <= xbar_b over finite observations."""
    target = merton_ratio(paths.risk_aversion, paths.market)
    sell = paths.sell_bid[np.isfinite(paths.sell_bid)]
    buy = paths.buy_ask[np.isfinite(paths.buy_ask)]
    violations = np.concatenate((sell - target, target - buy, [0.0]))
    return float(np.max(violations))


def order_violations(low: BoundaryPaths, high: BoundaryPaths) -> tuple[float, float]:
    """Departures from weak monotonicity between two spread ratios (low.theta < high.theta).

    Returns the largest increase of xhat_s and the largest decrease of xbar_b over
    dates where both estimates of the tested boundary are finite.
    """
    if low.theta >= high.theta:
        raise ValueError("Require low.theta < high.theta.")
    if not np.array_equal(low.tau, high.tau):
        raise ValueError("The two solutions must share the same dates.")
    sell = np.isfinite(low.sell_bid) & np.isfinite(high.sell_bid)
    buy = np.isfinite(low.buy_ask) & np.isfinite(high.buy_ask)
    sell_gap = high.sell_bid[sell] - low.sell_bid[sell]
    buy_gap = low.buy_ask[buy] - high.buy_ask[buy]
    return (
        float(max(0.0, np.max(sell_gap, initial=0.0))),
        float(max(0.0, np.max(buy_gap, initial=0.0))),
    )


def first_finite_buy_tau(paths: BoundaryPaths) -> float:
    """First date with a resolved finite buy estimate (NaN if there is none)."""
    finite = np.flatnonzero(np.isfinite(paths.buy_bid))
    return float(paths.tau[finite[0]]) if finite.size else float("nan")


def last_buy_gap(paths: BoundaryPaths) -> float:
    """|first finite buy date - log(theta)/(alpha - r)|."""
    return abs(first_finite_buy_tau(paths) - last_buy_cutoff(paths.theta, paths.market))


def early_finite_buy_count(paths: BoundaryPaths) -> int:
    """Number of dates tau <= tau_0(theta) with a finite buy estimate (should be zero)."""
    cutoff = last_buy_cutoff(paths.theta, paths.market)
    return int(np.sum(np.isfinite(paths.buy_bid) & (paths.tau <= cutoff)))


def common_no_buy_layer(low: BoundaryPaths, high: BoundaryPaths) -> tuple[int, float]:
    """Dates of the common no-buy layer and the largest sell-ratio difference there.

    The layer is analytic (Section 8.1): tau <= tau_0 of the lower spread ratio.
    """
    if not np.array_equal(low.tau, high.tau):
        raise ValueError("The two solutions must share the same dates.")
    layer = low.tau <= last_buy_cutoff(min(low.theta, high.theta), low.market)
    both_sell = layer & np.isfinite(low.sell_bid) & np.isfinite(high.sell_bid)
    difference = np.abs(high.sell_bid[both_sell] - low.sell_bid[both_sell])
    return int(layer.sum()), float(np.max(difference, initial=0.0))


def path_differences(
    fine: BoundaryPaths, coarse: BoundaryPaths, exclusion: float
) -> dict[str, float]:
    """Largest share differences between fine paths and linearly interpolated coarse paths.

    Buy-side dates within ``exclusion`` years of the last-buy cutoff are left out.
    """
    if (fine.risk_aversion, fine.theta) != (coarse.risk_aversion, coarse.theta):
        raise ValueError("Fine and coarse solutions must share the calibration.")
    covered = fine.tau >= coarse.tau[0]

    def difference(fine_path: np.ndarray, coarse_path: np.ndarray) -> np.ndarray:
        return np.abs(fine_path - np.interp(fine.tau, coarse.tau, coarse_path))

    sell = difference(risky_share(fine.sell_bid), risky_share(coarse.sell_bid))
    buy = difference(risky_share(fine.buy_ask), risky_share(coarse.buy_ask))
    zeta = difference(compactified_boundary(fine.buy_ask), compactified_boundary(coarse.buy_ask))
    away = np.abs(fine.tau - last_buy_cutoff(fine.theta, fine.market)) >= exclusion
    return {
        "sell_share": float(np.nanmax(sell[covered])),
        "buy_share": float(np.max(buy[covered & away])),
        "buy_zeta": float(np.max(zeta[covered & away])),
    }
