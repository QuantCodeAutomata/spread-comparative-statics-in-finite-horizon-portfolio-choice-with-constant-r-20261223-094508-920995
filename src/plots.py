"""Static figures of the computed boundaries (matplotlib)."""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.model import (
    Market,
    compactified_boundary,
    last_buy_cutoff,
    merton_share,
    risky_share,
)
from src.solver import BoundaryPaths

_SELL_COLOR = "tab:blue"
_BUY_COLOR = "tab:orange"
_LINESTYLES = ("-", "--")


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_grid_comparison(
    pairs: list[tuple[BoundaryPaths, BoundaryPaths]], path: Path
) -> None:
    """Fine and coarse boundary paths, one column per risk aversion (Section 9.1)."""
    figure, axes = plt.subplots(2, len(pairs), figsize=(4.2 * len(pairs), 6.4), sharex=True)
    for column, (fine, coarse) in enumerate(pairs):
        for row, (name, color) in enumerate((("sell_bid", _SELL_COLOR), ("buy_ask", _BUY_COLOR))):
            axis = axes[row, column]
            for paths, style, label in ((fine, "-", "fine"), (coarse, ":", "coarse")):
                values = getattr(paths, name)
                axis.plot(
                    paths.tau, np.where(np.isfinite(values), values, np.nan),
                    style, color=color if label == "fine" else "black",
                    label=f"{label}, {len(paths.xi)} nodes",
                )
            symbol = r"$\hat x_s$ (sell, bid)" if row == 0 else r"$\bar x_b$ (buy, ask)"
            axis.set_title(rf"$R={fine.risk_aversion:g}$, $\theta={fine.theta:g}$")
            axis.set_ylabel(symbol)
            if row == 1:
                axis.set_xlabel(r"time to maturity $\tau$ (years)")
                axis.set_ylim(top=float(np.nanpercentile(
                    np.where(np.isfinite(fine.buy_ask), fine.buy_ask, np.nan), 97)))
            axis.legend(fontsize=8)
    figure.tight_layout()
    _save(figure, path)


def plot_trigger_paths(
    solutions: dict[tuple[float, float], BoundaryPaths],
    risk_aversions: tuple[float, ...],
    spreads: tuple[float, ...],
    market: Market,
    path: Path,
) -> None:
    """Figure 1: bid-valued sell and ask-valued buy triggers over the horizon."""
    figure, axes = plt.subplots(1, len(risk_aversions), figsize=(4.6 * len(risk_aversions), 4.0))
    for axis, risk in zip(axes, risk_aversions):
        for theta, style in zip(spreads, _LINESTYLES):
            paths = solutions[(risk, theta)]
            axis.plot(paths.tau, risky_share(paths.sell_bid), style, color=_SELL_COLOR,
                      label=rf"sell, $\theta={theta:g}$")
            axis.plot(paths.tau, risky_share(paths.buy_ask), style, color=_BUY_COLOR,
                      label=rf"buy, $\theta={theta:g}$")
            axis.axvline(last_buy_cutoff(theta, market), color="gray", linestyle=style,
                         linewidth=0.9)
        axis.axhline(merton_share(risk, market), color="black", linestyle=":", label=r"$\pi_M$")
        axis.set_title(rf"$R={risk:g}$")
        axis.set_xlabel(r"time to maturity $\tau$ (years)")
        axis.set_ylabel("risky share")
    figure.tight_layout()
    figure.legend(*axes[0].get_legend_handles_labels(), fontsize=8, loc="upper center",
                  bbox_to_anchor=(0.5, 0.0), ncol=5)
    _save(figure, path)


def plot_buy_endpoint(
    solutions: dict[tuple[float, float], BoundaryPaths],
    risk_aversions: tuple[float, ...],
    theta: float,
    market: Market,
    path: Path,
) -> None:
    """Figure 2: compactified ask-adjusted buy boundary zeta_b and the no-buy layer."""
    cutoff = last_buy_cutoff(theta, market)
    figure, axis = plt.subplots(figsize=(8.0, 4.6))
    for risk in risk_aversions:
        paths = solutions[(risk, theta)]
        axis.plot(paths.tau, compactified_boundary(paths.buy_ask), label=rf"$R={risk:g}$")
    axis.axvspan(0.0, cutoff, color="gray", alpha=0.2, label="no-buy layer")
    axis.axvline(cutoff, color="black", linestyle=":", label=rf"$\tau_0={cutoff:.5f}$")
    axis.set_title(rf"Compactified buy boundary, $\theta={theta:g}$")
    axis.set_xlabel(r"time to maturity $\tau$ (years)")
    axis.set_ylabel(r"$\zeta_b=\bar x_b/(1+\bar x_b)=1-\pi_b^{\rm ask}$")
    axis.legend(fontsize=8)
    _save(figure, path)


def plot_spread_responses(rows: list[dict], market: Market, path: Path) -> None:
    """Figure 3: sell and buy triggers against log(theta) at a fixed horizon.

    ``rows`` carry risk_aversion, theta, sell_share and buy_share.
    """
    risk_aversions = sorted({row["risk_aversion"] for row in rows})
    figure, axes = plt.subplots(1, len(risk_aversions), figsize=(4.4 * len(risk_aversions), 3.8))
    for axis, risk in zip(axes, risk_aversions):
        selected = sorted((r for r in rows if r["risk_aversion"] == risk), key=lambda r: r["theta"])
        log_spread = [math.log(r["theta"]) for r in selected]
        axis.plot(log_spread, [r["sell_share"] for r in selected], "o-", color=_SELL_COLOR,
                  label=r"$\pi_s^{\rm bid}$")
        axis.plot(log_spread, [r["buy_share"] for r in selected], "s-", color=_BUY_COLOR,
                  label=r"$\pi_b^{\rm ask}$")
        axis.axhline(merton_share(risk, market), color="black", linestyle=":", label=r"$\pi_M$")
        axis.set_title(rf"$R={risk:g}$")
        axis.set_xlabel(r"$\log\theta$")
        axis.set_ylabel("risky share")
        axis.legend(fontsize=8)
    figure.tight_layout()
    _save(figure, path)


def plot_percentage_changes(rows: list[dict], path: Path) -> None:
    """Percentage change of both triggers between the lowest and highest spread ratio.

    ``rows`` carry risk_aversion, sell_change_pct and buy_change_pct.
    """
    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    positions = np.arange(len(rows))
    axis.bar(positions - 0.2, [r["sell_change_pct"] for r in rows], 0.4, color=_SELL_COLOR,
             label=r"$\pi_s^{\rm bid}$")
    axis.bar(positions + 0.2, [r["buy_change_pct"] for r in rows], 0.4, color=_BUY_COLOR,
             label=r"$\pi_b^{\rm ask}$")
    axis.set_xticks(positions, [rf"$R={r['risk_aversion']:g}$" for r in rows])
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_title("Change of the trading triggers as the spread ratio widens")
    axis.set_xlabel("relative risk aversion")
    axis.set_ylabel("percent change")
    axis.legend()
    _save(figure, path)


def plot_screen_statistics(records: list[dict], threshold: float, path: Path) -> None:
    """Largest signed reversal of every retained draw against its risk aversion (Section 9.4)."""
    if not records:
        raise ValueError("No screen records to plot.")
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for axis, side, title in zip(
        axes, ("sell", "buy"),
        (r"$R<1$: largest increase of $\hat x_s$", r"$R>1$: largest decrease of $\bar x_b$"),
    ):
        selected = [r for r in records if r["side"] == side]
        axis.scatter([r["risk_aversion"] for r in selected],
                     [r["statistic"] for r in selected], s=14)
        axis.axhline(threshold, color="red", linestyle="--", label=f"threshold {threshold:g}")
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_yscale("symlog", linthresh=1.0e-12 if side == "sell" else 1.0e-3)
        axis.set_title(title)
        axis.set_xlabel("relative risk aversion R")
        axis.set_ylabel("statistic (adjusted cash-to-stock units)")
        axis.legend(fontsize=8)
    figure.tight_layout()
    _save(figure, path)
