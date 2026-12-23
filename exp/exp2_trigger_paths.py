"""Full-horizon trading-trigger paths and attachment of the buy boundary (Section 9.2).

Reproduces Figures 1 and 2 and Supplementary Tables S4-S5 summaries.
Usage: python -m exp.exp2_trigger_paths
"""

import numpy as np

from src import config, diagnostics, plots, reporting
from src.model import (
    benchmark_market,
    compactified_boundary,
    last_buy_cutoff,
    merton_share,
    risky_share,
)
from src.solver import BoundaryPaths, solve


def path_value_rows(
    paths: BoundaryPaths, taus: tuple[float, ...]
) -> list[dict]:
    """Triggers and zeta_b at selected times to maturity (tau = 0 means the first step)."""
    rows = []
    for tau in taus:
        sell, buy = diagnostics.value_at_tau(paths, max(tau, float(paths.tau[0])))
        rows.append(
            {
                "risk_aversion": paths.risk_aversion,
                "theta": paths.theta,
                "tau": tau,
                "sell_share": float(risky_share(sell)),
                "buy_share": float(risky_share(buy)),
                "zeta_b": float(compactified_boundary(buy)),
            }
        )
    return rows


def property_row(paths: BoundaryPaths) -> dict:
    """Merton sandwich, last-buy cutoff and first resolved buy date of one path."""
    merton = merton_share(paths.risk_aversion, paths.market)
    sell = risky_share(paths.sell_bid)
    buy = risky_share(paths.buy_ask)
    active = np.isfinite(paths.buy_ask)
    return {
        "risk_aversion": paths.risk_aversion,
        "theta": paths.theta,
        "merton_share": merton,
        "max_buy_share_above_merton": float(np.max(buy[active] - merton, initial=0.0)),
        "max_sell_share_below_merton": float(np.nanmax(np.append(merton - sell, 0.0))),
        "max_sell_share_below_merton_buying": float(
            np.nanmax(np.append(merton - sell[active], 0.0))),
        "last_buy_cutoff": last_buy_cutoff(paths.theta, paths.market),
        "finite_buy_dates_before_cutoff": diagnostics.early_finite_buy_count(paths),
        "first_finite_buy_tau": diagnostics.first_finite_buy_tau(paths),
        "sell_share_min": float(np.nanmin(sell)),
        "sell_share_max": float(np.nanmax(sell)),
    }


def monotonicity_row(low: BoundaryPaths, high: BoundaryPaths) -> dict:
    """Largest share-space departure from the orders of Theorem 6.3 between two spreads.

    pi_s^bid must not decrease in theta when R >= 1 and pi_b^ask must not increase when R <= 1.
    """
    sell_drop = risky_share(low.sell_bid) - risky_share(high.sell_bid)
    buy_rise = risky_share(high.buy_ask) - risky_share(low.buy_ask)
    risk = low.risk_aversion
    return {
        "risk_aversion": risk,
        "theta_low": low.theta,
        "theta_high": high.theta,
        "sell_order_signed_by_theorem": risk >= 1.0,
        "buy_order_signed_by_theorem": risk <= 1.0,
        "max_sell_share_decrease": float(np.nanmax(np.append(sell_drop, 0.0))),
        "max_buy_share_increase": float(np.max(buy_rise, initial=0.0)),
    }


def figure_reading_rows(values: dict) -> list[dict]:
    """Two-decimal values of Figures 1 and 2 against the replication."""
    rows = []
    for tau, *zetas in config.PAPER_ZETA_VALUES:
        for risk, paper in zip(config.RISK_AVERSIONS, zetas):
            theta = config.ENDPOINT_SPREAD_RATIO
            rows.append(reporting.comparison_row(
                "zeta_b (Figure 2)", f"R={risk:g}, theta={theta}, tau={tau}",
                paper, values[(risk, theta, tau)]["zeta_b"], config.FIGURE_ROUNDING))
    theta = config.PATH_SPREAD_RATIOS[0]
    for risk, sells, buys in config.PAPER_TRIGGER_VALUES:
        for tau, sell, buy in zip(config.PAPER_TRIGGER_TAUS, sells, buys):
            setting = f"R={risk:g}, theta={theta}, tau={tau}"
            value = values[(risk, theta, tau)]
            rows.append(reporting.comparison_row(
                "sell share (Figure 1)", setting, sell, value["sell_share"],
                config.FIGURE_ROUNDING))
            rows.append(reporting.comparison_row(
                "buy share (Figure 1)", setting, buy, value["buy_share"], config.FIGURE_ROUNDING))
    return rows


def comparison_rows(results: dict) -> list[dict]:
    """Paper values of Section 9.2 and Supplementary Table S4 against the replication."""
    rows = []
    first = {
        (r["risk_aversion"], r["theta"]): r["first_finite_buy_tau"] for r in results["properties"]
    }
    for risk, paper in config.PAPER_FIRST_FINITE_TAU:
        rows.append(reporting.comparison_row(
            "first finite buy detection (years)", f"R={risk:g}, theta={config.ENDPOINT_SPREAD_RATIO}",
            paper, first[(risk, config.ENDPOINT_SPREAD_RATIO)], 5.0e-6))
    values = {(v["risk_aversion"], v["theta"], v["tau"]): v for v in results["values"]}
    for risk, theta, tau, sell, buy in config.PAPER_PATH_VALUES:
        setting = f"R={risk:g}, theta={theta}, tau={tau}"
        value = values[(risk, theta, tau)]
        rows.append(reporting.comparison_row(
            "sell share", setting, sell, value["sell_share"], config.PATH_VALUE_ROUNDING))
        rows.append(reporting.comparison_row(
            "buy share", setting, buy, value["buy_share"], config.PATH_VALUE_ROUNDING))
    rows += figure_reading_rows(values)
    rows.append(reporting.comparison_row(
        "max sell-share difference, coarse vs fine", "full horizon",
        config.PAPER_PATH_SELL_DIFFERENCE,
        max(r["sell_share"] for r in results["differences"]), 5.0e-5))
    rows.append(reporting.comparison_row(
        "max buy-share difference, coarse vs fine", "outside cutoff neighborhoods",
        config.PAPER_PATH_BUY_DIFFERENCE,
        max(r["buy_share"] for r in results["differences"]), 5.0e-5))
    return rows


def run(
    fine_nodes: int = config.FINE_NODES,
    fine_steps: int = config.FINE_STEPS,
    coarse_nodes: int = config.COARSE_NODES,
    coarse_steps: int = config.COARSE_STEPS,
) -> dict:
    """Solve the six calibrations on both grids and collect the path diagnostics."""
    market = benchmark_market()
    solutions: dict[tuple[float, float], BoundaryPaths] = {}
    properties, values, differences, monotonicity = [], [], [], []
    for risk in config.RISK_AVERSIONS:
        for theta in config.PATH_SPREAD_RATIOS:
            fine = solve(risk, theta, market, fine_nodes, fine_steps, record_residual=False)
            coarse = solve(risk, theta, market, coarse_nodes, coarse_steps, record_residual=False)
            solutions[(risk, theta)] = fine
            properties.append(property_row(fine))
            values += path_value_rows(fine, config.PATH_TABLE_TAUS)
            differences.append(
                {"risk_aversion": risk, "theta": theta,
                 **diagnostics.path_differences(fine, coarse, config.CUTOFF_EXCLUSION)}
            )
        low, high = (solutions[(risk, theta)] for theta in config.PATH_SPREAD_RATIOS)
        monotonicity.append(monotonicity_row(low, high))
    results = {
        "solutions": solutions,
        "properties": properties,
        "values": values,
        "differences": differences,
        "monotonicity": monotonicity,
    }
    results["comparison"] = comparison_rows(results)
    return results


def main() -> None:
    """Run on the benchmark grids and write Figures 1-2 and the summary tables."""
    results = run()
    market = benchmark_market()
    reporting.save_table(results["properties"], "exp2_path_properties")
    reporting.save_table(results["values"], "exp2_selected_horizons")
    reporting.save_table(results["differences"], "exp2_grid_differences")
    reporting.save_table(results["monotonicity"], "exp2_monotonicity")
    reporting.save_table(results["comparison"], "exp2_comparison")
    reporting.save_metrics(
        {
            "max_sell_share_difference": max(r["sell_share"] for r in results["differences"]),
            "max_buy_share_difference": max(r["buy_share"] for r in results["differences"]),
            "finite_buy_dates_before_cutoff": sum(
                r["finite_buy_dates_before_cutoff"] for r in results["properties"]),
            "max_buy_share_above_merton": max(
                r["max_buy_share_above_merton"] for r in results["properties"]),
            "max_sell_share_below_merton": max(
                r["max_sell_share_below_merton"] for r in results["properties"]),
            "max_sell_share_below_merton_buying": max(
                r["max_sell_share_below_merton_buying"] for r in results["properties"]),
        },
        "exp2_metrics",
    )
    plots.plot_trigger_paths(
        results["solutions"], config.RISK_AVERSIONS, config.PATH_SPREAD_RATIOS, market,
        config.RESULTS_DIR / "figure1_trigger_paths.png")
    plots.plot_buy_endpoint(
        results["solutions"], config.RISK_AVERSIONS, config.ENDPOINT_SPREAD_RATIO, market,
        config.RESULTS_DIR / "figure2_no_buy_layer.png")
    reporting.print_table(results["properties"], "Path properties (Section 9.2)")
    reporting.print_table(results["monotonicity"], "Departures from the orders of Theorem 6.3")
    reporting.print_table(results["differences"], "Coarse versus fine paths")
    reporting.print_table(results["comparison"], "Comparison with the paper")


if __name__ == "__main__":
    main()
