"""Economic magnitude of spread-ratio changes at tau = 1.5 (Section 9.3, Table 2, Figure 3).

Usage: python -m exp.exp3_spread_magnitude
"""

import math

import numpy as np

from src import config, diagnostics, plots, reporting
from src.model import (
    Market,
    benchmark_market,
    critical_spread,
    excess_return,
    merton_share,
    perturbed_market,
    risky_share,
    separation_threshold,
)
from src.solver import BoundaryPaths, solve


def response_row(paths: BoundaryPaths, tau: float) -> dict:
    """Boundaries, triggers and residual of one calibration at time to maturity tau."""
    sell, buy = diagnostics.value_at_tau(paths, tau)
    return {
        "risk_aversion": paths.risk_aversion,
        "theta": paths.theta,
        "tau": tau,
        "sell_bid_adjusted": sell,
        "buy_ask_adjusted": buy,
        "sell_share": float(risky_share(sell)),
        "buy_share": float(risky_share(buy)),
        "merton_share": merton_share(paths.risk_aversion, paths.market),
        "max_complementarity_residual": paths.max_residual,
    }


def change_row(rows: list[dict], risk_aversion: float) -> dict:
    """Percentage change of both triggers from the lowest to the highest spread ratio."""
    selected = sorted(
        (r for r in rows if r["risk_aversion"] == risk_aversion), key=lambda r: r["theta"]
    )
    low, high = selected[0], selected[-1]
    return {
        "risk_aversion": risk_aversion,
        "theta_low": low["theta"],
        "theta_high": high["theta"],
        "sell_change_pct": 100.0 * (high["sell_share"] / low["sell_share"] - 1.0),
        "buy_change_pct": 100.0 * (high["buy_share"] / low["buy_share"] - 1.0),
    }


def separation_rows(rows: list[dict], tau: float) -> list[dict]:
    """Sell-boundary shift above the separation thresholds of Theorems 8.1 and 8.3.

    The plateau shift is the range of xhat_s over tested spread ratios at or above the
    threshold; the remaining shift is measured from the largest spread ratio below it.
    """
    market = benchmark_market()
    out = []
    for risk in sorted({r["risk_aversion"] for r in rows}):
        selected = sorted((r for r in rows if r["risk_aversion"] == risk), key=lambda r: r["theta"])
        leveraged = merton_share(risk, market) > 1.0
        threshold = (
            separation_threshold(risk, tau, market) if leveraged else critical_spread(tau, market)
        )
        above = [r["sell_bid_adjusted"] for r in selected if r["theta"] >= threshold]
        below = [r for r in selected if r["theta"] < threshold]
        out.append(
            {
                "risk_aversion": risk,
                "leveraged": leveraged,
                "excess_over_merton_variance": excess_return(market) - risk * market.sigma**2,
                "sell_plateau_threshold": threshold,
                "critical_spread": critical_spread(tau, market),
                "tested_spreads_above_threshold": len(above),
                "sell_range_on_plateau": float(np.ptp(above)) if len(above) > 1 else None,
                "sell_shift_first_to_last": (
                    selected[-1]["sell_bid_adjusted"] - selected[0]["sell_bid_adjusted"]
                ),
                "sell_shift_last_two": (
                    selected[-1]["sell_bid_adjusted"] - selected[-2]["sell_bid_adjusted"]
                ),
                "largest_tested_spread_below_threshold": below[-1]["theta"] if below else None,
                "all_buy_boundaries_finite": all(
                    math.isfinite(r["buy_ask_adjusted"]) for r in selected
                ),
            }
        )
    return out


def diagnostic_rows(solutions: dict[tuple[float, float], BoundaryPaths]) -> list[dict]:
    """Accuracy diagnostics of Section 9.3 by risk aversion (Supplementary Table S2)."""
    rows = []
    for risk in sorted({key[0] for key in solutions}):
        spreads = sorted(key[1] for key in solutions if key[0] == risk)
        paths = [solutions[(risk, theta)] for theta in spreads]
        orders = [diagnostics.order_violations(a, b) for a, b in zip(paths, paths[1:])]
        layer_dates, layer_difference = diagnostics.common_no_buy_layer(paths[0], paths[-1])
        rows.append(
            {
                "risk_aversion": risk,
                "max_merton_violation": max(diagnostics.merton_violation(p) for p in paths),
                "max_sell_order_violation": max(o[0] for o in orders),
                "max_buy_order_violation": max(o[1] for o in orders),
                "max_last_buy_gap_years": max(diagnostics.last_buy_gap(p) for p in paths),
                "finite_buy_dates_before_cutoff": sum(
                    diagnostics.early_finite_buy_count(p) for p in paths),
                "common_no_buy_dates": layer_dates,
                "max_sell_difference_in_layer": layer_difference,
            }
        )
    return rows


def comparison_rows(results: dict) -> list[dict]:
    """Table 2 and the Section 9.3 statements against the replication."""
    rows = []
    values = {(r["risk_aversion"], r["theta"]): r for r in results["responses"]}
    for risk, theta, sell, buy in config.PAPER_TABLE2:
        setting = f"R={risk:g}, theta={theta}"
        value = values[(risk, theta)]
        rows.append(reporting.comparison_row(
            "Table 2 sell share", setting, sell, value["sell_share"], config.TABLE2_ROUNDING))
        rows.append(reporting.comparison_row(
            "Table 2 buy share", setting, buy, value["buy_share"], config.TABLE2_ROUNDING))
    changes = {r["risk_aversion"]: r for r in results["changes"]}
    for risk, compression in config.PAPER_BUY_COMPRESSION_PCT:
        rows.append(reporting.comparison_row(
            "buy-share compression (%)", f"R={risk:g}", compression,
            -changes[risk]["buy_change_pct"], 0.05))
    rows.append(reporting.comparison_row(
        "sell-share rise (%)", "R=0.5", config.PAPER_SELL_RISE_PCT_R05,
        changes[0.5]["sell_change_pct"], 0.05))
    diagnostic = results["diagnostics"]
    rows += [
        reporting.comparison_row(
            "largest Merton-bound discrepancy", "15 calibrations", config.PAPER_MERTON_VIOLATION,
            max(r["max_merton_violation"] for r in diagnostic), 5.0e-7),
        reporting.comparison_row(
            "largest sell-side order departure", "adjacent spreads",
            config.PAPER_SELL_ORDER_VIOLATION,
            max(r["max_sell_order_violation"] for r in diagnostic), 5.0e-13),
        reporting.comparison_row(
            "largest buy-side order departure", "adjacent spreads",
            config.PAPER_BUY_ORDER_VIOLATION,
            max(r["max_buy_order_violation"] for r in diagnostic)),
        reporting.comparison_row(
            "largest last-buy time gap (years)", "15 calibrations", config.PAPER_LAST_BUY_GAP,
            max(r["max_last_buy_gap_years"] for r in diagnostic), 5.0e-5),
        reporting.comparison_row(
            "largest sell-ratio difference in the common no-buy layer (bound)", "theta=1.01 vs 1.07",
            config.PAPER_NO_BUY_SELL_DIFFERENCE,
            max(r["max_sell_difference_in_layer"] for r in diagnostic), 5.0e-13),
    ]
    for row in diagnostic:
        rows.append(reporting.count_row(
            "common no-buy layer dates", f"R={row['risk_aversion']:g}",
            config.PAPER_NO_BUY_DATES, row["common_no_buy_dates"]))
    return rows


def solve_calibrations(
    market: Market, nodes: int, steps: int, record_residual: bool
) -> dict[tuple[float, float], BoundaryPaths]:
    """The fifteen (R, theta) solutions of one market."""
    return {
        (risk, theta): solve(risk, theta, market, nodes, steps, record_residual=record_residual)
        for risk in config.RISK_AVERSIONS
        for theta in config.SPREAD_RATIOS
    }


def roundoff_rows(nodes: int, steps: int, factors: tuple[int, ...]) -> list[dict]:
    """Order departures after relative perturbations of sigma of order 1e-15."""
    rows = []
    for factor in factors:
        relative = factor * config.ROUNDOFF_SCALE
        market = perturbed_market(benchmark_market(), relative)
        diagnostic = diagnostic_rows(solve_calibrations(market, nodes, steps, False))
        rows.append({
            "relative_perturbation": relative,
            "max_sell_order_violation": max(r["max_sell_order_violation"] for r in diagnostic),
            "max_buy_order_violation": max(r["max_buy_order_violation"] for r in diagnostic),
        })
    return rows


def run(
    nodes: int = config.FINE_NODES,
    steps: int = config.FINE_STEPS,
    record_residual: bool = True,
) -> dict:
    """Solve the fifteen (R, theta) calibrations and collect Table 2 and diagnostics."""
    solutions = solve_calibrations(benchmark_market(), nodes, steps, record_residual)
    responses = [response_row(paths, config.EVALUATION_TAU) for paths in solutions.values()]
    results = {
        "solutions": solutions,
        "responses": responses,
        "changes": [change_row(responses, risk) for risk in config.RISK_AVERSIONS],
        "separation": separation_rows(responses, config.EVALUATION_TAU),
        "diagnostics": diagnostic_rows(solutions),
    }
    results["comparison"] = comparison_rows(results)
    return results


def main() -> None:
    """Run on the benchmark grid and write Table 2, Figure 3 and the diagnostics."""
    results = run()
    endpoints = [
        r for r in results["responses"]
        if r["theta"] in (config.SPREAD_RATIOS[0], config.SPREAD_RATIOS[-1])
    ]
    table2 = [
        {key: row[key] for key in ("risk_aversion", "merton_share", "theta", "sell_share", "buy_share")}
        for row in endpoints
    ]
    reporting.save_table(table2, "table2_trigger_endpoints")
    reporting.save_table(results["responses"], "exp3_spread_responses")
    reporting.save_table(results["changes"], "exp3_percentage_changes")
    reporting.save_table(results["separation"], "exp3_separation")
    reporting.save_table(results["diagnostics"], "exp3_diagnostics")
    reporting.save_table(results["comparison"], "exp3_comparison")
    roundoff = roundoff_rows(config.FINE_NODES, config.FINE_STEPS, config.ROUNDOFF_PERTURBATIONS)
    reporting.save_table(roundoff, "exp3_roundoff_sensitivity")
    reporting.save_metrics(
        {
            "max_merton_violation": max(r["max_merton_violation"] for r in results["diagnostics"]),
            "max_sell_order_violation": max(
                r["max_sell_order_violation"] for r in results["diagnostics"]),
            "max_buy_order_violation": max(
                r["max_buy_order_violation"] for r in results["diagnostics"]),
            "max_last_buy_gap_years": max(
                r["max_last_buy_gap_years"] for r in results["diagnostics"]),
            "max_sell_difference_in_no_buy_layer": max(
                r["max_sell_difference_in_layer"] for r in results["diagnostics"]),
            "common_no_buy_dates": {
                f"R={r['risk_aversion']:g}": r["common_no_buy_dates"]
                for r in results["diagnostics"]},
        },
        "exp3_metrics",
    )
    plots.plot_spread_responses(
        results["responses"], benchmark_market(),
        config.RESULTS_DIR / "figure3_spread_comparison.png")
    plots.plot_percentage_changes(
        results["changes"], config.RESULTS_DIR / "exp3_percentage_changes.png")
    reporting.print_table(results["responses"], "Triggers at tau = 1.5")
    reporting.print_table(results["changes"], "Percentage changes")
    reporting.print_table(results["separation"], "Sell-boundary separation")
    reporting.print_table(results["diagnostics"], "Diagnostics")
    reporting.print_table(roundoff, "Round-off sensitivity")
    reporting.print_table(results["comparison"], "Comparison with the paper")


if __name__ == "__main__":
    main()
