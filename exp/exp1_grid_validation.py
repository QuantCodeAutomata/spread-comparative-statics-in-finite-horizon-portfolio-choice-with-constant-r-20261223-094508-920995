"""Constraint-preserving splitting scheme: grid-level validation (Section 9.1).

Usage: python -m exp.exp1_grid_validation
"""

import math

from src import config, diagnostics, plots, reporting
from src.model import benchmark_market, last_buy_cutoff, merton_ratio, merton_share, risky_share
from src.solver import BoundaryPaths, solve


def grid_change_rows(
    fine: BoundaryPaths, coarse: BoundaryPaths, tau: float
) -> dict:
    """Coarse and fine adjusted boundaries at tau and their absolute differences."""
    fine_sell, fine_buy = diagnostics.value_at_tau(fine, tau)
    coarse_sell, coarse_buy = diagnostics.value_at_tau(coarse, tau)
    return {
        "risk_aversion": fine.risk_aversion,
        "theta": fine.theta,
        "tau": tau,
        "coarse_sell": coarse_sell,
        "fine_sell": fine_sell,
        "sell_change": abs(fine_sell - coarse_sell),
        "coarse_buy": coarse_buy,
        "fine_buy": fine_buy,
        "buy_change": abs(fine_buy - coarse_buy),
    }


def constraint_row(paths: BoundaryPaths, tau: float) -> dict:
    """Merton sandwich and last-buy cutoff checks of one fine-grid solution."""
    sell, buy = diagnostics.value_at_tau(paths, tau)
    return {
        "risk_aversion": paths.risk_aversion,
        "theta": paths.theta,
        "buy_share_at_tau": float(risky_share(buy)),
        "merton_share": merton_share(paths.risk_aversion, paths.market),
        "sell_share_at_tau": float(risky_share(sell)),
        "merton_ratio": merton_ratio(paths.risk_aversion, paths.market),
        "max_merton_violation_all_dates": diagnostics.merton_violation(paths),
        "last_buy_cutoff": last_buy_cutoff(paths.theta, paths.market),
        "first_finite_buy_tau": diagnostics.first_finite_buy_tau(paths),
        "finite_buy_dates_before_cutoff": diagnostics.early_finite_buy_count(paths),
    }


def ladder_rows(
    risk_aversion: float,
    theta: float,
    tau: float,
    node_counts: tuple[int, ...],
    steps: int,
) -> list[dict]:
    """Boundaries on a spatial refinement ladder at a fixed number of time steps.

    The observed order is log2 of the ratio of successive boundary changes.
    """
    market = benchmark_market()
    rows: list[dict] = []
    changes: list[tuple[float, float]] = []
    previous: tuple[float, float] | None = None
    for nodes in node_counts:
        paths = solve(risk_aversion, theta, market, nodes, steps, record_residual=False)
        values = diagnostics.value_at_tau(paths, tau)
        row = {"risk_aversion": risk_aversion, "nodes": nodes, "steps": steps,
               "sell": values[0], "buy": values[1],
               "sell_change": None, "buy_change": None,
               "sell_order": None, "buy_order": None}
        if previous is not None:
            change = (abs(values[0] - previous[0]), abs(values[1] - previous[1]))
            row["sell_change"], row["buy_change"] = change
            if changes and min(change) > 0.0:
                row["sell_order"] = math.log2(changes[-1][0] / change[0])
                row["buy_order"] = math.log2(changes[-1][1] / change[1])
            changes.append(change)
        rows.append(row)
        previous = values
    return rows


def run(
    fine_nodes: int = config.FINE_NODES,
    fine_steps: int = config.FINE_STEPS,
    coarse_nodes: int = config.COARSE_NODES,
    coarse_steps: int = config.COARSE_STEPS,
    ladder_nodes: tuple[int, ...] = config.REFINEMENT_LADDER_NODES,
) -> dict:
    """Fine-versus-coarse changes, complementarity residual and constraint checks."""
    market = benchmark_market()
    theta, tau = config.VALIDATION_SPREAD_RATIO, config.EVALUATION_TAU
    changes, constraints, residuals, pairs, ladder = [], [], [], [], []
    for risk in config.RISK_AVERSIONS:
        for spread in config.SPREAD_RATIOS:
            fine = solve(risk, spread, market, fine_nodes, fine_steps)
            residuals.append(
                {"risk_aversion": risk, "theta": spread, "nodes": fine_nodes,
                 "steps": fine_steps, "max_complementarity_residual": fine.max_residual}
            )
            if spread == theta:
                coarse = solve(risk, spread, market, coarse_nodes, coarse_steps)
                pairs.append((fine, coarse))
                changes.append(grid_change_rows(fine, coarse, tau))
                constraints.append(constraint_row(fine, tau))
        ladder += ladder_rows(risk, theta, tau, ladder_nodes, fine_steps)

    max_residual = max(r["max_complementarity_residual"] for r in residuals)
    comparison = [
        reporting.comparison_row(
            "max sell boundary change, coarse to fine", f"theta={theta}, tau={tau}",
            config.PAPER_SELL_GRID_CHANGE, max(r["sell_change"] for r in changes), 5.0e-5),
        reporting.comparison_row(
            "max buy boundary change, coarse to fine", f"theta={theta}, tau={tau}",
            config.PAPER_BUY_GRID_CHANGE, max(r["buy_change"] for r in changes), 5.0e-5),
        reporting.comparison_row(
            "max interior complementarity residual", "fine grid, 15 calibrations",
            config.PAPER_MAX_RESIDUAL, max_residual, 5.0e-5),
    ]
    return {
        "changes": changes,
        "constraints": constraints,
        "residuals": residuals,
        "ladder": ladder,
        "comparison": comparison,
        "pairs": pairs,
    }


def main() -> None:
    """Run on the benchmark grids and write tables, metrics and the diagnostic figure."""
    results = run()
    reporting.save_table(results["changes"], "exp1_grid_convergence")
    reporting.save_table(results["constraints"], "exp1_constraint_checks")
    reporting.save_table(results["residuals"], "exp1_residuals")
    reporting.save_table(results["ladder"], "exp1_refinement_ladder")
    reporting.save_table(results["comparison"], "exp1_comparison")
    reporting.save_metrics(
        {
            "max_sell_change": max(r["sell_change"] for r in results["changes"]),
            "max_buy_change": max(r["buy_change"] for r in results["changes"]),
            "max_complementarity_residual": max(
                r["max_complementarity_residual"] for r in results["residuals"]),
            "max_merton_violation": max(
                r["max_merton_violation_all_dates"] for r in results["constraints"]),
            "finite_buy_dates_before_cutoff": sum(
                r["finite_buy_dates_before_cutoff"] for r in results["constraints"]),
        },
        "exp1_metrics",
    )
    plots.plot_grid_comparison(results["pairs"], config.RESULTS_DIR / "exp1_grid_comparison.png")
    reporting.print_table(results["comparison"], "Grid-level validation (Section 9.1)")
    reporting.print_table(results["changes"], "Coarse versus fine boundaries")
    reporting.print_table(results["constraints"], "Constraint checks")


if __name__ == "__main__":
    main()
