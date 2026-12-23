"""Randomized screen of the complementary monotonicity directions (Section 9.4).

Usage: python -m exp.exp4_randomized_screen [--draws N] [--workers K]
"""

import argparse
from collections import Counter

from data.generate_synthetic import generate_draws
from src import config, plots, reporting, screen
from src.model import ScreenDraw, perturbed_market


def draw_count_rows(records: list[dict]) -> list[dict]:
    """Retained draws, positive statistics and extrema by side and risk aversion."""
    rows = []
    keys = sorted({(r["side"], r["risk_aversion"]) for r in records})
    for side, risk in keys:
        values = [r["statistic"] for r in records
                  if (r["side"], r["risk_aversion"]) == (side, risk)]
        rows.append(
            {
                "side": side,
                "risk_aversion": risk,
                "retained": len(values),
                "positive": sum(v > 0.0 for v in values),
                "minimum_statistic": min(values),
                "maximum_statistic": max(values),
            }
        )
    return rows


def location_rows(records: list[dict]) -> list[dict]:
    """Where each sell-side maximum occurs relative to the last-buy cutoffs."""
    sell = [r for r in records if r["side"] == "sell"]
    analytic = Counter(r["max_location"] for r in sell)
    estimated = Counter(r["max_location_estimated"] for r in sell)
    return [
        {
            "max_location": location,
            "draws_by_analytic_cutoff": analytic.get(location, 0),
            "draws_by_computed_estimate": estimated.get(location, 0),
        }
        for location in ("common_no_buy", "one_finite", "two_finite")
    ]


def comparison_rows(summary: dict) -> list[dict]:
    """Section 9.4 statistics against the replication."""
    items = (
        ("retained draws", "all", config.PAPER_SCREEN_RETAINED, "retained", 0.0),
        ("eligible draws", "R > 1", config.PAPER_SCREEN_BUY_DRAWS, "buy_draws", 0.0),
        ("largest signed decrease of the buy boundary", "R > 1",
         config.PAPER_SCREEN_BUY_MAXIMUM, "buy_maximum", 5.0e-6),
        ("eligible draws", "R < 1", config.PAPER_SCREEN_SELL_DRAWS, "sell_draws", 0.0),
        ("positive statistics", "R < 1", config.PAPER_SCREEN_SELL_POSITIVE, "sell_positive", 0.0),
        ("largest increase of the sell boundary", "R < 1",
         config.PAPER_SCREEN_SELL_MAXIMUM, "sell_maximum", 5.0e-12),
        ("statistics above 1e-8", "all", 0, "above_threshold", 0.0),
        ("maxima in the common no-buy layer", "R < 1",
         config.PAPER_SCREEN_SELL_COMMON_LAYER, "sell_max_in_common_no_buy", 0.0),
        ("maxima with one buy boundary finite", "R < 1",
         config.PAPER_SCREEN_SELL_MIXED, "sell_max_one_finite", 0.0),
        ("horizons with two finite buy boundaries", "R < 1",
         config.PAPER_SCREEN_SELL_TWO_FINITE, "sell_horizons_with_two_finite", 0.0),
    )
    return [
        reporting.count_row(metric, setting, paper, summary[key])
        if isinstance(paper, int)
        else reporting.comparison_row(metric, setting, paper, summary[key], rounding)
        for metric, setting, paper, key, rounding in items
    ]


def roundoff_rows(
    draws: list[ScreenDraw], grid: screen.ScreenGrid, workers: int, factors: tuple[int, ...]
) -> list[dict]:
    """Screen statistics after relative perturbations of sigma of order 1e-15."""
    keys = ("retained", "buy_maximum", "sell_positive", "sell_maximum",
            "sell_max_in_common_no_buy", "sell_max_one_finite", "above_threshold")
    rows = []
    for factor in factors:
        relative = factor * config.ROUNDOFF_SCALE
        perturbed = [d._replace(market=perturbed_market(d.market, relative)) for d in draws]
        records = screen.run_screen(perturbed, grid, workers)
        summary = screen.summarize_screen(records, config.REFINEMENT_THRESHOLD)
        rows.append({"relative_perturbation": relative, **{key: summary[key] for key in keys}})
    return rows


def run(
    count: int = config.SCREEN_DRAWS,
    workers: int = config.SCREEN_WORKERS,
    grid: screen.ScreenGrid | None = None,
) -> dict:
    """Generate the draws, screen them and refine sell cases above the threshold."""
    grid = grid or screen.screen_grid()
    draws = generate_draws(count)
    records = screen.run_screen(draws, grid, workers)
    summary = screen.summarize_screen(records, config.REFINEMENT_THRESHOLD)
    return {
        "records": records,
        "summary": summary,
        "refinement": screen.refine_cases(records, draws),
        "roundoff": roundoff_rows(draws, grid, workers, config.ROUNDOFF_PERTURBATIONS),
        "comparison": comparison_rows(summary),
    }


def main() -> None:
    """Run the screen and write the per-draw records, summaries and figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=config.SCREEN_DRAWS)
    parser.add_argument("--workers", type=int, default=config.SCREEN_WORKERS)
    arguments = parser.parse_args()
    results = run(arguments.draws, arguments.workers)
    reporting.save_table(results["records"], "exp4_screen_draws")
    reporting.save_table(draw_count_rows(results["records"]), "exp4_by_risk_aversion")
    reporting.save_table(location_rows(results["records"]), "exp4_maximum_locations")
    reporting.save_table(results["comparison"], "exp4_comparison")
    reporting.save_table(results["roundoff"], "exp4_roundoff_sensitivity")
    reporting.save_metrics(
        {"draws": arguments.draws, **results["summary"],
         "refined_cases": len({r["draw"] for r in results["refinement"]}),
         "refinement": results["refinement"]},
        "exp4_metrics",
    )
    plots.plot_screen_statistics(
        results["records"], config.REFINEMENT_THRESHOLD,
        config.RESULTS_DIR / "exp4_screen_statistics.png")
    reporting.print_table(location_rows(results["records"]), "Location of the sell-side maxima")
    reporting.print_table(results["roundoff"], "Round-off sensitivity")
    reporting.print_table(results["comparison"], "Randomized screen (Section 9.4)")


if __name__ == "__main__":
    main()
