"""Reduced runs of every experiment workflow."""

from exp import (
    exp1_grid_validation,
    exp2_trigger_paths,
    exp3_spread_magnitude,
    exp4_randomized_screen,
    exp5_symbolic_identities,
)
from src import config, reporting, screen

NODES, STEPS = 101, 160
COARSE_NODES, COARSE_STEPS = 81, 80


def test_grid_validation_workflow():
    results = exp1_grid_validation.run(NODES, STEPS, COARSE_NODES, COARSE_STEPS, (81, 101))
    assert len(results["changes"]) == len(config.RISK_AVERSIONS)
    assert len(results["residuals"]) == len(config.RISK_AVERSIONS) * len(config.SPREAD_RATIOS)
    assert all(row["sell_change"] >= 0.0 for row in results["changes"])
    assert all(row["finite_buy_dates_before_cutoff"] == 0 for row in results["constraints"])


def test_trigger_path_workflow():
    results = exp2_trigger_paths.run(NODES, STEPS, COARSE_NODES, COARSE_STEPS)
    assert len(results["solutions"]) == 6
    assert all(row["finite_buy_dates_before_cutoff"] == 0 for row in results["properties"])
    assert all(row["buy_share"] == 0.0 for row in results["values"] if row["tau"] == 0.0)


def test_spread_magnitude_workflow():
    results = exp3_spread_magnitude.run(NODES, STEPS)
    assert len(results["responses"]) == 15
    assert all(row["buy_change_pct"] < -40.0 for row in results["changes"])


def test_randomized_screen_workflow():
    grid = screen.ScreenGrid(81, -6.0, 6.0, config.SCREEN_CFL, 60)
    results = exp4_randomized_screen.run(count=4, workers=1, grid=grid)
    assert results["summary"]["retained"] <= 4
    assert len(results["comparison"]) == 10


def test_symbolic_workflow_reports_every_group():
    metrics = exp5_symbolic_identities.summary_metrics(exp5_symbolic_identities.run())
    assert metrics["passed"] == metrics["checks"]
    assert len(metrics["groups"]) == 6


def test_result_writers_create_files(tmp_path):
    rows = [{"a": 1, "b": 2.5}]
    assert reporting.save_table(rows, "table", tmp_path).read_text().startswith("a,b")
    assert reporting.save_metrics({"a": 1}, "metrics", tmp_path).exists()
