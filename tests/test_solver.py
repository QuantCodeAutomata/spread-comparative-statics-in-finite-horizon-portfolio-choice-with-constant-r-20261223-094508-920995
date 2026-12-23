"""Properties of the solver on a coarse grid: ordering, cutoff, no look-ahead."""

import numpy as np
import pytest

from src import diagnostics, model
from src.solver import solve

MARKET = model.benchmark_market()
NODES, STEPS = 151, 300


@pytest.fixture(scope="module")
def paths():
    return {
        (risk, theta): solve(risk, theta, MARKET, NODES, STEPS)
        for risk in (0.5, 1.0, 3.0)
        for theta in (1.01, 1.07)
    }


def test_no_finite_buy_estimate_before_the_last_buy_cutoff(paths):
    for solution in paths.values():
        assert diagnostics.early_finite_buy_count(solution) == 0


def test_buy_boundary_appears_shortly_after_the_cutoff(paths):
    for solution in paths.values():
        assert diagnostics.last_buy_gap(solution) < 0.1


def test_merton_sandwich_at_late_dates(paths):
    for (risk, _), solution in paths.items():
        target = model.merton_ratio(risk, MARKET)
        sell, buy = diagnostics.value_at_tau(solution, 1.5)
        assert sell <= target + 1e-3
        assert buy >= target - 1e-3


def test_wider_spread_shrinks_the_buy_share_far_more_than_it_moves_the_sell_share(paths):
    for risk in (0.5, 1.0, 3.0):
        low, high = (diagnostics.value_at_tau(paths[(risk, t)], 1.5) for t in (1.01, 1.07))
        buy_change = float(model.risky_share(high[1]) / model.risky_share(low[1]) - 1.0)
        sell_change = float(model.risky_share(high[0]) / model.risky_share(low[0]) - 1.0)
        assert -0.75 < buy_change < -0.45
        assert abs(sell_change) < 0.03


def test_continuation_residual_is_small(paths):
    assert all(0.0 <= solution.max_residual < 0.05 for solution in paths.values())


def test_truncated_horizon_reproduces_the_early_part_of_the_path():
    """Dates up to tau depend only on the solution at smaller times to maturity."""
    full = solve(1.0, 1.05, MARKET, NODES, STEPS, record_residual=False)
    half = solve(
        1.0, 1.05, MARKET._replace(horizon=MARKET.horizon / 2), NODES, STEPS // 2,
        record_residual=False,
    )
    np.testing.assert_allclose(half.tau, full.tau[: STEPS // 2])
    np.testing.assert_allclose(half.sell_bid, full.sell_bid[: STEPS // 2], equal_nan=True)
    np.testing.assert_allclose(half.buy_bid, full.buy_bid[: STEPS // 2])


def test_single_time_step_has_no_buy_region():
    solution = solve(1.0, 1.05, MARKET._replace(horizon=0.01), 101, 1)
    assert solution.tau.shape == (1,)
    assert np.isposinf(solution.buy_bid[0])


@pytest.mark.parametrize(
    "kwargs",
    [{"risk_aversion": 0.0}, {"theta": 1.0}, {"nodes": 3}, {"steps": 0}],
)
def test_invalid_inputs_are_rejected(kwargs):
    arguments = {"risk_aversion": 1.0, "theta": 1.05, "market": MARKET, "nodes": 101, "steps": 10}
    with pytest.raises(ValueError):
        solve(**{**arguments, **kwargs})


def test_alpha_below_rate_is_rejected():
    with pytest.raises(ValueError):
        solve(1.0, 1.05, MARKET._replace(alpha=0.01), 101, 10)
