"""Randomized draws, eligibility filter, verdict rules and symbolic identities."""

import math

import numpy as np
import pytest

from data.generate_synthetic import generate_draws
from src import config, diagnostics, model, reporting, screen, symbolic
from src.solver import BoundaryPaths

MARKET = model.benchmark_market()


def make_paths(risk, theta, sell, buy_bid):
    tau = np.linspace(0.5, 2.0, len(sell))
    return BoundaryPaths(
        risk, theta, MARKET, tau, np.asarray(sell, float), np.asarray(buy_bid, float),
        math.nan, np.zeros(3), np.zeros(3),
    )


def test_draws_are_reproducible_and_inside_the_stated_ranges():
    draws = generate_draws(240)
    assert draws == generate_draws(240)
    for draw in draws:
        market = draw.market
        excess = market.alpha - market.rate
        assert 0.0 <= market.rate <= 0.08 and 0.012 - 1e-12 <= excess <= 0.35 + 1e-12
        assert 0.08 <= market.sigma <= 0.75 and 0.0 <= market.beta <= 0.35
        assert 0.5 <= market.horizon <= 6.0
        if draw.risk_aversion < 1.0:
            assert 1.06 <= draw.theta_high <= 1.45
        else:
            upper = max(1.012, min(1.16, math.exp(0.75 * excess * market.horizon)))
            assert 1.011 <= draw.theta_high <= upper


def test_empty_draw_request_is_rejected():
    with pytest.raises(ValueError):
        generate_draws(0)


def test_sell_statistic_is_the_largest_eligible_increase():
    target = model.merton_ratio(0.5, MARKET)
    low = make_paths(0.5, 1.01, [target - 0.20, target - 0.10, target + 1.0], [np.inf] * 3)
    high = make_paths(0.5, 1.2, [target - 0.21, target - 0.09, target + 2.0], [np.inf] * 3)
    record = screen.tested_statistic(low, high, screen.screen_grid())
    assert record["side"] == "sell"
    assert record["statistic"] == pytest.approx(0.01)
    assert record["eligible_dates"] == 2


def test_buy_statistic_uses_ask_adjusted_boundaries():
    target = model.merton_ratio(3.0, MARKET)
    buy = np.array([target + 1.0, target + 2.0])
    low = make_paths(3.0, 1.01, [0.1, 0.1], buy * 1.01)
    high = make_paths(3.0, 1.10, [0.1, 0.1], (buy + 0.5) * 1.10)
    record = screen.tested_statistic(low, high, screen.screen_grid())
    assert record["side"] == "buy"
    assert record["statistic"] == pytest.approx(-0.5)


def test_draw_without_eligible_dates_is_dropped():
    low = make_paths(3.0, 1.01, [0.1, 0.1], [np.inf, np.inf])
    high = make_paths(3.0, 1.10, [0.1, 0.1], [np.inf, np.inf])
    assert screen.tested_statistic(low, high, screen.screen_grid()) is None


def test_order_violations_require_increasing_spreads():
    low = make_paths(1.0, 1.01, [1.0, 1.0], [2.02, 2.02])
    high = make_paths(1.0, 1.05, [1.1, 0.9], [2.0, 2.31])
    sell, buy = diagnostics.order_violations(low, high)
    assert sell == pytest.approx(0.1)
    assert buy == pytest.approx(2.0 - 2.0 / 1.05)
    with pytest.raises(ValueError):
        diagnostics.order_violations(high, low)


@pytest.mark.parametrize(
    ("measured", "paper", "expected"),
    [
        (1.05, 1.0, reporting.REPRODUCED),
        (1.3, 1.0, reporting.PARTIAL),
        (1.6, 1.0, reporting.NOT_REPRODUCED),
        (-1.0, 1.0, reporting.NOT_REPRODUCED),
        (math.nan, 1.0, reporting.NOT_REPRODUCED),
    ],
)
def test_verdict_thresholds(measured, paper, expected):
    assert reporting.verdict(measured, paper) == expected


def test_count_verdict_requires_an_exact_match():
    assert reporting.count_row("m", "s", 91, 89)["verdict"] == reporting.NOT_REPRODUCED
    assert reporting.count_row("m", "s", 91, 91)["verdict"] == reporting.REPRODUCED


def test_verdict_accepts_the_rounding_of_a_zero():
    assert reporting.verdict(0.0, config.PAPER_BUY_ORDER_VIOLATION) == reporting.REPRODUCED


def test_all_symbolic_identities_hold():
    results = symbolic.run_all_checks()
    assert len(results) >= 25
    assert [result.name for result in results if not result.passed] == []
