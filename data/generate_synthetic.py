"""Synthetic parameter draws of the randomized screen (Section 9.4)."""

import math

import numpy as np

from src import config
from src.model import Market, ScreenDraw


def generate_draws(
    count: int = config.SCREEN_DRAWS, seed: int = config.SCREEN_SEED
) -> list[ScreenDraw]:
    """Draw r, m (log-uniform), sigma, beta, T, R and theta_2 with a fixed seed.

    R alternates between the values below one (even draws) and above one (odd draws);
    the sampling order follows the ancillary script search_crra_sharpness.py.
    """
    if count < 1:
        raise ValueError("At least one draw is required.")
    rng = np.random.default_rng(seed)
    below = np.array(config.SCREEN_RISK_BELOW)
    above = np.array(config.SCREEN_RISK_ABOVE)
    low_log, high_log = (math.log(value) for value in config.SCREEN_EXCESS_RANGE)
    draws: list[ScreenDraw] = []
    for index in range(count):
        rate = float(rng.uniform(*config.SCREEN_RATE_RANGE))
        excess = float(np.exp(rng.uniform(low_log, high_log)))
        sigma = float(rng.uniform(*config.SCREEN_SIGMA_RANGE))
        beta = float(rng.uniform(*config.SCREEN_BETA_RANGE))
        horizon = float(rng.uniform(*config.SCREEN_HORIZON_RANGE))
        risk = float(rng.choice(below) if index % 2 == 0 else rng.choice(above))
        if risk < 1.0:
            theta_high = float(rng.uniform(*config.SCREEN_THETA_BELOW_RANGE))
        else:
            upper = max(
                config.SCREEN_THETA_ABOVE_FLOOR,
                min(
                    config.SCREEN_THETA_ABOVE_CAP,
                    math.exp(config.SCREEN_THETA_ABOVE_EXPONENT * excess * horizon),
                ),
            )
            theta_high = float(rng.uniform(config.SCREEN_THETA_ABOVE_LOW, upper))
        market = Market(rate + excess, rate, sigma, beta, horizon)
        draws.append(ScreenDraw(index, risk, theta_high, market))
    return draws
