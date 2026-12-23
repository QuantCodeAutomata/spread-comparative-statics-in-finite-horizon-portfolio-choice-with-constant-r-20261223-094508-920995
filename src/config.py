"""Experiment parameters.

Section references are to Li (2026), "Spread Comparative Statics in Finite-Horizon
Portfolio Choice with Constant Relative Risk Aversion and Consumption".
"""

from pathlib import Path

# Output --------------------------------------------------------------------
# Directory for aggregate tables and figures.
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Benchmark market (Section 9, numerical parameters) ------------------------
# Expected stock return alpha, per year (Section 9).
ALPHA = 0.10
# Bank rate r, per year (Section 9).
RATE = 0.02
# Stock volatility sigma, per sqrt(year) (Section 9).
SIGMA = 0.20
# Subjective discount rate beta, per year (Section 9).
BETA = 0.03
# Investment horizon T, years (Section 9).
HORIZON = 2.0
# Relative risk aversion values R, dimensionless (Section 9).
RISK_AVERSIONS = (0.5, 1.0, 3.0)
# Spread ratios theta = (1+lambda)/(1-mu) of the fixed-horizon study (Section 9.3).
SPREAD_RATIOS = (1.01, 1.02, 1.035, 1.05, 1.07)
# Spread ratios of the full-horizon trigger paths (Section 9.2).
PATH_SPREAD_RATIOS = (1.01, 1.07)
# Spread ratio of the compactified buy-boundary figure (Section 9.2).
ENDPOINT_SPREAD_RATIO = 1.07
# Fixed time to maturity of Table 2 and Figure 3, years (Section 9.3).
EVALUATION_TAU = 1.5
# Spread ratio of the grid-refinement check (Section 9.1).
VALIDATION_SPREAD_RATIO = 1.05

# Grid of the splitting scheme (Section 9.1) --------------------------------
# Left and right truncation points of xi = log(1+z) (Section 9.1).
XI_MIN = -4.8
XI_MAX = 4.8
# Spatial nodes and backward-Euler steps over [0, T] of the benchmark grid (Section 9.1).
FINE_NODES = 601
FINE_STEPS = 4800
# Coarse grid of the refinement check (Section 9.1).
COARSE_NODES = 301
COARSE_STEPS = 2400
# Buy candidates with xi >= XI_MAX - margin (= 4.45 on the benchmark grid) are unresolved (Section 9.1).
BUY_UNRESOLVED_MARGIN = 0.35
# Sell candidates with xi <= XI_MIN + margin are unresolved; not specified in the paper
# (value of the ancillary routine crra_free_boundaries.py).
SELL_UNRESOLVED_MARGIN = 0.25
# Finite-difference step in gamma for the logarithmic bank-only value; numerical constant.
LOG_UTILITY_GAMMA_STEP = 1.0e-6
# |gamma| below this is treated as logarithmic utility; numerical constant.
LOG_UTILITY_TOLERANCE = 1.0e-10

# Trading-trigger paths (Section 9.2) ---------------------------------------
# Half-width in years excluded around each last-buy cutoff in the buy-share comparison (Section 9.2).
CUTOFF_EXCLUSION = 0.06
# Times to maturity, years, at which path values are tabulated (Section 9.2).
PATH_TABLE_TAUS = (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0)
# zeta_b at theta = 1.07: (tau in years, value at R = 0.5, 1, 3); approximate, Section 9.2, Figure 2.
PAPER_ZETA_VALUES = (
    (1.0, 0.58, 0.78, 0.92),
    (1.25, 0.15, 0.57, 0.86),
    (1.5, -0.08, 0.44, 0.82),
    (1.75, -0.20, 0.37, 0.80),
    (2.0, -0.29, 0.32, 0.78),
)
# Times to maturity of the approximate trigger values at theta = 1.01, years (Section 9.2, Figure 1).
PAPER_TRIGGER_TAUS = (0.0, 0.5, 1.0, 1.5, 2.0)
# (R, sell shares, buy shares) at those times; dimensionless, Section 9.2, Figure 1.
PAPER_TRIGGER_VALUES = (
    (0.5, (4.0, 4.55, 4.7, 4.8, 4.9), (0.0, 2.3, 2.5, 2.6, 2.6)),
    (1.0, (2.05, 2.08, 2.1, 2.1, 2.1), (0.0, 1.2, 1.3, 1.4, 1.4)),
    (3.0, (0.67, 0.67, 0.67, 0.67, 0.67), (0.0, 0.40, 0.44, 0.46, 0.48)),
)

# Randomized screen (Section 9.4) -------------------------------------------
# Number of parameter draws (Section 9.4).
SCREEN_DRAWS = 240
# Random seed; the paper does not specify it (value of the ancillary script search_crra_sharpness.py).
SCREEN_SEED = 20260812
# Relative risk aversions below and above one (Section 9.4).
SCREEN_RISK_BELOW = (0.10, 0.25, 0.50, 0.75, 0.90)
SCREEN_RISK_ABOVE = (1.10, 1.50, 2.0, 3.0, 5.0, 10.0)
# Uniform ranges of r, sigma, beta, T and log-uniform range of m = alpha - r (Section 9.4).
SCREEN_RATE_RANGE = (0.0, 0.08)
SCREEN_EXCESS_RANGE = (0.012, 0.35)
SCREEN_SIGMA_RANGE = (0.08, 0.75)
SCREEN_BETA_RANGE = (0.0, 0.35)
SCREEN_HORIZON_RANGE = (0.5, 6.0)
# Lower spread ratio theta_1 (Section 9.4).
SCREEN_THETA_LOW = 1.01
# Uniform range of theta_2 when R < 1 (Section 9.4).
SCREEN_THETA_BELOW_RANGE = (1.06, 1.45)
# theta_2 ~ U[1.011, max(1.012, min(1.16, exp(0.75 m T)))] when R > 1 (Section 9.4).
SCREEN_THETA_ABOVE_LOW = 1.011
SCREEN_THETA_ABOVE_FLOOR = 1.012
SCREEN_THETA_ABOVE_CAP = 1.16
SCREEN_THETA_ABOVE_EXPONENT = 0.75
# Screening grid; not specified in the paper (values of search_crra_sharpness.py).
SCREEN_NODES = 241
SCREEN_XI_MIN = -6.0
SCREEN_XI_MAX = 6.0
# Time step bound dt <= CFL * dxi^2 / (sigma^2/2) and minimum step count (search_crra_sharpness.py).
SCREEN_CFL = 0.40
SCREEN_MIN_STEPS = 240
# Eligible dates satisfy tau >= fraction * T (Section 9.4).
SCREEN_MIN_TAU_FRACTION = 0.02
# Tolerance of the one-sided Merton bound, adjusted cash-to-stock units (Section 9.4).
SCREEN_MERTON_TOLERANCE = 1.0e-10
# Sell statistics above this threshold are re-solved on finer grids (Section 9.4).
REFINEMENT_THRESHOLD = 1.0e-8
# Number of largest cases re-solved (Section 9.4).
REFINEMENT_TOP = 3
# Refinement grids (nodes, xi_min, xi_max); not specified in the paper
# (values of the ancillary script refine_sharpness_candidates.py).
REFINEMENT_GRIDS = ((481, -6.0, 6.0), (721, -7.0, 7.0))
REFINEMENT_CFL = 0.30
REFINEMENT_MIN_STEPS = 1200
# Worker processes of the screen; numerical constant.
SCREEN_WORKERS = 4
# Relative perturbations of sigma, in units of the last-digit scale below, used to measure the
# floating-point sensitivity of statistics of order 1e-9 (not specified in the paper).
ROUNDOFF_PERTURBATIONS = (-2, -1, 1, 2, 3, 4, 5)
ROUNDOFF_SCALE = 1.0e-15

# Values reported in the paper ----------------------------------------------
# Largest coarse-to-fine boundary changes at theta=1.05, tau=1.5 (Section 9.1).
PAPER_SELL_GRID_CHANGE = 0.0069
PAPER_BUY_GRID_CHANGE = 0.0142
# Largest interior complementarity residual on the fine grid (Section 9.1).
PAPER_MAX_RESIDUAL = 1.2e-3
# Table 2: (R, theta) -> (sell share, buy share) at tau = 1.5.
PAPER_TABLE2 = (
    (0.5, 1.01, 4.772, 2.571),
    (0.5, 1.07, 4.805, 1.086),
    (1.0, 1.01, 2.083, 1.383),
    (1.0, 1.07, 2.083, 0.557),
    (3.0, 1.01, 0.676, 0.463),
    (3.0, 1.07, 0.676, 0.183),
)
# Buy-share compression in percent from theta=1.01 to 1.07, by R (Section 9.3).
PAPER_BUY_COMPRESSION_PCT = ((0.5, 57.8), (1.0, 59.7), (3.0, 60.4))
# Sell-share rise in percent for R = 0.5 (Section 9.3).
PAPER_SELL_RISE_PCT_R05 = 0.7
# Diagnostics of Section 9.3.
PAPER_MERTON_VIOLATION = 1.24e-4
PAPER_SELL_ORDER_VIOLATION = 8.66e-11
PAPER_BUY_ORDER_VIOLATION = 0.0
PAPER_LAST_BUY_GAP = 0.0205
PAPER_NO_BUY_DATES = 298
PAPER_NO_BUY_SELL_DIFFERENCE = 9.0e-12
# First finite buy detection at theta=1.07, years, by R (Section 9.2).
PAPER_FIRST_FINITE_TAU = ((0.5, 0.84750), (1.0, 0.85125), (3.0, 0.86625))
# Fine-versus-coarse share differences over the full horizon (Section 9.2).
PAPER_PATH_SELL_DIFFERENCE = 0.0412
PAPER_PATH_BUY_DIFFERENCE = 0.0393
# Randomized-screen statistics (Section 9.4).
PAPER_SCREEN_RETAINED = 168
PAPER_SCREEN_BUY_DRAWS = 69
PAPER_SCREEN_BUY_MAXIMUM = -0.00281
PAPER_SCREEN_SELL_DRAWS = 99
PAPER_SCREEN_SELL_POSITIVE = 91
PAPER_SCREEN_SELL_MAXIMUM = 7.84e-9
PAPER_SCREEN_SELL_COMMON_LAYER = 9
PAPER_SCREEN_SELL_MIXED = 90
PAPER_SCREEN_SELL_TWO_FINITE = 43
# Supplementary Table S4: (R, theta, tau, sell share, buy share).
PAPER_PATH_VALUES = (
    (0.5, 1.01, 0.5, 4.5338, 2.2888),
    (0.5, 1.01, 1.0, 4.678, 2.4794),
    (0.5, 1.01, 1.25, 4.7412, 2.5447),
    (0.5, 1.01, 1.5, 4.7722, 2.5713),
    (0.5, 1.01, 1.75, 4.821, 2.5966),
    (0.5, 1.01, 2.0, 4.8346, 2.6326),
    (0.5, 1.07, 0.5, 4.5338, 0.0),
    (0.5, 1.07, 1.0, 4.679, 0.4429),
    (0.5, 1.07, 1.25, 4.7467, 0.8677),
    (0.5, 1.07, 1.5, 4.8052, 1.0857),
    (0.5, 1.07, 1.75, 4.8349, 1.2049),
    (0.5, 1.07, 2.0, 4.9001, 1.2971),
    (1.0, 1.01, 0.5, 2.0663, 1.2189),
    (1.0, 1.01, 1.0, 2.0701, 1.3194),
    (1.0, 1.01, 1.25, 2.0707, 1.3613),
    (1.0, 1.01, 1.5, 2.0828, 1.3832),
    (1.0, 1.01, 1.75, 2.0988, 1.4052),
    (1.0, 1.01, 2.0, 2.1018, 1.4275),
    (1.0, 1.07, 0.5, 2.0663, 0.0),
    (1.0, 1.07, 1.0, 2.0701, 0.2195),
    (1.0, 1.07, 1.25, 2.0707, 0.4352),
    (1.0, 1.07, 1.5, 2.0828, 0.5573),
    (1.0, 1.07, 1.75, 2.0988, 0.6303),
    (1.0, 1.07, 2.0, 2.1018, 0.6805),
    (3.0, 1.01, 0.5, 0.6753, 0.4074),
    (3.0, 1.01, 1.0, 0.6755, 0.4413),
    (3.0, 1.01, 1.25, 0.6755, 0.4554),
    (3.0, 1.01, 1.5, 0.6755, 0.4628),
    (3.0, 1.01, 1.75, 0.6756, 0.4703),
    (3.0, 1.01, 2.0, 0.6756, 0.4779),
    (3.0, 1.07, 0.5, 0.6753, 0.0),
    (3.0, 1.07, 1.0, 0.6755, 0.0728),
    (3.0, 1.07, 1.25, 0.6755, 0.1425),
    (3.0, 1.07, 1.5, 0.6755, 0.1834),
    (3.0, 1.07, 1.75, 0.6756, 0.2081),
    (3.0, 1.07, 2.0, 0.6756, 0.2252),
)
# Verdict thresholds: relative difference counted as reproduced and as material.
VERDICT_TOLERANCE = 0.10
VERDICT_MATERIAL = 0.50
# Rounding half-units of the printed Table 2 shares and of Supplementary Table S4 values.
TABLE2_ROUNDING = 5.0e-4
PATH_VALUE_ROUNDING = 5.0e-5
# Rounding half-unit of the two-decimal values of Figures 1 and 2.
FIGURE_ROUNDING = 5.0e-3
# Spatial node counts of the refinement ladder at FINE_STEPS; not specified in the paper.
REFINEMENT_LADDER_NODES = (151, 301, 601, 1201)
