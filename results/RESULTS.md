# Spread Comparative Statics in Finite-Horizon Portfolio Choice with Constant Relative Risk Aversion and Consumption

Jintao Li (2026), [arXiv:2612.37101](https://arxiv.org/abs/2612.37101) (q-fin.MF).

All inputs are the model parameters of Sections 9.1-9.4; no market data are used. The
ancillary files of the paper (numerical routines, symbolic script, Supplementary Tables
S1-S7) settle details that the text leaves open.

Verdicts: **reproduced** means within 10% of the paper's value (or within the rounding of
the printed number) with the same sign; **not reproduced** means a difference above 50%, an
opposite sign, or a failed exact count or qualitative statement; **partially reproduced**
otherwise. Full rows are in the `*_comparison.csv` files.

## Constraint-preserving splitting scheme for the bid-normalized double-obstacle problem: implementation and grid-level validation

Setup (Section 9.1): benchmark market alpha=0.10, r=0.02, sigma=0.20, beta=0.03, T=2;
601 nodes on xi in [-4.8, 4.8] with 4,800 backward-Euler steps; coarse grid 301 nodes and
2,400 steps.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Largest sell-boundary change, coarse to fine (theta=1.05, tau=1.5) | 0.0069 | 0.006871 | reproduced |
| Largest buy-boundary change, coarse to fine (theta=1.05, tau=1.5) | 0.0142 | 0.014231 | reproduced |
| Largest interior complementarity residual, fine grid | 0.0012 | 0.001171 | reproduced |

Structural checks at theta=1.05 (`exp1_constraint_checks.csv`):

- The Merton sandwich holds up to 1.24e-4 in adjusted cash-to-stock units.
- No finite buy estimate appears at or before tau_0 = 0.6099 years. The first finite
  estimates are at 0.6113, 0.6138 and 0.6238 years for R = 0.5, 1, 3.

`exp1_refinement_ladder.csv` varies the number of nodes (151, 301, 601, 1201) at 4,800
steps. Successive changes of the boundaries do not follow a consistent order of
convergence. Figure: `exp1_grid_comparison.png`.

## Full-horizon trading-trigger paths and terminal attachment of the buy boundary (Figures 1 and 2)

Setup (Section 9.2): R in {0.5, 1, 3}, theta in {1.01, 1.07}, tau in [0, 2], fine and
coarse grids as above. Figures: `figure1_trigger_paths.png`, `figure2_no_buy_layer.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| First finite buy detection, theta=1.07, R=0.5 (years) | 0.84750 | 0.84750 | reproduced |
| First finite buy detection, theta=1.07, R=1 (years) | 0.85125 | 0.85125 | reproduced |
| First finite buy detection, theta=1.07, R=3 (years) | 0.86625 | 0.86625 | reproduced |
| Largest sell-share difference, coarse vs fine | 0.0412 | 0.041167 | reproduced |
| Largest buy-share difference, coarse vs fine, outside cutoff neighborhoods | 0.0393 | 0.039294 | reproduced |
| 36 sell shares of Supplementary Table S4 (largest absolute difference 0.00005) | S4 | S4 to four decimals | reproduced |
| 36 buy shares of Supplementary Table S4 (largest absolute difference 0.00005) | S4 | S4 to four decimals | reproduced |
| 15 sell triggers read from Figure 1 at theta=1.01 (largest difference 0.065) | figure | within 10% | reproduced |
| 15 buy triggers read from Figure 1 at theta=1.01 (largest difference 0.033) | figure | within 10% | reproduced |
| 14 values of zeta_b read from Figure 2 | figure | within 10% | reproduced |
| zeta_b, R=0.5, tau=1.25, read from Figure 2 | 0.15 | 0.1323 | partially reproduced |

The last row is a two-decimal reading of the figure. Supplementary Table S4 lists 0.132335
for this point, which equals the computed value.

Qualitative statements (`exp2_path_properties.csv`, `exp2_monotonicity.csv`):

- Whenever buying is active, pi_b^ask <= pi_M <= pi_s^bid: **reproduced** (no violation).
  Without an active buy boundary, the computed sell share lies below pi_M by at most 0.0020
  (R=0.5).
- The buy trigger is zero for tau <= tau_0(theta): **reproduced** (no finite estimate
  before the cutoff).
- The orders of Theorem 6.3 (sell for R >= 1, buy for R <= 1): **reproduced**. The largest
  sell-share decrease is 1.3e-10 and there is no buy-share increase.

## Economic magnitude of spread-ratio changes at a fixed horizon tau = 1.5: buy-side compression vs. sell-side plateau (Table 2 and Figure 3)

Setup (Section 9.3): fifteen calibrations on the fine grid. Figures:
`figure3_spread_comparison.png`, `exp3_percentage_changes.png`.

Table 2 (`table2_trigger_endpoints.csv`):

| R | Trigger | theta=1.01 paper / replication | theta=1.07 paper / replication | Verdict |
|---|---|---|---|---|
| 0.5 | sell | 4.772 / 4.772 | 4.805 / 4.805 | reproduced |
| 0.5 | buy | 2.571 / 2.571 | 1.086 / 1.086 | reproduced |
| 1 | sell | 2.083 / 2.083 | 2.083 / 2.083 | reproduced |
| 1 | buy | 1.383 / 1.383 | 0.557 / 0.557 | reproduced |
| 3 | sell | 0.676 / 0.676 | 0.676 / 0.676 | reproduced |
| 3 | buy | 0.463 / 0.463 | 0.183 / 0.183 | reproduced |

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Buy-share compression, R = 0.5 / 1 / 3 (%) | 57.8 / 59.7 / 60.4 | 57.78 / 59.71 / 60.38 | reproduced |
| Sell-share rise, R=0.5 (%) | 0.7 | 0.69 | reproduced |
| Largest Merton-bound discrepancy | 1.24e-4 | 1.24e-4 | reproduced |
| Largest sell-side order departure | 8.66e-11 | 5.22e-11 | partially reproduced |
| Largest buy-side order departure | 0 | 0 | reproduced |
| Largest gap between first finite buy and tau_0 (years) | 0.0205 | 0.02052 | reproduced |
| Dates in the common no-buy layer, each R | 298 | 298 | reproduced |
| Largest sell-ratio difference in that layer | below 9e-12 | 8.70e-12 | reproduced |

The sell-side order departure is floating-point noise. Scaling sigma by 1 + k·1e-15
(`exp3_roundoff_sensitivity.csv`) moves it between 5.4e-11 and 1.02e-10, a range that
contains the paper's value.

Separation (Theorem 8.3, `exp3_separation.csv`): for R=1 the sell boundary at theta=1.05 and
1.07 differs only at the 1e-11 level, so it is on its plateau. For R=0.5 the sell share
rises by 0.69% from theta=1.01 to 1.07. On this grid it is already flat from theta=1.035,
below the threshold e^{0.09} = 1.0942, which the theorem gives as a sufficient condition.
All tested spreads lie below theta_c = 1.1275 and all buy boundaries are finite.

## Randomized robustness screen of the complementary monotonicity directions across 240 parameter draws

Setup (Section 9.4): 240 draws with seed 20260812, spatial grid of 241 nodes on xi in
[-6, 6], time step dt <= 0.4 dxi^2 / (sigma^2/2) with at least 240 steps. Figure:
`exp4_screen_statistics.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Retained draws | 168 | 168 | reproduced |
| Buy-side draws (R > 1) / sell-side draws (R < 1) | 69 / 99 | 69 / 99 | reproduced |
| Largest signed decrease of the buy boundary | -0.00281 | -0.002812 | reproduced |
| Positive sell statistics | 91 | 89 | not reproduced |
| Largest sell statistic | 7.84e-9 | 3.55e-9 | not reproduced |
| Statistics above 1e-8 | 0 | 0 | reproduced |
| Sell maxima in the common no-buy layer / with one buy boundary finite | 9 / 90 | 9 / 90 | reproduced |
| Sell-side horizons with two finite buy boundaries | 43 | 43 | reproduced |

The paper's conclusion holds: no departure from weak monotonicity exceeds 1e-8 and no case
needs refinement. The two sell-side numbers that differ are round-off quantities.
Rerunning the whole screen with sigma scaled by 1 + k·1e-15, k in {-2, ..., 5} without 0
(`exp4_roundoff_sensitivity.csv`), gives 88 to 92 positive statistics and maxima from
1.8e-9 to 8.0e-9. Both ranges contain the paper's values. The retained draws, the buy-side
maximum and the count above 1e-8 do not change. The split of the sell maxima between the
common no-buy layer and dates with one finite buy boundary also varies (8 to 15 draws in
the common layer), so the exact match of 9 / 90 is not robust to round-off.

Draw by draw, `exp4_screen_draws.csv` was compared with the ancillary record
`crra_sharpness_validated_screen.csv`: the retained draws and their parameters coincide, all
69 buy statistics agree within 6e-9, and all 99 sell statistics agree within 8e-9. The dates
of the sell maxima often differ, because the maximum is taken over values at round-off level.

## Symbolic verification of the algebraic identities underlying the marginal comparison, purchase elimination, and barrier constructions

All 30 symbolic checks pass (`exp5_symbolic_checks.csv`, `exp5_metrics.json`):

| Group | Content | Checks passed |
|---|---|---|
| homogeneity | derivative chain (3.7)-(3.9) | 3 / 3 |
| level_marginal | z-derivative of the level equation, power and logarithmic utility | 2 / 2 |
| coupling | decomposition (5.5)-(5.6), B_H identities and the a=0 limit | 7 / 7 |
| remainder_sign | sgn R = sgn gamma (Lemma 5.2) | 8 / 8 |
| barrier | barrier identity (B.2), moving barriers, Hamiltonian cancellation | 6 / 6 |
| purchase_elimination | convex-combination algebra of Theorem 8.1, Step 3 | 4 / 4 |

These checks cover algebra only, not the analytical arguments of the proofs.

## Deviations from the paper

Choices for details that the text of the paper does not specify (values taken from the
ancillary routines `crra_free_boundaries.py`, `search_crra_sharpness.py` and
`refine_sharpness_candidates.py` unless stated otherwise):

- The equation for J in (xi, tau) is not written out. It follows by the chain rule from the
  reduced variational inequality, with q = 1 + J_xi, a = 1 - e^{-xi} and
  k = alpha - r - (1-gamma) sigma^2:
  J_tau = (sigma^2 a^2/2) J_xixi + b (J_xi + 1) + gamma sigma^2 a^2 q^2/2 - C(J, q),
  b = -sigma^2 a^2/2 - k a.
- The Lax-Friedrichs viscosity is the local absolute derivative of the explicit Hamiltonian
  in q. One intervention follows every continuation step.
- The left boundary condition is J_0 = J_1. At the right end J takes the value of a
  bank-only investor with consumption.
- The complementarity residual is min{implicit centrally differenced continuation residual,
  -forward difference of J, backward difference of J + (theta-1)/(e^xi+theta-1)} at interior
  nodes.
- Sell candidates with xi <= xi_min + 0.25 are treated as unresolved.
- Coarse paths are linearly interpolated in tau onto the fine dates.
- The logarithmic bank-only value is the numerical limit gamma -> 0 of the power formula.
- The common no-buy layer is the set of dates tau <= tau_0(1.01).
- Screen: seed 20260812, sampling order, R below one for even draws and above one for odd
  draws, the 241-node grid, the time-step rule and the refinement grids.
- Screen eligibility: the truncation margins are applied to the xi-coordinate of the
  bid-unit boundary on both sides. The ancillary search routine applies them to the
  ask-unit buy boundary for R > 1; the retained buy draws and their statistics agree.
- Screen classification: the locations of the sell maxima and the horizons with two finite
  buy boundaries are classified by the analytical cutoffs log(theta)/(alpha-r), which gives
  the paper's 9 / 90 / 43. Classifying by the computed estimates on the truncated grid gives
  28 / 71 / 36 (`exp4_metrics.json`).

Differences from the paper's results:

- The two sell-side screen statistics and the sell-side order departure of Section 9.3
  differ at the level of floating-point round-off, as the sensitivity tables above show.
- The paper does not state an order of accuracy for the scheme, and the refinement ladder
  shows none.

## Not reproduced

Nothing to report: every figure, table and numerical statistic of Section 9 is computed.
