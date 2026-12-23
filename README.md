# Spread Comparative Statics in Finite-Horizon Portfolio Choice with Constant Relative Risk Aversion and Consumption

Jintao Li (2026), [arXiv:2612.37101](https://arxiv.org/abs/2612.37101) (q-fin.MF).

Replication of the numerical study (Section 9) and of the algebraic identities behind the
comparison and barrier proofs. The problem is a finite-horizon CRRA investment-consumption
problem with proportional transaction costs, reduced to the spread ratio
theta = (1+lambda)/(1-mu) and solved as a double-obstacle problem by a constraint-preserving
splitting scheme (Section 9.1). All inputs are model parameters; no market data are used.

Findings and the comparison with the paper are in `results/RESULTS.md`.

## Layout

- `src/` model, splitting scheme, solver, diagnostics, screen, symbolic checks, plots, parameters
- `data/generate_synthetic.py` parameter draws of the randomized screen
- `exp/` one script per experiment
- `tests/` pytest suite
- `results/` tables, metrics, figures and `RESULTS.md`

## Setup

Python 3.12 with the pinned library versions. Some statistics of Sections 9.3 and 9.4 are at
floating-point round-off level and can change with other versions or platforms.

```
pip install -r requirements.txt
```

## Run

```
python -m pytest
python -m exp.exp1_grid_validation        # Section 9.1: grid validation
python -m exp.exp2_trigger_paths          # Section 9.2: trigger paths, Figures 1-2
python -m exp.exp3_spread_magnitude       # Section 9.3: Table 2, Figure 3
python -m exp.exp4_randomized_screen      # Section 9.4: 240-draw screen
python -m exp.exp5_symbolic_identities    # identities of Sections 3, 5 and Appendix B
```

`bash reproduce.sh` runs the tests and all experiments.
