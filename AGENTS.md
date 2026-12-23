# Guide to this repository

Replication of Section 9 and of the algebraic identities of J. Li (2026), "Spread
Comparative Statics in Finite-Horizon Portfolio Choice with Constant Relative Risk Aversion
and Consumption", arXiv:2612.37101.

## Layout

- `src/config.py` all parameters and the values reported in the paper
- `src/model.py` market, cutoffs, Merton ratios, share conversions, bank-only value
- `src/scheme.py` continuation substep, intervention operator, complementarity residual
- `src/solver.py` time loop and free-boundary extraction
- `src/diagnostics.py` comparative-static and accuracy checks (Sections 9.1-9.3)
- `src/screen.py` randomized screen (Section 9.4)
- `src/symbolic.py` SymPy checks of the identities
- `src/reporting.py`, `src/plots.py` tables, verdicts and figures
- `data/generate_synthetic.py` parameter draws of the screen
- `exp/` one script per experiment
- `tests/` pytest suite
- `results/` aggregate tables, metrics, figures and `RESULTS.md`

## Commands

Run everything from the repository root.

```
pip install -r requirements.txt
python -m pytest
python -m exp.exp1_grid_validation
python -m exp.exp2_trigger_paths
python -m exp.exp3_spread_magnitude
python -m exp.exp4_randomized_screen
python -m exp.exp5_symbolic_identities
```

These commands run the full configuration of the paper. No market data and no API keys are
needed, so no test is marked `market_data` and `python -m pytest -m "not market_data"` runs
the whole suite.

## Conventions

- Parameters live only in `src/config.py`, each with its meaning, unit and source.
- Random draws are generated only in `data/`.
- Unit tests use small grids; they check properties of the model, not the paper's numbers.
- A rerun overwrites the files in `results/`. The numbers and verdicts in
  `results/RESULTS.md` are maintained by hand and must be checked against the new files.
