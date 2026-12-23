#!/usr/bin/env bash
# Runs the tests and every experiment from the repository root.
set -e
cd "$(dirname "$0")"
python -m pytest
python -m exp.exp1_grid_validation
python -m exp.exp2_trigger_paths
python -m exp.exp3_spread_magnitude
python -m exp.exp4_randomized_screen
python -m exp.exp5_symbolic_identities
