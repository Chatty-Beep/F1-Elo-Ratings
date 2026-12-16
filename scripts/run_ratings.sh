#!/usr/bin/env bash
# Build and validate the full driver-vs-car rating system (Phase 6) in one
# command. Standalone from run_full_pipeline.sh — these read raw quali/race
# data and the existing model outputs, and produce the rating artefacts +
# validation reports. Stops on the first failing script.
#
# NOTE: manual entry point (no other script invokes it); see RATINGS.md.
# Outputs (data/processed/): driver_skill_ratings.csv, car_perf_ratings.csv,
#   overall_driver_ratings.csv, rating_crossmethod.csv, car_anchor_crosscheck.csv,
#   bayesian_driver_ratings.csv, bayesian_car_ratings.csv, and the validation
#   CSVs (decomp_oos_validation, rating_robustness, driver_move_transfer,
#   regime_robust_blend, rating_predictive_value). See RATINGS.md.

set -euo pipefail
cd "$(dirname "$0")/.."

export PATH="/c/Users/Admin/miniconda3/envs/f1-quant:/c/Users/Admin/miniconda3/envs/f1-quant/Scripts:/c/Users/Admin/miniconda3/envs/f1-quant/Library/bin:/c/Users/Admin/miniconda3/envs/f1-quant/Library/mingw-w64/bin:$PATH"
export PYTHONUTF8=1
# conda MKL (libiomp5md) and torch (libomp) both link OpenMP on Windows;
# this is the documented workaround and is required for any GPU script.
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONIOENCODING=utf-8

mkdir -p data/interim/run_logs

run() {
    local name="$1"
    local log="data/interim/run_logs/$(basename "$name" .py).log"
    echo "==== $name ===="
    if python -u "$name" > "$log" 2>&1; then
        echo "[OK] $name"
    else
        echo "[FAIL] $name — last 30 lines:"; tail -n 30 "$log"; exit 1
    fi
}

# Core decomposition first (everything else imports / consumes its outputs)
run scripts/75_driver_car_decomposition.py
# Validation + extensions (76/81 import 75; 79 consumes 75+77 outputs)
run scripts/76_decomp_oos_validation.py
run scripts/77_racepace_car_anchor.py
run scripts/78_regime_robust_blend.py
run scripts/79_overall_driver_rating.py
run scripts/80_rating_robustness.py
run scripts/81_driver_move_transfer.py
run scripts/82_bayesian_decomposition.py
run scripts/83_rating_predictive_value.py
# Final consolidated rating list (headline numbers computed live from 123 + 130 artifacts;
# needs scripts/130 to have been run on the current data, else it fails loudly)
run scripts/117_final_ratings.py

echo ""
echo "===================================="
echo "Rating system built + validated. See RATINGS.md."
echo "===================================="
