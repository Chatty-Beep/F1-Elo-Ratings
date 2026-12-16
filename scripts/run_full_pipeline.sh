#!/usr/bin/env bash
# Run the full F1-Quant-signal pipeline in dependency order.
# Stops on the first failing script.

set -euo pipefail

cd "$(dirname "$0")/.."

export PATH="/c/Users/Admin/miniconda3/envs/f1-quant:/c/Users/Admin/miniconda3/envs/f1-quant/Scripts:/c/Users/Admin/miniconda3/envs/f1-quant/Library/bin:/c/Users/Admin/miniconda3/envs/f1-quant/Library/mingw-w64/bin:$PATH"

# Force UTF-8 so scripts that print unicode (e.g. the U+2212 minus in 68's
# calibration report) don't crash when stdout is redirected to a log file —
# Windows otherwise defaults file streams to cp1252. (added 2026-06-25)
export PYTHONUTF8=1
# conda MKL (libiomp5md) and torch (libomp) both link OpenMP on Windows;
# this is the documented workaround and is required for any GPU script.
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONIOENCODING=utf-8

mkdir -p data/interim/run_logs

run() {
    local name="$1"
    local log="data/interim/run_logs/$(basename "$name" .py).log"
    echo ""
    echo "===================================="
    echo "Running $name"
    echo "Log: $log"
    echo "===================================="
    if python -u "$name" > "$log" 2>&1; then
        tail -n 10 "$log"
        echo "[OK] $name"
    else
        echo "[FAIL] $name — last 40 lines of $log:"
        tail -n 40 "$log"
        exit 1
    fi
}

# Stage 0: Plackett-Luce full-field skill ratings (Phase 1). Reads raw
# race_results directly, writes pl_elo_driver.csv. MUST run before script 03,
# whose add_pl_features merges pl_skill_pre into the dataset. Previously this
# was run only manually, so pl_elo_driver.csv went stale and pl_skill_pre was
# undercovered for newly-ingested events (e.g. 2026 R4-7 missing entirely).
# (wired into pipeline 2026-06-25)
run scripts/48_build_pl_elo.py

# Stage 1: processed dataset
run scripts/03_build_processed_dataset.py

# Stage 2: pairwise priors (used by calibrators + stacker)
run scripts/07_pairwise_context_walkforward.py
run scripts/08_pairwise_priors_walkforward.py
run scripts/09_pairwise_conditioned_priors_walkforward.py

# Stage 3: ELO features (needed before elo walkforwards)
run scripts/12_build_expanding_elo_features.py
run scripts/13_pairwise_elo_walkforward.py

# Stage 4: margin ELO
run scripts/16_build_margin_elo_features.py
run scripts/17_pairwise_margin_elo_walkforward.py

# Stage 5: prior calibration
run scripts/11_calibrate_pairwise_prior_model.py

# Stage 6: strict race prior (+ tuning)
run scripts/21_calibrate_strict_race_prior.py
run scripts/22_tune_strict_race_prior.py

# Stage 7: stacking + experience-aware
run scripts/14_stack_best_models.py
run scripts/15_experience_aware_stack.py

# Stage 8: other variants
run scripts/18_pairwise_weather_priors_walkforward.py
run scripts/19_pairwise_prior_with_confidence_walkforward.py
run scripts/20_pairwise_decayed_prior_walkforward.py
run scripts/10_blend_pairwise_models.py

# Stage 9: field ELO path (needs race_results)
run scripts/24_build_field_elo.py
run scripts/25_compute_overtaking_features.py
run scripts/26_integrated_field_model.py
run scripts/31_experience_gated_field_elo.py

# Stage 10: orthogonal-signal models + GBM + interactions + multistack
# (need to run BEFORE evaluation so they get included in bootstrap_ci/calibration_audit)
run scripts/33_pairwise_orthogonal_signals.py
run scripts/34_orthogonal_ensemble.py
run scripts/35_pairwise_gbm.py
run scripts/36_pairwise_interactions.py
run scripts/37_multi_stack.py
run scripts/39_calibrate_multistack.py
run scripts/40_regime_calibration.py
run scripts/41_regime_stack.py
run scripts/42_simple_average.py
# Regime-aware quali shrinkage — consumes avg_quali_best_preds.csv (must run
# after 42), emits regime_quali_best_preds.csv tracked by the OOS evaluator.
run scripts/74_regime_aware_quali.py
run scripts/47_grid_prediction.py

# Stage 11: evaluation suite
run scripts/27_evaluation_audit.py
run scripts/28_bootstrap_ci.py
run scripts/29_calibration_audit.py
run scripts/30_conditional_analysis.py
run scripts/32_conformal_prediction.py
run scripts/56_conformal_grid.py
run scripts/57_cqr_grid.py
# removed 2026-12-05: betting/Kelly dropped from the deliverable (in-sample selection); see CLOSING_POINT.md
# run scripts/59_calibration_aware_roi.py
run scripts/68_outright_calibration.py
run scripts/69_h2h_calibration.py
run scripts/70_calibration_oos_validation.py
run scripts/71_platt_vs_isotonic.py
run scripts/72_calibration_stability.py

# Stage 13: live artefacts (next-race CLI + static HTML race card)
run scripts/55_predict_next_race.py
run scripts/60_render_race_card.py

# Stage 12: symmetry invariant test
run scripts/test_pairwise_symmetry.py

echo ""
echo "===================================="
echo "Full pipeline completed successfully."
echo "===================================="
