#!/usr/bin/env bash
# Verification and audit suite — the 2026-09-11 independent audit, made rerunnable.
#
# WHY THIS EXISTS. Every script below was written during the audit and then left
# orphaned from both run_full_pipeline.sh and run_axis_elo.sh. That is the exact
# defect the audit itself found for the headline result (which no saved script
# could regenerate until scripts/123). It was then reproduced seven times over.
# These are the checks that keep the project's published claims honest; if they
# cannot be rerun on demand they will silently rot.
#
# Deliberately SEPARATE from run_full_pipeline.sh: these consume pipeline
# artifacts and write only audit outputs. They never feed the serving path, so
# they must not gate a pipeline run. Run after the pipeline, or any time a
# published claim is questioned.
#
# Usage:  bash scripts/run_audits.sh [--quick]
#         --quick  skip the long ones (129 ~4 min, 124_kss ~7 min)

set -euo pipefail
cd "$(dirname "$0")/.."

# Canonical environment — must match run_full_pipeline.sh:9-18 or numbers drift.
export PATH="/c/Users/Admin/miniconda3/envs/f1-quant:/c/Users/Admin/miniconda3/envs/f1-quant/Scripts:/c/Users/Admin/miniconda3/envs/f1-quant/Library/bin:/c/Users/Admin/miniconda3/envs/f1-quant/Library/mingw-w64/bin:$PATH"
export PYTHONUTF8=1
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONIOENCODING=utf-8

QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1

mkdir -p data/interim/audit_logs

run() {
    local name="$1" note="$2"
    local log="data/interim/audit_logs/$(basename "$name" .py).log"
    echo ""
    echo "--- $name"
    echo "    $note"
    if python -u "$name" > "$log" 2>&1; then
        echo "    OK  -> $log"
    else
        echo "    FAILED (exit $?) -> $log"
        tail -15 "$log"
        exit 1
    fi
}

echo "=== Verification: does the headline still reproduce? ==="
run scripts/123_headline_reproduction.py \
    "Rebuilds the teammate pair-event table and re-scores the headline. Prints EVERY test, including the ones that fail (two-sided cluster, dyadic bootstrap)."

echo ""
echo "=== Audits of published claims ==="
run scripts/121_predictability_ceiling.py \
    "The 67.1% ceiling. Audited 2026-09-11: conclusion holds, two supporting arguments did not."
run scripts/125_ridge_uncertainty_audit.py \
    "Why script 82's Bayesian intervals (1.365pp) are wider than the event bootstrap (0.669pp). Posterior-vs-sampling, not a coding mismatch."
run scripts/126_regime_probability_audit.py \
    "Freezes the script-74 regime contract (s_min=0.6, K=24) and scores it. Note the dyadic CI crosses zero."

if [ "$QUICK" = 0 ]; then
    echo ""
    echo "=== Long-running (skip with --quick) ==="
    run scripts/124_kss_leave_out_decomposition.py \
        "KSS leave-out variance decomposition (~7 min). Authoritative for driver/car variance claims; the pooled 74-80/20-26 split is RETIRED as era-dependent."
    run scripts/129_cycle_closure_test.py \
        "Cycle-closure test of additivity (~4 min). Rejects at p=0.0001. EXPLORATORY, not confirmatory."
fi

echo ""
echo "=== One-off challenger benchmarks (not run by default) ==="
echo "    scripts/127_additive_laplacian_benchmark.py  — lost to Elo (67.76% vs 70.27%)"
echo "    scripts/128_driver_season_challenger.py      — lost to Elo (68.53% vs 70.27%)"
echo "    Both rejected 2026-09-11. Rerun manually only if reconsidering them."
echo ""
echo "All audits passed. Logs in data/interim/audit_logs/"
