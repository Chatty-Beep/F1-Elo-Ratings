#!/usr/bin/env bash
# Build + validate the multi-dimensional driver/car Elo system end to end.
# Standalone from run_full_pipeline.sh. See DRIVER_AXES.md for what each axis
# is, which ones are VALIDATED (telemetry, speed) and which are
# DESCRIPTIVE-ONLY (tire, defense/attack, track conditioning).
#
# The two extraction steps read the FastF1 cache (no downloads) and skip any
# season already extracted, so re-runs are cheap.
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
    if python -u "$name" > "$log" 2>&1; then echo "[OK] $name"
    else echo "[FAIL] $name — last 30 lines:"; tail -n 30 "$log"; exit 1; fi
}

# --- 1. extraction from the FastF1 cache (idempotent, skips existing seasons)
run scripts/91_extract_racecraft_laps.py      # per-lap defensive duels
run scripts/102_extract_telemetry_skill.py    # ~10Hz car telemetry metrics

# --- 2. driver axes
run scripts/94_build_speed_elo.py
run scripts/95_build_attack_elo.py            # first cut; superseded by 103,
run scripts/96_build_defense_elo.py           #   retained: feeds 100's profile
run scripts/97_build_tire_elo.py
run scripts/104_build_telemetry_elo.py        # needs 102
run scripts/103_build_racecraft_duel_elo.py   # coupled defense-vs-attack duels

# --- 3. car axes + assembled fingerprint
run scripts/99_build_car_elo.py               # overall + per-sector
run scripts/100_assemble_axis_profiles.py

# --- 4. validation (script 101 is superseded by 105 and no longer run)
run scripts/105_validate_full_axis_system.py  # incremental-forecasting gate
run scripts/106_track_conditioned_skill.py    # track archetype specialism
run scripts/107_per_axis_significance.py      # per-axis self-prediction (raw)
run scripts/108_rigorous_validation.py        # rolling-origin CV + cluster bootstrap + BH-FDR
                                              #   ^ the defensible numbers; 107 is the loose version
run scripts/123_headline_reproduction.py      # headline: teammate Elo vs persistence
                                              #   (McNemar + cluster test + dyadic bootstrap)

echo ""
echo "===================================="
echo "Multi-axis Elo built + validated. See DRIVER_AXES.md."
echo "===================================="
