"""
Script 27 — Evaluation audit with correct effective N.

KEY FINDING from analysis: symmetric pairwise rows (A→B and B→A) have IDENTICAL
individual loss contributions, so point metrics (log-loss, Brier, accuracy) are
numerically identical on symmetric vs unique datasets.  The inflation is only in
the apparent N (730 vs 365), which makes naive SE estimates over-confident by √2.

This script:
  1. Confirms symmetry holds for every saved prediction file.
  2. Recomputes all metrics on deduped unique matchups.
  3. Adds three baselines: null (0.5), last-result, season win-rate.
  4. Computes Brier Skill Score vs null.
  5. Saves data/processed/eval_audit.csv.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.config import PROCESSED_DIR
from src.evaluation.metrics import (
    normalise, dedup, compute_metrics, null_baseline,
    last_result_baseline, season_winrate_baseline, EPS,
)

# ---------------------------------------------------------------------------
# Model registry  —  (label, filename, task)
# ---------------------------------------------------------------------------
MODELS = [
    # --- QUALI ---
    ("quali_pairwise_prior",      "pairwise_quali_priors_preds.csv",              "quali"),
    ("quali_calib_prior",         "calibrated_pairwise_quali_prior_preds.csv",    "quali"),
    ("quali_h2h_elo",             "elo_pairwise_quali_best_preds.csv",            "quali"),
    ("quali_margin_elo",          "margin_elo_pairwise_quali_best_preds.csv",     "quali"),
    ("quali_decayed_prior",       "decayed_prior_quali_global_plus_decayed_preds.csv", "quali"),
    ("quali_experience_stack",    "experience_stack_quali_preds.csv",             "quali"),
    ("quali_field_model",         "field_model_quali_best_preds.csv",             "quali"),
    # --- RACE ---
    ("race_pairwise_prior",       "pairwise_race_priors_preds.csv",               "race"),
    ("race_tuned_prior",          "strict_race_prior_tuned_best_preds.csv",       "race"),
    ("race_h2h_elo",              "elo_pairwise_race_best_preds.csv",             "race"),
    ("race_margin_elo",           "margin_elo_pairwise_race_best_preds.csv",      "race"),
    ("race_decayed_prior",        "decayed_prior_race_global_plus_decayed_preds.csv", "race"),
    ("race_experience_stack",     "experience_stack_race_preds.csv",              "race"),
    ("race_field_model",          "field_model_race_best_preds.csv",              "race"),
]

NULL_LOG_LOSS = np.log(2)       # 0.6931
NULL_BRIER    = 0.25


def brier_skill_score(brier: float) -> float:
    return 1.0 - brier / NULL_BRIER


def log_loss_skill_score(ll: float) -> float:
    return 1.0 - ll / NULL_LOG_LOSS


def check_symmetry(df: pd.DataFrame, prob_col: str, tgt_col: str, label: str) -> float:
    """
    For each canonical (driver_a < driver_b) row, find its mirror and verify
    p_ab + p_ba == 1.  Returns max absolute asymmetry.
    """
    df = df.copy()
    key = ["season", "round", "team"]

    ab = df[df["driver_a"] < df["driver_b"]][
        key + ["driver_a", "driver_b", prob_col]
    ].copy()
    ba = df[df["driver_a"] > df["driver_b"]][
        key + ["driver_a", "driver_b", prob_col]
    ].rename(columns={"driver_a": "driver_b", "driver_b": "driver_a", prob_col: "p_ba"})

    merged = ab.merge(ba, on=key + ["driver_a", "driver_b"], how="inner")
    if merged.empty:
        return np.nan
    asymmetry = (merged[prob_col] + merged["p_ba"] - 1.0).abs().max()
    return float(asymmetry)


def load_and_eval(label, fname, task):
    path = PROCESSED_DIR / fname
    if not path.exists():
        print(f"  SKIP (not found): {fname}")
        return None

    try:
        raw = pd.read_csv(path)
        df  = normalise(raw)
    except Exception as e:
        print(f"  SKIP (normalise error): {fname} — {e}")
        return None

    # add event index for bootstrap later
    events = (
        df[["season", "round"]].drop_duplicates()
        .sort_values(["season", "round"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    df = df.merge(events, on=["season", "round"], how="left")

    # symmetry check
    prob_col_raw = None
    for c in ["calib_prob", "stack_prob", "pred_prob", "raw_prob"]:
        if c in raw.columns:
            prob_col_raw = c
            break
    if prob_col_raw and "driver_a" in raw.columns:
        asym = check_symmetry(raw, prob_col_raw,
                              "target" if "target" in raw.columns else "y",
                              label)
    else:
        asym = np.nan

    unique = dedup(df)
    y = unique["target"].values.astype(int)
    p = np.clip(unique["prob"].values, EPS, 1 - EPS)

    m = compute_metrics(y, p)
    n_events  = unique[["season", "round"]].drop_duplicates().shape[0]
    n_matches = len(unique)

    # baselines
    null_m  = null_baseline(y)
    last_m  = last_result_baseline(unique)
    sw_m    = season_winrate_baseline(unique)

    return {
        "model":              label,
        "task":               task,
        "n_events":           n_events,
        "n_unique_matchups":  n_matches,
        "max_asymmetry":      round(asym, 8) if not np.isnan(asym) else None,
        # model
        "log_loss":           round(m["log_loss"], 5),
        "brier":              round(m["brier"], 5),
        "accuracy":           round(m["accuracy"], 4),
        "roc_auc":            round(m["roc_auc"], 4),
        "bss":                round(brier_skill_score(m["brier"]), 4),
        "llss":               round(log_loss_skill_score(m["log_loss"]), 4),
        # baselines
        "null_log_loss":      round(null_m["log_loss"], 5),
        "last_result_ll":     round(last_m["log_loss"], 5),
        "season_wr_ll":       round(sw_m["log_loss"], 5),
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for label, fname, task in MODELS:
        print(f"  {label}  ({fname})")
        row = load_and_eval(label, fname, task)
        if row:
            rows.append(row)

    df_out = pd.DataFrame(rows)

    display_cols = [
        "model", "task", "n_events", "n_unique_matchups",
        "log_loss", "brier", "accuracy", "roc_auc",
        "bss", "llss",
        "null_log_loss", "last_result_ll", "season_wr_ll",
        "max_asymmetry",
    ]
    print("\n=== EVALUATION AUDIT (unique matchups, symmetric-corrected) ===\n")

    for task in ["quali", "race"]:
        sub = df_out[df_out["task"] == task].sort_values("log_loss").reset_index(drop=True)
        print(f"--- {task.upper()} ---")
        print(sub[display_cols].to_string(index=False))
        print()

    out = PROCESSED_DIR / "eval_audit.csv"
    df_out.to_csv(out, index=False)
    print(f"Saved: {out}")

    print("\nNull baseline:  log_loss={:.5f}  brier={:.5f}".format(NULL_LOG_LOSS, NULL_BRIER))
    print("Brier Skill Score = 1 - brier_model / 0.25  (higher is better)")
    print("Log-loss Skill   = 1 - ll_model   / ln(2)  (higher is better)")


if __name__ == "__main__":
    main()
