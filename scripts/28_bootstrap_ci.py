"""
Script 28 — Bootstrap confidence intervals + Diebold-Mariano tests.

Block-bootstraps by event (not by row) so the effective N is N_events, not N_rows.
Computes 95% CI for log-loss and Brier score for each top model.

DM test compares every pair of top models to determine whether log-loss differences
are statistically significant.  Applies Benjamini-Hochberg FDR correction across
all pairwise comparisons within each task.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import itertools
import numpy as np
import pandas as pd
from scipy import stats

from src.config import PROCESSED_DIR
from src.evaluation.metrics import normalise, dedup, block_bootstrap_ci, dm_test, EPS
from sklearn.metrics import log_loss, brier_score_loss

N_BOOT = 1000

TOP_MODELS = {
    "quali": [
        ("quali_calib_prior",      "calibrated_pairwise_quali_prior_preds.csv"),
        ("quali_h2h_elo",          "elo_pairwise_quali_best_preds.csv"),
        ("quali_margin_elo",       "margin_elo_pairwise_quali_best_preds.csv"),
        ("quali_experience_stack", "experience_stack_quali_preds.csv"),
        ("quali_field_model",      "field_model_quali_best_preds.csv"),
        ("quali_orthogonal",       "orthogonal_quali_best_preds.csv"),
        ("quali_stack_orthogonal", "stack_orthogonal_quali_preds.csv"),
        ("quali_gbm",              "gbm_quali_best_preds.csv"),
        ("quali_multistack",       "multistack_quali_best_preds.csv"),
        ("quali_avg",              "avg_quali_best_preds.csv"),
    ],
    "race": [
        ("race_tuned_prior",       "strict_race_prior_tuned_best_preds.csv"),
        ("race_h2h_elo",           "elo_pairwise_race_best_preds.csv"),
        ("race_margin_elo",        "margin_elo_pairwise_race_best_preds.csv"),
        ("race_experience_stack",  "experience_stack_race_preds.csv"),
        ("race_field_model",       "field_model_race_best_preds.csv"),
        ("race_orthogonal",        "orthogonal_race_best_preds.csv"),
        ("race_stack_orthogonal",  "stack_orthogonal_race_preds.csv"),
        ("race_gbm",               "gbm_race_best_preds.csv"),
        ("race_multistack",        "multistack_race_best_preds.csv"),
        ("race_avg",               "avg_race_best_preds.csv"),
    ],
}


def bh_correct(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction.  Returns adjusted p-values."""
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(n)
    for rank, idx in enumerate(order):
        adjusted[idx] = p_values[idx] * n / (rank + 1)
    # enforce monotonicity
    for i in range(n - 2, -1, -1):
        adjusted[order[i]] = min(adjusted[order[i]], adjusted[order[i + 1]])
    return np.minimum(adjusted, 1.0)


def add_event_idx(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round"]].drop_duplicates()
        .sort_values(["season", "round"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round"], how="left")


def load_model(fname):
    path = PROCESSED_DIR / fname
    if not path.exists():
        return None
    df = normalise(pd.read_csv(path))
    df = add_event_idx(df)
    return dedup(df)


def run_bootstrap(df, label):
    ll_ci = block_bootstrap_ci(
        df, lambda y, p: log_loss(y.astype(int), np.clip(p, EPS, 1 - EPS)),
        n_boot=N_BOOT
    )
    bs_ci = block_bootstrap_ci(
        df, lambda y, p: brier_score_loss(y.astype(int), np.clip(p, EPS, 1 - EPS)),
        n_boot=N_BOOT
    )
    print(f"  {label}")
    print(f"    log_loss : {ll_ci['point']:.5f}  95% CI [{ll_ci['ci_low']:.5f}, {ll_ci['ci_high']:.5f}]")
    print(f"    brier    : {bs_ci['point']:.5f}  95% CI [{bs_ci['ci_low']:.5f}, {bs_ci['ci_high']:.5f}]")
    return {
        "model": label,
        "ll_point": ll_ci["point"],  "ll_ci_low": ll_ci["ci_low"],  "ll_ci_high": ll_ci["ci_high"],
        "bs_point": bs_ci["point"],  "bs_ci_low": bs_ci["ci_low"],  "bs_ci_high": bs_ci["ci_high"],
    }


def run_dm_pairs(dfs: dict) -> pd.DataFrame:
    labels = list(dfs.keys())
    rows = []
    raw_pvals = []
    pairs = list(itertools.combinations(labels, 2))

    for a, b in pairs:
        res = dm_test(dfs[a], dfs[b])
        rows.append({
            "model_a": a, "model_b": b,
            "dm_stat": round(res["dm_stat"], 4),
            "p_value_raw": round(res["p_value"], 5),
            "mean_loss_diff": round(res["mean_loss_diff"], 6),
            "n_events": res["n_events"],
            "direction": "a_better" if res["mean_loss_diff"] < 0 else "b_better",
        })
        raw_pvals.append(res["p_value"])

    dm_df = pd.DataFrame(rows)
    dm_df["p_value_bh"] = bh_correct(np.array(raw_pvals)).round(5)
    dm_df["significant_05"] = dm_df["p_value_bh"] < 0.05
    return dm_df


def main():
    ci_rows = []
    dm_rows = []

    for task, model_list in TOP_MODELS.items():
        print(f"\n{'='*60}")
        print(f"TASK: {task.upper()}")
        print(f"{'='*60}")

        dfs = {}
        for label, fname in model_list:
            df = load_model(fname)
            if df is None:
                print(f"  SKIP: {fname}")
                continue
            dfs[label] = df

        print(f"\nBootstrap CIs (N_boot={N_BOOT}, blocking by event):")
        for label, df in dfs.items():
            row = run_bootstrap(df, label)
            row["task"] = task
            ci_rows.append(row)

        print(f"\nDiebold-Mariano tests (loss = squared error, HLN-corrected, BH FDR):")
        if len(dfs) >= 2:
            dm_df = run_dm_pairs(dfs)
            dm_df["task"] = task
            dm_rows.append(dm_df)
            print(dm_df[["model_a","model_b","dm_stat","p_value_raw","p_value_bh","significant_05","direction"]].to_string(index=False))

    ci_out = PROCESSED_DIR / "bootstrap_ci.csv"
    pd.DataFrame(ci_rows).to_csv(ci_out, index=False)
    print(f"\nSaved: {ci_out}")

    if dm_rows:
        dm_out = PROCESSED_DIR / "dm_test_results.csv"
        pd.concat(dm_rows, ignore_index=True).to_csv(dm_out, index=False)
        print(f"Saved: {dm_out}")

    print("\nInterpretation:")
    print("  If CI bands overlap for two models -> difference is NOT statistically significant.")
    print("  DM p_value_bh < 0.05 -> reject equal accuracy at 5% FDR-corrected level.")


if __name__ == "__main__":
    main()
