"""
Script 43 — Variants of equal-weight ensembling on top of the simple average.

Builds three variants per task on the same input set as script 42's winner:
  1. logit-mean : sigmoid(mean(logit(p_i)))  — weights confident predictions more
  2. median     : median of probabilities    — robust to one outlier model
  3. avg+platt  : Platt-calibrate script 42's mean walk-forward (intercept-free)
  4. logitmean+platt : Platt-calibrate the logit-mean walk-forward

All variants preserve p(a>b)+p(b>a)=1.

Saves:
  data/processed/avgvar_{task}_{variant}_preds.csv
  data/processed/avgvar_{task}_best_preds.csv
  data/processed/avgvar_{task}_ablation.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR

EPS = 1e-6
MIN_TRAIN_ROWS = 80


def clip_p(p): return np.clip(p, EPS, 1 - EPS)
def logit(p):  return np.log(clip_p(p) / (1 - clip_p(p)))


def add_event_index(df):
    events = (df[["season", "round", "event_name"]]
              .drop_duplicates().sort_values(["season", "round", "event_name"])
              .reset_index(drop=True))
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


# Use the same winning combos that script 42 found.
INPUTS = {
    "quali": [
        ("calibrated_pairwise_quali_prior_preds.csv", "calib_prob"),
        ("orthogonal_quali_best_preds.csv",            "pred_prob"),
        ("margin_elo_pairwise_quali_best_preds.csv",   "pred_prob"),
        ("elo_pairwise_quali_best_preds.csv",          "pred_prob"),
        ("field_model_quali_best_preds.csv",           "pred_prob"),
        ("gbm_quali_best_preds.csv",                   "pred_prob"),
    ],
    "race": [
        ("strict_race_prior_tuned_best_preds.csv",     "calib_prob"),
        ("orthogonal_race_best_preds.csv",             "pred_prob"),
        ("field_model_race_best_preds.csv",            "pred_prob"),
        ("margin_elo_pairwise_race_best_preds.csv",    "pred_prob"),
        ("elo_pairwise_race_best_preds.csv",           "pred_prob"),
    ],
}


def load_inputs(task: str) -> tuple[pd.DataFrame, list[str]]:
    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    base = None
    cols = []
    for i, (fname, prob_col) in enumerate(INPUTS[task]):
        df = pd.read_csv(PROCESSED_DIR / fname)
        keep = merge_keys + [prob_col] + (["target"] if "target" in df.columns else [])
        new_col = f"p_{i}"
        df = df[keep].rename(columns={prob_col: new_col})
        if "target" in df.columns:
            df = df.rename(columns={"target": "y"})
        if base is None:
            base = df
        else:
            if "y" in df.columns and "y" in base.columns:
                df = df.drop(columns=["y"])
            base = base.merge(df, on=merge_keys, how="inner")
        cols.append(new_col)
    base = base.dropna(subset=["y"])
    base["y"] = base["y"].astype(int)
    return base, cols


def arithmetic_mean(df, cols):
    return clip_p(df[cols].mean(axis=1).values)


def logit_mean(df, cols):
    L = np.column_stack([logit(df[c].values) for c in cols])
    return clip_p(1.0 / (1.0 + np.exp(-L.mean(axis=1))))


def median(df, cols):
    return clip_p(df[cols].median(axis=1).values)


def walkforward_platt(df, raw_col):
    """Walk-forward Platt-calibrate raw_col -> returns calibrated prob array
    aligned with df rows.  Intercept-free (preserves symmetry)."""
    df = add_event_index(df)
    event_ids = sorted(df["event_idx"].unique())
    cal = np.full(len(df), np.nan)

    for eid in event_ids:
        train_mask = df["event_idx"] < eid
        test_mask  = df["event_idx"] == eid
        if train_mask.sum() < MIN_TRAIN_ROWS or df.loc[train_mask, "y"].nunique() < 2:
            cal[test_mask.values] = df.loc[test_mask, raw_col].values
            continue
        X_tr = logit(df.loc[train_mask, raw_col].values).reshape(-1, 1)
        y_tr = df.loc[train_mask, "y"].astype(int).values
        mdl = LogisticRegression(C=1e6, fit_intercept=False, solver="lbfgs", max_iter=2000)
        mdl.fit(X_tr, y_tr)
        T = float(mdl.coef_[0][0])
        p_test = df.loc[test_mask, raw_col].values
        cal[test_mask.values] = clip_p(1.0 / (1.0 + np.exp(-T * logit(p_test))))

    return cal


def metrics_dict(y, p):
    return {
        "log_loss": round(log_loss(y, p), 5),
        "brier":    round(((y - p) ** 2).mean(), 5),
        "accuracy": round(accuracy_score(y, (p >= 0.5).astype(int)), 4),
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for task in ["quali", "race"]:
        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        df, cols = load_inputs(task)
        print(f"  joined rows: {len(df)}  inputs: {len(cols)}")

        df["p_arith"] = arithmetic_mean(df, cols)
        df["p_logit"] = logit_mean(df, cols)
        df["p_median"] = median(df, cols)

        df["p_arith_platt"] = walkforward_platt(df, "p_arith")
        df["p_logit_platt"] = walkforward_platt(df, "p_logit")

        results = []
        best_ll = np.inf
        best_name = None
        best_preds = None

        for name in ["arith", "logit", "median", "arith_platt", "logit_platt"]:
            col = f"p_{name}"
            sub = df.dropna(subset=[col, "y"])
            y = sub["y"].astype(int).values
            p = sub[col].values
            m = metrics_dict(y, p)
            print(f"  {name:14s}  ll={m['log_loss']}  brier={m['brier']}  acc={m['accuracy']}  n={len(sub)}")
            results.append({"task": task, "variant": name, **m, "rows": len(sub)})

            out = sub[["season", "round", "event_name", "team", "driver_a", "driver_b", "y"]].copy()
            out["pred_prob"]  = p
            out["pred_label"] = (p >= 0.5).astype(int)
            out.to_csv(PROCESSED_DIR / f"avgvar_{task}_{name}_preds.csv", index=False)

            if m["log_loss"] < best_ll:
                best_ll = m["log_loss"]
                best_name = name
                best_preds = out

        if best_preds is not None:
            best_preds.to_csv(PROCESSED_DIR / f"avgvar_{task}_best_preds.csv", index=False)
            print(f"\n  Best: {best_name}  (log_loss={best_ll:.5f})")

        pd.DataFrame(results).to_csv(PROCESSED_DIR / f"avgvar_{task}_ablation.csv", index=False)


if __name__ == "__main__":
    main()
