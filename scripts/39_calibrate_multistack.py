"""
Script 39 — Walk-forward Platt-calibration of the multistack output.

The multistack (script 37) is a logit-stack of N model probabilities. Its
outputs are reasonably calibrated (race ECE ~0.020, quali ~0.037) but not
the best — `race_orthogonal` alone hits ECE 0.014.

This script applies temperature scaling (intercept-free Platt) on top of the
multistack output, walk-forward by event_idx. Temperature scaling is
sigmoid(a * logit(p)). Because the intercept is forced to zero, the
transform is monotonic AND symmetric: it preserves p(a>b)+p(b>a)=1.

Saves:
  data/processed/multistack_calibrated_{task}_preds.csv
  data/processed/multistack_calibrated_{task}_params.csv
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


def walk_forward_calibrate(pred_df: pd.DataFrame):
    pred_df = pred_df.dropna(subset=["y", "pred_prob"]).copy()
    pred_df = add_event_index(pred_df)
    event_ids = sorted(pred_df["event_idx"].unique())

    out_rows = []
    params = []
    for eid in event_ids:
        train = pred_df[pred_df["event_idx"] < eid]
        test  = pred_df[pred_df["event_idx"] == eid]
        if len(train) < MIN_TRAIN_ROWS or len(test) == 0 or train["y"].nunique() < 2:
            continue
        X_tr = logit(train["pred_prob"].values).reshape(-1, 1)
        y_tr = train["y"].astype(int).values
        # intercept-free => keeps symmetry
        mdl = LogisticRegression(C=1e6, fit_intercept=False, solver="lbfgs", max_iter=2000)
        mdl.fit(X_tr, y_tr)
        T = float(mdl.coef_[0][0])  # temperature

        p_raw  = test["pred_prob"].values
        p_cal  = clip_p(1.0 / (1.0 + np.exp(-T * logit(p_raw))))

        chunk = test.copy()
        chunk["raw_prob"]   = p_raw
        chunk["pred_prob"]  = p_cal
        chunk["pred_label"] = (p_cal >= 0.5).astype(int)
        out_rows.append(chunk)

        params.append({
            "event_idx": int(eid),
            "season": int(test["season"].iloc[0]),
            "round": int(test["round"].iloc[0]),
            "event_name": test["event_name"].iloc[0],
            "train_rows": int(len(train)),
            "temperature": T,
        })

    if not out_rows:
        return None, None, None

    cal_df = pd.concat(out_rows, ignore_index=True)
    params_df = pd.DataFrame(params)

    y    = cal_df["y"].astype(int).values
    p_r  = cal_df["raw_prob"].values
    p_c  = cal_df["pred_prob"].values
    metrics = {
        "rows":            len(cal_df),
        "raw_log_loss":    round(log_loss(y, p_r), 5),
        "cal_log_loss":    round(log_loss(y, p_c), 5),
        "raw_accuracy":    round(accuracy_score(y, (p_r >= 0.5).astype(int)), 4),
        "cal_accuracy":    round(accuracy_score(y, cal_df["pred_label"]), 4),
        "mean_temperature": round(params_df["temperature"].mean(), 4),
    }
    return cal_df, params_df, metrics


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for task in ["quali", "race"]:
        path = PROCESSED_DIR / f"multistack_{task}_best_preds.csv"
        if not path.exists():
            print(f"SKIP {task}: {path.name} missing — run script 37 first.")
            continue

        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        pred_df = pd.read_csv(path)
        cal_df, params_df, metrics = walk_forward_calibrate(pred_df)
        if cal_df is None:
            print("  insufficient data")
            continue

        for k, v in metrics.items():
            print(f"  {k:18s} {v}")

        out_pred = PROCESSED_DIR / f"multistack_calibrated_{task}_preds.csv"
        out_par  = PROCESSED_DIR / f"multistack_calibrated_{task}_params.csv"
        cal_df.to_csv(out_pred, index=False)
        params_df.to_csv(out_par, index=False)
        print(f"  saved: {out_pred.name}, {out_par.name}")


if __name__ == "__main__":
    main()
