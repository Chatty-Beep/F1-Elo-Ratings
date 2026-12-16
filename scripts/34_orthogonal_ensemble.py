"""
Script 34 — Orthogonal-signals ensemble.

Stacks the new orthogonal-signals model (script 33) on top of the best-of-class
prior model from earlier scripts.  Stacking is via logistic regression on the
logits of both probabilities, walk-forward, fit_intercept=False to preserve
pairwise symmetry.

Two inputs per task:
  quali:  quali_calib_prior  +  quali_orthogonal
  race:   race_tuned_prior   +  race_orthogonal

Saves:
  data/processed/stack_orthogonal_{task}_preds.csv
  data/processed/stack_orthogonal_{task}_params.csv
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
MIN_TRAIN_ROWS = 120
STACK_C = 0.5


def clip_probs(p):
    return np.clip(p, EPS, 1.0 - EPS)


def logit(p):
    p = clip_probs(p)
    return np.log(p / (1.0 - p))


def add_event_index(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round", "event_name"]]
        .drop_duplicates()
        .sort_values(["season", "round", "event_name"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


INPUTS = {
    "quali": [
        ("prior", "calibrated_pairwise_quali_prior_preds.csv", "calib_prob"),
        ("orth",  "orthogonal_quali_best_preds.csv",           "pred_prob"),
    ],
    "race": [
        ("prior", "strict_race_prior_tuned_best_preds.csv",    "calib_prob"),
        ("orth",  "orthogonal_race_best_preds.csv",            "pred_prob"),
    ],
}


def load_pair(task: str) -> pd.DataFrame:
    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    frames = []
    target_col_seen = None
    for tag, fname, prob_col in INPUTS[task]:
        df = pd.read_csv(PROCESSED_DIR / fname)
        keep = merge_keys + [prob_col]
        # target column is "target" in most files
        if "target" in df.columns:
            keep.append("target")
            target_col_seen = "target"
        df = df[keep].copy().rename(columns={prob_col: f"{tag}_prob"})
        frames.append(df)

    out = frames[0]
    for f in frames[1:]:
        if "target" in f.columns and "target" in out.columns:
            f = f.drop(columns=["target"])
        out = out.merge(f, on=merge_keys, how="inner")

    out = out.rename(columns={"target": "y"})
    out["prior_prob"] = clip_probs(out["prior_prob"].values)
    out["orth_prob"]  = clip_probs(out["orth_prob"].values)
    out = add_event_index(out)
    return out


def walk_forward_stack(df: pd.DataFrame):
    event_ids = sorted(df["event_idx"].dropna().unique())
    preds = []
    params = []

    for eid in event_ids:
        train = df[df["event_idx"] < eid]
        test  = df[df["event_idx"] == eid]
        if len(train) < MIN_TRAIN_ROWS or len(test) == 0 or train["y"].nunique() < 2:
            continue

        X_tr = np.column_stack([logit(train["prior_prob"]), logit(train["orth_prob"])])
        y_tr = train["y"].astype(int).values
        mdl = LogisticRegression(C=STACK_C, fit_intercept=False, max_iter=2000, solver="lbfgs")
        mdl.fit(X_tr, y_tr)

        X_te = np.column_stack([logit(test["prior_prob"]), logit(test["orth_prob"])])
        p = clip_probs(mdl.predict_proba(X_te)[:, 1])

        out = test[["season", "round", "event_name", "team", "driver_a", "driver_b",
                    "y", "prior_prob", "orth_prob"]].copy()
        out["pred_prob"]  = p
        out["pred_label"] = (p >= 0.5).astype(int)
        preds.append(out)

        params.append({
            "event_idx": int(eid),
            "season": int(test["season"].iloc[0]),
            "round": int(test["round"].iloc[0]),
            "event_name": test["event_name"].iloc[0],
            "train_rows": int(len(train)),
            "coef_prior_logit": float(mdl.coef_[0][0]),
            "coef_orth_logit":  float(mdl.coef_[0][1]),
        })

    if not preds:
        return None, None, None

    pred_df = pd.concat(preds, ignore_index=True)
    params_df = pd.DataFrame(params)

    y = pred_df["y"].astype(int).values
    p = pred_df["pred_prob"].values
    yhat = pred_df["pred_label"].astype(int).values
    metrics = {
        "rows": len(pred_df),
        "prior_log_loss":  round(log_loss(y, pred_df["prior_prob"].values), 5),
        "orth_log_loss":   round(log_loss(y, pred_df["orth_prob"].values), 5),
        "stack_log_loss":  round(log_loss(y, p), 5),
        "prior_accuracy":  round(accuracy_score(y, (pred_df["prior_prob"] >= 0.5).astype(int)), 4),
        "orth_accuracy":   round(accuracy_score(y, (pred_df["orth_prob"] >= 0.5).astype(int)), 4),
        "stack_accuracy":  round(accuracy_score(y, yhat), 4),
        "mean_w_prior":    round(params_df["coef_prior_logit"].mean(), 4),
        "mean_w_orth":     round(params_df["coef_orth_logit"].mean(), 4),
    }
    return pred_df, params_df, metrics


def main():
    for task in ["quali", "race"]:
        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        df = load_pair(task)
        print(f"  paired rows: {len(df)}  (with y: {df['y'].notna().sum()})")

        pred_df, params_df, metrics = walk_forward_stack(df.dropna(subset=["y"]))
        if pred_df is None:
            print("  insufficient data")
            continue

        for k, v in metrics.items():
            print(f"  {k:18s} {v}")

        pred_df.to_csv(PROCESSED_DIR / f"stack_orthogonal_{task}_preds.csv", index=False)
        params_df.to_csv(PROCESSED_DIR / f"stack_orthogonal_{task}_params.csv", index=False)


if __name__ == "__main__":
    main()
