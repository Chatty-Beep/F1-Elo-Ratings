"""
Script 40 — Regime-conditional Platt calibration.

A single global temperature smooths uniformly across all observations. When
some slices are systematically under-confident (warm-start) and others over-
confident (cold-start), one temperature can't fix both. This script fits a
separate intercept-free Platt parameter per regime, walk-forward.

Two regime axes are tried:
  - h2h_depth_min:   {cold (<5), warm (>=5)}
  - track_cluster:   {street, high_speed, traction, power_balanced}

Saves:
  data/processed/regime_cal_{task}_h2h_preds.csv
  data/processed/regime_cal_{task}_cluster_preds.csv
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
MIN_TRAIN_PER_REGIME = 40


def clip_p(p): return np.clip(p, EPS, 1 - EPS)
def logit(p):  return np.log(clip_p(p) / (1 - clip_p(p)))


def add_event_index(df):
    events = (df[["season", "round", "event_name"]]
              .drop_duplicates().sort_values(["season", "round", "event_name"])
              .reset_index(drop=True))
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


def compute_h2h_depth(wdt, task):
    wdt = wdt.sort_values(["driver", "season", "round"]).copy()
    valid_col = "quali_delta_sec" if task == "quali" else "race_pace_delta_sec"
    wdt["h2h_depth"] = wdt.groupby("driver")[valid_col].transform(
        lambda s: s.notna().cumsum().shift(1).fillna(0)
    ).astype(int)
    return wdt[["season", "round", "event_name", "driver", "h2h_depth"]]


def add_regimes(pred_df, wdt, task):
    pred_df = pred_df.copy()
    depth = compute_h2h_depth(wdt, task)
    a = depth.rename(columns={"driver": "driver_a", "h2h_depth": "depth_a"})
    b = depth.rename(columns={"driver": "driver_b", "h2h_depth": "depth_b"})
    pred_df = pred_df.merge(a, on=["season", "round", "event_name", "driver_a"], how="left")
    pred_df = pred_df.merge(b, on=["season", "round", "event_name", "driver_b"], how="left")
    pred_df["depth_min"] = pred_df[["depth_a", "depth_b"]].min(axis=1)
    pred_df["regime_h2h"] = np.where(pred_df["depth_min"] < 5, "cold", "warm")

    cluster = wdt[["season", "round", "event_name", "track_cluster"]].drop_duplicates()
    pred_df = pred_df.merge(cluster, on=["season", "round", "event_name"], how="left")
    return pred_df


def fit_temperature(p_train, y_train):
    if len(p_train) < MIN_TRAIN_PER_REGIME or len(np.unique(y_train)) < 2:
        return 1.0
    X = logit(p_train).reshape(-1, 1)
    mdl = LogisticRegression(C=1e6, fit_intercept=False, solver="lbfgs", max_iter=2000)
    mdl.fit(X, y_train)
    return float(mdl.coef_[0][0])


def walk_forward_regime_calibrate(pred_df, regime_col):
    pred_df = pred_df.dropna(subset=["y", "pred_prob", regime_col]).copy()
    pred_df = add_event_index(pred_df)
    event_ids = sorted(pred_df["event_idx"].unique())

    out_rows = []
    for eid in event_ids:
        train = pred_df[pred_df["event_idx"] < eid]
        test  = pred_df[pred_df["event_idx"] == eid]
        if len(test) == 0:
            continue

        cal_probs = np.empty(len(test), dtype=float)
        for i, (_, row) in enumerate(test.iterrows()):
            r = row[regime_col]
            sub = train[train[regime_col] == r]
            if len(sub) >= MIN_TRAIN_PER_REGIME and sub["y"].nunique() == 2:
                T = fit_temperature(sub["pred_prob"].values, sub["y"].astype(int).values)
            elif len(train) >= MIN_TRAIN_PER_REGIME and train["y"].nunique() == 2:
                # fall back to global if regime under-sampled
                T = fit_temperature(train["pred_prob"].values, train["y"].astype(int).values)
            else:
                T = 1.0
            cal_probs[i] = clip_p(1.0 / (1.0 + np.exp(-T * logit(np.array([row["pred_prob"]]))[0])))

        chunk = test.copy()
        chunk["raw_prob"] = test["pred_prob"].values
        chunk["pred_prob"] = cal_probs
        chunk["pred_label"] = (cal_probs >= 0.5).astype(int)
        out_rows.append(chunk)

    if not out_rows:
        return None, None
    out = pd.concat(out_rows, ignore_index=True)
    y = out["y"].astype(int).values
    p = out["pred_prob"].values
    metrics = {
        "rows": len(out),
        "raw_log_loss": round(log_loss(y, out["raw_prob"].values), 5),
        "cal_log_loss": round(log_loss(y, p), 5),
        "cal_accuracy": round(accuracy_score(y, out["pred_label"]), 4),
    }
    return out, metrics


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    wdt = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    for task in ["quali", "race"]:
        path = PROCESSED_DIR / f"multistack_{task}_best_preds.csv"
        if not path.exists():
            print(f"SKIP {task}: {path.name} missing")
            continue

        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        pred = pd.read_csv(path)
        pred = add_regimes(pred, wdt, task)

        for axis_label, regime_col in [("h2h", "regime_h2h"), ("cluster", "track_cluster")]:
            out, metrics = walk_forward_regime_calibrate(pred, regime_col)
            if out is None:
                print(f"  {axis_label}: insufficient data")
                continue
            print(f"  regime={axis_label:8s}  raw_ll={metrics['raw_log_loss']}  cal_ll={metrics['cal_log_loss']}  cal_acc={metrics['cal_accuracy']}  n={metrics['rows']}")
            out.to_csv(PROCESSED_DIR / f"regime_cal_{task}_{axis_label}_preds.csv", index=False)


if __name__ == "__main__":
    main()
