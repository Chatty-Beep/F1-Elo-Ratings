"""
Script 41 — Per-regime multistack ensemble.

The conditional analysis (script 30) shows different models dominate in
different regimes:
  - cold-start (h2h<5): multistack wins log-loss
  - dominant_a (prior_wr>0.65): multistack wins (esp. accuracy)
  - traction tracks: tuned_prior beats multistack
  - contested matchups: tuned_prior beats multistack on accuracy

This script fits a SEPARATE logit-stack for each regime, walk-forward.
Routing at predict time is by the test event's regime.

Two regime axes are tried:
  - track_cluster:  street / high_speed / traction / power_balanced
  - lead_trail:     trailing_a / contested / dominant_a (from prior_wr)

Saves:
  data/processed/regime_stack_{task}_{axis}_preds.csv
  data/processed/regime_stack_{task}_{axis}_params.csv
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
MIN_TRAIN_PER_REGIME = 60


def clip_p(p): return np.clip(p, EPS, 1 - EPS)
def logit(p):  return np.log(clip_p(p) / (1 - clip_p(p)))


def add_event_index(df):
    events = (df[["season", "round", "event_name"]]
              .drop_duplicates().sort_values(["season", "round", "event_name"])
              .reset_index(drop=True))
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


INPUTS = {
    "quali": [
        ("prior",  "calibrated_pairwise_quali_prior_preds.csv", "calib_prob"),
        ("ortho",  "orthogonal_quali_best_preds.csv",            "pred_prob"),
        ("margin", "margin_elo_pairwise_quali_best_preds.csv",   "pred_prob"),
        ("elo",    "elo_pairwise_quali_best_preds.csv",          "pred_prob"),
    ],
    "race": [
        ("prior",  "strict_race_prior_tuned_best_preds.csv",     "calib_prob"),
        ("ortho",  "orthogonal_race_best_preds.csv",             "pred_prob"),
        ("field",  "field_model_race_best_preds.csv",            "pred_prob"),
        ("margin", "margin_elo_pairwise_race_best_preds.csv",    "pred_prob"),
    ],
}


def load_inputs(task: str) -> pd.DataFrame:
    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    base = None
    for tag, fname, prob_col in INPUTS[task]:
        df = pd.read_csv(PROCESSED_DIR / fname)
        keep = merge_keys + [prob_col] + (["target"] if "target" in df.columns else [])
        df = df[keep].rename(columns={prob_col: f"p_{tag}"})
        if "target" in df.columns:
            df = df.rename(columns={"target": "y"})
        if base is None:
            base = df
        else:
            if "y" in df.columns and "y" in base.columns:
                df = df.drop(columns=["y"])
            base = base.merge(df, on=merge_keys, how="inner")
    base = base.dropna(subset=["y"])
    base["y"] = base["y"].astype(int)
    return base


def add_regimes(pair_df, wdt, task):
    pair_df = pair_df.copy()
    cluster = wdt[["season", "round", "event_name", "track_cluster"]].drop_duplicates()
    pair_df = pair_df.merge(cluster, on=["season", "round", "event_name"], how="left")

    prior_col = "quali_prior_winrate" if task == "quali" else "race_prior_winrate"
    a = wdt[["season", "round", "driver", prior_col]].rename(
        columns={"driver": "driver_a", prior_col: "prior_wr_a"}
    )
    pair_df = pair_df.merge(a, on=["season", "round", "driver_a"], how="left")
    pair_df["prior_wr_a"] = pair_df["prior_wr_a"].fillna(0.5)
    pair_df["lead_trail"] = np.where(
        pair_df["prior_wr_a"] < 0.35, "trailing",
        np.where(pair_df["prior_wr_a"] > 0.65, "dominant", "contested")
    )
    return pair_df


def fit_stack(train, tags):
    if len(train) < MIN_TRAIN_PER_REGIME or train["y"].nunique() < 2:
        return None
    X = np.column_stack([logit(train[f"p_{t}"].values) for t in tags])
    mdl = LogisticRegression(C=0.3, fit_intercept=False, solver="lbfgs", max_iter=2000)
    mdl.fit(X, train["y"].astype(int).values)
    return mdl


def predict_stack(mdl, test, tags):
    X = np.column_stack([logit(test[f"p_{t}"].values) for t in tags])
    return clip_p(mdl.predict_proba(X)[:, 1])


def walk_forward_per_regime(pair_df, regime_col, tags):
    pair_df = add_event_index(pair_df.dropna(subset=["y", regime_col]).copy())
    event_ids = sorted(pair_df["event_idx"].unique())
    out_rows = []
    coefs = []

    for eid in event_ids:
        train = pair_df[pair_df["event_idx"] < eid]
        test  = pair_df[pair_df["event_idx"] == eid]
        if len(test) == 0:
            continue

        # for each regime present in test, train a stack on the same regime in train
        for r, sub_test in test.groupby(regime_col):
            sub_train = train[train[regime_col] == r]
            mdl = fit_stack(sub_train, tags)
            if mdl is None:
                # fall back to global stack
                mdl = fit_stack(train, tags)
            if mdl is None:
                # truly insufficient data — predict 0.5
                p = np.full(len(sub_test), 0.5)
            else:
                p = predict_stack(mdl, sub_test, tags)
                coefs.append({"event_idx": int(eid), "regime": r,
                              **{f"w_{t}": float(c) for t, c in zip(tags, mdl.coef_[0])}})

            chunk = sub_test.copy()
            chunk["pred_prob"]  = p
            chunk["pred_label"] = (p >= 0.5).astype(int)
            out_rows.append(chunk)

    if not out_rows:
        return None, None, None

    out = pd.concat(out_rows, ignore_index=True)
    coef_df = pd.DataFrame(coefs)
    y = out["y"].astype(int).values
    p = out["pred_prob"].values
    metrics = {
        "rows":     len(out),
        "log_loss": round(log_loss(y, p), 5),
        "accuracy": round(accuracy_score(y, out["pred_label"]), 4),
    }
    return out, coef_df, metrics


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    wdt = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    for task in ["quali", "race"]:
        tags = [t for t, _, _ in INPUTS[task]]
        print(f"\n{'=' * 60}\nTASK: {task.upper()} (inputs: {tags})\n{'=' * 60}")
        pair_df = load_inputs(task)
        pair_df = add_regimes(pair_df, wdt, task)

        # NB: lead_trail regime is NOT row-symmetric (driver_a's prior_wr differs
        # between the (a,b) and (b,a) rows), so per-regime stacking on lead_trail
        # breaks p(a>b)+p(b>a)=1.  Only the event-level cluster regime is safe.
        for axis_label, regime_col in [("cluster", "track_cluster")]:
            out, coef_df, metrics = walk_forward_per_regime(pair_df, regime_col, tags)
            if out is None:
                print(f"  {axis_label}: insufficient data")
                continue
            print(f"  regime={axis_label:8s}  ll={metrics['log_loss']}  acc={metrics['accuracy']}  n={metrics['rows']}")
            out.to_csv(PROCESSED_DIR / f"regime_stack_{task}_{axis_label}_preds.csv", index=False)
            if not coef_df.empty:
                coef_df.to_csv(PROCESSED_DIR / f"regime_stack_{task}_{axis_label}_params.csv", index=False)
                # show mean weights per regime
                summary = coef_df.groupby("regime")[[c for c in coef_df.columns if c.startswith("w_")]].mean().round(3)
                print(summary.to_string())


if __name__ == "__main__":
    main()
