"""
Script 31 — Experience-gated field Elo model.

Motivation: script 26 showed field Elo does not improve the baseline when mixed
in uniformly.  The hypothesis is that field Elo is most informative for driver
pairs with little H2H history (cold-start problem) and becomes redundant once
the H2H prior has enough data.

New feature:
  delta_field_elo_gated = delta_field_elo * (1 / (h2h_depth_min + 1))

This weighting decays field Elo's influence as H2H depth grows.

Additionally tests:
  - Depth-conditioned model: include field Elo only when h2h_depth_min < threshold
  - Interaction: delta_field_elo × delta_h2h_elo (both signals agree?)

Saves:
  data/processed/gated_field_quali_preds.csv
  data/processed/gated_field_race_preds.csv
  data/processed/gated_field_ablation.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index
from src.evaluation.metrics import dedup, EPS

MIN_TRAIN_ROWS = 80
COLD_START_THRESHOLD = 5   # events with h2h < this are "cold start"


def safe_str(x): return -float(x) if pd.notna(x) else 0.0
def safe_wr(x):  return float(x)   if pd.notna(x) else 0.5


def build_pairwise(wdt, task, field_elo_df, cluster_elo_df):
    target_col  = "quali_h2h_win"         if task == "quali" else "racepace_h2h_win"
    delta_col   = "quali_delta_sec"        if task == "quali" else "race_pace_delta_sec"
    recent_col  = "rolling_quali_delta_mean"  if task == "quali" else "rolling_race_pace_delta_mean"
    rwr_col     = "rolling_quali_h2h_winrate" if task == "quali" else "rolling_racepace_h2h_winrate"
    pstr_col    = "quali_prior_strength"   if task == "quali" else "race_prior_strength"
    pwr_col     = "quali_prior_winrate"    if task == "quali" else "race_prior_winrate"

    elo_fname = PROCESSED_DIR / "quali_field_elo_driver.csv" if task == "quali" else PROCESSED_DIR / "field_elo_driver.csv"
    elo_col   = "quali_field_elo_pre" if task == "quali" else "field_elo_pre"
    n_col     = "quali_field_elo_n_pre" if task == "quali" else "field_elo_n_pre"

    if not elo_fname.exists():
        raise FileNotFoundError(f"{elo_fname} — run scripts 23-24 first")

    elo_df = pd.read_csv(elo_fname)

    wdt = add_event_index(wdt)
    rows = []

    for (season, rnd, event_name, team), grp in wdt.groupby(
        ["season", "round", "event_name", "team"], sort=True
    ):
        if len(grp) != 2:
            continue
        grp = grp.sort_values("driver").reset_index(drop=True)
        a, b = grp.iloc[0], grp.iloc[1]

        for left, right in [(a, b), (b, a)]:
            valid = pd.notna(left.get(delta_col)) and pd.notna(right.get(delta_col))
            rows.append({
                "season": season, "round": rnd, "event_name": event_name,
                "team": team, "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"], "driver_b": right["driver"],
                "target": float(left[target_col]) if valid else np.nan,
                "f_recent_str": safe_str(left[recent_col]) - safe_str(right[recent_col]),
                "f_recent_wr":  safe_wr(left.get(rwr_col))  - safe_wr(right.get(rwr_col)),
                "f_prior_str":  safe_str(left.get(pstr_col, 0.0)) - safe_str(right.get(pstr_col, 0.0)),
                "f_prior_wr":   safe_wr(left.get(pwr_col))  - safe_wr(right.get(pwr_col)),
            })

    pair_df = pd.DataFrame(rows)

    # merge field Elo for driver_a and driver_b
    merge_keys = ["season", "round", "event_name"]
    fe_a = elo_df.rename(columns={"driver": "driver_a", elo_col: f"fe_a", n_col: "fe_n_a"})
    fe_b = elo_df.rename(columns={"driver": "driver_b", elo_col: f"fe_b", n_col: "fe_n_b"})
    pair_df = pair_df.merge(fe_a[merge_keys + ["driver_a", "fe_a", "fe_n_a"]], on=merge_keys + ["driver_a"], how="left")
    pair_df = pair_df.merge(fe_b[merge_keys + ["driver_b", "fe_b", "fe_n_b"]], on=merge_keys + ["driver_b"], how="left")

    pair_df["delta_field_elo"] = (pair_df["fe_a"] - pair_df["fe_b"]).fillna(0.0)
    pair_df["field_elo_n_min"] = pair_df[["fe_n_a", "fe_n_b"]].min(axis=1).fillna(0.0)

    # merge cluster Elo
    cl_a = cluster_elo_df.rename(columns={"driver": "driver_a", "cluster_elo_pre": "cl_a", "cluster_elo_n_pre": "cl_n_a"})
    cl_b = cluster_elo_df.rename(columns={"driver": "driver_b", "cluster_elo_pre": "cl_b", "cluster_elo_n_pre": "cl_n_b"})
    pair_df = pair_df.merge(cl_a[merge_keys + ["driver_a", "cl_a", "cl_n_a"]], on=merge_keys + ["driver_a"], how="left")
    pair_df = pair_df.merge(cl_b[merge_keys + ["driver_b", "cl_b", "cl_n_b"]], on=merge_keys + ["driver_b"], how="left")
    pair_df["delta_cluster_elo"] = (pair_df["cl_a"] - pair_df["cl_b"]).fillna(0.0)

    # h2h depth = how many valid target rows exist before this event for this pair
    pair_df = pair_df.sort_values(["driver_a", "driver_b", "event_idx"]).copy()
    pair_df["h2h_depth"] = pair_df.groupby(["driver_a", "driver_b"])["target"].transform(
        lambda s: s.notna().cumsum().shift(1).fillna(0)
    ).astype(int)

    # gated field Elo features
    pair_df["delta_field_elo_gated"] = (
        pair_df["delta_field_elo"] / (pair_df["h2h_depth"] + 1.0)
    )
    pair_df["delta_cluster_elo_gated"] = (
        pair_df["delta_cluster_elo"] / (pair_df["h2h_depth"] + 1.0)
    )
    pair_df["is_cold_start"] = (pair_df["h2h_depth"] < COLD_START_THRESHOLD).astype(float)
    pair_df["delta_field_elo_cold_start"] = pair_df["delta_field_elo"] * pair_df["is_cold_start"]

    return pair_df


BASE = ["f_recent_str", "f_recent_wr", "f_prior_str", "f_prior_wr"]

MODEL_VARIANTS = {
    "baseline": BASE,
    "gated_field_elo":         BASE + ["delta_field_elo_gated"],
    "gated_field_cluster":     BASE + ["delta_field_elo_gated", "delta_cluster_elo_gated"],
    "ungated_field_elo":       BASE + ["delta_field_elo"],
    "cold_start_gate":         BASE + ["delta_field_elo_gated", "delta_field_elo_cold_start"],
}


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, fit_intercept=False, max_iter=2000)),
    ])


def walk_forward(pair_df, features):
    event_ids = sorted(pair_df["event_idx"].dropna().unique())
    preds = []
    for eid in event_ids:
        train = pair_df[pair_df["event_idx"] < eid].dropna(subset=features + ["target"])
        test  = pair_df[pair_df["event_idx"] == eid].dropna(subset=features + ["target"])
        if len(train) < MIN_TRAIN_ROWS or len(test) == 0 or train["target"].nunique() < 2:
            continue
        mdl = make_model()
        mdl.fit(train[features], train["target"].astype(int))
        p = np.clip(mdl.predict_proba(test[features])[:, 1], EPS, 1 - EPS)
        out = test[["season", "round", "event_name", "team", "driver_a", "driver_b",
                    "target", "h2h_depth"]].copy()
        out["pred_prob"] = p
        out["pred_label"] = (p >= 0.5).astype(int)
        preds.append(out)
    if not preds:
        return None, None
    pred_df = pd.concat(preds, ignore_index=True)
    y = pred_df["target"].astype(int).values
    p = pred_df["pred_prob"].values
    return pred_df, {
        "rows": len(pred_df),
        "log_loss": round(log_loss(y, p), 5),
        "accuracy": round(accuracy_score(y, pred_df["pred_label"]), 4),
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for path in [PROCESSED_DIR / "field_elo_driver.csv",
                 PROCESSED_DIR / "cluster_elo_driver.csv"]:
        if not path.exists():
            raise FileNotFoundError(f"{path} — run scripts 23-24 first")

    wdt = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    cluster_elo = pd.read_csv(PROCESSED_DIR / "cluster_elo_driver.csv")

    for task in ["quali", "race"]:
        print(f"\n{'='*60}\nTASK: {task.upper()}\n{'='*60}")
        pair_df = build_pairwise(wdt, task, None, cluster_elo)

        results = []
        best_ll = np.inf
        best_preds = None
        best_model = None

        for name, feats in MODEL_VARIANTS.items():
            pred_df, metrics = walk_forward(pair_df, feats)
            if pred_df is None:
                print(f"  {name:35s}  SKIP")
                results.append({"task": task, "model": name, "n_features": len(feats),
                                 "rows": 0, "log_loss": None, "accuracy": None})
                continue

            print(f"  {name:35s}  log_loss={metrics['log_loss']:.5f}  acc={metrics['accuracy']:.4f}")
            results.append({"task": task, "model": name, "n_features": len(feats), **metrics})

            pred_df.to_csv(PROCESSED_DIR / f"gated_field_{task}_{name}_preds.csv", index=False)

            if metrics["log_loss"] < best_ll:
                best_ll = metrics["log_loss"]
                best_model = name
                best_preds = pred_df

        if best_preds is not None:
            best_preds.to_csv(PROCESSED_DIR / f"gated_field_{task}_best_preds.csv", index=False)
            print(f"\n  Best: {best_model}  (log_loss={best_ll:.5f})")

        # cold-start vs warm-start breakdown for best model
        if best_preds is not None:
            for depth_label, mask in [
                ("cold_start (depth<5)",  best_preds["h2h_depth"] < 5),
                ("warm_start (depth>=5)", best_preds["h2h_depth"] >= 5),
            ]:
                sub = best_preds[mask].dropna(subset=["target"])
                if len(sub) < 3:
                    continue
                y = sub["target"].astype(int).values
                p = np.clip(sub["pred_prob"].values, EPS, 1 - EPS)
                ll = log_loss(y, p)
                print(f"    {depth_label:30s}  n={len(sub):3d}  log_loss={ll:.5f}")

        # save results
        abl_df = pd.DataFrame(results)
        abl_df.to_csv(PROCESSED_DIR / f"gated_field_{task}_ablation.csv", index=False)


if __name__ == "__main__":
    main()
