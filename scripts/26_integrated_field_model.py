"""
Script 26 — Integrated field Elo model.

Combines all new signals (field Elo, track-cluster Elo, overtaking score) with
the existing H2H priors and H2H Elo into a single pairwise walk-forward model.

Reads:
  data/processed/weekend_driver_table.csv
  data/processed/field_elo_driver.csv
  data/processed/quali_field_elo_driver.csv
  data/processed/cluster_elo_driver.csv
  data/processed/overtaking_features.csv

Writes:
  data/processed/field_model_{task}_{model}_preds.csv   (per model variant)
  data/processed/field_model_{task}_best_preds.csv      (best by log-loss)
  data/processed/field_model_ablation.csv               (summary table)

Run scripts 23–25 first.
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

MIN_TRAIN_ROWS = 80
EPS = 1e-6


# ---------------------------------------------------------------------------
# Safe accessors
# ---------------------------------------------------------------------------

def safe_str(x):
    return -float(x) if pd.notna(x) else 0.0


def safe_wr(x):
    return float(x) if pd.notna(x) else 0.5


def safe_elo(x, initial=1500.0):
    return float(x) if pd.notna(x) else initial


# ---------------------------------------------------------------------------
# Load and merge per-driver features into pairwise rows
# ---------------------------------------------------------------------------

def _merge_driver_feature(pair_df, driver_df, driver_col, feature_cols, suffix):
    """
    Merge per-driver feature table onto pair_df twice (once for driver_a, once
    for driver_b), then compute delta columns (a - b) for each feature.
    """
    merge_keys = ["season", "round", "event_name"]

    left = driver_df.rename(columns={**{c: f"{c}_a" for c in feature_cols}, "driver": "driver_a"})
    right = driver_df.rename(columns={**{c: f"{c}_b" for c in feature_cols}, "driver": "driver_b"})

    pair_df = pair_df.merge(left[merge_keys + ["driver_a"] + [f"{c}_a" for c in feature_cols]],
                            on=merge_keys + ["driver_a"], how="left")
    pair_df = pair_df.merge(right[merge_keys + ["driver_b"] + [f"{c}_b" for c in feature_cols]],
                            on=merge_keys + ["driver_b"], how="left")

    for c in feature_cols:
        pair_df[f"delta_{suffix}_{c}"] = pair_df[f"{c}_a"] - pair_df[f"{c}_b"]
    pair_df = pair_df.drop(columns=[f"{c}_a" for c in feature_cols] + [f"{c}_b" for c in feature_cols])

    return pair_df


def build_pairwise_dataset(
    df: pd.DataFrame,
    task: str,
    field_elo_df: pd.DataFrame,
    quali_field_elo_df: pd.DataFrame,
    cluster_elo_df: pd.DataFrame,
    overtaking_df: pd.DataFrame,
) -> pd.DataFrame:
    df = add_event_index(df)

    target_col = "quali_h2h_win" if task == "quali" else "racepace_h2h_win"
    delta_col = "quali_delta_sec" if task == "quali" else "race_pace_delta_sec"
    recent_delta = "rolling_quali_delta_mean" if task == "quali" else "rolling_race_pace_delta_mean"
    recent_wr = "rolling_quali_h2h_winrate" if task == "quali" else "rolling_racepace_h2h_winrate"
    prior_str = "quali_prior_strength" if task == "quali" else "race_prior_strength"
    prior_wr = "quali_prior_winrate" if task == "quali" else "race_prior_winrate"

    rows = []
    for (season, rnd, event_name, team), grp in df.groupby(
        ["season", "round", "event_name", "team"], sort=True
    ):
        if len(grp) != 2:
            continue

        grp = grp.sort_values("driver").reset_index(drop=True)
        a, b = grp.iloc[0], grp.iloc[1]

        for left, right in [(a, b), (b, a)]:
            valid_target = pd.notna(left.get(delta_col)) and pd.notna(right.get(delta_col))
            rows.append({
                "season": left["season"],
                "round": left["round"],
                "event_name": left["event_name"],
                "team": left["team"],
                "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"],
                "driver_b": right["driver"],
                "target": float(left[target_col]) if valid_target else np.nan,
                "delta_recent_strength": safe_str(left[recent_delta]) - safe_str(right[recent_delta]),
                "delta_recent_winrate": safe_wr(left[recent_wr]) - safe_wr(right[recent_wr]),
                "delta_prior_strength": (
                    (safe_str(left[prior_str]) if pd.notna(left.get(prior_str)) else 0.0) -
                    (safe_str(right[prior_str]) if pd.notna(right.get(prior_str)) else 0.0)
                ),
                "delta_prior_winrate": safe_wr(left[prior_wr]) - safe_wr(right[prior_wr]),
            })

    pair_df = pd.DataFrame(rows)

    # --- field Elo deltas ---
    if task == "quali":
        qfe = quali_field_elo_df[["season", "round", "event_name", "driver",
                                   "quali_field_elo_pre", "quali_field_elo_n_pre"]].copy()
        pair_df = _merge_driver_feature(
            pair_df, qfe, "driver",
            ["quali_field_elo_pre", "quali_field_elo_n_pre"],
            suffix="qfe"
        )
        pair_df["delta_field_elo"] = pair_df["delta_qfe_quali_field_elo_pre"]
        pair_df["delta_field_elo_n"] = pair_df["delta_qfe_quali_field_elo_n_pre"]
    else:
        rfe = field_elo_df[["season", "round", "event_name", "driver",
                              "field_elo_pre", "field_elo_n_pre"]].copy()
        pair_df = _merge_driver_feature(
            pair_df, rfe, "driver",
            ["field_elo_pre", "field_elo_n_pre"],
            suffix="rfe"
        )
        pair_df["delta_field_elo"] = pair_df["delta_rfe_field_elo_pre"]
        pair_df["delta_field_elo_n"] = pair_df["delta_rfe_field_elo_n_pre"]

    # --- cluster Elo deltas ---
    cle = cluster_elo_df[["season", "round", "event_name", "driver",
                            "cluster_elo_pre", "cluster_elo_n_pre"]].copy()
    pair_df = _merge_driver_feature(
        pair_df, cle, "driver",
        ["cluster_elo_pre", "cluster_elo_n_pre"],
        suffix="cle"
    )
    pair_df["delta_cluster_elo"] = pair_df["delta_cle_cluster_elo_pre"]
    pair_df["delta_cluster_elo_n"] = pair_df["delta_cle_cluster_elo_n_pre"]

    # --- overtaking deltas (race only; for quali use 0) ---
    if task == "race":
        ot = overtaking_df[["season", "round", "event_name", "driver",
                              "rolling_positions_gained"]].copy()
        pair_df = _merge_driver_feature(
            pair_df, ot, "driver",
            ["rolling_positions_gained"],
            suffix="ot"
        )
        pair_df["delta_overtaking"] = pair_df["delta_ot_rolling_positions_gained"]
    else:
        pair_df["delta_overtaking"] = 0.0

    # fill Elo deltas with 0 where missing (unmatched events)
    for col in ["delta_field_elo", "delta_field_elo_n",
                "delta_cluster_elo", "delta_cluster_elo_n", "delta_overtaking"]:
        pair_df[col] = pair_df[col].fillna(0.0)

    return pair_df


# ---------------------------------------------------------------------------
# Model variants
# ---------------------------------------------------------------------------

BASE_FEATURES = [
    "delta_recent_strength",
    "delta_recent_winrate",
    "delta_prior_strength",
    "delta_prior_winrate",
]

FIELD_ELO_FEATURES = [
    "delta_field_elo",
    "delta_field_elo_n",
]

CLUSTER_ELO_FEATURES = [
    "delta_cluster_elo",
    "delta_cluster_elo_n",
]

OVERTAKING_FEATURES = [
    "delta_overtaking",
]

MODEL_VARIANTS = {
    "baseline_priors": BASE_FEATURES,
    "field_elo_only": FIELD_ELO_FEATURES,
    "cluster_elo_only": CLUSTER_ELO_FEATURES,
    "field_plus_cluster": FIELD_ELO_FEATURES + CLUSTER_ELO_FEATURES,
    "base_plus_field": BASE_FEATURES + FIELD_ELO_FEATURES,
    "base_plus_field_cluster": BASE_FEATURES + FIELD_ELO_FEATURES + CLUSTER_ELO_FEATURES,
    "all_features": BASE_FEATURES + FIELD_ELO_FEATURES + CLUSTER_ELO_FEATURES + OVERTAKING_FEATURES,
}


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------

def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, fit_intercept=False, max_iter=2000)),
    ])


def walk_forward(pair_df, features, min_train=MIN_TRAIN_ROWS):
    event_ids = sorted(pair_df["event_idx"].dropna().unique())
    preds = []

    for eid in event_ids:
        train = pair_df[pair_df["event_idx"] < eid].dropna(subset=features + ["target"])
        test = pair_df[pair_df["event_idx"] == eid].dropna(subset=features + ["target"])

        if len(train) < min_train or len(test) == 0:
            continue
        if train["target"].nunique() < 2:
            continue

        mdl = make_model()
        mdl.fit(train[features], train["target"].astype(int))

        p = np.clip(mdl.predict_proba(test[features])[:, 1], EPS, 1 - EPS)
        out = test[["season", "round", "event_name", "team", "driver_a", "driver_b", "target"]].copy()
        out["pred_prob"] = p
        out["pred_label"] = (p >= 0.5).astype(int)
        preds.append(out)

    if not preds:
        return None, None

    pred_df = pd.concat(preds, ignore_index=True)
    y = pred_df["target"].astype(int).values
    metrics = {
        "rows": len(pred_df),
        "accuracy": round(accuracy_score(y, pred_df["pred_label"].astype(int)), 4),
        "log_loss": round(log_loss(y, pred_df["pred_prob"].values), 4),
    }
    return pred_df, metrics


def run_task(pair_df, task_name):
    results = []
    best_ll = np.inf
    best_model = None
    best_preds = None

    for model_name, features in MODEL_VARIANTS.items():
        pred_df, metrics = walk_forward(pair_df, features)

        row = {
            "task": task_name,
            "model": model_name,
            "n_features": len(features),
            "rows": metrics["rows"] if metrics else 0,
            "accuracy": metrics["accuracy"] if metrics else None,
            "log_loss": metrics["log_loss"] if metrics else None,
            "features": ", ".join(features),
        }
        results.append(row)

        if pred_df is not None:
            out = PROCESSED_DIR / f"field_model_{task_name}_{model_name}_preds.csv"
            pred_df.to_csv(out, index=False)

            if metrics["log_loss"] < best_ll:
                best_ll = metrics["log_loss"]
                best_model = model_name
                best_preds = pred_df

    if best_preds is not None:
        best_out = PROCESSED_DIR / f"field_model_{task_name}_best_preds.csv"
        best_preds.to_csv(best_out, index=False)
        print(f"\n  Best {task_name}: {best_model}  log_loss={best_ll:.4f}")
        print(f"  Saved: {best_out}")

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    required = {
        "weekend_driver_table": "weekend_driver_table.csv",
        "field_elo": "field_elo_driver.csv",
        "quali_field_elo": "quali_field_elo_driver.csv",
        "cluster_elo": "cluster_elo_driver.csv",
        "overtaking": "overtaking_features.csv",
    }
    for name, fname in required.items():
        path = PROCESSED_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run scripts 23–25 first.")

    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    field_elo_df = pd.read_csv(PROCESSED_DIR / "field_elo_driver.csv")
    quali_field_elo_df = pd.read_csv(PROCESSED_DIR / "quali_field_elo_driver.csv")
    cluster_elo_df = pd.read_csv(PROCESSED_DIR / "cluster_elo_driver.csv")
    overtaking_df = pd.read_csv(PROCESSED_DIR / "overtaking_features.csv")

    print("Building pairwise datasets...")
    pair_quali = build_pairwise_dataset(
        df, "quali", field_elo_df, quali_field_elo_df, cluster_elo_df, overtaking_df
    )
    pair_race = build_pairwise_dataset(
        df, "race", field_elo_df, quali_field_elo_df, cluster_elo_df, overtaking_df
    )

    pair_quali.to_csv(PROCESSED_DIR / "field_model_quali_dataset.csv", index=False)
    pair_race.to_csv(PROCESSED_DIR / "field_model_race_dataset.csv", index=False)

    print(f"  Quali dataset: {len(pair_quali)} rows")
    print(f"  Race  dataset: {len(pair_race)} rows")

    print("\n=== Running walk-forward for all model variants ===")
    quali_results = run_task(pair_quali, "quali")
    race_results = run_task(pair_race, "race")

    final = pd.concat([quali_results, race_results], ignore_index=True)
    abl_out = PROCESSED_DIR / "field_model_ablation.csv"
    final.to_csv(abl_out, index=False)

    print("\n\nField model ablation results:")
    print(final[["task", "model", "n_features", "rows", "accuracy", "log_loss"]].to_string(index=False))
    print(f"\nSaved ablation table: {abl_out}")


if __name__ == "__main__":
    main()
