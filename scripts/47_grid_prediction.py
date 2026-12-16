"""
Script 47 — Full-grid finishing-position prediction.

Until now the project has only made pairwise teammate-vs-teammate predictions.
This script predicts each driver's *finish position* in the race, walk-forward,
unlocking new outputs the pairwise model cannot produce:
  - winner picks (top-1)
  - podium picks (top-3)
  - full-grid Spearman rank correlation with actual finishing order

Approach (deliberately simple — pairwise SOTA already nailed the marginal
win-prob problem; here we tackle the *ranking* problem):
  - For each event, train a HistGradientBoostingRegressor on prior events'
    (per-driver features) -> finish_position
  - Predict finish positions for current event drivers
  - Rank by predicted position (low = ahead)

Symmetry note: finishing position is per-driver (not per-pair), so the
pairwise antisymmetry constraint does not apply here.  This is a different
problem with its own evaluation framework.

Saves:
  data/processed/grid_predictions.csv     (per-driver per-event predictions)
  data/processed/grid_event_metrics.csv   (per-event hit-rates, rank corr)
  data/processed/grid_summary.csv         (overall hit-rates, mean rank err)
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import spearmanr

from src.config import RAW_DIR, PROCESSED_DIR

MIN_TRAIN_ROWS = 100


def load_data():
    wdt = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    field_elo = pd.read_csv(PROCESSED_DIR / "field_elo_driver.csv")
    cluster_elo = pd.read_csv(PROCESSED_DIR / "cluster_elo_driver.csv")

    # join field elo onto wdt
    wdt = wdt.merge(
        field_elo[["season", "round", "event_name", "driver",
                   "field_elo_pre", "field_elo_n_pre"]],
        on=["season", "round", "event_name", "driver"], how="left"
    )
    wdt = wdt.merge(
        cluster_elo[["season", "round", "event_name", "driver",
                     "cluster_elo_pre", "cluster_elo_n_pre"]],
        on=["season", "round", "event_name", "driver"], how="left"
    )
    # Plackett-Luce holistic rating (script 48)
    pl_path = PROCESSED_DIR / "pl_elo_driver.csv"
    if pl_path.exists():
        pl = pd.read_csv(pl_path)
        wdt = wdt.merge(
            pl[["season", "round", "event_name", "driver", "pl_skill_pre", "pl_n_pre"]],
            on=["season", "round", "event_name", "driver"], how="left"
        )

    # finish_position is already in wdt via add_racecraft_features.
    # Skip the merge to avoid column collision.

    # add per-event index (sortable)
    events = (wdt[["season", "round", "event_name"]]
              .drop_duplicates()
              .sort_values(["season", "round"])
              .reset_index(drop=True))
    events["event_idx"] = np.arange(1, len(events) + 1)
    wdt = wdt.merge(events, on=["season", "round", "event_name"], how="left")
    return wdt


# Per-driver scalar features that should be informative for finish position.
# Mostly driver-level form proxies; we exclude per-team shared features
# unless they vary by driver.
FEATURES = [
    "field_elo_pre", "field_elo_n_pre",
    "cluster_elo_pre", "cluster_elo_n_pre",
    "pl_skill_pre", "pl_n_pre",
    "rolling_sector1_skill", "rolling_sector2_skill", "rolling_sector3_skill",
    "event_sector1_demand", "event_sector2_demand", "event_sector3_demand",
    "rolling_deg_skill",
    "rolling_defense_quality", "rolling_attack_quality", "rolling_racecraft_net",
    # Practice features omitted — only 28 of 148 events have FP2/FP3 cached,
    # adding them as hard features collapses grid coverage to 131 rows.
    "rolling_quali_delta_mean", "rolling_race_pace_delta_mean",
    "rolling_quali_h2h_winrate", "rolling_racepace_h2h_winrate",
    "quali_prior_strength", "quali_prior_winrate",
    "race_prior_strength", "race_prior_winrate",
    "quali_decayed_prior_strength", "quali_decayed_prior_winrate",
    "race_decayed_prior_strength", "race_decayed_prior_winrate",
    "rolling_positions_gained_mean", "rolling_dnf_rate",
    "quali_delta_volatility", "race_pace_delta_volatility",
    "quali_delta_momentum", "race_pace_delta_momentum",
    "style_asymmetry",
    "cluster_quali_delta_mean", "cluster_race_pace_delta_mean",
    "team_rolling_quali_strength", "team_rolling_race_strength",
    "is_high_speed_track", "is_traction_track", "is_high_deg_track",
    "is_wet_event", "is_dry_event",
    "straight_demand", "slow_demand", "high_speed_demand",
    "traction_demand", "deg_severity",
]


def walk_forward_grid(df: pd.DataFrame):
    df = df.copy()
    df = df[df["finish_position"].notna()].copy()
    df["finish_position"] = df["finish_position"].astype(float)

    feats = [f for f in FEATURES if f in df.columns]
    df = df.dropna(subset=feats + ["finish_position"]).copy()

    event_ids = sorted(df["event_idx"].unique())
    preds = []

    for eid in event_ids:
        train = df[df["event_idx"] < eid]
        test  = df[df["event_idx"] == eid]
        if len(train) < MIN_TRAIN_ROWS or len(test) < 5:
            continue

        mdl = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=200,
            l2_regularization=1.0, random_state=0,
        )
        mdl.fit(train[feats].values, train["finish_position"].values)
        p = mdl.predict(test[feats].values)

        out = test[["season", "round", "event_name", "driver", "team",
                    "finish_position"]].copy()
        out["pred_position_score"] = p
        # rank within event by predicted score (lowest = predicted to finish first)
        out["pred_rank"] = out["pred_position_score"].rank(method="min")
        preds.append(out)

    if not preds:
        return None, None, None
    pred_df = pd.concat(preds, ignore_index=True)

    # per-event metrics
    rows = []
    for (s, r, ev), grp in pred_df.groupby(["season", "round", "event_name"]):
        if len(grp) < 5:
            continue
        actual = grp["finish_position"].values
        predicted_rank = grp["pred_rank"].values
        rho, _ = spearmanr(actual, predicted_rank, nan_policy="omit")

        # winner: actual finish_position == 1
        actual_winner = grp.loc[grp["finish_position"] == 1, "driver"].tolist()
        predicted_winner = grp.loc[grp["pred_rank"] == 1, "driver"].tolist()
        winner_hit = (
            len(set(actual_winner) & set(predicted_winner)) > 0
            if actual_winner and predicted_winner else None
        )

        # podium: top 3 actual vs top 3 predicted
        actual_podium = set(grp.loc[grp["finish_position"] <= 3, "driver"].tolist())
        predicted_podium = set(grp.loc[grp["pred_rank"] <= 3, "driver"].tolist())
        podium_overlap = len(actual_podium & predicted_podium) if actual_podium else None

        # mean absolute rank error (rank vs predicted_rank)
        actual_rank = grp["finish_position"].rank(method="min").values
        mae = float(np.mean(np.abs(actual_rank - predicted_rank)))

        rows.append({
            "season": s, "round": r, "event_name": ev,
            "n_drivers": len(grp),
            "spearman_rho": rho,
            "winner_hit": winner_hit,
            "podium_overlap": podium_overlap,  # 0..3
            "mean_abs_rank_err": mae,
        })

    metrics_df = pd.DataFrame(rows)

    # overall summary
    summary = {
        "n_events": len(metrics_df),
        "mean_spearman_rho": float(metrics_df["spearman_rho"].mean()),
        "winner_hit_rate": float(metrics_df["winner_hit"].dropna().mean()),
        "mean_podium_overlap": float(metrics_df["podium_overlap"].dropna().mean()),
        "mean_abs_rank_err": float(metrics_df["mean_abs_rank_err"].mean()),
        "n_predictions": len(pred_df),
    }
    return pred_df, metrics_df, summary


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading...")
    wdt = load_data()
    print(f"  rows: {len(wdt)}, with finish_position: {wdt['finish_position'].notna().sum()}")

    print("\nWalk-forward grid prediction...")
    pred_df, metrics_df, summary = walk_forward_grid(wdt)
    if pred_df is None:
        print("  insufficient data")
        return

    pred_df.to_csv(PROCESSED_DIR / "grid_predictions.csv", index=False)
    metrics_df.to_csv(PROCESSED_DIR / "grid_event_metrics.csv", index=False)
    pd.DataFrame([summary]).to_csv(PROCESSED_DIR / "grid_summary.csv", index=False)

    print("\n=== GRID PREDICTION SUMMARY ===")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k:25s} {v:.4f}")
        else:
            print(f"  {k:25s} {v}")

    print("\nNull-baseline reference (random ranker):")
    print(f"  winner_hit_rate (1/N drivers, ~20): ~0.05")
    print(f"  mean_podium_overlap (3*3/N, ~20):   ~0.45")
    print(f"  mean_spearman_rho (random):          0.00")


if __name__ == "__main__":
    main()
