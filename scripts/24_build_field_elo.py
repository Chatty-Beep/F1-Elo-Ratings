"""
Script 24 — Build field-relative and track-cluster Elo ratings.

Reads:  data/raw/results/race_results_{season}.csv  for each season in SEASONS
        data/raw/results/quali_{season}.csv         for each season in SEASONS

Writes: data/processed/field_elo_driver.csv          — per-driver global race field Elo
        data/processed/quali_field_elo_driver.csv    — per-driver global quali field Elo
        data/processed/cluster_elo_driver.csv        — per-driver track-cluster race Elo

Run script 23 first to generate the race_results CSVs.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR, PROCESSED_DIR
from src.ratings.field_elo import (
    compute_expanding_field_elo,
    compute_expanding_quali_field_elo,
    compute_expanding_cluster_elo,
)

K_FIELD = 4.0
K_CLUSTER = 6.0

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def load_race_results() -> pd.DataFrame:
    parts = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"race_results_{season}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — run script 23 first."
            )
        parts.append(pd.read_csv(path))
    df = pd.concat(parts, ignore_index=True)
    # ensure boolean columns survive CSV round-trip
    df["classified"] = df["classified"].astype(bool)
    df["did_start"] = df["did_start"].astype(bool)
    return df


def load_quali_results() -> pd.DataFrame:
    parts = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"quali_{season}.csv"
        df = pd.read_csv(path)
        df["season"] = season
        parts.append(df[["season", "round", "event_name", "driver", "quali_position"]])
    return pd.concat(parts, ignore_index=True)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading race results...")
    race_df = load_race_results()
    print(f"  {len(race_df)} driver-race rows across {race_df['event_name'].nunique()} events")

    print("Loading quali results...")
    quali_df = load_quali_results()

    # --- Global race field Elo ---
    print("\nComputing global race field Elo  (K={K_FIELD})...")
    field_elo = compute_expanding_field_elo(race_df, k_factor=K_FIELD)
    out_field = PROCESSED_DIR / "field_elo_driver.csv"
    field_elo.to_csv(out_field, index=False)
    print(f"  Saved: {out_field}  ({len(field_elo)} rows)")

    print("\nField Elo summary (pre-event, last event per driver):")
    summary = (
        field_elo.sort_values("event_idx")
        .groupby("driver")
        .last()
        .reset_index()[["driver", "field_elo_pre", "field_elo_n_pre"]]
        .sort_values("field_elo_pre", ascending=False)
    )
    print(summary.to_string(index=False))

    # --- Global quali field Elo ---
    print("\nComputing global quali field Elo  (K={K_FIELD})...")
    quali_elo = compute_expanding_quali_field_elo(quali_df, k_factor=K_FIELD)
    out_quali = PROCESSED_DIR / "quali_field_elo_driver.csv"
    quali_elo.to_csv(out_quali, index=False)
    print(f"  Saved: {out_quali}  ({len(quali_elo)} rows)")

    print("\nQuali Field Elo summary:")
    q_summary = (
        quali_elo.sort_values("event_idx")
        .groupby("driver")
        .last()
        .reset_index()[["driver", "quali_field_elo_pre", "quali_field_elo_n_pre"]]
        .sort_values("quali_field_elo_pre", ascending=False)
    )
    print(q_summary.to_string(index=False))

    # --- Track-cluster Elo ---
    print(f"\nComputing track-cluster Elo  (K={K_CLUSTER})...")
    cluster_elo = compute_expanding_cluster_elo(race_df, k_factor=K_CLUSTER)
    out_cluster = PROCESSED_DIR / "cluster_elo_driver.csv"
    cluster_elo.to_csv(out_cluster, index=False)
    print(f"  Saved: {out_cluster}  ({len(cluster_elo)} rows)")

    print("\nCluster Elo summary (last value per driver × cluster):")
    cl_summary = (
        cluster_elo.sort_values("event_idx")
        .groupby(["driver", "track_cluster"])
        .last()
        .reset_index()[["driver", "track_cluster", "cluster_elo_pre", "cluster_elo_n_pre"]]
        .sort_values(["track_cluster", "cluster_elo_pre"], ascending=[True, False])
    )
    print(cl_summary.to_string(index=False))


if __name__ == "__main__":
    main()
