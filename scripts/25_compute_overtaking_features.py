"""
Script 25 — Compute rolling overtaking / positions-gained features.

Reads:  data/raw/results/race_results_{2023,2024}.csv

Writes: data/processed/overtaking_features.csv
          columns: season, round, event_name, driver,
                   positions_gained, rolling_positions_gained

Run script 23 first.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR, PROCESSED_DIR
from src.features.compute_overtaking_scores import compute_overtaking_features

WINDOW = 5
SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def load_race_results() -> pd.DataFrame:
    parts = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"race_results_{season}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run script 23 first.")
        df = pd.read_csv(path)
        df["classified"] = df["classified"].astype(bool)
        df["did_start"] = df["did_start"].astype(bool)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading race results...")
    race_df = load_race_results()

    print(f"Computing overtaking features (rolling window={WINDOW})...")
    ot = compute_overtaking_features(race_df, window=WINDOW)

    out = PROCESSED_DIR / "overtaking_features.csv"
    ot.to_csv(out, index=False)
    print(f"Saved: {out}  ({len(ot)} rows)")

    print("\nOverall rolling_positions_gained per driver (last value):")
    summary = (
        ot.sort_values(["driver", "season", "round"])
        .groupby("driver")
        .last()
        .reset_index()[["driver", "positions_gained", "rolling_positions_gained"]]
        .sort_values("rolling_positions_gained", ascending=False)
    )
    print(summary.to_string(index=False))

    print(f"\nMean positions gained across all classified races: "
          f"{ot['positions_gained'].mean():.2f}")


if __name__ == "__main__":
    main()
