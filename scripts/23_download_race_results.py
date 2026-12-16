import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR
from src.data.load_fastf1_data import enable_cache, load_session
from src.data.extract_race_results import extract_race_results

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
EVENTS_BY_SEASON = {
    2018: list(range(1, 22)),
    2019: list(range(1, 22)),
    2020: list(range(1, 18)),
    2021: list(range(1, 23)),
    2022: list(range(1, 23)),
    2023: list(range(1, 24)),
    2024: list(range(1, 25)),
    2025: list(range(1, 25)),
    # WARNING: scripts/23 is DESTRUCTIVE (rebuilds every season 2018-2026 from the cache and
    # overwrites race_results_*.csv with no merge). Do NOT run it. Use scripts/download_data.py
    # (append-with-dedup) as the safe path for new rounds.
    2026: list(range(1, 24)),
}


def main():
    cache_dir = RAW_DIR / "cache"
    enable_cache(str(cache_dir))

    results_dir = RAW_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    for season in SEASONS:
        print(f"\n=== Season {season} race results ===")
        all_results = []

        for rnd in EVENTS_BY_SEASON[season]:
            try:
                print(f"  Round {rnd}...")
                r_session = load_session(season, rnd, "R")
                result_df = extract_race_results(
                    r_session, season, rnd, r_session.event["EventName"]
                )
                all_results.append(result_df)
                print(f"  OK  round {rnd} — {len(result_df)} drivers")
            except Exception as e:
                print(f"  FAIL round {rnd}: {e}")

        if all_results:
            df = pd.concat(all_results, ignore_index=True)
            out = results_dir / f"race_results_{season}.csv"
            df.to_csv(out, index=False)
            print(f"Saved {out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
