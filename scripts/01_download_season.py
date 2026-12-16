import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR
from src.data.load_fastf1_data import enable_cache, load_session
from src.data.extract_quali_results import extract_quali_results
from src.features.compute_race_pace import compute_representative_race_pace

SEASONS = [2019, 2020, 2021, 2022, 2023, 2024]
EVENTS_BY_SEASON = {
    2019: list(range(1, 21 + 1)),
    2020: list(range(1, 17 + 1)),
    2021: list(range(1, 22 + 1)),
    2022: list(range(1, 22 + 1)),
    2023: list(range(1, 23 + 1)),
    2024: list(range(1, 24 + 1)),
}

def main():
    cache_dir = RAW_DIR / "cache"
    enable_cache(str(cache_dir))

    results_dir = RAW_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    for season in SEASONS:
        print(f"\n=== Downloading season {season} ===")

        all_quali = []
        all_pace = []

        for rnd in EVENTS_BY_SEASON[season]:
            try:
                print(f"Processing season {season}, round {rnd}...")

                q_session = load_session(season, rnd, "Q")
                q_df = extract_quali_results(
                    q_session, season, rnd, q_session.event["EventName"]
                )
                all_quali.append(q_df)

                r_session = load_session(season, rnd, "R")
                p_df = compute_representative_race_pace(
                    r_session, season, rnd, r_session.event["EventName"]
                )
                all_pace.append(p_df)

                print(f"Finished season {season}, round {rnd}")

            except Exception as e:
                print(f"Failed season {season}, round {rnd}: {e}")

        if all_quali:
            quali_df = pd.concat(all_quali, ignore_index=True)
            quali_df.to_csv(results_dir / f"quali_{season}.csv", index=False)

        if all_pace:
            pace_df = pd.concat(all_pace, ignore_index=True)
            pace_df.to_csv(results_dir / f"race_pace_{season}.csv", index=False)

        print(f"Saved season {season} files.")

if __name__ == "__main__":
    main()