"""
Script 51 — Extract per-driver per-event defense/attack quality.

Walks the FastF1 cache. Idempotent (skips already-processed rounds).

Saves:
  data/raw/results/racecraft_{season}.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR
from src.data.load_fastf1_data import enable_cache, load_session
from src.features.compute_racecraft_quality import compute_event_racecraft

SEASONS_EVENTS = {
    2018: list(range(1, 22)),
    2019: list(range(1, 22)),
    2020: list(range(1, 18)),
    2021: list(range(1, 23)),
    2022: list(range(1, 23)),
    2023: list(range(1, 24)),
    2024: list(range(1, 25)),
    2025: list(range(1, 25)),
    2026: list(range(1, 24)),
}


def rounds_in_csv(path: Path) -> set[int]:
    if not path.exists():
        return set()
    try:
        return set(int(r) for r in pd.read_csv(path, usecols=["round"])["round"].dropna().unique())
    except Exception:
        return set()


def append_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    if path.exists():
        old = pd.read_csv(path)
        combined = pd.concat([old, df], ignore_index=True)
    else:
        combined = df
    combined = combined.drop_duplicates(subset=["season", "round", "driver"], keep="last")
    combined = combined.sort_values(["season", "round", "driver"]).reset_index(drop=True)
    combined.to_csv(path, index=False)


def main():
    enable_cache(str(RAW_DIR / "cache"))
    out_dir = RAW_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    total_done = 0
    total_fail = 0

    for season, rounds in SEASONS_EVENTS.items():
        path = out_dir / f"racecraft_{season}.csv"
        already = rounds_in_csv(path)
        todo = [r for r in rounds if r not in already]
        if not todo:
            print(f"=== Season {season}: nothing to do ({len(already)} present) ===")
            continue
        print(f"\n=== Season {season}: {len(todo)} rounds to process ===")
        for rnd in todo:
            try:
                r_session = load_session(season, rnd, "R")
                ev = r_session.event["EventName"]
                df = compute_event_racecraft(r_session, season, rnd, ev)
                if df.empty:
                    print(f"  EMPTY  {season} R{rnd} ({ev})")
                else:
                    append_csv(path, df)
                    print(f"  OK     {season} R{rnd} ({ev}) — {len(df)} drivers")
                    total_done += 1
            except Exception as e:
                print(f"  FAIL   {season} R{rnd}: {e}")
                total_fail += 1

    print(f"\nDone. {total_done} rounds added, {total_fail} failed.")


if __name__ == "__main__":
    main()
