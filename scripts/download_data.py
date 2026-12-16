"""
Consolidated FastF1 data downloader.

Downloads qualifying results, race-pace laps, and race results for the
seasons/rounds configured below. Idempotent — it reads existing per-season
CSVs and only processes missing rounds, so you can safely re-run it to
resume after a crash or a rate-limit pause.

Handles FastF1's 500-calls/hour limit by sleeping ~65 min when the limit
is hit, then resuming automatically.

Run from the repo root:
    python scripts/download_data.py
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR
from src.data.load_fastf1_data import enable_cache, load_session
from src.data.extract_quali_results import extract_quali_results
from src.data.extract_race_results import extract_race_results
from src.features.compute_race_pace import compute_representative_race_pace


SEASONS_EVENTS = {
    # 2017 omitted: FastF1 live-timing data starts in 2018, so lap-level pace
    # cannot be computed for 2017 sessions even though metadata loads.
    2018: list(range(1, 22)),  # 21 rounds  -- added 2026-04-23 for 7-season extension
    2019: list(range(1, 22)),  # 21 rounds
    2020: list(range(1, 18)),  # 17 rounds
    2021: list(range(1, 23)),  # 22 rounds
    2022: list(range(1, 23)),  # 22 rounds
    2023: list(range(1, 24)),  # 23 rounds
    2024: list(range(1, 25)),  # 24 rounds
    2025: list(range(1, 25)),  # 24 rounds — added 2026-04-23 for OOS validation
    2026: list(range(1, 24)),  # rounds 1-23 (R15+ extended 2026-12-05) — extended 2026-09-23 (R8 AUT, R9 GBR, R10 BEL, R11 HUN, R12 NED, R13 ITA, R14 ESP2); prior cut was R7 on 2026-06-25
}

# Sleep when the FastF1/Ergast rate limit error fires.
# Fastf1 tracks 500 calls / rolling hour; waiting 65 min is a safe ceiling.
RATE_LIMIT_SLEEP_SEC = 65 * 60


def rounds_in_csv(path: Path) -> set[int]:
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path, usecols=["round"])
    except Exception:
        return set()
    return set(int(r) for r in df["round"].dropna().unique())


def missing_rounds(season: int, target: list[int], results_dir: Path) -> list[int]:
    """Return rounds not yet present in *any* of the three per-season CSVs."""
    q_path = results_dir / f"quali_{season}.csv"
    p_path = results_dir / f"race_pace_{season}.csv"
    r_path = results_dir / f"race_results_{season}.csv"

    q = rounds_in_csv(q_path)
    p = rounds_in_csv(p_path)
    r = rounds_in_csv(r_path)

    have_all_three = q & p & r
    return [rnd for rnd in target if rnd not in have_all_three]


def append_csv(path: Path, new_df: pd.DataFrame) -> None:
    """Append new rows, de-duplicating by (season, round, driver).

    Each row is per-driver — deduping on (season, round) alone would collapse
    all drivers in a round to a single row, which was a real bug.
    """
    if new_df is None or new_df.empty:
        return
    if path.exists():
        old = pd.read_csv(path)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    dedup_keys = [k for k in ["season", "round", "driver"] if k in combined.columns]
    combined = combined.drop_duplicates(subset=dedup_keys, keep="last")
    combined = combined.sort_values(["season", "round"] + (["driver"] if "driver" in combined.columns else [])).reset_index(drop=True)
    combined.to_csv(path, index=False)


def is_rate_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return "500 calls" in msg or "rate" in msg and "limit" in msg


def process_round(season: int, rnd: int, results_dir: Path) -> bool:
    """Download and save one round. Returns True on success."""
    q_path = results_dir / f"quali_{season}.csv"
    p_path = results_dir / f"race_pace_{season}.csv"
    r_path = results_dir / f"race_results_{season}.csv"

    q_session = load_session(season, rnd, "Q")
    event_name = q_session.event["EventName"]
    q_df = extract_quali_results(q_session, season, rnd, event_name)

    r_session = load_session(season, rnd, "R")
    pace_df = compute_representative_race_pace(
        r_session, season, rnd, event_name
    )
    result_df = extract_race_results(r_session, season, rnd, event_name)

    append_csv(q_path, q_df)
    append_csv(p_path, pace_df)
    append_csv(r_path, result_df)
    return True


def main():
    cache_dir = RAW_DIR / "cache"
    enable_cache(str(cache_dir))

    results_dir = RAW_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Plan the work
    plan = {}
    for season, rounds in SEASONS_EVENTS.items():
        missing = missing_rounds(season, rounds, results_dir)
        if missing:
            plan[season] = missing

    total_missing = sum(len(v) for v in plan.values())
    if total_missing == 0:
        print("All seasons/rounds already downloaded. Nothing to do.")
        return

    print(f"Plan: {total_missing} missing rounds across {len(plan)} seasons")
    for s, rs in plan.items():
        print(f"  {s}: {len(rs)} rounds  ({rs[0]}..{rs[-1]})")
    print()

    done = 0
    failed = []

    for season in sorted(plan):
        print(f"\n=== Season {season} ===")
        for rnd in plan[season]:
            attempt = 0
            while True:
                attempt += 1
                try:
                    print(f"  [{done + 1}/{total_missing}] {season} round {rnd}...", flush=True)
                    process_round(season, rnd, results_dir)
                    done += 1
                    print(f"  OK  {season} round {rnd}", flush=True)
                    break
                except Exception as e:
                    if is_rate_limit(e) and attempt == 1:
                        print(
                            f"  RATE LIMIT on {season} round {rnd} "
                            f"— sleeping {RATE_LIMIT_SLEEP_SEC // 60} min, then retrying",
                            flush=True,
                        )
                        time.sleep(RATE_LIMIT_SLEEP_SEC)
                        continue
                    print(f"  FAIL  {season} round {rnd}: {e}", flush=True)
                    failed.append((season, rnd, str(e)))
                    break

    print(f"\nDone. {done} succeeded, {len(failed)} failed.")
    if failed:
        print("Failures:")
        for s, r, e in failed:
            print(f"  {s} round {r}: {e}")


if __name__ == "__main__":
    main()
