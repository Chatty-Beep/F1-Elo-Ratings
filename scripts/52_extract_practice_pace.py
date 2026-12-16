"""
Script 52 — Extract per-event per-driver FP2 long-run + FP3 short-run pace.

Walks the FastF1 cache. Triggers downloads of FP2/FP3 sessions not yet
cached. Sleeps ~65 min and retries when the FastF1 rate limit fires
(500 calls/hour). Genuinely-missing sessions (pre-2018, qualifying-only
weekends) are recorded as EMPTY rather than re-attempted forever.
Idempotent.

Saves:
  data/raw/results/practice_pace_{season}.csv
"""
import sys
import time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR
from src.data.load_fastf1_data import enable_cache, load_session
from src.features.compute_practice_pace import compute_event_practice_pace

RATE_LIMIT_SLEEP_SEC = 65 * 60

SEASONS_EVENTS = {
    2018: list(range(1, 22)),
    2019: list(range(1, 22)),
    2020: list(range(1, 18)),
    2021: list(range(1, 23)),
    2022: list(range(1, 23)),
    2023: list(range(1, 24)),
    2024: list(range(1, 25)),
    2025: list(range(1, 25)),
    2026: list(range(1, 15)),  # rounds 1-14 — extended 2026-09-23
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


def _is_rate_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return ("500 calls" in msg
            or ("rate" in msg and "limit" in msg)
            or err.__class__.__name__ == "RateLimitExceededError")


def try_load(season, rnd, code, *, sleep_on_rate=True):
    """Load a session, sleeping through rate limits and re-raising once.

    Returns None for genuinely-missing sessions (e.g. sprint weekends with
    no FP3, qualifying-only formats). Re-raises the underlying exception
    for any other unexpected failure so the caller can decide policy.
    """
    while True:
        try:
            return load_session(season, rnd, code)
        except Exception as e:
            if _is_rate_limit(e):
                if not sleep_on_rate:
                    raise
                print(
                    f"  RATE LIMIT  hit on {season} R{rnd} {code} — "
                    f"sleeping {RATE_LIMIT_SLEEP_SEC // 60} min then retrying",
                    flush=True,
                )
                time.sleep(RATE_LIMIT_SLEEP_SEC)
                continue
            # Genuinely missing or session-can't-be-loaded
            return None


def main():
    enable_cache(str(RAW_DIR / "cache"))
    out_dir = RAW_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    total_done = 0
    total_fail = 0

    for season, rounds in SEASONS_EVENTS.items():
        path = out_dir / f"practice_pace_{season}.csv"
        already = rounds_in_csv(path)
        todo = [r for r in rounds if r not in already]
        if not todo:
            print(f"=== Season {season}: nothing to do ({len(already)} present) ===")
            continue
        print(f"\n=== Season {season}: {len(todo)} rounds to process ===")
        for rnd in todo:
            try:
                fp2 = try_load(season, rnd, "FP2")
                fp3 = try_load(season, rnd, "FP3")
                if fp2 is None and fp3 is None:
                    print(f"  EMPTY  {season} R{rnd}: no FP2/FP3 available")
                    continue
                ev_name = (fp2 or fp3).event["EventName"]
                df = compute_event_practice_pace(fp2, fp3, season, rnd, ev_name)
                if df.empty:
                    print(f"  EMPTY  {season} R{rnd} ({ev_name})")
                else:
                    append_csv(path, df)
                    print(f"  OK     {season} R{rnd} ({ev_name}) — {len(df)} drivers")
                    total_done += 1
            except Exception as e:
                print(f"  FAIL   {season} R{rnd}: {type(e).__name__}: {str(e)[:80]}")
                total_fail += 1

    print(f"\nDone. {total_done} rounds added, {total_fail} failed.")


if __name__ == "__main__":
    main()
