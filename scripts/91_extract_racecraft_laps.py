"""
Script 91 — Extract per-lap racecraft DETAIL from the FastF1 lap-by-lap cache.

The existing racecraft extractor computes per-lap defensive duels and discards
them, keeping only the summed defense_quality. This re-extracts and SAVES the
per-lap detail (who held whom, how much faster, held vs conceded) so the
defense/attack axes can use a proper HOLD-RATE (held ÷ pressure-faced) instead
of raw seconds-of-defending — which fixes the opportunity bias where slow-car
drivers under constant pressure rack up a high raw score.

Reads the existing FastF1 cache only (no downloads). Idempotent: skips seasons
already extracted. Saves data/raw/results/racecraft_laps_{season}.csv.
"""
import sys
import time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR
from src.data.load_fastf1_data import enable_cache, load_session
from src.features.compute_racecraft_quality import compute_event_racecraft_laps

SEASONS_EVENTS = {
    2018: list(range(1, 22)), 2019: list(range(1, 22)), 2020: list(range(1, 18)),
    2021: list(range(1, 23)), 2022: list(range(1, 23)), 2023: list(range(1, 24)),
    2024: list(range(1, 25)), 2025: list(range(1, 25)), 2026: list(range(1, 24)),
}
RATE_LIMIT_SLEEP_SEC = 65 * 60


def main():
    enable_cache(str(RAW_DIR / "cache"))
    results_dir = RAW_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    for season, rounds in SEASONS_EVENTS.items():
        out_path = results_dir / f"racecraft_laps_{season}.csv"
        if out_path.exists():
            print(f"  {season}: exists, skipping")
            continue
        frames = []
        for rnd in rounds:
            attempt = 0
            while True:
                attempt += 1
                try:
                    sess = load_session(season, rnd, "R")
                    ev = sess.event["EventName"]
                    detail = compute_event_racecraft_laps(sess, season, rnd, ev)
                    frames.append(detail)
                    print(f"  OK {season} R{rnd} {ev} — {len(detail)} duels", flush=True)
                    break
                except Exception as e:
                    msg = str(e).lower()
                    if ("500 calls" in msg or "rate" in msg) and attempt == 1:
                        print(f"  RATE LIMIT {season} R{rnd}; sleeping 65 min", flush=True)
                        time.sleep(RATE_LIMIT_SLEEP_SEC); continue
                    print(f"  FAIL {season} R{rnd}: {e}", flush=True)
                    break
        if frames:
            df = pd.concat(frames, ignore_index=True)
            df.to_csv(out_path, index=False)
            print(f"Saved {out_path} ({len(df)} duels)")


if __name__ == "__main__":
    main()
