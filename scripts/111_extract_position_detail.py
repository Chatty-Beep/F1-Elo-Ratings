"""
Script 111 — LAP-BY-LAP POSITION DETAIL (raw material for a real defense signal).

`racecraft_laps_{season}.csv` (script 51) only knows "the car behind was faster
this lap, did it get past". That is a one-lap, pace-only proxy. What actually
defines defending is *proximity sustained over consecutive laps*: how close the
attacker was, for how many laps, on which tyre, under green flag. This script
extracts that.

For every race 2018-2026, one row per (driver, lap):
    position, lap_time_sec, track_status
    driver_ahead / gap_ahead_sec / in_drs_window   (attack side, <=1.0s)
    driver_behind / gap_behind_sec / under_pressure (defense side, <=1.0s)
    stint, compound, tyre_life, pit_lap

GAP METHOD: FastF1's `Lap.Time` is the session clock at the start/finish line
crossing that completes the lap, so within one LapNumber the difference of two
drivers' `Time` values IS the on-track gap at the line. Drivers are ordered by
`Time` within each LapNumber (not by the official `Position` column) so gaps are
non-negative by construction, and comparisons only ever happen between cars on
the same lap count — a lapped car sorts to the back of its group and so never
registers as a spurious battle. Full rationale and caveats (pit laps, SC laps,
DRS-detection-point approximation) are documented in
`src/features/position_detail.py`.

`driver_ahead` / `driver_behind` are carried beyond the minimal column list
because a defense signal needs to know *who* was being defended against, and
`pit_lap` because otherwise pit-inflated gaps are indistinguishable from real
ones.

Parallel over races (joblib, n_jobs=14). The per-race logic lives in
`src/features/position_detail.py` so joblib worker PROCESSES can import it —
a numbered script cannot be re-imported in a worker.

Idempotent: skips seasons whose CSV already exists.

Saves: data/raw/results/position_detail_{season}.csv
"""
import os
import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

from src.config import RAW_DIR
from src.features.position_detail import (
    POSITION_DETAIL_COLS,
    battle_stints,
    compute_position_detail,
    load_position_detail,
)

# 2023 is listed as 23 rounds project-wide but only 22 were actually run
# (Emilia Romagna was cancelled); round 23 does not exist in FastF1 and every
# other results file in data/raw/results tops out at round 22.
SEASONS_ROUNDS = {
    2018: 21, 2019: 21, 2020: 17, 2021: 22, 2022: 22,
    2023: 22, 2024: 24, 2025: 24, 2026: 14,
}
N_JOBS = 14


def process_event(season: int, rnd: int):
    """Runs in a joblib worker process. Returns (df, status_string)."""
    import warnings as _w
    _w.filterwarnings("ignore")
    import logging
    logging.getLogger("fastf1").setLevel(logging.ERROR)

    from src.config import RAW_DIR as _RAW
    from src.data.load_fastf1_data import enable_cache, load_session
    from src.features.position_detail import compute_position_detail as _cpd

    enable_cache(str(_RAW / "cache"))
    try:
        # laps-only load: ~1s/race from warm cache instead of ~10s
        s = load_session(season, rnd, "R", telemetry=False, weather=False,
                         messages=False)
        event_name = str(s.event["EventName"])
        df = _cpd(s, season, rnd, event_name)
        if df.empty:
            return None, f"EMPTY  {season} R{rnd} ({event_name})"
        return df, f"OK     {season} R{rnd} ({event_name}) — {len(df)} driver-laps"
    except Exception as e:
        return None, f"FAIL   {season} R{rnd}: {type(e).__name__}: {e}"


def main():
    out_dir = RAW_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    todo_seasons = [s for s in SEASONS_ROUNDS
                    if not (out_dir / f"position_detail_{s}.csv").exists()]
    if not todo_seasons:
        print("All seasons already extracted — nothing to do.")
    else:
        jobs = [(s, r) for s in todo_seasons for r in range(1, SEASONS_ROUNDS[s] + 1)]
        print(f"Extracting position detail for {len(jobs)} races "
              f"(seasons {todo_seasons}) on {N_JOBS} workers...\n")

        results = Parallel(n_jobs=N_JOBS, verbose=5)(
            delayed(process_event)(s, r) for s, r in jobs
        )

        frames, n_ok, n_fail, n_empty = [], 0, 0, 0
        for df, msg in results:
            if msg.startswith("OK"):
                n_ok += 1
                frames.append(df)
            elif msg.startswith("FAIL"):
                n_fail += 1
                print("  " + msg)
            else:
                n_empty += 1
                print("  " + msg)

        if frames:
            allr = pd.concat(frames, ignore_index=True)
            allr = allr[POSITION_DETAIL_COLS].sort_values(
                ["season", "round", "lap", "position"]).reset_index(drop=True)
            for season, g in allr.groupby("season"):
                p = out_dir / f"position_detail_{season}.csv"
                g.to_csv(p, index=False)
                print(f"  saved {p.name}: {len(g):,} driver-laps, "
                      f"{g.groupby('round').ngroups} races, "
                      f"{p.stat().st_size / 1e6:.1f} MB")
        print(f"\nRaces: {n_ok} ok, {n_empty} empty, {n_fail} failed.")

    # ---------------- summary over everything on disk ----------------
    print("\n" + "=" * 72)
    print("POSITION DETAIL — FILES ON DISK")
    print("=" * 72)
    total_rows, total_bytes = 0, 0
    for s in sorted(SEASONS_ROUNDS):
        p = out_dir / f"position_detail_{s}.csv"
        if not p.exists():
            print(f"  {s}: MISSING")
            continue
        d = load_position_detail(out_dir, [s])
        sz = p.stat().st_size
        total_rows += len(d)
        total_bytes += sz
        green = d[(d["track_status"] == "1") & (~d["pit_lap"])]
        print(f"  {s}: {len(d):>7,} driver-laps  {d['round'].nunique():>3} races  "
              f"{sz/1e6:>6.1f} MB   green_nonpit={len(green):>7,}  "
              f"in_drs_window(all)={d['in_drs_window'].mean():.3f}  "
              f"(green)={green['in_drs_window'].mean():.3f}")
    print(f"  {'TOTAL':<5} {total_rows:>7,} driver-laps  "
          f"{total_bytes/1e6:>6.1f} MB")

    # ---------------- acceptance test: 2021 Hungary, ALO vs HAM ----------------
    print("\n" + "=" * 72)
    print("ACCEPTANCE TEST — 2021 Hungarian GP: ALO defends HAM")
    print("=" * 72)
    p21 = out_dir / "position_detail_2021.csv"
    if not p21.exists():
        print("  position_detail_2021.csv missing — cannot run acceptance test.")
        return
    d21 = load_position_detail(out_dir, [2021])
    hun = d21[d21["event_name"].str.contains("Hungarian", case=False, na=False)]
    if hun.empty:
        print("  Hungarian GP not found in 2021 file.")
        return
    rnd = int(hun["round"].iloc[0])
    print(f"  event: {hun['event_name'].iloc[0]} (2021 round {rnd}), "
          f"{len(hun):,} driver-laps, {hun['lap'].max()} laps\n")

    # attacker view: HAM's row, car ahead is ALO, within 1.0s
    atk = hun[(hun["driver"] == "HAM") & (hun["driver_ahead"] == "ALO")
              & (hun["in_drs_window"])].sort_values("lap")
    # defender view: ALO's row, car behind is HAM, within 1.0s (must be identical)
    dfn = hun[(hun["driver"] == "ALO") & (hun["driver_behind"] == "HAM")
              & (hun["under_pressure"])].sort_values("lap")

    print("  HAM within 1.0s behind ALO (attacker-side rows):")
    print(f"    laps: {sorted(atk['lap'].tolist())}")
    print(f"    n_laps = {len(atk)}, "
          f"range {atk['lap'].min()}-{atk['lap'].max()}, "
          f"min gap {atk['gap_ahead_sec'].min():.3f}s, "
          f"mean gap {atk['gap_ahead_sec'].mean():.3f}s")
    print("  ALO with HAM within 1.0s behind (defender-side rows):")
    print(f"    laps: {sorted(dfn['lap'].tolist())}")
    print(f"    symmetric with attacker view: "
          f"{sorted(atk['lap'].tolist()) == sorted(dfn['lap'].tolist())}")

    print("\n  lap-by-lap detail:")
    show = hun[(hun["driver"] == "HAM") & (hun["driver_ahead"] == "ALO")].sort_values("lap")
    cols = ["lap", "position", "lap_time_sec", "gap_ahead_sec", "in_drs_window",
            "compound", "tyre_life", "track_status"]
    print(show[cols].to_string(index=False))

    # what happened right after
    after = hun[(hun["driver"].isin(["HAM", "ALO"]))
                & (hun["lap"].between(int(atk["lap"].max()), int(atk["lap"].max()) + 2))]
    print("\n  laps around the pass:")
    print(after.sort_values(["lap", "position"])[
        ["lap", "driver", "position", "driver_ahead", "gap_ahead_sec",
         "driver_behind", "gap_behind_sec"]].to_string(index=False))

    # the same thing via the battle_stints() collapser
    bs = battle_stints(hun)
    print("\n  battle_stints() view (green-flag, non-pit, >=4 consecutive laps):")
    print(bs[bs["n_laps"] >= 4][
        ["attacker", "defender", "lap_start", "lap_end", "n_laps",
         "min_gap_sec", "mean_gap_sec", "resolved_pass"]].to_string(index=False))


if __name__ == "__main__":
    main()
