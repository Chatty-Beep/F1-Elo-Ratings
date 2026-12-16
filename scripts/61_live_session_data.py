"""
Script 61 — Live event session loader.

For an upcoming event, downloads whatever sessions have run so far via
FastF1 and saves a per-session driver summary CSV. Idempotent: re-running
overwrites with the latest data (sessions don't change after they
finish, so this is cheap).

Outputs (one CSV per session that loaded successfully):
    data/processed/live_event/{season}_R{round}_{code}.csv

CSV schema (per driver):
    season, round, event_name, code, driver, team, position,
    grid_position, status, classified_position, points,
    fastest_lap_time_s, q1_s, q2_s, q3_s, sq1_s, sq2_s, sq3_s

Usage:
    python scripts/61_live_session_data.py --season 2026 --round 4
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import logging
logging.getLogger().setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import fastf1

from src.config import RAW_DIR, PROCESSED_DIR


SESSION_CODES = ["FP1", "FP2", "FP3", "SQ", "S", "Q", "R"]


def _td_to_seconds(td) -> float:
    if td is None or pd.isna(td):
        return np.nan
    if isinstance(td, pd.Timedelta):
        return float(td.total_seconds())
    return np.nan


def extract_session_summary(session, season: int, rnd: int, code: str) -> pd.DataFrame:
    res = session.results
    rows = []
    for _, r in res.iterrows():
        row = {
            "season": season, "round": rnd, "code": code,
            "event_name": session.event["EventName"],
            "driver": r.get("Abbreviation"),
            "team": r.get("TeamName"),
            "position": r.get("Position"),
            "grid_position": r.get("GridPosition"),
            "status": r.get("Status"),
            "classified_position": r.get("ClassifiedPosition"),
            "points": r.get("Points"),
            "q1_s": _td_to_seconds(r.get("Q1")),
            "q2_s": _td_to_seconds(r.get("Q2")),
            "q3_s": _td_to_seconds(r.get("Q3")),
        }
        rows.append(row)
    df = pd.DataFrame(rows)

    # Add fastest-lap-by-driver from session.laps if available
    try:
        laps = session.laps
        if laps is not None and len(laps):
            fl = (
                laps.dropna(subset=["LapTime"]).
                groupby("Driver")["LapTime"].min()
                .apply(_td_to_seconds)
                .reset_index()
                .rename(columns={"Driver": "driver", "LapTime": "fastest_lap_time_s"})
            )
            df = df.merge(fl, on="driver", how="left")
    except Exception:
        df["fastest_lap_time_s"] = np.nan

    if "fastest_lap_time_s" not in df.columns:
        df["fastest_lap_time_s"] = np.nan

    # If classified position is missing (e.g. SQ pre-Ergast), derive a
    # fastest-lap-based pseudo-rank so downstream code has *some* ordering.
    if df["position"].isna().all() and df["fastest_lap_time_s"].notna().any():
        df["position_from_fl"] = df["fastest_lap_time_s"].rank(method="min")
        df["position"] = df["position_from_fl"]
    else:
        df["position_from_fl"] = np.nan

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--round", type=int, default=4)
    args = parser.parse_args()

    fastf1.Cache.enable_cache(str(RAW_DIR / "cache"))
    out_dir = PROCESSED_DIR / "live_event"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading live sessions for {args.season} R{args.round} ===")
    summary_rows = []
    for code in SESSION_CODES:
        try:
            s = fastf1.get_session(args.season, args.round, code)
            s.load(laps=True, telemetry=False, weather=False, messages=False)
            df = extract_session_summary(s, args.season, args.round, code)
            if df.empty:
                print(f"  {code:4s}  EMPTY")
                continue
            out = out_dir / f"{args.season}_R{args.round}_{code}.csv"
            df.to_csv(out, index=False)
            n_classified = int(df["position"].notna().sum())
            fl_min = float(df["fastest_lap_time_s"].min()) if df["fastest_lap_time_s"].notna().any() else np.nan
            print(f"  {code:4s}  OK   drivers={len(df)}  "
                  f"classified={n_classified}  "
                  f"fastest_lap={fl_min:.3f}s" if not np.isnan(fl_min) else
                  f"  {code:4s}  OK   drivers={len(df)}  classified={n_classified}")
            summary_rows.append({
                "season": args.season, "round": args.round, "code": code,
                "event_name": df["event_name"].iloc[0],
                "n_drivers": len(df),
                "n_classified": n_classified,
                "fastest_lap_s": fl_min,
                "saved_to": str(out.relative_to(out_dir.parent.parent)),
            })
        except ValueError as e:
            # session type doesn't exist for this format (e.g. FP2 in sprint weekend)
            print(f"  {code:4s}  N/A  ({str(e)[:60]})")
        except Exception as e:
            print(f"  {code:4s}  PENDING  ({type(e).__name__}: {str(e)[:60]})")

    if summary_rows:
        sdf = pd.DataFrame(summary_rows)
        sdf.to_csv(out_dir / f"{args.season}_R{args.round}_index.csv", index=False)
        print(f"\nSaved {len(sdf)} session files to {out_dir}/")

    # Show top of grid for any classified session
    print("\n=== Latest classified order per session ===")
    for code in SESSION_CODES:
        path = out_dir / f"{args.season}_R{args.round}_{code}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df.dropna(subset=["position"]).sort_values("position")
        if df.empty:
            continue
        print(f"\n{code}:")
        cols = ["position", "driver", "team", "fastest_lap_time_s"]
        cols = [c for c in cols if c in df.columns]
        head = df[cols].head(10).to_string(
            index=False,
            formatters={"fastest_lap_time_s": "{:.3f}".format,
                        "position": "{:.0f}".format})
        print(head)


if __name__ == "__main__":
    main()
