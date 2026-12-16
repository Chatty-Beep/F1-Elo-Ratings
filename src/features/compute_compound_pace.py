"""
Per-compound representative race pace extraction.

A driver who is consistently faster on softer rubber than on harder rubber
relative to teammate has a "compound asymmetry" signal — likely correlates
with quali strength (soft = quali rubber) versus race pace (hard = race
rubber).  Currently the model collapses both into a single race-pace median.

Returns one row per (season, round, driver) with three compound pace columns:
  pace_SOFT, pace_MEDIUM, pace_HARD

Same green-flag, no-pit, trimmed-laps filter as compute_race_pace.py, then
median per compound (with a per-compound min-laps requirement).
"""
import pandas as pd

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]


def compute_compound_pace(
    session,
    season: int,
    round_number: int,
    event_name: str,
    min_valid_laps: int = 5,
    trim_quantile: float = 0.10,
) -> pd.DataFrame:
    laps = session.laps.copy()
    laps = laps[laps["LapTime"].notna()].copy()

    if "PitInTime" in laps.columns:
        laps = laps[laps["PitInTime"].isna()]
    if "PitOutTime" in laps.columns:
        laps = laps[laps["PitOutTime"].isna()]
    if "TrackStatus" in laps.columns:
        laps = laps[laps["TrackStatus"] == "1"].copy()
    if "LapNumber" in laps.columns:
        max_lap = laps["LapNumber"].max()
        laps = laps[(laps["LapNumber"] > 3) & (laps["LapNumber"] < max_lap - 2)].copy()

    laps["lap_time_sec"] = laps["LapTime"].dt.total_seconds()

    # Trim once per driver (whole-race) using the same quantile filter as
    # compute_race_pace, so per-compound pace stays comparable.
    out_rows = []
    for driver, drv_laps in laps.groupby("Driver"):
        if len(drv_laps) < min_valid_laps:
            continue
        lo = drv_laps["lap_time_sec"].quantile(trim_quantile)
        hi = drv_laps["lap_time_sec"].quantile(1 - trim_quantile)
        drv_trim = drv_laps[(drv_laps["lap_time_sec"] >= lo) & (drv_laps["lap_time_sec"] <= hi)]

        row = {
            "season": season,
            "round": round_number,
            "event_name": event_name,
            "driver": driver,
        }
        for cmp in COMPOUNDS:
            sub = drv_trim[drv_trim["Compound"] == cmp]
            row[f"pace_{cmp}"] = (
                pd.to_timedelta(sub["lap_time_sec"].median(), unit="s")
                if len(sub) >= min_valid_laps else pd.NaT
            )
            row[f"n_{cmp}"] = int(len(sub))
        out_rows.append(row)

    if not out_rows:
        return pd.DataFrame(columns=[
            "season", "round", "event_name", "driver",
            "pace_SOFT", "pace_MEDIUM", "pace_HARD",
            "n_SOFT", "n_MEDIUM", "n_HARD",
        ])

    return pd.DataFrame(out_rows)
