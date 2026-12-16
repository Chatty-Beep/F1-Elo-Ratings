"""
Per-sector representative race-pace extraction.

Mirrors compute_race_pace.py but computes a separate median lap-time per
sector (S1/S2/S3) per driver, using the same green-flag, no-pit, trimmed-
laps filtering rules.  Returns one row per (season, round, driver) with
three sector pace columns.
"""
import pandas as pd


def compute_sector_pace(
    session,
    season: int,
    round_number: int,
    event_name: str,
    min_valid_laps: int = 8,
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
    for s in (1, 2, 3):
        col = f"Sector{s}Time"
        laps[f"s{s}_sec"] = laps[col].dt.total_seconds()

    out_rows = []

    for driver, grp in laps.groupby("Driver"):
        grp = grp.sort_values("LapNumber").copy()
        if len(grp) < min_valid_laps:
            continue

        # Trim by lap_time_sec (same rule as compute_race_pace) so the
        # sector medians come from the same lap subset that the existing
        # race_pace median uses — keeps signals comparable.
        lo = grp["lap_time_sec"].quantile(trim_quantile)
        hi = grp["lap_time_sec"].quantile(1 - trim_quantile)
        grp_trim = grp[(grp["lap_time_sec"] >= lo) & (grp["lap_time_sec"] <= hi)].copy()
        if len(grp_trim) < min_valid_laps:
            grp_trim = grp.copy()

        row = {
            "season": season,
            "round": round_number,
            "event_name": event_name,
            "driver": driver,
            "n_sector_laps": len(grp_trim),
        }
        for s in (1, 2, 3):
            col = f"s{s}_sec"
            valid = grp_trim[col].dropna()
            row[f"sector{s}_pace"] = (
                pd.to_timedelta(valid.median(), unit="s") if len(valid) >= min_valid_laps else pd.NaT
            )
        out_rows.append(row)

    if not out_rows:
        return pd.DataFrame(columns=[
            "season", "round", "event_name", "driver",
            "sector1_pace", "sector2_pace", "sector3_pace", "n_sector_laps"
        ])

    return pd.DataFrame(out_rows)[[
        "season", "round", "event_name", "driver",
        "sector1_pace", "sector2_pace", "sector3_pace", "n_sector_laps"
    ]]
