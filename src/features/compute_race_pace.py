import pandas as pd


def compute_representative_race_pace(
    session,
    season: int,
    round_number: int,
    event_name: str,
    min_valid_laps: int = 8,
    trim_quantile: float = 0.10,
) -> pd.DataFrame:
    laps = session.laps.copy()

    # Basic validity filters
    laps = laps[laps["LapTime"].notna()].copy()

    if "PitInTime" in laps.columns:
        laps = laps[laps["PitInTime"].isna()]
    if "PitOutTime" in laps.columns:
        laps = laps[laps["PitOutTime"].isna()]

    # Keep green-flag racing laps only where available
    if "TrackStatus" in laps.columns:
        laps = laps[laps["TrackStatus"] == "1"].copy()

    # Remove opening and closing laps of the race to reduce
    # standing start / formation effects / late-race anomalies
    if "LapNumber" in laps.columns:
        max_lap = laps["LapNumber"].max()
        laps = laps[(laps["LapNumber"] > 3) & (laps["LapNumber"] < max_lap - 2)].copy()

    # Convert to seconds for trimming
    laps["lap_time_sec"] = laps["LapTime"].dt.total_seconds()

    out_rows = []

    for driver, grp in laps.groupby("Driver"):
        grp = grp.sort_values("LapNumber").copy()

        if len(grp) < min_valid_laps:
            continue

        # Trim extreme laps within each driver's remaining sample
        lower = grp["lap_time_sec"].quantile(trim_quantile)
        upper = grp["lap_time_sec"].quantile(1 - trim_quantile)

        grp_trimmed = grp[(grp["lap_time_sec"] >= lower) & (grp["lap_time_sec"] <= upper)].copy()

        if len(grp_trimmed) < min_valid_laps:
            grp_trimmed = grp.copy()

        rep_pace_sec = grp_trimmed["lap_time_sec"].median()

        out_rows.append({
            "season": season,
            "round": round_number,
            "event_name": event_name,
            "driver": driver,
            "race_pace": pd.to_timedelta(rep_pace_sec, unit="s"),
            "n_valid_laps": len(grp_trimmed),
        })

    pace = pd.DataFrame(out_rows)

    if pace.empty:
        return pd.DataFrame(columns=[
            "season", "round", "event_name", "driver", "race_pace", "n_valid_laps"
        ])

    return pace[["season", "round", "event_name", "driver", "race_pace", "n_valid_laps"]]
## stint based data made the entire thing worse on current data