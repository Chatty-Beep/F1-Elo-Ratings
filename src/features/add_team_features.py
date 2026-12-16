import pandas as pd

def add_team_rolling_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    work = df.copy()

    work["quali_time_sec"] = pd.to_timedelta(work["quali_time"]).dt.total_seconds()
    work["race_pace_sec"] = pd.to_timedelta(work["race_pace"]).dt.total_seconds()

    # Field medians by weekend
    field_ref = (
        work.groupby(["season", "round", "event_name"], as_index=False)
        .agg(
            field_median_quali_time_sec=("quali_time_sec", "median"),
            field_median_race_pace_sec=("race_pace_sec", "median"),
        )
    )

    work = work.merge(
        field_ref,
        on=["season", "round", "event_name"],
        how="left"
    )

    # Relative deltas: negative is better/faster
    work["quali_delta_to_field_median"] = (
        work["quali_time_sec"] - work["field_median_quali_time_sec"]
    )
    work["race_pace_delta_to_field_median"] = (
        work["race_pace_sec"] - work["field_median_race_pace_sec"]
    )

    # Team-level weekend car signal
    team_df = (
        work.groupby(["season", "round", "event_name", "team"], as_index=False)
        .agg(
            team_quali_delta_to_field=("quali_delta_to_field_median", "mean"),
            team_race_delta_to_field=("race_pace_delta_to_field_median", "mean"),
        )
    )

    team_df = team_df.sort_values(["team", "season", "round"]).copy()

    # Rolling car strength proxies
    team_df["team_rolling_quali_strength"] = (
        team_df.groupby("team")["team_quali_delta_to_field"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    team_df["team_rolling_race_strength"] = (
        team_df.groupby("team")["team_race_delta_to_field"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    out = df.merge(
        team_df[[
            "season", "round", "event_name", "team",
            "team_rolling_quali_strength",
            "team_rolling_race_strength"
        ]],
        on=["season", "round", "event_name", "team"],
        how="left"
    )

    return out