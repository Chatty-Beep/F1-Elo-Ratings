import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RAW_DIR, PROCESSED_DIR
from src.features.build_teammate_pairs import add_teammates
from src.features.build_weekend_driver_table import build_weekend_driver_table
from src.features.compute_quali_delta import add_quali_delta
from src.features.add_rolling_features import add_rolling_teammate_features
from src.features.add_driver_priors import add_driver_skill_priors
from src.features.add_decayed_driver_priors import add_decayed_driver_priors
from src.features.add_track_features import add_track_features
from src.features.add_weather_flags import add_weather_flags
from src.features.add_weather_conditioned_priors import add_weather_conditioned_priors
from src.features.add_track_buckets import add_track_buckets
from src.features.add_conditioned_driver_priors import add_conditioned_driver_priors
from src.features.add_team_features import add_team_rolling_features
from src.features.add_racecraft_features import add_racecraft_features
from src.features.add_form_volatility import add_form_volatility
from src.features.add_style_asymmetry import add_style_asymmetry
from src.features.add_cluster_momentum import add_cluster_momentum
from src.features.add_sector_features import add_sector_features
from src.features.add_compound_features import add_compound_features
from src.features.add_per_axis_skill import add_per_axis_skill
from src.features.add_deg_features import add_deg_features
from src.features.add_racecraft_skill import add_racecraft_skill
from src.features.add_pl_features import add_pl_features
from src.features.add_practice_features import add_practice_features

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def filter_quali_outliers(df: pd.DataFrame, max_abs_delta: float = 3.0) -> pd.DataFrame:
    """Drop rows with |quali_delta_sec| > max_abs_delta, LOUDLY.

    NaN deltas (missing quali_time, or no teammate) used to be dropped
    silently because ``NaN <= 3.0`` is False: all of 2026 R22 (Qatar, raw
    quali_time empty) vanished from the table with no log line.  Every dropped
    row is now reported per event, split by reason, and an event losing ALL of
    its rows gets a banner.
    """
    delta = df["quali_delta_sec"]
    missing = delta.isna()
    outlier = delta.abs() > max_abs_delta
    drop = missing | outlier
    if drop.any():
        keys = ["season", "round", "event_name"]
        tag = df.loc[drop, keys].copy()
        tag["n_missing_delta"] = missing[drop].astype(int)
        tag["n_outlier"] = outlier[drop].astype(int)
        per_event = tag.groupby(keys).sum().reset_index()
        total = df.groupby(keys).size().rename("rows_total").reset_index()
        per_event = per_event.merge(total, on=keys)
        per_event["rows_dropped"] = per_event["n_missing_delta"] + per_event["n_outlier"]
        print("\n" + "!" * 72)
        print(f"QUALI-DELTA FILTER dropped {int(drop.sum())} rows "
              f"(NaN delta = missing quali_time/teammate; outlier = |delta| > {max_abs_delta}s):")
        print(per_event.to_string(index=False))
        whole = per_event[per_event["rows_dropped"] >= per_event["rows_total"]]
        if len(whole):
            print("WARNING: these events were dropped ENTIRELY (no rows remain):")
            print(whole[keys].to_string(index=False))
        print("!" * 72 + "\n")
    return df[~drop].copy()


def add_race_validity_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Base validity
    df["race_valid_for_model"] = 1

    # Missing core values
    df.loc[df["race_pace"].isna(), "race_valid_for_model"] = 0

    # If available from race pace extraction
    if "n_valid_laps" in df.columns:
        df.loc[df["n_valid_laps"].fillna(0) < 10, "race_valid_for_model"] = 0

    # Extreme teammate deltas are usually contaminated weekends
    if "race_pace_delta_sec" in df.columns:
        df.loc[df["race_pace_delta_sec"].abs() > 2.5, "race_valid_for_model"] = 0

    return df


def apply_pairwise_race_validity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # teammate validity lookup
    teammate_valid = df[[
        "season", "round", "event_name", "driver", "race_valid_for_model"
    ]].rename(columns={
        "driver": "teammate",
        "race_valid_for_model": "teammate_race_valid_for_model"
    })

    df = df.merge(
        teammate_valid,
        on=["season", "round", "event_name", "teammate"],
        how="left"
    )

    # only keep race label if both sides are valid
    both_valid = (
        (df["race_valid_for_model"] == 1) &
        (df["teammate_race_valid_for_model"] == 1)
    )

    df.loc[~both_valid, "race_pace_delta_sec"] = pd.NA
    df.loc[~both_valid, "racepace_h2h_win"] = pd.NA

    return df


def main():
    print("building processed dataset...")

    all_quali = []
    all_pace = []

    for season in SEASONS:
        quali_df = pd.read_csv(RAW_DIR / "results" / f"quali_{season}.csv")
        pace_df = pd.read_csv(RAW_DIR / "results" / f"race_pace_{season}.csv")

        quali_df["quali_time"] = pd.to_timedelta(quali_df["quali_time"])
        pace_df["race_pace"] = pd.to_timedelta(pace_df["race_pace"])

        all_quali.append(quali_df)
        all_pace.append(pace_df)

    quali_df = pd.concat(all_quali, ignore_index=True)
    pace_df = pd.concat(all_pace, ignore_index=True)

    df = build_weekend_driver_table(quali_df, pace_df)
    df = add_teammates(df)
    df = add_quali_delta(df)

    # Remove absurd qualifying outliers
    df = filter_quali_outliers(df, 3.0)

    teammate_pace = df[["season", "round", "event_name", "driver", "race_pace"]].rename(columns={
        "driver": "teammate",
        "race_pace": "teammate_race_pace"
    })

    df = df.merge(
        teammate_pace,
        on=["season", "round", "event_name", "teammate"],
        how="left"
    )

    df["race_pace_delta_sec"] = (
        pd.to_timedelta(df["race_pace"]).dt.total_seconds()
        - pd.to_timedelta(df["teammate_race_pace"]).dt.total_seconds()
    )

    df["racepace_h2h_win"] = (df["race_pace_delta_sec"] < 0).astype("float")

    # stricter race validity
    df = add_race_validity_flags(df)
    df = apply_pairwise_race_validity(df)

    df = add_rolling_teammate_features(df, window=5)
    df = add_driver_skill_priors(df, delta_shrink=8.0, win_alpha=2.0, win_beta=2.0)
    df = add_decayed_driver_priors(
        df,
        gamma_quali=0.90,
        gamma_race=0.92,
        delta_shrink=8.0,
        win_alpha=2.0,
        win_beta=2.0,
    )
    df = add_track_features(df)
    df = add_weather_flags(df)
    df = add_weather_conditioned_priors(df, delta_shrink=5.0, win_alpha=2.0, win_beta=2.0)
    df = add_track_buckets(df)
    df = add_conditioned_driver_priors(df, delta_shrink=5.0, win_alpha=2.0, win_beta=2.0)
    df = add_team_rolling_features(df, window=5)

    # New orthogonal signal families (added 2026-04-23)
    df = add_racecraft_features(df, window=5)
    df = add_form_volatility(df, vol_window=6, short_w=3, long_w=5)
    df = add_style_asymmetry(df, min_periods=3)
    df = add_cluster_momentum(df, window=4)

    # Per-sector pace teammate deltas (added 2026-04-23)
    df = add_sector_features(df, window=5)

    # Per-compound pace teammate deltas + asymmetry signature (added 2026-04-23)
    df = add_compound_features(df, window=5)

    # Per-axis driver skill × per-axis track demand (Phase 2, added 2026-04-23)
    df = add_per_axis_skill(df, window=6)

    # Tire-degradation skill (Phase 4, added 2026-04-23)
    df = add_deg_features(df, window=5)

    # Racecraft (defense + attack) skill (Phase 3, added 2026-04-23)
    df = add_racecraft_skill(df, window=5)

    # Plackett-Luce holistic skill (Phase 1, added 2026-04-23)
    df = add_pl_features(df)

    # Practice-session pace (FP2 long-run + FP3 short-run, added 2026-04-23)
    df = add_practice_features(df, window=5)

    # Track-profile guard.
    #
    # The original version of this guard printed a list and could not fire for
    # the bug it was meant to catch: the 2026 Madrid race is named "Spanish
    # Grand Prix", that KEY EXISTS in TRACK_FEATURES (as Catalunya), so nothing
    # was missing and Madrid silently inherited Catalunya's aero and deg
    # profile.  Circuit identity is now season-aware (src.config.resolve_track_key)
    # and an unregistered circuit raises inside add_track_features.
    #
    # Two cases remain distinguishable here, and only one is acceptable:
    #   - acknowledged-unprofiled circuit -> NaN demands, reported loudly
    #   - anything else with NaN demands  -> a real defect, so raise
    unprofiled = (
        df.loc[df["track_profile_known"] == 0,
               ["season", "round", "event_name", "track_key"]]
        .drop_duplicates()
        .sort_values(["season", "round"])
    )
    if len(unprofiled):
        print("\n" + "!" * 72)
        print("UNPROFILED CIRCUITS — no demand profile exists for these events.")
        print("Track demands and buckets are NaN here BY DESIGN: track-conditioned")
        print("features abstain rather than inherit a neighbouring circuit's profile.")
        print("!" * 72)
        print(unprofiled.to_string(index=False))
        print("!" * 72 + "\n")

    stray = df[df["straight_demand"].isna() & (df["track_profile_known"] == 1)]
    if len(stray):
        bad = stray[["season", "round", "event_name", "track_key"]].drop_duplicates()
        raise AssertionError(
            "Events claim a known track profile but have NaN demands — the "
            f"track join is broken:\n{bad.to_string(index=False)}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    outpath = PROCESSED_DIR / "weekend_driver_table.csv"
    df.to_csv(outpath, index=False)

    print(f"saved: {outpath}")
    print(df[[
        "season", "round", "event_name", "driver", "team", "teammate",
        "quali_delta_sec", "race_pace_delta_sec",
        "race_valid_for_model",
        "rolling_quali_delta_mean", "rolling_race_pace_delta_mean",
        "quali_h2h_win", "racepace_h2h_win"
    ]].head(10))


if __name__ == "__main__":
    main()