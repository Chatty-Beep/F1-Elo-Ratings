"""
Per-sector teammate deltas + rolling sector form.

Joins the sector_pace_{season}.csv files into the weekend driver table and
computes:
  - sector{1,2,3}_delta_sec : driver's sector-N pace minus teammate's
  - rolling_sector{1,2,3}_delta_mean : last-N-events driver-level rolling mean

A driver who consistently dominates one sector but loses another carries
signal that the whole-lap race-pace cannot express.  All per-driver scalars
become antisymmetric pair-diffs in the model layer.
"""
import pandas as pd

from src.config import RAW_DIR

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def _load_sector_pace() -> pd.DataFrame:
    frames = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"sector_pace_{season}.csv"
        if not path.exists():
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    for s in (1, 2, 3):
        col = f"sector{s}_pace"
        df[f"sector{s}_pace_sec"] = pd.to_timedelta(df[col]).dt.total_seconds()
    return df


def add_sector_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    sec = _load_sector_pace()
    if sec.empty:
        out = df.copy()
        for s in (1, 2, 3):
            out[f"sector{s}_pace_sec"] = pd.NA
            out[f"sector{s}_delta_sec"] = pd.NA
            out[f"rolling_sector{s}_delta_mean"] = pd.NA
        return out

    out = df.merge(
        sec[["season", "round", "event_name", "driver",
             "sector1_pace_sec", "sector2_pace_sec", "sector3_pace_sec",
             "n_sector_laps"]],
        on=["season", "round", "event_name", "driver"],
        how="left",
    )

    # teammate sector lookup
    tm = sec[["season", "round", "event_name", "driver",
              "sector1_pace_sec", "sector2_pace_sec", "sector3_pace_sec"]].rename(
        columns={
            "driver": "teammate",
            "sector1_pace_sec": "teammate_sector1_pace_sec",
            "sector2_pace_sec": "teammate_sector2_pace_sec",
            "sector3_pace_sec": "teammate_sector3_pace_sec",
        }
    )
    out = out.merge(tm, on=["season", "round", "event_name", "teammate"], how="left")

    for s in (1, 2, 3):
        own = f"sector{s}_pace_sec"
        opp = f"teammate_sector{s}_pace_sec"
        out[f"sector{s}_delta_sec"] = out[own] - out[opp]

        # invalidate when either side is missing or when race row is invalid
        if "race_valid_for_model" in out.columns:
            invalid = (
                out[own].isna() | out[opp].isna() |
                (out["race_valid_for_model"] != 1)
            )
        else:
            invalid = out[own].isna() | out[opp].isna()
        out.loc[invalid, f"sector{s}_delta_sec"] = pd.NA

    out = out.sort_values(["driver", "season", "round"]).copy()
    for s in (1, 2, 3):
        out[f"rolling_sector{s}_delta_mean"] = (
            out.groupby("driver")[f"sector{s}_delta_sec"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )

    return out
