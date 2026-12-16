"""
Practice-session pace features.

Joins FP2 long-run and FP3 short-run pace into the weekend driver table
and computes per-driver teammate-relative deltas:

  fp2_long_delta_sec   : driver's FP2 long-run pace - teammate's
  fp3_short_delta_sec  : driver's FP3 short-run pace - teammate's

Negative = driver is faster than teammate.  Both are leakage-free for
predicting the same event because practice happens before quali / race.

Also includes a rolling per-driver "practice form" (rolling FP2 long-run
delta) which is informative across events even when this event's FP2 isn't
available.
"""
import pandas as pd

from src.config import RAW_DIR

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def _load_practice() -> pd.DataFrame:
    frames = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"practice_pace_{season}.csv"
        if not path.exists():
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def add_practice_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    pp = _load_practice()
    if pp.empty:
        out = df.copy()
        for c in ["fp2_long_pace", "fp3_short_pace",
                  "fp2_long_delta_sec", "fp3_short_delta_sec",
                  "rolling_fp2_long_delta", "rolling_fp3_short_delta"]:
            out[c] = pd.NA
        return out

    keep = ["season", "round", "event_name", "driver", "fp2_long_pace", "fp3_short_pace"]
    out = df.merge(pp[keep], on=["season", "round", "event_name", "driver"], how="left")

    tm = pp[keep].rename(columns={
        "driver": "teammate",
        "fp2_long_pace": "teammate_fp2_long_pace",
        "fp3_short_pace": "teammate_fp3_short_pace",
    })
    out = out.merge(tm, on=["season", "round", "event_name", "teammate"], how="left")

    out["fp2_long_delta_sec"] = out["fp2_long_pace"] - out["teammate_fp2_long_pace"]
    out["fp3_short_delta_sec"] = out["fp3_short_pace"] - out["teammate_fp3_short_pace"]

    # Rolling per-driver across events (leakage-free shift)
    out = out.sort_values(["driver", "season", "round"]).copy()
    out["rolling_fp2_long_delta"] = (
        out.groupby("driver")["fp2_long_delta_sec"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )
    out["rolling_fp3_short_delta"] = (
        out.groupby("driver")["fp3_short_delta_sec"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    return out
