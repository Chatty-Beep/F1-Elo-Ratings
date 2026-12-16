"""
Per-compound teammate-delta features + a "compound asymmetry" signature.

For each driver-event we compute three sec-deltas vs teammate (one per
compound that both drivers ran).  Then per-driver expanding mean of the
asymmetry (soft-vs-hard delta of deltas) — captures whether a driver
relatively excels on quali-spec rubber vs race-spec.

All per-driver scalars; pair-diff is antisymmetric.
"""
import pandas as pd

from src.config import RAW_DIR

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]


def _load_compound_pace() -> pd.DataFrame:
    frames = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"compound_pace_{season}.csv"
        if not path.exists():
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    for cmp in COMPOUNDS:
        col = f"pace_{cmp}"
        df[f"pace_{cmp}_sec"] = pd.to_timedelta(df[col]).dt.total_seconds()
    return df


def add_compound_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    cp = _load_compound_pace()
    if cp.empty:
        out = df.copy()
        for cmp in COMPOUNDS:
            out[f"compound_{cmp}_delta_sec"] = pd.NA
            out[f"rolling_compound_{cmp}_delta_mean"] = pd.NA
        out["compound_asymmetry"] = pd.NA
        out["rolling_compound_asymmetry"] = pd.NA
        return out

    keep_cols = ["season", "round", "event_name", "driver"] + [f"pace_{c}_sec" for c in COMPOUNDS]
    out = df.merge(cp[keep_cols], on=["season", "round", "event_name", "driver"], how="left")

    tm = cp[keep_cols].rename(columns={
        "driver": "teammate",
        **{f"pace_{c}_sec": f"teammate_pace_{c}_sec" for c in COMPOUNDS},
    })
    out = out.merge(tm, on=["season", "round", "event_name", "teammate"], how="left")

    for cmp in COMPOUNDS:
        own = f"pace_{cmp}_sec"
        opp = f"teammate_pace_{cmp}_sec"
        out[f"compound_{cmp}_delta_sec"] = out[own] - out[opp]
        if "race_valid_for_model" in out.columns:
            invalid = out[own].isna() | out[opp].isna() | (out["race_valid_for_model"] != 1)
        else:
            invalid = out[own].isna() | out[opp].isna()
        out.loc[invalid, f"compound_{cmp}_delta_sec"] = pd.NA

    # compound asymmetry = SOFT_delta - HARD_delta
    # negative = relatively faster on softs vs hards (qualifier type)
    out["compound_asymmetry"] = (
        out["compound_SOFT_delta_sec"] - out["compound_HARD_delta_sec"]
    )

    out = out.sort_values(["driver", "season", "round"]).copy()
    for cmp in COMPOUNDS:
        out[f"rolling_compound_{cmp}_delta_mean"] = (
            out.groupby("driver")[f"compound_{cmp}_delta_sec"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
    out["rolling_compound_asymmetry"] = (
        out.groupby("driver")["compound_asymmetry"]
        .transform(lambda x: x.shift(1).expanding(min_periods=2).mean())
    )

    return out
