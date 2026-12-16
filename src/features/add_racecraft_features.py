"""
Race-craft features derived from race_results.csv.

Adds per-driver, per-event signals that pure pace models miss:
  - positions_gained = grid_position - finish_position  (positive = gained)
  - dnf_indicator    = 1 if did_start but not classified
  - rolling_positions_gained_mean  (last N events, shifted)
  - rolling_dnf_rate               (last N events, shifted)

These are race-specific signals; quali models can also consume the rolling
versions as a "race-craft" form proxy that's orthogonal to qualifying pace.

All columns are per-driver scalars. Pairwise diffs (a - b) are antisymmetric.
"""
import pandas as pd

from src.config import RAW_DIR

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def _load_race_results() -> pd.DataFrame:
    frames = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"race_results_{season}.csv"
        if not path.exists():
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def add_racecraft_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    rr = _load_race_results()
    if rr.empty:
        df = df.copy()
        for c in [
            "grid_position", "finish_position", "positions_gained", "dnf_indicator",
            "rolling_positions_gained_mean", "rolling_dnf_rate",
        ]:
            df[c] = pd.NA
        return df

    rr = rr[["season", "round", "event_name", "driver",
             "grid_position", "finish_position", "did_start", "classified"]].copy()

    # positions_gained: positive when driver finished ahead of grid slot
    rr["positions_gained"] = rr["grid_position"] - rr["finish_position"]

    # dnf_indicator: started but did not get classified
    started = rr["did_start"].astype(str).str.lower().isin(["true", "1", "1.0"])
    classified = rr["classified"].astype(str).str.lower().isin(["true", "1", "1.0"])
    rr["dnf_indicator"] = (started & ~classified).astype(float)

    # If the driver did NOT start, positions_gained is meaningless
    rr.loc[~started, "positions_gained"] = pd.NA

    out = df.merge(
        rr[["season", "round", "event_name", "driver",
            "grid_position", "finish_position", "positions_gained", "dnf_indicator"]],
        on=["season", "round", "event_name", "driver"],
        how="left",
    )

    out = out.sort_values(["driver", "season", "round"]).copy()

    out["rolling_positions_gained_mean"] = (
        out.groupby("driver")["positions_gained"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )
    out["rolling_dnf_rate"] = (
        out.groupby("driver")["dnf_indicator"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    return out
