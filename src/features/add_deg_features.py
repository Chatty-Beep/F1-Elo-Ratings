"""
Tire-degradation skill features (Phase 4 of holistic plan).

Joins per-event-per-driver degradation slopes from
`data/raw/results/deg_slope_{season}.csv` and computes:

  - `deg_slope_event`           : raw event slope (sec per lap)
  - `deg_vs_teammate_event`     : driver's slope minus teammate's at same
                                  event. Negative = gentler than teammate.
  - `rolling_deg_skill`         : rolling mean of -deg_vs_teammate_event
                                  (positive = consistently gentler).

Skill is per-driver scalar; pair-diff is antisymmetric.
"""
import pandas as pd

from src.config import RAW_DIR

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def _load_deg() -> pd.DataFrame:
    frames = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"deg_slope_{season}.csv"
        if not path.exists():
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def add_deg_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    deg = _load_deg()
    if deg.empty:
        out = df.copy()
        out["deg_slope_event"] = pd.NA
        out["deg_vs_teammate_event"] = pd.NA
        out["rolling_deg_skill"] = pd.NA
        return out

    out = df.merge(
        deg[["season", "round", "event_name", "driver", "deg_slope_event"]],
        on=["season", "round", "event_name", "driver"], how="left"
    )

    # teammate slope lookup
    tm = deg[["season", "round", "event_name", "driver", "deg_slope_event"]].rename(
        columns={"driver": "teammate", "deg_slope_event": "teammate_deg_slope_event"}
    )
    out = out.merge(tm, on=["season", "round", "event_name", "teammate"], how="left")

    out["deg_vs_teammate_event"] = (
        out["deg_slope_event"] - out["teammate_deg_slope_event"]
    )
    if "race_valid_for_model" in out.columns:
        invalid = (
            out["deg_slope_event"].isna() |
            out["teammate_deg_slope_event"].isna() |
            (out["race_valid_for_model"] != 1)
        )
        out.loc[invalid, "deg_vs_teammate_event"] = pd.NA

    # rolling skill = -mean(deg_vs_teammate); positive = consistently gentler
    out = out.sort_values(["driver", "season", "round"]).copy()
    out["rolling_deg_skill"] = (
        out.groupby("driver")["deg_vs_teammate_event"]
        .transform(lambda s: -s.shift(1).rolling(window, min_periods=1).mean())
    )

    return out
