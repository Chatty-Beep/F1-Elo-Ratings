"""
Rolling defensive / attacking racecraft skill features (Phase 3 of holistic plan).

Joins per-event-per-driver defense_quality and attack_quality from
`data/raw/results/racecraft_{season}.csv`.  Computes:

  - rolling_defense_quality : recent rolling-mean defense_quality
  - rolling_attack_quality  : recent rolling-mean attack_quality
  - rolling_racecraft_net   : defense + attack (overall racecraft form)

Per-driver scalars; pair-diff is antisymmetric.
"""
import pandas as pd

from src.config import RAW_DIR

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def _load_racecraft() -> pd.DataFrame:
    frames = []
    for season in SEASONS:
        path = RAW_DIR / "results" / f"racecraft_{season}.csv"
        if not path.exists():
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def add_racecraft_skill(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    rc = _load_racecraft()
    if rc.empty:
        out = df.copy()
        for c in ["defense_quality", "attack_quality",
                  "rolling_defense_quality", "rolling_attack_quality",
                  "rolling_racecraft_net"]:
            out[c] = pd.NA
        return out

    out = df.merge(
        rc[["season", "round", "event_name", "driver",
            "defense_quality", "attack_quality"]],
        on=["season", "round", "event_name", "driver"], how="left"
    )

    out = out.sort_values(["driver", "season", "round"]).copy()
    out["rolling_defense_quality"] = (
        out.groupby("driver")["defense_quality"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )
    out["rolling_attack_quality"] = (
        out.groupby("driver")["attack_quality"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )
    out["rolling_racecraft_net"] = (
        out["rolling_defense_quality"].fillna(0.0) + out["rolling_attack_quality"].fillna(0.0)
    )
    # Restore NaN where both were NaN
    both_nan = out["rolling_defense_quality"].isna() & out["rolling_attack_quality"].isna()
    out.loc[both_nan, "rolling_racecraft_net"] = pd.NA

    return out
