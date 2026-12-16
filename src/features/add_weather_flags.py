"""
Event-level weather regime, from MEASURED data.

Until 2026-07 this module was a hardcoded 10-tuple of wet events covering only
2023-24. It is now backed by ``data/raw/results/weather_{season}.csv``, written
by ``scripts/110_extract_weather.py`` from the FastF1 race-session weather feed
(``session.weather_data``, ~1 sample/minute).

Provides two things:

  is_wet_event : {0,1}
      Hard flag, ``rainfall_fraction > WET_FRACTION_THRESHOLD``. Kept so the
      existing regime-conditioned priors (src/features/add_weather_conditioned_
      priors.py) and the tree/linear feature lists keep working unchanged.

  wet_frac : float in [0,1]
      The continuous fraction of race-session weather samples with rain
      falling. This is the quantity downstream Elo code should use to WEIGHT
      updates — a 5-minute shower and a 2-hour washout are not the same event
      and the binary flag throws that away.

The underlying ``rainfall_fraction`` is humidity-QC'd by script 110: the raw
2018 Rainfall sensor fires at ~53% RH, which is physically impossible for
falling rain, so rain samples below 60% RH are discarded. The unfiltered value
is preserved in the CSV as ``rainfall_fraction_raw``.

WET_FRACTION_THRESHOLD = 0.05 is set by physical reasoning about the sampling
process, NOT by tuning against any outcome:
  * The weather feed samples ~once per minute and a race session window runs
    ~150 minutes (median n_samples = 151 across 2018-2026).
  * 5% is therefore ~7-8 minutes of measured rainfall, i.e. roughly 5 racing
    laps. That is the point at which water actually accumulates on the racing
    line, grip drops and an intermediate-tyre decision becomes live.
  * Below it, a positive reading is 1-2 isolated samples (0.7-1.3%) — a passing
    sprinkle or a sensor flicker that never changes the tyre or the lap time.
Anything sensitive to this cutoff should use ``wet_frac`` instead.

Weather is measured on the RACE session only. A weekend can be wet on Saturday
and dry on Sunday, so ``is_wet_event`` must not be read as "qualifying was wet".
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.config import RAW_DIR

WET_FRACTION_THRESHOLD = 0.05

_WEATHER_GLOB = "weather_*.csv"
_NUMERIC_COLS = [
    "rainfall_fraction", "track_temp_mean", "track_temp_max",
    "air_temp_mean", "air_temp_max", "humidity_mean", "humidity_max",
]


@lru_cache(maxsize=1)
def load_weather_table() -> pd.DataFrame:
    """All per-event weather rows, 2018-2026. Empty frame if none extracted."""
    paths = sorted((RAW_DIR / "results").glob(_WEATHER_GLOB))
    if not paths:
        return pd.DataFrame(
            columns=["season", "round", "event_name", "rainfall_fraction"]
        )
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df["season"] = df["season"].astype(int)
    df["round"] = df["round"].astype(int)
    return df


def get_wet_frac(season: int, rnd: int) -> float:
    """Continuous wetness in [0,1] for one event; 0.0 if not measured."""
    w = load_weather_table()
    if len(w) == 0:
        return 0.0
    hit = w[(w["season"] == int(season)) & (w["round"] == int(rnd))]
    if len(hit) == 0:
        return 0.0
    v = float(hit["rainfall_fraction"].iloc[0])
    if pd.isna(v):
        return 0.0
    return min(max(v, 0.0), 1.0)


def add_weather_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach measured event weather. Signature unchanged (scripts/03 calls this).

    Added columns:
      - wet_frac      float [0,1]  fraction of race weather samples with rain
      - is_wet_event  {0,1}        wet_frac > WET_FRACTION_THRESHOLD
      - is_dry_event  {0,1}        1 - is_wet_event
      - track_temp_mean, track_temp_max, air_temp_mean, air_temp_max,
        humidity_mean  (float, NaN where unmeasured)

    Events with no weather file are treated as dry (wet_frac 0.0) rather than
    dropped, so the dataset shape is unchanged.
    """
    df = df.copy()
    w = load_weather_table()

    keep = ["season", "round"] + [c for c in _NUMERIC_COLS if c in w.columns]
    if len(w) == 0 or "round" not in df.columns:
        # no extracted weather (or no round key): fail safe to all-dry, and keep
        # the columns present so downstream feature lists do not KeyError
        df["wet_frac"] = 0.0
        for c in _NUMERIC_COLS:
            if c != "rainfall_fraction":
                df[c] = float("nan")
    else:
        w = w[keep].drop_duplicates(subset=["season", "round"])
        df["season"] = df["season"].astype(int)
        df["round"] = df["round"].astype(int)
        df = df.merge(w, on=["season", "round"], how="left", suffixes=("", "_wx"))
        df["wet_frac"] = df.pop("rainfall_fraction").fillna(0.0).clip(0.0, 1.0)

    df["is_wet_event"] = (df["wet_frac"] > WET_FRACTION_THRESHOLD).astype(int)
    df["is_dry_event"] = 1 - df["is_wet_event"]
    return df
