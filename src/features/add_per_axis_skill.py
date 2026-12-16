"""
Per-axis driver skill × per-axis track demand (Phase 2 of holistic plan).

For each (event, driver) we compute *field-relative* per-sector pace:
  rel_sector_k = driver_sector_k_pace - field_median_sector_k_pace_at_event
A negative number means the driver is faster than the median in that sector.

Aggregating these over a rolling window (shifted, no leakage) gives a
per-driver per-axis skill: "how strong is this driver in sector k relative
to the rest of the grid, on average lately".

For each track we also derive a sector-spread vector — the std of
field-relative pace across drivers in that sector at that event — which
acts as a *demand* signal: high spread = differentiating sector =
"demanding". Aggregating this over recent visits to similar tracks gives
each event a per-axis demand vector.

Crossing the two (driver skill × track demand) gives genuine track-shape
interactions — orthogonal signal the existing model can't see.

All per-driver scalars; pair-diff is antisymmetric.  The track-demand
vector is event-level (symmetric across drivers in the same event), so
it must only enter the pairwise model as `delta_skill * demand`, never as
a standalone term.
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
    sec = pd.concat(frames, ignore_index=True)
    for k in (1, 2, 3):
        sec[f"sector{k}_sec"] = pd.to_timedelta(sec[f"sector{k}_pace"]).dt.total_seconds()
    return sec


def add_per_axis_skill(df: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    sec = _load_sector_pace()
    if sec.empty:
        out = df.copy()
        for k in (1, 2, 3):
            out[f"sector{k}_field_rel"] = pd.NA
            out[f"sector{k}_field_demand"] = pd.NA
            out[f"rolling_sector{k}_skill"] = pd.NA
            out[f"event_sector{k}_demand"] = pd.NA
        return out

    # field-relative per-driver per-sector pace at each event
    keep_cols = ["season", "round", "event_name", "driver"] + [f"sector{k}_sec" for k in (1, 2, 3)]
    sec = sec[keep_cols].copy()

    # field median per event per sector
    field_med = (sec.groupby(["season", "round", "event_name"])
                 .agg({f"sector{k}_sec": "median" for k in (1, 2, 3)})
                 .reset_index()
                 .rename(columns={f"sector{k}_sec": f"sec{k}_field_med" for k in (1, 2, 3)}))
    sec = sec.merge(field_med, on=["season", "round", "event_name"])
    for k in (1, 2, 3):
        sec[f"sector{k}_field_rel"] = sec[f"sector{k}_sec"] - sec[f"sec{k}_field_med"]

    # event-level per-sector spread (std of field_rel) -> "demand" proxy:
    # higher spread means the sector differentiates skill at this venue
    field_spread = (sec.groupby(["season", "round", "event_name"])
                    .agg({f"sector{k}_field_rel": "std" for k in (1, 2, 3)})
                    .reset_index()
                    .rename(columns={f"sector{k}_field_rel": f"event_sector{k}_demand"
                                     for k in (1, 2, 3)}))

    # join field_rel and event_demand into the weekend table
    out = df.merge(
        sec[["season", "round", "event_name", "driver"] +
            [f"sector{k}_field_rel" for k in (1, 2, 3)]],
        on=["season", "round", "event_name", "driver"], how="left"
    )
    out = out.merge(field_spread,
                    on=["season", "round", "event_name"], how="left")

    # rolling per-driver per-sector skill (signed: negative = relatively fast)
    # We negate so that positive = better-than-median.
    out = out.sort_values(["driver", "season", "round"]).copy()
    for k in (1, 2, 3):
        rel = out.groupby("driver")[f"sector{k}_field_rel"].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )
        out[f"rolling_sector{k}_skill"] = -rel  # invert so + = strong

    return out


def add_pre_event_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly pre-event sector demand: ``pre_event_sector{k}_demand``.

    ``event_sector{k}_demand`` (above) is the std of field-relative sector pace
    at the event ITSELF, i.e. measured from the very laps being predicted - a
    same-race look-ahead.  This builds the replacement: for each event, the
    expanding mean of ``event_sector{k}_demand`` over EARLIER events at the same
    circuit (``circuit_key``).  NaN (never 0) when the circuit has no earlier
    measured edition (first visit, Madrid, Sepang).  Events are ordered by
    (season, round); the current event is never included.
    """
    from src.features.track_archetypes import circuit_key

    out = df.copy()
    ev = (out[["season", "round", "event_name"] +
              [f"event_sector{k}_demand" for k in (1, 2, 3)]]
          .drop_duplicates(["season", "round", "event_name"])
          .sort_values(["season", "round"]).reset_index(drop=True))
    ev["_ck"] = [circuit_key(n, s) for n, s in zip(ev["event_name"], ev["season"])]
    for k in (1, 2, 3):
        v = pd.to_numeric(ev[f"event_sector{k}_demand"], errors="coerce")
        valid = v.notna().astype(float)
        csum = v.fillna(0.0).groupby(ev["_ck"]).cumsum() - v.fillna(0.0)
        cnt = valid.groupby(ev["_ck"]).cumsum() - valid
        ev[f"pre_event_sector{k}_demand"] = (csum / cnt).where(cnt > 0)
    keep = ["season", "round", "event_name"] + [f"pre_event_sector{k}_demand" for k in (1, 2, 3)]
    out = out.drop(columns=[c for c in keep[3:] if c in out.columns])
    return out.merge(ev[keep], on=["season", "round", "event_name"], how="left")
