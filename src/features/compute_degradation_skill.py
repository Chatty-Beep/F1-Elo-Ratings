"""
Per-driver per-event tire-degradation slope.

For each driver-stint (≥6 valid green-flag laps, no pit in/out):
  fit lap_time_sec = a + b * tyre_life  (linear regression)
  b = degradation slope in seconds-per-lap

A driver who is gentler on tires has a flatter slope (smaller b). We
compute the per-driver per-event mean stint slope, then in the feature
layer we'll convert that to a teammate-relative skill.

This complements the existing per-compound median pace (which only
captures level, not slope).
"""
import numpy as np
import pandas as pd

MIN_STINT_LAPS = 6
TRIM_QUANTILE = 0.10


def compute_event_deg_slopes(
    session, season: int, round_number: int, event_name: str
) -> pd.DataFrame:
    laps = session.laps.copy()
    laps = laps[laps["LapTime"].notna() & laps["TyreLife"].notna()].copy()

    if "PitInTime" in laps.columns:
        laps = laps[laps["PitInTime"].isna()]
    if "PitOutTime" in laps.columns:
        laps = laps[laps["PitOutTime"].isna()]
    if "TrackStatus" in laps.columns:
        laps = laps[laps["TrackStatus"] == "1"].copy()

    laps["lap_time_sec"] = laps["LapTime"].dt.total_seconds()

    rows = []
    for (driver, stint), g in laps.groupby(["Driver", "Stint"]):
        if len(g) < MIN_STINT_LAPS:
            continue
        g = g.sort_values("LapNumber")
        # Trim outlier laps within stint
        lo = g["lap_time_sec"].quantile(TRIM_QUANTILE)
        hi = g["lap_time_sec"].quantile(1 - TRIM_QUANTILE)
        gt = g[(g["lap_time_sec"] >= lo) & (g["lap_time_sec"] <= hi)]
        if len(gt) < MIN_STINT_LAPS:
            gt = g

        x = gt["TyreLife"].values.astype(float)
        y = gt["lap_time_sec"].values.astype(float)

        # ordinary least squares: y = a + b*x
        if x.std() < 0.5:
            continue
        b, a = np.polyfit(x, y, 1)
        rows.append({
            "season": season,
            "round": round_number,
            "event_name": event_name,
            "driver": driver,
            "stint": int(stint),
            "compound": str(g["Compound"].iloc[0]) if "Compound" in g.columns else "",
            "n_laps_used": int(len(gt)),
            "deg_slope_sec_per_lap": float(b),
            "stint_intercept_sec": float(a),
        })

    return pd.DataFrame(rows)


def aggregate_per_event_per_driver(stint_df: pd.DataFrame) -> pd.DataFrame:
    """Mean slope across stints (weighted by laps_used) per driver per event."""
    if stint_df.empty:
        return pd.DataFrame(columns=[
            "season", "round", "event_name", "driver",
            "deg_slope_event", "deg_n_stints", "deg_n_laps_used"
        ])

    def agg(g):
        w = g["n_laps_used"].values
        s = g["deg_slope_sec_per_lap"].values
        wmean = float((s * w).sum() / w.sum()) if w.sum() else float(s.mean())
        return pd.Series({
            "deg_slope_event": wmean,
            "deg_n_stints": int(len(g)),
            "deg_n_laps_used": int(w.sum()),
        })

    out = (stint_df.groupby(["season", "round", "event_name", "driver"])
           .apply(agg, include_groups=False)
           .reset_index())
    return out
