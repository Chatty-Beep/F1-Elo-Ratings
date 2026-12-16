"""Per-lap driver-technique metrics from ~10Hz car telemetry.

Shared by the race-session extractor (scripts/102) and the practice-session
extractor (scripts/109) so both use one definition and stay comparable. Lives
in src/ (rather than inside a numbered script) so joblib worker processes can
import it normally.

Channels used: Speed, Throttle, Brake, nGear, DRS.
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

APEX_PROMINENCE = 20.0     # km/h dip required to count as a corner apex

CONSISTENCY_COLS = ["apex_speed_mean", "brake_pct", "full_throttle_pct",
                    "throttle_aggression", "speed_mean", "trail_brake_pct"]


def lap_metrics(cd: pd.DataFrame) -> dict | None:
    """Technique metrics for a single lap of telemetry, or None if unusable."""
    if cd is None or len(cd) < 50:
        return None
    spd = cd["Speed"].to_numpy(dtype=float)
    thr = cd["Throttle"].to_numpy(dtype=float)
    brk = cd["Brake"].to_numpy()
    brk = brk.astype(bool) if brk.dtype != bool else brk
    n = len(spd)
    if not np.isfinite(spd).any():
        return None

    # cornering: apexes are local minima of the speed trace
    idx, _ = find_peaks(-spd, prominence=APEX_PROMINENCE)
    apex = spd[idx] if len(idx) else np.array([])

    # braking: contiguous brake applications
    d = np.diff(brk.astype(int))
    onsets = int((d == 1).sum()) + (1 if brk[0] else 0)
    brake_samples = int(brk.sum())

    # throttle dynamics
    dthr = np.diff(thr)
    pos = dthr[dthr > 0]
    lifts = int((np.diff((thr >= 99).astype(int)) == -1).sum())

    gear = cd["nGear"].to_numpy(dtype=float) if "nGear" in cd else np.array([])
    drs = cd["DRS"].to_numpy(dtype=float) if "DRS" in cd else np.array([])

    return {
        "brake_pct": 100.0 * brake_samples / n,
        "n_brake_zones": onsets,
        "mean_brake_len": brake_samples / onsets if onsets else 0.0,
        "trail_brake_pct": 100.0 * float(((brk) & (thr > 0)).sum()) / n,
        "apex_speed_mean": float(apex.mean()) if len(apex) else np.nan,
        "apex_speed_std": float(apex.std()) if len(apex) > 1 else np.nan,
        "n_apexes": int(len(apex)),
        "min_speed": float(np.nanmin(spd)),
        "speed_mean": float(np.nanmean(spd)),
        "speed_max": float(np.nanmax(spd)),
        "full_throttle_pct": 100.0 * float((thr >= 99).sum()) / n,
        "partial_throttle_pct": 100.0 * float(((thr > 1) & (thr < 99)).sum()) / n,
        "throttle_aggression": float(pos.mean()) if len(pos) else 0.0,
        "n_lifts": lifts,
        "drs_pct": 100.0 * float((drs > 8).sum()) / n if len(drs) else np.nan,
        "gear_changes": int((np.diff(gear) != 0).sum()) if len(gear) else np.nan,
    }


def aggregate_driver_laps(per_lap: list[dict]) -> dict | None:
    """Mean of each metric across a driver's laps, plus lap-to-lap std
    (the repeatability/consistency signal)."""
    if len(per_lap) < 3:
        return None
    d = pd.DataFrame(per_lap)
    agg = {f"{c}_mean": d[c].mean() for c in d.columns}
    for c in CONSISTENCY_COLS:
        if c in d.columns:
            agg[f"{c}_lapstd"] = d[c].std()
    agg["n_laps_used"] = len(d)
    return agg
