"""
Script 102 — Per-driver TELEMETRY skill metrics from ~10Hz car data.

The project previously used only lap/sector TIMES. This goes to the actual car
telemetry (Speed, Throttle %, Brake, nGear, DRS, RPM) and computes how a driver
DRIVES, not just how fast the stopwatch says they went — the signal that
separates driver technique from car performance.

Per green-flag lap, from the telemetry trace:

  BRAKING (braking skill)
    brake_pct            % of lap on the brakes
    n_brake_zones        distinct brake applications (≈ heavy corners attacked)
    mean_brake_len       avg samples per brake application (long = early/soft)
    trail_brake_pct      % of samples with brake AND throttle both applied
                         (overlap ⇒ trail-braking / rotation technique)

  CORNERING (speed carry, car placement)
    apex_speed_mean      mean of speed local-minima (corner apexes)
    apex_speed_std       apex-speed consistency WITHIN the lap
    min_speed            slowest point of the lap
    speed_mean/max

  THROTTLE (traction management, corner exit)
    full_throttle_pct    % of lap at ≥99% throttle (commitment)
    partial_throttle_pct % modulating between 1-99% (traction management)
    throttle_aggression  mean positive dThrottle/dt (how hard they pick up power)
    n_lifts              throttle lifts per lap

  OTHER
    drs_pct, gear_changes

Aggregated per driver-event as the MEAN across laps plus the STD across laps
(the std columns are the repeatability/consistency signal — a low std on apex
speed means the driver hits the same mark every lap).

Car-adjustment happens downstream: the teammate delta of each metric at the
same event cancels the car, the track and the conditions.

Known confounds (documented, mitigated where possible): fuel burn-off, tyre age,
traffic, engine modes, safety cars. We restrict to green-flag laps and exclude
in/out laps; the teammate-delta comparison absorbs most of the rest.

Parallel across races (joblib). Reads the FastF1 cache only — no downloads.
Saves data/raw/results/telemetry_skill_{season}.csv
"""
import os
import sys
import warnings
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import find_peaks

warnings.filterwarnings("ignore")

from src.config import RAW_DIR

SEASONS_ROUNDS = {
    2018: 21, 2019: 21, 2020: 17, 2021: 22, 2022: 22,
    2023: 23, 2024: 24, 2025: 24, 2026: 23,
}
N_JOBS = max(1, (os.cpu_count() or 8) - 2)
APEX_PROMINENCE = 20.0     # km/h dip to count as a corner apex


def lap_metrics(cd: pd.DataFrame) -> dict | None:
    """Telemetry metrics for a single lap."""
    if cd is None or len(cd) < 50:
        return None
    spd = cd["Speed"].to_numpy(dtype=float)
    thr = cd["Throttle"].to_numpy(dtype=float)
    brk = cd["Brake"].to_numpy()
    brk = brk.astype(bool) if brk.dtype != bool else brk
    n = len(spd)
    if not np.isfinite(spd).any():
        return None

    # --- cornering: apexes = local minima of the speed trace ---
    idx, _ = find_peaks(-spd, prominence=APEX_PROMINENCE)
    apex = spd[idx] if len(idx) else np.array([])

    # --- braking: contiguous brake applications ---
    d = np.diff(brk.astype(int))
    onsets = int((d == 1).sum()) + (1 if brk[0] else 0)
    brake_samples = int(brk.sum())

    # --- throttle dynamics ---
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


def process_race(season: int, rnd: int) -> pd.DataFrame:
    from src.data.load_fastf1_data import enable_cache, load_session
    enable_cache(str(RAW_DIR / "cache"))
    try:
        s = load_session(season, rnd, "R")
        event = s.event["EventName"]
        laps = s.laps
        laps = laps[laps["LapTime"].notna()]
        if "TrackStatus" in laps.columns:
            laps = laps[laps["TrackStatus"] == "1"]
        # exclude in/out laps (pit stops distort braking & throttle)
        for c in ("PitInTime", "PitOutTime"):
            if c in laps.columns:
                laps = laps[laps[c].isna()]
        if laps.empty:
            return pd.DataFrame()
    except Exception:
        return pd.DataFrame()

    rows = []
    for drv, dl in laps.groupby("Driver"):
        per_lap = []
        for _, lap in dl.iterrows():
            try:
                m = lap_metrics(lap.get_car_data())
            except Exception:
                m = None
            if m:
                per_lap.append(m)
        if len(per_lap) < 3:
            continue
        df = pd.DataFrame(per_lap)
        agg = {f"{c}_mean": df[c].mean() for c in df.columns}
        # lap-to-lap repeatability (the consistency signal)
        for c in ["apex_speed_mean", "brake_pct", "full_throttle_pct",
                  "throttle_aggression", "speed_mean", "trail_brake_pct"]:
            agg[f"{c}_lapstd"] = df[c].std()
        agg.update({"season": season, "round": rnd, "event_name": event,
                    "driver": drv, "n_laps_used": len(df)})
        rows.append(agg)
    return pd.DataFrame(rows)


def main():
    out_dir = RAW_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, r) for s, n in SEASONS_ROUNDS.items() for r in range(1, n + 1)
            if not (out_dir / f"telemetry_skill_{s}.csv").exists()]
    if not jobs:
        print("All seasons already extracted.")
        return
    print(f"Extracting telemetry for {len(jobs)} races on {N_JOBS} workers...")
    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(process_race)(s, r) for s, r in jobs)
    allr = pd.concat([r for r in res if r is not None and len(r)], ignore_index=True)
    for season, g in allr.groupby("season"):
        p = out_dir / f"telemetry_skill_{season}.csv"
        g.to_csv(p, index=False)
        print(f"  saved {p.name}: {len(g)} driver-events")
    print(f"\nTotal: {len(allr)} driver-events, {allr['driver'].nunique()} drivers, "
          f"{allr.groupby(['season','round']).ngroups} races")


if __name__ == "__main__":
    main()
