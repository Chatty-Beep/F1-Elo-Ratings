"""
Script 109 — PRACTICE-session telemetry (the fix for the temporal violation).

Script 102 extracts telemetry from the RACE session, which happens AFTER
qualifying. Scoring that against the qualifying head-to-head was therefore a
same-weekend association, not a forecast — the predictor was recorded after the
outcome (see the correction notice in DRIVER_AXES.md §1).

Free practice (FP1/FP2/FP3) runs BEFORE qualifying. Telemetry measured there
can legitimately be used to predict the qualifying result, which makes a
genuine out-of-sample forecasting test possible for the first time.

Same metric definitions as script 102 (imported directly, so the two are
guaranteed comparable): braking, cornering/apex, throttle and lap-to-lap
consistency. All available practice laps at an event are pooled per driver.

Reads the FastF1 cache; skips seasons already extracted. Parallel over races.
Saves data/raw/results/telemetry_practice_{season}.csv
"""
import os
import sys
import warnings
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
from src.config import RAW_DIR
# shared metric definitions live in src/ so joblib worker PROCESSES can import
# them (a dynamically-loaded numbered script cannot be re-imported in a worker)
from src.features.telemetry_metrics import lap_metrics, aggregate_driver_laps

SEASONS_ROUNDS = {
    2018: 21, 2019: 21, 2020: 17, 2021: 22, 2022: 22,
    2023: 23, 2024: 24, 2025: 24, 2026: 14,
}
N_JOBS = max(1, (os.cpu_count() or 8) - 2)
PRACTICE = ["FP1", "FP2", "FP3"]


def process_event(season: int, rnd: int) -> pd.DataFrame:
    from src.data.load_fastf1_data import enable_cache, load_session
    enable_cache(str(RAW_DIR / "cache"))
    per_driver: dict[str, list] = {}
    event_name = None
    for code in PRACTICE:
        try:
            s = load_session(season, rnd, code)
            event_name = event_name or s.event["EventName"]
            laps = s.laps
            laps = laps[laps["LapTime"].notna()]
            if "TrackStatus" in laps.columns:
                laps = laps[laps["TrackStatus"] == "1"]
            for c in ("PitInTime", "PitOutTime"):
                if c in laps.columns:
                    laps = laps[laps[c].isna()]
        except Exception:
            continue
        for drv, dl in laps.groupby("Driver"):
            for _, lap in dl.iterrows():
                try:
                    m = lap_metrics(lap.get_car_data())
                except Exception:
                    m = None
                if m:
                    per_driver.setdefault(drv, []).append(m)
    rows = []
    for drv, laps_m in per_driver.items():
        agg = aggregate_driver_laps(laps_m)
        if agg is None:
            continue
        agg.update({"season": season, "round": rnd, "event_name": event_name,
                    "driver": drv})
        rows.append(agg)
    return pd.DataFrame(rows)


def main():
    out_dir = RAW_DIR / "results"
    jobs = [(s, r) for s, n in SEASONS_ROUNDS.items() for r in range(1, n + 1)
            if not (out_dir / f"telemetry_practice_{s}.csv").exists()]
    if not jobs:
        print("All seasons already extracted.")
        return
    print(f"Extracting PRACTICE telemetry for {len(jobs)} events on {N_JOBS} workers...")
    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(process_event)(s, r) for s, r in jobs)
    allr = pd.concat([r for r in res if r is not None and len(r)], ignore_index=True)
    for season, g in allr.groupby("season"):
        p = out_dir / f"telemetry_practice_{season}.csv"
        g.to_csv(p, index=False)
        print(f"  saved {p.name}: {len(g)} driver-events")
    print(f"\nTotal: {len(allr)} driver-events, {allr.groupby(['season','round']).ngroups} events")


if __name__ == "__main__":
    main()
