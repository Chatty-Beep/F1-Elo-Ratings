"""
Script 110 — REAL per-event weather from the FastF1 cache.

Replaces the hardcoded 10-tuple of wet events in
``src/features/add_weather_flags.py`` (which only covered 2023-24 and was a
stub) with measured data for every event 2018-2026.

For each RACE session we read ``session.weather_data`` — the FIA live-timing
weather feed, sampled roughly once per minute for the whole session — and
reduce it to one row per event, the headline quantity being

  rainfall_fraction = fraction of weather samples with rain falling

plus temperature / humidity / wind summaries and the sample count so downstream
code can tell a well-measured event from a sparse one.

HUMIDITY QC GATE (see RAIN_MIN_HUMIDITY)
----------------------------------------
The raw ``Rainfall`` boolean is NOT trustworthy in every season. Measured over
all 26,921 samples 2018-2026:

    median relative humidity of rain-flagged samples
      2018   53.2%   (max 71.9%)  <- indistinguishable from 2018's DRY samples
      2019+  86.0%                    (median 46.4%, p95 71.0%)

Sustained rain reaching the ground requires near-saturated surface air; at ~50%
RH falling drops evaporate before landing. A rain flag at 50% RH is therefore a
sensor fault, not weather. We accept a rain sample only when RH >= 60% — a
deliberately loose cut that retains 91.8% of all 2019+ rain samples, so it
barely touches the seasons whose sensor behaves.

The cut is set from atmospheric physics and checked only against the humidity
channel and documented race history, never against any model outcome. It
demotes exactly four events from wet to dry, all four of which are documented
DRY races that were flagged as raining at 48-53% RH:
    2018 Spanish, 2018 Monaco, 2019 Monaco, 2022 Miami.
It retains every documented wet race, including 2018 German (0.260 -> 0.250),
which is the only genuinely wet 2018 event.

Both the gated and the raw fraction are written out, so nothing is hidden.

LIMITATION: this measures RAIN FALLING during the race, not TRACK WETNESS. A
race run on a damp track after the rain stopped scores near zero — 2020 Turkish
(0.043) is the clearest case. Do not read rainfall_fraction == 0 as "full grip".

Reads the warm cache only (no downloads), loads weather WITHOUT laps/telemetry,
parallel over events, skips seasons already written.
Saves data/raw/results/weather_{season}.csv
"""
import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
from src.config import RAW_DIR

SEASONS_ROUNDS = {
    2018: 21, 2019: 21, 2020: 17, 2021: 22, 2022: 22,
    2023: 23, 2024: 24, 2025: 24, 2026: 23,
}
N_JOBS = 14

# Minimum relative humidity (%) for a Rainfall=True sample to be believed.
RAIN_MIN_HUMIDITY = 60.0


def _stats(series, prefix: str) -> dict:
    """nan-safe mean/max/min for one weather channel."""
    keys = [f"{prefix}_mean", f"{prefix}_max", f"{prefix}_min"]
    if series is None or len(series) == 0:
        return dict.fromkeys(keys, np.nan)
    v = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return dict.fromkeys(keys, np.nan)
    return {keys[0]: float(v.mean()), keys[1]: float(v.max()), keys[2]: float(v.min())}


def _longest_run(flags: np.ndarray) -> int:
    """Length of the longest contiguous run of True."""
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return int(best)


def _empty_row(season, rnd, event_name, event_date) -> dict:
    row = {"season": season, "round": rnd, "event_name": event_name,
           "event_date": event_date, "n_samples": 0, "session_minutes": np.nan,
           "rainfall_fraction": np.nan, "rainfall_fraction_raw": np.nan,
           "rain_samples": 0, "rain_samples_raw": 0, "rainfall_any": 0,
           "longest_rain_run_samples": 0, "humidity_mean_when_rain": np.nan,
           "pressure_mean": np.nan}
    for p in ("track_temp", "air_temp", "humidity", "wind_speed"):
        row.update(_stats(None, p))
    return row


def process_event(season: int, rnd: int) -> dict | None:
    from src.data.load_fastf1_data import enable_cache, load_session
    enable_cache(str(RAW_DIR / "cache"))
    try:
        # weather only — laps/telemetry/messages are not needed and cost ~10x
        s = load_session(season, rnd, "R", laps=False, telemetry=False,
                         weather=True, messages=False)
    except Exception as e:
        print(f"  FAIL load {season} R{rnd}: {e}", flush=True)
        return None

    try:
        event_name = str(s.event["EventName"])
        event_date = pd.to_datetime(s.event["EventDate"]).date().isoformat()
    except Exception:
        event_name, event_date = None, None

    # An unloaded session (e.g. a round not yet raced) raises DataNotLoadedError
    # on access, which getattr() does not catch. Skip it LOUDLY (None = no row),
    # never an empty row: an empty row reads as rainfall_any=0, i.e. a confident "dry".
    try:
        w = s.weather_data
    except Exception as e:
        print(f"  FAIL weather {season} R{rnd}: {type(e).__name__}: {e}", flush=True)
        return None
    if w is None or len(w) == 0:
        print(f"  NO WEATHER {season} R{rnd} {event_name}", flush=True)
        return _empty_row(season, rnd, event_name, event_date)

    n = int(len(w))
    raw = (w["Rainfall"].fillna(False).astype(bool).to_numpy()
           if "Rainfall" in w else np.zeros(n, bool))
    hum = (pd.to_numeric(w["Humidity"], errors="coerce").to_numpy(dtype=float)
           if "Humidity" in w else np.full(n, np.nan))

    # physically-implausible rain (dry air) is treated as a sensor fault.
    # NaN humidity -> keep the raw flag rather than silently deleting data.
    plausible = ~np.isfinite(hum) | (hum >= RAIN_MIN_HUMIDITY)
    rain = raw & plausible

    try:
        session_minutes = float((w["Time"].max() - w["Time"].min()).total_seconds() / 60.0)
    except Exception:
        session_minutes = np.nan

    hum_when_rain = float(np.nanmean(hum[raw])) if raw.any() and np.isfinite(hum[raw]).any() else np.nan

    row = {
        "season": season,
        "round": rnd,
        "event_name": event_name,
        "event_date": event_date,
        "n_samples": n,
        "session_minutes": session_minutes,
        "rainfall_fraction": float(rain.mean()),
        "rainfall_fraction_raw": float(raw.mean()),
        "rain_samples": int(rain.sum()),
        "rain_samples_raw": int(raw.sum()),
        "rainfall_any": int(rain.any()),
        "longest_rain_run_samples": _longest_run(rain),
        "humidity_mean_when_rain": hum_when_rain,
    }
    row.update(_stats(w.get("TrackTemp"), "track_temp"))
    row.update(_stats(w.get("AirTemp"), "air_temp"))
    row.update(_stats(w.get("Humidity"), "humidity"))
    row.update(_stats(w.get("WindSpeed"), "wind_speed"))
    row["pressure_mean"] = _stats(w.get("Pressure"), "pressure")["pressure_mean"]

    qc = "" if row["rain_samples"] == row["rain_samples_raw"] else \
        f"  [QC dropped {row['rain_samples_raw'] - row['rain_samples']} implausible rain samples]"
    print(f"  OK {season} R{rnd} {event_name} — n={n} rain={row['rainfall_fraction']:.3f}{qc}",
          flush=True)
    return row


COLUMNS = [
    "season", "round", "event_name", "event_date", "n_samples", "session_minutes",
    "rainfall_fraction", "rainfall_fraction_raw", "rain_samples", "rain_samples_raw",
    "rainfall_any", "longest_rain_run_samples", "humidity_mean_when_rain",
    "track_temp_mean", "track_temp_max", "track_temp_min",
    "air_temp_mean", "air_temp_max", "air_temp_min",
    "humidity_mean", "humidity_max", "humidity_min",
    "wind_speed_mean", "wind_speed_max", "wind_speed_min",
    "pressure_mean",
]


def main():
    out_dir = RAW_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    todo_seasons = [s for s in SEASONS_ROUNDS if not (out_dir / f"weather_{s}.csv").exists()]
    if not todo_seasons:
        print("All seasons already extracted.")
        return
    jobs = [(s, r) for s in todo_seasons for r in range(1, SEASONS_ROUNDS[s] + 1)]
    print(f"Extracting RACE weather for {len(jobs)} events "
          f"({len(todo_seasons)} seasons) on {N_JOBS} workers "
          f"(rain QC: RH >= {RAIN_MIN_HUMIDITY:.0f}%)...")

    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(process_event)(s, r) for s, r in jobs)
    rows = [r for r in res if r is not None]
    if not rows:
        print("No events extracted.")
        return
    allw = pd.DataFrame(rows).reindex(columns=COLUMNS).sort_values(["season", "round"])

    for season, g in allw.groupby("season"):
        p = out_dir / f"weather_{season}.csv"
        g.to_csv(p, index=False)
        print(f"  saved {p.name}: {len(g)} events")

    dropped = int((allw["rain_samples_raw"] - allw["rain_samples"]).sum())
    print(f"\nTotal: {len(allw)} events, {int(allw['n_samples'].sum())} weather samples; "
          f"QC removed {dropped} implausible rain samples "
          f"of {int(allw['rain_samples_raw'].sum())}")


if __name__ == "__main__":
    main()
