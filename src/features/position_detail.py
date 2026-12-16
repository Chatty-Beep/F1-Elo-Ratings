"""Per driver-lap on-track position / battle detail.

The existing racecraft extraction (``compute_racecraft_quality``) only records
"the car behind was faster this lap, did it get past". That throws away the
thing that actually defines a defensive stint: *how close* the cars were, for
*how many consecutive laps*, and under what tyre / track conditions. This module
rebuilds the lap-by-lap picture so a proper defense signal can be built on top.

GAP METHOD (important — read before using the numbers)
------------------------------------------------------
FastF1's ``Lap.Time`` is the **session clock at the moment the driver crosses
the start/finish line completing that lap**. So for two drivers who have
completed the *same number of laps*, the difference of their ``Time`` values is
exactly the on-track gap between them at the line. That is the "gap at the line"
convention used by F1's own timing screens, and it is what we use:

    within each LapNumber group, sort drivers by Time ascending
    gap_ahead_sec  = t[i]   - t[i-1]
    gap_behind_sec = t[i+1] - t[i]

Consequences of this choice, all of them deliberate:

* Ordering comes from ``Time``, not from the official ``Position`` column, so
  gaps are non-negative by construction. ``position`` is still carried through
  as its own column.
* Comparisons are only ever made **between cars on the same lap count**. A
  lapped car sorts to the back of its own LapNumber group, so a leader catching
  a backmarker does not get recorded as a battle. Two lapped cars fighting each
  other *are* recorded, correctly.
* A pit lap inflates that driver's ``Time`` and therefore their gap. This is
  real (it is the classification gap), but it is not a battle, so ``pit_lap``
  is provided to filter those rows out.
* Safety-car / VSC laps compress every gap. ``track_status`` is carried
  unmodified so downstream code can require green-flag racing (``"1"``).

RETIREMENT / PHANTOM-CAR FILTER
-------------------------------
A car that stops on track still gets a ``Time`` stamped at the moment it
stopped, on a lap it never completed. Left in, that car is spliced into the
on-track order at a position it was never in, and it corrupts the gaps of the
cars around it. The 2021 Hungarian GP is the pathological case: BOT, PER, LEC
and STR were all wiped out at turn 1 and carry the *identical* lap-1 ``Time``,
which manufactures a chain of 0.000s "battles" that never happened.

So a driver's final lap row is dropped when it has no ``LapTime`` **and** the
race ran beyond it — i.e. an abandoned lap. Legitimate no-``LapTime`` rows
(red-flag laps, laps under certain track statuses) are kept, as is the final lap
of a driver who reached the chequered flag. Each driver's retirement lap is
still recoverable as their ``max(lap)``.

The 1.0s threshold for ``in_drs_window`` / ``under_pressure`` is measured at the
line, not at the real DRS detection point (which varies per circuit and is not
in the timing feed), so treat it as a close-proximity proxy rather than a literal
DRS-entitlement flag.

Output is one row per (driver, lap) — see ``POSITION_DETAIL_COLS``.

NOTE ON READING THE CSVs: ``track_status`` is a *code* ("1", "12", "124"), not a
number. ``pd.read_csv`` will happily infer it as float and turn "1" into 1.0,
which silently breaks every ``== "1"`` green-flag filter. Use
:func:`load_position_detail`, which sets the dtypes correctly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Proximity threshold in seconds for the attack / pressure flags.
PROXIMITY_SEC = 1.0

#: Track status code for green-flag running.
GREEN = "1"

POSITION_DETAIL_COLS = [
    "season", "round", "event_name", "lap", "driver",
    "position", "lap_time_sec", "track_status",
    "driver_ahead", "gap_ahead_sec", "in_drs_window",
    "driver_behind", "gap_behind_sec", "under_pressure",
    "stint", "compound", "tyre_life", "pit_lap",
]

_BATTLE_COLS = [
    "season", "round", "event_name", "attacker", "defender",
    "lap_start", "lap_end", "n_laps", "min_gap_sec", "mean_gap_sec",
    "resolved_pass",
]


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in POSITION_DETAIL_COLS})


def normalize_status(s: pd.Series) -> pd.Series:
    """Coerce a track_status column back to its string code form.

    Survives the ``read_csv`` float-inference trap: 1.0 -> "1", 124.0 -> "124".
    """
    out = s.astype(str).str.strip()
    return out.str.replace(r"\.0$", "", regex=True)


def compute_position_detail(
    session, season: int, round_number: int, event_name: str
) -> pd.DataFrame:
    """Build the per driver-lap battle table for one race session.

    Parameters
    ----------
    session : fastf1.core.Session
        A loaded race session. Only ``session.laps`` is used, so it is safe (and
        much faster) to load with ``telemetry=False, weather=False,
        messages=False``.

    Returns
    -------
    DataFrame with :data:`POSITION_DETAIL_COLS`, one row per driver-lap.
    """
    laps = getattr(session, "laps", None)
    if laps is None or len(laps) == 0:
        return _empty()

    df = laps.copy()
    # A row without a line-crossing time cannot be placed in the on-track order.
    df = df[df["Time"].notna() & df["LapNumber"].notna()]
    if df.empty:
        return _empty()

    df["lap"] = df["LapNumber"].astype(int)
    df["t"] = df["Time"].dt.total_seconds().astype(float)
    df["driver"] = df["Driver"].astype(str)

    # A driver should appear once per lap; guard against duplicated timing rows.
    df = df.drop_duplicates(subset=["lap", "driver"], keep="first")

    # --- drop abandoned final laps (see module docstring) -------------------
    race_max_lap = int(df["lap"].max())
    driver_last_lap = df.groupby("driver")["lap"].transform("max")
    abandoned = (
        df["LapTime"].isna()
        & (df["lap"] == driver_last_lap)
        & (driver_last_lap < race_max_lap)
    )
    df = df[~abandoned]
    if df.empty:
        return _empty()

    # --- on-track order among cars on the SAME lap count --------------------
    df = df.sort_values(["lap", "t"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("lap", sort=False)
    t_prev = g["t"].shift(1)      # car ahead crossed the line earlier
    t_next = g["t"].shift(-1)     # car behind crosses later
    df["gap_ahead_sec"] = df["t"] - t_prev
    df["gap_behind_sec"] = t_next - df["t"]
    df["driver_ahead"] = g["driver"].shift(1)
    df["driver_behind"] = g["driver"].shift(-1)

    df["in_drs_window"] = df["gap_ahead_sec"].le(PROXIMITY_SEC).fillna(False)
    df["under_pressure"] = df["gap_behind_sec"].le(PROXIMITY_SEC).fillna(False)

    # --- lap / tyre / status context ----------------------------------------
    df["lap_time_sec"] = df["LapTime"].dt.total_seconds() if "LapTime" in df else np.nan
    df["position"] = df["Position"] if "Position" in df else np.nan
    df["track_status"] = (normalize_status(df["TrackStatus"]) if "TrackStatus" in df
                          else pd.Series("", index=df.index))
    df["compound"] = (df["Compound"].astype(str).str.upper() if "Compound" in df
                      else pd.Series("", index=df.index))
    df["stint"] = df["Stint"] if "Stint" in df else np.nan
    df["tyre_life"] = df["TyreLife"] if "TyreLife" in df else np.nan

    pit_in = df["PitInTime"].notna() if "PitInTime" in df else False
    pit_out = df["PitOutTime"].notna() if "PitOutTime" in df else False
    df["pit_lap"] = (pd.Series(pit_in, index=df.index).fillna(False)
                     | pd.Series(pit_out, index=df.index).fillna(False))

    df["season"] = season
    df["round"] = round_number
    df["event_name"] = event_name

    out = df[POSITION_DETAIL_COLS].copy()

    # --- dtypes: this table is ~200k rows, keep it tight --------------------
    out["season"] = out["season"].astype("int16")
    out["round"] = out["round"].astype("int8")
    out["lap"] = out["lap"].astype("int16")
    out["position"] = out["position"].round().astype("Int8")
    out["stint"] = out["stint"].round().astype("Int8")
    out["tyre_life"] = out["tyre_life"].round().astype("Int16")
    for c in ("lap_time_sec", "gap_ahead_sec", "gap_behind_sec"):
        out[c] = out[c].astype("float32").round(3)
    for c in ("in_drs_window", "under_pressure", "pit_lap"):
        out[c] = out[c].astype(bool)
    for c in ("driver_ahead", "driver_behind"):
        out[c] = out[c].fillna("").astype(str)
    out["compound"] = out["compound"].replace({"NAN": "", "NONE": ""})

    return out.reset_index(drop=True)


def load_position_detail(results_dir, seasons=None) -> pd.DataFrame:
    """Read the extracted ``position_detail_{season}.csv`` files with sane dtypes.

    Always use this rather than a bare ``read_csv``: it stops pandas inferring
    ``track_status`` as a float (which turns the code "1" into 1.0 and makes
    every green-flag filter match nothing) and keeps the empty
    ``driver_ahead``/``driver_behind`` sentinels as empty strings.
    """
    results_dir = Path(results_dir)
    if seasons is None:
        paths = sorted(results_dir.glob("position_detail_*.csv"))
    else:
        paths = [results_dir / f"position_detail_{s}.csv" for s in seasons]
    frames = []
    for p in paths:
        if not p.exists():
            continue
        frames.append(pd.read_csv(p, dtype={
            "track_status": str, "compound": str,
            "driver": str, "driver_ahead": str, "driver_behind": str,
            "event_name": str,
        }))
    if not frames:
        return _empty()
    d = pd.concat(frames, ignore_index=True)
    d["track_status"] = normalize_status(d["track_status"])
    for c in ("driver_ahead", "driver_behind", "compound"):
        d[c] = d[c].fillna("")
    return d


def battle_stints(
    detail: pd.DataFrame,
    threshold: float = PROXIMITY_SEC,
    green_only: bool = True,
    exclude_pit: bool = True,
) -> pd.DataFrame:
    """Collapse the per-lap table into consecutive-lap battles.

    A battle is a maximal run of consecutive laps on which the same ``driver``
    sat within ``threshold`` seconds of the same ``driver_ahead``. This is the
    unit a defense rating should actually be built on — "held X off for N laps",
    not "was faster on one lap".

    ``resolved_pass`` is True when the attacker is classified ahead of the
    defender on the lap *after* the run ends.

    Returns one row per battle; empty frame (with the right columns) if none.
    """
    if detail is None or detail.empty:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in _BATTLE_COLS})

    d = detail.copy()
    d["track_status"] = normalize_status(d["track_status"])
    if green_only:
        d = d[d["track_status"] == GREEN]
    if exclude_pit:
        d = d[~d["pit_lap"].astype(bool)]
    d = d[(d["driver_ahead"].astype(str) != "") & (d["gap_ahead_sec"] <= threshold)]
    if d.empty:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in _BATTLE_COLS})

    key = ["season", "round", "driver", "driver_ahead"]
    d = d.sort_values(key + ["lap"], kind="mergesort")
    run_start = (d.groupby(key, sort=False)["lap"].diff() != 1).fillna(True)
    d["battle_id"] = run_start.groupby([d[k] for k in key]).cumsum()

    out = (d.groupby(key + ["battle_id", "event_name"], sort=False)
             .agg(lap_start=("lap", "min"), lap_end=("lap", "max"),
                  n_laps=("lap", "size"),
                  min_gap_sec=("gap_ahead_sec", "min"),
                  mean_gap_sec=("gap_ahead_sec", "mean"))
             .reset_index()
             .rename(columns={"driver": "attacker", "driver_ahead": "defender"}))

    # --- did the attacker get by on the following lap? (vectorised) ---------
    pos = detail[["season", "round", "lap", "driver", "position"]].copy()
    out["next_lap"] = out["lap_end"] + 1
    a = pos.rename(columns={"driver": "attacker", "position": "pos_atk",
                            "lap": "next_lap"})
    b = pos.rename(columns={"driver": "defender", "position": "pos_def",
                            "lap": "next_lap"})
    out = (out.merge(a, on=["season", "round", "next_lap", "attacker"], how="left")
              .merge(b, on=["season", "round", "next_lap", "defender"], how="left"))
    out["resolved_pass"] = (
        pd.to_numeric(out["pos_atk"], errors="coerce")
        < pd.to_numeric(out["pos_def"], errors="coerce")
    ).fillna(False).astype(bool)

    out["n_laps"] = out["n_laps"].astype(int)
    return (out[_BATTLE_COLS]
            .sort_values(["season", "round", "lap_start"])
            .reset_index(drop=True))
