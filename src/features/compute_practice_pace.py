"""
Per-event per-driver practice-session pace extraction.

Extracts two distinct signals per event:

  FP3 short-run pace : median of driver's fastest 3 valid laps in FP3
                       (proxy for qualifying-spec pace before quali)
  FP2 long-run pace  : median lap time of the best long-run (≥5
                       consecutive green-flag laps on one compound)
                       in FP2  (proxy for race pace before race)

Both are leakage-free for predicting that event's quali / race outcome
because practice happens before the timed sessions on the same weekend.
"""
import numpy as np
import pandas as pd

LONG_RUN_MIN_LAPS = 5
TRIM_QUANTILE = 0.10


def _clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    laps = laps.copy()
    laps = laps[laps["LapTime"].notna()]
    if "PitInTime" in laps.columns:
        laps = laps[laps["PitInTime"].isna()]
    if "PitOutTime" in laps.columns:
        laps = laps[laps["PitOutTime"].isna()]
    if "TrackStatus" in laps.columns:
        laps = laps[laps["TrackStatus"] == "1"]
    laps["lap_sec"] = laps["LapTime"].dt.total_seconds()
    return laps


def fp3_short_run_pace(session) -> pd.DataFrame:
    laps = _clean_laps(session.laps)
    out = []
    for drv, g in laps.groupby("Driver"):
        if len(g) < 3:
            continue
        sorted_laps = g.sort_values("lap_sec")
        top3 = sorted_laps["lap_sec"].iloc[:3]
        out.append({"driver": drv, "fp3_short_pace": float(top3.median()), "n_fp3_laps": int(len(g))})
    return pd.DataFrame(out)


def fp2_long_run_pace(session) -> pd.DataFrame:
    laps = _clean_laps(session.laps)
    if "Stint" not in laps.columns or "Compound" not in laps.columns:
        return pd.DataFrame(columns=["driver", "fp2_long_pace", "n_fp2_long_laps"])

    out = []
    for drv, g in laps.groupby("Driver"):
        best_pace = None
        best_n = 0
        for (stint, comp), sg in g.groupby(["Stint", "Compound"]):
            if len(sg) < LONG_RUN_MIN_LAPS:
                continue
            sg = sg.sort_values("LapNumber")
            lo = sg["lap_sec"].quantile(TRIM_QUANTILE)
            hi = sg["lap_sec"].quantile(1 - TRIM_QUANTILE)
            sgt = sg[(sg["lap_sec"] >= lo) & (sg["lap_sec"] <= hi)]
            if len(sgt) < LONG_RUN_MIN_LAPS:
                sgt = sg
            pace = float(sgt["lap_sec"].median())
            if best_pace is None or pace < best_pace:
                best_pace = pace
                best_n = int(len(sgt))
        if best_pace is not None:
            out.append({"driver": drv, "fp2_long_pace": best_pace, "n_fp2_long_laps": best_n})
    return pd.DataFrame(out)


def compute_event_practice_pace(
    fp2_session, fp3_session, season: int, round_number: int, event_name: str
) -> pd.DataFrame:
    fp2 = fp2_long_run_pace(fp2_session) if fp2_session is not None else pd.DataFrame()
    fp3 = fp3_short_run_pace(fp3_session) if fp3_session is not None else pd.DataFrame()
    if fp2.empty and fp3.empty:
        return pd.DataFrame(columns=[
            "season", "round", "event_name", "driver",
            "fp2_long_pace", "n_fp2_long_laps",
            "fp3_short_pace", "n_fp3_laps",
        ])
    drivers = pd.DataFrame({"driver": sorted(set(fp2.get("driver", pd.Series(dtype=str)).tolist())
                                              | set(fp3.get("driver", pd.Series(dtype=str)).tolist()))})
    out = drivers.merge(fp2, on="driver", how="left").merge(fp3, on="driver", how="left")
    out.insert(0, "event_name", event_name)
    out.insert(0, "round", round_number)
    out.insert(0, "season", season)
    return out
