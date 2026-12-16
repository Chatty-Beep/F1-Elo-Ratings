"""
Per-driver per-event racecraft quality metrics.

For each lap N in a race, we identify:
  - the *defender* at position p (slower lap time)
  - the *chaser*   at position p+1 (faster lap time but didn't pass)

A "successful defense" on lap N is when the chaser was faster than the
defender on lap N but is still behind the defender on lap N+1.

Defense quality (per defender-event):
  Σ  max(0, defender_lap_time - chaser_lap_time) * is_held_next_lap

  i.e. seconds-of-pace-deficit-held-off across the race.

Attack quality (per chaser-event):
  Σ  max(0, defender_lap_time - chaser_lap_time) * (passed_on_lap_N+1)

  i.e. how much faster you were than the car ahead, weighted by whether
  you actually passed.

Returns per-driver per-event scalars. Aggregating later in the feature
layer (rolling skill) is straightforward.
"""
import numpy as np
import pandas as pd

_DETAIL_COLS = ["season", "round", "event_name", "lap",
                "defender", "chaser", "deficit_sec", "held", "passed"]


def _green_laps(session) -> pd.DataFrame:
    """Timed, positioned, green-flag laps. Shared by _duels and the per-event
    driver roster so both see the same lap set."""
    laps = session.laps.copy()
    laps = laps[laps["LapTime"].notna() & laps["Position"].notna() & laps["LapNumber"].notna()].copy()
    if "TrackStatus" in laps.columns:
        laps = laps[laps["TrackStatus"] == "1"].copy()
    return laps


def _duels(session) -> pd.DataFrame:
    """Per-lap defensive duels from the lap-by-lap data.

    One row per (lap, defender at pos p, chaser at pos p+1) where the chaser was
    FASTER on that lap (deficit_sec>0). `held` = chaser still behind next lap;
    `passed` = chaser got by. Returns columns lap/defender/chaser/deficit_sec/
    held/passed (empty frame if no green-flag duels)."""
    laps = _green_laps(session)
    if laps.empty:
        return pd.DataFrame(columns=["lap", "defender", "chaser", "deficit_sec", "held", "passed"])

    laps["lap_sec"] = laps["LapTime"].dt.total_seconds()
    laps["LapNumber"] = laps["LapNumber"].astype(int)
    laps["Position"] = laps["Position"].astype(int)

    driver_at = laps.set_index(["LapNumber", "Position"])["Driver"].to_dict()
    lapsec_at = laps.set_index(["LapNumber", "Driver"])["lap_sec"].to_dict()
    pos_next = (laps[["Driver", "LapNumber", "Position"]]
                .assign(LapNumber=lambda d: d["LapNumber"] - 1)
                .rename(columns={"Position": "Position_next_lap"})
                .set_index(["Driver", "LapNumber"])["Position_next_lap"].to_dict())

    rows = []
    for _, lap in laps.iterrows():
        defender = lap["Driver"]
        n = int(lap["LapNumber"]); p = int(lap["Position"])
        chaser = driver_at.get((n, p + 1))
        if chaser is None:
            continue
        chaser_sec = lapsec_at.get((n, chaser))
        if chaser_sec is None:
            continue
        deficit = float(lap["lap_sec"]) - float(chaser_sec)  # >0 ⇒ chaser faster
        if deficit <= 0:
            continue
        chaser_next = pos_next.get((chaser, n))
        if chaser_next is None:
            continue
        held = chaser_next > p
        rows.append({"lap": n, "defender": defender, "chaser": chaser,
                     "deficit_sec": deficit, "held": bool(held), "passed": not bool(held)})
    return pd.DataFrame(rows)


def compute_event_racecraft_laps(session, season, round_number, event_name) -> pd.DataFrame:
    """The per-lap duel detail (was discarded before) — the lap-by-lap signal
    needed for a proper defensive hold-rate and chaser-car-gap weighting."""
    ev = _duels(session)
    if ev.empty:
        return pd.DataFrame(columns=_DETAIL_COLS)
    ev.insert(0, "event_name", event_name)
    ev.insert(0, "round", round_number)
    ev.insert(0, "season", season)
    return ev[_DETAIL_COLS]


def compute_event_racecraft(
    session, season: int, round_number: int, event_name: str
) -> pd.DataFrame:
    ev = _duels(session)
    if ev.empty:
        return pd.DataFrame(columns=[
            "season", "round", "event_name", "driver",
            "defense_quality", "attack_quality", "n_defense_laps", "n_attack_laps",
        ])

    # Defender-side aggregation: defense_quality = sum(deficit on held laps)
    def_agg = (ev[ev["held"]]
               .groupby("defender", as_index=False)
               .agg(defense_quality=("deficit_sec", "sum"),
                    n_defense_laps=("deficit_sec", "size"))
               .rename(columns={"defender": "driver"}))

    # Chaser-side aggregation: attack_quality = sum(deficit on passed laps)
    atk_agg = (ev[ev["passed"]]
               .groupby("chaser", as_index=False)
               .agg(attack_quality=("deficit_sec", "sum"),
                    n_attack_laps=("deficit_sec", "size"))
               .rename(columns={"chaser": "driver"}))

    laps = _green_laps(session)
    out = (laps[["Driver"]].drop_duplicates()
           .rename(columns={"Driver": "driver"})
           .merge(def_agg, on="driver", how="left")
           .merge(atk_agg, on="driver", how="left"))
    out["defense_quality"] = out["defense_quality"].fillna(0.0)
    out["attack_quality"]  = out["attack_quality"].fillna(0.0)
    out["n_defense_laps"]  = out["n_defense_laps"].fillna(0).astype(int)
    out["n_attack_laps"]   = out["n_attack_laps"].fillna(0).astype(int)
    out.insert(0, "event_name", event_name)
    out.insert(0, "round", round_number)
    out.insert(0, "season", season)
    return out
