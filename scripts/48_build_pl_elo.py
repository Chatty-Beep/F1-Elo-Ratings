"""
Script 48 — Walk-forward Plackett-Luce skill ratings (Phase 1 of holistic
rating plan).

Replaces the existing pairwise field_elo with a true full-field update:
each event's complete finishing order updates every driver's skill.

For each event in chronological order:
  1. Snapshot current skills BEFORE the update (these go into pl_skill_pre)
  2. Build the finishing order from race_results (classified finishers only)
  3. Apply Plackett-Luce gradient update with learning rate `lr`

DNF handling: only classified finishers contribute to the order. DNF is
ignored (no skill change for that event), since DNF often reflects
mechanical failure / first-corner accident rather than skill.

Saves:
  data/processed/pl_elo_driver.csv
    columns: season, round, event_name, event_idx, driver, pl_skill_pre, pl_n_pre
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import RAW_DIR, PROCESSED_DIR
from src.ratings.plackett_luce import pl_update

LR = 0.07
L2 = 0.005


def load_race_results() -> pd.DataFrame:
    frames = []
    for season in range(2018, 2027):
        path = RAW_DIR / "results" / f"race_results_{season}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rr = load_race_results()
    print(f"Loaded {len(rr)} race-result rows.")

    # event ordering
    events = (rr[["season", "round", "event_name"]]
              .drop_duplicates()
              .sort_values(["season", "round"])
              .reset_index(drop=True))
    events["event_idx"] = np.arange(1, len(events) + 1)
    rr = rr.merge(events, on=["season", "round", "event_name"], how="left")

    # driver index map
    drivers = sorted(rr["driver"].dropna().unique().tolist())
    drv_to_i = {d: i for i, d in enumerate(drivers)}
    n_drivers = len(drivers)
    print(f"Total unique drivers: {n_drivers}")

    skills = np.zeros(n_drivers, dtype=float)
    n_events_seen = np.zeros(n_drivers, dtype=int)

    pre_rows = []

    for _, ev in events.iterrows():
        s, r, ename, eid = ev["season"], ev["round"], ev["event_name"], ev["event_idx"]

        ev_rows = rr[(rr["season"] == s) & (rr["round"] == r)].copy()
        if ev_rows.empty:
            continue

        # snapshot BEFORE update
        for _, row in ev_rows.iterrows():
            d = row["driver"]
            if d not in drv_to_i:
                continue
            di = drv_to_i[d]
            pre_rows.append({
                "season": int(s),
                "round": int(r),
                "event_name": ename,
                "event_idx": int(eid),
                "driver": d,
                "pl_skill_pre": float(skills[di]),
                "pl_n_pre": int(n_events_seen[di]),
            })

        # build finishing order — classified finishers only, sorted by finish_position
        classified_mask = (
            ev_rows["did_start"].astype(str).str.lower().isin(["true", "1", "1.0"]) &
            ev_rows["classified"].astype(str).str.lower().isin(["true", "1", "1.0"]) &
            ev_rows["finish_position"].notna()
        )
        clean = ev_rows[classified_mask].copy()
        clean = clean.sort_values("finish_position")

        if len(clean) < 2:
            continue

        order_i = [drv_to_i[d] for d in clean["driver"].tolist() if d in drv_to_i]
        all_drivers_in_event = [drv_to_i[d] for d in ev_rows["driver"].tolist() if d in drv_to_i]

        skills = pl_update(skills, all_drivers_in_event, order_i, lr=LR, l2=L2)

        for d in clean["driver"].tolist():
            if d in drv_to_i:
                n_events_seen[drv_to_i[d]] += 1

    out = pd.DataFrame(pre_rows)
    out_path = PROCESSED_DIR / "pl_elo_driver.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}  ({len(out)} rows)")

    # quick sanity print of final standings (last event's pre + final post)
    final_skills = pd.DataFrame({
        "driver": drivers,
        "skill": skills,
        "n_events": n_events_seen,
    }).sort_values("skill", ascending=False)
    print("\nTop 15 drivers by final PL skill:")
    print(final_skills[final_skills["n_events"] >= 10].head(15).to_string(index=False))
    print("\nBottom 10 drivers (min 10 events):")
    print(final_skills[final_skills["n_events"] >= 10].tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
