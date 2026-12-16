"""
Script 100 — Assemble the multi-dimensional driver fingerprint.

Joins the latest per-driver rating from every axis Elo into one profile table:
each driver's SPEED / DEFENSE / ATTACK / TIRE rating (current-form pre-event
Elo), so you can read a driver's *shape*, not just an overall number — e.g. a
strong qualifier who is also a strong defender, vs a pure-pace driver.

Saves data/processed/driver_axis_profiles.csv and prints the leaders per axis
plus a few notable multi-axis fingerprints.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

AXES = ["speed", "defense", "attack", "tire"]
MIN_EVENTS = 25


def latest(ax):
    e = pd.read_csv(PROCESSED_DIR / f"{ax}_elo.csv")
    last = e.sort_values("event_idx").groupby("driver").tail(1)
    n = e.groupby("driver")[f"{ax}_elo_n_pre"].max()
    return (last.set_index("driver")[f"{ax}_elo_pre"].rename(ax),
            n.rename(f"{ax}_n"))


def main():
    prof = None
    for ax in AXES:
        rating, n = latest(ax)
        part = pd.concat([rating, n], axis=1)
        prof = part if prof is None else prof.join(part, how="outer")
    prof = prof.reset_index().rename(columns={"index": "driver"})

    # event-count proxy = max axis n (these are comparison counts; large)
    prof["max_n"] = prof[[f"{ax}_n" for ax in AXES]].max(axis=1)
    keep = prof[prof["max_n"] >= MIN_EVENTS].copy()

    # standardized profile (z per axis) for cross-axis comparability
    for ax in AXES:
        keep[f"{ax}_z"] = (keep[ax] - keep[ax].mean()) / keep[ax].std()
    keep["overall_z"] = keep[[f"{ax}_z" for ax in AXES]].mean(axis=1)
    keep = keep.sort_values("overall_z", ascending=False).reset_index(drop=True)

    name = {}
    for ax in AXES:
        e = pd.read_csv(PROCESSED_DIR / f"{ax}_elo.csv")
        if "driver" in e.columns:
            pass
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()

    print("=" * 78)
    print("MULTI-AXIS DRIVER FINGERPRINT — Elo per axis (z-scores; higher=better)")
    print("=" * 78)
    print(f"{'driver':22s} {'SPEED':>7} {'DEFEN':>7} {'ATTACK':>7} {'TIRE':>7}  {'overall':>7}")
    for r in keep.head(16).itertuples():
        print(f"{str(name.get(r.driver, r.driver))[:22]:22s} "
              f"{r.speed_z:+7.2f} {r.defense_z:+7.2f} {r.attack_z:+7.2f} {r.tire_z:+7.2f}  {r.overall_z:+7.2f}")

    print("\nPer-axis leaders:")
    for ax in AXES:
        top = keep.sort_values(f"{ax}_z", ascending=False).head(3)
        s = ", ".join(f"{name.get(t.driver, t.driver).split()[-1]}" for t in top.itertuples())
        print(f"  {ax.upper():8s}: {s}")

    keep[["driver"] + AXES + [f"{ax}_z" for ax in AXES] + ["overall_z", "max_n"]].to_csv(
        PROCESSED_DIR / "driver_axis_profiles.csv", index=False)
    print(f"\nSaved: driver_axis_profiles.csv ({len(keep)} drivers)")


if __name__ == "__main__":
    main()
