"""
Script 106 — Track-conditioned driver skill (corner-type specialism).

The remaining goal-post item: make the rating "take into account track
features". Circuits differ in what they demand — Monaco is slow-corner and
traction limited, Monza is straight-line power, Suzuka is high-speed corners —
and drivers plausibly differ in where their advantage comes from.

Each event is assigned a dominant ARCHETYPE from the project's TRACK_FEATURES
(z-scored across events, take the argmax demand):
    high_speed  |  slow_technical  |  straights_power  |  traction

Then per driver we measure skill SEPARATELY within each archetype, using the
car-controlled teammate qualifying margin (pure driver signal, car cancels):
    skill[driver, archetype] = mean teammate quali advantage on those tracks

and the telemetry composite equivalent, so specialism can be read from
technique as well as from pace.

VALIDATION (the honest part, per the project's don't-overfit rule): does
knowing a driver's *track-type* skill predict their teammate H2H at a held-out
event of that type BETTER than their overall skill? If specialism is real it
should; if it is noise, it will not. Walk-forward, 2025-26 held out.

Saves data/processed/track_conditioned_skill.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index

DEMANDS = {"high_speed": "high_speed_demand", "slow_technical": "slow_demand",
           "straights_power": "straight_demand", "traction": "traction_demand"}
MIN_EVENTS_PER_TYPE = 4


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w)
    have = [c for c in DEMANDS.values() if c in w.columns]
    if not have:
        print("track demand features not found"); return

    # --- assign each event a dominant archetype (z-score demands across events) ---
    ev = w.drop_duplicates("event_idx")[["event_idx", "season", "round", "event_name"] + have].copy()
    for c in have:
        ev[f"z_{c}"] = (ev[c] - ev[c].mean()) / ev[c].std()
    zc = [f"z_{c}" for c in have]
    inv = {f"z_{v}": k for k, v in DEMANDS.items() if v in have}
    ev["archetype"] = ev[zc].idxmax(axis=1).map(inv)
    print("Events per archetype:")
    print(ev["archetype"].value_counts().to_string())
    w = w.merge(ev[["event_idx", "archetype"]], on="event_idx", how="left")

    # --- teammate quali margin per driver-event (car-controlled) ---
    d = w.dropna(subset=["quali_delta_sec", "archetype"]).copy()
    d["adv"] = -d["quali_delta_sec"]     # +ve = faster than teammate

    tel = PROCESSED_DIR / "telemetry_composite.csv"
    if tel.exists():
        t = pd.read_csv(tel)
        d = d.merge(t, on=["season", "round", "event_name", "driver"], how="left")

    # --- per-driver skill by archetype (train seasons only) ---
    tr = d[d.season <= 2024]
    overall = tr.groupby("driver")["adv"].mean()
    bytype = tr.groupby(["driver", "archetype"])["adv"].agg(["mean", "size"])
    bytype = bytype[bytype["size"] >= MIN_EVENTS_PER_TYPE]["mean"].unstack()

    prof = bytype.join(overall.rename("overall"), how="inner")
    spec = prof[[c for c in bytype.columns]].sub(prof["overall"], axis=0)  # relative specialism
    n_ok = spec.dropna(thresh=2).index
    print("\n" + "=" * 74)
    print("TRACK SPECIALISM — teammate quali advantage vs own average (sec; +ve = better here)")
    print("=" * 74)
    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    show = spec.loc[n_ok].reindex(prof.loc[n_ok, "overall"].sort_values(ascending=False).index)
    hdr = "  ".join(f"{c[:14]:>14}" for c in spec.columns)
    print(f"{'driver':20s} {hdr}")
    for drv in show.head(14).index:
        vals = "  ".join(("%+14.3f" % show.loc[drv, c]) if pd.notna(show.loc[drv, c]) else " " * 14
                         for c in spec.columns)
        print(f"{str(name.get(drv, drv))[:20]:20s} {vals}")

    # --- VALIDATION: does track-type skill beat overall skill OOS? ---
    te = d[d.season > 2024]
    rows = []
    for (s, r, t), g in te.groupby(["season", "round", "team"]):
        g = g.sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        arch = a["archetype"]
        if arch not in bytype.columns:
            continue
        ov = overall.get(a.driver, np.nan) - overall.get(b.driver, np.nan)
        tt = bytype.loc[a.driver, arch] - bytype.loc[b.driver, arch] \
            if a.driver in bytype.index and b.driver in bytype.index else np.nan
        if pd.isna(ov) or pd.isna(tt):
            continue
        rows.append({"y": 1 if a["adv"] > b["adv"] else 0, "overall": ov, "tracktype": tt})
    V = pd.DataFrame(rows)
    print("\n" + "=" * 74)
    print(f"OOS VALIDATION (2025-26, n={len(V)} teammate pairs at typed circuits)")
    print("=" * 74)
    if len(V) >= 40:
        for col in ["overall", "tracktype"]:
            acc = np.mean((V[col] > 0) == (V["y"] == 1))
            from scipy import stats
            p = stats.binomtest(int(acc * len(V)), len(V), 0.5, alternative="greater").pvalue
            print(f"  predict teammate winner from {col:10s} skill: {acc*100:.1f}%   p={p:.2e}")
        # does specialism add anything beyond overall?
        both = np.mean(((V["overall"] + V["tracktype"]) / 2 > 0) == (V["y"] == 1))
        print(f"  {'blend of the two':32s}: {both*100:.1f}%")
        print("\n  Reading: if track-type ≈ overall, corner-type specialism is mostly noise")
        print("  at this sample size; if it beats overall, the conditioning earns its place.")
    prof.to_csv(PROCESSED_DIR / "track_conditioned_skill.csv")
    print(f"\nSaved: track_conditioned_skill.csv ({len(prof)} drivers)")


if __name__ == "__main__":
    main()
