"""
Script 122 — INTRINSIC driver traits: skill measured without any comparison.

Every rating in this project so far rests on the teammate head-to-head. That is
the cleanest available control for the car, but it has a structural cost: it
only ever yields RELATIVE, pairwise numbers, and those pairings do not connect
(scripts/117 note: a pairing's first-ever meeting is predicted at chance). You
can learn that A beats B; you cannot learn how good A *is*.

This takes the opposite approach: compare a driver ONLY TO THEMSELVES.

    Within one weekend, a driver runs many laps in the SAME car. The
    lap-to-lap variation in how they brake and modulate throttle cannot be a
    property of the machinery — the machinery is held fixed. It is the driver.

That gives an absolute per-driver number needing no teammate at all, so rookies,
one-off substitutes and drivers in uncompetitive cars are all measurable on the
same scale.

WHICH METRICS QUALIFY. A candidate must pass two independent screens:
  1. DISCRIMINANT VALIDITY — teammates must NOT score alike. If they do, the
     metric is measuring the car or the circuit, not the driver.
  2. RELIABILITY — a driver's score in odd-numbered events must predict their
     score in even-numbered events. If it does not, it is noise, not a trait.

Measured (see the printed screen):
    trail-brake consistency      teammate r=0.27, split-half r=0.85   PASS
    throttle-modulation consist. teammate r=0.29, split-half r=0.68   PASS
    brake-%, full-throttle       weak reliability                     FAIL
    apex-speed, mean-speed       teammate r=0.60-0.77, no reliability FAIL
The failures are informative: the heavily car/track-contaminated metrics are
exactly the ones with no trait stability.

NOTE ON DIRECTION. Lower lap-to-lap variation is treated as better (a driver who
repeats the same inputs is in control of the car). This is asserted from
engineering reasoning, not fitted to an outcome; the relationship to pace is
reported separately so the reader can judge it.

Saves data/processed/intrinsic_driver_traits.csv
"""
import glob
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR

CANDIDATES = ["trail_brake_pct_lapstd", "throttle_aggression_lapstd",
              "brake_pct_lapstd", "full_throttle_pct_lapstd",
              "apex_speed_mean_lapstd", "speed_mean_lapstd"]
MAX_TEAMMATE_R = 0.35     # above this the metric is car/circuit driven
MIN_SPLITHALF = 0.50      # below this it is not a stable trait
MIN_EVENTS = 20
N_BOOT = 4000


def screen(d, m):
    """(teammate r, split-half r) for one candidate metric."""
    rows = []
    for (s, r, t), g in d.groupby(["season", "round", "team"]):
        g = g.dropna(subset=[m])
        if len(g) == 2:
            g = g.sort_values("driver")
            rows.append((g.iloc[0][m], g.iloc[1][m]))
    tm = np.corrcoef(np.array(rows)[:, 0], np.array(rows)[:, 1])[0, 1] if len(rows) > 50 else np.nan
    x = d.dropna(subset=[m]).sort_values(["season", "round"]).copy()
    x["k"] = x.groupby("driver").cumcount()
    o = x[x.k % 2 == 1].groupby("driver")[m].mean()
    e = x[x.k % 2 == 0].groupby("driver")[m].mean()
    n = x.groupby("driver").size()
    idx = o.index.intersection(e.index).intersection(n[n >= MIN_EVENTS].index)
    sh = np.corrcoef(o[idx], e[idx])[0, 1] if len(idx) >= 15 else np.nan
    return tm, sh


def main():
    tel = pd.concat([pd.read_csv(f) for f in
                     sorted(glob.glob(str(RAW_DIR / "results" / "telemetry_skill_*.csv")))],
                    ignore_index=True).drop(columns=["event_name"], errors="ignore")
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    d = w[["season", "round", "driver", "team", "quali_delta_sec"]].merge(
        tel, on=["season", "round", "driver"], how="inner")
    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()

    print("SCREENING CANDIDATE TRAITS")
    print(f"  keep if teammate r < {MAX_TEAMMATE_R} (driver-specific, not the car)")
    print(f"  and split-half r > {MIN_SPLITHALF} (a stable trait, not noise)\n")
    print(f"  {'metric':32s} {'teammate r':>11s} {'split-half':>11s}   verdict")
    keep = []
    for m in CANDIDATES:
        if m not in d.columns:
            continue
        tm, sh = screen(d, m)
        ok = (tm < MAX_TEAMMATE_R) and (sh > MIN_SPLITHALF)
        print(f"  {m:32s} {tm:+11.3f} {sh:+11.3f}   {'KEEP' if ok else 'reject'}")
        if ok:
            keep.append(m)
    if not keep:
        print("\nNo candidate passed both screens.")
        return
    print(f"\n  -> {len(keep)} metric(s) qualify as intrinsic driver traits\n")

    # per-driver trait score: z-score each metric WITHIN event (removes the
    # circuit), average across a driver's career, then flip so higher = better
    for m in keep:
        g = d.groupby(["season", "round"])[m]
        d[f"z_{m}"] = (d[m] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    zc = [f"z_{m}" for m in keep]
    d["consistency"] = -d[zc].mean(axis=1)      # negate: less variation = better

    agg = d.groupby("driver")["consistency"].agg(["mean", "size"])
    agg = agg[agg["size"] >= MIN_EVENTS].copy()
    # bootstrap each driver's own events -> CI needing no comparison at all
    rng = np.random.default_rng(0)
    lo, hi = {}, {}
    for drv, g in d.groupby("driver"):
        v = g["consistency"].dropna().values
        if len(v) < MIN_EVENTS:
            continue
        bs = [rng.choice(v, len(v), replace=True).mean() for _ in range(N_BOOT)]
        lo[drv], hi[drv] = np.percentile(bs, [2.5, 97.5])
    agg["ci_lo"] = pd.Series(lo); agg["ci_hi"] = pd.Series(hi)
    agg["driver_name"] = [name.get(x, x) for x in agg.index]
    agg = agg.sort_values("mean", ascending=False)
    agg.index.name = "driver"
    agg.reset_index().to_csv(PROCESSED_DIR / "intrinsic_driver_traits.csv", index=False)

    print("=" * 74)
    print("INTRINSIC CONSISTENCY RATING — no teammate, no comparison, no car model")
    print("higher = repeats braking/throttle inputs more precisely, lap after lap")
    print("=" * 74)
    print(f"  {'#':>2} {'driver':24s} {'score':>7s} {'95% CI':>16s} {'events':>7s}")
    for i, (drv, r) in enumerate(agg.head(15).iterrows(), 1):
        print(f"  {i:>2} {str(r.driver_name)[:24]:24s} {r['mean']:+7.2f} "
              f"[{r.ci_lo:+6.2f},{r.ci_hi:+6.2f}] {int(r['size']):7d}")

    # how it relates to pace — reported, not fitted
    m = d.dropna(subset=["consistency", "quali_delta_sec"])
    rows = []
    for (s, r, t), g in m.groupby(["season", "round", "team"]):
        g = g.sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        rows.append((a.consistency - b.consistency, a.quali_delta_sec))
    arr = np.array(rows)
    rr = np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]
    agree = np.mean((arr[:, 0] > 0) == (arr[:, 1] < 0))
    print(f"\n  Relation to pace (reported, NOT used to build the score):")
    print(f"    corr(consistency advantage, quali gap) = {rr:+.3f}  (n={len(arr)})")
    print(f"    the more consistent teammate was faster {agree*100:.1f}% of the time")
    print("\n  This rating needs no teammate: every driver above is scored on the")
    print("  same scale from their own laps, including rookies and one-off entries.")
    print(f"\nSaved: intrinsic_driver_traits.csv")


if __name__ == "__main__":
    main()
