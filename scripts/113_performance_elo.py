"""
Script 113 — PER-RACE PERFORMANCE ELO: the rating a driver performed AT.

Every other rating here is a running average — it tells you how good a driver
IS. This answers a different question: how good were they THAT WEEKEND? It is
the motorsport analogue of a chess tournament performance rating (the rating
level at which a player's results would have been the expected outcome).

FORMULATION. Elo defines an expected score from a rating difference:
    E = 1 / (1 + 10^(-(R_a - R_b)/400))
Invert it. If a driver achieved score s against an opponent rated R_opp, the
rating at which s was the EXPECTED result is
    R* = R_opp + 400 * log10( s / (1-s) )
That R* is the performance rating.

The chess version uses a win/draw/loss score, which is degenerate for a single
comparison (s = 0 or 1 gives R* = -inf / +inf). We avoid that entirely by using
a CONTINUOUS margin score instead of a binary one:
    s = sigma( -quali_delta_sec / TAU )
so beating your teammate by 0.5s scores near 1, by 0.01s scores near 0.5. The
score is never exactly 0 or 1, so R* is always finite and its magnitude
reflects HOW MUCH the driver outperformed, not merely that they did.

WHY THE TEAMMATE COMPARISON. It is car-exact: both drivers have the same
machinery that weekend, so the performance rating is not contaminated by car
strength. The opponent's rating R_opp is their leakage-safe PRE-event Elo.

SHRINKAGE. A single weekend is one noisy observation (the project's own
variance decomposition puts the event noise at sigma=0.62s against a stable
skill gap of sd=0.33s — see scripts/121). We therefore also report a shrunk
performance rating, pulled toward the driver's pre-event rating by the
reliability weight lambda = tau^2 / (tau^2 + sigma^2), which is the posterior
mean under the Gaussian model. Use `perf_elo` to rank single drives; use
`perf_elo_shrunk` if you want a stable quantity.

Saves data/processed/performance_elo.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index

TAU = 0.30          # seconds; the margin scale mapping a gap to a score in (0,1)
CLIP = 0.999        # keep the logit finite for extreme blowouts
SIGMA_EVENT = 0.620  # event noise (measured in scripts/121)
SD_TRUE = 0.328      # stable between-pair skill sd (measured in scripts/121)
MIN_EVENTS = 20


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w)
    elo = pd.read_csv(PROCESSED_DIR / "speed_elo.csv")[
        ["season", "round", "driver", "speed_elo_pre"]]
    w = w.merge(elo, on=["season", "round", "driver"], how="left")

    rows = []
    for (s, r, ev, t), g in w.groupby(["season", "round", "event_name", "team"]):
        g = g.dropna(subset=["quali_delta_sec", "speed_elo_pre"])
        if len(g) != 2:
            continue
        for i in (0, 1):
            me, opp = g.iloc[i], g.iloc[1 - i]
            # quali_delta_sec is stored PER DRIVER — each row already carries
            # that driver's own signed gap to their teammate (verified: at 2021
            # Hungary PER=+0.581, VER=-0.581). Do NOT negate for the second row.
            delta = float(me["quali_delta_sec"])          # <0 ⇒ me faster
            score = 1.0 / (1.0 + np.exp(delta / TAU))
            score = float(np.clip(score, 1 - CLIP, CLIP))
            perf = float(opp["speed_elo_pre"]) + 400.0 * np.log10(score / (1 - score))
            rows.append({
                "season": s, "round": r, "event_name": ev, "team": t,
                "driver": me["driver"], "teammate": opp["driver"],
                "quali_gap_sec": -delta,                   # +ve = faster than teammate
                "opponent_elo_pre": float(opp["speed_elo_pre"]),
                "own_elo_pre": float(me["speed_elo_pre"]),
                "perf_elo": perf,
            })
    P = pd.DataFrame(rows)
    # shrink one noisy weekend toward the driver's pre-event rating
    lam = SD_TRUE ** 2 / (SD_TRUE ** 2 + SIGMA_EVENT ** 2)
    P["perf_elo_shrunk"] = P["own_elo_pre"] + lam * (P["perf_elo"] - P["own_elo_pre"])
    P["delta_vs_expectation"] = P["perf_elo"] - P["own_elo_pre"]
    P.to_csv(PROCESSED_DIR / "performance_elo.csv", index=False)

    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    print(f"{len(P)} driver-events rated  (lambda_shrink = {lam:.2f})\n")

    print("=" * 78)
    print("TOP 15 SINGLE-WEEKEND PERFORMANCES (qualifying, car-exact)")
    print("=" * 78)
    top = P.sort_values("perf_elo", ascending=False).head(15)
    for i, r_ in enumerate(top.itertuples(), 1):
        print(f"  {i:>2} {r_.perf_elo:7.0f}  {str(name.get(r_.driver, r_.driver))[:18]:18s} "
              f"{r_.season} {str(r_.event_name)[:24]:24s} +{r_.quali_gap_sec:.3f}s vs "
              f"{r_.teammate}")

    print("\n" + "=" * 78)
    print("BIGGEST OVERPERFORMANCES vs own pre-event rating")
    print("=" * 78)
    for i, r_ in enumerate(P.sort_values("delta_vs_expectation", ascending=False)
                           .head(10).itertuples(), 1):
        print(f"  {i:>2} {r_.delta_vs_expectation:+7.0f}  "
              f"{str(name.get(r_.driver, r_.driver))[:18]:18s} {r_.season} "
              f"{str(r_.event_name)[:26]:26s} (+{r_.quali_gap_sec:.3f}s)")

    print("\n" + "=" * 78)
    print("CAREER MEAN PERFORMANCE (drivers with >= %d rated weekends)" % MIN_EVENTS)
    print("=" * 78)
    agg = P.groupby("driver").agg(mean_perf=("perf_elo", "mean"),
                                  mean_delta=("delta_vs_expectation", "mean"),
                                  n=("perf_elo", "size"))
    agg = agg[agg.n >= MIN_EVENTS].sort_values("mean_perf", ascending=False)
    print(f"  {'#':>2} {'driver':22s} {'mean perf':>10s} {'vs expectation':>15s} {'n':>4s}")
    for i, (d, r_) in enumerate(agg.head(12).iterrows(), 1):
        print(f"  {i:>2} {str(name.get(d, d))[:22]:22s} {r_.mean_perf:10.0f} "
              f"{r_.mean_delta:+15.1f} {int(r_.n):4d}")

    # 2021 Hungary acceptance check (the project's flagship event)
    hu = P[(P.season == 2021) & (P.event_name.str.contains("Hungar", case=False))]
    if len(hu):
        print("\n2021 Hungarian GP (the flagship event) — qualifying performance:")
        for r_ in hu.sort_values("perf_elo", ascending=False).itertuples():
            print(f"    {str(name.get(r_.driver, r_.driver))[:20]:20s} perf {r_.perf_elo:7.0f}  "
                  f"({r_.delta_vs_expectation:+.0f} vs expectation)")
    print(f"\nSaved: performance_elo.csv")


if __name__ == "__main__":
    main()
