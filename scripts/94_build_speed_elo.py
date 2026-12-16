"""
Script 94 — SPEED Elo: adaptive, car-adjusted one-lap pace rating.

The first axis of the multi-dimensional Elo system (engine: src/ratings/axis_elo.py).
Two channels update one SPEED pool per driver, event-by-event 2018->2026:

  - TEAMMATE channel (K=24, car-EXACT): one matchup per team per weekend.
    s_a = quali_h2h_win, margin from |quali_delta_sec| (seconds). Teammates
    share a car, so this is pure driver pace — the clean anchor.
  - FIELD channel (K=4, car-ADJUSTED): all cross-car pairs in the event ranked
    by the car-adjusted residual r[d,e] = gap_to_pole + car_perf_rating
    (= event + driver_skill within an event, so the event term cancels and the
    comparison ranks drivers by skill, NOT grid slot). This lets a slow-car
    overachiever gain SPEED-Elo over a fast-car under-deliverer.

Skill, not results: the input is quali_time (pre-penalty, pre-DNF), never grid
or finishing position.

Validation: the converged SPEED-Elo should correlate strongly with the static
car-adjusted decomposition (driver_skill_ratings.csv). Saves
data/processed/speed_elo.csv.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index
from src.ratings.axis_elo import (compute_axis_elo, teammate_comparisons,
                                   field_comparisons, margin_multiplier,
                                   bootstrap_axis_elo, separability)

TAU_TEAMMATE = 0.15    # seconds
TAU_FIELD = 0.003      # fractional gap units
K_TEAMMATE = 24.0
K_FIELD = 4.0
N_BOOT = 400           # event-block bootstrap replicates for the published CI
MIN_EVENTS = 20        # only rank drivers with this many comparisons


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w["qt"] = pd.to_timedelta(w["quali_time"], errors="coerce").dt.total_seconds()
    w = add_event_index(w)

    # Car-adjusted field residual, LEAKAGE-FREE.
    #
    # This previously subtracted car_perf_ratings.csv, which script 75 fits on
    # ALL seasons 2018-2026 — including the holdout. Consuming it inside a
    # walk-forward Elo falsified the leakage-safety guarantee (flagged by the
    # 2026-06-26 statistical audit). We now estimate each team's strength from
    # its OWN PRIOR EVENTS only: an expanding mean of the team's gap-to-pole,
    # shifted by one event so the current weekend never informs its own
    # adjustment. Teams with no history yet fall back to the event's field mean.
    w["pole_t"] = w.groupby("event_idx")["qt"].transform("min")
    w["gap_pole"] = (w["qt"] - w["pole_t"]) / w["pole_t"]
    w = w.sort_values("event_idx")
    te = w.groupby(["team", "event_idx"], as_index=False)["gap_pole"].mean()
    te = te.sort_values("event_idx")
    te["car_prior"] = (te.groupby("team")["gap_pole"]
                         .transform(lambda s: s.shift(1).expanding().mean()))
    w = w.merge(te[["team", "event_idx", "car_prior"]], on=["team", "event_idx"], how="left")
    w["car_prior"] = w["car_prior"].fillna(w.groupby("event_idx")["gap_pole"].transform("mean"))
    # residual = how far the driver beat the pace their car has been showing
    w["residual"] = w["gap_pole"] - w["car_prior"]

    # ---- TEAMMATE channel ----
    tm_rows = []
    for (s, r, ev, team), g in w.groupby(["season", "round", "event_name", "team"]):
        g = g.dropna(subset=["quali_h2h_win", "quali_delta_sec"]).sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        tm_rows.append({
            "event_idx": int(a["event_idx"]), "season": s, "round": r, "event_name": ev,
            "driver_a": a["driver"], "driver_b": b["driver"],
            "s_a": float(a["quali_h2h_win"]), "margin_sec": float(a["quali_delta_sec"]),
        })
    tm = pd.DataFrame(tm_rows)
    tm_cmp = teammate_comparisons(tm, s_col="s_a", margin_col="margin_sec",
                                  tau=TAU_TEAMMATE, k=K_TEAMMATE)

    # ---- FIELD channel ----
    et = w.dropna(subset=["residual"])[
        ["event_idx", "season", "round", "event_name", "driver", "residual"]
    ].rename(columns={"driver": "entity"})
    fld_cmp = field_comparisons(et, metric_col="residual", lower_is_better=True,
                                tau=TAU_FIELD, k=K_FIELD)

    # FIELD CHANNEL DISABLED (2026-06-26). It required a cross-car adjustment,
    # and every available adjustment is either leaked (car_perf_ratings.csv is
    # fit on all seasons) or too noisy to help: agreement with the independent
    # static decomposition is r=0.87 with the leaked adjustment (circular —
    # both sides consumed the same full-sample ratings), r=0.43 with a
    # leak-free expanding one, and r=0.67 using the TEAMMATE channel alone.
    # The teammate channel is car-exact by construction, so it needs no
    # adjustment at all and is the only defensible configuration.
    USE_FIELD_CHANNEL = False
    comparisons = (pd.concat([tm_cmp, fld_cmp], ignore_index=True)
                   if USE_FIELD_CHANNEL else tm_cmp)
    print(f"Comparisons: {len(tm_cmp)} teammate"
          + (f" + {len(fld_cmp)} field" if USE_FIELD_CHANNEL else " (field channel disabled)")
          + f" over {comparisons['event_idx'].nunique()} events")

    snaps, _ = compute_axis_elo(comparisons, offseason_reversion=0.90)
    snaps = snaps.rename(columns={"entity": "driver", "elo_pre": "speed_elo_pre",
                                  "n_pre": "speed_elo_n_pre", "rd_pre": "speed_elo_rd_pre"})
    snaps.to_csv(PROCESSED_DIR / "speed_elo.csv", index=False)

    # ---- Validation: converged SPEED-Elo vs static decomposition ----
    # final rating per driver = last event's post-update ≈ take max-event snapshot
    final = (snaps.sort_values("event_idx").groupby("driver").tail(1)
             .set_index("driver")["speed_elo_pre"])
    final_rd = (snaps.sort_values("event_idx").groupby("driver").tail(1)
                .set_index("driver")["speed_elo_rd_pre"])
    nseen = snaps.groupby("driver")["speed_elo_n_pre"].max()
    static = pd.read_csv(PROCESSED_DIR / "driver_skill_ratings.csv").set_index("driver")
    common = [d for d in final.index if d in static.index and nseen.get(d, 0) >= MIN_EVENTS]
    r = np.corrcoef(final[common].values, static.loc[common, "skill_rating"].values)[0, 1]

    print(f"\nSPEED-Elo vs static decomposition skill: r = {r:.3f}  (n={len(common)} drivers >=20 ev)")

    # ---- Uncertainty: event-block bootstrap of the published ordering ----
    # The point Elo above implies a precision it does not have: one car-exact
    # comparison per weekend at K=24 leaves adjacent drivers indistinguishable.
    print(f"\nEvent-block bootstrap ({N_BOOT} replicates, season-stratified)...")
    boot, draws = bootstrap_axis_elo(comparisons, n_boot=N_BOOT, seed=17,
                                     return_draws=True, offseason_reversion=0.90)
    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    order = [d for d in final[common].sort_values(ascending=False).index][:12]

    # rank stability: where does each driver land across replicates?
    rk = draws[common].rank(axis=1, ascending=False)
    rk_lo, rk_hi = rk.quantile(0.025), rk.quantile(0.975)

    print("\nTop 12 by final SPEED-Elo, with 95% event-block bootstrap CI:")
    print(f"  {'#':>2} {'drv':4s} {'name':22s} {'elo':>7s} {'95% CI':>17s} "
          f"{'bootSD':>7s} {'RD':>6s} {'95% rank':>9s} {'n':>4s}")
    for i, d in enumerate(order, start=1):
        b = boot.loc[d]
        rng_txt = f"{rk_lo[d]:.0f}-{rk_hi[d]:.0f}"
        print(f"  {i:>2} {d:4s} {str(name.get(d,''))[:22]:22s} {final[d]:7.1f} "
              f"[{b['lo']:7.1f},{b['hi']:7.1f}] {b['boot_sd']:7.1f} "
              f"{final_rd.get(d, np.nan):6.1f} {rng_txt:>9s} {int(nseen.get(d,0)):4d}")

    sep = separability(boot, order, draws=draws)
    n_sep = int(sep["separable"].sum())
    print(f"\nAdjacent-pair separability at 95% (paired bootstrap on the "
          f"difference): {n_sep}/{len(sep)} pairs separable")
    print(f"  {'pair':13s} {'gap':>6s} {'95% CI on gap':>18s} {'p':>6s}  verdict")
    for _, row in sep.iterrows():
        flag = "SEPARABLE" if row["separable"] else "NOT separable"
        print(f"  {row['higher']:4s} > {row['lower']:4s}   {row['gap']:6.1f} "
              f"[{row['diff_lo']:7.1f},{row['diff_hi']:7.1f}] {row['p']:6.3f}  {flag}")

    # ---- Cross-check the two uncertainty measures against each other ----
    # The information part of the RD is scale-validated by the bootstrap: with
    # the process-noise floor switched off, the median RD lands on the median
    # bootstrap SD. Their per-driver ORDERING differs by construction and this
    # is not a bug: Glicko RD shrinks as 1/sqrt(n), whereas fixed-K Elo is a
    # random walk whose sampling variance reaches a stationary level set by K
    # and does NOT keep shrinking with n. So the bootstrap is the honest
    # interval for the published number, while the RD is the right measure of
    # how much evidence stands behind it (large for rookies and returnees,
    # where the bootstrap SD is small only because the rating is still pinned
    # near the 1500 prior).
    snaps_nd, _ = compute_axis_elo(comparisons, offseason_reversion=0.90,
                                   rd_drift_event=0.0, rd_drift_offseason=0.0)
    rd_nd = (snaps_nd.sort_values("event_idx").groupby("entity").tail(1)
             .set_index("entity")["rd_pre"])
    sd_med = float(boot.loc[common, "boot_sd"].median())
    print(f"\nCross-check of the two uncertainty measures (n={len(common)} drivers):")
    print(f"  median bootstrap SD          {sd_med:6.1f}")
    print(f"  median RD, no process noise  {float(rd_nd[common].median()):6.1f}   "
          f"<- scale validation of the Fisher-information term")
    print(f"  median RD, as published      {float(final_rd[common].median()):6.1f}   "
          f"<- adds skill-drift process noise")

    boot.rename_axis("driver").to_csv(PROCESSED_DIR / "speed_elo_intervals.csv")
    print(f"\nSaved: speed_elo.csv ({len(snaps)} driver-events), speed_elo_intervals.csv")


if __name__ == "__main__":
    main()
