"""
Script 97 — TIRE-management Elo: adaptive tyre-deg skill rating (first cut).

Per-event skill metric = deg_slope_event (sec/lap pace loss over a stint;
LOWER = gentler on tyres = better), never the finishing position. Two channels:
  - TEAMMATE (K=24, car-exact): s_a = a managed tyres better than teammate
    (deg_vs_teammate_event < 0), margin from its magnitude. Same car ⇒ the
    deg gap is pure driver tyre skill.
  - FIELD (K=4): rank the event's drivers by deg_slope_event (lower better).

Saves data/processed/tire_elo.csv.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index
from src.ratings.axis_elo import (compute_axis_elo, teammate_comparisons,
                                   field_comparisons, bootstrap_axis_elo, separability)

TAU = 0.012        # sec/lap
K_TEAMMATE, K_FIELD = 24.0, 4.0
N_BOOT = 200       # event-block bootstrap replicates (field channel => slower)


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w)
    w = w.dropna(subset=["deg_slope_event"]).copy()

    tm_rows = []
    for (s, r, ev, team), g in w.dropna(subset=["deg_vs_teammate_event"]).groupby(
            ["season", "round", "event_name", "team"]):
        g = g.sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        dv = float(a["deg_vs_teammate_event"])      # a_slope - b_slope; <0 ⇒ a gentler
        tm_rows.append({
            "event_idx": int(a["event_idx"]), "season": s, "round": r, "event_name": ev,
            "driver_a": a["driver"], "driver_b": b["driver"],
            "s_a": 1.0 if dv < 0 else (0.5 if dv == 0 else 0.0), "margin_q": dv,
        })
    tm_cmp = teammate_comparisons(pd.DataFrame(tm_rows), s_col="s_a", margin_col="margin_q",
                                  tau=TAU, k=K_TEAMMATE)

    et = w[["event_idx", "season", "round", "event_name", "driver", "deg_slope_event"]
           ].rename(columns={"driver": "entity"})
    fld_cmp = field_comparisons(et, metric_col="deg_slope_event", lower_is_better=True,
                                tau=TAU, k=K_FIELD)

    comparisons = pd.concat([tm_cmp, fld_cmp], ignore_index=True)
    print(f"Comparisons: {len(tm_cmp)} teammate + {len(fld_cmp)} field "
          f"over {comparisons['event_idx'].nunique()} events")
    snaps, _ = compute_axis_elo(comparisons, offseason_reversion=0.90)
    snaps = snaps.rename(columns={"entity": "driver", "elo_pre": "tire_elo_pre",
                                  "n_pre": "tire_elo_n_pre", "rd_pre": "tire_elo_rd_pre"})
    snaps.to_csv(PROCESSED_DIR / "tire_elo.csv", index=False)

    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    nseen = snaps.groupby("driver")["tire_elo_n_pre"].max()
    last = snaps.sort_values("event_idx").groupby("driver").tail(1).set_index("driver")
    final, final_rd = last["tire_elo_pre"], last["tire_elo_rd_pre"]
    common = [d for d in final.index if nseen.get(d, 0) >= 20]

    print(f"\nEvent-block bootstrap ({N_BOOT} replicates, season-stratified)...")
    boot, draws = bootstrap_axis_elo(comparisons, n_boot=N_BOOT, seed=17,
                                     return_draws=True, offseason_reversion=0.90)
    order = list(final[common].sort_values(ascending=False).index)[:10]

    print("\nTop 10 by final TIRE-Elo, with 95% event-block bootstrap CI:")
    print(f"  {'#':>2} {'drv':4s} {'name':22s} {'elo':>7s} {'95% CI':>17s} "
          f"{'RD':>6s} {'n':>5s}")
    for i, d in enumerate(order, start=1):
        b = boot.loc[d]
        print(f"  {i:>2} {d:4s} {str(name.get(d,''))[:22]:22s} {final[d]:7.1f} "
              f"[{b['lo']:7.1f},{b['hi']:7.1f}] {final_rd.get(d, np.nan):6.1f} "
              f"{int(nseen.get(d,0)):5d}")

    sep = separability(boot, order, draws=draws)
    print(f"\nAdjacent-pair separability at 95% (paired bootstrap on the "
          f"difference): {int(sep['separable'].sum())}/{len(sep)} pairs separable")
    for _, row in sep.iterrows():
        print(f"  {row['higher']:4s} > {row['lower']:4s}   gap {row['gap']:6.1f} "
              f"[{row['diff_lo']:7.1f},{row['diff_hi']:7.1f}] p={row['p']:.3f}  "
              f"{'SEPARABLE' if row['separable'] else 'NOT separable'}")

    boot.rename_axis("driver").to_csv(PROCESSED_DIR / "tire_elo_intervals.csv")
    print(f"\nSaved: tire_elo.csv ({len(snaps)} driver-events), tire_elo_intervals.csv")


if __name__ == "__main__":
    main()
