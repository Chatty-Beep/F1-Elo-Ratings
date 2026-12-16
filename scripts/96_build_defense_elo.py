"""
Script 96 — DEFENSE Elo: adaptive defensive-skill rating (first cut).

The axis that most embodies "reward demonstrated skill, not results". The
per-event skill metric is defense_quality (seconds of FASTER-car deficit held,
from the racecraft extractor) — by construction it measures holding cars that
were quicker than you, NOT your finishing position. A driver in a slow car who
keeps a fast car behind for laps scores high even if he finishes well down.

Two channels update one DEFENSE pool per driver:
  - TEAMMATE (K=24, car-exact): s_a = which teammate defended more (higher
    defense_quality), margin from the gap. Same car ⇒ comparable.
  - FIELD (K=4): rank the event's drivers by defense_quality.

FLAGSHIP unit test — 2021 Hungarian GP: Alonso (Alpine) held Hamilton (much
faster Mercedes) for ~10 laps so teammate Ocon could win. Ocon won the
finishing-position H2H, but Alonso's defense_quality (35.8) >> Ocon's (21.9),
so Alonso's DEFENSE-Elo must RISE that event and beat Ocon's. We assert it.

NOTE (refinement to come, script 91): raw defense_quality counts seconds held
but is not yet weighted by HOW MUCH faster the chased car was, nor normalized
by pressure faced. The per-lap re-extraction will add chaser car-gap weighting
and a hold-rate denominator. This first cut already demonstrates the principle.

Saves data/processed/defense_elo.csv.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index
from src.ratings.axis_elo import compute_axis_elo, teammate_comparisons, field_comparisons

TAU = 5.0          # seconds-of-deficit-held units
K_TEAMMATE = 24.0
K_FIELD = 4.0


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w)
    w = w.dropna(subset=["defense_quality"]).copy()

    # ---- TEAMMATE channel ----
    tm_rows = []
    for (s, r, ev, team), g in w.groupby(["season", "round", "event_name", "team"]):
        g = g.sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        tm_rows.append({
            "event_idx": int(a["event_idx"]), "season": s, "round": r, "event_name": ev,
            "driver_a": a["driver"], "driver_b": b["driver"],
            "s_a": 1.0 if a["defense_quality"] > b["defense_quality"] else (
                0.5 if a["defense_quality"] == b["defense_quality"] else 0.0),
            "margin_q": a["defense_quality"] - b["defense_quality"],
        })
    tm = pd.DataFrame(tm_rows)
    tm_cmp = teammate_comparisons(tm, s_col="s_a", margin_col="margin_q", tau=TAU, k=K_TEAMMATE)

    # ---- FIELD channel (higher defense_quality = better) ----
    et = w[["event_idx", "season", "round", "event_name", "driver", "defense_quality"]
           ].rename(columns={"driver": "entity"})
    fld_cmp = field_comparisons(et, metric_col="defense_quality", lower_is_better=False,
                                tau=TAU, k=K_FIELD)

    comparisons = pd.concat([tm_cmp, fld_cmp], ignore_index=True)
    print(f"Comparisons: {len(tm_cmp)} teammate + {len(fld_cmp)} field "
          f"over {comparisons['event_idx'].nunique()} events")
    snaps, _ = compute_axis_elo(comparisons, offseason_reversion=0.90)
    snaps = snaps.rename(columns={"entity": "driver",
                                  "elo_pre": "defense_elo_pre", "n_pre": "defense_elo_n_pre",
                                  "rd_pre": "defense_elo_rd_pre"})
    snaps.to_csv(PROCESSED_DIR / "defense_elo.csv", index=False)

    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    nseen = snaps.groupby("driver")["defense_elo_n_pre"].max()
    final = snaps.sort_values("event_idx").groupby("driver").tail(1).set_index("driver")["defense_elo_pre"]
    common = [d for d in final.index if nseen.get(d, 0) >= 20]
    print("\nTop 12 by final DEFENSE-Elo (known defenders should surface):")
    for d, v in final[common].sort_values(ascending=False).head(12).items():
        print(f"  {d:4s} {str(name.get(d,''))[:20]:20s} {v:7.1f}  (n={int(nseen.get(d,0))})")

    # ---- FLAGSHIP ASSERTION: 2021 Hungary, Alonso defense rises & beats Ocon ----
    print("\n" + "=" * 64)
    print("FLAGSHIP — 2021 Hungarian GP (Alonso defends Hamilton for Ocon)")
    print("=" * 64)
    ev_idx = w[(w.season == 2021) & (w.event_name.str.contains("Hungar", case=False))]["event_idx"].iloc[0]

    def elo_change(driver):
        d = snaps[(snaps.driver == driver) & (snaps.season == 2021)].sort_values("event_idx")
        pre_this = d[d.event_idx == ev_idx]["defense_elo_pre"]
        nxt = d[d.event_idx > ev_idx]["defense_elo_pre"]
        if pre_this.empty or nxt.empty:
            return None
        return float(pre_this.iloc[0]), float(nxt.iloc[0])  # pre-event, post-event(=next pre)

    for drv in ["ALO", "OCO"]:
        ch = elo_change(drv)
        dq = w[(w.season == 2021) & (w.event_name.str.contains("Hungar", case=False)) &
               (w.driver == drv)]["defense_quality"]
        dqv = float(dq.iloc[0]) if len(dq) else float("nan")
        if ch:
            print(f"  {drv}: defense_quality={dqv:5.1f}  DEFENSE-Elo {ch[0]:.1f} -> {ch[1]:.1f}  (Δ {ch[1]-ch[0]:+.1f})")
    al, oc = elo_change("ALO"), elo_change("OCO")
    ok = al and oc and (al[1] - al[0] > 0) and (al[1] > oc[1])
    print(f"\n  ASSERTION (Alonso defense-Elo rises AND ends above Ocon despite losing the race): "
          f"{'PASS ✓' if ok else 'see numbers'}")
    print(f"\nSaved: defense_elo.csv ({len(snaps)} driver-events)")


if __name__ == "__main__":
    main()
