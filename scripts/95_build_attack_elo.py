"""
Script 95 — ATTACK Elo: adaptive overtaking-skill rating (first cut).

Per-event skill metric = attack_quality (converted-pass pace advantage in
seconds — the on-track-moves signal, green-flag only, from the racecraft
extractor), never finishing position. Two channels:
  - TEAMMATE (K=24, car-exact): s_a = a out-attacked teammate (higher
    attack_quality), margin from the gap.
  - FIELD (K=4): rank the event's drivers by attack_quality.

NOTE (refinement, script 91/95-v2): attack_quality + positions-gained-vs-grid
-bucket should be blended and car-residualized so a P18->P10 charge scores more
than a pole-to-win cruise. This first cut uses attack_quality alone.

Saves data/processed/attack_elo.csv.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index
from src.ratings.axis_elo import compute_axis_elo, teammate_comparisons, field_comparisons

TAU = 3.0
K_TEAMMATE, K_FIELD = 24.0, 4.0


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w)
    w = w.dropna(subset=["attack_quality"]).copy()

    tm_rows = []
    for (s, r, ev, team), g in w.groupby(["season", "round", "event_name", "team"]):
        g = g.sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        d = a["attack_quality"] - b["attack_quality"]
        tm_rows.append({
            "event_idx": int(a["event_idx"]), "season": s, "round": r, "event_name": ev,
            "driver_a": a["driver"], "driver_b": b["driver"],
            "s_a": 1.0 if d > 0 else (0.5 if d == 0 else 0.0), "margin_q": d,
        })
    tm_cmp = teammate_comparisons(pd.DataFrame(tm_rows), s_col="s_a", margin_col="margin_q",
                                  tau=TAU, k=K_TEAMMATE)

    et = w[["event_idx", "season", "round", "event_name", "driver", "attack_quality"]
           ].rename(columns={"driver": "entity"})
    fld_cmp = field_comparisons(et, metric_col="attack_quality", lower_is_better=False,
                                tau=TAU, k=K_FIELD)

    comparisons = pd.concat([tm_cmp, fld_cmp], ignore_index=True)
    print(f"Comparisons: {len(tm_cmp)} teammate + {len(fld_cmp)} field "
          f"over {comparisons['event_idx'].nunique()} events")
    snaps, _ = compute_axis_elo(comparisons, offseason_reversion=0.90)
    snaps = snaps.rename(columns={"entity": "driver",
                                  "elo_pre": "attack_elo_pre", "n_pre": "attack_elo_n_pre",
                                  "rd_pre": "attack_elo_rd_pre"})
    snaps.to_csv(PROCESSED_DIR / "attack_elo.csv", index=False)

    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    nseen = snaps.groupby("driver")["attack_elo_n_pre"].max()
    final = snaps.sort_values("event_idx").groupby("driver").tail(1).set_index("driver")["attack_elo_pre"]
    common = [d for d in final.index if nseen.get(d, 0) >= 20]
    print("\nTop 10 by final ATTACK-Elo (known overtakers should surface):")
    for d, v in final[common].sort_values(ascending=False).head(10).items():
        print(f"  {d:4s} {str(name.get(d,''))[:20]:20s} {v:7.1f}")
    print(f"\nSaved: attack_elo.csv ({len(snaps)} driver-events)")


if __name__ == "__main__":
    main()
