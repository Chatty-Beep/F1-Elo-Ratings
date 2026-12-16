"""
Script 104 — TELEMETRY skill Elo: driver technique from ~10Hz car data.

The first axis in this project built from actual car telemetry rather than lap
or sector TIMES. It rates HOW a driver drives — corner speed carried, throttle
commitment, braking economy, and lap-to-lap repeatability — with the car
controlled by teammate comparison.

Pipeline:
  1. Per event, z-score every telemetry metric ACROSS DRIVERS. This is
     essential: apex speed at Monaco and Monza are not comparable, but
     "how far above the field's apex speed you were, at this track" is.
  2. Fit the composite direction WALK-FORWARD (train seasons only) by
     regressing the teammate telemetry-delta on the teammate quali pace delta,
     so the weights are learned, not asserted. Validated OOS on held-out
     seasons before use.
  3. Feed the composite into the Elo engine: a car-exact TEAMMATE channel
     (who drove better, same machinery) plus a car-adjusted FIELD channel.

Empirically the dominant components are apex speed (r=-0.25 vs pace),
full-throttle share, and the lap-to-lap CONSISTENCY terms (a driver who hits
the same apex speed every lap is faster) — all physically coherent.

Saves data/processed/telemetry_elo.csv + telemetry_composite.csv
"""
import glob
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import PROCESSED_DIR, RAW_DIR
from src.ratings.elo import add_event_index
from src.ratings.axis_elo import compute_axis_elo, teammate_comparisons, field_comparisons

# physically-motivated metrics that showed real teammate-delta signal vs pace
METRICS = [
    "apex_speed_mean_mean", "min_speed_mean", "speed_mean_mean",
    "full_throttle_pct_mean", "partial_throttle_pct_mean",
    "brake_pct_mean", "n_brake_zones_mean", "trail_brake_pct_mean",
    "throttle_aggression_mean",
    "apex_speed_mean_lapstd", "full_throttle_pct_lapstd", "speed_mean_lapstd",
]
TRAIN_MAX_SEASON = 2024      # fit composite weights on <=2024, apply forward
K_TEAMMATE, K_FIELD = 24.0, 4.0
TAU = 0.5                    # composite z units


def main():
    tel = pd.concat([pd.read_csv(f) for f in
                     sorted(glob.glob(str(RAW_DIR / "results" / "telemetry_skill_*.csv")))],
                    ignore_index=True)
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    df = w[["season", "round", "event_name", "driver", "team", "quali_delta_sec",
            "quali_h2h_win"]].merge(tel, on=["season", "round", "driver"], how="inner",
                                    suffixes=("", "_tel"))
    df = add_event_index(df)

    # 1. standardise each metric WITHIN event (removes the track's signature)
    zcols = []
    for m in METRICS:
        if m not in df.columns:
            continue
        g = df.groupby("event_idx")[m]
        df[f"z_{m}"] = (df[m] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
        zcols.append(f"z_{m}")
    df[zcols] = df[zcols].fillna(0.0)

    # 2. learn the composite direction from TRAIN seasons only
    pairs = []
    for (s, r, t), g in df.groupby(["season", "round", "team"]):
        if len(g) != 2:
            continue
        g = g.sort_values("driver")
        a, b = g.iloc[0], g.iloc[1]
        if pd.isna(a["quali_delta_sec"]):
            continue
        row = {"season": s, "round": r, "event_name": a["event_name"],
               "event_idx": int(a["event_idx"]), "driver_a": a["driver"],
               "driver_b": b["driver"], "qd": float(a["quali_delta_sec"]),
               "h2h": float(a["quali_h2h_win"]) if pd.notna(a["quali_h2h_win"]) else np.nan}
        for c in zcols:
            row[c] = a[c] - b[c]
        pairs.append(row)
    P = pd.DataFrame(pairs).dropna(subset=["qd"])
    tr = P[P["season"] <= TRAIN_MAX_SEASON]
    te = P[P["season"] > TRAIN_MAX_SEASON]

    ridge = Ridge(alpha=1.0).fit(tr[zcols].values, tr["qd"].values)
    # composite: higher = FASTER (negate, since lower quali_delta = faster)
    wts = -ridge.coef_
    print("Composite weights (learned on <=2024; +ve ⇒ raises telemetry skill):")
    for c, v in sorted(zip(zcols, wts), key=lambda x: -abs(x[1]))[:8]:
        print(f"   {c:34s} {v:+.4f}")

    # OOS check that the composite direction generalises
    def score(sub):
        pred = sub[zcols].values @ wts
        agree = np.mean((pred > 0) == (sub["qd"].values < 0))
        return agree, np.corrcoef(pred, -sub["qd"].values)[0, 1]
    a_tr, r_tr = score(tr)
    a_te, r_te = score(te)
    print(f"\nComposite predicts teammate quali winner: "
          f"train {a_tr*100:.1f}% (r={r_tr:+.3f}) | OOS 2025-26 {a_te*100:.1f}% (r={r_te:+.3f})")

    # 3. per-driver-event composite, then Elo
    df["telemetry_score"] = df[zcols].values @ wts
    df[["season", "round", "event_name", "driver", "telemetry_score"]].to_csv(
        PROCESSED_DIR / "telemetry_composite.csv", index=False)

    tm_rows = []
    for (s, r, t), g in df.groupby(["season", "round", "team"]):
        if len(g) != 2:
            continue
        g = g.sort_values("driver")
        a, b = g.iloc[0], g.iloc[1]
        d = float(a["telemetry_score"] - b["telemetry_score"])
        tm_rows.append({"event_idx": int(a["event_idx"]), "season": s, "round": r,
                        "event_name": a["event_name"], "driver_a": a["driver"],
                        "driver_b": b["driver"],
                        "s_a": 1.0 if d > 0 else (0.5 if d == 0 else 0.0), "margin_q": d})
    tm_cmp = teammate_comparisons(pd.DataFrame(tm_rows), s_col="s_a", margin_col="margin_q",
                                  tau=TAU, k=K_TEAMMATE)
    et = df[["event_idx", "season", "round", "event_name", "driver", "telemetry_score"]
            ].rename(columns={"driver": "entity"})
    fld_cmp = field_comparisons(et, metric_col="telemetry_score", lower_is_better=False,
                                tau=TAU, k=K_FIELD)
    comparisons = pd.concat([tm_cmp, fld_cmp], ignore_index=True)
    snaps, _ = compute_axis_elo(comparisons, offseason_reversion=0.90)
    snaps = snaps.rename(columns={"entity": "driver", "elo_pre": "telemetry_elo_pre",
                                  "n_pre": "telemetry_elo_n_pre",
                                  "rd_pre": "telemetry_elo_rd_pre"})
    snaps.to_csv(PROCESSED_DIR / "telemetry_elo.csv", index=False)

    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    n = snaps.groupby("driver")["telemetry_elo_n_pre"].max()
    fin = snaps.sort_values("event_idx").groupby("driver").tail(1).set_index("driver")["telemetry_elo_pre"]
    ok = [d for d in fin.index if n.get(d, 0) >= 100]
    print("\n" + "=" * 62)
    print("TELEMETRY-skill Elo — driving technique from car telemetry")
    print("=" * 62)
    for d, v in fin[ok].sort_values(ascending=False).head(12).items():
        print(f"  {d:4s} {str(name.get(d,''))[:22]:22s} {v:7.1f}")
    print(f"\nSaved: telemetry_elo.csv ({len(snaps)} driver-events)")


if __name__ == "__main__":
    main()
