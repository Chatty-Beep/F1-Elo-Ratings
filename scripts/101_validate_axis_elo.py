"""
Script 101 — The don't-overfit GATE for the multi-dimensional Elo system.

Decisive question: do the axis-Elos (speed/defense/attack/tire + car) add
out-of-sample predictive value OVER the existing pace-based model? The most
meaningful target is FINISHING-position teammate H2H (who finished ahead) —
that is where racecraft skills (defending, overtaking, tyre management) should
matter beyond raw pace, if they matter at all.

Protocol (walk-forward, no leakage):
  - target y = driver_a finished ahead of driver_b (teammate pair, a<b).
  - baseline = the production race-pace H2H prob (avg_race pred_prob).
  - candidate = baseline + axis-Elo deltas (a−b, pre-event, leakage-safe).
  - fit a logistic combiner on 2018-2024, score on 2025-2026 holdout.
  - compare OOS log-loss / accuracy; event-block bootstrap on the delta.

Three prior racecraft/deg/sector attempts were NEGATIVE because pace already
encodes the signal. If this clears that null OOS, the axes earn their place;
if not, they stay as interpretable diagnostics (and we say so).

Saves data/processed/axis_elo_validation.csv.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score

from src.config import PROCESSED_DIR

EPS = 1e-9
AXES = ["speed", "defense", "attack", "tire"]
KEY = ["season", "round", "event_name", "driver"]


def ll(y, p):
    return log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])


def main():
    grid = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")
    grid = grid[grid["finish_position"].notna()].copy()

    # finishing-position teammate H2H pairs (a<b), y = a finished ahead
    rows = []
    for (s, r, ev, team), g in grid.groupby(["season", "round", "event_name", "team"]):
        g = g.sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        if a["finish_position"] == b["finish_position"]:
            continue
        rows.append({"season": s, "round": r, "event_name": ev,
                     "driver_a": a["driver"], "driver_b": b["driver"],
                     "y": int(a["finish_position"] < b["finish_position"])})
    pairs = pd.DataFrame(rows)

    # baseline race-pace H2H prob
    avg = pd.read_csv(PROCESSED_DIR / "avg_race_best_preds.csv")
    avg = avg[avg["driver_a"] < avg["driver_b"]][
        ["season", "round", "event_name", "driver_a", "driver_b", "pred_prob"]]
    pairs = pairs.merge(avg, on=["season", "round", "event_name", "driver_a", "driver_b"], how="left")

    # axis-Elo deltas (a − b), pre-event
    for ax in AXES:
        e = pd.read_csv(PROCESSED_DIR / f"{ax}_elo.csv")[
            ["season", "round", "event_name", "driver", f"{ax}_elo_pre"]]
        pa = e.rename(columns={"driver": "driver_a", f"{ax}_elo_pre": f"{ax}_a"})
        pb = e.rename(columns={"driver": "driver_b", f"{ax}_elo_pre": f"{ax}_b"})
        pairs = pairs.merge(pa, on=["season", "round", "event_name", "driver_a"], how="left")
        pairs = pairs.merge(pb, on=["season", "round", "event_name", "driver_b"], how="left")
        pairs[f"{ax}_delta"] = pairs[f"{ax}_a"] - pairs[f"{ax}_b"]

    delta_cols = [f"{ax}_delta" for ax in AXES]
    pairs = pairs.dropna(subset=["pred_prob", "y"] + delta_cols).copy()
    pairs["base_logit"] = np.log(np.clip(pairs["pred_prob"], EPS, 1 - EPS) /
                                 np.clip(1 - pairs["pred_prob"], EPS, 1 - EPS))

    tr = pairs[pairs["season"] < 2025]
    te = pairs[pairs["season"] >= 2025]
    print(f"pairs: {len(pairs)} total | train(<2025) {len(tr)} | test(2025-26) {len(te)}")
    yte = te["y"].values

    # 0) baseline pace prob as-is
    base_ll = ll(yte, te["pred_prob"].values)
    base_acc = accuracy_score(yte, (te["pred_prob"].values >= 0.5).astype(int))

    # 1) recalibrated baseline (logistic on base_logit only) — fair comparison
    lr0 = LogisticRegression(C=1e6).fit(tr[["base_logit"]].values, tr["y"].values)
    p0 = lr0.predict_proba(te[["base_logit"]].values)[:, 1]
    # 2) baseline + axis deltas
    Xtr = tr[["base_logit"] + delta_cols].values
    Xte = te[["base_logit"] + delta_cols].values
    lr1 = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, tr["y"].values)
    p1 = lr1.predict_proba(Xte)[:, 1]

    print("\n" + "=" * 64)
    print("OOS (2025-26) finishing-H2H prediction — log-loss / accuracy")
    print("=" * 64)
    print(f"  baseline pace prob          ll={base_ll:.4f}  acc={base_acc:.3f}")
    print(f"  baseline recalibrated       ll={ll(yte,p0):.4f}  acc={accuracy_score(yte,(p0>=.5).astype(int)):.3f}")
    print(f"  baseline + AXIS Elos        ll={ll(yte,p1):.4f}  acc={accuracy_score(yte,(p1>=.5).astype(int)):.3f}")
    print(f"\n  Δll (axis − recalibrated baseline): {ll(yte,p1)-ll(yte,p0):+.4f}  "
          f"(negative = axes HELP)")

    # event-block bootstrap on the improvement
    te2 = te.reset_index(drop=True)
    ev = {k: g.index.values for k, g in te2.groupby(["season", "round"])}
    keys = list(ev.keys())
    rng = np.random.default_rng(0)
    deltas = []
    for _ in range(2000):
        idx = np.concatenate([ev[keys[k]] for k in rng.choice(len(keys), len(keys), replace=True)])
        s = te2.iloc[idx]
        a = lr1.predict_proba(s[["base_logit"] + delta_cols].values)[:, 1]
        b = lr0.predict_proba(s[["base_logit"]].values)[:, 1]
        deltas.append(ll(s["y"].values, a) - ll(s["y"].values, b))
    deltas = np.array(deltas)
    print(f"  bootstrap 95% CI on Δll: [{np.percentile(deltas,2.5):+.4f}, {np.percentile(deltas,97.5):+.4f}]"
          f"  P(axes help)={np.mean(deltas<0):.3f}")

    print("\n  Axis coefficients in the combined model (sign = helps finishing):")
    for ax, c in zip(["base_logit"] + delta_cols, lr1.coef_[0]):
        print(f"    {ax:14s} {c:+.4f}")

    verdict = ("AXES HELP (CI excludes 0)" if np.percentile(deltas, 97.5) < 0
               else "no significant OOS lift (axes redundant w/ pace — honest negative)"
               if ll(yte, p1) >= ll(yte, p0) else "point-improvement, CI crosses 0")
    print(f"\n  VERDICT: {verdict}")
    pd.DataFrame([{"base_ll": base_ll, "recal_ll": ll(yte, p0), "axis_ll": ll(yte, p1),
                   "delta_ll": ll(yte, p1) - ll(yte, p0),
                   "ci_lo": np.percentile(deltas, 2.5), "ci_hi": np.percentile(deltas, 97.5),
                   "p_help": float(np.mean(deltas < 0)), "n_test": len(te), "verdict": verdict}]
                 ).to_csv(PROCESSED_DIR / "axis_elo_validation.csv", index=False)
    print("\nSaved: axis_elo_validation.csv")


if __name__ == "__main__":
    main()
