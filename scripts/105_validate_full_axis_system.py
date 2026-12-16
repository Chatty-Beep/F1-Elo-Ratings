"""
Script 105 — Significance gate for the FULL axis system (telemetry + duel racecraft).

Supersedes script 101, which gated the first-cut axes (raw defending volume,
raw overtake volume) and returned a directional-but-insignificant lift. Since
then two things changed materially:
  - DEFENSE/ATTACK are now coupled duel Elos from per-lap data, with the car
    inside the expectation (script 103) — the opportunity bias is gone.
  - A TELEMETRY skill axis exists (script 104) built from ~10Hz car data;
    its technique-only component predicts teammate quali H2H at 64% OOS.

Tests both targets, walk-forward (fit on <=2024, score on 2025-26 holdout):
  A) finishing-position teammate H2H — where racecraft should matter
  B) qualifying teammate H2H         — where speed/telemetry should matter
against the production pace model as baseline, with an event-block bootstrap
on the log-loss delta.

Saves data/processed/full_axis_validation.csv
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
def ll(y, p): return log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])


def attach_axes(pairs):
    """Attach (a-b) pre-event deltas for every axis."""
    single = {"speed": "speed_elo.csv", "tire": "tire_elo.csv",
              "telemetry": "telemetry_elo.csv"}
    for ax, f in single.items():
        p = PROCESSED_DIR / f
        if not p.exists():
            continue
        e = pd.read_csv(p)[["season", "round", "driver", f"{ax}_elo_pre"]]
        for side in ("a", "b"):
            pairs = pairs.merge(e.rename(columns={"driver": f"driver_{side}",
                                                  f"{ax}_elo_pre": f"{ax}_{side}"}),
                                on=["season", "round", f"driver_{side}"], how="left")
        pairs[f"{ax}_delta"] = pairs[f"{ax}_a"] - pairs[f"{ax}_b"]
    d = pd.read_csv(PROCESSED_DIR / "racecraft_duel_elo.csv")[
        ["season", "round", "driver", "defense_elo_pre", "attack_elo_pre"]]
    for side in ("a", "b"):
        pairs = pairs.merge(d.rename(columns={"driver": f"driver_{side}",
                                              "defense_elo_pre": f"def_{side}",
                                              "attack_elo_pre": f"atk_{side}"}),
                            on=["season", "round", f"driver_{side}"], how="left")
    pairs["defense_delta"] = pairs["def_a"] - pairs["def_b"]
    pairs["attack_delta"] = pairs["atk_a"] - pairs["atk_b"]
    return pairs


def gate(pairs, axis_cols, label):
    pairs = pairs.dropna(subset=["pred_prob", "y"] + axis_cols).copy()
    pairs["base_logit"] = np.log(np.clip(pairs.pred_prob, EPS, 1 - EPS) /
                                 np.clip(1 - pairs.pred_prob, EPS, 1 - EPS))
    tr, te = pairs[pairs.season <= 2024], pairs[pairs.season > 2024]
    if len(te) < 50:
        print(f"  {label}: too few test rows ({len(te)})"); return None
    y = te["y"].values
    lr0 = LogisticRegression(C=1e6).fit(tr[["base_logit"]], tr.y)
    lr1 = LogisticRegression(C=1.0, max_iter=2000).fit(tr[["base_logit"] + axis_cols], tr.y)
    p0 = lr0.predict_proba(te[["base_logit"]])[:, 1]
    p1 = lr1.predict_proba(te[["base_logit"] + axis_cols])[:, 1]
    d_ll = ll(y, p1) - ll(y, p0)

    te2 = te.reset_index(drop=True)
    ev = {k: g.index.values for k, g in te2.groupby(["season", "round"])}
    keys = list(ev.keys()); rng = np.random.default_rng(0)
    boots = []
    for _ in range(3000):
        idx = np.concatenate([ev[keys[k]] for k in rng.choice(len(keys), len(keys), replace=True)])
        s = te2.iloc[idx]
        boots.append(ll(s.y.values, lr1.predict_proba(s[["base_logit"] + axis_cols])[:, 1])
                     - ll(s.y.values, lr0.predict_proba(s[["base_logit"]])[:, 1]))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    sig = hi < 0
    print(f"\n  {label}  (n_train={len(tr)}, n_test={len(te)})")
    print(f"    baseline ll={ll(y,p0):.4f} acc={accuracy_score(y,(p0>=.5).astype(int)):.3f}")
    print(f"    +axes    ll={ll(y,p1):.4f} acc={accuracy_score(y,(p1>=.5).astype(int)):.3f}")
    print(f"    Δll={d_ll:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(help)={np.mean(boots<0):.3f}"
          f"   {'*** SIGNIFICANT ***' if sig else '(not significant at 95%)'}")
    return {"target": label, "n_test": len(te), "base_ll": ll(y, p0), "axis_ll": ll(y, p1),
            "delta_ll": d_ll, "ci_lo": lo, "ci_hi": hi, "p_help": float(np.mean(boots < 0)),
            "significant": bool(sig)}


def main():
    grid = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")
    grid = grid[grid.finish_position.notna()]
    rows = []
    for (s, r, ev, t), g in grid.groupby(["season", "round", "event_name", "team"]):
        g = g.sort_values("driver")
        if len(g) != 2 or g.iloc[0].finish_position == g.iloc[1].finish_position:
            continue
        a, b = g.iloc[0], g.iloc[1]
        rows.append({"season": s, "round": r, "event_name": ev, "driver_a": a.driver,
                     "driver_b": b.driver,
                     "y": int(a.finish_position < b.finish_position)})
    fin = pd.DataFrame(rows)
    avg_r = pd.read_csv(PROCESSED_DIR / "avg_race_best_preds.csv")
    avg_r = avg_r[avg_r.driver_a < avg_r.driver_b][
        ["season", "round", "event_name", "driver_a", "driver_b", "pred_prob"]]
    fin = fin.merge(avg_r, on=["season", "round", "event_name", "driver_a", "driver_b"], how="left")

    avg_q = pd.read_csv(PROCESSED_DIR / "avg_quali_best_preds.csv")
    qua = avg_q[avg_q.driver_a < avg_q.driver_b][
        ["season", "round", "event_name", "driver_a", "driver_b", "y", "pred_prob"]].copy()

    print("=" * 70)
    print("SIGNIFICANCE GATE — full axis system (telemetry + duel racecraft)")
    print("walk-forward: fit <=2024, test 2025-26")
    print("=" * 70)
    out = []
    for tgt, pairs in [("FINISHING-position H2H", fin), ("QUALIFYING H2H", qua)]:
        p = attach_axes(pairs.copy())
        cols = [c for c in ["speed_delta", "telemetry_delta", "defense_delta",
                            "attack_delta", "tire_delta"] if c in p.columns]
        r = gate(p, cols, tgt)
        if r: out.append(r)
    if out:
        pd.DataFrame(out).to_csv(PROCESSED_DIR / "full_axis_validation.csv", index=False)
        print("\nSaved: full_axis_validation.csv")


if __name__ == "__main__":
    main()
