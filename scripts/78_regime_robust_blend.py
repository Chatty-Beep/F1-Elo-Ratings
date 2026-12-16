"""
Script 78 — Regime-robust blend: does the decomposition's stable driver
skill HELP the pairwise model in regulation-reset years?

Script 76 found the feature-rich `avg_quali` model loses to the parsimonious
decomposition skill in the reset years (2025/2026) because the reset disrupts
the form features. Natural question: blend them — directional stable skill +
the feature-rich prob — and does the blend beat both *out of sample*?

Anti-overfit protocol (identical to the regime-shrinkage, script 74):
  - For each event, p_blend = w * p_decomp + (1-w) * p_avg.
  - p_decomp is STRICT walk-forward (driver skill fit on seasons < S only,
    logistic skill_diff→outcome fit on the same past pairs).
  - TUNE w on the 2022 boundary (the in-sample regulation reset) only.
  - FREEZE w, apply to 2026 (true holdout). Bootstrap the 2026 delta.
  - Compare: avg (baseline) | decomp | regime-shrink (script 74) | blend.

Symmetric in p ⇒ preserves p(a>b)+p(b>a)=1. Saves
data/processed/regime_robust_blend_summary.csv.
"""
import importlib.util
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.config import PROCESSED_DIR

_spec = importlib.util.spec_from_file_location(
    "decomp75", Path(__file__).resolve().parent / "75_driver_car_decomposition.py")
d75 = importlib.util.module_from_spec(_spec)
sys.modules["decomp75"] = d75
_spec.loader.exec_module(d75)
_spec76 = importlib.util.spec_from_file_location(
    "decomp76", Path(__file__).resolve().parent / "76_decomp_oos_validation.py")
d76 = importlib.util.module_from_spec(_spec76)
sys.modules["decomp76"] = d76
_spec76.loader.exec_module(d76)

EPS = 1e-9
def ll(y, p): return log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])


def pair_predictions(S, df, design, pairs, avg):
    """Per teammate pair in season S: actual y, p_avg, p_decomp (walk-forward)."""
    train = df[df["season"] < S]
    drv, _ = design.fit(train)
    seen = set(train["driver"].unique())
    tp = pairs[pairs["season"] < S].copy()
    tp = tp[tp["d1"].isin(seen) & tp["d2"].isin(seen)]
    tp["x"] = drv.reindex(tp["d1"]).values - drv.reindex(tp["d2"]).values
    lr = LogisticRegression(fit_intercept=False, C=1e6).fit(tp[["x"]].values, tp["y"].values)

    sp = pairs[pairs["season"] == S].copy()
    sp = sp[sp["d1"].isin(seen) & sp["d2"].isin(seen)].copy()
    sp["x"] = drv.reindex(sp["d1"]).values - drv.reindex(sp["d2"]).values
    sp["p_decomp"] = lr.predict_proba(sp[["x"]].values)[:, 1]
    a = avg[(avg["season"] == S) & (avg["driver_a"] < avg["driver_b"])].copy()
    a["event"] = a["season"].astype(str) + "_R" + a["round"].astype(str)
    key = a.set_index(["event", "driver_a", "driver_b"])["pred_prob"]
    sp["p_avg"] = [key.get((e, x, z), np.nan) for e, x, z in zip(sp["event"], sp["d1"], sp["d2"])]
    return sp.dropna(subset=["p_avg", "p_decomp"])[["event", "y", "p_avg", "p_decomp"]]


def main():
    df = d75.load_quali_gaps()
    design = d75.Design(df)
    pairs = d76.teammate_pairs(df)
    avg = pd.read_csv(PROCESSED_DIR / "avg_quali_best_preds.csv")

    tune = pair_predictions(2022, df, design, pairs, avg)   # in-sample reset boundary
    test = pair_predictions(2026, df, design, pairs, avg)   # true holdout reset
    print(f"2022 tune pairs={len(tune)} | 2026 test pairs={len(test)}")

    # Tune blend weight w on 2022 only
    ws = np.linspace(0, 1, 51)
    tune_ll = [ll(tune["y"].values, w*tune["p_decomp"] + (1-w)*tune["p_avg"]) for w in ws]
    w_star = float(ws[int(np.argmin(tune_ll))])
    print(f"Tuned blend weight on 2022: w*={w_star:.2f} "
          f"(decomp weight; 2022 ll {tune_ll[0]:.4f}→{min(tune_ll):.4f})")

    # Frozen apply to 2026 — compare all
    y = test["y"].values
    p_avg, p_dec = test["p_avg"].values, test["p_decomp"].values
    p_blend = w_star*p_dec + (1-w_star)*p_avg
    print("\n" + "=" * 56)
    print("2026 OOS (true holdout reset year) — quali teammate H2H")
    print("=" * 56)
    print(f"  avg (baseline)        ll={ll(y, p_avg):.4f}")
    print(f"  decomp (stable skill) ll={ll(y, p_dec):.4f}")
    print(f"  BLEND (w*={w_star:.2f}, frozen)   ll={ll(y, p_blend):.4f}")

    # Bootstrap 2026 blend-vs-avg delta (event-block)
    te = test.reset_index(drop=True)
    ev_idx = {e: g.index.values for e, g in te.groupby("event")}
    evs = list(ev_idx.keys())
    rng = np.random.default_rng(0)
    deltas = []
    for _ in range(2000):
        pick = rng.choice(len(evs), len(evs), replace=True)
        idx = np.concatenate([ev_idx[evs[k]] for k in pick])
        s = te.iloc[idx]
        pb = w_star*s["p_decomp"] + (1-w_star)*s["p_avg"]
        deltas.append(ll(s["y"].values, pb) - ll(s["y"].values, s["p_avg"].values))
    deltas = np.array(deltas)
    pt = ll(y, p_blend) - ll(y, p_avg)
    print(f"\n  blend−avg Δll = {pt:+.4f}  "
          f"event-block 95% CI [{np.percentile(deltas,2.5):+.4f}, {np.percentile(deltas,97.5):+.4f}]  "
          f"P(Δ<0)={np.mean(deltas<0):.3f}")

    verdict = ("BLEND HELPS (robustly)" if np.percentile(deltas, 97.5) < 0
               else "blend helps (point est, CI crosses 0)" if pt < 0
               else "no improvement")
    print(f"\n  VERDICT: {verdict}")
    pd.DataFrame([{
        "w_star": w_star, "n_2026": len(test),
        "avg_ll": ll(y, p_avg), "decomp_ll": ll(y, p_dec), "blend_ll": ll(y, p_blend),
        "blend_minus_avg": pt, "ci_lo": np.percentile(deltas, 2.5),
        "ci_hi": np.percentile(deltas, 97.5), "p_neg": float(np.mean(deltas < 0)),
        "verdict": verdict,
    }]).to_csv(PROCESSED_DIR / "regime_robust_blend_summary.csv", index=False)
    print("\nSaved: regime_robust_blend_summary.csv")


if __name__ == "__main__":
    main()
