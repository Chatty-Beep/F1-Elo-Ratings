"""
Script 76 — Strict walk-forward OOS validation of the driver-car decomposition.

The anti-overfit test for script 75's driver-skill ratings. Teammate H2H is
CAR-FREE (both drivers share the machine), so a driver's skill estimated
from PAST seasons only should predict their teammate qualifying H2H in a
HELD-OUT FUTURE season — with no car cold-start problem and no leakage.

For each holdout season S (needs ≥2 training seasons):
  1. Fit the decomposition (script 75's model) on seasons < S only.
  2. Fit a 1-parameter antisymmetric logistic (skill_diff → teammate
     outcome, no intercept ⇒ p(a>b)+p(b>a)=1) on training-season pairs.
  3. Predict season-S teammate H2H from skill diffs; score log-loss/acc on
     pairs where BOTH drivers have a training-season skill (report coverage).
  4. Head-to-head vs the production `avg_quali` model on the SAME pairs.

If the decomposition matches the dedicated pairwise model OOS, the ratings
generalise (real signal). If worse, that's an honest negative — the
decomposition is interpretable but not the best predictor. Either way we
learn the truth, not an in-sample story.

Parallelised across seasons. Saves data/processed/decomp_oos_validation.csv.
"""
import importlib.util
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score
from joblib import Parallel, delayed

from src.config import PROCESSED_DIR

# import script 75's model (Design, load_quali_gaps)
_spec = importlib.util.spec_from_file_location(
    "decomp75", Path(__file__).resolve().parent / "75_driver_car_decomposition.py")
d75 = importlib.util.module_from_spec(_spec)
sys.modules["decomp75"] = d75
_spec.loader.exec_module(d75)

EPS = 1e-9


def teammate_pairs(df):
    """One row per (event, team) with exactly 2 drivers: (d1<d2, y=d1 faster)."""
    rows = []
    for (ev, team), g in df.groupby(["event", "team_season"]):
        if len(g) != 2:
            continue
        g = g.sort_values("driver")
        a, b = g.iloc[0], g.iloc[1]
        rows.append({"season": a["season"], "event": ev,
                     "d1": a["driver"], "d2": b["driver"],
                     "y": int(a["gap"] < b["gap"])})   # 1 if d1 out-qualified d2
    return pd.DataFrame(rows)


def eval_season(S, df, design, pairs):
    train = df[df["season"] < S]
    if train["season"].nunique() < 2:
        return None
    drv, _ = design.fit(train)                      # driver_global (lower=faster)
    seen = set(train["driver"].unique())

    # Fit antisymmetric logistic on TRAIN pairs: x = drv[d1]-drv[d2] -> y
    tp = pairs[pairs["season"] < S].copy()
    tp = tp[tp["d1"].isin(seen) & tp["d2"].isin(seen)]
    tp["x"] = drv.reindex(tp["d1"]).values - drv.reindex(tp["d2"]).values
    if len(tp) < 50 or tp["y"].nunique() < 2:
        return None
    lr = LogisticRegression(fit_intercept=False, C=1e6)   # ~unpenalised single slope
    lr.fit(tp[["x"]].values, tp["y"].values)

    # Predict held-out season S pairs (both drivers seen in training)
    sp = pairs[pairs["season"] == S].copy()
    sp = sp[sp["d1"].isin(seen) & sp["d2"].isin(seen)]
    n_total = (pairs["season"] == S).sum()
    if len(sp) < 10:
        return None
    sp["x"] = drv.reindex(sp["d1"]).values - drv.reindex(sp["d2"]).values
    p = lr.predict_proba(sp[["x"]].values)[:, 1]
    p = np.clip(p, EPS, 1 - EPS)
    sp["p_decomp"] = p
    y = sp["y"].values
    decomp = dict(season=int(S), n_pairs=len(sp), coverage=len(sp) / max(n_total, 1),
                  decomp_ll=float(log_loss(y, p, labels=[0, 1])),
                  decomp_acc=float(accuracy_score(y, (p >= 0.5).astype(int))))

    # Production avg_quali on the SAME (season, event, d1, d2) pairs
    avg = pd.read_csv(PROCESSED_DIR / "avg_quali_best_preds.csv")
    avg = avg[(avg["season"] == S) & (avg["driver_a"] < avg["driver_b"])]
    avg["event"] = avg["season"].astype(str) + "_R" + avg["round"].astype(str)
    key = avg.set_index(["event", "driver_a", "driver_b"])["pred_prob"]
    sp = sp.assign(pa=[key.get((e, a, b), np.nan)
                       for e, a, b in zip(sp["event"], sp["d1"], sp["d2"])])
    m = sp.dropna(subset=["pa"])
    if len(m) >= 10:
        pa = np.clip(m["pa"].values, EPS, 1 - EPS)
        ya = m["y"].values
        decomp["avg_ll"] = float(log_loss(ya, pa, labels=[0, 1]))
        decomp["avg_acc"] = float(accuracy_score(ya, (pa >= 0.5).astype(int)))
        decomp["n_matched"] = len(m)
        # decomp scored on the SAME matched pairs ⇒ apples-to-apples pooled cmp
        pdm = np.clip(m["p_decomp"].values, EPS, 1 - EPS)
        decomp["decomp_ll_matched"] = float(log_loss(ya, pdm, labels=[0, 1]))
    return decomp


def main():
    df = d75.load_quali_gaps()
    design = d75.Design(df)
    pairs = teammate_pairs(df)
    print(f"{len(pairs)} teammate-pairs across {pairs['season'].nunique()} seasons | "
          f"N_JOBS={d75.N_JOBS}")

    seasons = [s for s in d75.SEASONS if s >= 2020]
    # threads (not processes): the model lives in a dynamically-imported module
    # that spawned worker processes can't re-import; sklearn releases the GIL
    # during the BLAS-heavy ridge solve, so threads still use multiple cores.
    res = Parallel(n_jobs=min(d75.N_JOBS, len(seasons)), prefer="threads")(
        delayed(eval_season)(S, df, design, pairs) for S in seasons)
    res = [r for r in res if r]
    out = pd.DataFrame(res)

    print("\n" + "=" * 78)
    print("STRICT WALK-FORWARD OOS — teammate quali H2H (train on past seasons only)")
    print("=" * 78)
    print(f"{'season':>6} {'n':>4} {'cov':>5}  {'decomp_ll':>9} {'avg_ll':>7}  "
          f"{'decomp_acc':>10} {'avg_acc':>7}")
    for r in res:
        print(f"{r['season']:>6} {r['n_pairs']:>4} {r['coverage']*100:>4.0f}%  "
              f"{r['decomp_ll']:>9.4f} {r.get('avg_ll', float('nan')):>7.4f}  "
              f"{r['decomp_acc']:>10.3f} {r.get('avg_acc', float('nan')):>7.3f}")

    # Pooled — fair head-to-head on the SAME matched pairs (decomp_ll_matched)
    if "avg_ll" in out.columns:
        mask = out["avg_ll"].notna() & out["decomp_ll_matched"].notna()
        if mask.any():
            wm = out.loc[mask, "n_matched"]
            print("\nPooled on matched pairs (apples-to-apples, event-weighted):")
            print(f"  decomp  mean ll={np.average(out.loc[mask,'decomp_ll_matched'], weights=wm):.4f}")
            print(f"  avg_q   mean ll={np.average(out.loc[mask,'avg_ll'], weights=wm):.4f}")
        print("\nInterpretation: if decomp_ll ≈ avg_ll, the car-adjusted driver")
        print("skill GENERALISES as well as the dedicated pairwise model (real,")
        print("not overfit). If decomp_ll >> avg_ll, it's interpretable but weaker.")

    out.to_csv(PROCESSED_DIR / "decomp_oos_validation.csv", index=False)
    print(f"\nSaved: decomp_oos_validation.csv")


if __name__ == "__main__":
    main()
