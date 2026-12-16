"""
Script 108 — Statistically rigorous validation (post-audit rewrite).

An independent five-part statistical audit found the earlier protocols
(single split + binomial in 107; team-season bootstrap in the first version of
this script) still materially overstated confidence. The binding problems:

  * NOMINAL n IS FICTION. The predictor is nearly constant within a teammate
    pairing — in the holdout, 23 of 24 pair-seasons never change their
    predicted winner all season. "n=275" therefore describes ~26 independent
    binary calls. Any test treating rows as independent is meaningless.
  * THE BINDING CLUSTER IS THE DRIVER, not the team-season. A driver's
    rateability is a shared random effect across every pairing they appear in
    (per-driver accuracy ranges 42%-83%). Dyadic SE is ~2.2x the team-season SE.
  * SEASONS DIFFER. 2025 and 2026 behave completely differently (the project's
    documented regulation-reset regime shift), so a pooled number hides that
    the current regime shows much weaker signal.
  * A BOOTSTRAP p FLOORED AT 1/N_BOOT is a resolution artifact, not a result.

This version therefore reports, for every hypothesis:

  1. DYADIC (driver-level) BOOTSTRAP — Aronow-Samii-Assenova: resample drivers
     with replacement and weight each pair observation by
     count[driver_a] * count[driver_b]. This is the interval to quote when the
     claim is "this measures driver skill in general".
  2. COLLAPSED EXACT TEST — one call per pair-season (majority vote), exact
     binomial. Assumption-free w.r.t. within-pairing correlation.
  3. FOLD SIGN TEST — across rolling-origin folds, how many are above chance.
     Distribution-free; 6/6 gives p=0.0156.
  4. PER-SEASON breakdown, always. Never a pooled number alone.
  5. Effective sample size (n_eff) and design effect, so the honest
     information content is visible next to the accuracy.

Saves data/processed/rigorous_validation.csv
"""
import glob
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from scipy import stats

from src.config import PROCESSED_DIR, RAW_DIR
from src.ratings.elo import add_event_index

SPEED_LEVEL = ["apex_speed_mean_mean", "min_speed_mean", "speed_mean_mean", "speed_max_mean"]
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]
N_BOOT = 20000
RNG = np.random.default_rng(0)


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p)
    order = np.argsort(p); adj = np.empty(n); prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        prev = min(prev, p[idx] * n / (n - rank))
        adj[idx] = prev
    return adj


def dyadic_bootstrap(correct, d_a, d_b, n_boot=N_BOOT):
    """Aronow-Samii-Assenova dyadic bootstrap: resample DRIVERS, weight each
    observation by cnt[a]*cnt[b]. Correct treatment when the same drivers recur
    across many pairs."""
    correct = np.asarray(correct, float)
    drivers = np.unique(np.concatenate([d_a, d_b]))
    di = {d: i for i, d in enumerate(drivers)}
    ia = np.array([di[x] for x in d_a]); ib = np.array([di[x] for x in d_b])
    accs = np.empty(n_boot)
    for b in range(n_boot):
        cnt = np.bincount(RNG.integers(0, len(drivers), len(drivers)), minlength=len(drivers))
        wt = cnt[ia] * cnt[ib]
        s = wt.sum()
        accs[b] = (correct * wt).sum() / s if s > 0 else np.nan
    accs = accs[np.isfinite(accs)]
    lo, hi = np.percentile(accs, [2.5, 97.5])
    # two-sided-ish one-sided p, honestly floored and reported as such
    p = float(np.mean(accs <= 0.5))
    floored = p < 1.0 / len(accs)
    return correct.mean(), lo, hi, max(p, 1.0 / len(accs)), floored, len(drivers), accs.std()


def collapsed_exact(correct, cluster):
    """One majority call per pair-season, then an exact binomial. Immune to
    within-pairing correlation because each cluster contributes one trial."""
    df = pd.DataFrame({"c": correct, "k": cluster})
    per = df.groupby("k")["c"].mean()
    per = per[per != 0.5]
    k = int((per > 0.5).sum()); n = int(len(per))
    if n == 0:
        return np.nan, 0, 0, np.nan
    return k / n, k, n, stats.binomtest(k, n, 0.5, alternative="greater").pvalue


def summarize(label, correct, d_a, d_b, cluster, seasons, folds=None, extra=""):
    correct = np.asarray(correct, float)
    acc = correct.mean()
    m, lo, hi, p_dy, floored, ndrv, sd = dyadic_bootstrap(correct, d_a, d_b)
    c_acc, k, n_cl, p_col = collapsed_exact(correct, cluster)
    naive_se = np.sqrt(0.25 / len(correct))
    deff = (sd / naive_se) ** 2 if naive_se > 0 else np.nan
    n_eff = len(correct) / deff if deff and np.isfinite(deff) and deff > 0 else np.nan

    print(f"\n  {label}")
    if folds:
        pos = sum(1 for f in folds if f["acc"] > 0.5)
        p_sign = stats.binomtest(pos, len(folds), 0.5, alternative="greater").pvalue
        print("    folds: " + " ".join(f"{f['test_season']}:{f['acc']*100:.0f}%" for f in folds)
              + f"   ({pos}/{len(folds)} above chance, sign test p={p_sign:.4f})")
    print(f"    accuracy {acc*100:.1f}%   n_rows={len(correct)}  n_drivers={ndrv}  "
          f"n_clusters={n_cl}  DEFF={deff:.1f}  n_eff={n_eff:.0f}")
    print(f"    DYADIC (driver) bootstrap 95% CI [{lo*100:.1f}, {hi*100:.1f}]   "
          f"p={'<' if floored else ''}{p_dy:.4f}")
    print(f"    COLLAPSED one-call-per-pairing: {k}/{n_cl} = {c_acc*100:.1f}%   exact p={p_col:.4f}")
    for s in sorted(set(seasons)):
        msk = np.asarray(seasons) == s
        if msk.sum() >= 20:
            print(f"      season {s}: {correct[msk].mean()*100:.1f}%  (n={int(msk.sum())})")
    return {"hypothesis": label, "accuracy": acc, "ci_lo": lo, "ci_hi": hi,
            "p_dyadic": p_dy, "p_floored": floored, "p_collapsed": p_col,
            "n_rows": len(correct), "n_drivers": ndrv, "n_clusters": n_cl,
            "deff": deff, "n_eff": n_eff}


def build_pairs():
    tel = pd.concat([pd.read_csv(f) for f in
                     sorted(glob.glob(str(RAW_DIR / "results" / "telemetry_skill_*.csv")))],
                    ignore_index=True).drop(columns=["event_name"], errors="ignore")
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    df = w[["season", "round", "event_name", "driver", "team", "quali_delta_sec"]].merge(
        tel, on=["season", "round", "driver"], how="inner")
    df = add_event_index(df)
    metrics = [c for c in tel.columns if c.endswith(("_mean", "_lapstd"))]
    zc = []
    for m in metrics:
        g = df.groupby("event_idx")[m]
        df[f"z_{m}"] = (df[m] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
        zc.append(f"z_{m}")
    df[zc] = df[zc].fillna(0.0)
    rows = []
    for (s, r, t), g in df.groupby(["season", "round", "team"]):
        if len(g) != 2:
            continue
        g = g.sort_values("driver"); a, b = g.iloc[0], g.iloc[1]
        if pd.isna(a["quali_delta_sec"]) or a["quali_delta_sec"] == 0:
            continue
        row = {"season": s, "round": r, "team": t, "cluster": f"{t}|{s}",
               "d_a": a["driver"], "d_b": b["driver"], "qd": float(a["quali_delta_sec"])}
        for c in zc:
            row[c] = a[c] - b[c]
        rows.append(row)
    return pd.DataFrame(rows), zc


def rolling(P, cols, label):
    folds, correct, cl, da, db, ss = [], [], [], [], [], []
    for Y in TEST_SEASONS:
        tr, te = P[P.season < Y], P[P.season == Y]
        if len(tr) < 150 or len(te) < 20:
            continue
        mdl = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(tr[cols].values, tr["qd"].values)
        pred = -(te[cols].values @ mdl.coef_)
        ok = (pred > 0) == (te["qd"].values < 0)
        folds.append({"test_season": int(Y), "acc": float(ok.mean())})
        correct.extend(ok.astype(float)); cl.extend(te["cluster"])
        da.extend(te["d_a"]); db.extend(te["d_b"]); ss.extend(te["season"])
    return summarize(label, correct, da, db, cl, ss, folds=folds)


def main():
    P, zc = build_pairs()
    print("=" * 80)
    print("RIGOROUS VALIDATION (post-audit): dyadic bootstrap + collapsed exact +")
    print("fold sign test + per-season split + BH-FDR")
    print("=" * 80)
    print(f"{len(P)} pair-rows | {P.cluster.nunique()} team-season clusters | "
          f"{len(set(P.d_a) | set(P.d_b))} drivers")
    print("The DRIVER is the binding cluster: a driver recurs across pairings and")
    print("seasons, so rows are far from independent. n_eff below is the honest size.")

    tech = [c for c in zc if c[2:] not in SPEED_LEVEL]
    res = [rolling(P, zc, "TELEMETRY all metrics -> quali H2H"),
           rolling(P, tech, "TELEMETRY technique-only -> quali H2H"),
           rolling(P, [c for c in zc if c[2:] in SPEED_LEVEL], "TELEMETRY speed-levels only")]

    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    for label, f, col, outcome in [
            ("SPEED-Elo -> quali H2H", "speed_elo.csv", "speed_elo_pre", "quali_delta_sec"),
            ("TIRE-Elo -> tyre-deg H2H", "tire_elo.csv", "tire_elo_pre", "deg_slope_event")]:
        p = PROCESSED_DIR / f
        if not p.exists():
            continue
        e = pd.read_csv(p)[["season", "round", "driver", col]]
        d = w.merge(e, on=["season", "round", "driver"], how="inner")
        d = d[d.season >= 2025].dropna(subset=[outcome, col])
        ok, cl, da, db, ss = [], [], [], [], []
        for (s, r, t), g in d.groupby(["season", "round", "team"]):
            if len(g) != 2:
                continue
            g = g.sort_values("driver"); a, b = g.iloc[0], g.iloc[1]
            if a[outcome] == b[outcome]:
                continue
            ok.append(float((a[col] > b[col]) == (a[outcome] < b[outcome])))
            cl.append(f"{t}|{s}"); da.append(a["driver"]); db.append(b["driver"]); ss.append(s)
        if len(ok) >= 40:
            res.append(summarize(label, ok, da, db, cl, ss))

    R = pd.DataFrame(res)
    R["p_bh_dyadic"] = bh_fdr(R["p_dyadic"].values)
    R["p_bh_collapsed"] = bh_fdr(R["p_collapsed"].fillna(1.0).values)
    R["verdict"] = np.where((R.p_bh_collapsed < 0.05) & (R.ci_lo > 0.5), "VALIDATED",
                     np.where(R.p_bh_collapsed < 0.05, "directional", "not significant"))
    print("\n" + "=" * 80)
    print("FAMILY-WISE (BH-FDR). Verdict requires BOTH the collapsed exact test")
    print("and a dyadic CI excluding 50%.")
    print("=" * 80)
    for r in R.itertuples():
        print(f"  {r.hypothesis:42s} {r.accuracy*100:5.1f}%  CI[{r.ci_lo*100:.0f},{r.ci_hi*100:.0f}]"
              f"  p_BH(collapsed)={r.p_bh_collapsed:.4f}  -> {r.verdict}")
    R.to_csv(PROCESSED_DIR / "rigorous_validation.csv", index=False)
    print(f"\n  VALIDATED: {int((R.verdict=='VALIDATED').sum())}/{len(R)}")
    print("\nSaved: rigorous_validation.csv")


if __name__ == "__main__":
    main()
