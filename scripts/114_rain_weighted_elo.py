"""
Script 114 — Wet-weather driver skill, and whether rain-weighting helps.

Two separate questions, kept separate because they have different answers.

(A) DESCRIPTIVE — who is actually good in the wet?
    For each driver, compare their car-exact teammate qualifying gap on WET
    weekends against their gap on DRY weekends. Because it is a teammate
    comparison the car cancels, and because it is a within-driver contrast the
    driver's overall level cancels too. What is left is a wet/dry SWING:
        swing = mean(gap | wet) - mean(gap | dry)     (negative = better in rain)
    Uncertainty comes from a driver-level bootstrap; with only ~20 wet races in
    nine seasons most drivers have a handful of observations, so the intervals
    are wide and are reported rather than hidden.

(B) PREDICTIVE — should wet events update the rating MORE?
    The physical argument is that rain compresses the car's advantage, so a wet
    result is more informative about the DRIVER. The engine multiplies every
    comparison by a `weight`, so we set weight = 1 + LAMBDA * rainfall_fraction,
    tune LAMBDA on training seasons only, and ask whether the resulting rating
    predicts held-out teammate qualifying better than the unweighted rating.
    Benchmarked against the free persistence baseline (never 50%), with
    driver-clustered inference. A negative result is reported as such.

Wetness is the continuous `rainfall_fraction` from scripts/110 (real weather
data), not the old hardcoded wet-event list.

Saves data/processed/wet_skill.csv
"""
import glob
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR
from src.ratings.elo import add_event_index
from src.ratings.axis_elo import compute_axis_elo, teammate_comparisons

WET_THRESHOLD = 0.05      # rainfall_fraction above this counts as a wet weekend
MIN_WET = 3               # minimum wet weekends to report a driver's swing
N_BOOT = 4000
TAU = 0.15
K = 24.0


def load():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    wx = pd.concat([pd.read_csv(f) for f in
                    sorted(glob.glob(str(RAW_DIR / "results" / "weather_*.csv")))],
                   ignore_index=True)
    keep = ["season", "round", "rainfall_fraction"]
    w = w.merge(wx[keep], on=["season", "round"], how="left")
    w["rainfall_fraction"] = w["rainfall_fraction"].fillna(0.0)
    w["is_wet"] = w["rainfall_fraction"] > WET_THRESHOLD
    return add_event_index(w)


def main():
    w = load()
    d = w.dropna(subset=["quali_delta_sec"]).copy()
    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    print(f"{d['event_idx'].nunique()} events, "
          f"{d[d.is_wet]['event_idx'].nunique()} of them wet "
          f"(rainfall_fraction > {WET_THRESHOLD})\n")

    # ---------- (A) wet/dry swing ----------
    rows = []
    for drv, g in d.groupby("driver"):
        wet, dry = g[g.is_wet], g[~g.is_wet]
        if len(wet) < MIN_WET or len(dry) < 10:
            continue
        swing = wet["quali_delta_sec"].mean() - dry["quali_delta_sec"].mean()
        # bootstrap the swing by resampling this driver's events
        rng = np.random.default_rng(0)
        bs = []
        wv, dv = wet["quali_delta_sec"].values, dry["quali_delta_sec"].values
        for _ in range(N_BOOT):
            bs.append(rng.choice(wv, len(wv), replace=True).mean()
                      - rng.choice(dv, len(dv), replace=True).mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"driver": drv, "driver_name": name.get(drv, drv),
                     "wet_swing_sec": swing, "ci_lo": lo, "ci_hi": hi,
                     "n_wet": len(wet), "n_dry": len(dry),
                     "better_in_wet": bool(hi < 0)})
    S = pd.DataFrame(rows).sort_values("wet_swing_sec")
    S.to_csv(PROCESSED_DIR / "wet_skill.csv", index=False)

    print("=" * 78)
    print("WET/DRY SWING — teammate quali gap in rain minus in dry (car-exact)")
    print("negative = RELATIVELY BETTER IN THE WET")
    print("=" * 78)
    print(f"  {'driver':22s} {'swing':>8s} {'95% CI':>18s} {'wet':>4s} {'dry':>4s}")
    for r in S.head(8).itertuples():
        print(f"  {str(r.driver_name)[:22]:22s} {r.wet_swing_sec:+8.3f} "
              f"[{r.ci_lo:+7.3f},{r.ci_hi:+7.3f}] {r.n_wet:4d} {r.n_dry:4d}")
    print("  ...")
    for r in S.tail(4).itertuples():
        print(f"  {str(r.driver_name)[:22]:22s} {r.wet_swing_sec:+8.3f} "
              f"[{r.ci_lo:+7.3f},{r.ci_hi:+7.3f}] {r.n_wet:4d} {r.n_dry:4d}")
    n_sig = int(S.better_in_wet.sum())
    print(f"\n  drivers whose wet advantage is significant at 95%: {n_sig}/{len(S)}")
    if n_sig == 0:
        print("  => with ~20 wet races in 9 seasons, no individual wet-weather")
        print("     advantage is statistically distinguishable from noise.")

    # ---------- (B) does rain-weighting improve the rating? ----------
    print("\n" + "=" * 78)
    print("DOES RAIN-WEIGHTING IMPROVE PREDICTION? (vs unweighted, vs persistence)")
    print("=" * 78)

    def build(lam):
        rows = []
        for (s, r, ev, t), g in d.groupby(["season", "round", "event_name", "team"]):
            g = g.dropna(subset=["quali_h2h_win"]).sort_values("driver")
            if len(g) != 2:
                continue
            a, b = g.iloc[0], g.iloc[1]
            rows.append({"event_idx": int(a.event_idx), "season": s, "round": r,
                         "event_name": ev, "driver_a": a.driver, "driver_b": b.driver,
                         "s_a": float(a.quali_h2h_win), "margin_sec": float(a.quali_delta_sec),
                         "wet": float(a.rainfall_fraction)})
        T = pd.DataFrame(rows)
        cmp = teammate_comparisons(T, s_col="s_a", margin_col="margin_sec", tau=TAU, k=K)
        cmp["weight"] = 1.0 + lam * T["wet"].values
        snaps, _ = compute_axis_elo(cmp, offseason_reversion=0.90)
        return snaps.rename(columns={"entity": "driver"})

    def score(snaps, seasons):
        e = snaps[["season", "round", "driver", "elo_pre"]]
        m = d.merge(e, on=["season", "round", "driver"], how="inner")
        m = m[m.season.isin(seasons)]
        ok, per, da, db = [], [], [], []
        for (s, r, t), g in m.groupby(["season", "round", "team"]):
            g = g.dropna(subset=["elo_pre", "rolling_quali_delta_mean"]).sort_values("driver")
            if len(g) != 2 or g.iloc[0].quali_delta_sec == 0:
                continue
            a, b = g.iloc[0], g.iloc[1]
            truth = a.quali_delta_sec < 0
            ok.append((a.elo_pre > b.elo_pre) == truth)
            per.append(((a.rolling_quali_delta_mean - b.rolling_quali_delta_mean) < 0) == truth)
            da.append(a.driver); db.append(b.driver)
        return np.array(ok, float), np.array(per, float), da, db

    TRAIN = [s for s in sorted(d.season.unique()) if s <= 2023]
    TEST = [s for s in sorted(d.season.unique()) if s >= 2024]
    best_lam, best_acc = 0.0, -1
    for lam in [0.0, 0.5, 1.0, 2.0, 4.0]:
        a, _, _, _ = score(build(lam), TRAIN)
        if a.mean() > best_acc:
            best_acc, best_lam = a.mean(), lam
    print(f"  LAMBDA tuned on train seasons {TRAIN[0]}-{TRAIN[-1]}: lambda* = {best_lam} "
          f"(train acc {best_acc*100:.1f}%)")

    a0, per, da, db = score(build(0.0), TEST)
    aL, _, _, _ = score(build(best_lam), TEST)
    print(f"\n  held-out {TEST[0]}-{TEST[-1]}  (n={len(a0)} teammate pairs)")
    print(f"    unweighted Elo   : {a0.mean()*100:.1f}%")
    print(f"    rain-weighted Elo: {aL.mean()*100:.1f}%   (lambda={best_lam})")
    print(f"    persistence      : {per.mean()*100:.1f}%   <-- free baseline")

    drivers = np.unique(np.concatenate([da, db]))
    di = {x: i for i, x in enumerate(drivers)}
    ia = np.array([di[x] for x in da]); ib = np.array([di[x] for x in db])
    rng = np.random.default_rng(0)
    dif_w, dif_p = [], []
    for _ in range(N_BOOT):
        cnt = np.bincount(rng.integers(0, len(drivers), len(drivers)), minlength=len(drivers))
        wt = cnt[ia] * cnt[ib]; ssum = wt.sum()
        if ssum:
            dif_w.append(((aL - a0) * wt).sum() / ssum)
            dif_p.append(((aL - per) * wt).sum() / ssum)
    dif_w, dif_p = np.array(dif_w), np.array(dif_p)
    print(f"\n    rain-weighted vs unweighted : {(aL.mean()-a0.mean())*100:+.1f}pp  "
          f"dyadic CI [{np.percentile(dif_w,2.5)*100:+.1f}, {np.percentile(dif_w,97.5)*100:+.1f}]")
    print(f"    rain-weighted vs persistence: {(aL.mean()-per.mean())*100:+.1f}pp  "
          f"dyadic CI [{np.percentile(dif_p,2.5)*100:+.1f}, {np.percentile(dif_p,97.5)*100:+.1f}]")
    helps = np.percentile(dif_w, 2.5) > 0
    print(f"\n  VERDICT: rain-weighting {'HELPS' if helps else 'does NOT significantly help'}"
          f" — {'ship it' if helps else 'documented negative, not shipped'}")
    print(f"\nSaved: wet_skill.csv")


if __name__ == "__main__":
    main()
