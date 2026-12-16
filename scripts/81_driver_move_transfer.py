"""
Script 81 — Driver-move skill transfer: the capstone car-adjustment test.

The whole premise of a car-adjusted driver rating is that the skill number
is a property of the DRIVER, not their car. The most direct test: take a
driver's skill estimated BEFORE they change teams, and use it to predict
their teammate qualifying H2H AFTER the switch — in a different car they had
never driven at estimation time. If car-adjusted skill is real and
transferable, it should predict mover pairs about as well as it predicts
"stable" pairs (drivers who didn't move).

Strict walk-forward (reuses scripts 75/76): for each season S ≥ 2020, skill
is fit on seasons < S only, and season-S teammate pairs are split into:
  - MOVER pairs   : at least one driver changed team from S-1 to S
  - STABLE pairs  : both drivers stayed
We compare decomposition accuracy / log-loss on each split. Similar numbers
⇒ skill transfers across the car change (no leakage: the mover's skill comes
entirely from their PRE-move car).

Saves data/processed/driver_move_transfer.csv.
"""
import importlib.util
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score

from src.config import RAW_DIR, PROCESSED_DIR

_s75 = importlib.util.spec_from_file_location(
    "decomp75", Path(__file__).resolve().parent / "75_driver_car_decomposition.py")
d75 = importlib.util.module_from_spec(_s75); sys.modules["decomp75"] = d75
_s75.loader.exec_module(d75)
_s76 = importlib.util.spec_from_file_location(
    "decomp76", Path(__file__).resolve().parent / "76_decomp_oos_validation.py")
d76 = importlib.util.module_from_spec(_s76); sys.modules["decomp76"] = d76
_s76.loader.exec_module(d76)

EPS = 1e-9


def driver_team_by_season():
    """(driver, season) -> primary team, from quali files."""
    frames = []
    for s in d75.SEASONS:
        p = RAW_DIR / "results" / f"quali_{s}.csv"
        if p.exists():
            frames.append(pd.read_csv(p)[["season", "driver", "team"]])
    q = pd.concat(frames, ignore_index=True)
    return q.groupby(["driver", "season"])["team"].agg(lambda s: s.mode().iloc[0])


def main():
    df = d75.load_quali_gaps()
    design = d75.Design(df)
    pairs = d76.teammate_pairs(df)
    dts = driver_team_by_season()

    def moved(driver, S):
        try:
            return dts[(driver, S)] != dts[(driver, S - 1)]
        except KeyError:
            return False   # no prior-season team ⇒ rookie, not a "move"

    rows = []
    for S in [s for s in d75.SEASONS if s >= 2020]:
        train = df[df["season"] < S]
        if train["season"].nunique() < 2:
            continue
        drv, _ = design.fit(train)
        seen = set(train["driver"].unique())
        tp = pairs[pairs["season"] < S].copy()
        tp = tp[tp["d1"].isin(seen) & tp["d2"].isin(seen)]
        tp["x"] = drv.reindex(tp["d1"]).values - drv.reindex(tp["d2"]).values
        if len(tp) < 50:
            continue
        lr = LogisticRegression(fit_intercept=False, C=1e6).fit(tp[["x"]].values, tp["y"].values)

        sp = pairs[pairs["season"] == S].copy()
        sp = sp[sp["d1"].isin(seen) & sp["d2"].isin(seen)].copy()
        sp["x"] = drv.reindex(sp["d1"]).values - drv.reindex(sp["d2"]).values
        sp["p"] = np.clip(lr.predict_proba(sp[["x"]].values)[:, 1], EPS, 1 - EPS)
        sp["is_mover"] = [moved(a, S) or moved(b, S) for a, b in zip(sp["d1"], sp["d2"])]
        rows.append(sp[["season", "d1", "d2", "y", "p", "is_mover"]])

    allp = pd.concat(rows, ignore_index=True)

    def score(d):
        y, p = d["y"].values, d["p"].values
        return len(d), float(log_loss(y, p, labels=[0, 1])), float(accuracy_score(y, (p >= 0.5).astype(int)))

    mv = allp[allp["is_mover"]]
    st = allp[~allp["is_mover"]]
    n_m, ll_m, ac_m = score(mv)
    n_s, ll_s, ac_s = score(st)
    print("=" * 66)
    print("DRIVER-MOVE SKILL TRANSFER (pre-move skill → post-move H2H)")
    print("=" * 66)
    print(f"  MOVER pairs (≥1 driver switched team): n={n_m:3d}  ll={ll_m:.4f}  acc={ac_m:.3f}")
    print(f"  STABLE pairs (both stayed):            n={n_s:3d}  ll={ll_s:.4f}  acc={ac_s:.3f}")
    print(f"\n  Δ(mover−stable): ll {ll_m-ll_s:+.4f}, acc {ac_m-ac_s:+.3f}")
    print("  Similar mover vs stable ⇒ skill TRANSFERS across the car change")
    print("  (the mover's skill was estimated entirely from a different car).")

    # Bootstrap the mover-vs-stable accuracy gap (is the difference real?)
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(2000):
        bm = mv.sample(len(mv), replace=True, random_state=int(rng.integers(1e9)))
        bs = st.sample(len(st), replace=True, random_state=int(rng.integers(1e9)))
        gaps.append(accuracy_score(bm["y"], (bm["p"] >= .5).astype(int))
                    - accuracy_score(bs["y"], (bs["p"] >= .5).astype(int)))
    gaps = np.array(gaps)
    print(f"\n  acc-gap 95% CI [{np.percentile(gaps,2.5):+.3f}, {np.percentile(gaps,97.5):+.3f}]"
          f"  (CI spanning 0 ⇒ mover & stable indistinguishable ⇒ clean transfer)")

    allp.to_csv(PROCESSED_DIR / "driver_move_transfer.csv", index=False)
    print(f"\nSaved: driver_move_transfer.csv")


if __name__ == "__main__":
    main()
