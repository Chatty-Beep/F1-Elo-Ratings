"""
Script 83 — Does the decomposition rating have PREDICTIVE value, or is it
purely interpretive? Strict walk-forward, no leakage.

For each holdout season S, fit the decomposition on quali data from seasons
< S only, then rank each driver-event in S by several predictors and measure
how well each predicts the actual race finishing order (per-event Spearman):

  - production : the grid model's pred_rank (script 47) — the full feature
    stack, the bar to clear.
  - field_elo  : single full-field Elo rating (driver+car combined).
  - decomp_pace: car-adjusted driver skill + last-known car rating
    (skill[d] + car[team, S-1]) — the decomposition reconstructing a
    full-field pace prediction.
  - decomp_skill_only: car-adjusted driver skill alone (no car) — expected
    to be WORSE for finishing position, since a great driver in a slow car
    finishes low. If so, that *confirms* the decomposition correctly
    isolates a driver component that is not, by itself, a finishing predictor.

Honest expectation: decomp_pace ≈ field_elo (it reconstructs full-field
pace), neither beats the production model; decomp_skill_only is worse. The
decomposition's value is interpretive (separating driver from car), which
this quantifies rather than overclaiming.

Saves data/processed/rating_predictive_value.csv.
"""
import importlib.util
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import PROCESSED_DIR

_s = importlib.util.spec_from_file_location(
    "decomp75", Path(__file__).resolve().parent / "75_driver_car_decomposition.py")
d75 = importlib.util.module_from_spec(_s); sys.modules["decomp75"] = d75
_s.loader.exec_module(d75)


def main():
    quali = d75.load_quali_gaps()
    design = d75.Design(quali)
    grid = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")          # finish_position, pred_rank
    fe = pd.read_csv(PROCESSED_DIR / "field_elo_driver.csv")            # field_elo_pre

    grid = grid[grid["finish_position"].notna()].copy()
    grid = grid.merge(fe[["season", "round", "driver", "field_elo_pre"]],
                      on=["season", "round", "driver"], how="left")

    rows = []
    for S in [2022, 2023, 2024, 2025, 2026]:
        train = quali[quali["season"] < S]
        if train["season"].nunique() < 2:
            continue
        drv, car = design.fit(train)          # raw (lower = faster)
        # last-known car per team (season S-1, else any latest < S, else mean)
        carmap = {}
        cser = car.copy()
        teams = {ts.split("|")[0]: [] for ts in car.index}
        for ts, v in car.items():
            t, ssn = ts.split("|"); teams[t].append((int(ssn), v))
        for t, lst in teams.items():
            prev = [v for ssn, v in lst if ssn < S]
            carmap[t] = (sorted([(ssn, v) for ssn, v in lst if ssn < S])[-1][1]
                         if prev else car.mean())
        car_mean = car.mean()

        g = grid[grid["season"] == S].copy()
        g = g[g["driver"].isin(drv.index)]
        if g.empty:
            continue
        g["skill_raw"] = g["driver"].map(drv)                          # lower=faster
        g["car_raw"] = g["team"].map(lambda t: carmap.get(t, car_mean))
        g["decomp_pace"] = g["skill_raw"] + g["car_raw"]               # lower=faster
        # orient every predictor so that ASCENDING rank = predicted-best-finish
        # finish_position: 1=best. field_elo higher=better -> rank by -elo.
        for rnd, sub in g.groupby("round"):
            if len(sub) < 6 or sub["finish_position"].nunique() < 4:
                continue
            actual = sub["finish_position"].values
            preds = {
                "production": sub["pred_rank"].values,                  # already 1=best
                "field_elo": (-sub["field_elo_pre"]).values,           # higher elo -> lower (better) rank
                "decomp_pace": sub["decomp_pace"].values,              # lower=faster -> better
                "decomp_skill_only": sub["skill_raw"].values,
            }
            for name, pv in preds.items():
                if np.isnan(pv).any():
                    continue
                rho, _ = spearmanr(pv, actual)
                rows.append({"season": S, "round": int(rnd),
                             "predictor": name, "spearman": rho, "n": len(sub)})

    res = pd.DataFrame(rows)
    print("=" * 64)
    print("OOS finishing-position prediction — mean per-event Spearman ρ")
    print("(strict walk-forward; higher = better predictor of race order)")
    print("=" * 64)
    piv = res.groupby("predictor")["spearman"].agg(["mean", "count"]).reindex(
        ["production", "field_elo", "decomp_pace", "decomp_skill_only"])
    for name, r in piv.iterrows():
        print(f"  {name:18s} ρ = {r['mean']:.3f}   (n_events={int(r['count'])})")

    print("\n  Per-season decomp_pace vs field_elo vs production:")
    for S in sorted(res["season"].unique()):
        s = res[res["season"] == S]
        def mrho(n):
            v = s[s["predictor"] == n]["spearman"]
            return v.mean() if len(v) else float("nan")
        print(f"    {S}: production {mrho('production'):.3f}  "
              f"field_elo {mrho('field_elo'):.3f}  decomp_pace {mrho('decomp_pace'):.3f}  "
              f"skill_only {mrho('decomp_skill_only'):.3f}")

    res.to_csv(PROCESSED_DIR / "rating_predictive_value.csv", index=False)
    print(f"\nSaved: rating_predictive_value.csv")
    print("\nReads as: does car-adjusted decomposition pace predict race order")
    print("as well as the full-field Elo / production model? And is skill-alone")
    print("(car removed) correctly a weaker finishing predictor?")


if __name__ == "__main__":
    main()
