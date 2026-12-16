"""
Script 80 — Robustness / sensitivity of the driver-car decomposition.

The anti-overfit question: is the driver ranking a real signal or an artifact
of arbitrary modelling choices? We refit the decomposition (script 75) under a
grid of choices and measure how much the ranking moves:

  - reference for the pace gap: POLE (fastest car) vs MEDIAN (mid-field)
  - lap-validity cutoff MAX_GAP: 0.05 / 0.07 / 0.10
  - per-season-deviation shrinkage dev-lambda: 3 / 8
  - ridge alpha on driver/car: 0.01 / 0.02 / 0.05

For each setting we record the driver-skill ranking and the recent-season
car ordering. A ranking that barely moves (high Spearman vs the baseline) is
robust, not overfit. We also check whether the MEDIAN reference — which does
not anchor on the dominant team — relieves the Mercedes car over-credit.

Saves data/processed/rating_robustness.csv.
"""
import importlib.util
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import RAW_DIR, PROCESSED_DIR

_spec = importlib.util.spec_from_file_location(
    "decomp75", Path(__file__).resolve().parent / "75_driver_car_decomposition.py")
d75 = importlib.util.module_from_spec(_spec); sys.modules["decomp75"] = d75
_spec.loader.exec_module(d75)


def load_gaps(reference="pole", max_gap=0.07):
    frames = []
    for s in d75.SEASONS:
        p = RAW_DIR / "results" / f"quali_{s}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["t"] = pd.to_timedelta(d["quali_time"], errors="coerce").dt.total_seconds()
        d = d.dropna(subset=["t"]); d = d[d["t"] > 0]
        ref = (d.groupby(["season", "round"])["t"].transform("min") if reference == "pole"
               else d.groupby(["season", "round"])["t"].transform("median"))
        d["gap"] = (d["t"] - ref) / ref
        d = d[d["gap"].abs() <= max_gap] if reference == "median" else d[(d["gap"] >= 0) & (d["gap"] <= max_gap)]
        d["event"] = d["season"].astype(str) + "_R" + d["round"].astype(str)
        d["team_season"] = d["team"].astype(str) + "|" + d["season"].astype(str)
        d["driver_season"] = d["driver"].astype(str) + "|" + d["season"].astype(str)
        frames.append(d[["season", "round", "event", "driver", "team",
                         "team_season", "driver_season", "gap"]])
    return pd.concat(frames, ignore_index=True)


def fit_setting(reference, max_gap, dev_lam, alpha):
    d75.LAM["dev"] = dev_lam
    for k in ("driver", "car"):
        d75.LAM[k] = alpha
    df = load_gaps(reference, max_gap)
    design = d75.Design(df)
    drv, car = design.fit(df)
    drv_rank = (-drv).sort_values(ascending=False)
    # recent car ordering: is Mercedes the top car 2023-2025?
    c = (-car).reset_index(); c.columns = ["ts", "r"]
    c["team"] = c.ts.str.split("|").str[0]; c["season"] = c.ts.str.split("|").str[1].astype(int)
    merc_top = sum(c[c.season == s].sort_values("r", ascending=False).iloc[0].team == "Mercedes"
                   for s in (2023, 2024, 2025))
    return drv_rank, merc_top


def main():
    base_rank, base_merc = fit_setting("pole", 0.07, 8.0, 0.02)
    base_top = list(base_rank.index)
    print("Baseline (pole, max_gap 0.07, dev 8, alpha 0.02):")
    print(f"  top-8: {base_top[:8]}")
    print(f"  Mercedes top car in {base_merc}/3 of 2023-25\n")

    grid = []
    for ref in ["pole", "median"]:
        for mg in [0.05, 0.07, 0.10]:
            for dl in [3.0, 8.0]:
                for al in [0.01, 0.02, 0.05]:
                    if (ref, mg, dl, al) == ("pole", 0.07, 8.0, 0.02):
                        continue
                    rank, merc = fit_setting(ref, mg, dl, al)
                    common = [d for d in base_rank.index if d in rank.index]
                    rho, _ = spearmanr(base_rank[common].values, rank[common].values)
                    # top-8 overlap
                    ov = len(set(base_top[:8]) & set(list(rank.index)[:8]))
                    grid.append({"reference": ref, "max_gap": mg, "dev_lambda": dl,
                                 "alpha": al, "spearman_vs_base": rho,
                                 "top8_overlap": ov, "merc_top_2325": merc})
    g = pd.DataFrame(grid)
    print("=" * 70)
    print(f"ROBUSTNESS over {len(g)} alternative settings")
    print("=" * 70)
    print(f"  driver-ranking Spearman vs baseline: "
          f"min {g.spearman_vs_base.min():.3f}, median {g.spearman_vs_base.median():.3f}, "
          f"max {g.spearman_vs_base.max():.3f}")
    print(f"  top-8 overlap with baseline (of 8): "
          f"min {g.top8_overlap.min()}, median {int(g.top8_overlap.median())}")
    print(f"\n  Mercedes-top-car (2023-25) count by reference:")
    for ref in ["pole", "median"]:
        sub = g[g.reference == ref]
        print(f"    {ref:7s}: mean {sub.merc_top_2325.mean():.1f}/3 across its settings")
    print("\n  Interpretation: high Spearman + stable top-8 ⇒ the driver ranking")
    print("  is robust, not an artifact. If 'median' reference lowers the")
    print("  Mercedes count, the car bias is partly a pole-reference effect;")
    print("  if not, it is the deeper stable-lineup non-identifiability.")

    g.to_csv(PROCESSED_DIR / "rating_robustness.csv", index=False)
    print(f"\nSaved: rating_robustness.csv")


if __name__ == "__main__":
    main()
