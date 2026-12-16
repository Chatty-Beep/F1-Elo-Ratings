"""
Script 79 — Overall driver rating (quali+race composite) + cross-method check.

Two robust, anti-overfit consolidations of the rating work:

1. OVERALL rating: combine the car-adjusted *qualifying* skill (script 75)
   and the car-adjusted *race* skill (decomposition on race pace, script 77)
   into one standardised composite. Combining two independently-validated
   signals reduces noise — no new tuning, no overfitting.

2. CROSS-METHOD consistency: the project's existing field-Elo and PL-Elo are
   FULL-FIELD ratings (driver + car combined); the decomposition skill is
   CAR-ADJUSTED. Correlating them validates the decomposition, and the GAP
   (full-field rank − car-adjusted rank) reveals who was carried by their car
   vs held back by it — a sanity check with a clear right answer.

Saves data/processed/overall_driver_ratings.csv,
       data/processed/rating_crossmethod.csv.
"""
import importlib.util
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parent / f"{name[-2:]}_{'driver_car_decomposition' if name.endswith('75') else 'racepace_car_anchor'}.py")
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m); return m


def main():
    d75 = _load("decomp75")
    d77 = _load("anchor77")

    # Quali driver skill (script 75 output; higher = better)
    q = pd.read_csv(PROCESSED_DIR / "driver_skill_ratings.csv")[
        ["driver", "driver_name", "skill_rating", "n_events"]].rename(
        columns={"skill_rating": "quali_skill"})

    # Race driver skill: recompute via the decomposition on race-pace gaps
    rp = d77.load_racepace_gaps()
    rdesign = d75.Design(rp)
    rdrv, _ = rdesign.fit(rp)
    race = (-rdrv).reset_index()
    race.columns = ["driver", "race_skill"]
    rn = rp.groupby("driver").size().rename("race_n")

    m = q.merge(race, on="driver").join(rn, on="driver")
    m = m[(m["n_events"] >= 20) & (m["race_n"] >= 20)].copy()

    # Standardise each signal, average -> overall composite (z-units)
    for c in ["quali_skill", "race_skill"]:
        m[f"z_{c}"] = (m[c] - m[c].mean()) / m[c].std()
    m["overall_z"] = (m["z_quali_skill"] + m["z_race_skill"]) / 2
    m = m.sort_values("overall_z", ascending=False).reset_index(drop=True)
    m["rank"] = m.index + 1

    print("=" * 74)
    print("OVERALL DRIVER RATING (quali+race car-adjusted composite, z-units)")
    print("=" * 74)
    for r in m.head(16).itertuples():
        print(f"{r.rank:2d}. {r.driver:4s} {str(r.driver_name)[:20]:20s} "
              f"overall {r.overall_z:+.2f}  (quali z {r.z_quali_skill:+.2f} / race z {r.z_race_skill:+.2f})")

    # ---- Cross-method consistency vs existing FULL-FIELD ratings ----
    def latest(fname, col):
        d = pd.read_csv(PROCESSED_DIR / fname)
        d = d.sort_values(["driver", "event_idx"]).groupby("driver").tail(1)
        return d.set_index("driver")[col]

    fe = latest("field_elo_driver.csv", "field_elo_pre")
    pl = latest("pl_elo_driver.csv", "pl_skill_pre")
    m["field_elo"] = m["driver"].map(fe)
    m["pl_skill"] = m["driver"].map(pl)

    cj = m.dropna(subset=["field_elo"])
    r_fe = np.corrcoef(cj["overall_z"], cj["field_elo"])[0, 1]
    cj2 = m.dropna(subset=["pl_skill"])
    r_pl = np.corrcoef(cj2["overall_z"], cj2["pl_skill"])[0, 1]
    print("\n" + "=" * 74)
    print("CROSS-METHOD: car-adjusted overall vs existing FULL-FIELD ratings")
    print("=" * 74)
    print(f"  overall vs field-Elo  r = {r_fe:.3f}  (n={len(cj)})")
    print(f"  overall vs PL-Elo     r = {r_pl:.3f}  (n={len(cj2)})")
    print("  (positive but <1 is expected — full-field includes the car;")
    print("   the GAP is the car's contribution to a driver's raw results.)")

    # Car contribution = full-field rank minus car-adjusted rank (standardised)
    cj = cj.copy()
    cj["z_field"] = (cj["field_elo"] - cj["field_elo"].mean()) / cj["field_elo"].std()
    cj["car_contribution"] = cj["z_field"] - cj["overall_z"]   # >0 ⇒ car flattered them
    print("\n  Most CAR-FLATTERED (raw results > car-adjusted skill):")
    for r in cj.sort_values("car_contribution", ascending=False).head(5).itertuples():
        print(f"    {r.driver:4s} {str(r.driver_name)[:18]:18s} "
              f"field z {r.z_field:+.2f} vs skill z {r.overall_z:+.2f}  (Δ={r.car_contribution:+.2f})")
    print("  Most CAR-HANDICAPPED (car-adjusted skill > raw results):")
    for r in cj.sort_values("car_contribution").head(5).itertuples():
        print(f"    {r.driver:4s} {str(r.driver_name)[:18]:18s} "
              f"field z {r.z_field:+.2f} vs skill z {r.overall_z:+.2f}  (Δ={r.car_contribution:+.2f})")

    m[["rank", "driver", "driver_name", "overall_z", "quali_skill", "race_skill",
       "z_quali_skill", "z_race_skill", "field_elo", "pl_skill", "n_events"]].to_csv(
        PROCESSED_DIR / "overall_driver_ratings.csv", index=False)
    cj[["driver", "driver_name", "overall_z", "z_field", "car_contribution"]].to_csv(
        PROCESSED_DIR / "rating_crossmethod.csv", index=False)
    print(f"\nSaved: overall_driver_ratings.csv, rating_crossmethod.csv")
    print(f"KEY: overall vs field-Elo r={r_fe:.3f}, vs PL-Elo r={r_pl:.3f}")


if __name__ == "__main__":
    main()
