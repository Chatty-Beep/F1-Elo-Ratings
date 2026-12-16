"""Compare qualifying and race-pace car effects on an identified basis.

Script 75 estimates qualifying car effects; this script fits the same model to
field-relative representative race pace. Both car-effect vectors are centred
within season before comparison, so correlation, triangulated ratings, and
quali-vs-race disagreement are all within-season quantities. They must not be
read as cross-season car levels.

The driver comparison remains a descriptive cross-check. The car comparison
is a consistency diagnostic, not an independent identification of absolute
car performance.

Saves data/processed/racepace_car_ratings.csv and car_anchor_crosscheck.csv.
"""
import importlib.util
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import RAW_DIR, PROCESSED_DIR

_spec = importlib.util.spec_from_file_location(
    "decomp75", Path(__file__).resolve().parent / "75_driver_car_decomposition.py")
d75 = importlib.util.module_from_spec(_spec)
sys.modules["decomp75"] = d75
_spec.loader.exec_module(d75)

MIN_LAPS = 5
MAX_GAP = 0.10   # race-pace spread is wider than quali


def team_map():
    """(season, round, driver) -> team, from the quali files."""
    frames = []
    for s in d75.SEASONS:
        p = RAW_DIR / "results" / f"quali_{s}.csv"
        if p.exists():
            frames.append(pd.read_csv(p)[["season", "round", "driver", "team"]])
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["season", "round", "driver"])


def load_racepace_gaps():
    tm = team_map()
    frames = []
    for s in d75.SEASONS:
        p = RAW_DIR / "results" / f"race_pace_{s}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["t"] = pd.to_timedelta(d["race_pace"], errors="coerce").dt.total_seconds()
        d = d.dropna(subset=["t"])
        d = d[(d["t"] > 0) & (d["n_valid_laps"] >= MIN_LAPS)]
        d = d.merge(tm, on=["season", "round", "driver"], how="left").dropna(subset=["team"])
        d["best_t"] = d.groupby(["season", "round"])["t"].transform("min")
        d["gap"] = (d["t"] - d["best_t"]) / d["best_t"]
        d = d[(d["gap"] >= 0) & (d["gap"] <= MAX_GAP)]
        d["event"] = d["season"].astype(str) + "_R" + d["round"].astype(str)
        d["team_season"] = d["team"].astype(str) + "|" + d["season"].astype(str)
        d["driver_season"] = d["driver"].astype(str) + "|" + d["season"].astype(str)
        d["driver_name"] = d["driver"]
        frames.append(d[["season", "round", "event", "driver", "driver_name",
                         "team", "team_season", "driver_season", "gap"]])
    return pd.concat(frames, ignore_index=True)


def main():
    rp = load_racepace_gaps()
    design = d75.Design(rp)
    print(f"Race-pace: {len(rp)} rows | {design.nD} drivers, {design.nC} team-seasons, "
          f"{design.nE} events")
    drv_r, car_r = design.fit(rp)
    # The car/event/driver-season level is unidentified within each season.
    # Match script 75's row-weighted normalisation before comparing car effects.
    car_r = d75.centre_within_season(car_r, rp)

    # Load quali ratings from script 75's outputs
    q_drv = pd.read_csv(PROCESSED_DIR / "driver_skill_ratings.csv")  # higher=better
    q_car = pd.read_csv(PROCESSED_DIR / "car_perf_ratings.csv")      # rating: higher=better
    if "basis" not in q_car.columns or not q_car["basis"].eq("within_season").all():
        raise RuntimeError(
            "car_perf_ratings.csv is not on the within-season basis; run script 75 first."
        )

    # Race-pace ratings (flip so higher = better, like script 75)
    rcar = (-car_r).reset_index(); rcar.columns = ["team_season", "race_rating"]
    rcar["basis"] = "within_season"
    rdrv = (-drv_r).reset_index(); rdrv.columns = ["driver", "race_skill"]

    # ---- Driver cross-check: best qualifier vs best racer ----
    dj = q_drv.merge(rdrv, on="driver")
    dj = dj[dj["n_events"] >= 20]
    rd = np.corrcoef(dj["skill_rating"], dj["race_skill"])[0, 1]
    print("\n" + "=" * 70)
    print("DRIVER: quali-skill vs race-skill (independent signals)")
    print("=" * 70)
    print(f"  Pearson r = {rd:.3f} over {len(dj)} drivers (>=20 events)")
    dj["delta"] = dj["race_skill"] - dj["skill_rating"]
    over = dj.sort_values("delta", ascending=False).head(4)
    under = dj.sort_values("delta").head(4)
    print("  Race >> Quali (better racer than qualifier):")
    for r in over.itertuples():
        print(f"    {r.driver:4s} {str(r.driver_name)[:18]:18s} quali {r.skill_rating*100:+.2f}  race {r.race_skill*100:+.2f}")
    print("  Quali >> Race (better qualifier than racer):")
    for r in under.itertuples():
        print(f"    {r.driver:4s} {str(r.driver_name)[:18]:18s} quali {r.skill_rating*100:+.2f}  race {r.race_skill*100:+.2f}")

    # ---- Car cross-check: quali-car vs race-car ----
    cj = q_car.merge(rcar, on="team_season")
    cj["team"] = cj["team_season"].str.split("|").str[0]
    cj["season"] = cj["team_season"].str.split("|").str[1].astype(int)
    rc = np.corrcoef(cj["rating"], cj["race_rating"])[0, 1]
    print("\n" + "=" * 70)
    print("CAR: quali-car vs race-car rating (within-season cross-check)")
    print("=" * 70)
    print(f"  Within-season Pearson r = {rc:.3f} over {len(cj)} team-seasons")
    # Both components are within-season effects; do not compare the resulting
    # levels across seasons. |disagreement| flags within-season uncertainty.
    cj["triangulated"] = (cj["rating"] + cj["race_rating"]) / 2
    cj["disagree"] = (cj["rating"] - cj["race_rating"]).abs()
    print("\n  Recent top cars by within-season TRIANGULATED rating:")
    for s in [2022, 2023, 2024, 2025, 2026]:
        sub = cj[cj["season"] == s].sort_values("triangulated", ascending=False)
        if sub.empty:
            continue
        top = sub.iloc[0]
        tag = "  [DISAGREE]" if top["disagree"] > 0.006 else ""
        print(f"    {s}: {top['team']:18s} tri={top['triangulated']*100:+.2f} "
              f"(quali {top['rating']*100:+.2f} / race {top['race_rating']*100:+.2f}){tag}")
    print("\n  Biggest within-season quali-vs-race car DISAGREEMENTS:")
    for r in cj.sort_values("disagree", ascending=False).head(6).itertuples():
        print(f"    {r.team:18s} {r.season}  quali {r.rating*100:+.2f}  race {r.race_rating*100:+.2f}  |delta|={r.disagree*100:.2f}")

    rcar.to_csv(PROCESSED_DIR / "racepace_car_ratings.csv", index=False)
    cj["basis"] = "within_season"
    cj[["team_season", "team", "season", "rating", "race_rating",
        "triangulated", "disagree", "basis"]].to_csv(
        PROCESSED_DIR / "car_anchor_crosscheck.csv", index=False)
    print(f"\nSaved: racepace_car_ratings.csv, car_anchor_crosscheck.csv")
    print(f"\nKEY: within-season car cross-check r={rc:.3f}, driver cross-check r={rd:.3f}")


if __name__ == "__main__":
    main()
