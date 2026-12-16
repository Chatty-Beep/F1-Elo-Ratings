"""
Script 99 — CAR Elo: adaptive constructor pace rating (overall + per-sector).

The car/constructor axes of the system. Keyed on TEAM with a strong offseason
mean-reversion (0.60) so the rating carries event-by-event form within a season
but partially resets at each new chassis. Per-event outcome = the team's
field-relative pace (team-BEST across its two drivers, so the better driver
extracts the car's potential and the driver component is minimized), NOT
constructor points — a DNF or attrition win moves it nothing.

  - OVERALL: team-best race pace gap-to-fastest (from race_pace).
  - PER-SECTOR S1/S2/S3: team-best sector pace gap (from sector_pace) — read
    against each track's sector demand this answers "which car is quickest in
    corners vs on the straights" (e.g. is an Alpine a corner car, a Williams a
    straight-line car).

Saves data/processed/car_elo.csv (one row per team-event per axis pool).
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR
from src.ratings.elo import add_event_index
from src.ratings.axis_elo import compute_axis_elo, field_comparisons

K_CAR = 4.0
CAR_REVERSION = 0.60      # new chassis each season = partial reset
TAU = 0.004               # fractional pace-gap units


def team_best_gap(df, pace_col, team_col="team"):
    """Per event, each team's BEST (min) pace, as a gap to the event's fastest team."""
    d = df.dropna(subset=[pace_col]).copy()
    best = d.groupby(["event_idx", "season", "round", "event_name", team_col])[pace_col].min().reset_index()
    best["fastest"] = best.groupby("event_idx")[pace_col].transform("min")
    best["gap"] = (best[pace_col] - best["fastest"]) / best["fastest"]
    return best.rename(columns={team_col: "entity"})


def run_pool(best, label):
    cmp = field_comparisons(best[["event_idx", "season", "round", "event_name", "entity", "gap"]],
                            metric_col="gap", lower_is_better=True, tau=TAU, k=K_CAR)
    snaps, _ = compute_axis_elo(cmp, offseason_reversion=CAR_REVERSION)
    snaps["axis"] = label
    return snaps.rename(columns={"entity": "team",
                                 "elo_pre": f"{label}_elo_pre", "n_pre": f"{label}_elo_n_pre",
                                 "rd_pre": f"{label}_elo_rd_pre"})


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w)
    w["race_pace_sec"] = pd.to_timedelta(w["race_pace"], errors="coerce").dt.total_seconds()

    # --- OVERALL (race pace) ---
    best = team_best_gap(w, "race_pace_sec")
    overall = run_pool(best, "car_overall")
    overall.to_csv(PROCESSED_DIR / "car_elo.csv", index=False)

    # season-mean car Elo: does the ADAPTIVE rating get recent years right?
    sm = overall.groupby(["team", "season"])["car_overall_elo_pre"].mean().reset_index()
    print("=" * 60)
    print("OVERALL car Elo — top 3 per season (season-mean pre-event)")
    print("(reality check: RB 2023, McLaren 2024-25 should top)")
    print("=" * 60)
    for s in [2021, 2022, 2023, 2024, 2025, 2026]:
        sub = sm[sm.season == s].sort_values("car_overall_elo_pre", ascending=False).head(3)
        if sub.empty:
            continue
        print(f"  {s}: " + "   ".join(f"{r.team}({r.car_overall_elo_pre:.0f})" for r in sub.itertuples()))

    # --- PER-SECTOR (corner vs straight signature) ---
    # team map from quali (sector_pace files have no team column)
    tmaps = []
    for season in range(2018, 2027):
        p = RAW_DIR / "results" / f"quali_{season}.csv"
        if p.exists():
            tmaps.append(pd.read_csv(p)[["season", "round", "driver", "team"]])
    tmap = pd.concat(tmaps, ignore_index=True).drop_duplicates(["season", "round", "driver"])

    sp_frames = []
    for season in range(2018, 2027):
        p = RAW_DIR / "results" / f"sector_pace_{season}.csv"
        if p.exists():
            sp_frames.append(pd.read_csv(p))
    sp = pd.concat(sp_frames, ignore_index=True).merge(
        tmap, on=["season", "round", "driver"], how="left").dropna(subset=["team"])
    sp = add_event_index(sp)

    sector_pools = []
    season_sector = {}
    for sc in [1, 2, 3]:
        sp[f"s{sc}"] = pd.to_timedelta(sp[f"sector{sc}_pace"], errors="coerce").dt.total_seconds()
        best = team_best_gap(sp.dropna(subset=[f"s{sc}"]), f"s{sc}")
        pool = run_pool(best, f"car_s{sc}")
        sector_pools.append(pool)
        season_sector[sc] = pool.groupby(["team", "season"])[f"car_s{sc}_elo_pre"].mean()

    # corner/straight signature: per car-season, which sectors is it strongest in,
    # relative to its own overall. (Sector character varies by track; this surfaces
    # cars with a distinctive sector profile, e.g. straight-line vs high-downforce.)
    print("\n" + "=" * 60)
    print("PER-SECTOR car strength — 2024/2025 (sector Elo minus team mean)")
    print("a car +ve in a sector is comparatively strong there")
    print("=" * 60)
    for s in [2024, 2025]:
        print(f"  {s}:")
        teams = sm[sm.season == s]["team"].unique()
        for t in teams:
            vals = [season_sector[sc].get((t, s), np.nan) for sc in [1, 2, 3]]
            if any(np.isnan(v) for v in vals):
                continue
            mean = np.mean(vals)
            sig = "  ".join(f"S{sc}:{v - mean:+.0f}" for sc, v in zip([1, 2, 3], vals))
            print(f"    {t:18s} {sig}")

    # save all pools (long form)
    allpools = pd.concat([overall] + sector_pools, ignore_index=True)
    allpools.to_csv(PROCESSED_DIR / "car_elo.csv", index=False)
    print(f"\nSaved: car_elo.csv ({len(overall)} overall + {sum(len(p) for p in sector_pools)} sector team-events)")


if __name__ == "__main__":
    main()
