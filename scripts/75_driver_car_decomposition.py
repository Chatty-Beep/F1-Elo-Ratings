"""
Script 75 — Phase 6: driver-skill vs car-performance decomposition.

The central F1-rating question: how much of a result is the DRIVER vs the
CAR? Teammate H2H controls for the car (same machine) but can't compare
drivers in different cars. This model separates the two across the whole
field by fitting a regularised effects model on field-relative qualifying
pace (gap to the session's pole time, as a fraction):

    gap[d,e] = event[e]
             + driver_global[d]              (one value per driver, all seasons)
             + driver_season_dev[d, season]  (heavily shrunk; captures form)
             + car_perf[team(d,e), season]   (one value per team-season)
             + noise

Why partial pooling (global + shrunk per-season deviation)?
  A naive single-skill-per-driver model confounds a star driver with their
  car: e.g. it can't represent Hamilton's late-career decline, so the
  Mercedes *car* effect absorbs it and Mercedes comes out "fastest every
  season" (wrong). Letting each driver have a small, heavily-penalised
  per-season wobble on top of a stable global skill lets *shared* team-season
  pace flow to the CAR while genuine driver form stays with the driver.

Identifiability:
  - Teammates share car_perf ⇒ within an event their gap difference is pure
    driver-skill difference (car cancels).
  - driver_global is one value across all seasons, so a driver who CHANGES
    TEAMS ties their skill across car cells ⇒ 2018-2026 moves (HAM Merc→
    Ferrari, BOT, SAI, PER, RIC, GAS…) pin the driver/car split.
  - Within a single season, the car_perf / event / driver_season_dev column
    groups are exactly collinear (each row carries one column from each group,
    and the three groups' per-season row-sums coincide), so the SEASON-LEVEL
    MEAN of the car effect is not identified — it is resolved only by ridge
    penalty weight, which is not a meaningful allocation (it puts ~83% of each
    season's field-compression level into car_perf). The unidentified
    direction lies in the null space of the design, so it does not affect
    fitted values, residuals, driver contrasts, or driver_skill_ratings.csv.
    Car effects are centred within season post-fit (`centre_within_season`),
    which is exactly equivalent to imposing the constraint at fit time.
    Cross-season car LEVELS in car_perf_ratings.csv are therefore NOT
    identified and must not be compared or published across seasons.

Per-group ridge penalties are applied via column scaling (scale col by
1/sqrt(lambda) then Ridge(alpha=1)); driver_season_dev gets a large lambda
(strong shrink toward 0), the rest small.

Lower gap = faster ⇒ ratings are reported sign-flipped so HIGHER = better.

Parallelism: bootstrap CIs use joblib across the box's 16 threads
(Ryzen 9700X) — see N_JOBS.

Saves: driver_skill_ratings.csv, car_perf_ratings.csv,
       driver_car_decomp_summary.csv
"""
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from joblib import Parallel, delayed

from src.config import RAW_DIR, PROCESSED_DIR

SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
MAX_GAP = 0.07
N_BOOT = 400
N_JOBS = max(1, (os.cpu_count() or 4) - 2)   # leave 2 threads for the OS

# Per-group ridge penalties (larger = more shrink toward 0).
LAM = {"driver": 0.02, "dev": 8.0, "car": 0.02, "event": 0.05}


def load_quali_gaps():
    frames = []
    for s in SEASONS:
        p = RAW_DIR / "results" / f"quali_{s}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["t"] = pd.to_timedelta(d["quali_time"], errors="coerce").dt.total_seconds()
        d = d.dropna(subset=["t"])
        d = d[d["t"] > 0]
        d["pole_t"] = d.groupby(["season", "round"])["t"].transform("min")
        d["gap"] = (d["t"] - d["pole_t"]) / d["pole_t"]
        d = d[(d["gap"] >= 0) & (d["gap"] <= MAX_GAP)]
        d["event"] = d["season"].astype(str) + "_R" + d["round"].astype(str)
        d["team_season"] = d["team"].astype(str) + "|" + d["season"].astype(str)
        d["driver_season"] = d["driver"].astype(str) + "|" + d["season"].astype(str)
        frames.append(d[["season", "round", "event", "driver", "driver_name",
                         "team", "team_season", "driver_season", "gap"]])
    return pd.concat(frames, ignore_index=True)


class Design:
    """Fixed column universe so coefficients are comparable across refits."""
    def __init__(self, df):
        self.drivers = sorted(df["driver"].unique())
        self.devs = sorted(df["driver_season"].unique())
        self.cars = sorted(df["team_season"].unique())
        self.events = sorted(df["event"].unique())
        self.di = {x: i for i, x in enumerate(self.drivers)}
        self.vi = {x: i for i, x in enumerate(self.devs)}
        self.ci = {x: i for i, x in enumerate(self.cars)}
        self.ei = {x: i for i, x in enumerate(self.events)}
        self.nD, self.nV = len(self.drivers), len(self.devs)
        self.nC, self.nE = len(self.cars), len(self.events)
        self.p = self.nD + self.nV + self.nC + self.nE
        # column scale per group for per-group ridge via Ridge(alpha=1)
        s = np.empty(self.p)
        s[:self.nD] = 1 / np.sqrt(LAM["driver"])
        s[self.nD:self.nD + self.nV] = 1 / np.sqrt(LAM["dev"])
        s[self.nD + self.nV:self.nD + self.nV + self.nC] = 1 / np.sqrt(LAM["car"])
        s[self.nD + self.nV + self.nC:] = 1 / np.sqrt(LAM["event"])
        self.scale = s

    def matrix(self, df):
        nD, nV, nC = self.nD, self.nV, self.nC
        r = np.repeat(np.arange(len(df)), 4)
        c = np.empty(len(df) * 4, dtype=int)
        dv = df["driver"].map(self.di).values
        vv = nD + df["driver_season"].map(self.vi).values
        cv = nD + nV + df["team_season"].map(self.ci).values
        ev = nD + nV + nC + df["event"].map(self.ei).values
        c[0::4], c[1::4], c[2::4], c[3::4] = dv, vv, cv, ev
        X = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(df), self.p))
        # apply column scaling
        X = X.multiply(self.scale).tocsr()
        return X

    def fit(self, df, alpha=1.0):
        X = self.matrix(df)
        m = Ridge(alpha=alpha, fit_intercept=True)
        m.fit(X, df["gap"].values)
        coef = m.coef_ * self.scale          # un-scale back to real units
        drv = pd.Series(coef[:self.nD], index=self.drivers)
        car = pd.Series(coef[self.nD + self.nV:self.nD + self.nV + self.nC], index=self.cars)
        drv = drv - drv.mean()
        return drv, car


def centre_within_season(car: pd.Series, df: pd.DataFrame) -> pd.Series:
    """Car effects are identified only up to a per-season constant (car, event and
    driver-season-dev columns are collinear within each season). Remove the
    ROW-WEIGHTED season mean so cross-season levels are never reported."""
    rows = df["team_season"].map(car)
    season_mean = rows.groupby(df["season"]).transform("mean")
    per_car = (rows - season_mean).groupby(df["team_season"]).first()
    return per_car.reindex(car.index)


def _boot_once(seed, df, design, ev_rows):
    rng = np.random.default_rng(seed)
    events = list(ev_rows.keys())
    pick = rng.choice(len(events), len(events), replace=True)
    idx = np.concatenate([ev_rows[events[k]] for k in pick])
    sub = df.iloc[idx]
    drv, _ = design.fit(sub)
    return drv


def main():
    df = load_quali_gaps()
    design = Design(df)
    print(f"Loaded {len(df)} rows | {design.nD} drivers, {design.nC} team-seasons, "
          f"{design.nE} events | N_JOBS={N_JOBS}")

    drv, car = design.fit(df)
    car = centre_within_season(car, df)
    name_map = df.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    nevents = df.groupby("driver").size()

    # ---- Bootstrap per-driver skill CIs (parallel across threads) ----
    ev_rows = {e: g.index.values for e, g in df.reset_index(drop=True).groupby("event")}
    print(f"Bootstrapping {N_BOOT} refits across {N_JOBS} threads...")
    boots = Parallel(n_jobs=N_JOBS, prefer="processes")(
        delayed(_boot_once)(i, df.reset_index(drop=True), design, ev_rows)
        for i in range(N_BOOT))
    bmat = pd.DataFrame(boots)  # rows=boot, cols=driver
    lo = (-bmat).quantile(0.025)
    hi = (-bmat).quantile(0.975)

    drv_rating = (-drv).sort_values(ascending=False)
    print("\n" + "=" * 72)
    print("DRIVER SKILL RATINGS (car-adjusted, higher=faster; % of pole-gap) ± 95% CI")
    print("=" * 72)
    for d, v in drv_rating.head(14).items():
        n = int(nevents.get(d, 0))
        print(f"  {d:4s} {name_map.get(d,''):20s} {v*100:+.3f}%  "
              f"[{lo[d]*100:+.3f}, {hi[d]*100:+.3f}]  (n={n})")
    print("  ...")
    for d, v in drv_rating.tail(4).items():
        print(f"  {d:4s} {name_map.get(d,''):20s} {v*100:+.3f}%  "
              f"[{lo[d]*100:+.3f}, {hi[d]*100:+.3f}]")

    # ---- Car ratings: top-3 per recent season (sanity vs known form) ----
    car_rating = (-car)
    cdf = car_rating.reset_index(); cdf.columns = ["team_season", "rating"]
    cdf["team"] = cdf["team_season"].str.split("|").str[0]
    cdf["season"] = cdf["team_season"].str.split("|").str[1].astype(int)
    print("\n" + "=" * 72)
    print("CAR PERFORMANCE — top 3 fastest packages per season (sanity check)")
    print("=" * 72)
    for s in SEASONS:
        sub = cdf[cdf["season"] == s].sort_values("rating", ascending=False)
        if sub.empty:
            continue
        top3 = "  ".join(f"{r.team}({r.rating*100:+.2f})" for r in sub.head(3).itertuples())
        print(f"  {s}: {top3}")

    # ---- Variance decomposition ----
    print("\n" + "=" * 72)
    print("VARIANCE DECOMPOSITION (qualifying gap-to-pole)")
    print("=" * 72)
    df["drv_eff"] = df["driver"].map(drv); df["car_eff"] = df["team_season"].map(car)
    a = df["drv_eff"] - df.groupby("season")["drv_eff"].transform("mean")
    c = df["car_eff"]   # already within-season centred
    vd, vc, cov = a.var(ddof=0), c.var(ddof=0), float((a * c).mean())
    print("  PLUG-IN within-season split (noise-biased; see scripts/124 for the KSS-corrected, per-era version):")
    print(f"  driver {vd/(vd+vc)*100:.0f}% / car {vc/(vd+vc)*100:.0f}%  (cov {cov:+.2e}; incl-cov driver share {vd/(vd+vc+2*cov)*100:.0f}%)")

    # ---- Validation: split-half skill stability (different eras ⇒ different cars) ----
    d1, _ = design.fit(df[df["season"] <= 2021])
    d2, _ = design.fit(df[df["season"] >= 2022])
    common = sorted(set(d1.index) & set(d2.index))
    common = [d for d in common if nevents.get(d, 0) >= 15]
    r = np.corrcoef((-d1[common]).values, (-d2[common]).values)[0, 1]
    print("\n" + "=" * 72)
    print("VALIDATION — split-half skill stability (2018-21 vs 2022-26)")
    print("=" * 72)
    print(f"  Pearson r over {len(common)} drivers w/ >=15 events each: {r:.3f}")
    print(f"  (high r means skill is a stable driver property across different cars/eras)")

    # ---- Save ----
    out = drv_rating.reset_index(); out.columns = ["driver", "skill_rating"]
    out["driver_name"] = out["driver"].map(name_map)
    out["ci_lo"] = out["driver"].map(lo); out["ci_hi"] = out["driver"].map(hi)
    out["n_events"] = out["driver"].map(nevents)
    out.to_csv(PROCESSED_DIR / "driver_skill_ratings.csv", index=False)
    cdf["basis"] = "within_season"
    cdf.sort_values(["season", "rating"], ascending=[True, False]).to_csv(
        PROCESSED_DIR / "car_perf_ratings.csv", index=False)
    pd.DataFrame([{
        "n_rows": len(df), "n_drivers": design.nD, "n_team_seasons": design.nC,
        "driver_var_share": vd/(vd+vc), "car_var_share": vc/(vd+vc),
        "cov_driver_car": cov, "driver_var_share_incl_cov": vd/(vd+vc+2*cov),
        "split_half_skill_r": r, "n_boot": N_BOOT, "basis": "within_season_plugin",
    }]).to_csv(PROCESSED_DIR / "driver_car_decomp_summary.csv", index=False)
    print(f"\nSaved: driver_skill_ratings.csv, car_perf_ratings.csv, driver_car_decomp_summary.csv")


if __name__ == "__main__":
    main()
