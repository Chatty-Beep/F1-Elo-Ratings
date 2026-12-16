"""Conditional Gaussian posterior for the driver/car decomposition.

The ridge decomposition in script 75 is the MAP estimate of a Gaussian-prior
linear model. This script calculates its conditional posterior without MCMC.

Driver effects are reported as contrasts with the driver field mean. Car means
and car standard deviations are reported only as row-weighted within-season
contrasts: a per-season mean car level is a likelihood-null direction and is
reported separately as prior-driven uncertainty.

These conditional Gaussian intervals and script 75's event-bootstrap intervals
answer different questions. Their agreement is not assumed, and neither should
be described as calibrated without a dedicated coverage study.

Saves data/processed/bayesian_driver_ratings.csv and bayesian_car_ratings.csv.
"""
import importlib.util
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import PROCESSED_DIR

_s = importlib.util.spec_from_file_location(
    "decomp75", Path(__file__).resolve().parent / "75_driver_car_decomposition.py")
d75 = importlib.util.module_from_spec(_s); sys.modules["decomp75"] = d75
_s.loader.exec_module(d75)


def within_season_car_projection(cars, df):
    """Project car effects onto row-weighted within-season contrasts.

    The matching projection must be applied to posterior covariance as well as
    posterior means; otherwise a reported SD includes the unidentified,
    prior-driven season mean.
    """
    cars = pd.Index(cars)
    row_weight = df["team_season"].value_counts().reindex(cars).to_numpy(dtype=float)
    seasons = cars.str.rsplit("|", n=1).str[-1].astype(int).to_numpy()
    proj = np.zeros((len(cars), len(cars)))
    weights = {}
    for season in sorted(np.unique(seasons)):
        ix = np.flatnonzero(seasons == season)
        w = row_weight[ix] / row_weight[ix].sum()
        proj[np.ix_(ix, ix)] = np.eye(len(ix)) - np.ones((len(ix), 1)) @ w[None, :]
        weights[int(season)] = (ix, w)
    return proj, seasons, weights


def main():
    df = d75.load_quali_gaps()
    de = d75.Design(df)   # gives the column universe + per-group lambdas

    # Build UNSCALED one-hot design + an unpenalised intercept column.
    nD, nV, nC, nE, p = de.nD, de.nV, de.nC, de.nE, de.p
    r = np.repeat(np.arange(len(df)), 4)
    c = np.empty(len(df) * 4, dtype=int)
    c[0::4] = df["driver"].map(de.di).values
    c[1::4] = nD + df["driver_season"].map(de.vi).values
    c[2::4] = nD + nV + df["team_season"].map(de.ci).values
    c[3::4] = nD + nV + nC + df["event"].map(de.ei).values
    X = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(df), p))
    ones = sparse.csr_matrix(np.ones((len(df), 1)))
    Xb = sparse.hstack([X, ones]).tocsr()           # last col = intercept
    y = df["gap"].values

    # Per-group prior precision Λ (intercept ~ unpenalised)
    lam = np.empty(p + 1)
    lam[:nD] = d75.LAM["driver"]
    lam[nD:nD + nV] = d75.LAM["dev"]
    lam[nD + nV:nD + nV + nC] = d75.LAM["car"]
    lam[nD + nV + nC:p] = d75.LAM["event"]
    lam[p] = 1e-6

    XtX = (Xb.T @ Xb).toarray()
    A = XtX + np.diag(lam)
    Ainv = np.linalg.inv(A)
    mu = Ainv @ (Xb.T @ y)
    resid = y - Xb @ mu
    sigma2 = float(resid @ resid) / (len(y) - np.trace(Xb @ Ainv @ Xb.T))  # eff-df adj
    cov = sigma2 * Ainv
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))

    drivers, cars = de.drivers, de.cars
    name_map = df.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    nevents = df.groupby("driver").size()

    # Driver effects (flip sign: higher = faster), centred to mean 0.
    # The marginal posterior SD contains the unidentified global level. The
    # meaningful quantity is a contrast with the driver field mean, where the
    # level cancels: Cov = C Sigma_dd C^T. Compare its conditional Gaussian
    # interval with the event-bootstrap interval; their assumptions differ.
    d_mu = -(mu[:nD] - mu[:nD].mean())
    C = np.eye(nD) - np.ones((nD, nD)) / nD
    Sdd_c = C @ cov[:nD, :nD] @ C.T
    d_sd = np.sqrt(np.clip(np.diag(Sdd_c), 0, None))
    drv = pd.DataFrame({"driver": drivers, "skill": d_mu, "sd": d_sd})
    drv["driver_name"] = drv["driver"].map(name_map)
    drv["lo"] = drv["skill"] - 1.96 * drv["sd"]
    drv["hi"] = drv["skill"] + 1.96 * drv["sd"]
    drv = drv.sort_values("skill", ascending=False).reset_index(drop=True)

    print("=" * 72)
    print("BAYESIAN driver skill (posterior mean ± 95% credible interval)")
    print("=" * 72)
    for r_ in drv.head(12).itertuples():
        print(f"  {r_.driver:4s} {str(r_.driver_name)[:20]:20s} "
              f"{r_.skill*100:+.3f}%  [{r_.lo*100:+.3f}, {r_.hi*100:+.3f}]")

    # Cross-check vs bootstrap CIs from script 75
    boot = pd.read_csv(PROCESSED_DIR / "driver_skill_ratings.csv")
    cmp = drv.merge(boot[["driver", "skill_rating", "ci_lo", "ci_hi"]], on="driver")
    r_mu = np.corrcoef(cmp["skill"], cmp["skill_rating"])[0, 1]
    w_bayes = (cmp["hi"] - cmp["lo"]).mean()
    w_boot = (cmp["ci_hi"] - cmp["ci_lo"]).mean()
    print(f"\n  Bayesian vs bootstrap point estimates: r = {r_mu:.3f}")
    print(f"  mean CI width: Bayesian {w_bayes*100:.3f}%, bootstrap {w_boot*100:.3f}%")
    print("  (conditional Gaussian and event-bootstrap intervals use different assumptions;")
    print("   investigate a material width difference before treating either as calibrated.)")

    # Car means and their covariance must use the same within-season contrast
    # basis. Raw marginal SDs include the prior-driven season-level null space.
    raw_car_mu = mu[nD + nV:nD + nV + nC]
    Scc = cov[nD + nV:nD + nV + nC, nD + nV:nD + nV + nC]
    Pcar, car_season, season_weights = within_season_car_projection(cars, df)
    c_mu = -(Pcar @ raw_car_mu)
    Scc_contrast = Pcar @ Scc @ Pcar.T
    c_sd = np.sqrt(np.clip(np.diag(Scc_contrast), 0, None))
    car = pd.DataFrame({"team_season": cars, "rating": c_mu, "sd": c_sd})
    car["team"] = car["team_season"].str.split("|").str[0]
    car["season"] = car["team_season"].str.split("|").str[1].astype(int)
    car["basis"] = "within_season_posterior_contrast"

    # This season mean is a likelihood-null direction, hence prior-driven.
    mean_sds = {}
    for season, (ix, w) in season_weights.items():
        mean_sds[int(season)] = float(np.sqrt(w @ Scc[np.ix_(ix, ix)] @ w))
    print("\n  Posterior SD of row-weighted season mean car effect (prior-driven):")
    print("  " + ", ".join(f"{s}: {v*100:.3f}%" for s, v in mean_sds.items()))
    car["season_mean_posterior_sd"] = car["season"].map(mean_sds)

    # Car effects + posterior SD on the identified within-season basis.
    # lineup stability proxy: how many distinct teams each of a team-season's
    # drivers ever drove for (more teams means better-identified, tighter posterior)
    drv_team_count = df.groupby("driver")["team"].nunique()
    ds = df.groupby("team_season")["driver"].apply(
        lambda s: drv_team_count.reindex(s.unique()).mean())
    car["driver_team_spread"] = car["team_season"].map(ds)
    rho = car[["sd", "driver_team_spread"]].corr(method="spearman").iloc[0, 1]
    print("\n" + "=" * 72)
    print("CAR within-season contrast posterior width vs lineup mobility")
    print("=" * 72)
    print(f"  Spearman(car posterior SD, drivers' team-mobility) = {rho:.3f}")
    print("  (descriptive only: this conditional posterior is not a calibrated interval.)")
    wide = car.sort_values("sd", ascending=False).head(5)
    print("  Widest (least-identified) car posteriors:")
    for r_ in wide.itertuples():
        print(f"    {r_.team:18s} {r_.season}  rating {r_.rating*100:+.2f}  SD {r_.sd*100:.2f}")

    drv.to_csv(PROCESSED_DIR / "bayesian_driver_ratings.csv", index=False)
    car.to_csv(PROCESSED_DIR / "bayesian_car_ratings.csv", index=False)
    print(f"\nSaved: bayesian_driver_ratings.csv, bayesian_car_ratings.csv")


if __name__ == "__main__":
    main()
