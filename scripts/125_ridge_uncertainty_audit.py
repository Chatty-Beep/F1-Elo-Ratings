"""Audit uncertainty conventions for the script-75 driver decomposition.

The Bayesian intervals in script 82 and the event-bootstrap intervals in script
75 answer different questions.  This script puts three directly comparable
quantities on the same centred driver-contrast scale:

1. Conditional Bayesian posterior covariance, sigma^2 (X'X + Lambda)^-1.
2. Frequentist repeated-sampling covariance of the ridge/MAP estimator,
   sigma^2 A^-1 X'X A^-1, conditional on the fitted design and iid residuals.
3. The script-75 event bootstrap, which resamples whole qualifying weekends.

The optional parametric simulation checks (2) empirically.  It is a diagnostic,
not a calibration claim: neither iid-Gaussian calculation accounts for event
dependence, and the event bootstrap has its own target.

Saves data/interim/ridge_uncertainty_audit.csv.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import INTERIM_DIR


def load_75():
    path = Path(__file__).resolve().parent / "75_driver_car_decomposition.py"
    spec = importlib.util.spec_from_file_location("decomp75_uncertainty", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unscaled_design(df, design, penalties):
    """Build script 82's unscaled one-hot design plus its intercept."""
    nD, nV, nC, nE, p = design.nD, design.nV, design.nC, design.nE, design.p
    r = np.repeat(np.arange(len(df)), 4)
    c = np.empty(len(df) * 4, dtype=int)
    c[0::4] = df["driver"].map(design.di).values
    c[1::4] = nD + df["driver_season"].map(design.vi).values
    c[2::4] = nD + nV + df["team_season"].map(design.ci).values
    c[3::4] = nD + nV + nC + df["event"].map(design.ei).values
    x = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(df), p))
    xb = sparse.hstack([x, sparse.csr_matrix(np.ones((len(df), 1)))]).toarray()

    lam = np.empty(p + 1)
    lam[:nD] = penalties["driver"]
    lam[nD:nD + nV] = penalties["dev"]
    lam[nD + nV:nD + nV + nC] = penalties["car"]
    lam[nD + nV + nC:p] = penalties["event"]
    lam[p] = 1e-6
    return xb, lam


def centred_driver_widths(cov, n_drivers):
    c = np.eye(n_drivers) - np.ones((n_drivers, n_drivers)) / n_drivers
    v = np.diag(c @ cov[:n_drivers, :n_drivers] @ c.T)
    return 2 * 1.96 * np.sqrt(np.clip(v, 0, None))


def event_bootstrap_widths(df, design, n_boot, n_jobs, seed):
    """Reproduce script 75's event resampling, retaining only driver effects."""
    ev_rows = {e: g.index.values for e, g in df.groupby("event")}
    seeds = np.arange(seed, seed + n_boot)
    boots = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_event_boot_once)(int(s), df, design, ev_rows) for s in seeds
    )
    bmat = pd.DataFrame(boots)
    return (-bmat).quantile(0.975) - (-bmat).quantile(0.025)


def _event_boot_once(seed, df, design, ev_rows):
    rng = np.random.default_rng(seed)
    events = list(ev_rows)
    pick = rng.choice(len(events), len(events), replace=True)
    idx = np.concatenate([ev_rows[events[k]] for k in pick])
    drv, _ = design.fit(df.iloc[idx])
    return drv


def parametric_widths(xb, a_inv, mu, sigma, n_drivers, n_sim, seed):
    """Empirical check of the ridge sampling covariance under its iid model."""
    rng = np.random.default_rng(seed)
    y_hat = xb @ mu
    c = np.eye(n_drivers) - np.ones((n_drivers, n_drivers)) / n_drivers
    out = np.empty((n_sim, n_drivers))
    xt = xb.T
    for i in range(n_sim):
        beta = a_inv @ (xt @ (y_hat + rng.normal(0, sigma, len(y_hat))))
        out[i] = -(c @ beta[:n_drivers])
    return pd.DataFrame(out).quantile(0.975) - pd.DataFrame(out).quantile(0.025)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-event-bootstrap", type=int, default=1000)
    ap.add_argument("--n-parametric", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=12501)
    args = ap.parse_args()

    s75 = load_75()
    df = s75.load_quali_gaps().reset_index(drop=True)
    de = s75.Design(df)
    xb, lam = unscaled_design(df, de, s75.LAM)
    xtx = xb.T @ xb
    a_inv = np.linalg.inv(xtx + np.diag(lam))
    y = df["gap"].to_numpy()
    mu = a_inv @ (xb.T @ y)
    resid = y - xb @ mu
    sigma2 = float(resid @ resid) / (len(y) - np.trace(xb @ a_inv @ xb.T))

    posterior = centred_driver_widths(sigma2 * a_inv, de.nD)
    sampling = centred_driver_widths(sigma2 * (a_inv @ xtx @ a_inv), de.nD)
    parametric = parametric_widths(
        xb, a_inv, mu, np.sqrt(sigma2), de.nD, args.n_parametric, args.seed
    )
    event_boot = event_bootstrap_widths(
        df, de, args.n_event_bootstrap, args.n_jobs, args.seed + 1
    ).reindex(de.drivers).to_numpy()

    rows = []
    for method, widths in [
        ("bayesian_posterior_iid", posterior),
        ("ridge_sampling_iid_analytic", sampling),
        ("ridge_sampling_iid_parametric", parametric),
        ("event_bootstrap", event_boot),
    ]:
        rows.append({
            "method": method,
            "n_drivers": de.nD,
            "mean_95_ci_width": float(np.mean(widths)),
            "median_95_ci_width": float(np.median(widths)),
            "min_95_ci_width": float(np.min(widths)),
            "max_95_ci_width": float(np.max(widths)),
            "sigma_resid": float(np.sqrt(sigma2)),
            "n_event_bootstrap": args.n_event_bootstrap,
            "n_parametric": args.n_parametric,
            "seed": args.seed,
        })
    result = pd.DataFrame(rows)
    out = INTERIM_DIR / "ridge_uncertainty_audit.csv"
    result.to_csv(out, index=False)
    print(result[["method", "mean_95_ci_width", "median_95_ci_width"]].to_string(index=False))
    print(f"Residual sigma: {np.sqrt(sigma2):.6f}; saved: {out}")


if __name__ == "__main__":
    main()
