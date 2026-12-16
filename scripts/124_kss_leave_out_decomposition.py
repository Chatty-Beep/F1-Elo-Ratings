"""
Script 124 — KSS leave-out correction for the driver-vs-car variance split.

The project quotes "car ~74-80% / driver ~20-26%" of qualifying-pace variance
(script 75, ridge two-way effects on gap-to-pole). Plug-in variance components
of estimated fixed effects are biased upward by estimation noise, and with thin
mobility the bias can be large (Andrews, Gill, Schank & Upward 2008). Kline,
Saggio & Solvsten (2020, Econometrica; "KSS") give the leave-out estimator that
is unbiased under unrestricted heteroskedasticity:

    theta        = beta' A beta                       (a quadratic form)
    plug-in      = beta_hat' A beta_hat
    E[plug-in]   = theta + sum_i B_ii sigma_i^2,  B_ii = x_i' S^-1 A S^-1 x_i
    KSS          = plug-in - sum_i B_ii sigma_hat_i^2
    sigma_hat_i^2 = y_i (y_i - x_i' beta_hat_{-i})   (leave-one-out, unbiased)

so no per-observation variance has to be *known* — the leave-out product
estimates it. Requires P_ii < 1 for every observation (the leave-one-out
connected set). A cluster version leaves out whole blocks g and uses
sum_g r_g' B_g y_g with r_g = (I - P_gg)^-1 e_g; it needs every block
leverage eigenvalue < 1, which is where sparse graphs bite.

Model (OLS, the AKM analogue of script 75 without its shrunk per-season term):
    gap[i] = alpha[driver(i)] + psi[team-season(i)] + gamma[event(i)] + eps[i]

IDENTIFICATION NOTE (matters for the estimand). Team-season car effects and
event effects are collinear at the season level: every row of season s carries
exactly one car of season s and one event of season s, so psi can be shifted
by +k and gamma by -k season by season. The two-way design is rank-deficient
by (#seasons - 1) beyond the usual level normalisations. Script 75's ridge
resolves this silently (the min-penalty split puts most of each season's field
compression into the CAR effects). Here car effects are normalised per season
(one reference car per season) and every variance component is defined on
WITHIN-SEASON-CENTRED row-level effects, which is the identified quantity.

Outputs (data/processed/):
    kss_variance_decomposition.csv   point estimates + Bayesian-bootstrap CIs
    kss_leverage_diagnostics.csv     leave-out connected sets and leverage
    kss_simulation_check.csv         bias of plug-in vs KSS on this exact graph
    kss_per_season.csv               the split season by season, with KSS CIs —
                                     the pooled figure is a row-weighted average
                                     dominated by high-field-spread seasons
    kss_spec_sensitivity.csv         season window / trimming / standardisation

Leave-out schemes reported:
    loo_obs    leave one observation out (independent heteroskedastic errors)
    loo_pair   leave one (car, event) teammate pair out (shared car-event shock)
    loo_match  leave one driver-team-season spell out (serial correlation within
               a spell); pruned to the leave-match-out connected set
    loo_match_strict  same, additionally dropping spells with block leverage
               >= 0.9 (the near-singular failure mode)

Intervals: Bayesian bootstrap over events (Dirichlet weights, Rubin 1981) —
every event keeps positive weight so the graph never disconnects inside a
replicate; KSS is applied to the weighted problem in each replicate.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import importlib.util
import sys
import time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.config import PROCESSED_DIR

_s = importlib.util.spec_from_file_location(
    "decomp75", Path(__file__).resolve().parent / "75_driver_car_decomposition.py")
d75 = importlib.util.module_from_spec(_s); sys.modules["decomp75"] = d75
_s.loader.exec_module(d75)

N_BOOT = int(os.environ.get("KSS_N_BOOT", "4000"))
N_SIM = int(os.environ.get("KSS_N_SIM", "400"))
N_BOOT_SEASON = int(os.environ.get("KSS_N_BOOT_SEASON", "1000"))
CHUNK = 25
N_JOBS = max(1, (os.cpu_count() or 4) - 2)
LEV_TOL = 1e-6
SEED = 20260911
COMPONENTS = ["var_driver", "var_car", "cov_driver_car", "var_driver_global"]


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------
class TwoWay:
    """Full-rank OLS design: driver FE + team-season FE + event FE.

    Reference columns dropped: one driver (global level) and one car PER
    SEASON (season-level car/event indeterminacy). Driver columns come first.
    """
    def __init__(self, df):
        self.drivers = sorted(df["driver"].unique())
        self.cars = sorted(df["team_season"].unique())
        self.events = sorted(df["event"].unique())
        di = {d: i for i, d in enumerate(self.drivers)}
        ci = {c: i for i, c in enumerate(self.cars)}
        ei = {e: i for i, e in enumerate(self.events)}
        self.d = df["driver"].map(di).to_numpy()
        self.c = df["team_season"].map(ci).to_numpy()
        self.e = df["event"].map(ei).to_numpy()
        self.season = df["season"].to_numpy()
        n, nD, nC, nE = len(df), len(di), len(ci), len(ei)
        self.n, self.nD, self.nC, self.nE = n, nD, nC, nE

        ref_driver = np.bincount(self.d, minlength=nD).argmax()
        car_season = np.array([int(c.split("|")[1]) for c in self.cars])
        car_counts = np.bincount(self.c, minlength=nC)
        ref_cars = set()
        for s in np.unique(car_season):
            idx = np.where(car_season == s)[0]
            ref_cars.add(int(idx[car_counts[idx].argmax()]))
        keep_d = np.array([i != ref_driver for i in range(nD)])
        keep_c = np.array([i not in ref_cars for i in range(nC)])
        self.colD = np.full(nD, -1); self.colD[keep_d] = np.arange(keep_d.sum())
        self.nDk = int(keep_d.sum())
        self.colC = np.full(nC, -1); self.colC[keep_c] = self.nDk + np.arange(keep_c.sum())
        off = self.nDk + int(keep_c.sum())
        self.colE = off + np.arange(nE)
        self.p = off + nE

        X = np.zeros((n, self.p))
        cd = self.colD[self.d]; m = cd >= 0; X[np.where(m)[0], cd[m]] = 1.0
        cc = self.colC[self.c]; m = cc >= 0; X[np.where(m)[0], cc[m]] = 1.0
        X[np.arange(n), self.colE[self.e]] = 1.0
        self.X = X
        self.cd, self.cc = cd, cc
        self.season_blocks = [self.season == s for s in np.unique(self.season)]

    def quad_forms(self, w=None):
        """p x p matrices A such that beta' A beta is the w-weighted row-level
        variance (within-season-centred) of: driver effects, car effects,
        their covariance; plus the globally-centred driver variance."""
        n, p = self.n, self.p
        w = np.ones(n) if w is None else w
        W = w.sum()
        cd, cc = self.cd, self.cc

        def cross(ca, cb, blocks):
            M = np.zeros((p, p))
            m = (ca >= 0) & (cb >= 0)
            np.add.at(M, (ca[m], cb[m]), w[m])
            for blk in blocks:
                wa = np.zeros(p); wb = np.zeros(p)
                ma = blk & (ca >= 0); mb = blk & (cb >= 0)
                np.add.at(wa, ca[ma], w[ma]); np.add.at(wb, cb[mb], w[mb])
                M -= np.outer(wa, wb) / w[blk].sum()
            return M / W

        A_d = cross(cd, cd, self.season_blocks)
        A_c = cross(cc, cc, self.season_blocks)
        A_dc = cross(cd, cc, self.season_blocks)
        A_dg = cross(cd, cd, [np.ones(n, bool)])
        return [A_d, A_c, (A_dc + A_dc.T) / 2, A_dg]

    def row_effects(self, beta):
        alpha = np.where(self.cd >= 0, beta[np.maximum(self.cd, 0)], 0.0)
        psi = np.where(self.cc >= 0, beta[np.maximum(self.cc, 0)], 0.0)
        return alpha, psi


# --------------------------------------------------------------------------
# KSS estimator
# --------------------------------------------------------------------------
def kss(X, y, w, A_list, clusters=None):
    """Plug-in and leave-out-corrected quadratic forms for the weighted model.

    clusters: None (leave one observation out) or a list of row-index arrays
    (leave one cluster out). Returns (plug, corrected, P_ii, beta, resid).
    """
    sw = np.sqrt(w)
    Xt = X * sw[:, None]; yt = y * sw
    S = Xt.T @ Xt
    Sinv = np.linalg.inv(S)
    beta = Sinv @ (Xt.T @ yt)
    e = yt - Xt @ beta
    Wt = Xt @ Sinv                                   # n x p
    P = np.einsum("ij,ij->i", Wt, Xt)
    plug = np.array([beta @ A @ beta for A in A_list])
    bias = np.zeros(len(A_list))
    if clusters is None:
        r = e / (1.0 - P)                            # leave-one-out residual
        sig = yt * r                                 # unbiased sigma_i^2
        for k, A in enumerate(A_list):
            B = np.einsum("ij,ij->i", Wt @ A, Wt)
            bias[k] = B @ sig
    else:
        WA = [Wt @ A for A in A_list]
        for idx in clusters:
            Wg, Xg = Wt[idx], Xt[idx]
            Pg = Wg @ Xg.T
            rg = np.linalg.solve(np.eye(len(idx)) - Pg, e[idx])
            yg = yt[idx]
            for k in range(len(A_list)):
                Bg = WA[k][idx] @ Wg.T
                bias[k] += rg @ Bg @ yg
    return plug, plug - bias, P, beta, e


def shares(v):
    """v = [var_driver, var_car, cov, var_driver_global] -> derived shares."""
    vd, vc, cv = v[..., 0], v[..., 1], v[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"share_driver": vd / (vd + vc),
                "share_driver_incl_cov": vd / (vd + vc + 2 * cv)}


# --------------------------------------------------------------------------
# Leave-out connected sets
# --------------------------------------------------------------------------
def largest_component(df):
    D = pd.Categorical(df["driver"]); C = pd.Categorical(df["team_season"])
    dc, cc = D.codes.astype(np.int64), C.codes.astype(np.int64)
    nD, nC = len(D.categories), len(C.categories)
    A = coo_matrix((np.ones(len(df)), (dc, nD + cc)), shape=(nD + nC, nD + nC))
    ncomp, lab = connected_components(A + A.T, directed=False)
    if ncomp == 1:
        return df, 0
    big = np.bincount(lab).argmax()
    keep = lab[dc] == big
    return df[keep].reset_index(drop=True), int((~keep).sum())


def prune(df, cluster_key=None, tol=LEV_TOL):
    """Iteratively drop observations / clusters whose leave-out is not
    estimable (leverage >= 1 - tol), keeping the largest connected component.
    Returns (df, dropped_labels, rows_dropped_by_disconnection)."""
    dropped, cc_rows = [], 0
    while True:
        df, k = largest_component(df); cc_rows += k
        tw = TwoWay(df); X = tw.X; S = X.T @ X
        if np.linalg.matrix_rank(S) < X.shape[1]:
            raise RuntimeError("design rank-deficient after pruning")
        Wt = X @ np.linalg.inv(S)
        if cluster_key is None:
            P = np.einsum("ij,ij->i", Wt, X)
            bad = np.where(P >= 1 - tol)[0]
            if len(bad) == 0:
                return df, dropped, cc_rows
            dropped += [f"{r.driver}|{r.team_season}|{r.event}" for r in df.iloc[bad].itertuples()]
            df = df.drop(df.index[bad]).reset_index(drop=True)
        else:
            bad = [g for g, idx in df.groupby(cluster_key).indices.items()
                   if np.linalg.eigvalsh(Wt[idx] @ X[idx].T).max() >= 1 - tol]
            if not bad:
                return df, dropped, cc_rows
            dropped += list(bad)
            df = df[~df[cluster_key].isin(bad)].reset_index(drop=True)


def block_leverage(tw, cluster_idx):
    X = tw.X; Wt = X @ np.linalg.inv(X.T @ X)
    return np.array([np.linalg.eigvalsh(Wt[idx] @ X[idx].T).max() for idx in cluster_idx])


def block_contrib(tw, y, cluster_idx, A):
    """Per-cluster contribution r_g' B_g y_g to the bias term of one quadratic form."""
    X = tw.X; Sinv = np.linalg.inv(X.T @ X)
    beta = Sinv @ (X.T @ y); e = y - X @ beta; Wt = X @ Sinv; WA = Wt @ A
    out = []
    for idx in cluster_idx:
        Wg = Wt[idx]
        rg = np.linalg.solve(np.eye(len(idx)) - Wg @ X[idx].T, e[idx])
        out.append(rg @ (WA[idx] @ Wg.T) @ y[idx])
    return np.array(out)


def centred(point, reps):
    """95% interval re-centred on the point estimate: point + (q - mean of reps).
    Needed because Dirichlet-weighted replicates have higher leverage than the
    unweighted design, which shifts the plug-in (and the size of the bias term)."""
    q = np.nanpercentile(reps, [2.5, 97.5])
    return point + (q - np.nanmean(reps))


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------
def _boot_chunk(seed, tw, y, cluster_idx, n_rep):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        w = rng.dirichlet(np.ones(tw.nE))[tw.e] * tw.nE
        plug, corr, *_ = kss(tw.X, y, w, tw.quad_forms(w), cluster_idx)
        out.append(np.concatenate([plug, corr]))
    return np.array(out)


def bootstrap(tw, y, cluster_idx, n_boot, seed):
    chunks = [(seed + 1000 * i, min(CHUNK, n_boot - i * CHUNK))
              for i in range((n_boot + CHUNK - 1) // CHUNK)]
    res = Parallel(n_jobs=N_JOBS, prefer="processes")(
        delayed(_boot_chunk)(s, tw, y, cluster_idx, k) for s, k in chunks)
    return np.vstack(res)                             # n_boot x 8 (plug 4, kss 4)


def _sim_chunk(seed, tw, y, match_idx, n_sim, mode):
    """Simulate from the fitted model on the SAME design and re-estimate.

    mode 'null_indep': driver effects set to zero, independent wild errors.
    mode 'real_indep': fitted effects, independent wild (Rademacher) errors.
    mode 'real_cluster': fitted effects, one Rademacher sign per match so the
    within-spell residual correlation pattern is preserved.
    Returns (truth, rows of [plug(4), kss_obs(4), kss_match(4)]).
    """
    rng = np.random.default_rng(seed)
    X = tw.X; S = X.T @ X; Sinv = np.linalg.inv(S)
    beta = Sinv @ (X.T @ y); e = y - X @ beta
    P = np.einsum("ij,jk,ik->i", X, Sinv, X)
    e_sc = e / np.sqrt(1 - P)                          # HC2-scaled residuals
    b0 = beta.copy()
    if mode == "null_indep":
        b0[:tw.nDk] = 0.0
    A = tw.quad_forms(None)
    truth = np.array([b0 @ a @ b0 for a in A])
    mu = X @ b0
    match_of_row = np.empty(tw.n, dtype=int)
    for g, idx in enumerate(match_idx):
        match_of_row[idx] = g
    ones = np.ones(tw.n)
    out = []
    for _ in range(n_sim):
        if mode == "real_cluster":
            sgn = rng.choice([-1.0, 1.0], size=len(match_idx))[match_of_row]
        else:
            sgn = rng.choice([-1.0, 1.0], size=tw.n)
        ys = mu + e_sc * sgn
        plug, k_obs, *_ = kss(X, ys, ones, A, None)
        _, k_match, *_ = kss(X, ys, ones, A, match_idx)
        out.append(np.concatenate([plug, k_obs, k_match]))
    return truth, np.array(out)


def simulate(tw, y, match_idx, mode, n_sim, seed):
    chunks = [(seed + 7919 * i, min(CHUNK, n_sim - i * CHUNK))
              for i in range((n_sim + CHUNK - 1) // CHUNK)]
    res = Parallel(n_jobs=N_JOBS, prefer="processes")(
        delayed(_sim_chunk)(s, tw, y, match_idx, k, mode) for s, k in chunks)
    return res[0][0], np.vstack([r[1] for r in res])


# --------------------------------------------------------------------------
# Cross-checks
# --------------------------------------------------------------------------
def split_sample(df):
    """Odd/even-event split: E[a_odd * a_even] = a^2 under independence across
    events, so the cross-product is an unbiased variance estimate that does
    not rely on the leverage machinery at all."""
    ev = sorted(df["event"].unique()); odd = set(ev[0::2])
    halves = [df[df["event"].isin(odd)], df[~df["event"].isin(odd)]]
    fits = []
    for h in halves:
        h, _ = largest_component(h.reset_index(drop=True))
        tw = TwoWay(h)
        beta = np.linalg.lstsq(tw.X, h["gap"].to_numpy(), rcond=None)[0]
        alpha = pd.Series({drv: (beta[tw.colD[i]] if tw.colD[i] >= 0 else 0.0)
                           for i, drv in enumerate(tw.drivers)})
        psi = pd.Series({car: (beta[tw.colC[i]] if tw.colC[i] >= 0 else 0.0)
                         for i, car in enumerate(tw.cars)})
        fits.append((alpha, psi))
    (a1, p1), (a2, p2) = fits
    m = (df["driver"].isin(a1.index) & df["driver"].isin(a2.index)
         & df["team_season"].isin(p1.index) & df["team_season"].isin(p2.index))
    sub = df[m]
    ws = lambda v: v - v.groupby(sub["season"]).transform("mean")
    A1, A2 = ws(sub["driver"].map(a1)), ws(sub["driver"].map(a2))
    C1, C2 = ws(sub["team_season"].map(p1)), ws(sub["team_season"].map(p2))
    return {"var_driver": float((A1 * A2).mean()), "var_car": float((C1 * C2).mean()),
            "cov_driver_car": float(((A1 * C2).mean() + (A2 * C1).mean()) / 2),
            "n_rows": int(m.sum())}


def season_forms(tw, s, w=None):
    """Quadratic forms for the w-weighted row variance of driver / car effects
    (and their covariance) WITHIN one season s only."""
    w = np.ones(tw.n) if w is None else w
    blk = tw.season == s
    ws = np.where(blk, w, 0.0); Ws = ws.sum(); p = tw.p

    def cross(ca, cb):
        M = np.zeros((p, p)); m = blk & (ca >= 0) & (cb >= 0)
        np.add.at(M, (ca[m], cb[m]), ws[m])
        wa = np.zeros(p); wb = np.zeros(p)
        ma = blk & (ca >= 0); mb = blk & (cb >= 0)
        np.add.at(wa, ca[ma], ws[ma]); np.add.at(wb, cb[mb], ws[mb])
        return (M - np.outer(wa, wb) / Ws) / Ws

    A_d, A_c, A_dc = cross(tw.cd, tw.cd), cross(tw.cc, tw.cc), cross(tw.cd, tw.cc)
    return [A_d, A_c, (A_dc + A_dc.T) / 2]


def _season_boot_chunk(seed, tw, y, seasons, n_rep):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n_rep):
        w = rng.dirichlet(np.ones(tw.nE))[tw.e] * tw.nE
        A = [a for s in seasons for a in season_forms(tw, s, w)]
        plug, corr, *_ = kss(tw.X, y, w, A, None)
        out.append(np.concatenate([plug, corr]))
    return np.array(out)


def point_shares(df):
    """Observation-level plug-in / KSS / split-sample driver shares for one
    specification (point estimates only; used for the sensitivity table)."""
    df = df.reset_index(drop=True)
    sdf, _, _ = prune(df, None)
    tw = TwoWay(sdf); y = sdf["gap"].to_numpy()
    plug, corr, *_ = kss(tw.X, y, np.ones(tw.n), tw.quad_forms(None), None)
    ss = split_sample(sdf)
    return {"n_rows": tw.n, "share_plugin": shares(plug)["share_driver"], "share_kss": shares(corr)["share_driver"],
            "share_split": ss["var_driver"] / (ss["var_driver"] + ss["var_car"]),
            "var_driver_kss": corr[0], "var_car_kss": corr[1], "cov_kss": corr[2]}


def ridge75_basis(df):
    """Script 75's saved ridge effects, on its own basis and within-season."""
    drv = pd.read_csv(PROCESSED_DIR / "driver_skill_ratings.csv").set_index("driver")["skill_rating"]
    car = pd.read_csv(PROCESSED_DIR / "car_perf_ratings.csv").set_index("team_season")["rating"]
    a = -df["driver"].map(drv); c = -df["team_season"].map(car)
    a_ws = a - a.groupby(df["season"]).transform("mean")
    c_ws = c - c.groupby(df["season"]).transform("mean")
    return {"var_driver_raw": a.var(ddof=0), "var_car_raw": c.var(ddof=0),
            "var_driver": a_ws.var(ddof=0), "var_car": c_ws.var(ddof=0),
            "cov_driver_car": float((a_ws * c_ws).mean())}


# --------------------------------------------------------------------------
def fmt_row(label, v, ci=None):
    sh = shares(v)
    s = (f"  {label:34s} var_d {v[0]*1e6:7.3f}  var_c {v[1]*1e6:7.3f}  cov {v[2]*1e6:+7.3f}"
         f"  | driver share {sh['share_driver']*100:5.1f}%  (incl cov {sh['share_driver_incl_cov']*100:5.1f}%)")
    if ci is not None:
        s += f"  CI share [{ci[0]*100:.1f}, {ci[1]*100:.1f}]"
    return s


def main():
    t0 = time.time()
    df = d75.load_quali_gaps().reset_index(drop=True)
    df["match"] = df["driver"] + "|" + df["team_season"]
    df["car_event"] = df["team_season"] + "#" + df["event"]
    print(f"Loaded {len(df)} rows | {df.driver.nunique()} drivers, {df.team_season.nunique()} "
          f"team-seasons, {df.event.nunique()} events, {df.match.nunique()} spells | N_JOBS={N_JOBS}")

    # ---- Script 75 basis --------------------------------------------------
    r75 = ridge75_basis(df)
    print("\n" + "=" * 100)
    print("SCRIPT 75 (ridge) — as published vs within-season-centred (the identified basis)")
    print("=" * 100)
    print(f"  as published: var_d {r75['var_driver_raw']*1e6:.3f}  var_c {r75['var_car_raw']*1e6:.3f}"
          f"  -> driver share {r75['var_driver_raw']/(r75['var_driver_raw']+r75['var_car_raw'])*100:.1f}%")
    print(fmt_row("within-season centred", np.array([r75["var_driver"], r75["var_car"], r75["cov_driver_car"], np.nan])))

    # ---- Samples (leave-out connected sets) -----------------------------
    samples = {}
    s_obs, drop_obs, cc_obs = prune(df, None)
    samples["loo_obs"] = (s_obs, None, drop_obs, cc_obs)
    s_pair, drop_pair, cc_pair = prune(df, "car_event")
    samples["loo_pair"] = (s_pair, "car_event", drop_pair, cc_pair)
    s_match, drop_match, cc_match = prune(df, "match")
    samples["loo_match"] = (s_match, "match", drop_match, cc_match)
    s_ms, drop_ms, cc_ms = prune(df, "match", tol=0.1)
    samples["loo_match_strict"] = (s_ms, "match", drop_ms, cc_ms)

    print("\n" + "=" * 100)
    print("LEAVE-OUT CONNECTED SETS AND LEVERAGE")
    print("=" * 100)
    diag_rows, fitted = [], {}
    for name, (sdf, key, dropped, ccr) in samples.items():
        tw = TwoWay(sdf)
        cl = None if key is None else list(sdf.groupby(key).indices.values())
        X = tw.X; Sinv = np.linalg.inv(X.T @ X)
        P = np.einsum("ij,jk,ik->i", X, Sinv, X)
        lam = P if cl is None else block_leverage(tw, cl)
        n_units = tw.n if cl is None else len(cl)
        d = {"sample": name, "n_rows": tw.n, "n_drivers": tw.nD, "n_cars": tw.nC, "n_events": tw.nE,
             "p": tw.p, "n_units": n_units, "units_dropped": len(dropped), "rows_dropped_disconnect": ccr,
             "rows_kept_frac": tw.n / len(df), "max_leverage": float(lam.max()),
             "n_lev_ge_0.9": int((lam >= 0.9).sum()), "n_lev_ge_0.5": int((lam >= 0.5).sum()),
             "cond_S": float(np.linalg.cond(X.T @ X)),
             "max_amplification": float(1 / (1 - lam.max()))}
        diag_rows.append(d); fitted[name] = (tw, cl, lam)
        print(f"  {name:18s} rows {tw.n:5d} ({tw.n/len(df)*100:5.1f}%)  drivers {tw.nD:2d}  cars {tw.nC:2d}  "
              f"p {tw.p}  units {n_units:5d}  dropped {len(dropped):3d}  max lev {lam.max():.4f} "
              f"(amplification x{1/(1-lam.max()):.1f})  #>=0.9 {int((lam>=0.9).sum()):2d}  #>=0.5 {int((lam>=0.5).sum()):3d}")
        if dropped:
            print(f"      dropped: {', '.join(map(str, dropped[:20]))}{' ...' if len(dropped) > 20 else ''}")
    pd.DataFrame(diag_rows).to_csv(PROCESSED_DIR / "kss_leverage_diagnostics.csv", index=False)

    # ---- Point estimates + bootstrap ---------------------------------------
    print("\n" + "=" * 100)
    print(f"PLUG-IN vs KSS LEAVE-OUT  (units 1e-6 of squared gap-to-pole fraction; {N_BOOT} Bayesian-bootstrap reps)")
    print("=" * 100)
    out_rows = []
    boots = {}
    for si, (name, (tw, cl, lam)) in enumerate(fitted.items()):
        y = samples[name][0]["gap"].to_numpy()
        A_list = tw.quad_forms(None)
        plug, corr, P, beta, e = kss(tw.X, y, np.ones(tw.n), A_list, cl)
        sig2 = float((e @ e) / (tw.n - tw.p))
        print(f"\n[{name}]  residual var {sig2*1e6:.3f}  (sd {np.sqrt(sig2)*100:.3f}% of pole)")
        B = bootstrap(tw, y, cl, N_BOOT, SEED + 1000003 * si)
        boots[name] = B
        for est, v, cols in (("plugin", plug, slice(0, 4)), ("kss", corr, slice(4, 8))):
            Bv = B[:, cols]
            sh = shares(Bv)["share_driver"]
            ci = np.nanpercentile(sh, [2.5, 97.5])
            cci = centred(shares(v)["share_driver"], sh)
            print(fmt_row(est, v, ci) + f"  centred [{cci[0]*100:.1f}, {cci[1]*100:.1f}]  rep-mean {np.nanmean(sh)*100:.1f}")
            row = {"sample": name, "estimator": est, "n_rows": tw.n, "resid_var": sig2}
            for k, c in enumerate(COMPONENTS):
                lo, hi = np.percentile(Bv[:, k], [2.5, 97.5]); clo, chi = centred(v[k], Bv[:, k])
                row.update({c: v[k], f"{c}_lo": lo, f"{c}_hi": hi, f"{c}_clo": clo, f"{c}_chi": chi,
                            f"{c}_boot_mean": float(Bv[:, k].mean())})
            s0 = shares(v)
            for sk in ("share_driver", "share_driver_incl_cov"):
                bs = shares(Bv)[sk]; clo, chi = centred(s0[sk], bs)
                row.update({sk: s0[sk], f"{sk}_lo": np.nanpercentile(bs, 2.5), f"{sk}_hi": np.nanpercentile(bs, 97.5),
                            f"{sk}_clo": clo, f"{sk}_chi": chi,
                            f"{sk}_boot_mean": float(np.nanmean(bs)), f"{sk}_boot_sd": float(np.nanstd(bs))})
            out_rows.append(row)
        # bias as a fraction of the plug-in, and in share points (centred intervals)
        db = (B[:, 0] - B[:, 4]) / B[:, 0]; db_pt = (plug[0] - corr[0]) / plug[0]; db_ci = centred(db_pt, db)
        dsh = shares(B[:, 0:4])["share_driver"] - shares(B[:, 4:8])["share_driver"]
        dsh_pt = shares(plug)["share_driver"] - shares(corr)["share_driver"]; dsh_ci = centred(dsh_pt, dsh)
        print(f"  noise share of plug-in var_d: {db_pt*100:.1f}%  centred CI [{db_ci[0]*100:.1f}, {db_ci[1]*100:.1f}]   "
              f"var_c: {(plug[1]-corr[1])/plug[1]*100:.1f}%   "
              f"driver-share bias {dsh_pt*100:+.2f}pp  centred CI [{dsh_ci[0]*100:+.2f}, {dsh_ci[1]*100:+.2f}]  "
              f"boot sd {np.nanstd(dsh)*100:.2f}pp")
        out_rows[-1].update({"share_bias_pp": dsh_pt, "share_bias_clo": dsh_ci[0], "share_bias_chi": dsh_ci[1],
                             "var_driver_noise_frac": db_pt, "var_driver_noise_frac_clo": db_ci[0],
                             "var_driver_noise_frac_chi": db_ci[1]})
        if cl is not None:
            contrib = block_contrib(tw, y, cl, A_list[0])
            hi = lam >= 0.9
            print(f"  var_d bias term {contrib.sum()*1e6:+.3f}: from {int(hi.sum())} blocks with leverage>=0.9 "
                  f"{contrib[hi].sum()*1e6:+.3f} ({contrib[hi].sum()/contrib.sum()*100:.0f}% of it); "
                  f"largest single block {contrib[np.abs(contrib).argmax()]*1e6:+.3f}")
            out_rows[-1].update({"bias_frac_from_lev_ge_0.9": float(contrib[hi].sum() / contrib.sum()),
                                 "n_blocks_lev_ge_0.9": int(hi.sum())})

    # ---- Split-sample cross-check ------------------------------------------
    ss = split_sample(samples["loo_obs"][0])
    print("\n" + "=" * 100)
    print("SPLIT-SAMPLE CROSS-CHECK (odd vs even events; leverage-free unbiased estimator)")
    print("=" * 100)
    print(fmt_row(f"split-sample (n={ss['n_rows']})", np.array([ss["var_driver"], ss["var_car"], ss["cov_driver_car"], np.nan])))
    out_rows.append({"sample": "loo_obs", "estimator": "split_sample", "n_rows": ss["n_rows"],
                     "var_driver": ss["var_driver"], "var_car": ss["var_car"], "cov_driver_car": ss["cov_driver_car"],
                     **shares(np.array([ss["var_driver"], ss["var_car"], ss["cov_driver_car"], np.nan]))})
    out_rows.append({"sample": "script75_ridge", "estimator": "plugin_ridge_ws", "n_rows": len(df),
                     "var_driver": r75["var_driver"], "var_car": r75["var_car"], "cov_driver_car": r75["cov_driver_car"],
                     **shares(np.array([r75["var_driver"], r75["var_car"], r75["cov_driver_car"], np.nan]))})
    out_rows.append({"sample": "script75_ridge", "estimator": "plugin_ridge_published", "n_rows": len(df),
                     "var_driver": r75["var_driver_raw"], "var_car": r75["var_car_raw"], "cov_driver_car": np.nan,
                     "share_driver": r75["var_driver_raw"] / (r75["var_driver_raw"] + r75["var_car_raw"])})
    pd.DataFrame(out_rows).to_csv(PROCESSED_DIR / "kss_variance_decomposition.csv", index=False)

    # ---- Per-season decomposition (the pooled number is a weighting) --------
    print("\n" + "=" * 100)
    print(f"PER-SEASON SPLIT from the full-sample fit (obs-level KSS; {N_BOOT_SEASON} Bayesian-bootstrap reps)")
    print("=" * 100)
    tw, _, _ = fitted["loo_obs"]; y = samples["loo_obs"][0]["gap"].to_numpy()
    seasons = [int(s) for s in np.unique(tw.season)]
    A_all = [a for s in seasons for a in season_forms(tw, s)]
    plug_s, corr_s, *_ = kss(tw.X, y, np.ones(tw.n), A_all, None)
    chunks = [(SEED + 7 + 1000 * i, min(CHUNK, N_BOOT_SEASON - i * CHUNK))
              for i in range((N_BOOT_SEASON + CHUNK - 1) // CHUNK)]
    Bs = np.vstack(Parallel(n_jobs=N_JOBS, prefer="processes")(
        delayed(_season_boot_chunk)(sd, tw, y, seasons, k) for sd, k in chunks))
    nS = len(seasons); season_rows = []
    print(f"  {'season':6s} {'n':>4s} {'mean gap%':>9s}  {'var_d':>7s} {'var_c':>7s}  {'plug-in':>8s}  {'KSS share':>9s}  {'centred 95% CI':>16s}")
    for j, s in enumerate(seasons):
        pv, cv = plug_s[3*j:3*j+3], corr_s[3*j:3*j+3]
        rk = Bs[:, 3*nS + 3*j: 3*nS + 3*j + 3]
        sh_k = cv[0] / (cv[0] + cv[1]); reps = rk[:, 0] / (rk[:, 0] + rk[:, 1]); ci = centred(sh_k, reps)
        sh_p = pv[0] / (pv[0] + pv[1])
        m = tw.season == s
        print(f"  {s:6d} {int(m.sum()):4d} {y[m].mean()*100:9.2f}  {cv[0]*1e6:7.2f} {cv[1]*1e6:7.2f}  {sh_p*100:7.1f}%  "
              f"{sh_k*100:8.1f}%  [{ci[0]*100:5.1f}, {ci[1]*100:5.1f}]")
        season_rows.append({"season": s, "n_rows": int(m.sum()), "mean_gap": float(y[m].mean()),
                            "var_driver_plugin": pv[0], "var_car_plugin": pv[1], "share_driver_plugin": sh_p,
                            "var_driver_kss": cv[0], "var_car_kss": cv[1], "cov_kss": cv[2],
                            "share_driver_kss": sh_k, "share_driver_kss_clo": ci[0], "share_driver_kss_chi": ci[1],
                            "share_driver_kss_boot_sd": float(np.nanstd(reps))})
    sr = pd.DataFrame(season_rows); sr.to_csv(PROCESSED_DIR / "kss_per_season.csv", index=False)
    pooled = (sr.var_driver_kss * sr.n_rows).sum() / ((sr.var_driver_kss + sr.var_car_kss) * sr.n_rows).sum()
    print(f"  pooled (row-weighted) KSS share {pooled*100:.1f}%  vs  mean of per-season shares "
          f"{sr.share_driver_kss.mean()*100:.1f}%  (range {sr.share_driver_kss.min()*100:.1f}-{sr.share_driver_kss.max()*100:.1f})")

    # ---- Specification sensitivity (point estimates) ------------------------
    print("\n" + "=" * 100)
    print("SPECIFICATION SENSITIVITY (obs-level; driver share: plug-in / KSS / split-sample)")
    print("=" * 100)
    specs = [("baseline: MAX_GAP 7%, 2018-2026", df)]
    specs.append(("seasons 2019-2025 only", df[(df.season >= 2019) & (df.season <= 2025)]))
    specs.append(("seasons 2022-2025 only (one reg era)", df[(df.season >= 2022) & (df.season <= 2025)]))
    specs.append(("MAX_GAP 5%", df[df.gap <= 0.05]))
    tw0, _, _ = fitted["loo_obs"]; y0 = samples["loo_obs"][0]["gap"].to_numpy()
    e0 = y0 - tw0.X @ np.linalg.lstsq(tw0.X, y0, rcond=None)[0]
    specs.append((f"drop |OLS resid| > 2% ({int((np.abs(e0) > 0.02).sum())} rows)", samples["loo_obs"][0][np.abs(e0) <= 0.02]))
    dstd = df.copy(); dstd["gap"] = dstd["gap"] / dstd.groupby("season")["gap"].transform("std")
    specs.append(("gap standardised by season SD", dstd))
    sens_rows = []
    for label, sub in specs:
        r = point_shares(sub); sens_rows.append({"spec": label, **r})
        print(f"  {label:44s} n={r['n_rows']:4d}  plug-in {r['share_plugin']*100:5.1f}%  KSS {r['share_kss']*100:5.1f}%  "
              f"split-sample {r['share_split']*100:5.1f}%   (noise bias {(r['share_plugin']-r['share_kss'])*100:+.2f}pp)")
    pd.DataFrame(sens_rows).to_csv(PROCESSED_DIR / "kss_spec_sensitivity.csv", index=False)

    # ---- Simulation check on this exact graph ---------------------------
    print("\n" + "=" * 100)
    print(f"SIMULATION CHECK on the loo_match design ({N_SIM} sims each): does the correction recover the truth?")
    print("=" * 100)
    tw_m, cl_m, _ = fitted["loo_match"]
    y_m = samples["loo_match"][0]["gap"].to_numpy()
    sim_rows = []
    for mode in ("null_indep", "real_indep", "real_cluster"):
        truth, R = simulate(tw_m, y_m, cl_m, mode, N_SIM, SEED + 31)
        tsh = shares(truth)["share_driver"] if mode != "null_indep" else 0.0
        print(f"\n  mode={mode:13s} TRUTH: var_d {truth[0]*1e6:.3f} var_c {truth[1]*1e6:.3f} driver share {tsh*100:.1f}%")
        for lbl, cols in (("plug-in", slice(0, 4)), ("kss_obs", slice(4, 8)), ("kss_match", slice(8, 12))):
            m = R[:, cols].mean(axis=0); sd = R[:, cols].std(axis=0)
            msh = np.nanmean(shares(R[:, cols])["share_driver"])
            print(f"    {lbl:9s} mean var_d {m[0]*1e6:.3f} (sd {sd[0]*1e6:.3f})  var_c {m[1]*1e6:.3f}  "
                  f"driver share {msh*100:5.1f}%   bias var_d {(m[0]-truth[0])*1e6:+.3f}  bias share {(msh-tsh)*100:+.2f}pp")
            sim_rows.append({"mode": mode, "estimator": lbl, "truth_var_driver": truth[0], "truth_var_car": truth[1],
                             "truth_share_driver": tsh, "mean_var_driver": m[0], "mean_var_car": m[1],
                             "mean_share_driver": msh, "sd_var_driver": sd[0], "n_sim": len(R)})
    pd.DataFrame(sim_rows).to_csv(PROCESSED_DIR / "kss_simulation_check.csv", index=False)

    print(f"\nSaved: kss_variance_decomposition.csv, kss_leverage_diagnostics.csv, kss_per_season.csv, "
          f"kss_spec_sensitivity.csv, kss_simulation_check.csv ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
