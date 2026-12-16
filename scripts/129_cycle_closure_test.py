"""
Script 124 — Cycle-closure (transitivity) test on the car-exact teammate graph.

STATUS: EXPLORATORY, NOT CONFIRMATORY.  Provenance, stated precisely:
  * During the design review (2026-09-11), independent verification ran the closure
    algebra on the real GRAPH but with SIMULATED null outcomes (seeded normal
    draws, sigma_E = 0.62; scratch script g4b.py).  The values they reported
    (T22 = 19.46, T68 = 64.16, p ~ 0.6) are therefore null-simulation values,
    not real-data results.  An earlier note from this session described them
    as real-outcome values; that was wrong.
  * Real gap values WERE used at design time for noise diagnostics only
    (Levene heteroskedasticity, within-edge lag-1 autocorrelation, kurtosis,
    event-level ICC) and one Laplacian fit used to orient deviations.  No
    closure statistic was computed on real gaps before this script's first run.
  * The specification (pair-season unit, moderated per-edge variance, serial
    inflation, studentised block bootstrap) was fixed in the design memo before
    that first run.  Changes made after the first real run: (a) a bug in the
    bootstrap scale (null mean 11 instead of 68; no effect on the observed
    statistic); (b) the variance moderation switched from the limma-style
    posterior mode to the posterior MEAN so the n = 1 edges get the pooled
    variance -- this LOWERED T68 from 131.2 to 118.7; (c) the random-effects
    power draws made consistent with the random-effects null.  The brief's own
    homoskedastic weighting n / sigma_E^2, which has no free choices, is
    printed as a sensitivity and also rejects (T22 = 50.3 on 22 df).
  Because the noise diagnostics informed the weighting and the plan was not
  registered before any real-data contact, this run is labelled exploratory.
  A confirmatory version needs data that did not exist on 2026-09-11 (2027+).

WHAT IT REPLACES.  The n=23 first-meeting transfer test (REPORT.md section 2)
has a Wilson interval of [33%, 71%] and rejects nothing.  This script tests
the additivity + season-invariance assumption behind every cross-team number
directly on the comparison graph, and delivers INTERVALS rather than a bare
p-value: a pair-season variance component tau^2, the implied inflation of the
per-pair contrast SEs, and a walk-forward cross-team forecast slope.

MODEL.  Unit = pair-season edge e (unordered driver pair {a,b}, alphabetical,
one season).  g_e = mean over the n_e shared events of (quali_time_a -
quali_time_b) in seconds (positive = a slower).  Under H0:

    g_e = theta_a - theta_b + eps_e,   Var(eps_e) = 1/w_e,
    w_e = n_e / (phi_e * s~_e^2)

with s~_e^2 an empirical-Bayes moderated per-edge event variance (Smyth 2004)
and phi_e a pooled serial-correlation inflation (within-edge lag-1
autocorrelation).  theta is in seconds, lower = faster.  The design row
(+1 at a, -1 at b) is antisymmetric with no intercept, so the pairwise
symmetry constraint p(a>b)+p(b>a)=1 holds by construction.

STATISTICS (all quadratic forms in g; overlapping-cycle dependence is handled
exactly by projecting g onto the cycle space -- any full-rank cycle basis with
its full covariance gives the identical number, so nothing is enumerated):

    T68   = weighted lack-of-fit of the pair-season fit     (K - V + 1 = 68 df)   PRIMARY
    Q_het = same pair, different seasons                   (K - P     = 46 df)   invariance
    T22   = lack-of-fit at pooled-pair level               (P - V + 1 = 22 df)   additivity
    T68 = T22 + Q_het exactly.
    T22_RE = T22 recomputed with weights 1/(1/w_e + tau^2), tau^2 by
             DerSimonian-Laird from Q_het: closure net of exchangeable
             pair-season noise.

NULL DISTRIBUTION.  chi-square reference values are printed but the reported
p-values come from a studentised within-edge bootstrap that imposes H0
(T is pivotal in theta), keeps every n_e, the graph and the per-edge variance,
uses the sqrt(n/(n-1)) small-sample correction, moving blocks in date order for
edges with n >= 8 (serial correlation), and pooled standardised draws for
short edges.  B = 50,000 draws.

POWER.  Simulated on the real graph with the same engine plus signal, 5,000
draws per cell with common random numbers, against (i) an iid driver x
team-season interaction of sd sigma_lambda and (ii) a per-season random-walk
drift of sd delta.  The power curve is printed beside EVERY non-rejection
(research-brief failure mode 4: an underpowered null is not evidence of
absence).

RED BULL LADDER.  The 17 ladder pair-seasons carry 6 of the 22 closure df
internally, the non-ladder graph carries 12, and 4 df sit between them.
Deleting the ladder isolates VER, TSU, LAW, HAD, KVY, HAR, LIN, so a
held-out refit of ladder edges is impossible; the between-df are tested by
node-splitting on the shared movers (ALB, GAS, PER, RIC, DEV) -- diagnostic
only, and reported as such.

WALK-FORWARD.  Pair-seasons are added in season order to a recursive least
squares; the standardised innovations sum exactly to T68 (identity checked).
First-ever pair-seasons whose drivers were already connected through strictly
prior seasons give the forecast slope b of realised gap on predicted gap
(fit_intercept=False, driver-jackknife SE) and a sign accuracy with a Wilson
interval.  Nuisance parameters (sigma_0, d0, phi) are estimated on the full
sample; that is the one place later data touches an earlier forecast.

Inputs : data/processed/weekend_driver_table.csv
Outputs: data/processed/cycle_closure_summary.json
         data/processed/cycle_closure_edges.csv
         data/processed/cycle_closure_power.csv
         data/processed/cycle_closure_pair_se.csv
         data/processed/cycle_closure_walkforward.csv
Read-only on every other file.  Not wired into run_full_pipeline.sh.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import null_space
from scipy.optimize import brentq
from scipy.special import polygamma, digamma

from src.config import PROCESSED_DIR

LADDER_TEAMS = {"Red Bull Racing", "Toro Rosso", "AlphaTauri", "RB", "Racing Bulls"}
JUNIOR_TEAMS = LADDER_TEAMS - {"Red Bull Racing"}
B_NULL = 50_000
B_POWER = 5_000
SIGMA_LAMBDA_GRID = [0.03, 0.05, 0.07, 0.10, 0.15]
DELTA_GRID = [0.03, 0.05, 0.07, 0.10]
BLOCK_LEN = 4
MIN_N_BLOCK = 8
MIN_N_OWN = 6
SEED = 20260911


# --------------------------------------------------------------------------
# 1. data -> pair-season edges
# --------------------------------------------------------------------------
def load_edges(path: Path = PROCESSED_DIR / "weekend_driver_table.csv") -> pd.DataFrame:
    """One row per pair-season edge, with the date-ordered event gaps attached."""
    w = pd.read_csv(path, usecols=["season", "round", "team", "driver", "quali_delta_sec"])
    rows = []
    for (s, r, t), g in w.groupby(["season", "round", "team"]):
        g = g.dropna(subset=["quali_delta_sec"]).sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        if a["quali_delta_sec"] == 0:
            continue
        rows.append({"season": int(s), "round": int(r), "team": t, "a": a["driver"],
                     "b": b["driver"], "y": float(a["quali_delta_sec"])})
    ev = pd.DataFrame(rows).sort_values(["season", "round"]).reset_index(drop=True)
    edges = []
    for (a, b, s), g in ev.groupby(["a", "b", "season"], sort=False):
        y = g["y"].to_numpy()
        edges.append({"a": a, "b": b, "season": int(s), "pair": f"{a}|{b}",
                      "team": g["team"].mode().iloc[0], "teams": "/".join(sorted(g["team"].unique())),
                      "first_round": int(g["round"].min()), "n": len(y), "g": float(y.mean()),
                      "s2": float(y.var(ddof=1)) if len(y) > 1 else np.nan,
                      "ladder": bool(set(g["team"].unique()) & LADDER_TEAMS),
                      "y": y})
    E = pd.DataFrame(edges).sort_values(["season", "first_round", "pair"]).reset_index(drop=True)
    return E, ev


# --------------------------------------------------------------------------
# 2. nuisance parameters: moderated variances and serial inflation
# --------------------------------------------------------------------------
def smyth_prior(s2: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """Empirical-Bayes prior (d0, s0^2) for scaled-inverse-chi2 variances (Smyth 2004)."""
    z = np.log(s2) - digamma(df / 2) + np.log(df / 2)
    e_bar = z.mean()
    G = len(z)
    target = np.mean((z - e_bar) ** 2 * G / (G - 1) - polygamma(1, df / 2))
    if target <= 0:
        d0 = np.inf
    else:
        d0 = 2 * brentq(lambda x: polygamma(1, x) - target, 1e-3, 1e6)
    if np.isfinite(d0):
        s0_2 = float(np.exp(e_bar + digamma(d0 / 2) - np.log(d0 / 2)))
    else:
        s0_2 = float(np.exp(e_bar))
    return float(d0), s0_2


def moderated_variance(n, s2, d0, s0_2):
    """Posterior MEAN of the per-edge event variance under the scaled-inverse-chi2 prior
    (d0 s0^2 / sigma^2 ~ chi2_d0): (d0 s0^2 + (n-1) s^2) / (d0 + n - 3).  The posterior
    mean (not the mode/limma 'moderated s^2') is used so that an edge with n = 1 gets the
    prior mean d0 s0^2 / (d0 - 2), which equals the pooled variance, and the bootstrap
    scale is not biased low."""
    n = np.asarray(n, float); s2 = np.asarray(s2, float)
    if not np.isfinite(d0):
        return np.full(len(n), s0_2)
    prior_mean = d0 * s0_2 / (d0 - 2) if d0 > 2 else s0_2
    out = np.full(len(n), prior_mean)
    m = n > 1
    out[m] = (d0 * s0_2 + (n[m] - 1) * s2[m]) / (d0 + n[m] - 3)
    return out


def serial_correlation(E: pd.DataFrame, rng: np.random.Generator, n_perm: int = 2000, min_n: int = 3):
    """Pooled within-edge lag-1 autocorrelation of standardised deviations vs a within-edge
    permutation null (which carries the -1/(n-1) finite-sample bias)."""
    devs = []
    for _, e in E.iterrows():
        if e["n"] >= min_n:
            d = e["y"] - e["y"].mean()
            devs.append(d / np.sqrt(e["s2"]))
    def rho(ds):
        num = sum(float(d[:-1] @ d[1:]) for d in ds)
        den = sum(float(d @ d) for d in ds)
        return num / den
    obs = rho(devs)
    null = np.array([rho([rng.permutation(d) for d in devs]) for _ in range(n_perm)])
    p = float((np.sum(null >= obs) + 1) / (n_perm + 1))
    return obs, float(null.mean()), float(null.std()), p, obs - float(null.mean())


def phi_from_rho(n, rho_adj):
    n = np.asarray(n, float)
    if rho_adj <= 0:
        return np.ones(len(n))
    return 1 + 2 * rho_adj * (1 - 1 / n) / (1 - rho_adj)


# --------------------------------------------------------------------------
# 3. graph algebra
# --------------------------------------------------------------------------
class Design:
    """Weighted incidence design g = A theta + eps on a connected driver graph."""

    def __init__(self, a, b, w, drivers=None):
        self.a = np.asarray(a); self.b = np.asarray(b); self.w = np.asarray(w, float)
        self.drivers = sorted(set(self.a) | set(self.b)) if drivers is None else list(drivers)
        self.idx = {d: i for i, d in enumerate(self.drivers)}
        self.K, self.V = len(self.a), len(self.drivers)
        A = np.zeros((self.K, self.V))
        A[np.arange(self.K), [self.idx[x] for x in self.a]] = 1.0
        A[np.arange(self.K), [self.idx[x] for x in self.b]] = -1.0
        self.A = A
        self.L = A.T @ (self.w[:, None] * A)
        self.n_comp = n_components(self.a, self.b, self.drivers)
        if self.n_comp == 1:
            J = np.ones((self.V, self.V)) / self.V
            self.Lp = np.linalg.inv(self.L + J) - J
        else:
            self.Lp = pinv_sym(self.L)
        self.df = self.K - (self.V - self.n_comp)
        self.R = np.diag(self.Lp)[:, None] + np.diag(self.Lp)[None, :] - 2 * self.Lp
        self.h = self.w * np.einsum("ki,ij,kj->k", A, self.Lp, A)
        # projection onto the model space in the W-metric, and the closure quadratic form
        self.Hproj = A @ self.Lp @ (A.T * self.w[None, :])          # fitted = Hproj @ g
        self.M = np.diag(self.w) - (self.w[:, None] * self.Hproj)  # T = g' M g

    def fit(self, g):
        theta = self.Lp @ (self.A.T @ (self.w * g))
        resid = g - self.A @ theta
        return theta, resid, float(self.w @ resid ** 2)

    def contrast(self, x, y):
        return self.Lp[self.idx[x], self.idx[x]] + self.Lp[self.idx[y], self.idx[y]] - 2 * self.Lp[self.idx[x], self.idx[y]]


def pinv_sym(L, rtol=1e-10):
    vals, vecs = np.linalg.eigh(L)
    keep = vals > rtol * vals.max()
    return (vecs[:, keep] / vals[keep]) @ vecs[:, keep].T


def n_components(a, b, drivers):
    parent = {d: d for d in drivers}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for x, y in zip(a, b):
        parent[find(x)] = find(y)
    return len({find(d) for d in drivers})


def components(a, b, drivers):
    parent = {d: d for d in drivers}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for x, y in zip(a, b):
        parent[find(x)] = find(y)
    comp = {}
    for d in drivers:
        comp.setdefault(find(d), []).append(d)
    return sorted(comp.values(), key=len, reverse=True)


def pair_aggregation(E: pd.DataFrame, w: np.ndarray):
    """Weighted pooling of pair-season edges into pair edges; returns the pooled frame
    and the K x K matrix P with (P g)_e = g_pair(e)."""
    pairs = E["pair"].to_numpy()
    uniq, inv = np.unique(pairs, return_inverse=True)
    Wp = np.bincount(inv, weights=w)
    P = np.zeros((len(E), len(E)))
    for p in range(len(uniq)):
        m = inv == p
        P[np.ix_(m, m)] = w[m][None, :] / Wp[p]
    return uniq, inv, Wp, P


def dl_tau2(E, w, g, g_pair_of_edge, inv, Wp, df_het):
    """DerSimonian-Laird tau^2 from the same-pair-different-season heterogeneity."""
    Q = float(np.sum(w * (g - g_pair_of_edge) ** 2))
    C = float(np.sum(Wp - np.bincount(inv, weights=w ** 2) / Wp))
    return Q, max(0.0, (Q - df_het) / C), C


# --------------------------------------------------------------------------
# 4. bootstrap engine
# --------------------------------------------------------------------------
class NoiseEngine:
    """Draws H0 pair-season noise eps*_e with the studentised within-edge scheme."""

    def __init__(self, E: pd.DataFrame, s2_mod: np.ndarray, phi: np.ndarray, rng: np.random.Generator):
        self.E, self.s2_mod, self.phi, self.rng = E, s2_mod, phi, rng
        self.n = E["n"].to_numpy()
        self.z = []
        pooled = []
        for i, e in E.iterrows():
            if e["n"] >= 2:
                d = (e["y"] - e["y"].mean()) / np.sqrt(e["s2"]) * np.sqrt(e["n"] / (e["n"] - 1))
                self.z.append(d)
                if e["n"] >= MIN_N_OWN:
                    pooled.append(d)
            else:
                self.z.append(None)
        self.pooled = np.concatenate(pooled)
        # z has unit variance, so the mean of n draws already has variance 1/n;
        # multiply by the event sd only (NOT sd/sqrt(n) -- that would divide by n twice).
        self.scale = np.sqrt(s2_mod)

    def draw(self, B: int) -> np.ndarray:
        """B x K matrix of standardised edge-mean draws times sqrt(s2_mod/n) (and phi)."""
        out = np.empty((B, len(self.E)))
        for i in range(len(self.E)):
            n = int(self.n[i]); z = self.z[i]
            if z is not None and n >= MIN_N_BLOCK:
                nb = int(np.ceil(n / BLOCK_LEN))
                starts = self.rng.integers(0, n - BLOCK_LEN + 1, size=(B, nb))
                idx = (starts[:, :, None] + np.arange(BLOCK_LEN)[None, None, :]).reshape(B, -1)[:, :n]
                m = z[idx].mean(axis=1)
                out[:, i] = m * self.scale[i] * np.sqrt(self.phi[i])
            elif z is not None and n >= MIN_N_OWN:
                idx = self.rng.integers(0, n, size=(B, n))
                out[:, i] = z[idx].mean(axis=1) * self.scale[i] * np.sqrt(self.phi[i])
            else:
                idx = self.rng.integers(0, len(self.pooled), size=(B, n))
                out[:, i] = self.pooled[idx].mean(axis=1) * self.scale[i] * np.sqrt(self.phi[i])
        return out


def quad(M, G):
    """Row-wise quadratic forms g' M g for G (B x K)."""
    return np.einsum("bk,kl,bl->b", G, M, G, optimize=True)


def re_closure_stats(G, E, w, uniq, inv, Wp, P, df_het, a, b, drivers):
    """Per-draw: tau^2 by DL, then T22 with random-effects weights. Loop (K=111 -> fast)."""
    Tre = np.empty(len(G)); tau2s = np.empty(len(G))
    for j in range(len(G)):
        g = G[j]
        gp = P @ g
        _, tau2, _ = dl_tau2(E, w, g, gp, inv, Wp, df_het)
        tau2s[j] = tau2
        Tre[j] = t22_re(g, tau2, E, w, uniq, inv, a, b, drivers)
    return Tre, tau2s


def t22_re(g, tau2, E, w, uniq, inv, a, b, drivers):
    w_re = 1.0 / (1.0 / w + tau2)
    Wp = np.bincount(inv, weights=w_re)
    gp = np.bincount(inv, weights=w_re * g) / Wp
    pa = np.array([p.split("|")[0] for p in uniq]); pb = np.array([p.split("|")[1] for p in uniq])
    D = Design(pa, pb, Wp, drivers)
    return D.fit(gp)[2]


# --------------------------------------------------------------------------
# 5. recursive (walk-forward) residuals over pair-seasons
# --------------------------------------------------------------------------
def recursive_coefficients(E: pd.DataFrame, w: np.ndarray):
    """Rows of C give standardised innovations v = C g when pair-seasons are added in
    (season, first_round) order.  Tree edges (a, b not yet connected) contribute nothing
    and are omitted.  sum(v^2) == T68 exactly (Brown-Durbin-Evans with the tree convention)."""
    K = len(E); drivers = sorted(set(E["a"]) | set(E["b"]))
    idx = {d: i for i, d in enumerate(drivers)}; V = len(drivers)
    A = np.zeros((K, V))
    A[np.arange(K), [idx[x] for x in E["a"]]] = 1; A[np.arange(K), [idx[x] for x in E["b"]]] = -1
    rows, meta = [], []
    L = np.zeros((V, V)); AtW = np.zeros((V, K))
    parent = {d: d for d in drivers}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for t in range(K):
        a, b = E.loc[t, "a"], E.loc[t, "b"]
        if find(a) != find(b):
            kind = "tree"
        else:
            Lp = pinv_sym(L)
            x = A[t]
            coef = -(x @ Lp @ AtW)          # prediction = coef_prior @ g
            coef[t] += 1.0
            sd = np.sqrt(1 / w[t] + x @ Lp @ x)
            rows.append(coef / sd); kind = "closing"
        meta.append({"season": int(E.loc[t, "season"]), "pair": E.loc[t, "pair"], "kind": kind})
        L += w[t] * np.outer(A[t], A[t]); AtW[:, t] = w[t] * A[t]
        parent[find(a)] = find(b)
    return np.array(rows), pd.DataFrame(meta)


# --------------------------------------------------------------------------
# 6. walk-forward first-meeting forecast
# --------------------------------------------------------------------------
def walk_forward(E: pd.DataFrame, w: np.ndarray):
    rows = []
    seasons = sorted(E["season"].unique())
    first_season = E.groupby("pair")["season"].min()
    for S in seasons[1:]:
        prior = E[E["season"] < S]; wp = w[prior.index]
        drivers = sorted(set(prior["a"]) | set(prior["b"]))
        comps = components(prior["a"].to_numpy(), prior["b"].to_numpy(), drivers)
        comp_of = {d: i for i, c in enumerate(comps) for d in c}
        D = Design(prior["a"].to_numpy(), prior["b"].to_numpy(), wp, drivers)
        theta, _, _ = D.fit(prior["g"].to_numpy())
        for i, e in E[E["season"] == S].iterrows():
            if first_season[e["pair"]] != S:
                continue
            if e["a"] not in comp_of or e["b"] not in comp_of or comp_of[e["a"]] != comp_of[e["b"]]:
                continue
            pred = theta[D.idx[e["a"]]] - theta[D.idx[e["b"]]]
            rows.append({"season": S, "pair": e["pair"], "team": e["team"], "n": e["n"],
                         "ladder": e["ladder"], "predicted": pred, "pred_var": D.contrast(e["a"], e["b"]),
                         "realised": e["g"], "real_var": 1 / w[i]})
    return pd.DataFrame(rows)


def slope_no_intercept(x, y):
    return float(x @ y / (x @ x))


def wf_inference(WF: pd.DataFrame):
    x = WF["predicted"].to_numpy(); y = WF["realised"].to_numpy()
    b = slope_no_intercept(x, y)
    drivers = sorted({d for p in WF["pair"] for d in p.split("|")})
    jk = []
    for d in drivers:
        m = ~WF["pair"].str.contains(d)
        if m.sum() >= 3:
            jk.append(slope_no_intercept(x[m], y[m]))
    jk = np.array(jk); nj = len(jk)
    se = float(np.sqrt((nj - 1) / nj * np.sum((jk - jk.mean()) ** 2)))
    rel = float(max(np.var(x) - WF["pred_var"].mean(), 1e-9) / np.var(x)) if len(x) > 2 else np.nan
    hits = int(np.sum(np.sign(x) == np.sign(y))); n = len(x)
    lo, hi = wilson(hits, n)
    return {"n_forecast": n, "slope": b, "slope_se_driver_jackknife": se, "n_jackknife_drivers": nj,
            "slope_ci95": [b - 1.96 * se, b + 1.96 * se], "predictor_reliability": rel,
            "slope_disattenuated": b / rel if rel and rel > 0 else np.nan,
            "sign_hits": hits, "sign_accuracy": hits / n, "sign_wilson95": [lo, hi],
            "n_ladder": int(WF["ladder"].sum())}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d; hw = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return float(c - hw), float(c + hw)


# --------------------------------------------------------------------------
# 7. power alternatives
# --------------------------------------------------------------------------
def signal_matrices(E: pd.DataFrame, rng: np.random.Generator, B: int):
    """Unit-variance signal draws (B x K) for the interaction and drift alternatives,
    scaled later by sigma_lambda / delta (common random numbers across cells)."""
    cells = sorted({(d, t, s) for d, t, s in zip(pd.concat([E["a"], E["b"]]),
                                                 pd.concat([E["team"], E["team"]]),
                                                 pd.concat([E["season"], E["season"]]))})
    cidx = {c: i for i, c in enumerate(cells)}
    Z = rng.standard_normal((B, len(cells)))
    ia = np.array([cidx[(a, t, s)] for a, t, s in zip(E["a"], E["team"], E["season"])])
    ib = np.array([cidx[(b, t, s)] for b, t, s in zip(E["b"], E["team"], E["season"])])
    inter = Z[:, ia] - Z[:, ib]
    drivers = sorted(set(E["a"]) | set(E["b"])); seasons = sorted(E["season"].unique())
    first = {d: min(E.loc[(E["a"] == d) | (E["b"] == d), "season"]) for d in drivers}
    steps = rng.standard_normal((B, len(drivers), len(seasons)))
    cum = np.cumsum(steps, axis=2)
    didx = {d: i for i, d in enumerate(drivers)}; sidx = {s: i for i, s in enumerate(seasons)}
    def theta_ds(d, s):
        f = sidx[first[d]]; k = sidx[s]
        return cum[:, didx[d], k] - cum[:, didx[d], f]
    drift = np.stack([theta_ds(a, s) - theta_ds(b, s) for a, b, s in zip(E["a"], E["b"], E["season"])], axis=1)
    return inter, drift, len(cells)


# --------------------------------------------------------------------------
# 8. main
# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    E, ev = load_edges()
    drivers = sorted(set(E["a"]) | set(E["b"]))
    K, V, P = len(E), len(drivers), E["pair"].nunique()
    print("=" * 78)
    print("SCRIPT 124 — CYCLE-CLOSURE TEST   [EXPLORATORY: statistic was seen during design]")
    print("=" * 78)
    print(f"events {len(ev)}  pair-seasons K={K}  pairs P={P}  drivers V={V}")

    # ---- nuisance parameters -------------------------------------------------
    m6 = E["n"] >= MIN_N_OWN
    sigma_pool2 = float(np.sum((E.loc[m6, "n"] - 1) * E.loc[m6, "s2"]) / np.sum(E.loc[m6, "n"] - 1))
    m4 = E["n"] >= 4
    d0, s0_2 = smyth_prior(E.loc[m4, "s2"].to_numpy(), (E.loc[m4, "n"] - 1).to_numpy().astype(float))
    s2_mod = moderated_variance(E["n"], E["s2"].fillna(s0_2), d0, s0_2)
    lev = stats.levene(*[e["y"] - e["y"].mean() for _, e in E[m6].iterrows()], center="median")
    rho_obs, rho_null_mean, rho_null_sd, rho_p, rho_adj = serial_correlation(E, rng)
    phi = phi_from_rho(E["n"], rho_adj)
    w = E["n"].to_numpy() / (phi * s2_mod)
    print(f"sigma_E (pooled within pair-season, n>=6) = {np.sqrt(sigma_pool2):.4f} s")
    print(f"Smyth prior: d0 = {d0:.2f}, s0 = {np.sqrt(s0_2):.4f} s;  Levene (common variance) p = {lev.pvalue:.4f}")
    print(f"within-edge lag-1 autocorr: obs {rho_obs:+.4f}, perm null {rho_null_mean:+.4f} +/- {rho_null_sd:.4f}, "
          f"p = {rho_p:.4f}, adjusted rho = {rho_adj:+.4f}, phi range [{phi.min():.3f}, {phi.max():.3f}]")

    # ---- fixed-effect fit and exact decomposition ----------------------------
    g = E["g"].to_numpy()
    D = Design(E["a"].to_numpy(), E["b"].to_numpy(), w, drivers)
    theta, resid, T68 = D.fit(g)
    uniq, inv, Wp, Pmat = pair_aggregation(E, w)
    gp = Pmat @ g
    Q_het, tau2, C_dl = dl_tau2(E, w, g, gp, inv, Wp, K - P)
    T22 = T68 - Q_het
    pa = np.array([p.split("|")[0] for p in uniq]); pb = np.array([p.split("|")[1] for p in uniq])
    Dp = Design(pa, pb, Wp, drivers)
    gpair = np.bincount(inv, weights=w * g) / Wp          # P-length pooled pair means
    T22_direct = Dp.fit(gpair)[2]
    assert abs(T22 - T22_direct) < 1e-8, (T22, T22_direct)
    assert abs(np.sum(1 - D.h) - D.df) < 1e-8
    T22_RE = t22_re(g, tau2, E, w, uniq, inv, pa, pb, drivers)
    df68, df46, df22 = D.df, K - P, Dp.df
    # basis invariance check: random full-rank cycle basis
    Bc = null_space(D.A.T).T
    Bc = rng.standard_normal((Bc.shape[0], Bc.shape[0])) @ Bc
    r = Bc @ g; Sr = Bc @ np.diag(1 / w) @ Bc.T
    T_basis = float(r @ np.linalg.solve(Sr, r))
    assert abs(T_basis - T68) < 1e-6 * max(1, T68), (T_basis, T68)
    # recursive residual identity
    Cr, meta = recursive_coefficients(E, w)
    v = Cr @ g
    assert abs(np.sum(v ** 2) - T68) < 1e-6 * max(1, T68), (np.sum(v ** 2), T68)
    # orientation symmetry: flipping every edge's sign convention leaves T unchanged
    T_flip = Design(E["b"].to_numpy(), E["a"].to_numpy(), w, drivers).fit(-g)[2]
    assert abs(T_flip - T68) < 1e-9
    print(f"\nFIXED-EFFECT DECOMPOSITION (chi-square reference only):")
    print(f"  T68  = {T68:8.3f}  on {df68} df   chi2 p = {stats.chi2.sf(T68, df68):.4f}   (primary)")
    print(f"  Q_het= {Q_het:8.3f}  on {df46} df   chi2 p = {stats.chi2.sf(Q_het, df46):.4f}   (same pair, different seasons)")
    print(f"  T22  = {T22:8.3f}  on {df22} df   chi2 p = {stats.chi2.sf(T22, df22):.4f}   (pooled-pair closure)")
    print(f"  DL tau^2 = {tau2:.5f} s^2 (tau = {np.sqrt(tau2):.4f} s);  T22_RE = {T22_RE:.3f} on {df22} df")
    print(f"  identities: sum(1-h)={np.sum(1 - D.h):.6f}, basis-invariance ok, recursive sum v^2 = {np.sum(v ** 2):.6f}, orientation flip ok")
    # sensitivity: the brief's homoskedastic weighting n / sigma_E^2 (no moderation, no phi)
    w_h = E["n"].to_numpy() / sigma_pool2
    T68_h = Design(E["a"].to_numpy(), E["b"].to_numpy(), w_h, drivers).fit(g)[2]
    _, _, _, P_h = pair_aggregation(E, w_h)
    Q_h = float(np.sum(w_h * (g - P_h @ g) ** 2))
    print(f"  sensitivity, homoskedastic weights n/sigma_E^2: T68 = {T68_h:.3f}, Q_het = {Q_h:.3f}, T22 = {T68_h - Q_h:.3f}")

    # ---- ladder split ----------------------------------------------------------
    lad = E["ladder"].to_numpy()
    nonl = E[~lad]; nl_drivers = sorted(set(nonl["a"]) | set(nonl["b"]))
    comps = components(nonl["a"].to_numpy(), nonl["b"].to_numpy(), nl_drivers)
    big = set(comps[0]); isolated = sorted(set(drivers) - big)
    nonl_big = nonl[nonl["a"].isin(big) & nonl["b"].isin(big)]
    Dn = Design(nonl_big["a"].to_numpy(), nonl_big["b"].to_numpy(), w[nonl_big.index], sorted(big))
    _, _, T_non = Dn.fit(nonl_big["g"].to_numpy())
    un, invn, Wpn, Pn = pair_aggregation(nonl_big.reset_index(drop=True), w[nonl_big.index])
    Q_non = float(np.sum(w[nonl_big.index] * (nonl_big["g"].to_numpy() - Pn @ nonl_big["g"].to_numpy()) ** 2))
    T_non22 = T_non - Q_non; df_non22 = len(un) - (len(big) - 1)
    ladE = E[lad]; lad_drivers = sorted(set(ladE["a"]) | set(ladE["b"]))
    Dl = Design(ladE["a"].to_numpy(), ladE["b"].to_numpy(), w[ladE.index], lad_drivers)
    _, _, T_lad = Dl.fit(ladE["g"].to_numpy())
    ul, invl, Wpl, Pl = pair_aggregation(ladE.reset_index(drop=True), w[ladE.index])
    Q_lad = float(np.sum(w[ladE.index] * (ladE["g"].to_numpy() - Pl @ ladE["g"].to_numpy()) ** 2))
    T_lad22 = T_lad - Q_lad; df_lad22 = len(ul) - (len(lad_drivers) - Dl.n_comp)
    shared = sorted(set(lad_drivers) & big)
    ref = shared[0]
    Cmat_l = np.zeros((len(shared) - 1, Dl.V)); Cmat_n = np.zeros((len(shared) - 1, Dn.V))
    for k, d in enumerate(shared[1:]):
        Cmat_l[k, Dl.idx[d]] = 1; Cmat_l[k, Dl.idx[ref]] = -1
        Cmat_n[k, Dn.idx[d]] = 1; Cmat_n[k, Dn.idx[ref]] = -1
    th_l = Dl.fit(ladE["g"].to_numpy())[0]; th_n = Dn.fit(nonl_big["g"].to_numpy())[0]
    Dvec = Cmat_l @ th_l - Cmat_n @ th_n
    CovD = Cmat_l @ Dl.Lp @ Cmat_l.T + Cmat_n @ Dn.Lp @ Cmat_n.T
    W_between = float(Dvec @ np.linalg.solve(CovD, Dvec)); df_between = len(shared) - 1
    # linear map g -> Dvec for the bootstrap
    Gl = Cmat_l @ Dl.Lp @ (Dl.A.T * Dl.w[None, :]); Gn = Cmat_n @ Dn.Lp @ (Dn.A.T * Dn.w[None, :])
    Lmap = np.zeros((df_between, K)); Lmap[:, ladE.index] = Gl; Lmap[:, nonl_big.index] -= Gn
    CovD_inv = np.linalg.inv(CovD)
    print(f"\nRED BULL LADDER SPLIT (diagnostic only):")
    print(f"  ladder pair-seasons {len(ladE)} over {len(lad_drivers)} drivers; closure df internal = {df_lad22}, T = {T_lad22:.3f}")
    print(f"  non-ladder largest component {len(big)} drivers, {len(nonl_big)} pair-seasons; closure df = {df_non22}, T = {T_non22:.3f}")
    print(f"  isolated when ladder removed: {', '.join(isolated)}  (held-out refit of ladder edges impossible)")
    print(f"  between (node-splitting on {', '.join(shared)}, ref {ref}): Wald = {W_between:.3f} on {df_between} df, "
          f"chi2 p = {stats.chi2.sf(W_between, df_between):.4f}")
    print(f"  df check: {df_lad22} + {df_non22} + {df_between} = {df_lad22 + df_non22 + df_between} (closure df {df22})")
    # per-promotee residual signs (descriptive)
    promo = []
    for d in lad_drivers:
        jr = E[lad & E["team"].isin(JUNIOR_TEAMS) & ((E["a"] == d) | (E["b"] == d))]
        sr = E[lad & (E["team"] == "Red Bull Racing") & ((E["a"] == d) | (E["b"] == d))]
        if len(jr) and len(sr):
            def oriented(sub):
                sgn = np.where(sub["a"] == d, 1.0, -1.0)      # residual of d's own time gap (positive = d slower than fit says)
                return float(np.average(sgn * resid[sub.index], weights=w[sub.index]))
            promo.append({"driver": d, "junior_resid_s": oriented(jr), "senior_resid_s": oriented(sr),
                          "junior_minus_senior": oriented(jr) - oriented(sr)})
    promo = pd.DataFrame(promo)
    if len(promo):
        print("  ladder movers, weighted residual of own gap (s, +ve = slower than the additive fit predicts):")
        print(promo.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
        print("  (form-selection predicts junior < senior for every mover; a VER-car interaction predicts the same; not separable here)")

    # ---- bootstrap null --------------------------------------------------------
    print(f"\nBOOTSTRAP NULL: {B_NULL} studentised within-edge draws (blocks of {BLOCK_LEN} for n>={MIN_N_BLOCK}) ...")
    eng = NoiseEngine(E, s2_mod, phi, rng)
    G0 = eng.draw(B_NULL)
    T68_s = quad(D.M, G0)
    Qhet_s = quad(np.diag(w) - w[:, None] * Pmat, G0)
    T22_s = T68_s - Qhet_s
    Dv = G0 @ Lmap.T; Wb_s = np.einsum("bi,ij,bj->b", Dv, CovD_inv, Dv)
    # non-ladder closure and ladder-internal closure as quadratic forms
    def closure_M(Dsub, idx_rows, Psub):
        wsub = w[idx_rows]
        return Dsub.M - (np.diag(wsub) - wsub[:, None] * Psub)
    Mnon = closure_M(Dn, nonl_big.index, Pn); Mlad = closure_M(Dl, ladE.index, Pl)
    Tnon_s = quad(Mnon, G0[:, nonl_big.index]); Tlad_s = quad(Mlad, G0[:, ladE.index])
    # RE closure: null adds exchangeable pair-season effects of variance tau2, re-estimates tau2 per draw
    G_re = G0 + rng.standard_normal(G0.shape) * np.sqrt(tau2)
    T22re_s, tau2_s = re_closure_stats(G_re, E, w, uniq, inv, Wp, Pmat, K - P, pa, pb, drivers)
    def pboot(obs, sims):
        return float((np.sum(sims >= obs) + 1) / (len(sims) + 1))
    crit = {"T68": np.quantile(T68_s, 0.95), "T22": np.quantile(T22_s, 0.95), "Q_het": np.quantile(Qhet_s, 0.95),
            "T22_RE": np.quantile(T22re_s, 0.95), "T_non": np.quantile(Tnon_s, 0.95), "T_lad": np.quantile(Tlad_s, 0.95),
            "between": np.quantile(Wb_s, 0.95)}
    res = {
        "T68": {"stat": T68, "df": df68, "p_boot": pboot(T68, T68_s), "p_chi2": float(stats.chi2.sf(T68, df68)),
                "null_mean": float(T68_s.mean()), "null_sd": float(T68_s.std()), "crit95_boot": float(crit["T68"]),
                "crit95_chi2": float(stats.chi2.ppf(0.95, df68))},
        "Q_het": {"stat": Q_het, "df": df46, "p_boot": pboot(Q_het, Qhet_s), "p_chi2": float(stats.chi2.sf(Q_het, df46)),
                  "null_mean": float(Qhet_s.mean()), "crit95_boot": float(crit["Q_het"])},
        "T22": {"stat": T22, "df": df22, "p_boot": pboot(T22, T22_s), "p_chi2": float(stats.chi2.sf(T22, df22)),
                "null_mean": float(T22_s.mean()), "crit95_boot": float(crit["T22"])},
        "T22_RE": {"stat": T22_RE, "df": df22, "p_boot": pboot(T22_RE, T22re_s), "null_mean": float(T22re_s.mean()),
                   "crit95_boot": float(crit["T22_RE"]), "tau2_null_mean": float(tau2_s.mean()),
                   "tau2_null_q95": float(np.quantile(tau2_s, 0.95))},
        "T_nonladder22": {"stat": T_non22, "df": df_non22, "p_boot": pboot(T_non22, Tnon_s), "null_mean": float(Tnon_s.mean())},
        "T_ladder22": {"stat": T_lad22, "df": df_lad22, "p_boot": pboot(T_lad22, Tlad_s), "null_mean": float(Tlad_s.mean())},
        "between_wald": {"stat": W_between, "df": df_between, "p_boot": pboot(W_between, Wb_s), "null_mean": float(Wb_s.mean()),
                         "shared_movers": shared},
    }
    print(f"  {'stat':14s} {'value':>9s} {'df':>4s} {'null mean':>10s} {'boot p':>8s} {'chi2 p':>8s}")
    for k, r_ in res.items():
        print(f"  {k:14s} {r_['stat']:9.3f} {r_['df']:4d} {r_['null_mean']:10.3f} {r_['p_boot']:8.4f} "
              f"{r_.get('p_chi2', float('nan')):8.4f}")

    # ---- power ----------------------------------------------------------------
    print(f"\nPOWER on the real design ({B_POWER} draws per cell, common random numbers, bootstrap 5% critical values):")
    Gp = eng.draw(B_POWER)
    Gp_re = Gp + rng.standard_normal(Gp.shape) * np.sqrt(tau2)   # RE null includes tau^2 effects
    inter, drift, n_cells = signal_matrices(E, rng, B_POWER)
    prow = []
    def power_row(kind, level, S):
        Gs = Gp + S
        t68 = quad(D.M, Gs); qh = quad(np.diag(w) - w[:, None] * Pmat, Gs); t22 = t68 - qh
        tre, _ = re_closure_stats(Gp_re + S, E, w, uniq, inv, Wp, Pmat, K - P, pa, pb, drivers)
        tn = quad(Mnon, Gs[:, nonl_big.index])
        return {"alternative": kind, "level_s": level,
                "power_T68": float(np.mean(t68 > crit["T68"])), "power_Q_het": float(np.mean(qh > crit["Q_het"])),
                "power_T22": float(np.mean(t22 > crit["T22"])), "power_T22_RE": float(np.mean(tre > crit["T22_RE"])),
                "power_T_nonladder22": float(np.mean(tn > crit["T_non"])),
                "E_T68": float(t68.mean()), "E_T22": float(t22.mean())}
    prow.append(power_row("null (size check)", 0.0, 0.0))
    for s_l in SIGMA_LAMBDA_GRID:
        prow.append(power_row("driver x team-season interaction sd", s_l, s_l * inter))
    for dl in DELTA_GRID:
        prow.append(power_row("random-walk drift sd per season", dl, dl * drift))
    POW = pd.DataFrame(prow)
    print(POW.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"  ({n_cells} driver x team-season cells; T22_RE re-estimates tau^2 per draw)")

    # ---- deliverable 1: SE inflation for per-pair contrasts ---------------------
    w_re = 1.0 / (1.0 / w + tau2)
    D_re = Design(E["a"].to_numpy(), E["b"].to_numpy(), w_re, drivers)
    theta_re = D_re.fit(g)[0]
    pairs_se = []
    direct = set(E["pair"])
    for i, x in enumerate(drivers):
        for y in drivers[i + 1:]:
            se_fe = np.sqrt(D.R[D.idx[x], D.idx[y]]); se_re = np.sqrt(D_re.R[D_re.idx[x], D_re.idx[y]])
            pairs_se.append({"driver_a": x, "driver_b": y, "direct_teammates": f"{x}|{y}" in direct,
                             "contrast_fe_s": theta[D.idx[x]] - theta[D.idx[y]],
                             "contrast_re_s": theta_re[D_re.idx[x]] - theta_re[D_re.idx[y]],
                             "se_fe_s": se_fe, "se_re_s": se_re, "se_inflation": se_re / se_fe,
                             "n_eff_fe": s0_2 / se_fe ** 2, "n_eff_re": s0_2 / se_re ** 2})
    PSE = pd.DataFrame(pairs_se)
    cross = PSE[~PSE["direct_teammates"]]
    print(f"\nDELIVERABLE 1 — per-pair contrast SEs (theta in s, lower = faster; sum-to-zero gauge):")
    print(f"  tau^2 = {tau2:.5f} s^2 -> median cross-team SE {cross['se_fe_s'].median():.4f} s (FE) vs "
          f"{cross['se_re_s'].median():.4f} s (RE), median inflation x{cross['se_inflation'].median():.3f}; "
          f"direct pairs x{PSE[PSE['direct_teammates']]['se_inflation'].median():.3f}")
    # tau2_s are DL estimates on draws generated WITH tau^2 = tau2 (the RE null), i.e. the
    # sampling distribution of the estimator at the observed value -> basic bootstrap CI.
    tau2_ci = [float(max(0.0, 2 * tau2 - np.quantile(tau2_s, 0.975))), float(2 * tau2 - np.quantile(tau2_s, 0.025))]
    print(f"  tau^2 basic-bootstrap 95% CI [{tau2_ci[0]:.5f}, {tau2_ci[1]:.5f}] s^2  -> tau in "
          f"[{np.sqrt(tau2_ci[0]):.3f}, {np.sqrt(tau2_ci[1]):.3f}] s   (estimator mean under RE model {tau2_s.mean():.5f})")
    print(f"  interpretation: tau is the sd of a pair-season effect not explained by additive driver ratings; "
          f"the brief's sensitivity table calls 0.10 s the level at which cross-team ordering is not usable.")

    # ---- deliverable 2: walk-forward forecast slope ------------------------------
    WF = walk_forward(E, w)
    wf = wf_inference(WF)
    print(f"\nDELIVERABLE 2 — walk-forward cross-team forecast on first-ever pair-seasons (both drivers connected through prior seasons):")
    print(f"  n = {wf['n_forecast']} pair-seasons ({wf['n_ladder']} ladder); slope b = {wf['slope']:.3f} "
          f"(driver-jackknife SE {wf['slope_se_driver_jackknife']:.3f}, 95% CI [{wf['slope_ci95'][0]:.3f}, {wf['slope_ci95'][1]:.3f}]); "
          f"predictor reliability {wf['predictor_reliability']:.3f} -> disattenuated b = {wf['slope_disattenuated']:.3f}")
    print(f"  sign accuracy {wf['sign_hits']}/{wf['n_forecast']} = {wf['sign_accuracy']*100:.1f}%  Wilson 95% [{wf['sign_wilson95'][0]*100:.1f}, {wf['sign_wilson95'][1]*100:.1f}]")
    print(f"  SMALL-n: {wf['n_forecast']} units; treat as descriptive (DON'T-OVERFIT guardrail).")
    print(WF[["season", "pair", "team", "n", "predicted", "realised"]].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # ---- recursive-residual break diagnostic --------------------------------------
    cs = np.cumsum(v ** 2) / np.sum(v ** 2); k = np.arange(1, len(v) + 1) / len(v)
    seasons_closing = meta.loc[meta["kind"] == "closing", "season"].to_numpy()
    cusumsq_max = float(np.max(np.abs(cs - k)))
    Vb = G0 @ Cr.T; cs_b = np.cumsum(Vb ** 2, axis=1) / np.sum(Vb ** 2, axis=1, keepdims=True)
    cusum_null = np.max(np.abs(cs_b - k[None, :]), axis=1)
    share = {int(s): float(np.sum(v[seasons_closing == s] ** 2) / np.sum(v ** 2)) for s in np.unique(seasons_closing)}
    dfshare = {int(s): float(np.mean(seasons_closing == s)) for s in np.unique(seasons_closing)}
    print(f"\nRECURSIVE RESIDUALS (season order, {len(v)} closing pair-seasons): CUSUMSQ max |dev| = {cusumsq_max:.3f}, "
          f"bootstrap p = {pboot(cusumsq_max, cusum_null):.4f}")
    print("  share of T68 by closing season vs df share: " +
          ", ".join(f"{s}: {share[s]*100:.0f}% vs {dfshare[s]*100:.0f}%" for s in share))

    # ---- verdict block with mandatory power beside any non-rejection --------------
    print("\nVERDICT (exploratory):")
    for name in ["T68", "T22", "T22_RE", "Q_het"]:
        r_ = res[name]
        if r_["p_boot"] >= 0.05:
            pr = POW[POW["alternative"].str.startswith("driver")]
            col = {"T68": "power_T68", "T22": "power_T22", "T22_RE": "power_T22_RE", "Q_het": "power_Q_het"}[name]
            curve = ", ".join(f"{lv:.2f}s:{p*100:.0f}%" for lv, p in zip(pr["level_s"], pr[col]))
            print(f"  {name}: NOT rejected (boot p {r_['p_boot']:.4f}).  Power vs interaction sd [{curve}].  "
                  f"A non-rejection at this power is NOT evidence of additivity.")
        else:
            print(f"  {name}: rejected (boot p {r_['p_boot']:.4f}).  Rejection = additivity OR season-invariance OR "
                  f"selection-on-form; the statistic does not say which.")

    # ---- outputs -------------------------------------------------------------------
    summary = {
        "status": "EXPLORATORY_NOT_CONFIRMATORY",
        "disclosure": "Design-stage verification (2026-09-11) ran the closure algebra on the real graph with SIMULATED "
                      "null outcomes (T22 19.46 / T68 64.16 / p ~ 0.6 are simulation values, not real-data results). "
                      "Real gap values were used at design time only for noise diagnostics (heteroskedasticity, "
                      "autocorrelation, kurtosis) that informed the weighting. No closure statistic was computed on real "
                      "gaps before this script's first run. Post-first-run changes: bootstrap-scale bug fix (observed "
                      "statistic unaffected) and variance moderation switched to the posterior mean (lowered T68 from "
                      "131.2 to 118.7). Not pre-registered; exploratory.",
        "data": {"events": int(len(ev)), "pair_seasons": K, "pairs": P, "drivers": V,
                 "sigma_E_pooled_s": float(np.sqrt(sigma_pool2)), "smyth_d0": d0, "smyth_s0_s": float(np.sqrt(s0_2)),
                 "levene_p": float(lev.pvalue), "lag1_autocorr_obs": rho_obs, "lag1_autocorr_perm_null_mean": rho_null_mean,
                 "lag1_autocorr_p": rho_p, "lag1_autocorr_adjusted": rho_adj, "phi_min": float(phi.min()), "phi_max": float(phi.max())},
        "df": {"T68": df68, "Q_het": df46, "T22": df22, "ladder_internal": df_lad22, "nonladder": df_non22, "between": df_between},
        "statistics": res, "tau2_DL_s2": tau2, "tau_DL_s": float(np.sqrt(tau2)), "tau2_H0_bootstrap_95band": tau2_ci,
        "se_inflation": {"median_cross_team_se_fe_s": float(cross["se_fe_s"].median()),
                         "median_cross_team_se_re_s": float(cross["se_re_s"].median()),
                         "median_cross_team_inflation": float(cross["se_inflation"].median())},
        "walk_forward": wf, "ladder": {"isolated_when_removed": isolated, "shared_movers": shared,
                                        "promotee_residuals": promo.to_dict("records") if len(promo) else []},
        "cusumsq": {"max_abs_dev": cusumsq_max, "p_boot": pboot(cusumsq_max, cusum_null), "share_by_season": share,
                    "df_share_by_season": dfshare},
        "bootstrap": {"B_null": B_NULL, "B_power": B_POWER, "block_len": BLOCK_LEN, "seed": SEED},
        "runtime_s": time.time() - t0,
    }
    out = PROCESSED_DIR / "cycle_closure_summary.json"
    out.write_text(json.dumps(summary, indent=1, default=float))
    Eo = E.drop(columns=["y"]).copy()
    Eo["s2_moderated"] = s2_mod; Eo["phi"] = phi; Eo["w"] = w; Eo["leverage_h"] = D.h
    Eo["fitted"] = g - resid; Eo["resid"] = resid; Eo["std_resid"] = resid * np.sqrt(w / np.clip(1 - D.h, 1e-12, None))
    Eo.to_csv(PROCESSED_DIR / "cycle_closure_edges.csv", index=False)
    POW.to_csv(PROCESSED_DIR / "cycle_closure_power.csv", index=False)
    PSE.to_csv(PROCESSED_DIR / "cycle_closure_pair_se.csv", index=False)
    WF.to_csv(PROCESSED_DIR / "cycle_closure_walkforward.csv", index=False)
    print(f"\nwrote {out.name}, cycle_closure_edges.csv, cycle_closure_power.csv, cycle_closure_pair_se.csv, "
          f"cycle_closure_walkforward.csv   ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
