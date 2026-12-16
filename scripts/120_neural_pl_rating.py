"""
Script 120 — GPU batched Plackett-Luce driver/car rating model.

WHY A MODEL AT ALL. The project's central problem is identifiability: a result
is driver + car, and the two are only separable through teammates (who share a
car) and drivers who change teams. Everything built so far attacks this with
either pairwise comparisons (which throw away most of the finishing order) or a
single linear decomposition (a point estimate with no honest uncertainty, and
which was shown to be circular when it consumed leaked car ratings).

WHAT THIS ADDS.
  1. A PLACKETT-LUCE likelihood over the FULL finishing order of every event,
     not just teammate pairs. An event with 20 cars carries far more
     information than the one teammate comparison extracted from it.
  2. Explicit additive structure with interactions:
         score[d,e] = driver[d] + car[team(d,e), season(e)]
                      + wet_skill[d] * wet_frac[e]
                      + Σ_k track_skill[d,k] * demand[e,k]
     Teammates share the car term, so it cancels within a team; drivers who
     change teams tie their driver term across car cells. That is exactly the
     identification argument, now inside a proper likelihood.
  3. HONEST UNCERTAINTY VIA THE GPU. A single fit is tiny, so the GPU is used
     the way it actually helps: B bootstrap replicates are fitted
     SIMULTANEOUSLY as one batched tensor. Each replicate resamples whole
     EVENTS (the correct cluster — see the 2026-06 audit: rows within an event
     and within a pairing are not independent). The spread across replicates is
     the sampling distribution of the published rating.

WHAT IT DOES NOT CLAIM. Per the project's standing rule, this is validated
against the FREE PERSISTENCE BASELINE (sign of rolling_quali_delta_mean),
never against a 50% null, walk-forward, with driver-clustered inference. If it
does not beat persistence out-of-sample, that is reported as a negative.

Saves data/processed/neural_pl_ratings.csv (+ _car.csv).
"""
import torch          # MUST be imported BEFORE pandas/numpy on this machine.
#                       conda's numpy/pandas load Intel MKL (libiomp5md.dll)
#                       first, after which torch's shm.dll fails to resolve
#                       (WinError 127). Importing torch first fixes it.
#                       Also requires KMP_DUPLICATE_LIB_OK=TRUE in the env.
import argparse
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_BOOT = 256          # bootstrap replicates fitted in parallel on the GPU
EPOCHS = 1500
LR = 0.05
L2_DRIVER = 1e-3
L2_CAR = 1e-3
L2_INTER = 1e-2       # interactions shrunk harder — they are the easiest to overfit
TRACK_COLS = ["straight_demand", "slow_demand", "high_speed_demand",
              "traction_demand", "deg_severity"]


def load(target: str):
    """Build padded per-event orderings. target='quali' or 'race'."""
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w)
    if target == "quali":
        w["t"] = pd.to_timedelta(w["quali_time"], errors="coerce").dt.total_seconds()
    else:
        w["t"] = pd.to_timedelta(w["race_pace"], errors="coerce").dt.total_seconds()
    w = w.dropna(subset=["t", "team"]).copy()
    w["team_season"] = w["team"].astype(str) + "|" + w["season"].astype(str)

    # continuous wetness if the real weather extraction exists, else the flag
    wet = np.zeros(len(w))
    wp = PROCESSED_DIR.parent / "raw" / "results"
    frames = [pd.read_csv(p) for p in sorted(wp.glob("weather_*.csv"))]
    if frames:
        ww = pd.concat(frames, ignore_index=True)
        col = "rainfall_fraction" if "rainfall_fraction" in ww.columns else None
        if col:
            w = w.merge(ww[["season", "round", col]], on=["season", "round"], how="left")
            wet = w[col].fillna(0.0).values
    elif "is_wet_event" in w.columns:
        wet = w["is_wet_event"].fillna(0).astype(float).values
    w["wet_frac"] = wet

    for c in TRACK_COLS:
        if c not in w.columns:
            w[c] = 0.0
        w[c] = w[c].fillna(w[c].median() if w[c].notna().any() else 0.0)
        # centre so the interaction is a deviation, not a level
        w[c] = w[c] - w[c].mean()

    drivers = sorted(w["driver"].unique())
    cars = sorted(w["team_season"].unique())
    di = {d: i for i, d in enumerate(drivers)}
    ci = {c: i for i, c in enumerate(cars)}

    events = sorted(w["event_idx"].unique())
    ei = {e: i for i, e in enumerate(events)}
    maxn = int(w.groupby("event_idx").size().max())
    E = len(events)

    D_idx = np.full((E, maxn), -1, dtype=np.int64)
    C_idx = np.full((E, maxn), -1, dtype=np.int64)
    mask = np.zeros((E, maxn), dtype=bool)
    wet_e = np.zeros(E, dtype=np.float32)
    demand = np.zeros((E, len(TRACK_COLS)), dtype=np.float32)
    season_e = np.zeros(E, dtype=np.int64)

    for eidx, g in w.groupby("event_idx"):
        i = ei[eidx]
        g = g.sort_values("t")          # fastest first == finishing order
        n = len(g)
        D_idx[i, :n] = [di[x] for x in g["driver"]]
        C_idx[i, :n] = [ci[x] for x in g["team_season"]]
        mask[i, :n] = True
        wet_e[i] = float(g["wet_frac"].iloc[0])
        demand[i] = g[TRACK_COLS].iloc[0].values.astype(np.float32)
        season_e[i] = int(g["season"].iloc[0])
    return dict(w=w, drivers=drivers, cars=cars, D=D_idx, C=C_idx, mask=mask,
                wet=wet_e, demand=demand, season=season_e, events=np.array(events))


def pl_loss(score, mask, ev_w):
    """Batched Plackett-Luce negative log-likelihood.

    score: [B,E,N] with entries already in finishing order (best first).
    Returns a per-replicate scalar. Uses the standard sequential form
    LL = Σ_i [ s_i - logsumexp(s_i..s_n) ], vectorised via a reverse cumulative
    logsumexp so the whole field contributes, not just the top pair."""
    neg = torch.where(mask, score, torch.tensor(-1e9, device=score.device))
    # reverse cumulative logsumexp over the position axis
    rev = torch.flip(neg, dims=[-1])
    rc = torch.logcumsumexp(rev, dim=-1)
    denom = torch.flip(rc, dims=[-1])          # denom[...,i] = lse(s_i..s_n)
    ll = torch.where(mask, score - denom, torch.zeros_like(score))
    per_event = ll.sum(-1)                      # [B,E]
    return -(per_event * ev_w).sum(-1)          # [B]


def fit(data, train_mask, n_boot=N_BOOT, epochs=EPOCHS, seed=0, verbose=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    E, N = data["D"].shape
    nD, nC = len(data["drivers"]), len(data["cars"])
    K = len(TRACK_COLS)

    D = torch.tensor(data["D"], device=DEV).clamp(min=0)
    C = torch.tensor(data["C"], device=DEV).clamp(min=0)
    M = torch.tensor(data["mask"], device=DEV)
    wet = torch.tensor(data["wet"], device=DEV).view(1, E, 1)
    dem = torch.tensor(data["demand"], device=DEV)              # [E,K]

    # event weights: replicate 0 is the point estimate (all train events, w=1);
    # replicates 1..B-1 are event-level (cluster) bootstrap resamples
    base = torch.tensor(train_mask.astype(np.float32), device=DEV)
    W = base.repeat(n_boot, 1)
    if n_boot > 1:
        counts = torch.poisson(torch.ones(n_boot - 1, E), generator=g).to(DEV)
        W[1:] = base * counts

    drv = torch.zeros(n_boot, nD, device=DEV, requires_grad=True)
    car = torch.zeros(n_boot, nC, device=DEV, requires_grad=True)
    wsk = torch.zeros(n_boot, nD, device=DEV, requires_grad=True)
    tsk = torch.zeros(n_boot, nD, K, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([drv, car, wsk, tsk], lr=LR)

    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        s = drv[:, D] + car[:, C]                       # [B,E,N]
        s = s + wsk[:, D] * wet
        s = s + torch.einsum("benk,ek->ben", tsk[:, D], dem)
        nll = pl_loss(s, M.unsqueeze(0), W)
        pen = (L2_DRIVER * drv.pow(2).sum(-1) + L2_CAR * car.pow(2).sum(-1)
               + L2_INTER * (wsk.pow(2).sum(-1) + tsk.pow(2).sum((-1, -2))))
        (nll + pen).sum().backward()
        opt.step()
        with torch.no_grad():                            # identifiability: centre
            drv -= drv.mean(-1, keepdim=True)
        if verbose and (ep + 1) % 500 == 0:
            print(f"    epoch {ep+1}/{epochs}  mean NLL {nll.mean().item():.1f}")
    return {k: v.detach() for k, v in
            dict(driver=drv, car=car, wet=wsk, track=tsk).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="quali", choices=["quali", "race"])
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    print(f"device={DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV == "cuda" else ""))
    data = load(args.target)
    E = data["D"].shape[0]
    print(f"{E} events, {len(data['drivers'])} drivers, {len(data['cars'])} team-seasons, "
          f"target={args.target}")

    # ---------- full fit (all events) for the published ratings ----------
    print(f"\nFitting {args.boot} bootstrap replicates in parallel on {DEV}...")
    import time
    t0 = time.time()
    par = fit(data, np.ones(E, dtype=bool), n_boot=args.boot, epochs=args.epochs)
    print(f"  done in {time.time()-t0:.1f}s")

    drv = par["driver"].cpu().numpy()
    point, lo, hi = drv[0], np.percentile(drv[1:], 2.5, axis=0), np.percentile(drv[1:], 97.5, axis=0)
    w = data["w"]
    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    nev = w.groupby("driver").size()
    out = pd.DataFrame({"driver": data["drivers"], "pl_rating": point,
                        "ci_lo": lo, "ci_hi": hi})
    out["driver_name"] = out["driver"].map(name)
    out["n_events"] = out["driver"].map(nev)
    out = out[out["n_events"] >= 20].sort_values("pl_rating", ascending=False).reset_index(drop=True)
    out.to_csv(PROCESSED_DIR / f"neural_pl_ratings_{args.target}.csv", index=False)

    print(f"\nDRIVER RATING ({args.target} order, Plackett-Luce, event-bootstrap CI)")
    print(f"  {'#':>2} {'drv':4s} {'name':22s} {'rating':>7s} {'95% CI':>16s} {'n':>4s}")
    for i, r in out.head(15).iterrows():
        print(f"  {i+1:>2} {r.driver:4s} {str(r.driver_name)[:22]:22s} {r.pl_rating:7.3f} "
              f"[{r.ci_lo:6.3f},{r.ci_hi:6.3f}] {int(r.n_events):4d}")
    sep = sum(1 for i in range(min(11, len(out) - 1))
              if out.ci_lo.iloc[i] > out.ci_hi.iloc[i + 1])
    print(f"\n  adjacent pairs separable at 95%: {sep}/{min(11, len(out)-1)}")

    # car ratings
    car = par["car"].cpu().numpy()
    cdf = pd.DataFrame({"team_season": data["cars"], "car_rating": car[0],
                        "ci_lo": np.percentile(car[1:], 2.5, axis=0),
                        "ci_hi": np.percentile(car[1:], 97.5, axis=0)})
    cdf["team"] = cdf.team_season.str.split("|").str[0]
    cdf["season"] = cdf.team_season.str.split("|").str[1].astype(int)
    cdf.to_csv(PROCESSED_DIR / f"neural_pl_car_{args.target}.csv", index=False)
    print("\n  fastest car per recent season (reality check: RB 2023, McLaren 2025):")
    for s in [2022, 2023, 2024, 2025, 2026]:
        sub = cdf[cdf.season == s].sort_values("car_rating", ascending=False)
        if len(sub):
            print(f"    {s}: {sub.iloc[0].team}")

    # variance share
    vd, vc = point.var(), car[0].var()
    print(f"\n  variance share: driver {vd/(vd+vc)*100:.0f}% / car {vc/(vd+vc)*100:.0f}%")

    # ---------- walk-forward validation vs the FREE persistence baseline ----------
    print("\n" + "=" * 72)
    print("WALK-FORWARD VALIDATION — vs the free persistence baseline (not 50%)")
    print("=" * 72)
    seasons = sorted(w["season"].unique())
    rows = []
    for Y in [s for s in seasons if s >= 2021]:
        tr = data["season"] < Y
        if tr.sum() < 60:
            continue
        p = fit(data, tr, n_boot=1, epochs=args.epochs, verbose=False)
        dv = p["driver"][0].cpu().numpy()
        dpos = {d: i for i, d in enumerate(data["drivers"])}
        te = w[w.season == Y]
        for (s, r, t), gg in te.groupby(["season", "round", "team"]):
            gg = gg.dropna(subset=["quali_delta_sec", "rolling_quali_delta_mean"]).sort_values("driver")
            if len(gg) != 2:
                continue
            a, b = gg.iloc[0], gg.iloc[1]
            if a.quali_delta_sec == 0:
                continue
            truth = a.quali_delta_sec < 0
            rows.append({
                "season": Y, "d_a": a.driver, "d_b": b.driver,
                "model": (dv[dpos[a.driver]] > dv[dpos[b.driver]]) == truth,
                "persist": ((a.rolling_quali_delta_mean - b.rolling_quali_delta_mean) < 0) == truth})
    V = pd.DataFrame(rows)
    if len(V):
        m, p = V.model.mean(), V.persist.mean()
        drivers = np.unique(np.concatenate([V.d_a, V.d_b]))
        di2 = {d: i for i, d in enumerate(drivers)}
        ia = V.d_a.map(di2).values; ib = V.d_b.map(di2).values
        rng = np.random.default_rng(0); diffs = []
        for _ in range(4000):
            cnt = np.bincount(rng.integers(0, len(drivers), len(drivers)), minlength=len(drivers))
            wt = cnt[ia] * cnt[ib]; ssum = wt.sum()
            if ssum:
                diffs.append(((V.model.values.astype(float) - V.persist.values.astype(float)) * wt).sum() / ssum)
        diffs = np.array(diffs)
        print(f"  n={len(V)} teammate pairs over {V.season.nunique()} held-out seasons")
        print(f"  neural PL model : {m*100:.1f}%")
        print(f"  persistence     : {p*100:.1f}%   <-- free, no model")
        print(f"  Δ = {(m-p)*100:+.1f}pp   dyadic 95% CI [{np.percentile(diffs,2.5)*100:+.1f}, "
              f"{np.percentile(diffs,97.5)*100:+.1f}]pp   P(model better)={np.mean(diffs>0):.3f}")
        verdict = ("BEATS persistence" if np.percentile(diffs, 2.5) > 0
                   else "does NOT beat persistence (honest negative)")
        print(f"  VERDICT: {verdict}")
        V.to_csv(PROCESSED_DIR / f"neural_pl_validation_{args.target}.csv", index=False)
    print(f"\nSaved: neural_pl_ratings_{args.target}.csv, neural_pl_car_{args.target}.csv")


if __name__ == "__main__":
    main()
