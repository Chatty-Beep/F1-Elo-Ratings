"""
Script 63 — Session-update prediction for the upcoming race.

Combines the model's prior race forecast (from script 55 / `next_race_predictions.csv`)
with whatever live session data has been loaded (script 61 outputs in
`data/processed/live_event/`) to produce updated win / podium / constructor
probabilities BEFORE the race starts.

Method (geometric blend in probability space):

    log p_blend(d)  =  α_model · log p_model(d)
                    +  α_SQ    · log p_SQ(d)
                    +  α_FP1   · log p_FP1(d)
                    +  ...

    p_blend = softmax(log p_blend)

where p_model is the prior from script 55, p_SQ is a softmax over
−rank_in_SQ (i.e. higher = pole), and similarly for other sessions.

Default weights reflect informational value:
    α_model = 0.40   — long-history pairwise + grid model
    α_SQ    = 0.45   — sets the sprint grid; very informative for race
    α_FP1   = 0.15   — first track running; useful but full of noise

Podium probabilities are obtained by Monte-Carlo Plackett-Luce sampling
from the blended win-probability vector (5,000 samples).

Constructor probability = sum of per-driver win probs within team.

Usage:
    python scripts/63_session_update_predict.py --season 2026 --round 4
    python scripts/63_session_update_predict.py --weights 0.5,0.4,0.1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

EPS = 1e-12

DEFAULT_TEMPS = {  # softmax temperature for rank-based session prob
    "FP1": 5.0,
    "SQ": 5.0,   # sprint quali ~= mini quali, strong signal
    "S":  5.5,
    "Q":  4.5,   # main quali — strongest signal of all
}

DEFAULT_WEIGHTS = {
    "model": 0.40,
    "FP1":   0.15,
    "SQ":    0.45,
    "S":     0.0,   # not yet run for Miami at write-time
    "Q":     0.0,
}


def load_model_prior(season: int, rnd: int) -> pd.DataFrame:
    p = PROCESSED_DIR / "next_race_predictions.csv"
    if not p.exists():
        raise SystemExit("next_race_predictions.csv missing — run script 55 first")
    df = pd.read_csv(p)
    df = df[(df["season"] == season) & (df["round"] == rnd)].copy()
    if df.empty:
        raise SystemExit(f"No model prior for {season} R{rnd}")
    df["p_model"] = df["win_prob"]
    return df[["driver", "team", "pred_rank", "pred_position_score",
               "p_model", "podium_prob", "fair_odds"]].copy()


def load_session_ranking(season: int, rnd: int, code: str) -> pd.DataFrame | None:
    p = PROCESSED_DIR / "live_event" / f"{season}_R{rnd}_{code}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = df.dropna(subset=["fastest_lap_time_s"])
    if df.empty:
        return None
    # Rank 1 = fastest
    df["session_rank"] = df["fastest_lap_time_s"].rank(method="min")
    return df[["driver", "team", "fastest_lap_time_s", "session_rank"]].copy()


def session_softmax(ranking: pd.DataFrame, temperature: float) -> dict:
    """rank-based softmax → {driver: prob}, sums to 1."""
    r = ranking["session_rank"].values
    z = -r / temperature
    z = z - z.max()
    p = np.exp(z); p /= p.sum()
    return dict(zip(ranking["driver"].values, p))


def blend(prior: pd.DataFrame, session_probs: dict[str, dict], weights: dict) -> pd.DataFrame:
    out = prior.copy()
    drivers = out["driver"].tolist()

    log_blend = weights["model"] * np.log(np.clip(out["p_model"].values, EPS, 1.0))

    for sess_name, probmap in session_probs.items():
        w = weights.get(sess_name, 0.0)
        if w <= 0 or not probmap:
            continue
        # build aligned vector; drivers missing from session get small fallback
        fallback = min(probmap.values()) * 0.5 if probmap else EPS
        vec = np.array([probmap.get(d, fallback) for d in drivers])
        log_blend = log_blend + w * np.log(np.clip(vec, EPS, 1.0))

    log_blend = log_blend - log_blend.max()
    p = np.exp(log_blend); p /= p.sum()
    out["p_blend"] = p
    out["fair_odds_blend"] = (1.0 / np.clip(p, EPS, 1.0)).round(2)
    return out


def monte_carlo_podium(probs: np.ndarray, n_mc: int = 5000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(probs)
    counts = np.zeros(n)
    for _ in range(n_mc):
        remaining = np.arange(n)
        w = probs.copy()
        for _pos in range(3):
            p = w[remaining] / w[remaining].sum()
            pick_local = rng.choice(len(remaining), p=p)
            counts[remaining[pick_local]] += 1
            remaining = np.delete(remaining, pick_local)
    return counts / n_mc


def constructor_probs(blend_df: pd.DataFrame) -> pd.DataFrame:
    g = blend_df.groupby("team")["p_blend"].sum().reset_index()
    g["fair_odds"] = (1.0 / np.clip(g["p_blend"], EPS, 1.0)).round(2)
    return g.sort_values("p_blend", ascending=False).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int, default=2026)
    p.add_argument("--round", type=int, default=4)
    p.add_argument("--weights", default=None,
                   help="Comma-separated as model,FP1,SQ,S,Q (will be normalised)")
    args = p.parse_args()

    weights = dict(DEFAULT_WEIGHTS)
    if args.weights:
        vals = [float(x) for x in args.weights.split(",")]
        keys = ["model", "FP1", "SQ", "S", "Q"]
        weights = dict(zip(keys, vals))
    s_w = sum(weights.values())
    if s_w <= 0:
        raise SystemExit("All weights are zero")
    weights = {k: v / s_w for k, v in weights.items()}

    print("=== Weights ===")
    for k, v in weights.items():
        print(f"  {k:7s}  {v:.3f}")
    print()

    prior = load_model_prior(args.season, args.round)
    print(f"Loaded model prior: {len(prior)} drivers")

    session_probs = {}
    for code, temp in DEFAULT_TEMPS.items():
        rank = load_session_ranking(args.season, args.round, code)
        if rank is None:
            print(f"  {code}: no data")
            continue
        sm = session_softmax(rank, temp)
        session_probs[code] = sm
        print(f"  {code}: {len(rank)} drivers, top-3 by session: "
              f"{', '.join(rank.sort_values('session_rank').head(3)['driver'].tolist())}")

    blended = blend(prior, session_probs, weights)
    blended = blended.sort_values("p_blend", ascending=False).reset_index(drop=True)
    blended["pred_rank_blend"] = np.arange(1, len(blended) + 1)

    # Podium prob via Monte Carlo
    raw_podium = monte_carlo_podium(blended["p_blend"].values)
    # Apply isotonic podium calibrator if available
    cal_path = PROCESSED_DIR / "podium_calibrator.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
        blended["podium_prob_blend"] = np.interp(
            raw_podium, cal["raw_p"].values, cal["calibrated_p"].values).round(4)
    else:
        blended["podium_prob_blend"] = raw_podium.round(4)

    # Display
    print("\n" + "=" * 90)
    print(f" {args.season} R{args.round}  blended grid prediction")
    print("=" * 90)
    cols = ["pred_rank_blend", "driver", "team",
            "p_model", "p_blend", "fair_odds_blend", "podium_prob_blend"]
    print(blended[cols].to_string(
        index=False,
        formatters={"p_model": "{:.4f}".format, "p_blend": "{:.4f}".format,
                    "fair_odds_blend": "{:.2f}".format,
                    "podium_prob_blend": "{:.3f}".format}))

    # Constructor markets
    cons = constructor_probs(blended)
    print("\n=== Constructor (winner = at least one of two drivers wins) ===")
    print(cons.to_string(index=False,
                         formatters={"p_blend": "{:.4f}".format,
                                     "fair_odds": "{:.2f}".format}))

    # Save
    out_path = PROCESSED_DIR / "session_update_predictions.csv"
    blended[cols + ["pred_rank", "fair_odds"]].assign(
        season=args.season, round=args.round).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    cons_path = PROCESSED_DIR / "session_update_constructor.csv"
    cons.assign(season=args.season, round=args.round).to_csv(cons_path, index=False)
    print(f"Saved: {cons_path}")


if __name__ == "__main__":
    main()
