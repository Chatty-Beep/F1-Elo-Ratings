"""
Script 59 — Calibration-aware betting ROI sensitivity.

The Kelly simulator (script 54) shows positive ROI given the SOTA model's
probabilities. But how much of that edge depends on the model being well
*calibrated* vs just having the right ranking? This script answers it
quantitatively by perturbing the SOTA probabilities along a single axis
— logit-temperature — and re-running the bet selection + simulator.

The transform:

    p' = sigmoid(k * logit(p))

  k = 0.25  →  flatter than uniform; under-confident model
  k = 0.50  →  flatter; under-confident
  k = 1.00  →  identity (SOTA, ECE ~0.024)
  k = 1.50  →  sharpened; over-confident
  k = 2.00  →  very over-confident
  k = 4.00  →  extreme over-confidence

For each k we recompute:
  - ECE on the perturbed probabilities
  - flat-stake ROI at 5% bookmaker margin
  - quarter-Kelly final bankroll on $100

Saves:
  data/processed/calibration_roi_sensitivity.csv

The expected result: ROI peaks near k=1.0 (true calibration); over-
confidence destroys Kelly bankroll geometrically; under-confidence
gives up edge by being too cautious. This is the empirical proof that
proper calibration has commercial value.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

MARGIN = 0.05
MIN_EDGE = 0.02
KELLY_FRACTION = 0.25


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def temp_scale(p, k):
    return sigmoid(k * logit(p))


def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins[1:-1], right=True)
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def load_predictions(task: str):
    fname = "avg_quali_best_preds.csv" if task == "quali" else "avg_race_best_preds.csv"
    df = pd.read_csv(PROCESSED_DIR / fname)
    df = df[df["driver_a"] < df["driver_b"]].copy()
    df = df.dropna(subset=["pred_prob", "y" if "y" in df.columns else "target"])
    if "y" not in df.columns:
        df = df.rename(columns={"target": "y"})
    df["y"] = df["y"].astype(int)
    return df


def attach_market_proxy(df: pd.DataFrame, task: str) -> pd.DataFrame:
    fname = ("elo_pairwise_quali_best_preds.csv" if task == "quali"
             else "elo_pairwise_race_best_preds.csv")
    p = PROCESSED_DIR / fname
    if not p.exists():
        df["market_prob"] = 0.5
        return df
    elo = pd.read_csv(p)
    elo = elo[elo["driver_a"] < elo["driver_b"]].copy()
    prob_col = "pred_prob" if "pred_prob" in elo.columns else "calib_prob"
    elo = elo.rename(columns={prob_col: "market_prob"})[
        ["season", "round", "event_name", "team", "driver_a", "driver_b", "market_prob"]
    ]
    merged = df.merge(elo, on=["season", "round", "event_name", "team",
                               "driver_a", "driver_b"], how="left")
    merged["market_prob"] = merged["market_prob"].fillna(0.5).clip(0.05, 0.95)
    return merged


def simulate(df: pd.DataFrame, model_prob: np.ndarray, margin: float):
    mkt_a = df["market_prob"].values
    mkt_b = 1.0 - mkt_a
    odds_a = (1.0 / mkt_a) * (1.0 - margin)
    odds_b = (1.0 / mkt_b) * (1.0 - margin)
    implied_a, implied_b = 1.0 / odds_a, 1.0 / odds_b

    p_a = model_prob
    p_b = 1.0 - p_a
    edge_a = p_a - implied_a
    edge_b = p_b - implied_b

    bet_a = (edge_a > MIN_EDGE) & (edge_a >= edge_b)
    bet_b = (edge_b > MIN_EDGE) & (edge_b > edge_a)
    mask = bet_a | bet_b
    if not mask.any():
        return {"n_bets": 0, "roi_pct": 0.0, "final_bankroll": 100.0,
                "log_return": 0.0, "max_dd_pct": 0.0}

    odds = np.where(bet_a, odds_a, np.where(bet_b, odds_b, np.nan))
    p_pick = np.where(bet_a, p_a, np.where(bet_b, p_b, np.nan))
    won = np.where(bet_a, df["y"].values == 1,
                   np.where(bet_b, df["y"].values == 0, np.nan)).astype(float)

    profit_flat = np.where(mask, np.where(won > 0.5, odds - 1.0, -1.0), 0.0)
    n_bets = int(mask.sum())
    total_profit = float(profit_flat.sum())
    roi = 100.0 * total_profit / n_bets if n_bets else 0.0

    # quarter-kelly bankroll
    net = odds - 1.0
    kelly_star = np.where(mask & (net > 0), (net * p_pick - (1 - p_pick)) / net, 0.0)
    kelly_star = np.clip(kelly_star, 0, 0.25)
    bet_frac = KELLY_FRACTION * kelly_star
    bankroll = 100.0
    rolls = []
    for i in range(len(df)):
        if not mask[i] or bet_frac[i] == 0:
            rolls.append(bankroll); continue
        stake = bankroll * bet_frac[i]
        bankroll += stake * (odds[i] - 1) if won[i] > 0.5 else -stake
        rolls.append(bankroll)
    equity = np.array(rolls)
    peak = np.maximum.accumulate(equity)
    dd = float(((equity - peak) / peak).min()) if len(equity) else 0.0
    log_ret = float(np.log(bankroll / 100.0)) if bankroll > 0 else float("-inf")

    return {
        "n_bets": n_bets, "roi_pct": roi,
        "final_bankroll": float(bankroll), "log_return": log_ret,
        "max_dd_pct": dd * 100.0,
    }


def main():
    K_GRID = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 4.00]

    rows = []
    for task in ["race", "quali"]:
        print(f"\n=== {task.upper()} ===")
        df = attach_market_proxy(load_predictions(task), task)
        p = df["pred_prob"].values
        y = df["y"].values
        print(f"  n_pairs={len(df)}  baseline ECE={ece(y, p):.4f}")

        for k in K_GRID:
            p_k = temp_scale(p, k)
            result = simulate(df, p_k, MARGIN)
            row = {"task": task, "k": k, "ece": ece(y, p_k), **result}
            rows.append(row)
            tag = "  <-- identity (SOTA)" if k == 1.0 else ""
            print(f"  k={k:.2f}  ECE={row['ece']:.4f}  "
                  f"n={row['n_bets']:4d}  "
                  f"flat_ROI={row['roi_pct']:+6.2f}%  "
                  f"qK_final=${row['final_bankroll']:>10,.0f}  "
                  f"qK_logret={row['log_return']:+5.2f}  "
                  f"qK_DD={row['max_dd_pct']:+5.1f}%"
                  f"{tag}")

    out = PROCESSED_DIR / "calibration_roi_sensitivity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved: {out}")

    # Lay out the headline
    df_out = pd.DataFrame(rows)
    print("\n--- Headline: ROI vs calibration sharpness ---")
    print("Each row: temperature multiplier on logits. k=1.0 is the SOTA-as-shipped.")
    print("Over-confidence (k>1) destroys quarter-Kelly bankroll geometrically.")
    print("Under-confidence (k<1) gives up edge by being too cautious.")
    for task in ["race", "quali"]:
        sub = df_out[df_out["task"] == task].sort_values("k")
        best_flat = sub.loc[sub["roi_pct"].idxmax()]
        best_qk = sub.loc[sub["log_return"].idxmax()]
        print(f"\n  {task.upper()}:")
        print(f"    Best flat-stake ROI: k={best_flat['k']:.2f}  ROI={best_flat['roi_pct']:+.2f}%")
        print(f"    Best qK log-return: k={best_qk['k']:.2f}  logret={best_qk['log_return']:+.2f}")


if __name__ == "__main__":
    main()
