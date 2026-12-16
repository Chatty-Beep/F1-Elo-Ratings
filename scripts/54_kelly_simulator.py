"""
Script 54 — Betting simulator with honest market proxy + bootstrap CIs.

Key upgrades over the first-pass version:
  1. Market proxy is **h2h_elo** predictions instead of rolling_winrate.
     H2H Elo is a classical unsophisticated baseline that a real bookmaker
     would plausibly use for opening lines.  Our `race_avg` / `quali_avg`
     SOTA has strictly more features than h2h_elo, so the edge measured
     here is the commercial value of those extra features specifically.
  2. **Event-block bootstrap** on ROI (N_BOOT=1000).  Gives a 95% CI so
     "+50% ROI" can be judged for statistical significance.  Resamples
     by event (not by bet) because within-event bets are correlated.
  3. **Edge-tier analysis**: separate bets into 4 quartiles by |model_edge|.
     A genuine model should have higher win rate on higher-edge bets.  If
     low-edge and high-edge bets hit the same rate, the edge signal is noise.
  4. Per-event profit aggregation.
  5. Honest caveats documented in output.

Saves:
  data/processed/kelly_summary.csv
  data/processed/kelly_equity_curve.csv
  data/processed/kelly_bootstrap_ci.csv
  data/processed/kelly_edge_tier.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

MIN_EDGE = 0.02
KELLY_FRACTION = 0.25
N_BOOT = 1000
RNG = np.random.default_rng(0)


# ─── Data loading ────────────────────────────────────────────────────────────

def load_model_preds(task: str, fname: str) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / fname)
    df = df[df["driver_a"] < df["driver_b"]].copy()
    tgt_col = "y" if "y" in df.columns else "target"
    prob_col = None
    for c in ["pred_prob", "calib_prob", "stack_prob"]:
        if c in df.columns:
            prob_col = c
            break
    df = df.dropna(subset=[prob_col, tgt_col]).copy()
    df["model_prob"] = df[prob_col].clip(1e-6, 1 - 1e-6)
    df["y"] = df[tgt_col].astype(int)
    df["task"] = task
    return df[["season", "round", "event_name", "team", "driver_a", "driver_b",
               "model_prob", "y", "task"]]


def attach_market_proxy(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Market proxy = h2h_elo predictions. Classical Elo is a reasonable
    stand-in for bookmaker baseline lines, and uses strictly less info than
    our SOTA model so the edge measure is genuinely about the extra features."""
    fname = ("elo_pairwise_quali_best_preds.csv" if task == "quali"
             else "elo_pairwise_race_best_preds.csv")
    path = PROCESSED_DIR / fname
    if not path.exists():
        df["market_prob"] = 0.5
        return df

    elo = pd.read_csv(path)
    elo = elo[elo["driver_a"] < elo["driver_b"]].copy()
    prob_col = "pred_prob" if "pred_prob" in elo.columns else "calib_prob"
    elo = elo.rename(columns={prob_col: "market_prob"})[
        ["season", "round", "event_name", "team", "driver_a", "driver_b", "market_prob"]
    ]
    merged = df.merge(
        elo, on=["season", "round", "event_name", "team", "driver_a", "driver_b"],
        how="left"
    )
    merged["market_prob"] = merged["market_prob"].fillna(0.5).clip(0.05, 0.95)
    return merged


# ─── Betting mechanics ───────────────────────────────────────────────────────

def pick_bets(df: pd.DataFrame, margin: float, min_edge: float = MIN_EDGE):
    mkt_a = df["market_prob"].values
    mkt_b = 1.0 - mkt_a
    odds_a = (1.0 / mkt_a) * (1.0 - margin)
    odds_b = (1.0 / mkt_b) * (1.0 - margin)
    implied_a, implied_b = 1.0 / odds_a, 1.0 / odds_b

    model_p_a = df["model_prob"].values
    model_p_b = 1.0 - model_p_a

    edge_a = model_p_a - implied_a
    edge_b = model_p_b - implied_b

    bet_a = (edge_a > min_edge) & (edge_a >= edge_b)
    bet_b = (edge_b > min_edge) & (edge_b > edge_a)
    mask = bet_a | bet_b

    side = np.where(bet_a, "a", np.where(bet_b, "b", "none"))
    odds_pick = np.where(bet_a, odds_a, np.where(bet_b, odds_b, np.nan))
    p_pick    = np.where(bet_a, model_p_a, np.where(bet_b, model_p_b, np.nan))
    edge_pick = np.where(bet_a, edge_a,    np.where(bet_b, edge_b,    np.nan))
    won = np.where(bet_a, df["y"].values == 1,
                   np.where(bet_b, df["y"].values == 0, np.nan)).astype(float)
    return side, odds_pick, p_pick, edge_pick, won, mask


def simulate_flat(df: pd.DataFrame, margin: float):
    df = df.sort_values(["season", "round"]).reset_index(drop=True).copy()
    side, odds, p, edge, won, mask = pick_bets(df, margin)
    df["bet_side"] = side
    df["odds_on_pick"] = odds
    df["edge_on_pick"] = edge
    df["won"] = won

    profit = np.where(mask, np.where(won > 0.5, odds - 1.0, -1.0), 0.0)
    df["unit_profit"] = profit
    df["cum_profit"] = np.cumsum(profit)

    n = int(mask.sum())
    if n == 0:
        return df, {"margin": margin, "n_bets": 0, "scheme": "flat"}

    bets = df[mask]
    total_profit = float(bets["unit_profit"].sum())
    roi = 100 * total_profit / n  # ROI on turnover with 1u stakes = profit/n
    wr = float((bets["won"] > 0.5).mean())
    sharpe = (bets["unit_profit"].mean() / bets["unit_profit"].std()
              * np.sqrt(n)) if bets["unit_profit"].std() > 0 else np.nan

    equity = df["cum_profit"].values
    peak = np.maximum.accumulate(equity)
    dd = float((equity - peak).min())

    return df, {
        "scheme": "flat_1u", "margin": margin, "n_bets": n,
        "total_profit_units": round(total_profit, 2),
        "avg_profit_per_bet": round(total_profit / n, 4),
        "roi_pct": round(roi, 2),
        "win_rate": round(wr, 4),
        "avg_edge": round(float(bets["edge_on_pick"].mean()), 4),
        "avg_odds": round(float(bets["odds_on_pick"].mean()), 3),
        "max_drawdown_units": round(dd, 2),
        "sharpe": round(float(sharpe), 3) if not np.isnan(sharpe) else None,
    }


def simulate_kelly(df: pd.DataFrame, margin: float,
                   kelly_frac: float = KELLY_FRACTION,
                   initial_bankroll: float = 100.0):
    df = df.sort_values(["season", "round"]).reset_index(drop=True).copy()
    side, odds, p, edge, won, mask = pick_bets(df, margin)

    net = odds - 1.0
    kelly_star = np.where(mask & (net > 0), (net * p - (1 - p)) / net, 0.0)
    kelly_star = np.clip(kelly_star, 0, 0.25)
    bet_frac = kelly_frac * kelly_star

    bankroll = initial_bankroll
    rolls = []
    for i in range(len(df)):
        if bet_frac[i] == 0:
            rolls.append(bankroll); continue
        stake = bankroll * bet_frac[i]
        bankroll += stake * (odds[i] - 1) if won[i] > 0.5 else -stake
        rolls.append(bankroll)

    n = int(mask.sum())
    if n == 0:
        return df, {"margin": margin, "n_bets": 0, "scheme": "quarter_kelly"}
    equity = np.array(rolls)
    peak = np.maximum.accumulate(equity)
    dd_pct = float(((equity - peak) / peak).min())
    log_ret = float(np.log(bankroll / initial_bankroll))
    return df, {
        "scheme": "quarter_kelly", "margin": margin, "n_bets": n,
        "final_bankroll": round(bankroll, 2),
        "total_log_return": round(log_ret, 3),
        "avg_log_return_per_bet": round(log_ret / n, 5),
        "max_drawdown_pct": round(dd_pct * 100, 2),
    }


# ─── Bootstrap CI on ROI (event-block) ───────────────────────────────────────

def bootstrap_roi_ci(df: pd.DataFrame, margin: float, n_boot: int = N_BOOT):
    df = df.copy()
    _, _, _, _, _, mask = pick_bets(df, margin)
    df["mask"] = mask
    side, odds, p, edge, won, _ = pick_bets(df, margin)
    df["unit_profit"] = np.where(mask, np.where(won > 0.5, odds - 1.0, -1.0), 0.0)

    # aggregate to event level: profit and bet count per event
    evt = df.groupby(["season", "round"], as_index=False).agg(
        event_profit=("unit_profit", "sum"),
        event_bets=("mask", "sum"),
    )
    events = evt.values  # rows = (season, round, profit, n_bets)
    n_events = len(events)
    if n_events < 5:
        return None

    rois = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n_events, size=n_events)
        sample = events[idx]
        total_profit = sample[:, 2].sum()
        total_bets   = sample[:, 3].sum()
        if total_bets <= 0:
            continue
        rois.append(100.0 * total_profit / total_bets)
    if not rois:
        return None
    rois = np.array(rois)
    return {
        "roi_point": float((evt["event_profit"].sum() / max(evt["event_bets"].sum(), 1)) * 100),
        "roi_ci_low": float(np.percentile(rois, 2.5)),
        "roi_ci_high": float(np.percentile(rois, 97.5)),
        "n_events": n_events,
        "n_bootstraps": len(rois),
    }


# ─── Edge-tier analysis ──────────────────────────────────────────────────────

def edge_tier_analysis(df: pd.DataFrame, margin: float):
    df = df.copy()
    side, odds, p, edge, won, mask = pick_bets(df, margin)
    df["edge"] = edge
    df["odds"] = odds
    df["won"] = won
    df["mask"] = mask
    bets = df[mask].copy()
    if len(bets) < 8:
        return pd.DataFrame()

    bets["tier"] = pd.qcut(bets["edge"], q=4, labels=["q1_lowest", "q2", "q3", "q4_highest"])
    rows = []
    for tier, g in bets.groupby("tier", observed=True):
        g = g.dropna(subset=["won"])
        n = len(g)
        if n == 0:
            continue
        profit = float(((g["won"] > 0.5) * (g["odds"] - 1) - (g["won"] <= 0.5)).sum())
        wr = float((g["won"] > 0.5).mean())
        rows.append({
            "tier": str(tier),
            "edge_min": round(float(g["edge"].min()), 4),
            "edge_max": round(float(g["edge"].max()), 4),
            "avg_edge": round(float(g["edge"].mean()), 4),
            "n": n,
            "win_rate": round(wr, 4),
            "total_profit_units": round(profit, 2),
            "avg_profit_per_bet": round(profit / n, 4),
        })
    return pd.DataFrame(rows)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading SOTA predictions + h2h_elo market proxy...")
    quali = attach_market_proxy(load_model_preds("quali", "avg_quali_best_preds.csv"), "quali")
    race  = attach_market_proxy(load_model_preds("race",  "avg_race_best_preds.csv"),  "race")
    print(f"  quali matchups: {len(quali)}   race matchups: {len(race)}")
    for label, d in [("quali", quali), ("race", race)]:
        edge_mean = float(abs(d['model_prob'] - d['market_prob']).mean())
        print(f"  {label:5s}  avg |model - h2h_elo|: {edge_mean:.4f}  "
              f"(model vs h2h_elo log-loss gap = structural edge)")
    print()

    all_summary = []
    all_ci = []
    all_tier = []
    equity_rows = []

    for task_label, df in [("quali", quali), ("race", race)]:
        print(f"\n{'=' * 70}")
        print(f"  {task_label.upper()}")
        print(f"{'=' * 70}")

        print(f"\n  FLAT 1-UNIT STAKES (edge over h2h_elo market proxy)")
        print(f"  {'margin':>7s}  {'n':>5s}  {'profit':>9s}  {'ROI%':>8s}  "
              f"{'95% CI':>20s}  {'win%':>6s}  {'edge':>6s}  {'odds':>5s}  {'maxDD':>7s}  {'Sharpe':>6s}")
        for margin in [0.0, 0.025, 0.05, 0.075]:
            sim_df, summary = simulate_flat(df, margin)
            summary["task"] = task_label
            if summary["n_bets"] == 0:
                print(f"  {margin*100:6.1f}%  no bets"); continue

            ci = bootstrap_roi_ci(df, margin)
            if ci:
                ci_str = f"[{ci['roi_ci_low']:+5.1f}, {ci['roi_ci_high']:+5.1f}]"
                summary["roi_ci_low"] = ci["roi_ci_low"]
                summary["roi_ci_high"] = ci["roi_ci_high"]
                all_ci.append({"task": task_label, "margin": margin, **ci})
            else:
                ci_str = "[insufficient events]"

            all_summary.append(summary)
            print(f"  {margin*100:6.1f}%  {summary['n_bets']:5d}  "
                  f"{summary['total_profit_units']:+8.2f}u  "
                  f"{summary['roi_pct']:+7.2f}%  "
                  f"{ci_str:>20s}  "
                  f"{summary['win_rate']*100:5.1f}  "
                  f"{summary['avg_edge']:.3f}  "
                  f"{summary['avg_odds']:4.2f}  "
                  f"{summary['max_drawdown_units']:+6.2f}u  "
                  f"{summary['sharpe']}")

            if margin == 0.05:
                sim_df["margin"] = margin
                sim_df["task"] = task_label
                equity_rows.append(sim_df)

                tier = edge_tier_analysis(df, margin)
                if not tier.empty:
                    print(f"\n    Edge-tier analysis at 5% margin:")
                    print(f"    {'tier':<12s} {'edge_range':>18s} {'n':>4s} {'win%':>5s} {'avg_profit/bet':>14s}")
                    for _, r in tier.iterrows():
                        print(f"    {r['tier']:<12s} [{r['edge_min']:+.3f}, {r['edge_max']:+.3f}] "
                              f" {r['n']:>4d}  {r['win_rate']*100:4.1f}  {r['avg_profit_per_bet']:+.4f}u")
                    tier["task"] = task_label
                    tier["margin"] = margin
                    all_tier.append(tier)

        print(f"\n  QUARTER-KELLY ON $100 BANKROLL")
        print(f"  {'margin':>7s}  {'n':>5s}  {'final $':>14s}  {'log_ret':>8s}  {'per_bet':>8s}  {'maxDD%':>6s}")
        for margin in [0.0, 0.025, 0.05, 0.075]:
            _, summary = simulate_kelly(df, margin)
            summary["task"] = task_label
            if summary["n_bets"] == 0:
                print(f"  {margin*100:6.1f}%  no bets"); continue
            all_summary.append(summary)
            fb = summary["final_bankroll"]
            print(f"  {margin*100:6.1f}%  {summary['n_bets']:5d}  "
                  f"{fb:>14,.2f}  "
                  f"{summary['total_log_return']:+7.3f}  "
                  f"{summary['avg_log_return_per_bet']:+7.5f}  "
                  f"{summary['max_drawdown_pct']:+6.2f}")

    # per-season flat-stake breakdown at 5% margin
    if equity_rows:
        print(f"\n{'=' * 70}")
        print(f"  PER-SEASON FLAT-STAKE PROFIT AT 5% MARGIN")
        print(f"{'=' * 70}")
        eq = pd.concat(equity_rows, ignore_index=True)
        for task_label in ["quali", "race"]:
            sub = eq[eq["task"] == task_label]
            if sub.empty: continue
            print(f"\n  {task_label.upper()}")
            print(f"  {'season':>7s}  {'n':>4s}  {'profit':>9s}  {'avg/bet':>9s}  {'win%':>6s}")
            for season, g in sub.groupby("season"):
                mm = g["bet_side"] != "none"
                n = int(mm.sum())
                if n == 0: continue
                profit = float(g["unit_profit"].sum())
                wr = float((g.loc[mm, "won"] > 0.5).mean())
                print(f"  {int(season):>7d}  {n:>4d}  {profit:+8.2f}u  "
                      f"{profit/n:+7.4f}u  {wr*100:5.1f}")

    pd.DataFrame(all_summary).to_csv(PROCESSED_DIR / "kelly_summary.csv", index=False)
    if all_ci:
        pd.DataFrame(all_ci).to_csv(PROCESSED_DIR / "kelly_bootstrap_ci.csv", index=False)
    if all_tier:
        pd.concat(all_tier, ignore_index=True).to_csv(
            PROCESSED_DIR / "kelly_edge_tier.csv", index=False)
    if equity_rows:
        pd.concat(equity_rows, ignore_index=True).to_csv(
            PROCESSED_DIR / "kelly_equity_curve.csv", index=False)

    print(f"\n{'-' * 70}")
    print(f"Caveat: market proxy is h2h_elo predictions. Real bookmaker lines")
    print(f"may be more sophisticated. Edge measures structural value of the")
    print(f"SOTA model's EXTRA features beyond classical Elo — not alpha vs.")
    print(f"a live bookmaker.  Real-odds benchmark remains on Week 2 plan.")


if __name__ == "__main__":
    main()
