"""
Script 64 — Reconcile open bets against the latest model state.

For every open bet in the betting log, compute:
  - book_implied_p_now    (1 / current cashout × original stake … inferred from cashout if provided, else original odds)
  - model_p_now           (the latest blended model probability for the same selection/market)
  - edge_pp_now           (model_p_now − book_implied_p_now, in pp)
  - hold_vs_cash_advice   ("RIDE", "CASH", "TOSS-UP")

Saves:
  data/processed/bet_reconciliation.csv

Cashout values can optionally be provided via:
  python scripts/64_reconcile_bets.py --cashout-csv path.csv
where the CSV has columns: bet_id, current_cashout_inr.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR


def load_blended_predictions(season: int, rnd: int):
    """Return dicts mapping selection → model_p_blend for each market type."""
    sup = PROCESSED_DIR / "session_update_predictions.csv"
    cup = PROCESSED_DIR / "session_update_constructor.csv"
    if not sup.exists():
        raise SystemExit("Run scripts/63_session_update_predict.py first")
    drv = pd.read_csv(sup)
    drv = drv[(drv["season"] == season) & (drv["round"] == rnd)]
    cons = pd.read_csv(cup)
    cons = cons[(cons["season"] == season) & (cons["round"] == rnd)]

    win = dict(zip(drv["driver"], drv["p_blend"]))
    podium = dict(zip(drv["driver"], drv["podium_prob_blend"]))
    constructor = dict(zip(cons["team"], cons["p_blend"]))
    return win, podium, constructor


def model_p_for(market: str, selection: str, win: dict, podium: dict, cons: dict) -> float:
    if market == "race_winner":
        return win.get(selection, np.nan)
    if market == "race_top3":
        return podium.get(selection, np.nan)
    if market == "race_constructor":
        return cons.get(selection, np.nan)
    return np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int, default=2026)
    p.add_argument("--round", type=int, default=4)
    p.add_argument("--cashout-csv", default=None,
                   help="Optional CSV with bet_id,current_cashout_inr")
    args = p.parse_args()

    log = pd.read_csv(PROCESSED_DIR / "betting_log.csv")
    log_event = log[(log["season"] == args.season)
                    & (log["round"] == args.round)
                    & (log["status"] == "open")].copy()
    if log_event.empty:
        print("No open bets for this event"); return

    win, podium, cons = load_blended_predictions(args.season, args.round)

    cash_map = {}
    if args.cashout_csv and Path(args.cashout_csv).exists():
        cash_df = pd.read_csv(args.cashout_csv)
        cash_map = dict(zip(cash_df["bet_id"], cash_df["current_cashout_inr"]))

    rows = []
    for _, b in log_event.iterrows():
        mp = model_p_for(b["market_type"], b["selection"], win, podium, cons)
        original_implied = 1.0 / b["odds"]
        edge_pp_orig = (b["model_p_at_bet"] - original_implied) * 100
        edge_pp_now = (mp - original_implied) * 100 if not np.isnan(mp) else np.nan

        stake = float(b["stake_inr"])
        payout_if_win = stake * float(b["odds"])
        cashout = cash_map.get(int(b["bet_id"]), np.nan)

        # Correct EV-based hold-vs-cash decision
        ev_ride = mp * payout_if_win if not np.isnan(mp) else np.nan
        ev_cash = cashout
        ev_diff = ev_ride - ev_cash if not (np.isnan(ev_ride) or np.isnan(ev_cash)) else np.nan

        if np.isnan(mp):
            advice = "?"
        elif np.isnan(cashout):
            advice = "RIDE" if edge_pp_now > 0 else "TOSS-UP" if edge_pp_now > -2 else "CASH"
        elif ev_diff > stake * 0.05:    # ride better by >5% of stake
            advice = "RIDE"
        elif ev_diff < -stake * 0.05:
            advice = "CASH"
        else:
            advice = "TOSS-UP"

        rows.append({
            "bet_id": int(b["bet_id"]),
            "market": b["market_type"],
            "selection": b["selection"],
            "odds": b["odds"],
            "stake_inr": stake,
            "payout_if_win_inr": round(payout_if_win, 2),
            "cashout_inr": cashout,
            "model_p_at_bet": b["model_p_at_bet"],
            "edge_pp_at_bet": round(edge_pp_orig, 2),
            "model_p_now": round(mp, 4) if not np.isnan(mp) else np.nan,
            "edge_pp_now": round(edge_pp_now, 2) if not np.isnan(edge_pp_now) else np.nan,
            "ev_ride_inr": round(ev_ride, 2) if not np.isnan(ev_ride) else np.nan,
            "ev_cash_inr": cashout,
            "ev_ride_minus_cash": round(ev_diff, 2) if not np.isnan(ev_diff) else np.nan,
            "advice": advice,
        })

    out = pd.DataFrame(rows)
    out_path = PROCESSED_DIR / "bet_reconciliation.csv"
    out.to_csv(out_path, index=False)

    print("=== Open bets reconciled against blended model ===\n")
    print(out.to_string(index=False))
    print()

    # Diff in model probability per bet
    out["delta_model_p"] = out["model_p_now"] - out["model_p_at_bet"]
    print("\n=== Model probability change since placement ===")
    biggest = out.reindex(out["delta_model_p"].abs().sort_values(ascending=False).index)
    for _, r in biggest.iterrows():
        if pd.isna(r["delta_model_p"]):
            continue
        sign = "+" if r["delta_model_p"] > 0 else ""
        print(f"  bet#{int(r['bet_id'])}  {r['market']:18s}  {r['selection']:16s}  "
              f"{r['model_p_at_bet']:.4f} -> {r['model_p_now']:.4f} "
              f"({sign}{r['delta_model_p']*100:+.1f}pp)  ==> {r['advice']}")

    # EV summary if cashouts provided
    valid = out.dropna(subset=["ev_cash_inr", "ev_ride_inr"])
    if not valid.empty:
        print("\n=== EV summary (riding to settlement vs cashing now) ===")
        sum_stake = float(valid["stake_inr"].sum())
        sum_cash = float(valid["ev_cash_inr"].sum())
        sum_ride = float(valid["ev_ride_inr"].sum())
        print(f"  Total stake (open bets):                 INR {sum_stake:>9.2f}")
        print(f"  Sum of current cashouts:                 INR {sum_cash:>9.2f}  (ROI {(sum_cash-sum_stake)/sum_stake*100:+.2f}%)")
        print(f"  Sum of E[ride] per blended model:        INR {sum_ride:>9.2f}  (ROI {(sum_ride-sum_stake)/sum_stake*100:+.2f}%)")
        print(f"  Cash-now lock vs ride model E[V]:        INR {sum_cash - sum_ride:+.2f}")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
