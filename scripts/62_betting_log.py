"""
Script 62 — Live betting log management.

A persistent record of every bet placed during the live walk-forward
research project. Designed to support the real workflow:

    1. After each new data cycle (FP1, SQ, Sprint, Q, Race),
       re-run the model and append new bets at $10 stake.
    2. After settlement, mark each bet won/lost and record realised P&L.
    3. Periodically reconcile model prediction vs observed outcomes for
       calibration analysis.

Schema (one row per bet):
    bet_id              auto-incremented integer
    placed_at           ISO-8601 datetime when bet was placed
    season, round       event identifier
    event_name          human-readable
    market_type         'race_winner' | 'race_top3' | 'race_top6' |
                        'race_top10' | 'race_constructor' |
                        'sprint_winner' | 'sprint_top3' | 'pole' |
                        'h2h_<a>_<b>' | 'fastest_lap' | etc.
    selection           driver code or team name (the side bet on)
    book                bookmaker (free-text)
    odds                decimal odds at placement
    stake_inr           stake in INR
    stake_usd           stake in USD (informational; INR is canonical)
    fx_inr_per_usd      INR/USD at placement, for reproducibility
    book_implied_p      1 / odds
    model_p_at_bet      model probability at placement
    edge_pp             model_p_at_bet - book_implied_p, in pp
    data_cycle          which data cycle this bet was placed after
                        ('pre_event', 'post_FP1', 'post_SQ', 'post_S',
                         'post_Q', 'live_R')
    status              'open' | 'won' | 'lost' | 'cashed' | 'void'
    settled_at          ISO when settled
    settled_payout_inr  realised payout (INR; includes stake if won)
    realised_pl_inr     payout − stake (INR; can be negative)
    notes               free-text

Usage:
    # Initialise log + record initial Miami bets
    python scripts/62_betting_log.py init

    # Add a single bet
    python scripts/62_betting_log.py add \\
        --season 2026 --round 4 \\
        --market race_winner --selection NOR \\
        --book Stake --odds 12.0 \\
        --stake-inr 50.40 --data-cycle pre_event \\
        --model-p 0.1384

    # Settle a bet
    python scripts/62_betting_log.py settle --bet-id 6 --status won

    # Show current state
    python scripts/62_betting_log.py show
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

LOG_PATH = PROCESSED_DIR / "betting_log.csv"

COLS = [
    "bet_id", "placed_at", "season", "round", "event_name",
    "market_type", "selection", "book", "odds",
    "stake_inr", "stake_usd", "fx_inr_per_usd",
    "book_implied_p", "model_p_at_bet", "edge_pp",
    "data_cycle", "status", "settled_at", "settled_payout_inr",
    "realised_pl_inr", "notes",
]

# Per the screenshots from 2026-04-24 placement, all bets at Stake.com
INITIAL_BETS = [
    # bet_id, placed_at, market, selection, book, odds, stake_inr, model_p, data_cycle, notes
    (1, "2026-04-24T22:56", "race_top3", "HAD", "Stake", 66.00, 25.20, 0.1180,
     "pre_event", "Hadjar podium long shot"),
    (2, "2026-04-24T22:55", "race_constructor", "McLaren", "Stake", 5.50, 25.20, 0.2202,
     "pre_event", "McLaren constructor (NOR or PIA wins)"),
    (3, "2026-04-24T22:55", "race_top3", "HAM", "Stake", 3.00, 25.20, 0.2420,
     "pre_event", "HAM podium — model said negative EV at placement"),
    (4, "2026-04-24T22:55", "race_winner", "LEC", "Stake", 15.00, 37.80, 0.1080,
     "pre_event", "Leclerc outright"),
    (5, "2026-04-24T22:54", "race_constructor", "Ferrari", "Stake", 7.50, 50.40, 0.1910,
     "pre_event", "Ferrari constructor (LEC or HAM wins)"),
    (6, "2026-04-24T22:54", "race_winner", "NOR", "Stake", 12.00, 50.40, 0.1384,
     "pre_event", "Norris outright"),
    (7, "2026-04-24T22:54", "race_winner", "VER", "Stake", 36.00, 75.59, 0.1007,
     "pre_event", "Verstappen outright"),
    (8, "2026-04-24T22:53", "race_constructor", "Red Bull Racing", "Stake", 26.00, 75.59, 0.1404,
     "pre_event", "Red Bull constructor (VER or HAD wins)"),
    (9, "2026-04-24T22:53", "race_top3", "VER", "Stake", 10.00, 151.19, 0.2950,
     "pre_event", "Verstappen podium"),
]
FX_AT_INIT = 83.0  # INR per USD at time of placement


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLS)


def load() -> pd.DataFrame:
    if not LOG_PATH.exists():
        return _empty()
    return pd.read_csv(LOG_PATH)


def save(df: pd.DataFrame) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LOG_PATH, index=False)


def init_log():
    rows = []
    for (bid, ts, mkt, sel, book, odds, stake_inr, model_p,
         cycle, notes) in INITIAL_BETS:
        implied = 1.0 / odds
        edge_pp = (model_p - implied) * 100
        rows.append({
            "bet_id": bid, "placed_at": ts,
            "season": 2026, "round": 4, "event_name": "Miami Grand Prix",
            "market_type": mkt, "selection": sel,
            "book": book, "odds": odds,
            "stake_inr": stake_inr,
            "stake_usd": round(stake_inr / FX_AT_INIT, 2),
            "fx_inr_per_usd": FX_AT_INIT,
            "book_implied_p": round(implied, 5),
            "model_p_at_bet": model_p,
            "edge_pp": round(edge_pp, 2),
            "data_cycle": cycle, "status": "open",
            "settled_at": "", "settled_payout_inr": np.nan,
            "realised_pl_inr": np.nan, "notes": notes,
        })
    df = pd.DataFrame(rows, columns=COLS)
    save(df)
    print(f"Initialised {LOG_PATH} with {len(df)} bets.")
    return df


def add_bet(args):
    df = load()
    next_id = int(df["bet_id"].max() + 1) if len(df) else 1
    odds = float(args.odds)
    implied = 1.0 / odds
    model_p = float(args.model_p) if args.model_p is not None else np.nan
    edge_pp = (model_p - implied) * 100 if not np.isnan(model_p) else np.nan
    fx = float(args.fx) if args.fx else FX_AT_INIT
    stake_inr = float(args.stake_inr) if args.stake_inr else float(args.stake_usd) * fx
    stake_usd = round(stake_inr / fx, 2)
    new = {
        "bet_id": next_id,
        "placed_at": args.placed_at or datetime.now().isoformat(timespec="minutes"),
        "season": args.season, "round": args.round,
        "event_name": args.event_name or "Miami Grand Prix",
        "market_type": args.market, "selection": args.selection,
        "book": args.book, "odds": odds,
        "stake_inr": stake_inr, "stake_usd": stake_usd,
        "fx_inr_per_usd": fx,
        "book_implied_p": round(implied, 5),
        "model_p_at_bet": model_p,
        "edge_pp": round(edge_pp, 2) if not np.isnan(edge_pp) else np.nan,
        "data_cycle": args.data_cycle, "status": "open",
        "settled_at": "", "settled_payout_inr": np.nan,
        "realised_pl_inr": np.nan, "notes": args.notes or "",
    }
    df = pd.concat([df, pd.DataFrame([new])], ignore_index=True)
    save(df)
    print(f"Bet #{next_id} recorded: {args.market} {args.selection} @ {odds} "
          f"(stake ₹{stake_inr:.2f}, model_p={model_p}, edge={edge_pp:+.2f}pp)")


def settle_bet(args):
    df = load()
    bid = int(args.bet_id)
    if bid not in df["bet_id"].values:
        raise SystemExit(f"bet_id {bid} not found")
    row = df[df["bet_id"] == bid].iloc[0]
    odds = float(row["odds"]); stake = float(row["stake_inr"])
    if args.status == "won":
        payout = stake * odds
        pl = payout - stake
    elif args.status == "lost":
        payout = 0.0
        pl = -stake
    elif args.status == "void":
        payout = stake; pl = 0.0
    elif args.status == "cashed":
        payout = float(args.payout_inr)
        pl = payout - stake
    else:
        raise SystemExit(f"unknown status: {args.status}")
    df.loc[df["bet_id"] == bid, "status"] = args.status
    df.loc[df["bet_id"] == bid, "settled_at"] = (
        args.settled_at or datetime.now().isoformat(timespec="minutes"))
    df.loc[df["bet_id"] == bid, "settled_payout_inr"] = round(payout, 2)
    df.loc[df["bet_id"] == bid, "realised_pl_inr"] = round(pl, 2)
    save(df)
    print(f"Bet #{bid} settled: status={args.status}, payout=₹{payout:.2f}, P/L=₹{pl:+.2f}")


def show(args):
    df = load()
    if df.empty:
        print("Log is empty. Run `init` first."); return
    cols_show = ["bet_id", "placed_at", "season", "round", "market_type",
                 "selection", "odds", "stake_inr", "model_p_at_bet",
                 "edge_pp", "data_cycle", "status", "realised_pl_inr"]
    if args.open_only:
        df = df[df["status"] == "open"]
    print(df[cols_show].to_string(index=False))
    print()
    print(f"Total bets:           {len(load())}")
    print(f"Open:                 {(load()['status']=='open').sum()}")
    print(f"Settled:              {(load()['status'].isin(['won','lost','cashed','void'])).sum()}")
    settled = load()[load()['status'].isin(['won','lost','cashed','void'])]
    if not settled.empty:
        print(f"Total stake settled:  ₹{settled['stake_inr'].sum():.2f}")
        print(f"Total payout:         ₹{settled['settled_payout_inr'].sum():.2f}")
        print(f"Realised P/L:         ₹{settled['realised_pl_inr'].sum():+.2f}")
        roi = settled['realised_pl_inr'].sum() / settled['stake_inr'].sum() * 100
        print(f"ROI on settled:       {roi:+.2f}%")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init")

    a = sub.add_parser("add")
    a.add_argument("--season", type=int, default=2026)
    a.add_argument("--round", type=int, default=4)
    a.add_argument("--event-name", default=None)
    a.add_argument("--market", required=True)
    a.add_argument("--selection", required=True)
    a.add_argument("--book", default="Stake")
    a.add_argument("--odds", type=float, required=True)
    a.add_argument("--stake-inr", type=float, default=None)
    a.add_argument("--stake-usd", type=float, default=10.0)
    a.add_argument("--fx", type=float, default=None)
    a.add_argument("--model-p", type=float, default=None)
    a.add_argument("--data-cycle", required=True,
                   choices=["pre_event", "post_FP1", "post_SQ", "post_S",
                            "post_Q", "live_R"])
    a.add_argument("--placed-at", default=None)
    a.add_argument("--notes", default=None)

    s = sub.add_parser("settle")
    s.add_argument("--bet-id", type=int, required=True)
    s.add_argument("--status", required=True,
                   choices=["won", "lost", "cashed", "void"])
    s.add_argument("--payout-inr", type=float, default=0.0,
                   help="for status=cashed: actual cashout amount")
    s.add_argument("--settled-at", default=None)

    sh = sub.add_parser("show")
    sh.add_argument("--open-only", action="store_true")

    args = p.parse_args()

    if args.cmd == "init":
        if LOG_PATH.exists():
            print(f"{LOG_PATH} exists; skipping. Delete it first to re-init.")
            return
        init_log()
    elif args.cmd == "add":
        add_bet(args)
    elif args.cmd == "settle":
        settle_bet(args)
    elif args.cmd == "show":
        show(args)


if __name__ == "__main__":
    main()
