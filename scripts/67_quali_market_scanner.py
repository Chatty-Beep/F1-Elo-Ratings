"""
Script 67 — Sunday Qualifying market scanner.

Sunday Quali is structurally similar to Sprint Qualifying:
  - Single fastest lap (Q1 → Q2 → Q3 elimination)
  - No DNF / strategy element (basically just pure pace)
  - But: drivers can adjust setup overnight; some teams find pace, others lose it
  - Weather can matter (Miami late afternoon — track temp matters)

Best signal for Sunday Quali winner = SQ result + FP1 long-run + driver skill.
Sunday Quali tends to track SQ but with ~2-3 position changes typically;
front-runners can swap, mid-pack can shuffle, back of grid stays put.

Reads:
  data/processed/live_event/2026_R4_SQ.csv     (most recent quali, same track)
  data/processed/live_event/2026_R4_FP1.csv    (longer-run pace)
  data/processed/session_update_predictions.csv (driver-skill prior)

Saves:
  data/processed/quali_betting_full_scan.csv
  data/processed/quali_betting_recommendations.csv
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

EPS = 1e-12
SEASON, RND = 2026, 4

BUDGET = 500
KELLY_FRACTION = 0.50
MAX_PER_BET_INR = 175       # slightly relaxed to allow full budget deployment
MIN_STAKE_INR = 25
MIN_EDGE_PP_DEVIG = 1.0
MIN_KELLY_FRAC = 0.0005     # include marginally-positive raw EV bets

# Quali-specific blend parameters
# Quali is a pure-pace contest. Pole gaps in F1 2026 are ~0.05-0.3s; the
# 11th-fastest car is typically 0.8-1.5s off. The softmax-on-rank model
# UNDER-spreads this naturally, so we use a steep temperature so back-of-grid
# pole probabilities go to (correctly) near-zero instead of inflated values.
SQ_TEMP = 2.0         # steeper than sprint (pace gaps matter more for pole)
FP1_TEMP = 4.0        # noisy but informative
SKILL_WEIGHT = 0.20   # less than sprint — pure pace dominates
SQ_WEIGHT = 0.55      # heaviest signal — quali yesterday on the same circuit
FP1_WEIGHT = 0.25     # secondary; long-run pace info

# Long-shot odds beyond this are excluded — model calibration on small
# probabilities is unreliable enough that betting at ≥100 odds is mostly
# noise even when "edge" looks positive.
MAX_ODDS_FOR_BETTING = 50.0


# Quali markets from screenshots
BOOK = {
    "quali_winner": {
        "NOR": 2.85, "ANT": 3.75, "LEC": 5.50, "RUS": 6.00, "PIA": 6.50,
        "VER": 17.00, "HAM": 17.00, "HAD": 251.00,
        "GAS": 501.00, "COL": 501.00,
        "BOR": 1001.00, "HUL": 1001.00,
        "ALB": 2001.00, "BEA": 2001.00, "OCO": 2001.00, "SAI": 2001.00,
        "LAW": 2501.00, "LIN": 2501.00,
        "ALO": 5001.00, "BOT": 5001.00, "PER": 5001.00, "STR": 5001.00,
    },
    "quali_constructor": {
        "McLaren": 2.10, "Mercedes": 2.40, "Ferrari": 4.50,
        "Red Bull Racing": 15.00,
        "Alpine": 251.00, "Audi": 501.00,
        "Aston Martin": 1001.00, "Cadillac": 1001.00, "Racing Bulls": 1001.00,
        "Haas F1 Team": 1001.00, "Williams": 1001.00,
    },
    "quali_winning_margin": {
        "Over 0.20 Seconds": 2.10,
        "0.10 - 0.20 Seconds": 3.10,
        "Under 0.10 Seconds": 3.20,
    },
}

DRIVER_TEAM_MAP = {
    "NOR": "McLaren", "PIA": "McLaren",
    "ANT": "Mercedes", "RUS": "Mercedes",
    "LEC": "Ferrari", "HAM": "Ferrari",
    "VER": "Red Bull Racing", "HAD": "Red Bull Racing",
    "GAS": "Alpine", "COL": "Alpine",
    "ALO": "Aston Martin", "STR": "Aston Martin",
    "BOR": "Audi", "HUL": "Audi",
    "BEA": "Haas F1 Team", "OCO": "Haas F1 Team",
    "LAW": "Racing Bulls", "LIN": "Racing Bulls",
    "ALB": "Williams", "SAI": "Williams",
    "BOT": "Cadillac", "PER": "Cadillac",
}


def softmax_from_rank(ranks: np.ndarray, temperature: float) -> np.ndarray:
    z = -ranks / temperature
    z = z - z.max()
    p = np.exp(z); p = p / p.sum()
    return p


def quali_winner_probabilities() -> pd.DataFrame:
    sq = pd.read_csv(PROCESSED_DIR / "live_event" / f"{SEASON}_R{RND}_SQ.csv")
    sq = sq.dropna(subset=["fastest_lap_time_s"]).copy()
    sq["sq_rank"] = sq["fastest_lap_time_s"].rank(method="min").astype(int)

    fp1 = pd.read_csv(PROCESSED_DIR / "live_event" / f"{SEASON}_R{RND}_FP1.csv")
    fp1 = fp1.dropna(subset=["fastest_lap_time_s"]).copy()
    fp1["fp1_rank"] = fp1["fastest_lap_time_s"].rank(method="min").astype(int)

    skill = pd.read_csv(PROCESSED_DIR / "session_update_predictions.csv")
    skill = skill[(skill["season"] == SEASON) & (skill["round"] == RND)]
    skill_map = dict(zip(skill["driver"], skill["p_model"]))

    drivers = sorted(set(sq["driver"]) | set(fp1["driver"]))
    sq_rank_map = dict(zip(sq["driver"], sq["sq_rank"]))
    fp1_rank_map = dict(zip(fp1["driver"], fp1["fp1_rank"]))

    n = len(drivers)
    sq_ranks = np.array([sq_rank_map.get(d, n) for d in drivers], dtype=float)
    fp1_ranks = np.array([fp1_rank_map.get(d, n) for d in drivers], dtype=float)
    sq_p = softmax_from_rank(sq_ranks, SQ_TEMP)
    fp1_p = softmax_from_rank(fp1_ranks, FP1_TEMP)

    skill_p = np.array([max(skill_map.get(d, 1e-3), 1e-6) for d in drivers])
    skill_p = skill_p / skill_p.sum()

    log_p = (SQ_WEIGHT * np.log(sq_p + EPS)
             + FP1_WEIGHT * np.log(fp1_p + EPS)
             + SKILL_WEIGHT * np.log(skill_p + EPS))
    log_p = log_p - log_p.max()
    p = np.exp(log_p); p = p / p.sum()

    out = pd.DataFrame({
        "driver": drivers,
        "team": [DRIVER_TEAM_MAP.get(d, "?") for d in drivers],
        "sq_rank": [sq_rank_map.get(d, np.nan) for d in drivers],
        "fp1_rank": [fp1_rank_map.get(d, np.nan) for d in drivers],
        "quali_p_pole": p,
    }).sort_values("quali_p_pole", ascending=False).reset_index(drop=True)
    return out


def devig_market(odds: np.ndarray, n_winners: int = 1):
    implied = 1.0 / odds
    raw_sum = float(implied.sum())
    per_slot_overround = raw_sum / n_winners
    devig = implied * n_winners / raw_sum
    return devig, per_slot_overround


def kelly_fraction(model_p: float, odds: float) -> float:
    b = odds - 1.0
    if b <= 0:
        return 0.0
    f = (b * model_p - (1 - model_p)) / b
    return max(0.0, f)


def water_fill(candidates: pd.DataFrame, budget: float) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    kf = candidates["kelly_quarter_frac"].values.astype(float)
    if kf.sum() <= 0:
        candidates["stake_inr"] = 0
        return candidates
    stakes = kf / kf.sum() * budget
    keep = stakes >= MIN_STAKE_INR
    if keep.sum() == 0:
        idx = np.argsort(-kf)[:5]
        keep = np.zeros_like(kf, dtype=bool); keep[idx] = True
    candidates = candidates.iloc[keep].reset_index(drop=True)
    kf = candidates["kelly_quarter_frac"].values.astype(float)
    stakes = kf / kf.sum() * budget
    for _ in range(100):
        over = stakes > MAX_PER_BET_INR + 1e-6
        if not over.any():
            break
        overflow = float((stakes[over] - MAX_PER_BET_INR).sum())
        stakes = np.where(over, MAX_PER_BET_INR, stakes)
        room = stakes < MAX_PER_BET_INR - 1e-6
        if not room.any() or overflow <= 0:
            break
        kf_room = kf * room
        if kf_room.sum() <= 0:
            break
        stakes = stakes + (kf_room / kf_room.sum()) * overflow
    candidates["stake_inr"] = np.round(stakes, 2)
    short = budget - float(candidates["stake_inr"].sum())
    if abs(short) > 0.01:
        nc = candidates["stake_inr"] < MAX_PER_BET_INR
        if nc.any():
            largest = candidates[nc]["stake_inr"].idxmax()
            candidates.loc[largest, "stake_inr"] = round(
                candidates.loc[largest, "stake_inr"] + short, 2)
    return candidates.sort_values("stake_inr", ascending=False).reset_index(drop=True)


def main():
    print("=" * 72)
    print(f" Miami GP {SEASON} R{RND} — SUNDAY QUALI MARKET SCAN")
    print("=" * 72)

    drv = quali_winner_probabilities()
    print(f"\n=== Quali pole probabilities (SQ + FP1 + skill blend) ===")
    show = drv.head(10).copy()
    show["sq_rank"] = show["sq_rank"].astype(int)
    show["fp1_rank"] = show["fp1_rank"].astype(int)
    print(show.to_string(index=False, formatters={"quali_p_pole": "{:.4f}".format}))

    drivers_list = drv["driver"].tolist()
    p_pole = drv["quali_p_pole"].values
    p_map = dict(zip(drivers_list, p_pole))

    # Constructor pole = sum of teammates' pole probs
    cons_p = {}
    for d, p in zip(drivers_list, p_pole):
        team = DRIVER_TEAM_MAP.get(d)
        if team:
            cons_p[team] = cons_p.get(team, 0.0) + float(p)

    rows = []

    def emit(market, sel, odds, model_p, devig_p, ovr, conf="HIGH"):
        edge_devig = (model_p - devig_p) * 100
        edge_book = (model_p - 1 / odds) * 100
        kf = kelly_fraction(model_p, odds)
        rows.append({
            "market": market, "selection": sel,
            "odds": odds, "book_implied_p": round(1/odds, 5),
            "overround": round(ovr, 4), "devig_book_p": round(devig_p, 5),
            "model_p": round(model_p, 5),
            "edge_pp_vs_devig": round(edge_devig, 2),
            "edge_pp_vs_book": round(edge_book, 2),
            "kelly_full_frac": round(kf, 5),
            "kelly_quarter_frac": round(kf * KELLY_FRACTION, 5),
            "confidence": conf,
        })

    # 1. Quali Winner (N=1)
    sels = [d for d in drivers_list if d in BOOK["quali_winner"]]
    odds = np.array([BOOK["quali_winner"][d] for d in sels])
    devig, ovr = devig_market(odds, n_winners=1)
    for d, o, dvg in zip(sels, odds, devig):
        emit("quali_winner", d, o, p_map.get(d, EPS), dvg, ovr, "HIGH")

    # 2. Quali Constructor (N=1)
    sels = [t for t in cons_p if t in BOOK["quali_constructor"]]
    odds = np.array([BOOK["quali_constructor"][t] for t in sels])
    devig, ovr = devig_market(odds, n_winners=1)
    for t, o, dvg in zip(sels, odds, devig):
        emit("quali_constructor", t, o, cons_p.get(t, EPS), dvg, ovr, "HIGH")

    # 3. Winning Margin (LOW conf — heuristic)
    # F1 quali pole margins distribution (rough): Over 0.2s ~25%, 0.1-0.2s ~30%, Under 0.1s ~45%
    # Modern quali in 2026 has tighter margins because regulations equalised cars
    # Miami specifically: 2024 pole gap 0.388s, 2025 0.144s; depending on year quite variable.
    # Use uninformed-ish prior with modest tilt toward Under 0.1s
    margin_priors = {
        "Over 0.20 Seconds": 0.30,
        "0.10 - 0.20 Seconds": 0.30,
        "Under 0.10 Seconds": 0.40,
    }
    odds = np.array([BOOK["quali_winning_margin"][k] for k in margin_priors])
    devig, ovr = devig_market(odds, n_winners=1)
    for sel, o, dvg in zip(margin_priors, odds, devig):
        emit("quali_winning_margin", sel, o, margin_priors[sel], dvg, ovr, "LOW")

    df = pd.DataFrame(rows)

    # Filter open bets
    open_keys = set()
    log_path = PROCESSED_DIR / "betting_log.csv"
    if log_path.exists():
        log = pd.read_csv(log_path)
        for _, b in log[log["status"] == "open"].iterrows():
            open_keys.add((b["market_type"], b["selection"]))

    candidates = df[
        (df["kelly_quarter_frac"] >= MIN_KELLY_FRAC)
        & (df["edge_pp_vs_devig"] >= MIN_EDGE_PP_DEVIG)
        & (df["odds"] <= MAX_ODDS_FOR_BETTING)   # skip noise-dominated long shots
    ].copy()
    candidates = candidates[
        ~candidates.apply(lambda r: (r["market"], r["selection"]) in open_keys, axis=1)]

    candidates = water_fill(candidates, BUDGET)

    print(f"\n{'='*72}\n  Top positive-edge quali bets\n{'='*72}")
    show = ["market", "selection", "odds", "devig_book_p", "model_p",
            "edge_pp_vs_devig", "edge_pp_vs_book", "kelly_quarter_frac", "confidence"]
    pos = df[df["edge_pp_vs_devig"] > 0].sort_values("edge_pp_vs_devig", ascending=False)
    print(pos[show].to_string(index=False))

    print(f"\n{'='*72}\n  Recommended portfolio  (₹{BUDGET} budget, half-Kelly, capped ₹{MAX_PER_BET_INR}/bet)\n{'='*72}")
    if not candidates.empty:
        cs = ["market", "selection", "odds", "model_p", "edge_pp_vs_devig", "edge_pp_vs_book", "stake_inr", "confidence"]
        print(candidates[cs].to_string(index=False))
        ev = (candidates["model_p"] * candidates["odds"] * candidates["stake_inr"]).sum()
        print(f"\n  Total stake:       ₹{candidates['stake_inr'].sum():.2f}")
        print(f"  N bets:            {len(candidates)}")
        print(f"  E[payout]:         ₹{ev:.2f}")
        print(f"  E[ROI]:            {(ev - candidates['stake_inr'].sum()) / candidates['stake_inr'].sum() * 100:+.2f}%")

    df.to_csv(PROCESSED_DIR / "quali_betting_full_scan.csv", index=False)
    candidates.to_csv(PROCESSED_DIR / "quali_betting_recommendations.csv", index=False)
    print(f"\nSaved scans + recommendations to data/processed/quali_*.csv")


if __name__ == "__main__":
    main()
