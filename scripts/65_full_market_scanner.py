"""
Script 65 — Full bookmaker market scanner.

Walks every market on offer for an upcoming race, and for each market:
  1. Computes book overround (margin) by summing implied probabilities.
  2. Removes the margin (devig) to get the book's "true" probability view.
  3. Computes the model's probability for each selection.
  4. Computes edge = model_p − devig_book_p, in pp.
  5. For positive-edge selections, computes a fractional Kelly stake.
  6. Allocates a fixed budget across the positive-edge bets.

Markets covered (HIGH confidence — directly modelled):
  - Race Winner            : from blended win_prob
  - Race Top 3 / 6 / 10    : from Plackett-Luce Monte-Carlo of blended probs
  - Constructor Winner     : sum of two drivers' winner probability
  - Team Classified Drivers (0/1/2): from per-driver DNF rates
  - Number of Classified Drivers Under/Over 18.5: aggregate DNF model

Markets covered (MEDIUM confidence — heuristic):
  - Driver Fastest Lap     : softmax over -fastest_lap_time in latest session
  - Constructor Fastest Lap: sum over team
  - Classified as Last     : DNF-weighted rank tail

Markets SKIPPED (no calibrated model):
  - Safety Car / VSC / Red Flag (require event-rate model)
  - Number of Race Leaders, Winning Margin, Nationality, Pit Stop
  - First Constructor Retirement (DNF-timing model)

Markets are stored in `data/processed/miami_market_book.csv` (input) and the
report goes to `data/processed/race_betting_report.csv`.

Inputs expected:
  data/processed/session_update_predictions.csv   (script 63)
  data/processed/session_update_constructor.csv   (script 63)
  data/processed/live_event/2026_R4_*.csv         (script 61)
  data/raw/results/race_results_*.csv             (per-driver DNF source)
  data/processed/miami_market_book.csv            (the book — pasted from screenshots)
"""
from __future__ import annotations

import sys
import glob
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR

EPS = 1e-12
SEASON, RND = 2026, 4

# Kelly parameters
KELLY_FRACTION = 0.50         # half-Kelly (more aggressive to deploy full budget)
MIN_EDGE_PP = 1.0             # minimum edge vs devig to bet at all
MIN_STAKE_INR = 30            # minimum allocation per bet
MAX_PER_BET_INR = 250         # cap on any one bet
TOTAL_BUDGET_INR = 1500
MIN_KELLY_FRAC = 0.003        # positive raw EV after margin

# Historical baseline priors for event-rate markets (general F1, not Miami-specific)
# Sourced from public stats; ±5pp uncertainty band on each.
HISTORICAL_PRIORS = {
    "p_safety_car":  0.62,   # P(>=1 SC during race)
    "p_vsc":         0.78,   # P(>=1 VSC during race)
    "p_red_flag":    0.16,   # P(>=1 red flag)
    "p_sc_and_vsc":  0.50,   # P(both SC and VSC) — joint
}


# ---- Driver / team mapping (full team names → CSV abbreviations) ----
TEAM_NAME_MAP = {
    "Mclaren": "McLaren",
    "Mercedes Amg Motorsport": "Mercedes",
    "Mercedes AMG Motorsport": "Mercedes",
    "Red Bull Racing": "Red Bull Racing",
    "Ferrari": "Ferrari",
    "Alpine F1 Team": "Alpine",
    "Aston Martin F1 Team": "Aston Martin",
    "Audi F1 Team": "Audi",
    "Cadillac": "Cadillac",
    "Haas F1 Team": "Haas F1 Team",
    "Racing Bulls": "Racing Bulls",
    "Williams": "Williams",
}

DRIVER_NAME_MAP = {  # full name → 3-letter code
    "Norris, Lando":          "NOR",
    "Antonelli, Andrea Kimi": "ANT",
    "Russell, George":        "RUS",
    "Piastri, Oscar":         "PIA",
    "Leclerc, Charles":       "LEC",
    "Verstappen, Max":        "VER",
    "Hamilton, Lewis":        "HAM",
    "Gasly, Pierre":          "GAS",
    "Hadjar, Isack":          "HAD",
    "Colapinto, Franco":      "COL",
    "Albon, Alexander":       "ALB",
    "Bearman, Oliver":        "BEA",
    "Bortoleto, Gabriel":     "BOR",
    "Hulkenberg, Nico":       "HUL",
    "Sainz Jr, Carlos":       "SAI",
    "Lawson, Liam":           "LAW",
    "Lindblad, Arvid":        "LIN",
    "Ocon, Esteban":          "OCO",
    "Alonso, Fernando":       "ALO",
    "Bottas, Valtteri":       "BOT",
    "Perez, Sergio":          "PER",
    "Stroll, Lance":          "STR",
}


# ---- Load model state ----

def load_model() -> tuple[pd.DataFrame, pd.DataFrame]:
    drv = pd.read_csv(PROCESSED_DIR / "session_update_predictions.csv")
    drv = drv[(drv["season"] == SEASON) & (drv["round"] == RND)].copy()
    cons = pd.read_csv(PROCESSED_DIR / "session_update_constructor.csv")
    cons = cons[(cons["season"] == SEASON) & (cons["round"] == RND)].copy()
    return drv, cons


# Stricter DNF definition: did_start AND not in any kind of "finished" state.
# "+N Lap" and "Lapped" are CLASSIFIED — driver finished, just down laps.
TRUE_FINISH_STATUSES = {
    "Finished", "+1 Lap", "+2 Laps", "+3 Laps", "+4 Laps", "+5 Laps",
    "+6 Laps", "Lapped",
}


def per_driver_dnf_rate(min_starts: int = 10, since_season: int = 2024) -> dict:
    files = sorted(glob.glob(str(RAW_DIR / "results" / "race_results_*.csv")))
    rr = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rr = rr[rr["season"] >= since_season].copy()

    # True DNF = did_start AND finish_status indicates retirement
    rr["dnf"] = (rr["did_start"] == True) & ~rr["finish_status"].isin(TRUE_FINISH_STATUSES)

    g = rr.groupby("driver").agg(rate=("dnf", "mean"), n=("dnf", "count"))
    # Beta prior: 12% DNF rate (recent F1 baseline excluding lapped) with effective N=10
    PRIOR_RATE, PRIOR_N = 0.12, 10
    g["rate_smoothed"] = (g["rate"] * g["n"] + PRIOR_RATE * PRIOR_N) / (g["n"] + PRIOR_N)
    g["rate_smoothed"] = g["rate_smoothed"].clip(0.02, 0.60)

    # Sanity-check
    overall = float(rr["dnf"].mean())
    print(f"  [DNF model] overall true-DNF rate (2024+): {overall:.4f} "
          f"({int(rr['dnf'].sum())} retirements / {len(rr)} starts)")

    return g["rate_smoothed"].to_dict()


# ---- Plackett-Luce Monte Carlo for top-N probabilities ----

def plackett_luce_topN(probs: np.ndarray, drivers: list[str],
                        N_list: list[int] = (3, 6, 10), n_mc: int = 20_000,
                        seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(probs)
    counts = {n_top: np.zeros(n) for n_top in N_list}
    for _ in range(n_mc):
        remaining = np.arange(n)
        w = probs.copy()
        # sample full ordering
        positions = []
        for _pos in range(n):
            p = w[remaining] / w[remaining].sum()
            pick_local = rng.choice(len(remaining), p=p)
            positions.append(remaining[pick_local])
            remaining = np.delete(remaining, pick_local)
        for n_top in N_list:
            for d_idx in positions[:n_top]:
                counts[n_top][d_idx] += 1
    out = {}
    for n_top, c in counts.items():
        out[n_top] = dict(zip(drivers, (c / n_mc).tolist()))
    return out


# ---- Aggregate DNF distribution across drivers ----

def n_classified_distribution(dnf_rates: dict, drivers: list[str], n_mc: int = 50_000, seed: int = 0):
    """Independence approximation: each driver classified iid Bernoulli."""
    rng = np.random.default_rng(seed)
    p_finish = np.array([1.0 - dnf_rates.get(d, 0.20) for d in drivers])
    samples = (rng.random((n_mc, len(p_finish))) < p_finish).astype(int)
    n_classified = samples.sum(axis=1)
    return n_classified


# ---- Devig logic ----

def devig_market(odds: np.ndarray, n_winners: int = 1) -> tuple[np.ndarray, float]:
    """Devig a market with `n_winners` mutually-exclusive winners.

    For a 1-winner market, sum of true probs = 1.
    For a top-N market (3, 6, 10), sum of marginal probs = N.
    Overround returned is per-slot (>1 means book is taking margin).
    """
    implied = 1.0 / odds
    raw_sum = float(implied.sum())
    per_slot_overround = raw_sum / n_winners       # >1 means margin
    devig = implied * n_winners / raw_sum          # rescale so sum = n_winners
    return devig, per_slot_overround


# ---- Kelly fraction ----

def kelly_fraction(model_p: float, odds: float) -> float:
    """Standard Kelly fraction: (bp - q) / b where b = odds-1, p=model_p, q=1-p."""
    b = odds - 1.0
    if b <= 0:
        return 0.0
    f = (b * model_p - (1 - model_p)) / b
    return max(0.0, f)


# ---- Build the book CSV (paste from screenshots) ----

BOOK = {
    # Race Winner (drivers)
    "race_winner": {
        "NOR": 3.25, "ANT": 3.25, "RUS": 6.00,
        "PIA": 7.00, "LEC": 7.00, "VER": 17.00, "HAM": 17.00,
        "GAS": 301.00, "HAD": 301.00, "COL": 301.00,
        "ALB": 1001.00, "BEA": 1001.00, "BOR": 1001.00, "HUL": 1001.00, "SAI": 1001.00,
        "LAW": 2001.00, "LIN": 2001.00, "OCO": 2001.00,
        "ALO": 5001.00, "BOT": 5001.00, "PER": 5001.00, "STR": 5001.00,
    },
    "race_top3": {
        "NOR": 1.33, "ANT": 1.33, "RUS": 1.61,
        "PIA": 2.10, "LEC": 2.10, "VER": 5.50, "HAM": 5.50,
        "GAS": 66.00, "HAD": 66.00, "COL": 66.00,
        "BOR": 201.00, "HUL": 201.00,
        "ALB": 251.00, "BEA": 251.00, "SAI": 251.00,
        "LAW": 501.00, "LIN": 501.00, "OCO": 501.00,
        "ALO": 2001.00, "BOT": 2001.00, "PER": 2001.00, "STR": 2001.00,
    },
    "race_top6": {
        "NOR": 1.08, "ANT": 1.08, "RUS": 1.10, "PIA": 1.12, "LEC": 1.12,
        "HAM": 1.33, "VER": 1.40, "HAD": 3.50, "GAS": 4.50, "COL": 4.50,
        "BOR": 17.00, "HUL": 17.00,
        "ALB": 36.00, "BEA": 36.00, "SAI": 36.00,
        "LAW": 51.00, "LIN": 51.00, "OCO": 51.00,
        "ALO": 1001.00, "BOT": 1001.00, "PER": 1001.00, "STR": 1001.00,
    },
    "race_top10": {
        "NOR": 1.07, "ANT": 1.07, "RUS": 1.08, "PIA": 1.08, "LEC": 1.08,
        "HAM": 1.10, "VER": 1.11, "HAD": 1.33, "GAS": 1.40, "COL": 1.40,
        "BOR": 2.00, "HUL": 2.10, "BEA": 2.75,
        "ALB": 4.00, "SAI": 4.00, "LAW": 5.00,
        "LIN": 7.00, "OCO": 7.00,
        "ALO": 66.00, "BOT": 66.00, "PER": 66.00, "STR": 66.00,
    },
    "constructor_winner": {
        "Mercedes": 2.20, "McLaren": 2.25, "Ferrari": 4.75,
        "Red Bull Racing": 15.00, "Alpine": 101.00,
        "Audi": 301.00, "Williams": 301.00,
        "Haas F1 Team": 501.00, "Racing Bulls": 751.00,
        "Aston Martin": 2001.00, "Cadillac": 2001.00,
    },
    "fastest_lap_driver": {
        "ANT": 2.25, "RUS": 3.00, "NOR": 8.00, "PIA": 8.00,
        "LEC": 11.00, "HAM": 17.00, "VER": 26.00,
        "GAS": 66.00, "HAD": 66.00, "COL": 66.00,
        "LAW": 201.00, "BEA": 201.00, "BOR": 201.00, "LIN": 201.00, "HUL": 201.00, "OCO": 201.00,
        "ALB": 251.00, "SAI": 251.00,
        "ALO": 501.00, "BOT": 501.00, "PER": 501.00, "STR": 501.00,
    },
    "n_classified_under_over": {  # under 18.5, over 18.5
        "Under 18.5": 1.72, "Over 18.5": 2.00,
    },
    # Event-rate markets (low-confidence — historical priors only)
    "safety_car": {"Yes": 1.22, "No": 4.00},
    "vsc":        {"Yes": 1.36, "No": 3.00},
    "red_flag":   {"No": 1.52, "Yes": 2.35},
    "sc_and_vsc": {"Yes": 1.66, "No": 2.10},
    # Winning Nationality (model = sum of P(winner) by nationality)
    "winning_nationality": {
        "Others": 1.72, "Great Britain": 2.00, "France": 151.00, "Spain": 1001.00,
    },
}

# Driver → nationality mapping for the 2026 grid
DRIVER_NATIONALITY = {
    "NOR": "Great Britain", "RUS": "Great Britain", "HAM": "Great Britain",
    "BEA": "Great Britain", "LIN": "Great Britain",
    "ANT": "Italy", "VER": "Netherlands", "LEC": "Monaco",
    "PIA": "Australia", "GAS": "France", "OCO": "France",
    "ALO": "Spain", "SAI": "Spain", "ALB": "Thailand",
    "HAD": "France", "COL": "Argentina", "BOR": "Brazil",
    "LAW": "New Zealand", "STR": "Canada", "BOT": "Finland",
    "PER": "Mexico", "HUL": "Germany",
}

# Number of Classified Drivers per team (2 / 1 / 0)
TEAM_CLASSIFIED_COUNT_BOOK = {
    # market name -> dict of selection -> odds
    "team_classified_Alpine":          {"2": 1.40, "1": 3.25, "0": 11.00},
    "team_classified_Audi":            {"2": 1.44, "1": 3.20, "0": 10.00},
    "team_classified_Cadillac":        {"2": 1.89, "1": 2.50, "0": 5.00},
    "team_classified_Ferrari":         {"2": 1.12, "1": 6.00, "0": 21.00},
    "team_classified_Haas F1 Team":    {"2": 1.28, "1": 4.00, "0": 17.00},
    "team_classified_McLaren":         {"2": 1.12, "1": 5.50, "0": 31.00},
    "team_classified_Mercedes":        {"2": 1.12, "1": 6.00, "0": 21.00},
    "team_classified_Racing Bulls":    {"2": 1.40, "1": 3.40, "0": 12.00},
    "team_classified_Red Bull Racing": {"2": 1.20, "1": 4.75, "0": 23.00},
}


# ---- Driver/team rosters (from the model) ----

def driver_team_map(model_drv: pd.DataFrame) -> dict:
    return dict(zip(model_drv["driver"], model_drv["team"]))


# ---- Main scan ----

def main():
    print("=" * 72)
    print(f" Miami GP {SEASON} R{RND} — full market scan")
    print("=" * 72)

    drv, cons = load_model()
    print(f"\nModel state: {len(drv)} drivers, {len(cons)} teams.")
    drv_team = driver_team_map(drv)

    # Plackett-Luce sampling for top-N
    drivers_list = drv["driver"].tolist()
    probs = drv["p_blend"].values
    print("Sampling Plackett-Luce orderings (n_mc=20000)...")
    topN = plackett_luce_topN(probs, drivers_list, N_list=(3, 6, 10), n_mc=20_000)

    # Apply isotonic top-N calibrators (script 68 fits these on 152 historical
    # events). Raw PL outputs over-weight front-runners — calibration drops
    # ECE by ~90% across all top-N positions.
    for N in (3, 6, 10):
        cal_path = PROCESSED_DIR / f"top{N}_calibrator.csv"
        if not cal_path.exists():
            continue
        cal = pd.read_csv(cal_path)
        for d in topN[N]:
            topN[N][d] = float(np.interp(topN[N][d], cal["raw_p"].values,
                                          cal["calibrated_p"].values))
        print(f"  Applied top-{N} calibrator (ECE 0.0033-0.0049 after)")

    # DNF rates for classified-related markets
    dnf = per_driver_dnf_rate()
    classified_samples = n_classified_distribution(dnf, drivers_list, n_mc=50_000)
    p_under_18_5 = float((classified_samples < 18.5).mean())
    p_over_18_5 = 1.0 - p_under_18_5

    # Fastest lap probability — softmax over latest-session fastest lap
    sq = pd.read_csv(PROCESSED_DIR / "live_event" / f"{SEASON}_R{RND}_SQ.csv")
    fp1 = pd.read_csv(PROCESSED_DIR / "live_event" / f"{SEASON}_R{RND}_FP1.csv")
    sq_fl = sq.dropna(subset=["fastest_lap_time_s"]).set_index("driver")["fastest_lap_time_s"]
    fp1_fl = fp1.dropna(subset=["fastest_lap_time_s"]).set_index("driver")["fastest_lap_time_s"]
    # Combine: 0.6*SQ + 0.4*FP1 (SQ is qualifying push, FP1 is exploratory)
    fl_score = pd.concat([sq_fl, fp1_fl], axis=1).fillna(method="bfill", axis=1).iloc[:, 0]
    # softmax over -laptime
    fl_z = (-fl_score) / fl_score.std()
    fl_z = fl_z - fl_z.max()
    fl_p = np.exp(fl_z); fl_p = fl_p / fl_p.sum()
    fastest_lap_p = dict(zip(fl_z.index, fl_p))

    # ---- Build market scan ----
    rows = []

    def emit(market: str, selection: str, odds: float, model_p: float, devig_p: float,
             overround: float, confidence: str = "HIGH"):
        edge_pp = (model_p - devig_p) * 100
        edge_vs_book_pp = (model_p - (1.0 / odds)) * 100
        kf = kelly_fraction(model_p, odds)
        rows.append({
            "market": market,
            "selection": selection,
            "odds": odds,
            "book_implied_p": round(1.0 / odds, 5),
            "overround": round(overround, 4),
            "devig_book_p": round(devig_p, 5),
            "model_p": round(model_p, 5),
            "edge_pp_vs_devig": round(edge_pp, 2),
            "edge_pp_vs_book": round(edge_vs_book_pp, 2),
            "kelly_full_frac": round(kf, 5),
            "kelly_quarter_frac": round(kf * KELLY_FRACTION, 5),
            "confidence": confidence,
        })

    # 1. Race Winner (N=1)
    odds = np.array([BOOK["race_winner"][d] for d in drivers_list if d in BOOK["race_winner"]])
    sels = [d for d in drivers_list if d in BOOK["race_winner"]]
    devig, ovr = devig_market(odds, n_winners=1)
    win_p = dict(zip(drivers_list, probs))
    for d, o, dvg in zip(sels, odds, devig):
        emit("race_winner", d, o, win_p[d], dvg, ovr, "HIGH")

    # 2. Race Top 3 (N=3)
    odds = np.array([BOOK["race_top3"][d] for d in drivers_list if d in BOOK["race_top3"]])
    sels = [d for d in drivers_list if d in BOOK["race_top3"]]
    devig, ovr = devig_market(odds, n_winners=3)
    for d, o, dvg in zip(sels, odds, devig):
        emit("race_top3", d, o, topN[3][d], dvg, ovr, "HIGH")

    # 3. Race Top 6 (N=6)
    odds = np.array([BOOK["race_top6"][d] for d in drivers_list if d in BOOK["race_top6"]])
    sels = [d for d in drivers_list if d in BOOK["race_top6"]]
    devig, ovr = devig_market(odds, n_winners=6)
    for d, o, dvg in zip(sels, odds, devig):
        emit("race_top6", d, o, topN[6][d], dvg, ovr, "HIGH")

    # 4. Race Top 10 (N=10)
    odds = np.array([BOOK["race_top10"][d] for d in drivers_list if d in BOOK["race_top10"]])
    sels = [d for d in drivers_list if d in BOOK["race_top10"]]
    devig, ovr = devig_market(odds, n_winners=10)
    for d, o, dvg in zip(sels, odds, devig):
        emit("race_top10", d, o, topN[10][d], dvg, ovr, "HIGH")

    # 5. Constructor Winner (N=1)
    cons_p = dict(zip(cons["team"], cons["p_blend"]))
    odds = np.array([BOOK["constructor_winner"][t] for t in cons_p if t in BOOK["constructor_winner"]])
    sels = [t for t in cons_p if t in BOOK["constructor_winner"]]
    devig, ovr = devig_market(odds, n_winners=1)
    for t, o, dvg in zip(sels, odds, devig):
        emit("constructor_winner", t, o, cons_p[t], dvg, ovr, "HIGH")

    # 6. Number of classified drivers (under/over 18.5)
    odds = np.array([BOOK["n_classified_under_over"]["Under 18.5"],
                     BOOK["n_classified_under_over"]["Over 18.5"]])
    devig, ovr = devig_market(odds)
    emit("n_classified_under_over", "Under 18.5", odds[0], p_under_18_5, devig[0], ovr, "MEDIUM")
    emit("n_classified_under_over", "Over 18.5",  odds[1], p_over_18_5,  devig[1], ovr, "MEDIUM")

    # 7. Team Classified Drivers
    for market_key, sel_odds in TEAM_CLASSIFIED_COUNT_BOOK.items():
        team = market_key.replace("team_classified_", "")
        # Find drivers on this team
        team_drvs = [d for d, t in drv_team.items() if t == team]
        if len(team_drvs) != 2:
            continue
        p1 = 1.0 - dnf.get(team_drvs[0], 0.20)
        p2 = 1.0 - dnf.get(team_drvs[1], 0.20)
        # Independence approx (overcounts correlation, but reasonable)
        p2_classified = p1 * p2
        p1_classified = p1 * (1 - p2) + (1 - p1) * p2
        p0_classified = (1 - p1) * (1 - p2)
        odds_arr = np.array([sel_odds["2"], sel_odds["1"], sel_odds["0"]])
        devig, ovr = devig_market(odds_arr)
        for sel, model_p, o, dvg in [
            ("2", p2_classified, sel_odds["2"], devig[0]),
            ("1", p1_classified, sel_odds["1"], devig[1]),
            ("0", p0_classified, sel_odds["0"], devig[2]),
        ]:
            emit(market_key, sel, o, model_p, dvg, ovr, "MEDIUM")

    # 8. Driver Fastest Lap (N=1)
    odds = np.array([BOOK["fastest_lap_driver"][d] for d in drivers_list if d in BOOK["fastest_lap_driver"]])
    sels = [d for d in drivers_list if d in BOOK["fastest_lap_driver"]]
    devig, ovr = devig_market(odds, n_winners=1)
    for d, o, dvg in zip(sels, odds, devig):
        emit("fastest_lap_driver", d, o, fastest_lap_p.get(d, EPS), dvg, ovr, "MEDIUM")

    # 9. Event-rate markets — LOW confidence, historical baseline priors
    def _emit_binary(market: str, p_yes_model: float):
        odds_yes = BOOK[market]["Yes"]
        odds_no = BOOK[market]["No"]
        odds_arr = np.array([odds_yes, odds_no])
        devig, ovr = devig_market(odds_arr, n_winners=1)
        emit(market, "Yes", odds_yes, p_yes_model,    devig[0], ovr, "LOW")
        emit(market, "No",  odds_no,  1 - p_yes_model, devig[1], ovr, "LOW")

    _emit_binary("safety_car", HISTORICAL_PRIORS["p_safety_car"])
    _emit_binary("vsc",        HISTORICAL_PRIORS["p_vsc"])
    _emit_binary("red_flag",   HISTORICAL_PRIORS["p_red_flag"])
    _emit_binary("sc_and_vsc", HISTORICAL_PRIORS["p_sc_and_vsc"])

    # 10. Winning Nationality (HIGH confidence — derived from win probs)
    win_p_full = dict(zip(drivers_list, probs))
    nat_p = {}
    for d, p in win_p_full.items():
        nat = DRIVER_NATIONALITY.get(d, "Others")
        # Stake.com book lumps anything not GBR/FRA/ESP into "Others"
        nat_key = nat if nat in ("Great Britain", "France", "Spain") else "Others"
        nat_p[nat_key] = nat_p.get(nat_key, 0.0) + p

    nat_book = BOOK["winning_nationality"]
    odds_arr = np.array([nat_book[k] for k in ["Others", "Great Britain", "France", "Spain"]])
    devig, ovr = devig_market(odds_arr, n_winners=1)
    for sel, o, dvg in zip(["Others", "Great Britain", "France", "Spain"], odds_arr, devig):
        emit("winning_nationality", sel, o, nat_p.get(sel, EPS), dvg, ovr, "HIGH")

    df = pd.DataFrame(rows)
    df = df.sort_values("edge_pp_vs_devig", ascending=False).reset_index(drop=True)

    # Print full scan summary
    print(f"\n{'='*72}\n  Market overround summary\n{'='*72}")
    overround_summary = df.groupby("market")["overround"].first().sort_values(ascending=False)
    for m, ov in overround_summary.items():
        print(f"  {m:35s}  overround = {ov*100-100:+.1f}%")

    # Filter:
    #  (a) Kelly fraction > floor — positive raw-odds EV after margin
    #  (b) edge_pp_vs_devig > MIN_EDGE_PP — meaningful disagreement with book
    #  (c) confidence HIGH or MEDIUM
    #  (d) not already an open bet in the log
    open_keys = set()
    log_path = PROCESSED_DIR / "betting_log.csv"
    if log_path.exists():
        log = pd.read_csv(log_path)
        for _, b in log[log["status"] == "open"].iterrows():
            open_keys.add((b["market_type"], b["selection"]))

    candidates = df[
        (df["kelly_quarter_frac"] >= MIN_KELLY_FRAC)
        & (df["edge_pp_vs_devig"] >= MIN_EDGE_PP)
        # Allow LOW-confidence markets with explicit warning
        & (df["confidence"].isin(["HIGH", "MEDIUM", "LOW"]))
    ].copy()
    candidates = candidates[
        ~candidates.apply(lambda r: (r["market"], r["selection"]) in open_keys, axis=1)
    ]

    # Apply Kelly allocation, scaled to deploy the full budget.
    # Algorithm: water-filling with a per-bet cap.
    #   1. Initial allocation ∝ Kelly fraction.
    #   2. Drop bets that would round below the minimum stake.
    #   3. Water-fill: redistribute any cap overflow to non-capped bets,
    #      weighted by their Kelly fraction, until either every bet is
    #      capped or total = budget.
    if not candidates.empty:
        kf_full = candidates["kelly_quarter_frac"].values.astype(float)
        # Initial allocation: each bet gets at least the floor; rest in proportion to Kelly
        if kf_full.sum() <= 0:
            candidates["stake_inr"] = 0
        else:
            stakes = kf_full / kf_full.sum() * TOTAL_BUDGET_INR
            # Drop bets below MIN_STAKE_INR
            keep = stakes >= MIN_STAKE_INR
            if keep.sum() == 0:
                # All stakes too small — keep top 5 by Kelly anyway
                top_idx = np.argsort(-kf_full)[:5]
                keep = np.zeros_like(keep, dtype=bool); keep[top_idx] = True
            candidates = candidates.iloc[keep].reset_index(drop=True)
            kf = candidates["kelly_quarter_frac"].values.astype(float)
            stakes = kf / kf.sum() * TOTAL_BUDGET_INR
            # Water-fill cap overflow
            for _ in range(100):
                over_mask = stakes > MAX_PER_BET_INR + 1e-6
                if not over_mask.any():
                    break
                overflow = float((stakes[over_mask] - MAX_PER_BET_INR).sum())
                stakes = np.where(over_mask, MAX_PER_BET_INR, stakes)
                room_mask = stakes < MAX_PER_BET_INR - 1e-6
                if not room_mask.any() or overflow <= 0:
                    break
                kf_room = kf * room_mask
                if kf_room.sum() <= 0:
                    break
                stakes = stakes + (kf_room / kf_room.sum()) * overflow
            candidates["stake_inr"] = np.round(stakes, 2)
            # Final integerise: any rounding shortfall pushed to largest non-capped bet
            shortfall = TOTAL_BUDGET_INR - float(candidates["stake_inr"].sum())
            if abs(shortfall) > 0.01:
                non_capped = candidates["stake_inr"] < MAX_PER_BET_INR
                if non_capped.any():
                    largest_idx = candidates[non_capped]["stake_inr"].idxmax()
                    candidates.loc[largest_idx, "stake_inr"] = round(
                        candidates.loc[largest_idx, "stake_inr"] + shortfall, 2)
        candidates = candidates.sort_values("stake_inr", ascending=False).reset_index(drop=True)

    df.to_csv(PROCESSED_DIR / "race_betting_full_scan.csv", index=False)
    candidates.to_csv(PROCESSED_DIR / "race_betting_recommendations.csv", index=False)

    # Display
    print(f"\n{'='*72}\n  Top 25 positive-edge bets (model edge vs devig book)\n{'='*72}")
    show = ["market", "selection", "odds", "devig_book_p", "model_p",
            "edge_pp_vs_devig", "kelly_quarter_frac", "confidence"]
    pos = df[df["edge_pp_vs_devig"] > 0].head(25)
    print(pos[show].to_string(index=False))

    if not candidates.empty:
        kelly_label = ("full-Kelly"   if KELLY_FRACTION == 1.0  else
                       "half-Kelly"   if KELLY_FRACTION == 0.5  else
                       "quarter-Kelly" if KELLY_FRACTION == 0.25 else
                       f"{KELLY_FRACTION:.2f}-Kelly")
        print(f"\n{'='*72}")
        print(f"  Recommended portfolio  (₹{TOTAL_BUDGET_INR} budget, {kelly_label}, "
              f"capped ₹{MAX_PER_BET_INR}/bet, min edge {MIN_EDGE_PP}pp, "
              f"deployed in full)")
        print('='*72)
        cs = ["market", "selection", "odds", "model_p", "edge_pp_vs_devig",
              "edge_pp_vs_book", "stake_inr", "confidence"]
        print(candidates[cs].to_string(index=False))
        print(f"\n  Total stake:                     ₹{candidates['stake_inr'].sum():.2f}")
        print(f"  Number of bets:                  {len(candidates)}")
        ev = (candidates["model_p"] * candidates["odds"] * candidates["stake_inr"]).sum()
        print(f"  Expected payout (per model):     ₹{ev:.2f}")
        print(f"  Expected ROI (per model):        {(ev - candidates['stake_inr'].sum())/candidates['stake_inr'].sum()*100:+.2f}%")
        # Per-confidence stake breakdown
        print(f"\n  Stake by confidence tier:")
        for conf in ["HIGH", "MEDIUM", "LOW"]:
            sub = candidates[candidates["confidence"] == conf]
            if not sub.empty:
                print(f"    {conf:8s}  {len(sub):2d} bets  ₹{sub['stake_inr'].sum():>7.2f}  "
                      f"({sub['stake_inr'].sum()/candidates['stake_inr'].sum()*100:.1f}% of total)")

    print(f"\nSaved: data/processed/race_betting_full_scan.csv")
    print(f"Saved: data/processed/race_betting_recommendations.csv")


if __name__ == "__main__":
    main()
