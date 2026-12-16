"""
Script 66 — Sprint race market scanner.

Sprint races are a different format from the main race:
  - ~100 km, no mandatory pit stops
  - Higher correlation with Sprint Qualifying grid (no strategy overlay)
  - Lower DNF rate (~5% / driver vs ~12% in main race) — fewer laps
  - Front-running drivers convert SQ pole at ~50-55% (vs main race ~30-40%)

The Sunday-race model in this repository is NOT directly applicable to
sprint outcomes. This script builds a sprint-specific model that:
  1. Uses Sprint Qualifying position as the dominant signal.
  2. Applies driver-skill modifier from blended winner probabilities
     (script 63's `p_blend`).
  3. Uses Plackett-Luce sampling to derive top-3 / top-6 / top-8 / H2H.
  4. Lower DNF assumption for sprint.

Reads:
  data/processed/live_event/2026_R4_SQ.csv     (sprint qualifying grid)
  data/processed/session_update_predictions.csv (driver-skill prior)

Saves:
  data/processed/sprint_betting_full_scan.csv
  data/processed/sprint_betting_recommendations.csv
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

# Budget split per user instruction
BUDGET_OUTRIGHTS = 500    # winner / top-N / constructor / retirement / margin / groups
BUDGET_H2H       = 500    # head-to-head pairs

KELLY_FRACTION = 0.50      # half-Kelly
MAX_PER_BET_INR = 150      # smaller cap given smaller per-budget pool
MIN_STAKE_INR = 25
MIN_EDGE_PP_DEVIG = 1.0    # minimum edge vs devig book
MIN_KELLY_FRAC = 0.003     # positive raw EV after margin

# Sprint-specific assumptions (calibrated to historical F1 sprint stats)
# These are heuristic priors — pole-sitter wins ~55%, P2 ~22%, P3 ~13%, etc.
# SHUFFLE_TEMP controls how much position movement happens; lower = stickier grid.
SQ_TEMP = 2.5              # softmax temperature on SQ rank (sprint ≈ very sticky)
SKILL_WEIGHT = 0.30        # how much driver skill perturbs SQ-derived probs
SPRINT_DNF_BASELINE = 0.05  # ~5% DNF per driver in a sprint (vs 12% race)


def load_sq_grid() -> pd.DataFrame:
    p = PROCESSED_DIR / "live_event" / f"{SEASON}_R{RND}_SQ.csv"
    df = pd.read_csv(p)
    df = df.dropna(subset=["fastest_lap_time_s"]).copy()
    df["sq_rank"] = df["fastest_lap_time_s"].rank(method="min").astype(int)
    df = df.sort_values("sq_rank").reset_index(drop=True)
    return df[["driver", "team", "fastest_lap_time_s", "sq_rank"]]


def load_skill_prior() -> dict:
    p = PROCESSED_DIR / "session_update_predictions.csv"
    df = pd.read_csv(p)
    df = df[(df["season"] == SEASON) & (df["round"] == RND)]
    return dict(zip(df["driver"], df["p_model"]))   # use the long-history model prior


def sprint_winner_probabilities(sq: pd.DataFrame, skill_prior: dict) -> pd.DataFrame:
    """Combine SQ rank with driver-skill prior in log-space."""
    sq = sq.copy()
    # Component 1: softmax over -SQ_rank (low rank = high prob)
    z_grid = -sq["sq_rank"].values / SQ_TEMP
    z_grid = z_grid - z_grid.max()
    p_grid = np.exp(z_grid); p_grid = p_grid / p_grid.sum()

    # Component 2: skill prior (use long-history model)
    p_skill = np.array([max(skill_prior.get(d, 1e-3), 1e-6) for d in sq["driver"]])
    p_skill = p_skill / p_skill.sum()

    # Geometric blend in log-space:
    log_p = (1 - SKILL_WEIGHT) * np.log(p_grid + EPS) + SKILL_WEIGHT * np.log(p_skill + EPS)
    log_p = log_p - log_p.max()
    p = np.exp(log_p); p = p / p.sum()

    sq["sprint_p_win"] = p
    return sq


def plackett_luce_topN(probs: np.ndarray, drivers: list[str],
                        N_list=(3, 6, 8), n_mc=15_000, seed=0,
                        dnf_rates: dict | None = None) -> dict:
    """Plackett-Luce sampling with DNF haircut.

    DNF-adjusted P(driver in top N) = P(driver finishes) × P(top N | finishes).
    Without this, short-odds top-N bets like P1 in top-8 look near-arb but
    actually have ~5% irreducible DNF tail that the bookie has priced in.
    """
    rng = np.random.default_rng(seed)
    n = len(probs)
    counts = {n_top: np.zeros(n) for n_top in N_list}
    for _ in range(n_mc):
        remaining = np.arange(n)
        w = probs.copy()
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
        p_top = c / n_mc
        if dnf_rates is not None:
            # P(top N) = P(finishes) × P(top N | finishes)
            # Approx: multiply by per-driver finish probability
            p_finish = np.array([1 - dnf_rates.get(d, SPRINT_DNF_BASELINE)
                                 for d in drivers])
            p_top = p_top * p_finish
        out[n_top] = dict(zip(drivers, p_top.tolist()))
    return out


def h2h_prob(p_a: float, p_b: float) -> float:
    """P(A beats B in sprint) ≈ p_a / (p_a + p_b) using winner-prob ratio
    (Bradley-Terry approximation). Reasonable for sprints where DNF is low
    so beating means finishing ahead."""
    if p_a + p_b < EPS:
        return 0.5
    return p_a / (p_a + p_b)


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


def emit_row(rows, market, selection, odds, model_p, devig_p, overround, conf="HIGH"):
    edge_devig = (model_p - devig_p) * 100
    edge_book = (model_p - 1 / odds) * 100
    kf = kelly_fraction(model_p, odds)
    rows.append({
        "market": market, "selection": selection,
        "odds": odds, "book_implied_p": round(1/odds, 5),
        "overround": round(overround, 4),
        "devig_book_p": round(devig_p, 5),
        "model_p": round(model_p, 5),
        "edge_pp_vs_devig": round(edge_devig, 2),
        "edge_pp_vs_book": round(edge_book, 2),
        "kelly_full_frac": round(kf, 5),
        "kelly_quarter_frac": round(kf * KELLY_FRACTION, 5),
        "confidence": conf,
    })


# Sprint markets from the screenshots
BOOK = {
    "sprint_winner": {
        "NOR": 1.83, "ANT": 3.00, "LEC": 8.00, "PIA": 8.50, "RUS": 26.00, "VER": 51.00,
        "HAM": 66.00, "GAS": 501.00, "HAD": 501.00, "COL": 501.00,
        "BOR": 1001.00, "HUL": 1001.00,
        "BEA": 1501.00, "ALB": 2001.00, "SAI": 2001.00,
        "LAW": 2501.00, "LIN": 2501.00, "OCO": 2501.00,
        "ALO": 5001.00, "BOT": 5001.00, "PER": 5001.00, "STR": 5001.00,
    },
    "sprint_top3": {
        "NOR": 1.10, "ANT": 1.12, "LEC": 1.57, "PIA": 1.83, "RUS": 4.00, "VER": 8.00,
        "HAM": 9.00, "HAD": 151.00, "GAS": 201.00, "COL": 201.00,
        "BOR": 251.00, "HUL": 251.00, "BEA": 501.00,
        "ALB": 1001.00, "SAI": 1001.00,
        "LAW": 1501.00, "LIN": 1501.00, "OCO": 1501.00,
        "ALO": 2501.00, "BOT": 2501.00, "PER": 2501.00, "STR": 2501.00,
    },
    "sprint_top6": {
        "NOR": 1.05, "ANT": 1.05, "LEC": 1.07, "RUS": 1.08, "PIA": 1.08,
        "VER": 1.25, "HAM": 1.50, "HAD": 3.50, "COL": 6.00,
        "GAS": 7.00, "BOR": 15.00, "HUL": 15.00,
        "BEA": 26.00, "ALB": 51.00, "SAI": 51.00,
        "LAW": 66.00, "LIN": 66.00, "OCO": 66.00,
        "ALO": 1001.00, "BOT": 1001.00, "PER": 1001.00, "STR": 1001.00,
    },
    "sprint_top8": {
        "NOR": 1.04, "ANT": 1.04, "RUS": 1.05, "PIA": 1.05, "LEC": 1.05,
        "VER": 1.06, "HAM": 1.08, "HAD": 1.66, "COL": 1.83,
        "GAS": 2.20, "BOR": 6.00, "HUL": 6.00,
        "BEA": 10.00, "ALB": 15.00, "SAI": 15.00,
        "LAW": 17.00, "LIN": 17.00, "OCO": 17.00,
        "ALO": 201.00, "BOT": 201.00, "PER": 201.00, "STR": 201.00,
    },
    "sprint_constructor": {
        "McLaren": 1.57, "Mercedes": 2.75, "Ferrari": 7.00,
        "Red Bull Racing": 36.00, "Alpine": 201.00, "Audi": 501.00,
        "Haas F1 Team": 751.00, "Williams": 1001.00, "Racing Bulls": 1501.00,
        "Aston Martin": 2501.00, "Cadillac": 2501.00,
    },
    "sprint_winning_margin": {
        "Under 2 Seconds": 2.35, "2-4 Seconds": 2.75, "Over 4 Seconds": 3.00,
    },
    # First Driver Retirement — only top retirement-prone drivers shown
    "sprint_first_driver_retirement": {
        "No Retirement": 3.00, "ALO": 11.00, "PER": 11.00,
        "STR": 15.00, "ALB": 17.00, "BOT": 17.00, "SAI": 19.00,
        "BOR": 21.00, "HUL": 21.00,
        "GAS": 26.00, "LAW": 26.00, "BEA": 26.00, "COL": 26.00, "LIN": 26.00, "OCO": 26.00,
        "NOR": 41.00, "PIA": 41.00, "HAD": 41.00, "ANT": 41.00, "VER": 41.00,
        "HAM": 51.00, "LEC": 51.00, "RUS": 66.00,
    },
    "sprint_first_constructor_retirement": {
        "No Retirement": 3.00, "Aston Martin": 6.50, "Cadillac": 7.00,
        "Williams": 9.00, "Audi": 11.00, "Alpine": 13.00,
        "Racing Bulls": 13.00, "Haas F1 Team": 13.00,
        "McLaren": 21.00, "Red Bull Racing": 21.00,
        "Ferrari": 23.00, "Mercedes": 23.00,
    },
    "sprint_group_1": {"NOR": 1.80, "ANT": 2.85, "LEC": 8.00, "PIA": 8.50},
    "sprint_group_2": {"RUS": 1.66, "HAM": 3.50, "VER": 4.00, "HAD": 51.00},
    "sprint_group_3": {"COL": 1.90, "GAS": 2.50, "BOR": 9.00, "HUL": 9.00},
}

# 12 head-to-head pairs from the screenshots
H2H_PAIRS = [
    ("NOR", "PIA", 1.22, 4.00),
    ("NOR", "ANT", 1.57, 2.20),
    ("ANT", "PIA", 1.58, 2.35),
    ("LEC", "PIA", 1.64, 2.20),
    ("LEC", "RUS", 1.25, 3.45),
    ("VER", "HAM", 1.85, 1.93),
    ("COL", "GAS", 1.80, 2.00),
    ("BOR", "HUL", 1.61, 2.15),
    ("PER", "BOT", 1.70, 2.10),
    ("ALO", "STR", 1.24, 3.95),
    ("BEA", "OCO", 1.16, 4.50),
    ("LAW", "LIN", 1.72, 1.95),
]

DRIVER_TEAM_MAP = {  # for constructor markets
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


def water_fill_allocate(candidates: pd.DataFrame, budget: float,
                         max_per_bet: float = MAX_PER_BET_INR,
                         min_stake: float = MIN_STAKE_INR) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    kf = candidates["kelly_quarter_frac"].values.astype(float)
    if kf.sum() <= 0:
        candidates["stake_inr"] = 0
        return candidates
    stakes = kf / kf.sum() * budget
    keep = stakes >= min_stake
    if keep.sum() == 0:
        keep = np.argsort(-kf)[:5]
        keep_mask = np.zeros_like(kf, dtype=bool); keep_mask[keep] = True
        candidates = candidates.iloc[keep_mask].reset_index(drop=True)
    else:
        candidates = candidates.iloc[keep].reset_index(drop=True)
    kf = candidates["kelly_quarter_frac"].values.astype(float)
    stakes = kf / kf.sum() * budget
    for _ in range(100):
        over_mask = stakes > max_per_bet + 1e-6
        if not over_mask.any():
            break
        overflow = float((stakes[over_mask] - max_per_bet).sum())
        stakes = np.where(over_mask, max_per_bet, stakes)
        room_mask = stakes < max_per_bet - 1e-6
        if not room_mask.any() or overflow <= 0:
            break
        kf_room = kf * room_mask
        if kf_room.sum() <= 0:
            break
        stakes = stakes + (kf_room / kf_room.sum()) * overflow
    candidates["stake_inr"] = np.round(stakes, 2)
    shortfall = budget - float(candidates["stake_inr"].sum())
    if abs(shortfall) > 0.01:
        non_capped = candidates["stake_inr"] < max_per_bet
        if non_capped.any():
            largest_idx = candidates[non_capped]["stake_inr"].idxmax()
            candidates.loc[largest_idx, "stake_inr"] = round(
                candidates.loc[largest_idx, "stake_inr"] + shortfall, 2)
    return candidates.sort_values("stake_inr", ascending=False).reset_index(drop=True)


def main():
    print("=" * 72)
    print(f" Miami GP {SEASON} R{RND} — SPRINT MARKET SCAN (post-SQ)")
    print("=" * 72)

    sq = load_sq_grid()
    skill = load_skill_prior()
    drv = sprint_winner_probabilities(sq, skill)

    drivers_list = drv["driver"].tolist()
    sprint_p = drv["sprint_p_win"].values

    print("\n=== Sprint winner probabilities (SQ + skill blend) ===")
    print(drv[["sq_rank", "driver", "team", "sprint_p_win"]].head(10).to_string(
        index=False, formatters={"sprint_p_win": "{:.4f}".format}))

    # Sprint DNF rates per driver — race rate / ~2.5 (sprint is shorter)
    # Front-runners ~3%, mid ~5%, back ~7%
    sprint_dnf = {}
    for d, rnk in zip(drv["driver"], drv["sq_rank"]):
        if rnk <= 5: sprint_dnf[d] = 0.03
        elif rnk <= 12: sprint_dnf[d] = 0.05
        else: sprint_dnf[d] = 0.07

    # Plackett-Luce top-N WITH DNF haircut
    print("\nSampling Plackett-Luce orderings with DNF haircut (n_mc=15000)...")
    topN = plackett_luce_topN(sprint_p, drivers_list, N_list=(3, 6, 8),
                               dnf_rates=sprint_dnf)

    # Constructor sprint probs = sum of teammate winner probs
    cons_p = {}
    for d, p in zip(drivers_list, sprint_p):
        team = DRIVER_TEAM_MAP.get(d)
        if team:
            cons_p[team] = cons_p.get(team, 0.0) + float(p)

    # Build outright market scan
    rows = []

    # 1. Sprint winner (N=1)
    sels = [d for d in drivers_list if d in BOOK["sprint_winner"]]
    odds = np.array([BOOK["sprint_winner"][d] for d in sels])
    devig, ovr = devig_market(odds, n_winners=1)
    p_map = dict(zip(drivers_list, sprint_p))
    for d, o, dvg in zip(sels, odds, devig):
        emit_row(rows, "sprint_winner", d, o, p_map.get(d, EPS), dvg, ovr, "HIGH")

    # 2. Sprint top 3, top 6, top 8 (N=3,6,8)
    for n_top, key in [(3, "sprint_top3"), (6, "sprint_top6"), (8, "sprint_top8")]:
        sels = [d for d in drivers_list if d in BOOK[key]]
        odds = np.array([BOOK[key][d] for d in sels])
        devig, ovr = devig_market(odds, n_winners=n_top)
        for d, o, dvg in zip(sels, odds, devig):
            emit_row(rows, key, d, o, topN[n_top].get(d, EPS), dvg, ovr, "HIGH")

    # 3. Constructor (N=1)
    sels = [t for t in cons_p if t in BOOK["sprint_constructor"]]
    odds = np.array([BOOK["sprint_constructor"][t] for t in sels])
    devig, ovr = devig_market(odds, n_winners=1)
    for t, o, dvg in zip(sels, odds, devig):
        emit_row(rows, "sprint_constructor", t, o, cons_p.get(t, EPS), dvg, ovr, "HIGH")

    # 4. Group winners (N=1 within each group)
    for grp_key in ["sprint_group_1", "sprint_group_2", "sprint_group_3"]:
        grp_drivers = list(BOOK[grp_key].keys())
        grp_p = np.array([p_map.get(d, EPS) for d in grp_drivers])
        grp_p_norm = grp_p / grp_p.sum() if grp_p.sum() > 0 else grp_p
        odds = np.array([BOOK[grp_key][d] for d in grp_drivers])
        devig, ovr = devig_market(odds, n_winners=1)
        for d, o, dvg, mp in zip(grp_drivers, odds, devig, grp_p_norm):
            emit_row(rows, grp_key, d, o, float(mp), dvg, ovr, "HIGH")

    # 5. Winning Margin (LOW conf — heuristic only, sprint gaps are usually <2s)
    margin_priors = {"Under 2 Seconds": 0.50, "2-4 Seconds": 0.30, "Over 4 Seconds": 0.20}
    odds = np.array([BOOK["sprint_winning_margin"][k] for k in margin_priors])
    devig, ovr = devig_market(odds, n_winners=1)
    for sel, o, dvg in zip(margin_priors, odds, devig):
        emit_row(rows, "sprint_winning_margin", sel, o, margin_priors[sel], dvg, ovr, "LOW")

    # 6. First Driver Retirement (LOW conf — based on driver DNF + position)
    # Independence approx: P(driver d is first to retire) ≈
    #   p_dnf_d * exp(-some_rank_penalty)/Z. Use sprint DNF baseline scaled by position.
    # Cleaner: P(d retires | sprint) ≈ sprint_dnf_baseline * (1 + positional adjustment)
    # For simplicity, use historical patterns: back-of-grid drivers retire more.
    # Map driver → retirement weight roughly tracking SQ rank.
    n = len(drivers_list)
    retire_weights = {}
    for d, rnk in zip(drv["driver"], drv["sq_rank"]):
        # Higher rank (further back) → higher retirement probability per sprint
        # Roughly: front 5 have ~3% per sprint, mid 10 have ~5%, back 7 have ~8%
        if rnk <= 5: w = 0.03
        elif rnk <= 12: w = 0.05
        else: w = 0.08
        retire_weights[d] = w
    total_retire_w = sum(retire_weights.values())
    p_no_retirement_sprint = float(np.prod([1 - w for w in retire_weights.values()]))

    # P(driver d is first retirement | someone retires) ≈ w_d / sum(w_i)
    p_retire_someone = 1 - p_no_retirement_sprint

    odds = np.array([BOOK["sprint_first_driver_retirement"][k]
                     for k in BOOK["sprint_first_driver_retirement"]])
    devig, ovr = devig_market(odds, n_winners=1)
    for sel, o, dvg in zip(BOOK["sprint_first_driver_retirement"], odds, devig):
        if sel == "No Retirement":
            mp = p_no_retirement_sprint
        else:
            mp = p_retire_someone * (retire_weights.get(sel, 0.05) / total_retire_w)
        emit_row(rows, "sprint_first_driver_retirement", sel, o, mp, dvg, ovr, "LOW")

    # 7. First Constructor Retirement (LOW conf, similar logic)
    cons_retire_w = {}
    for t in set(DRIVER_TEAM_MAP.values()):
        members = [d for d in drivers_list if DRIVER_TEAM_MAP.get(d) == t]
        # Constructor retires first if any of its drivers does
        cons_retire_w[t] = sum(retire_weights.get(d, 0.05) for d in members)
    total_cons_w = sum(cons_retire_w.values())

    odds = np.array([BOOK["sprint_first_constructor_retirement"][k]
                     for k in BOOK["sprint_first_constructor_retirement"]])
    devig, ovr = devig_market(odds, n_winners=1)
    for sel, o, dvg in zip(BOOK["sprint_first_constructor_retirement"], odds, devig):
        if sel == "No Retirement":
            mp = p_no_retirement_sprint
        else:
            mp = p_retire_someone * (cons_retire_w.get(sel, 0.10) / total_cons_w)
        emit_row(rows, "sprint_first_constructor_retirement", sel, o, mp, dvg, ovr, "LOW")

    df_outrights = pd.DataFrame(rows)

    # Build H2H scan with per-driver DNF rates
    h2h_rows = []
    for a, b, oa, ob in H2H_PAIRS:
        pa = float(p_map.get(a, EPS))
        pb = float(p_map.get(b, EPS))
        p_finish_a = 1 - sprint_dnf.get(a, SPRINT_DNF_BASELINE)
        p_finish_b = 1 - sprint_dnf.get(b, SPRINT_DNF_BASELINE)
        p_both_finish = p_finish_a * p_finish_b
        p_a_only = p_finish_a * (1 - p_finish_b)
        p_b_only = (1 - p_finish_a) * p_finish_b
        p_neither = (1 - p_finish_a) * (1 - p_finish_b)

        # H2H sportsbook rule: A wins iff A finishes ahead of B; if BOTH DNF,
        # the lower position is the higher original grid position (typically
        # void at most books, but conservative: split 50/50 of p_neither).
        # Bradley-Terry on win_probs is structurally over-confident
        # (ECE 0.116 raw); apply isotonic calibrator from script 69.
        p_a_beats_b_finish = h2h_prob(pa, pb)
        h2h_cal_path = PROCESSED_DIR / "h2h_cross_team_calibrator.csv"
        if h2h_cal_path.exists():
            h2h_cal = pd.read_csv(h2h_cal_path)
            p_a_beats_b_finish = float(np.interp(
                p_a_beats_b_finish,
                h2h_cal["raw_p"].values,
                h2h_cal["calibrated_p"].values,
            ))
        model_p_a = (p_both_finish * p_a_beats_b_finish
                     + p_a_only
                     + 0.5 * p_neither)
        model_p_b = 1.0 - model_p_a

        odds = np.array([oa, ob])
        devig, ovr = devig_market(odds, n_winners=1)
        emit_row(h2h_rows, f"h2h_{a}_{b}", a, oa, model_p_a, devig[0], ovr, "MEDIUM")
        emit_row(h2h_rows, f"h2h_{a}_{b}", b, ob, model_p_b, devig[1], ovr, "MEDIUM")

    df_h2h = pd.DataFrame(h2h_rows)

    # Filter open bets
    open_keys = set()
    log_path = PROCESSED_DIR / "betting_log.csv"
    if log_path.exists():
        log = pd.read_csv(log_path)
        for _, b in log[log["status"] == "open"].iterrows():
            open_keys.add((b["market_type"], b["selection"]))

    def positive_filter(df):
        out = df[
            (df["kelly_quarter_frac"] >= MIN_KELLY_FRAC)
            & (df["edge_pp_vs_devig"] >= MIN_EDGE_PP_DEVIG)
        ].copy()
        out = out[~out.apply(lambda r: (r["market"], r["selection"]) in open_keys, axis=1)]
        return out

    cand_outrights = positive_filter(df_outrights)
    cand_h2h = positive_filter(df_h2h)

    # Allocate budgets separately
    cand_outrights = water_fill_allocate(cand_outrights, BUDGET_OUTRIGHTS)
    cand_h2h = water_fill_allocate(cand_h2h, BUDGET_H2H)

    # Display
    print(f"\n{'='*72}\n  Top 20 positive-edge OUTRIGHT bets (sprint)\n{'='*72}")
    show = ["market", "selection", "odds", "devig_book_p", "model_p",
            "edge_pp_vs_devig", "edge_pp_vs_book", "kelly_quarter_frac", "confidence"]
    pos_o = df_outrights[df_outrights["edge_pp_vs_devig"] > 0].sort_values("edge_pp_vs_devig", ascending=False).head(20)
    print(pos_o[show].to_string(index=False))

    print(f"\n{'='*72}\n  All H2H pairs — model edge\n{'='*72}")
    print(df_h2h[show].to_string(index=False))

    print(f"\n{'='*72}\n  RECOMMENDED OUTRIGHT PORTFOLIO (₹{BUDGET_OUTRIGHTS} budget)\n{'='*72}")
    if not cand_outrights.empty:
        cs = ["market", "selection", "odds", "model_p", "edge_pp_vs_devig", "edge_pp_vs_book", "stake_inr", "confidence"]
        print(cand_outrights[cs].to_string(index=False))
        ev = (cand_outrights["model_p"] * cand_outrights["odds"] * cand_outrights["stake_inr"]).sum()
        print(f"\n  Total stake:      ₹{cand_outrights['stake_inr'].sum():.2f}")
        print(f"  N bets:           {len(cand_outrights)}")
        print(f"  E[payout]:        ₹{ev:.2f}")
        print(f"  E[ROI]:           {(ev - cand_outrights['stake_inr'].sum())/cand_outrights['stake_inr'].sum()*100:+.2f}%")
    else:
        print("  No positive-edge outright bets found.")

    print(f"\n{'='*72}\n  RECOMMENDED H2H PORTFOLIO (₹{BUDGET_H2H} budget)\n{'='*72}")
    if not cand_h2h.empty:
        cs = ["market", "selection", "odds", "model_p", "edge_pp_vs_devig", "edge_pp_vs_book", "stake_inr", "confidence"]
        print(cand_h2h[cs].to_string(index=False))
        ev = (cand_h2h["model_p"] * cand_h2h["odds"] * cand_h2h["stake_inr"]).sum()
        print(f"\n  Total stake:      ₹{cand_h2h['stake_inr'].sum():.2f}")
        print(f"  N bets:           {len(cand_h2h)}")
        print(f"  E[payout]:        ₹{ev:.2f}")
        print(f"  E[ROI]:           {(ev - cand_h2h['stake_inr'].sum())/cand_h2h['stake_inr'].sum()*100:+.2f}%")
    else:
        print("  No positive-edge H2H bets found.")

    # Save
    df_outrights.to_csv(PROCESSED_DIR / "sprint_betting_full_scan.csv", index=False)
    df_h2h.to_csv(PROCESSED_DIR / "sprint_h2h_scan.csv", index=False)
    pd.concat([cand_outrights, cand_h2h], ignore_index=True).to_csv(
        PROCESSED_DIR / "sprint_betting_recommendations.csv", index=False)
    print(f"\nSaved scans + recommendations to data/processed/sprint_*.csv")


if __name__ == "__main__":
    main()
