"""
Script 55 — Predict the next F1 event.

This is a live prediction script (not walk-forward eval). It:
  1. Identifies the most recent completed event in the processed dataset
  2. Looks up the following round in the FastF1 schedule (never a hardcoded
     literal — a stale --round default silently produces a forecast of a race
     that has already happened, which is exactly the failure mode this avoids)
  3. Takes each driver's feature vector as-of the latest completed event
  4. Trains the grid-prediction regressor on ALL events through most-recent
  5. Predicts finish positions for the driver lineup at the next event
  6. Produces:
     - grid ranking (who's predicted to finish where)
     - decimal "fair" odds for each driver winning (derived from rank-score)
     - decimal "fair" odds for each teammate H2H matchup

Output: prints table + saves data/processed/next_race_predictions.csv

Usage:
    python scripts/55_predict_next_race.py                          # auto-detect next event
    python scripts/55_predict_next_race.py --season 2026 --round 4  # override
"""
import sys
import argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import PROCESSED_DIR, resolve_track_key, track_demands


# Use the same feature list as script 47 for the grid regressor
FEATURES = [
    "field_elo_pre", "field_elo_n_pre",
    "cluster_elo_pre", "cluster_elo_n_pre",
    "pl_skill_pre", "pl_n_pre",
    "rolling_quali_delta_mean", "rolling_race_pace_delta_mean",
    "rolling_quali_h2h_winrate", "rolling_racepace_h2h_winrate",
    "quali_prior_strength", "quali_prior_winrate",
    "race_prior_strength", "race_prior_winrate",
    "quali_decayed_prior_strength", "quali_decayed_prior_winrate",
    "race_decayed_prior_strength", "race_decayed_prior_winrate",
    "rolling_positions_gained_mean", "rolling_dnf_rate",
    "quali_delta_volatility", "race_pace_delta_volatility",
    "quali_delta_momentum", "race_pace_delta_momentum",
    "style_asymmetry",
    "cluster_quali_delta_mean", "cluster_race_pace_delta_mean",
    "team_rolling_quali_strength", "team_rolling_race_strength",
    "is_high_speed_track", "is_traction_track", "is_high_deg_track",
    "is_wet_event", "is_dry_event",
    "straight_demand", "slow_demand", "high_speed_demand",
    "traction_demand", "deg_severity",
    "rolling_sector1_skill", "rolling_sector2_skill", "rolling_sector3_skill",
    "event_sector1_demand", "event_sector2_demand", "event_sector3_demand",
    "rolling_deg_skill",
    "rolling_defense_quality", "rolling_attack_quality", "rolling_racecraft_net",
]


def load_data():
    wdt = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    field_elo = pd.read_csv(PROCESSED_DIR / "field_elo_driver.csv")
    cluster_elo = pd.read_csv(PROCESSED_DIR / "cluster_elo_driver.csv")
    wdt = wdt.merge(
        field_elo[["season", "round", "event_name", "driver", "field_elo_pre", "field_elo_n_pre"]],
        on=["season", "round", "event_name", "driver"], how="left"
    )
    wdt = wdt.merge(
        cluster_elo[["season", "round", "event_name", "driver", "cluster_elo_pre", "cluster_elo_n_pre"]],
        on=["season", "round", "event_name", "driver"], how="left"
    )
    events = (wdt[["season", "round", "event_name"]]
              .drop_duplicates()
              .sort_values(["season", "round"])
              .reset_index(drop=True))
    events["event_idx"] = np.arange(1, len(events) + 1)
    wdt = wdt.merge(events, on=["season", "round", "event_name"], how="left")
    return wdt


# The circuit-character columns that a demand PROFILE supplies.  These are the
# ones `track_profile_known` governs: if the circuit has no profile, they must
# stay NaN rather than borrow a same-named event's numbers or take a median.
# `event_sector*_demand` and `is_wet_event` / `is_dry_event` are deliberately NOT
# here -- they are measured per running, not part of the hand-written profile.
TRACK_PROFILE_COLS = [
    "straight_demand", "slow_demand", "high_speed_demand",
    "traction_demand", "deg_severity",
    "is_high_speed_track", "is_traction_track", "is_high_deg_track",
]


def build_next_event_rows(
    wdt: pd.DataFrame, next_event_name: str, next_season: int
) -> pd.DataFrame:
    """Synthesize the next event by taking each driver's feature vector as-of
    their last completed race. Teams & teammate pairings come from the most
    recent event per driver."""
    most_recent = wdt.sort_values(["driver", "event_idx"]).groupby("driver").tail(1).copy()
    # Keep only drivers who raced in the most recent event (= currently active)
    latest_event = most_recent["event_idx"].max()
    active = most_recent[most_recent["event_idx"] == latest_event].copy()

    # Assign event_idx of the "next event" = latest + 1 so features stay valid
    active["predicted_event_name"] = next_event_name
    active["next_event_idx"] = latest_event + 1
    # For the grid model's FEATURES to generalise to the target circuit, borrow
    # track-shape features from historical runnings of *that circuit*.
    #
    # This used to match on a substring of the event name
    # (`next_event_name.replace("Grand Prix","")` -> "Spanish", then
    # `str.contains`), which is season-blind and is the original circuit-identity
    # bug sitting at the serving path: for the 2026 Madrid round it matched all
    # eight Catalunya editions 2018-2025 and handed Madrid Catalunya's aero and
    # degradation profile on a race card someone acts on.  Resolve the circuit
    # properly instead.
    target_key = resolve_track_key(next_season, next_event_name)
    hist_keys = [resolve_track_key(s, n) for s, n in zip(wdt["season"], wdt["event_name"])]
    hist = wdt[np.asarray(hist_keys) == target_key]

    profiled = track_demands(next_season, next_event_name) is not None
    active["track_key"] = target_key
    active["track_profile_known"] = int(profiled)

    track_feats = [c for c in FEATURES if c.startswith(("straight_", "slow_", "high_",
                                                        "traction_", "is_high_",
                                                        "is_traction_", "is_wet_",
                                                        "is_dry_", "deg_", "event_sector"))]
    borrowed, medianed, abstained = [], [], []
    for col in track_feats:
        if col not in wdt.columns:
            continue
        # An unprofiled circuit abstains on circuit character.  Leave it NaN:
        # HistGradientBoostingRegressor takes NaN natively, so this costs no
        # crash and no dropped driver, and a missing value is the honest input.
        # Median-filling here would be fabricating circuit character, which is
        # the thing the abstention exists to prevent.
        if not profiled and col in TRACK_PROFILE_COLS:
            active[col] = np.nan
            abstained.append(col)
        elif len(hist) and hist[col].notna().any():
            active[col] = hist[col].dropna().median()
            borrowed.append(col)
        else:
            active[col] = wdt[col].median()
            medianed.append(col)

    print(f"  circuit: {target_key}"
          f"{'' if profiled else '  [NO DEMAND PROFILE — abstaining on circuit character]'}")
    print(f"  prior runnings of this circuit in the data: {hist['event_idx'].nunique() if len(hist) else 0}")
    if borrowed:
        print(f"  track features borrowed from this circuit's history: {len(borrowed)}")
    if medianed:
        print(f"  track features filled with a DATASET MEDIAN (no history for this "
              f"circuit): {', '.join(medianed)}")
    if abstained:
        print(f"  track features left MISSING (unprofiled circuit, not imputed): "
              f"{', '.join(abstained)}")
    return active


def infer_next_event(wdt: pd.DataFrame) -> tuple[int, int, str]:
    """Derive (season, round, event_name) for the next unrun event from the
    most recent completed event in the data plus the FastF1 schedule. Never a
    hardcoded literal, so this cannot go stale as new rounds are ingested."""
    import fastf1
    latest = wdt.sort_values("event_idx").iloc[-1]
    season, rnd = int(latest["season"]), int(latest["round"])
    schedule = fastf1.get_event_schedule(season, include_testing=False)
    nxt = schedule[schedule["RoundNumber"] == rnd + 1]
    if nxt.empty:
        # Current season is exhausted; the next event is next season's opener.
        season += 1
        schedule = fastf1.get_event_schedule(season, include_testing=False)
        nxt = schedule[schedule["RoundNumber"] == 1]
        rnd = 1
    else:
        rnd += 1
    if nxt.empty:
        raise SystemExit(
            f"Could not find the next event after {latest['season']} R{latest['round']} "
            "in the FastF1 schedule. Pass --season/--round/--event-name explicitly."
        )
    return season, rnd, str(nxt.iloc[0]["EventName"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=None,
                        help="override; default auto-detects the next unrun event")
    parser.add_argument("--round", type=int, default=None,
                        help="override; default auto-detects the next unrun event")
    parser.add_argument("--event-name", type=str, default=None,
                        help="override; default auto-detects the next unrun event")
    args = parser.parse_args()

    print(f"Loading dataset...")
    wdt = load_data()
    print(f"  events in data: {wdt['event_idx'].nunique()}, drivers: {wdt['driver'].nunique()}")
    print(f"  most recent event: season {wdt.sort_values('event_idx').iloc[-1]['season']}, "
          f"round {wdt.sort_values('event_idx').iloc[-1]['round']}, "
          f"{wdt.sort_values('event_idx').iloc[-1]['event_name']}")

    if args.season is None or args.round is None or args.event_name is None:
        inf_season, inf_round, inf_name = infer_next_event(wdt)
        args.season = inf_season if args.season is None else args.season
        args.round = inf_round if args.round is None else args.round
        args.event_name = inf_name if args.event_name is None else args.event_name

    # Training set: all events with known finish_position
    df = wdt[wdt["finish_position"].notna()].copy()
    df["finish_position"] = df["finish_position"].astype(float)
    feats = [f for f in FEATURES if f in df.columns]
    train = df.dropna(subset=feats + ["finish_position"]).copy()
    print(f"  training rows (historical): {len(train)}")

    # Fit grid model on ALL history
    mdl = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=200,
        l2_regularization=1.0, random_state=0,
    )
    mdl.fit(train[feats].values, train["finish_position"].values)

    # Construct next-event rows
    print(f"\nPredicting: {args.event_name} ({args.season} R{args.round})")
    nxt = build_next_event_rows(wdt, args.event_name, args.season)
    # In a cold-start regime (2026's new-formula reset: rookies, new teams)
    # some features are NaN for nearly every active driver, so the old
    # dropna(how="any") collapsed the whole lineup to zero rows. The model was
    # trained on complete-case rows, so impute missing prediction features with
    # the training-set median (a neutral fill for the tree model) rather than
    # dropping drivers — we want the full grid predicted.
    #
    # EXEMPTION: the circuit-profile columns are excluded from this fill when the
    # circuit has no profile. They are NaN deliberately, not incidentally, and a
    # blanket median fill would silently undo the abstention -- the model would
    # be handed a confident "average circuit" and the race card would look
    # identical to one built on a real profile. HistGradientBoostingRegressor
    # accepts NaN natively, so leaving them missing costs neither a crash nor a
    # dropped driver.
    abstaining = (
        [] if int(nxt["track_profile_known"].iloc[0]) == 1
        else [f for f in feats if f in TRACK_PROFILE_COLS]
    )
    train_medians = train[feats].median()
    for f in feats:
        if f in abstaining:
            continue
        if f in nxt.columns:
            nxt[f] = nxt[f].fillna(train_medians[f])
        else:
            nxt[f] = train_medians[f]
    print(f"  drivers in prediction lineup: {len(nxt)}")
    if abstaining:
        print("\n" + "!" * 72)
        print("TRACK PROFILE UNKNOWN — this circuit has no established demand profile.")
        print(f"Circuit: {nxt['track_key'].iloc[0]}")
        print("These features are MISSING and were NOT imputed:")
        print(f"  {', '.join(abstaining)}")
        print("The model is abstaining on circuit character rather than inferring it.")
        print("Treat the track-sensitive part of these predictions as uninformed.")
        print("!" * 72)

    X = nxt[feats].values
    pred_pos = mdl.predict(X)
    nxt["pred_position_score"] = pred_pos

    # Win probability from Plackett-Luce-like softmax over -pred_pos.
    # Temperature is fit empirically by script 68 (outright_calibration.py)
    # against 152 historical events: T*=1.70 minimises mean winner log-loss
    # and gives ECE 0.0094 on winner probability bins.
    # Prior heuristic was T = std(pred_pos) ~= 3.46, which under-confident
    # the model by roughly 2x.
    CALIBRATED_T = 1.70
    cal_path = PROCESSED_DIR / "outright_calibration_params.csv"
    if cal_path.exists():
        try:
            cal = pd.read_csv(cal_path)
            T_row = cal[cal["parameter"] == "optimal_T"]
            if not T_row.empty:
                CALIBRATED_T = float(T_row.iloc[0]["value"])
        except Exception:
            pass
    logits = -pred_pos / CALIBRATED_T
    logits = logits - logits.max()
    win_probs = np.exp(logits)
    win_probs = win_probs / win_probs.sum()
    nxt["win_prob"] = win_probs
    nxt["fair_odds"] = (1.0 / nxt["win_prob"].clip(1e-4)).round(2)

    # Podium = P(driver is top-3) via Monte-Carlo over N samples from
    # a Plackett-Luce distribution defined by (win_probs), ordered by skill.
    # Approximation: use the Plackett-Luce *marginal* top-k formula.
    #   P(driver d in top-3) ≈ sum over positions 1,2,3 of P(d at position k)
    # We approximate this via a simple Monte-Carlo sample of 5000 orderings.
    rng = np.random.default_rng(0)
    n_mc = 5000
    n = len(win_probs)
    podium_counts = np.zeros(n)
    for _ in range(n_mc):
        # Plackett-Luce sampling: draw without replacement, weighted by win_probs
        remaining = np.arange(n)
        w = win_probs.copy()
        for pos in range(3):
            p = w[remaining] / w[remaining].sum()
            pick_local = rng.choice(len(remaining), p=p)
            pick = remaining[pick_local]
            podium_counts[pick] += 1
            remaining = np.delete(remaining, pick_local)
    raw_podium = podium_counts / n_mc

    # Apply isotonic podium calibrator if available (script 68 fits this).
    # Without calibration, PL-sampled top-3 prob over-weights front-runners
    # (model says 90%, empirical 70%) — fixed by isotonic regression on
    # historical (raw_p, is_top3) pairs.
    cal_path = PROCESSED_DIR / "podium_calibrator.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
        cal_x = cal["raw_p"].values
        cal_y = cal["calibrated_p"].values
        nxt["podium_prob"] = np.interp(raw_podium, cal_x, cal_y).round(4)
    else:
        nxt["podium_prob"] = raw_podium.round(4)

    # Now compute rank (lowest pred_position_score = rank 1)
    nxt["pred_rank"] = nxt["pred_position_score"].rank(method="min").astype(int)
    nxt = nxt.sort_values("pred_rank").reset_index(drop=True)

    # Conformal prediction intervals.
    # Prefer Mondrian (per-bin) residuals from script 57 because the front-
    # runner interval is much tighter under bin conditioning. Fall back to
    # marginal residuals from script 56 if the bin file is absent.
    n_field = len(nxt)
    cqr_path = PROCESSED_DIR / "cqr_grid_residuals_by_bin.csv"
    marg_path = PROCESSED_DIR / "conformal_grid_residuals.csv"

    def _bin_for(pr: float) -> str:
        if pr <= 3: return "front"
        if pr <= 7: return "mid_top"
        if pr <= 12: return "mid_back"
        return "back"

    def _conformal_q(scores: np.ndarray, alpha: float) -> float:
        nn = len(scores)
        if nn == 0:
            return float("inf")
        level = float(np.clip(np.ceil((nn + 1) * (1 - alpha)) / nn, 0.0, 1.0))
        return float(np.quantile(scores, level))

    if cqr_path.exists():
        bin_resid = pd.read_csv(cqr_path)
        bins_present = set(bin_resid["bin"].unique())
        nxt["_bin"] = nxt["pred_rank"].apply(_bin_for)
        for alpha in (0.10, 0.20):
            lvl = int((1 - alpha) * 100)
            qs = {b: _conformal_q(
                    bin_resid[bin_resid["bin"] == b]["abs_rank_error"].values, alpha)
                  for b in bins_present}
            q_per_row = nxt["_bin"].map(qs).fillna(np.inf).values
            nxt[f"lo_{lvl}"] = np.maximum(1, np.floor(nxt["pred_rank"] - q_per_row)).astype(int)
            nxt[f"hi_{lvl}"] = np.minimum(n_field, np.ceil(nxt["pred_rank"] + q_per_row)).astype(int)
        nxt = nxt.drop(columns=["_bin"])
    elif marg_path.exists():
        scores = pd.read_csv(marg_path)["abs_rank_error"].values
        for alpha in (0.10, 0.20):
            q = _conformal_q(scores, alpha)
            lvl = int((1 - alpha) * 100)
            nxt[f"lo_{lvl}"] = (nxt["pred_rank"] - q).clip(1, n_field).astype(int)
            nxt[f"hi_{lvl}"] = (nxt["pred_rank"] + q).clip(1, n_field).astype(int)

    # Present table
    show_cols = ["pred_rank", "driver", "team", "pred_position_score", "win_prob", "fair_odds", "podium_prob"]
    if "lo_80" in nxt.columns:
        # Compact representation: pred_rank with [lo_80–hi_80] interval
        nxt["interval_80"] = nxt.apply(lambda r: f"[{int(r['lo_80'])}-{int(r['hi_80'])}]", axis=1)
        show_cols = ["pred_rank", "interval_80", "driver", "team",
                     "pred_position_score", "win_prob", "fair_odds", "podium_prob"]
    print("\n" + "=" * 86)
    print(f" {args.event_name} {args.season} R{args.round} — predicted grid"
          + (f" (with 80% conformal interval)" if "lo_80" in nxt.columns else ""))
    print("=" * 86)
    print(nxt[show_cols].to_string(index=False,
                                    formatters={"pred_position_score": "{:.3f}".format,
                                                "win_prob": "{:.4f}".format,
                                                "fair_odds": "{:.2f}".format,
                                                "podium_prob": "{:.3f}".format}))

    # Teammate H2H fair odds (derived from win_probs)
    print("\n=== Teammate H2H (fair odds, derived from win_prob ratio) ===")
    for team, g in nxt.groupby("team"):
        if len(g) != 2:
            continue
        g = g.sort_values("driver").reset_index(drop=True)
        a, b = g.iloc[0], g.iloc[1]
        # Bradley-Terry-ish: P(a beats b) = p_a / (p_a + p_b)
        p_a_beats_b = a["win_prob"] / (a["win_prob"] + b["win_prob"])
        print(f"  {team:25s}  P({a['driver']}>{b['driver']})={p_a_beats_b:.3f}  "
              f"  fair {a['driver']}: {1/p_a_beats_b:.2f}   fair {b['driver']}: {1/(1-p_a_beats_b):.2f}")

    save_cols = ["pred_rank", "driver", "team", "pred_position_score",
                 "win_prob", "fair_odds", "podium_prob"]
    if "lo_80" in nxt.columns:
        save_cols += ["lo_80", "hi_80", "lo_90", "hi_90"]
    out = nxt[save_cols].copy()
    # Stamp the *target* event metadata (rather than the most-recent-event
    # metadata that was inherited via build_next_event_rows).
    out["season"] = args.season
    out["round"] = args.round
    out["event_name"] = args.event_name
    out.to_csv(PROCESSED_DIR / "next_race_predictions.csv", index=False)
    print(f"\nSaved: {PROCESSED_DIR / 'next_race_predictions.csv'}")


if __name__ == "__main__":
    main()
