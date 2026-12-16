"""
Script 33 — Orthogonal-signals pairwise model.

Adds four new feature families that prior models (scripts 07-31) do not consume:
  - racecraft       : grid->finish positions_gained, DNF rate (race-craft form)
  - form_volatility : rolling stdev + acceleration of teammate gap
  - style_asymmetry : per-driver quali-vs-race signature
  - cluster_momentum: rolling teammate gap restricted to current track cluster

Each per-driver scalar enters the pairwise model as a (a - b) difference, which
is antisymmetric under driver swap.  fit_intercept=False keeps p(a>b)+p(b>a)=1.

Saves:
  data/processed/orthogonal_{task}_{variant}_preds.csv
  data/processed/orthogonal_{task}_best_preds.csv
  data/processed/orthogonal_{task}_ablation.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DIR
from src.selection import select_best
from src.ratings.elo import add_event_index
from src.evaluation.metrics import EPS
from src.features.add_per_axis_skill import add_pre_event_demand
from src.pairwise_guards import (PRACTICE_FEATURES, exclude_practice_variants,
                                 nan_float, nan_str, report_nan_drops)

MIN_TRAIN_ROWS = 80


def safe_diff(a, b, default=0.0):
    av = float(a) if pd.notna(a) else default
    bv = float(b) if pd.notna(b) else default
    return av - bv


def safe_str(x):
    return -float(x) if pd.notna(x) else 0.0


def safe_wr(x):
    return float(x) if pd.notna(x) else 0.5


def build_pairwise(wdt: pd.DataFrame, task: str) -> pd.DataFrame:
    target_col = "quali_h2h_win" if task == "quali" else "racepace_h2h_win"
    delta_col  = "quali_delta_sec" if task == "quali" else "race_pace_delta_sec"
    recent_col = "rolling_quali_delta_mean" if task == "quali" else "rolling_race_pace_delta_mean"
    rwr_col    = "rolling_quali_h2h_winrate" if task == "quali" else "rolling_racepace_h2h_winrate"
    pstr_col   = "quali_prior_strength" if task == "quali" else "race_prior_strength"
    pwr_col    = "quali_prior_winrate"  if task == "quali" else "race_prior_winrate"

    vol_col    = "quali_delta_volatility" if task == "quali" else "race_pace_delta_volatility"
    mom_col    = "quali_delta_momentum"   if task == "quali" else "race_pace_delta_momentum"
    cmean_col  = "cluster_quali_delta_mean" if task == "quali" else "cluster_race_pace_delta_mean"

    wdt = add_event_index(wdt)
    # strictly pre-event demand (prior editions of the circuit only); the raw
    # event_sector*_demand is measured from the event's own laps = look-ahead
    wdt = add_pre_event_demand(wdt)
    rows = []

    for (season, rnd, event_name, team), grp in wdt.groupby(
        ["season", "round", "event_name", "team"], sort=True
    ):
        if len(grp) != 2:
            continue
        grp = grp.sort_values("driver").reset_index(drop=True)
        a, b = grp.iloc[0], grp.iloc[1]

        for left, right in [(a, b), (b, a)]:
            valid = pd.notna(left.get(delta_col)) and pd.notna(right.get(delta_col))
            rows.append({
                "season": season, "round": rnd, "event_name": event_name,
                "team": team, "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"], "driver_b": right["driver"],
                "target": float(left[target_col]) if valid else np.nan,

                # baseline antisymmetric features
                "f_recent_str": safe_str(left.get(recent_col)) - safe_str(right.get(recent_col)),
                "f_recent_wr":  safe_wr(left.get(rwr_col))     - safe_wr(right.get(rwr_col)),
                "f_prior_str":  safe_str(left.get(pstr_col))   - safe_str(right.get(pstr_col)),
                "f_prior_wr":   safe_wr(left.get(pwr_col))     - safe_wr(right.get(pwr_col)),

                # racecraft (race-craft signal — informative for both quali and race
                # because rolling positions_gained is a form proxy)
                "f_pos_gained": safe_diff(left.get("rolling_positions_gained_mean"),
                                          right.get("rolling_positions_gained_mean")),
                "f_dnf_rate":   safe_diff(left.get("rolling_dnf_rate"),
                                          right.get("rolling_dnf_rate")),

                # form volatility & momentum
                "f_volatility": safe_diff(left.get(vol_col), right.get(vol_col)),
                "f_momentum":   safe_diff(left.get(mom_col), right.get(mom_col)),

                # style asymmetry — same value enters quali vs race with opposite
                # interpretation but the antisymmetric diff is what the model sees
                "f_style":      safe_diff(left.get("style_asymmetry"),
                                          right.get("style_asymmetry")),

                # cluster-conditioned momentum: form on tracks like THIS one
                "f_cluster":    nan_str(left.get(cmean_col)) - nan_str(right.get(cmean_col)),  # NaN, not 0, when no cluster history

                # per-sector form (rolling teammate-gap means per sector — leakage-free)
                "f_sector1":    safe_str(left.get("rolling_sector1_delta_mean")) - safe_str(right.get("rolling_sector1_delta_mean")),
                "f_sector2":    safe_str(left.get("rolling_sector2_delta_mean")) - safe_str(right.get("rolling_sector2_delta_mean")),
                "f_sector3":    safe_str(left.get("rolling_sector3_delta_mean")) - safe_str(right.get("rolling_sector3_delta_mean")),

                # per-compound form (rolling teammate-gap means per tire compound)
                "f_compound_soft":   safe_str(left.get("rolling_compound_SOFT_delta_mean")) - safe_str(right.get("rolling_compound_SOFT_delta_mean")),
                "f_compound_med":    safe_str(left.get("rolling_compound_MEDIUM_delta_mean")) - safe_str(right.get("rolling_compound_MEDIUM_delta_mean")),
                "f_compound_hard":   safe_str(left.get("rolling_compound_HARD_delta_mean")) - safe_str(right.get("rolling_compound_HARD_delta_mean")),
                # compound style (soft-vs-hard relative advantage)
                "f_compound_asym":   safe_diff(left.get("rolling_compound_asymmetry"),
                                               right.get("rolling_compound_asymmetry")),
                # Plackett-Luce holistic skill diff (script 48)
                "f_pl_skill":        safe_diff(left.get("pl_skill_pre"),
                                               right.get("pl_skill_pre")),
                # Phase 2: per-axis driver skill (rolling, vs field median)
                "f_s1_skill":        safe_diff(left.get("rolling_sector1_skill"),
                                               right.get("rolling_sector1_skill")),
                "f_s2_skill":        safe_diff(left.get("rolling_sector2_skill"),
                                               right.get("rolling_sector2_skill")),
                "f_s3_skill":        safe_diff(left.get("rolling_sector3_skill"),
                                               right.get("rolling_sector3_skill")),
                # Phase 2: skill × event-demand interactions (anti × sym = anti)
                "f_s1_x_demand":     safe_diff(left.get("rolling_sector1_skill"),
                                               right.get("rolling_sector1_skill")) * nan_float(left.get("pre_event_sector1_demand")),
                "f_s2_x_demand":     safe_diff(left.get("rolling_sector2_skill"),
                                               right.get("rolling_sector2_skill")) * nan_float(left.get("pre_event_sector2_demand")),
                "f_s3_x_demand":     safe_diff(left.get("rolling_sector3_skill"),
                                               right.get("rolling_sector3_skill")) * nan_float(left.get("pre_event_sector3_demand")),
                # Phase 4: tire-degradation skill diff
                "f_deg_skill":       safe_diff(left.get("rolling_deg_skill"),
                                               right.get("rolling_deg_skill")),
                # Phase 3: racecraft (defense + attack) skill diffs
                "f_defense":         safe_diff(left.get("rolling_defense_quality"),
                                               right.get("rolling_defense_quality")),
                "f_attack":          safe_diff(left.get("rolling_attack_quality"),
                                               right.get("rolling_attack_quality")),
                "f_racecraft_net":   safe_diff(left.get("rolling_racecraft_net"),
                                               right.get("rolling_racecraft_net")),
                # Phase 5: weather-conditional skill switch
                # uses race_wet/dry_prior_winrate gated by event weather flags
                "f_weather_prior":
                    (safe_wr(left.get("race_wet_prior_winrate"))   - safe_wr(right.get("race_wet_prior_winrate")))   * float(left.get("is_wet_event") or 0.0)
                  + (safe_wr(left.get("race_dry_prior_winrate"))   - safe_wr(right.get("race_dry_prior_winrate")))   * float(left.get("is_dry_event") or 0.0),
                "f_weather_strength":
                    (safe_str(left.get("race_wet_prior_strength")) - safe_str(right.get("race_wet_prior_strength"))) * float(left.get("is_wet_event") or 0.0)
                  + (safe_str(left.get("race_dry_prior_strength")) - safe_str(right.get("race_dry_prior_strength"))) * float(left.get("is_dry_event") or 0.0),
                # Practice-session pace deltas (leakage-free signal from FP2/FP3)
                "f_fp2_long":        safe_str(left.get("fp2_long_delta_sec"))   - safe_str(right.get("fp2_long_delta_sec")),
                "f_fp3_short":       safe_str(left.get("fp3_short_delta_sec"))  - safe_str(right.get("fp3_short_delta_sec")),
                "f_fp2_long_form":   safe_str(left.get("rolling_fp2_long_delta"))  - safe_str(right.get("rolling_fp2_long_delta")),
                "f_fp3_short_form":  safe_str(left.get("rolling_fp3_short_delta")) - safe_str(right.get("rolling_fp3_short_delta")),
            })

    pair_df = pd.DataFrame(rows)
    return pair_df


BASE = ["f_recent_str", "f_recent_wr", "f_prior_str", "f_prior_wr"]

FULL_EXTRA = ["f_pos_gained", "f_dnf_rate", "f_volatility", "f_momentum",
              "f_style", "f_cluster"]
SECTORS = ["f_sector1", "f_sector2", "f_sector3"]
COMPOUNDS = ["f_compound_soft", "f_compound_med", "f_compound_hard", "f_compound_asym"]
PL = ["f_pl_skill"]
AXIS = ["f_s1_skill", "f_s2_skill", "f_s3_skill"]
AXIS_X = ["f_s1_x_demand", "f_s2_x_demand", "f_s3_x_demand"]
DEG = ["f_deg_skill"]
RACECRAFT = ["f_defense", "f_attack", "f_racecraft_net"]
WEATHER = ["f_weather_prior", "f_weather_strength"]
PRACTICE = ["f_fp2_long", "f_fp3_short", "f_fp2_long_form", "f_fp3_short_form"]
PRACTICE_FORM_ONLY = ["f_fp2_long_form", "f_fp3_short_form"]

MODEL_VARIANTS = {
    # singletons
    "baseline":             (BASE, "l2", 0.5),
    "plus_racecraft":       (BASE + ["f_pos_gained", "f_dnf_rate"], "l2", 0.5),
    "plus_volatility":      (BASE + ["f_volatility", "f_momentum"], "l2", 0.5),
    "plus_style":           (BASE + ["f_style"], "l2", 0.5),
    "plus_cluster":         (BASE + ["f_cluster"], "l2", 0.5),
    # combos of the helpers
    "style_plus_racecraft": (BASE + ["f_style", "f_pos_gained", "f_dnf_rate"], "l2", 0.5),
    "style_plus_cluster":   (BASE + ["f_style", "f_cluster"], "l2", 0.5),
    "style_plus_pos":       (BASE + ["f_style", "f_pos_gained"], "l2", 0.5),
    # full sets with regularization sweeps
    "orthogonal_full_l2":     (BASE + FULL_EXTRA, "l2", 0.5),
    "orthogonal_full_l2_strong": (BASE + FULL_EXTRA, "l2", 0.1),
    "orthogonal_full_l1":     (BASE + FULL_EXTRA, "l1", 0.5),
    "orthogonal_full_l1_strong": (BASE + FULL_EXTRA, "l1", 0.1),
    # sector additions
    "plus_sectors":          (BASE + SECTORS, "l2", 0.5),
    "ortho_plus_sectors":    (BASE + FULL_EXTRA + SECTORS, "l2", 0.5),
    "ortho_sectors_l1_strong": (BASE + FULL_EXTRA + SECTORS, "l1", 0.1),
    # compound additions
    "plus_compounds":         (BASE + COMPOUNDS, "l2", 0.5),
    "ortho_plus_compounds":   (BASE + FULL_EXTRA + COMPOUNDS, "l2", 0.5),
    "ortho_compounds_l1_strong": (BASE + FULL_EXTRA + COMPOUNDS, "l1", 0.1),
    "ortho_all_l1_strong":    (BASE + FULL_EXTRA + SECTORS + COMPOUNDS, "l1", 0.1),
    # PL skill additions
    "plus_pl":                (BASE + PL, "l2", 0.5),
    "ortho_plus_pl":          (BASE + FULL_EXTRA + PL, "l2", 0.5),
    "ortho_plus_pl_l1_strong":(BASE + FULL_EXTRA + PL, "l1", 0.1),
    # Phase 2: per-axis driver skill × track demand
    "plus_axis":              (BASE + AXIS, "l2", 0.5),
    "plus_axis_x":            (BASE + AXIS_X, "l2", 0.5),
    "plus_axis_full":         (BASE + AXIS + AXIS_X, "l2", 0.5),
    "ortho_plus_axis":        (BASE + FULL_EXTRA + PL + AXIS_X, "l2", 0.5),
    "ortho_plus_axis_l1_strong": (BASE + FULL_EXTRA + PL + AXIS + AXIS_X, "l1", 0.1),
    # Phase 4: tire-degradation skill
    "plus_deg":               (BASE + DEG, "l2", 0.5),
    "ortho_plus_deg":         (BASE + FULL_EXTRA + PL + DEG, "l2", 0.5),
    "ortho_plus_axis_deg_l1_strong": (BASE + FULL_EXTRA + PL + AXIS + AXIS_X + DEG, "l1", 0.1),
    # Phase 3: racecraft (defense + attack) skill
    "plus_racecraft_skill":   (BASE + RACECRAFT, "l2", 0.5),
    "ortho_plus_racecraft_skill": (BASE + FULL_EXTRA + PL + AXIS + AXIS_X + RACECRAFT, "l2", 0.5),
    "ortho_kitchen_sink_l1_strong":   (BASE + FULL_EXTRA + PL + AXIS + AXIS_X + DEG + RACECRAFT, "l1", 0.1),
    # Phase 5: weather-conditional priors (gated by is_wet/is_dry)
    "plus_weather":           (BASE + WEATHER, "l2", 0.5),
    "ortho_plus_weather":     (BASE + FULL_EXTRA + PL + AXIS + AXIS_X + WEATHER, "l2", 0.5),
    "ortho_plus_axis_weather_l1_strong": (BASE + FULL_EXTRA + PL + AXIS + AXIS_X + WEATHER, "l1", 0.1),
    # Practice-session pace
    "plus_practice":          (BASE + PRACTICE, "l2", 0.5),
    "plus_practice_form":     (BASE + PRACTICE_FORM_ONLY, "l2", 0.5),
    "ortho_plus_practice":    (BASE + FULL_EXTRA + PL + AXIS + AXIS_X + PRACTICE, "l2", 0.5),
    "ortho_plus_practice_l1_strong": (BASE + FULL_EXTRA + PL + AXIS + AXIS_X + PRACTICE, "l1", 0.1),
    "ortho_practice_form_l1_strong": (BASE + FULL_EXTRA + PL + AXIS + AXIS_X + PRACTICE_FORM_ONLY, "l1", 0.1),
}


def make_model(penalty: str, C: float):
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C, fit_intercept=False, max_iter=2000,
            penalty=penalty, solver=solver, random_state=0,
        )),
    ])


def walk_forward(pair_df: pd.DataFrame, features: list[str], penalty: str, C: float):
    event_ids = sorted(pair_df["event_idx"].dropna().unique())
    preds = []
    for eid in event_ids:
        train = pair_df[pair_df["event_idx"] < eid].dropna(subset=features + ["target"])
        test  = pair_df[pair_df["event_idx"] == eid].dropna(subset=features + ["target"])
        if len(train) < MIN_TRAIN_ROWS or len(test) == 0 or train["target"].nunique() < 2:
            continue
        mdl = make_model(penalty, C)
        mdl.fit(train[features], train["target"].astype(int))
        p = np.clip(mdl.predict_proba(test[features])[:, 1], EPS, 1 - EPS)
        out = test[["season", "round", "event_name", "team", "driver_a", "driver_b",
                    "target"]].copy()
        out["pred_prob"] = p
        out["pred_label"] = (p >= 0.5).astype(int)
        preds.append(out)

    if not preds:
        return None, None
    pred_df = pd.concat(preds, ignore_index=True)
    y = pred_df["target"].astype(int).values
    p = pred_df["pred_prob"].values
    return pred_df, {
        "rows": len(pred_df),
        "log_loss": round(log_loss(y, p), 5),
        "accuracy": round(accuracy_score(y, pred_df["pred_label"]), 4),
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    wdt = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    # PL skill is now merged in by add_pl_features() in script 03

    # Practice features were never reviewed by the user: keep the variant code,
    # do not fit it, never offer it to select_best.
    active_variants, _excluded = exclude_practice_variants(MODEL_VARIANTS)
    print("practice variants excluded pending user review")

    for task in ["quali", "race"]:
        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        pair_df = build_pairwise(wdt, task)
        print(f"  pair rows: {len(pair_df)}  (with target: {pair_df['target'].notna().sum()})")

        report_nan_drops(pair_df, ["f_cluster"], f"stage33 {task} cluster-history")
        report_nan_drops(pair_df, ["f_s1_x_demand", "f_s2_x_demand", "f_s3_x_demand"],
                         f"stage33 {task} pre-event demand")
        results = []
        cands, cmplx = {}, {}

        for name, (feats, penalty, C) in active_variants.items():
            pred_df, metrics = walk_forward(pair_df, feats, penalty, C)
            if pred_df is None:
                print(f"  {name:30s}  SKIP (insufficient data)")
                results.append({"task": task, "model": name, "n_features": len(feats),
                                "penalty": penalty, "C": C,
                                "rows": 0, "log_loss": None, "accuracy": None})
                continue

            print(f"  {name:30s}  log_loss={metrics['log_loss']:.5f}  acc={metrics['accuracy']:.4f}  n={metrics['rows']}")
            results.append({"task": task, "model": name, "n_features": len(feats),
                            "penalty": penalty, "C": C, **metrics})

            pred_df.to_csv(PROCESSED_DIR / f"orthogonal_{task}_{name}_preds.csv", index=False)

            cands[name] = pred_df
            cmplx[name] = len(feats)

        best_model, sel_scores = select_best(cands, cmplx, label=task)
        if best_model is not None:
            cands[best_model].to_csv(PROCESSED_DIR / f"orthogonal_{task}_best_preds.csv", index=False)
            print(f"\n  Best: {best_model}  (selection log_loss={sel_scores[best_model]:.5f})")

        abl_df = pd.DataFrame(results)
        abl_df.to_csv(PROCESSED_DIR / f"orthogonal_{task}_ablation.csv", index=False)


if __name__ == "__main__":
    main()
