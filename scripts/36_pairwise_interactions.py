"""
Script 36 — Pairwise model with explicit interaction features.

Hypothesis: small-sample regime favors *engineered* non-linearity over GBM
discovery.  We add hand-picked interaction terms on top of the orthogonal
features and let L1/L2 logistic select.

All interactions are products of two antisymmetric features.  Product of two
antisymmetric features is symmetric (changes sign twice = no change), so to
keep the pair-diff antisymmetric we multiply each interaction by sign(f) of
one anchor feature, OR — simpler and more correct — use only odd powers of
single features and antisymmetric products.

The simplest fully antisymmetric non-linear feature is f**3 (and higher odd
powers): cube of an antisymmetric feature is antisymmetric.  And the product
f_i * f_j * sign(f_k) is also antisymmetric where f_k is antisymmetric.

For simplicity we use:
  - cubic terms: f_recent_str**3, f_prior_str**3, f_momentum**3
  - "sign-anchored" interactions: f_recent_str * |f_prior_str| (and similar)
    | f_x | is symmetric, so f_recent_str * |f_prior_str| keeps the
    antisymmetry of f_recent_str.

Saves:
  data/processed/interaction_{task}_{variant}_preds.csv
  data/processed/interaction_{task}_best_preds.csv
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
from src.pairwise_guards import nan_str, report_nan_drops

MIN_TRAIN_ROWS = 80


def safe_str(x):  return -float(x) if pd.notna(x) else 0.0
def safe_wr(x):   return float(x)  if pd.notna(x) else 0.5
def safe_diff(a, b, default=0.0):
    av = float(a) if pd.notna(a) else default
    bv = float(b) if pd.notna(b) else default
    return av - bv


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
            row = {
                "season": season, "round": rnd, "event_name": event_name,
                "team": team, "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"], "driver_b": right["driver"],
                "target": float(left[target_col]) if valid else np.nan,

                "f_recent_str": safe_str(left.get(recent_col)) - safe_str(right.get(recent_col)),
                "f_recent_wr":  safe_wr(left.get(rwr_col))     - safe_wr(right.get(rwr_col)),
                "f_prior_str":  safe_str(left.get(pstr_col))   - safe_str(right.get(pstr_col)),
                "f_prior_wr":   safe_wr(left.get(pwr_col))     - safe_wr(right.get(pwr_col)),
                "f_pos_gained": safe_diff(left.get("rolling_positions_gained_mean"),
                                          right.get("rolling_positions_gained_mean")),
                "f_dnf_rate":   safe_diff(left.get("rolling_dnf_rate"),
                                          right.get("rolling_dnf_rate")),
                "f_volatility": safe_diff(left.get(vol_col), right.get(vol_col)),
                "f_momentum":   safe_diff(left.get(mom_col), right.get(mom_col)),
                "f_style":      safe_diff(left.get("style_asymmetry"),
                                          right.get("style_asymmetry")),
                "f_cluster":    nan_str(left.get(cmean_col)) - nan_str(right.get(cmean_col)),  # NaN, not 0
            }
            rows.append(row)

    pair_df = pd.DataFrame(rows)

    # --- engineered antisymmetric non-linear features ---
    # Cubes (odd power of antisymmetric stays antisymmetric)
    pair_df["f_recent_str_cu"] = pair_df["f_recent_str"] ** 3
    pair_df["f_prior_str_cu"]  = pair_df["f_prior_str"] ** 3
    pair_df["f_momentum_cu"]   = pair_df["f_momentum"] ** 3

    # Sign-anchored interactions: anti * |sym|  -> antisymmetric (because |.| is even)
    # We approximate the symmetric part of pair (a,b) as the *magnitude* of one side,
    # but since features are already (a-b), the *abs* of the diff is symmetric.
    pair_df["f_recent_x_priorabs"] = pair_df["f_recent_str"] * pair_df["f_prior_str"].abs()
    pair_df["f_momentum_x_priorabs"] = pair_df["f_momentum"] * pair_df["f_prior_str"].abs()
    pair_df["f_priorstr_x_volabs"]   = pair_df["f_prior_str"] * pair_df["f_volatility"].abs()
    pair_df["f_recent_x_clusterabs"] = pair_df["f_recent_str"] * pair_df["f_cluster"].abs()

    return pair_df


BASE = ["f_recent_str", "f_recent_wr", "f_prior_str", "f_prior_wr"]
ORTHO = ["f_pos_gained", "f_dnf_rate", "f_volatility", "f_momentum", "f_style", "f_cluster"]
CUBE = ["f_recent_str_cu", "f_prior_str_cu", "f_momentum_cu"]
INTER = ["f_recent_x_priorabs", "f_momentum_x_priorabs",
         "f_priorstr_x_volabs", "f_recent_x_clusterabs"]


VARIANTS = {
    "lin_base":              (BASE,                          "l2", 0.5),
    "lin_base_ortho":        (BASE + ORTHO,                  "l2", 0.5),
    "lin_base_ortho_cube":   (BASE + ORTHO + CUBE,           "l2", 0.5),
    "lin_base_ortho_inter":  (BASE + ORTHO + INTER,          "l2", 0.5),
    "lin_full_l2_strong":    (BASE + ORTHO + CUBE + INTER,   "l2", 0.1),
    "lin_full_l1":           (BASE + ORTHO + CUBE + INTER,   "l1", 0.5),
    "lin_full_l1_strong":    (BASE + ORTHO + CUBE + INTER,   "l1", 0.1),
}


def make_model(penalty: str, C: float):
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, fit_intercept=False, max_iter=2000,
                                   penalty=penalty, solver=solver,
                                   random_state=0)),
    ])


def walk_forward(pair_df, features, penalty, C):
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

    for task in ["quali", "race"]:
        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        pair_df = build_pairwise(wdt, task)
        print(f"  pair rows: {len(pair_df)}  (with target: {pair_df['target'].notna().sum()})")

        report_nan_drops(pair_df, ["f_cluster"], f"stage36 {task} cluster-history")
        results = []
        cands, cmplx = {}, {}

        for name, (feats, pen, C) in VARIANTS.items():
            pred_df, metrics = walk_forward(pair_df, feats, pen, C)
            if pred_df is None:
                print(f"  {name:25s}  SKIP")
                continue
            print(f"  {name:25s}  log_loss={metrics['log_loss']:.5f}  acc={metrics['accuracy']:.4f}  n={metrics['rows']}")
            results.append({"task": task, "model": name, "n_features": len(feats),
                            "penalty": pen, "C": C, **metrics})
            pred_df.to_csv(PROCESSED_DIR / f"interaction_{task}_{name}_preds.csv", index=False)
            cands[name] = pred_df
            cmplx[name] = len(feats)

        best_name, sel_scores = select_best(cands, cmplx, label=task)
        if best_name is not None:
            cands[best_name].to_csv(PROCESSED_DIR / f"interaction_{task}_best_preds.csv", index=False)
            print(f"\n  Best: {best_name}  (selection log_loss={sel_scores[best_name]:.5f})")
        pd.DataFrame(results).to_csv(PROCESSED_DIR / f"interaction_{task}_ablation.csv", index=False)


if __name__ == "__main__":
    main()
