"""
Script 35 — Gradient-boosted pairwise model with post-hoc symmetrisation.

The linear LR backbone in scripts 07-34 cannot model interactions like
"momentum * dominant_prior" or "volatility under cold-start".  This script uses
HistGradientBoostingClassifier on the same antisymmetric features, then enforces
p(a>b)+p(b>a)=1 via post-hoc averaging at predict time.

Symmetrisation:
  Each (team, event) appears as two rows in the pairwise dataset: (a,b) and
  (b,a) with antisymmetric features (the (b,a) feature vector is the negation
  of the (a,b) one).  Tree models do not satisfy f(-x) = 1 - f(x), so we
  symmetrise:
      p_sym(a beats b) = 0.5 * (raw_p_ab + (1 - raw_p_ba))
  By construction p_sym(a>b) + p_sym(b>a) = 1.

Saves:
  data/processed/gbm_{task}_{variant}_preds.csv
  data/processed/gbm_{task}_best_preds.csv
  data/processed/gbm_{task}_ablation.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss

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


def build_pairwise(wdt: pd.DataFrame, task: str, field_elo_df: pd.DataFrame,
                   cluster_elo_df: pd.DataFrame) -> pd.DataFrame:
    target_col = "quali_h2h_win" if task == "quali" else "racepace_h2h_win"
    delta_col  = "quali_delta_sec" if task == "quali" else "race_pace_delta_sec"
    recent_col = "rolling_quali_delta_mean" if task == "quali" else "rolling_race_pace_delta_mean"
    rwr_col    = "rolling_quali_h2h_winrate" if task == "quali" else "rolling_racepace_h2h_winrate"
    pstr_col   = "quali_prior_strength" if task == "quali" else "race_prior_strength"
    pwr_col    = "quali_prior_winrate"  if task == "quali" else "race_prior_winrate"

    vol_col    = "quali_delta_volatility" if task == "quali" else "race_pace_delta_volatility"
    mom_col    = "quali_delta_momentum"   if task == "quali" else "race_pace_delta_momentum"
    cmean_col  = "cluster_quali_delta_mean" if task == "quali" else "cluster_race_pace_delta_mean"

    elo_col = "quali_field_elo_pre" if task == "quali" else "field_elo_pre"
    n_col   = "quali_field_elo_n_pre" if task == "quali" else "field_elo_n_pre"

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
            rows.append({
                "season": season, "round": rnd, "event_name": event_name,
                "team": team, "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"], "driver_b": right["driver"],
                "target": float(left[target_col]) if valid else np.nan,

                # antisymmetric base features
                "f_recent_str": safe_str(left.get(recent_col)) - safe_str(right.get(recent_col)),
                "f_recent_wr":  safe_wr(left.get(rwr_col))     - safe_wr(right.get(rwr_col)),
                "f_prior_str":  safe_str(left.get(pstr_col))   - safe_str(right.get(pstr_col)),
                "f_prior_wr":   safe_wr(left.get(pwr_col))     - safe_wr(right.get(pwr_col)),

                # orthogonal-signal features
                "f_pos_gained": safe_diff(left.get("rolling_positions_gained_mean"),
                                          right.get("rolling_positions_gained_mean")),
                "f_dnf_rate":   safe_diff(left.get("rolling_dnf_rate"),
                                          right.get("rolling_dnf_rate")),
                "f_volatility": safe_diff(left.get(vol_col), right.get(vol_col)),
                "f_momentum":   safe_diff(left.get(mom_col), right.get(mom_col)),
                "f_style":      safe_diff(left.get("style_asymmetry"),
                                          right.get("style_asymmetry")),
                "f_cluster":    nan_str(left.get(cmean_col)) - nan_str(right.get(cmean_col)),  # NaN, not 0
                "f_sector1":    safe_str(left.get("rolling_sector1_delta_mean")) - safe_str(right.get("rolling_sector1_delta_mean")),
                "f_sector2":    safe_str(left.get("rolling_sector2_delta_mean")) - safe_str(right.get("rolling_sector2_delta_mean")),
                "f_sector3":    safe_str(left.get("rolling_sector3_delta_mean")) - safe_str(right.get("rolling_sector3_delta_mean")),
                "f_compound_soft": safe_str(left.get("rolling_compound_SOFT_delta_mean")) - safe_str(right.get("rolling_compound_SOFT_delta_mean")),
                "f_compound_med":  safe_str(left.get("rolling_compound_MEDIUM_delta_mean")) - safe_str(right.get("rolling_compound_MEDIUM_delta_mean")),
                "f_compound_hard": safe_str(left.get("rolling_compound_HARD_delta_mean")) - safe_str(right.get("rolling_compound_HARD_delta_mean")),
                "f_compound_asym": safe_diff(left.get("rolling_compound_asymmetry"),
                                             right.get("rolling_compound_asymmetry")),
            })

    pair_df = pd.DataFrame(rows)

    # merge field Elo deltas (antisymmetric: a - b)
    if field_elo_df is not None:
        merge_keys = ["season", "round", "event_name"]
        fe_a = field_elo_df.rename(columns={"driver": "driver_a", elo_col: "fe_a", n_col: "fe_n_a"})
        fe_b = field_elo_df.rename(columns={"driver": "driver_b", elo_col: "fe_b", n_col: "fe_n_b"})
        pair_df = pair_df.merge(fe_a[merge_keys + ["driver_a", "fe_a", "fe_n_a"]], on=merge_keys + ["driver_a"], how="left")
        pair_df = pair_df.merge(fe_b[merge_keys + ["driver_b", "fe_b", "fe_n_b"]], on=merge_keys + ["driver_b"], how="left")
        pair_df["f_field_elo"] = (pair_df["fe_a"] - pair_df["fe_b"]).fillna(0.0)
    else:
        pair_df["f_field_elo"] = 0.0

    if cluster_elo_df is not None:
        merge_keys = ["season", "round", "event_name"]
        cl_a = cluster_elo_df.rename(columns={"driver": "driver_a", "cluster_elo_pre": "cl_a"})
        cl_b = cluster_elo_df.rename(columns={"driver": "driver_b", "cluster_elo_pre": "cl_b"})
        pair_df = pair_df.merge(cl_a[merge_keys + ["driver_a", "cl_a"]], on=merge_keys + ["driver_a"], how="left")
        pair_df = pair_df.merge(cl_b[merge_keys + ["driver_b", "cl_b"]], on=merge_keys + ["driver_b"], how="left")
        pair_df["f_cluster_elo"] = pair_df["cl_a"] - pair_df["cl_b"]  # NaN (not 0) when no cluster Elo history
    else:
        pair_df["f_cluster_elo"] = np.nan

    return pair_df


BASE = ["f_recent_str", "f_recent_wr", "f_prior_str", "f_prior_wr"]
ORTHO = ["f_pos_gained", "f_dnf_rate", "f_volatility", "f_momentum", "f_style", "f_cluster"]
ELO  = ["f_field_elo", "f_cluster_elo"]
SECTORS = ["f_sector1", "f_sector2", "f_sector3"]
COMPOUNDS = ["f_compound_soft", "f_compound_med", "f_compound_hard", "f_compound_asym"]


VARIANTS = {
    "gbm_base":          (BASE, dict(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0)),
    "gbm_base_ortho":    (BASE + ORTHO, dict(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0)),
    "gbm_full":          (BASE + ORTHO + ELO, dict(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=1.0)),
    "gbm_full_shallow":  (BASE + ORTHO + ELO, dict(max_depth=2, learning_rate=0.04, max_iter=300, l2_regularization=2.0)),
    "gbm_full_deep":     (BASE + ORTHO + ELO, dict(max_depth=4, learning_rate=0.05, max_iter=200, l2_regularization=2.0)),
    "gbm_full_sectors":         (BASE + ORTHO + ELO + SECTORS, dict(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=1.0)),
    "gbm_full_sectors_shallow": (BASE + ORTHO + ELO + SECTORS, dict(max_depth=2, learning_rate=0.04, max_iter=300, l2_regularization=2.0)),
    "gbm_full_compounds":         (BASE + ORTHO + ELO + COMPOUNDS, dict(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=1.0)),
    "gbm_full_compounds_shallow": (BASE + ORTHO + ELO + COMPOUNDS, dict(max_depth=2, learning_rate=0.04, max_iter=300, l2_regularization=2.0)),
    "gbm_kitchen_sink":           (BASE + ORTHO + ELO + SECTORS + COMPOUNDS, dict(max_depth=2, learning_rate=0.04, max_iter=300, l2_regularization=2.0)),
}


def symmetrize(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Average raw_p across the (a,b) and (b,a) rows for each unique team-event pair."""
    pred_df = pred_df.copy()
    keys = ["season", "round", "event_name", "team"]

    pair_id = (pred_df["driver_a"].astype(str) + "|" + pred_df["driver_b"].astype(str)).where(
        pred_df["driver_a"] < pred_df["driver_b"],
        pred_df["driver_b"].astype(str) + "|" + pred_df["driver_a"].astype(str),
    )
    pred_df["_pair_id"] = pair_id

    out_rows = []
    for (s, r, ev, tm, pid), grp in pred_df.groupby(keys + ["_pair_id"]):
        if len(grp) != 2:
            continue
        # row1: driver_a perspective; row2: driver_b perspective
        row_ab = grp[grp["driver_a"] < grp["driver_b"]].iloc[0]
        row_ba = grp[grp["driver_a"] > grp["driver_b"]].iloc[0]

        p_ab = float(row_ab["raw_prob"])  # P(driver_a beats driver_b)
        p_ba = float(row_ba["raw_prob"])  # P(driver_b beats driver_a)
        p_sym = 0.5 * (p_ab + (1.0 - p_ba))

        # write back into the (a,b) row with driver_a < driver_b
        out_rows.append({
            "season": s, "round": r, "event_name": ev, "team": tm,
            "driver_a": row_ab["driver_a"], "driver_b": row_ab["driver_b"],
            "target": row_ab["target"],
            "pred_prob": p_sym,
            "pred_label": int(p_sym >= 0.5),
        })
        # also the mirror (b,a) row to keep dual representation
        out_rows.append({
            "season": s, "round": r, "event_name": ev, "team": tm,
            "driver_a": row_ba["driver_a"], "driver_b": row_ba["driver_b"],
            "target": row_ba["target"],
            "pred_prob": 1.0 - p_sym,
            "pred_label": int((1.0 - p_sym) >= 0.5),
        })
    return pd.DataFrame(out_rows)


def walk_forward(pair_df: pd.DataFrame, features: list[str], gbm_kwargs: dict):
    event_ids = sorted(pair_df["event_idx"].dropna().unique())
    raw_preds = []

    for eid in event_ids:
        train = pair_df[pair_df["event_idx"] < eid].dropna(subset=features + ["target"])
        test  = pair_df[pair_df["event_idx"] == eid].dropna(subset=features + ["target"])
        if len(train) < MIN_TRAIN_ROWS or len(test) == 0 or train["target"].nunique() < 2:
            continue

        mdl = HistGradientBoostingClassifier(random_state=0, **gbm_kwargs)
        mdl.fit(train[features].values, train["target"].astype(int).values)

        p = np.clip(mdl.predict_proba(test[features].values)[:, 1], EPS, 1 - EPS)
        out = test[["season", "round", "event_name", "team", "driver_a", "driver_b",
                    "target"]].copy()
        out["raw_prob"] = p
        raw_preds.append(out)

    if not raw_preds:
        return None, None

    raw_df = pd.concat(raw_preds, ignore_index=True)
    sym_df = symmetrize(raw_df)
    if sym_df.empty:
        return None, None

    y = sym_df["target"].astype(int).values
    p = sym_df["pred_prob"].values
    return sym_df, {
        "rows": len(sym_df),
        "log_loss": round(log_loss(y, p), 5),
        "accuracy": round(accuracy_score(y, sym_df["pred_label"]), 4),
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    wdt = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    cluster_elo = pd.read_csv(PROCESSED_DIR / "cluster_elo_driver.csv")

    for task in ["quali", "race"]:
        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        elo_path = PROCESSED_DIR / ("quali_field_elo_driver.csv" if task == "quali" else "field_elo_driver.csv")
        field_elo = pd.read_csv(elo_path) if elo_path.exists() else None
        pair_df = build_pairwise(wdt, task, field_elo, cluster_elo)
        print(f"  pair rows: {len(pair_df)}  (with target: {pair_df['target'].notna().sum()})")

        report_nan_drops(pair_df, ["f_cluster", "f_cluster_elo"], f"stage35 {task} cluster-history")
        results = []
        cands, cmplx = {}, {}

        for name, (feats, kw) in VARIANTS.items():
            pred_df, metrics = walk_forward(pair_df, feats, kw)
            if pred_df is None:
                print(f"  {name:25s}  SKIP")
                results.append({"task": task, "model": name, "n_features": len(feats),
                                **kw, "rows": 0, "log_loss": None, "accuracy": None})
                continue

            print(f"  {name:25s}  log_loss={metrics['log_loss']:.5f}  acc={metrics['accuracy']:.4f}  n={metrics['rows']}")
            results.append({"task": task, "model": name, "n_features": len(feats),
                            **kw, **metrics})

            pred_df.to_csv(PROCESSED_DIR / f"gbm_{task}_{name}_preds.csv", index=False)

            cands[name] = pred_df
            cmplx[name] = len(feats)

        best_name, sel_scores = select_best(cands, cmplx, label=task)
        if best_name is not None:
            cands[best_name].to_csv(PROCESSED_DIR / f"gbm_{task}_best_preds.csv", index=False)
            print(f"\n  Best: {best_name}  (selection log_loss={sel_scores[best_name]:.5f})")

        pd.DataFrame(results).to_csv(PROCESSED_DIR / f"gbm_{task}_ablation.csv", index=False)


if __name__ == "__main__":
    main()
