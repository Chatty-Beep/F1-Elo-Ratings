"""
Script 53 — Out-of-sample evaluation on the latest seasons (default: 2025+2026).

The pairwise + grid models have been walk-forward trained on all events
up to 2024 R24. Every event in 2025 and 2026 is therefore a genuine
holdout — the training distribution never saw it. This script computes
OOS metrics on the configured holdout seasons for:

  - race_avg / quali_avg pairwise probabilities
  - multistack / orthogonal variants
  - grid finish-position predictions

It also breaks the metrics down per-season so that a regime shift
(e.g. a particularly volatile season) is visible.

Usage:
  python scripts/53_oos_2025_eval.py                  # default 2025 + 2026
  python scripts/53_oos_2025_eval.py --seasons 2025
  python scripts/53_oos_2025_eval.py --seasons 2025 2026

Saves:
  data/processed/oos_2025_summary.csv         (per-model combined OOS)
  data/processed/oos_2025_event_metrics.csv   (per-event grid breakdown)
  data/processed/oos_2025_grid_summary.csv    (grid combined OOS)
  data/processed/oos_per_season_summary.csv   (per-season pairwise+grid)
"""
import argparse
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from scipy.stats import spearmanr

from src.config import PROCESSED_DIR


EPS = 1e-9


def _slice_pairwise(df: pd.DataFrame, seasons: list[int], prob_col: str, target_col: str) -> pd.DataFrame:
    sub = df[df["season"].isin(seasons) & (df["driver_a"] < df["driver_b"])].copy()
    return sub.dropna(subset=[prob_col, target_col])


def eval_pairwise(fname: str, label: str, seasons: list[int]):
    """Combined-OOS metrics across the holdout seasons. Returns dict or None."""
    path = PROCESSED_DIR / fname
    if not path.exists():
        return None
    df = pd.read_csv(path)
    prob_col = next((c for c in ["pred_prob", "calib_prob", "stack_prob"] if c in df.columns), None)
    target_col = "y" if "y" in df.columns else "target"
    if prob_col is None:
        return None

    sub = _slice_pairwise(df, seasons, prob_col, target_col)
    if len(sub) == 0:
        return None
    y = sub[target_col].astype(int).values
    p = np.clip(sub[prob_col].values, EPS, 1 - EPS)
    return {
        "model": label,
        "n": len(sub),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
    }


def eval_pairwise_per_season(fname: str, label: str, seasons: list[int]) -> list[dict]:
    """Per-season breakdown so a single-season regime shift is visible."""
    path = PROCESSED_DIR / fname
    if not path.exists():
        return []
    df = pd.read_csv(path)
    prob_col = next((c for c in ["pred_prob", "calib_prob", "stack_prob"] if c in df.columns), None)
    target_col = "y" if "y" in df.columns else "target"
    if prob_col is None:
        return []

    rows = []
    for season in seasons:
        sub = _slice_pairwise(df, [season], prob_col, target_col)
        if len(sub) == 0:
            continue
        y = sub[target_col].astype(int).values
        p = np.clip(sub[prob_col].values, EPS, 1 - EPS)
        rows.append({
            "model": label,
            "season": season,
            "n": len(sub),
            "log_loss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        })
    return rows


def eval_grid(seasons: list[int]):
    path = PROCESSED_DIR / "grid_predictions.csv"
    if not path.exists():
        return None, None
    df = pd.read_csv(path)
    df = df[df["season"].isin(seasons) & df["finish_position"].notna()].copy()
    if df.empty:
        return None, None
    rows = []
    for (s, r, ev), g in df.groupby(["season", "round", "event_name"]):
        if len(g) < 5:
            continue
        actual = g["finish_position"].astype(float).values
        pred_rank = g["pred_rank"].astype(float).values
        rho, _ = spearmanr(actual, pred_rank, nan_policy="omit")
        winner_hit = int((g.loc[g["finish_position"] == 1, "pred_rank"] == 1).any())
        actual_pod = set(g.loc[g["finish_position"] <= 3, "driver"].tolist())
        pred_pod   = set(g.loc[g["pred_rank"] <= 3, "driver"].tolist())
        podium_overlap = len(actual_pod & pred_pod)
        mae = float(np.mean(np.abs(g["finish_position"].rank(method="min").values - pred_rank)))
        rows.append({
            "season": s, "round": r, "event_name": ev,
            "n_drivers": len(g),
            "spearman_rho": rho, "winner_hit": winner_hit,
            "podium_overlap": podium_overlap, "mean_abs_rank_err": mae,
        })
    events_df = pd.DataFrame(rows)
    summary = {
        "n_events": len(events_df),
        "n_predictions": int(events_df["n_drivers"].sum()),
        "winner_hit_rate": float(events_df["winner_hit"].mean()),
        "mean_podium_overlap": float(events_df["podium_overlap"].mean()),
        "mean_spearman_rho": float(events_df["spearman_rho"].mean()),
        "mean_abs_rank_err": float(events_df["mean_abs_rank_err"].mean()),
    }
    return events_df, summary


MODEL_FILES = [
    ("avg_quali_best_preds.csv",        "quali_avg"),
    ("regime_quali_best_preds.csv",     "quali_regime"),
    ("avg_race_best_preds.csv",         "race_avg"),
    ("multistack_quali_best_preds.csv", "quali_multistack"),
    ("multistack_race_best_preds.csv",  "race_multistack"),
    ("orthogonal_quali_best_preds.csv", "quali_orthogonal"),
    ("orthogonal_race_best_preds.csv",  "race_orthogonal"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", type=int, nargs="+", default=[2025, 2026],
                        help="Holdout seasons to evaluate (default: 2025 2026)")
    args = parser.parse_args()
    seasons = args.seasons
    season_label = "+".join(str(s) for s in seasons)

    rows = []
    print(f"=== {season_label} OOS pairwise (combined) ===")
    for fname, label in MODEL_FILES:
        r = eval_pairwise(fname, label, seasons)
        if r is None:
            print(f"  {label:22s} SKIP (no holdout rows)")
            continue
        rows.append(r)
        print(f"  {label:22s} n={r['n']:4d}  log-loss={r['log_loss']:.5f}  brier={r['brier']:.5f}  acc={r['accuracy']:.4f}")

    per_season_rows = []
    if len(seasons) > 1:
        print(f"\n=== Per-season pairwise breakdown ===")
        for fname, label in MODEL_FILES:
            for r in eval_pairwise_per_season(fname, label, seasons):
                per_season_rows.append(r)
                print(f"  {label:22s} {r['season']}  n={r['n']:4d}  "
                      f"log-loss={r['log_loss']:.5f}  acc={r['accuracy']:.4f}")

    print(f"\n=== {season_label} OOS grid ===")
    events_df, grid_summary = eval_grid(seasons)
    if events_df is not None:
        print(f"  n_events           {grid_summary['n_events']}")
        print(f"  winner_hit_rate    {grid_summary['winner_hit_rate']:.4f}")
        print(f"  mean_podium_ov     {grid_summary['mean_podium_overlap']:.4f}")
        print(f"  spearman_rho       {grid_summary['mean_spearman_rho']:.4f}")
        print(f"  mean_abs_rank_err  {grid_summary['mean_abs_rank_err']:.4f}")

        if len(seasons) > 1:
            print(f"\n=== Per-season grid breakdown ===")
            for season in seasons:
                gsub = events_df[events_df["season"] == season]
                if gsub.empty:
                    continue
                wh = float(gsub["winner_hit"].mean())
                rho = float(gsub["spearman_rho"].mean())
                pod = float(gsub["podium_overlap"].mean())
                print(f"  grid {season}  n_events={len(gsub):2d}  "
                      f"winner_hit={wh:.3f}  podium_ov={pod:.3f}  rho={rho:.3f}")
                per_season_rows.append({
                    "model": "grid", "season": season, "n": int(len(gsub)),
                    "winner_hit_rate": wh,
                    "mean_podium_overlap": pod,
                    "mean_spearman_rho": rho,
                })

    pd.DataFrame(rows).to_csv(PROCESSED_DIR / "oos_2025_summary.csv", index=False)
    if events_df is not None:
        events_df.to_csv(PROCESSED_DIR / "oos_2025_event_metrics.csv", index=False)
        grid_row = {"model": "grid", **grid_summary}
        pd.DataFrame([grid_row]).to_csv(PROCESSED_DIR / "oos_2025_grid_summary.csv", index=False)
    if per_season_rows:
        pd.DataFrame(per_season_rows).to_csv(PROCESSED_DIR / "oos_per_season_summary.csv", index=False)


if __name__ == "__main__":
    main()
