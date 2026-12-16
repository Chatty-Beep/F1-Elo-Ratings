"""
Script 56 — Conformal prediction intervals for full-grid finish-position.

Walk-forward through events; at each event, calibrate using the past
nonconformity scores (|actual_rank − predicted_rank| for prior events'
drivers) and emit per-driver prediction intervals [lo, hi] on rank
with a finite-sample marginal coverage guarantee:

    P(actual_rank ∈ [lo, hi]) ≥ 1 − α

Method: split conformal regression with absolute-rank-error nonconformity.
Threshold q for level α is the ⌈(n+1)(1−α)⌉/n quantile of past errors.
The interval is `pred_rank ± q`, clamped to [1, N_drivers] for each event.

Reads:
    data/processed/grid_predictions.csv     (from script 47)

Saves:
    data/processed/conformal_grid_predictions.csv  (per-driver per-event)
    data/processed/conformal_grid_summary.csv      (coverage by α)
    data/processed/conformal_grid_residuals.csv    (calibration scores
                                                    for downstream live-CLI use)
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

ALPHAS = [0.10, 0.20]
MIN_CALIB = 50


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return float("inf")
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = np.clip(level, 0.0, 1.0)
    return float(np.quantile(scores, level))


def main():
    src = PROCESSED_DIR / "grid_predictions.csv"
    if not src.exists():
        raise SystemExit(f"Missing {src}; run scripts/47_grid_prediction.py first.")

    df = pd.read_csv(src)
    df = df.sort_values(["season", "round", "pred_rank"]).reset_index(drop=True)

    # Walk-forward through events
    events = (df[["season", "round", "event_name"]]
              .drop_duplicates()
              .sort_values(["season", "round"])
              .reset_index(drop=True))

    calib_scores: list[float] = []
    rows = []

    for _, ev in events.iterrows():
        sub = df[(df["season"] == ev["season"]) & (df["round"] == ev["round"])].copy()
        if sub.empty:
            continue

        n_drivers = len(sub)

        # Compute thresholds from current calibration set (no leakage)
        q_by_alpha = {a: conformal_q(np.array(calib_scores), a) for a in ALPHAS}

        for _, row in sub.iterrows():
            pr = float(row["pred_rank"])
            entry = {
                "season": int(row["season"]),
                "round": int(row["round"]),
                "event_name": row["event_name"],
                "driver": row["driver"],
                "team": row["team"],
                "pred_rank": pr,
                "n_drivers": n_drivers,
                "n_calib": len(calib_scores),
            }
            if pd.notna(row.get("finish_position")):
                actual_rank = float(pd.Series(sub["finish_position"]).rank(method="min")[row.name])
                entry["actual_rank"] = actual_rank

            for a in ALPHAS:
                q = q_by_alpha[a]
                lo = max(1.0, pr - q)
                hi = min(float(n_drivers), pr + q)
                entry[f"lo_{int((1-a)*100)}"] = lo
                entry[f"hi_{int((1-a)*100)}"] = hi
                if "actual_rank" in entry:
                    entry[f"covered_{int((1-a)*100)}"] = int(lo <= entry["actual_rank"] <= hi)
                    entry[f"width_{int((1-a)*100)}"] = hi - lo + 1
            rows.append(entry)

        # After emitting predictions for this event, append its residuals to calib
        if pd.notna(sub["finish_position"]).all():
            actual_ranks = sub["finish_position"].rank(method="min").values
            pred_ranks = sub["pred_rank"].values
            calib_scores.extend(np.abs(actual_ranks - pred_ranks).tolist())

    out_df = pd.DataFrame(rows)
    out_path = PROCESSED_DIR / "conformal_grid_predictions.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved per-driver: {out_path}  ({len(out_df)} rows)")

    # Summary: empirical coverage and mean width, only on rows where we have
    # enough calibration data (n_calib >= MIN_CALIB) to make claims meaningful.
    summary_rows = []
    eval_df = out_df[out_df["n_calib"] >= MIN_CALIB].copy()
    print(f"\nEvaluation set (n_calib >= {MIN_CALIB}): {len(eval_df)} driver-events")

    for a in ALPHAS:
        lvl = int((1 - a) * 100)
        if "actual_rank" not in eval_df.columns:
            continue
        sub = eval_df.dropna(subset=["actual_rank", f"covered_{lvl}", f"width_{lvl}"])
        if sub.empty:
            continue
        cov = float(sub[f"covered_{lvl}"].mean())
        width = float(sub[f"width_{lvl}"].mean())
        summary_rows.append({
            "alpha": a,
            "target_coverage": 1 - a,
            "empirical_coverage": cov,
            "mean_interval_width": width,
            "n_eval": len(sub),
        })
        print(f"  alpha={a:.2f}  target={1-a:.0%}  "
              f"empirical={cov:.4f}  mean_width={width:.2f} positions  n={len(sub)}")

    pd.DataFrame(summary_rows).to_csv(
        PROCESSED_DIR / "conformal_grid_summary.csv", index=False)

    # Save the final calibration set so the live CLI (script 55) can compute
    # intervals for the upcoming event without re-walking the whole history.
    pd.DataFrame({"abs_rank_error": calib_scores}).to_csv(
        PROCESSED_DIR / "conformal_grid_residuals.csv", index=False)
    print(f"\nSaved calibration residuals: {len(calib_scores)} scores")
    print(f"  median abs rank error: {np.median(calib_scores):.2f}")
    print(f"  90th percentile:       {np.quantile(calib_scores, 0.90):.2f}")
    print(f"  95th percentile:       {np.quantile(calib_scores, 0.95):.2f}")


if __name__ == "__main__":
    main()
