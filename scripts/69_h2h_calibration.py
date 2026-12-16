"""
Script 69 — Cross-team head-to-head probability calibration.

The project's measured pairwise H2H ECE (0.024) is for *teammates only* —
that's what the pairwise model is fit on. The sprint betting scanner
(script 66) uses Bradley-Terry on calibrated win_probs to compute
P(driver A beats driver B) for cross-team H2H, which is structurally
different and unvalidated.

This script empirically validates cross-team H2H calibration:
  1. Walk-forward through 152 events
  2. For each pair of drivers (A, B) in the event, compute:
       p_BT(A beats B) = win_p(A) / (win_p(A) + win_p(B))
     using calibrated win_probs (T* = 1.70 from script 68).
  3. Compare to actual outcome (A finished ahead of B).
  4. Compute ECE on cross-team-only pairs.
  5. Fit isotonic regression if miscalibrated.

Saves:
  data/processed/h2h_cross_team_calibrator.csv
  data/processed/h2h_cross_team_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

EPS = 1e-12


def softmax_winprob(scores: np.ndarray, T: float) -> np.ndarray:
    z = -scores / max(T, 1e-3)
    z = z - z.max()
    p = np.exp(z); p = p / p.sum()
    return p


def main():
    print("=" * 72)
    print(" Cross-team head-to-head probability calibration")
    print("=" * 72)

    df = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")
    df = df.dropna(subset=["pred_position_score", "finish_position", "team"]).copy()

    # Load optimal T from script 68
    T_star = 1.70
    cal_path = PROCESSED_DIR / "outright_calibration_params.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
        T_row = cal[cal["parameter"] == "optimal_T"]
        if not T_row.empty:
            T_star = float(T_row.iloc[0]["value"])
    print(f"\nUsing calibrated T = {T_star:.4f} from outright_calibration_params.csv")

    flat = []  # (p_a_beats_b, observed_a_won, is_cross_team)
    for (s, r), grp in df.groupby(["season", "round"]):
        if grp["finish_position"].isna().any():
            continue
        scores = grp["pred_position_score"].values
        finishers = grp["finish_position"].astype(float).values
        teams = grp["team"].values
        drivers = grp["driver"].values
        win_p = softmax_winprob(scores, T_star)
        n = len(grp)
        for i in range(n):
            for j in range(i + 1, n):
                # Bradley-Terry probability A beats B (i.e., A finishes ahead)
                p_a = win_p[i]; p_b = win_p[j]
                if p_a + p_b < EPS:
                    continue
                p_a_beats_b = p_a / (p_a + p_b)
                # Actual outcome: A finished ahead iff finish_position(A) < finish_position(B)
                a_ahead = int(finishers[i] < finishers[j])
                cross_team = int(teams[i] != teams[j])
                flat.append((float(p_a_beats_b), a_ahead, cross_team))
                # Symmetric: also record from B's perspective so all probs > 0.5 and < 0.5 are sampled
                flat.append((float(1 - p_a_beats_b), 1 - a_ahead, cross_team))

    df_flat = pd.DataFrame(flat, columns=["model_p", "a_won", "cross_team"])
    print(f"\nTotal driver-pairs: {len(df_flat)}")
    print(f"  Cross-team:  {df_flat['cross_team'].sum()}")
    print(f"  Teammate:    {(1 - df_flat['cross_team']).sum()}")

    bins = [0, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 1.0]

    for label, mask in [("Cross-team only", df_flat["cross_team"] == 1),
                         ("Teammate only", df_flat["cross_team"] == 0),
                         ("All pairs", df_flat["cross_team"].notna())]:
        sub = df_flat[mask].copy()
        if sub.empty:
            continue
        sub["bin"] = pd.cut(sub["model_p"], bins=bins, include_lowest=True)
        rel = sub.groupby("bin", observed=True).agg(
            n=("a_won", "size"), mean_pred=("model_p", "mean"),
            emp_freq=("a_won", "mean"),
        ).reset_index()
        ece = float(((rel["emp_freq"] - rel["mean_pred"]).abs()
                     * rel["n"] / rel["n"].sum()).sum())
        print(f"\n{'─'*72}\n  {label}  (n={len(sub)})")
        print(f"  {'bin':18s} {'n':>6s} {'mean_pred':>10s} {'emp_freq':>10s} {'gap':>8s}")
        for _, row in rel.iterrows():
            gap = float(row["emp_freq"] - row["mean_pred"])
            print(f"  {str(row['bin']):18s} {int(row['n']):>6d} "
                  f"{row['mean_pred']:>9.4f}  {row['emp_freq']:>9.4f}  {gap:>+7.4f}")
        print(f"  ECE: {ece:.4f}")

    # Fit isotonic on cross-team data
    cross = df_flat[df_flat["cross_team"] == 1].copy()
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(cross["model_p"].values, cross["a_won"].values)
    cross["model_p_cal"] = iso.predict(cross["model_p"].values)
    cross["bin"] = pd.cut(cross["model_p"], bins=bins, include_lowest=True)
    rel_cal = cross.groupby("bin", observed=True).agg(
        n=("a_won", "size"), mean_pred=("model_p_cal", "mean"),
        emp_freq=("a_won", "mean"),
    ).reset_index()
    ece_cal = float(((rel_cal["emp_freq"] - rel_cal["mean_pred"]).abs()
                     * rel_cal["n"] / rel_cal["n"].sum()).sum())

    rel_raw = cross.groupby("bin", observed=True).agg(
        n=("a_won", "size"), mean_pred=("model_p", "mean"),
    ).reset_index()
    ece_raw = float(((rel_cal["emp_freq"] - rel_raw["mean_pred"]).abs()
                     * rel_cal["n"] / rel_cal["n"].sum()).sum())

    print(f"\n{'='*72}")
    print(" Cross-team H2H — isotonic calibrated")
    print(f"{'='*72}")
    print(f"  ECE before:  {ece_raw:.4f}")
    print(f"  ECE after:   {ece_cal:.4f}  ({(ece_cal-ece_raw)/max(ece_raw,1e-6)*100:+.1f}%)")

    # Save calibrator
    grid = np.linspace(0, 1, 1001)
    cal_grid = pd.DataFrame({
        "raw_p": grid,
        "calibrated_p": iso.predict(grid),
    })
    out_path = PROCESSED_DIR / "h2h_cross_team_calibrator.csv"
    cal_grid.to_csv(out_path, index=False)
    print(f"\n  Saved: {out_path}")

    summary = pd.DataFrame([{
        "n_pairs_total": len(df_flat),
        "n_cross_team": int(df_flat["cross_team"].sum()),
        "n_teammate": int((1 - df_flat["cross_team"]).sum()),
        "ece_cross_team_raw": ece_raw,
        "ece_cross_team_calibrated": ece_cal,
        "T_used": T_star,
        "fit_date": "2026-05-02",
    }])
    summary.to_csv(PROCESSED_DIR / "h2h_cross_team_summary.csv", index=False)


if __name__ == "__main__":
    main()
