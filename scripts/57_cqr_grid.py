"""
Script 57 — Locally-adaptive (Mondrian) conformal grid intervals.

Marginal conformal (script 56) gives the same threshold to every driver,
which forces the interval at pred_rank=1 to be the same width as at
pred_rank=10. That overcovers the P1 favourite (the realised distribution
is one-sided — they can finish 1st but not 0th) and may undercover the
mid-pack (where chaos has both-sided exposure).

Mondrian conformal partitions the calibration set by a *taxonomy*
function of the inputs and applies a separate threshold per bin. Here
the taxonomy is the predicted rank tier:

    bin_F (front)    pred_rank in [1, 3]
    bin_M1           pred_rank in [4, 7]
    bin_M2           pred_rank in [8, 12]
    bin_B (back)     pred_rank in [13, N]

Coverage guarantee within each bin:
    P(actual_rank in [lo, hi] | bin) >= 1 - alpha

This is *conditional* coverage (within bin) rather than just marginal,
which is what the prior conformal_grid result was missing.

Reads:
    data/processed/grid_predictions.csv

Saves:
    data/processed/cqr_grid_predictions.csv
    data/processed/cqr_grid_summary.csv
    data/processed/cqr_grid_residuals_by_bin.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

ALPHAS = [0.10, 0.20]
MIN_CALIB_PER_BIN = 30


def assign_bin(pred_rank: float) -> str:
    if pred_rank <= 3:
        return "front"
    if pred_rank <= 7:
        return "mid_top"
    if pred_rank <= 12:
        return "mid_back"
    return "back"


BIN_ORDER = ["front", "mid_top", "mid_back", "back"]


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return float("inf")
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = float(np.clip(level, 0.0, 1.0))
    return float(np.quantile(scores, level))


def main():
    src = PROCESSED_DIR / "grid_predictions.csv"
    if not src.exists():
        raise SystemExit(f"Missing {src}; run scripts/47_grid_prediction.py first.")

    df = pd.read_csv(src)
    df = df.sort_values(["season", "round", "pred_rank"]).reset_index(drop=True)

    events = (df[["season", "round", "event_name"]]
              .drop_duplicates()
              .sort_values(["season", "round"])
              .reset_index(drop=True))

    # per-bin running calibration scores
    calib: dict[str, list[float]] = {b: [] for b in BIN_ORDER}
    rows = []

    for _, ev in events.iterrows():
        sub = df[(df["season"] == ev["season"]) & (df["round"] == ev["round"])].copy()
        if sub.empty:
            continue
        sub = sub.copy()
        sub["bin"] = sub["pred_rank"].apply(assign_bin)
        n_drivers = len(sub)

        # thresholds per bin from current calibration sets
        q_table = {}
        for b in BIN_ORDER:
            q_table[b] = {a: conformal_q(np.array(calib[b]), a) for a in ALPHAS}

        for _, row in sub.iterrows():
            pr = float(row["pred_rank"])
            b = row["bin"]
            entry = {
                "season": int(row["season"]), "round": int(row["round"]),
                "event_name": row["event_name"],
                "driver": row["driver"], "team": row["team"],
                "pred_rank": pr, "bin": b,
                "n_drivers": n_drivers,
                "n_calib_bin": len(calib[b]),
            }
            if pd.notna(row.get("finish_position")):
                actual_rank = float(pd.Series(sub["finish_position"]).rank(method="min")[row.name])
                entry["actual_rank"] = actual_rank

            for a in ALPHAS:
                q = q_table[b][a]
                lo = max(1.0, pr - q)
                hi = min(float(n_drivers), pr + q)
                lvl = int((1 - a) * 100)
                entry[f"lo_{lvl}"] = lo
                entry[f"hi_{lvl}"] = hi
                if "actual_rank" in entry:
                    entry[f"covered_{lvl}"] = int(lo <= entry["actual_rank"] <= hi)
                    entry[f"width_{lvl}"] = hi - lo + 1
            rows.append(entry)

        # update per-bin calibration after emitting predictions for this event
        if pd.notna(sub["finish_position"]).all():
            actual_ranks = sub["finish_position"].rank(method="min").values
            pred_ranks = sub["pred_rank"].values
            errs = np.abs(actual_ranks - pred_ranks)
            for b_, e_ in zip(sub["bin"].values, errs):
                calib[b_].append(float(e_))

    out_df = pd.DataFrame(rows)
    out_path = PROCESSED_DIR / "cqr_grid_predictions.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved per-driver: {out_path}  ({len(out_df)} rows)")

    # summary: coverage and width by bin and by alpha
    summary_rows = []
    for b in BIN_ORDER:
        bin_df = out_df[(out_df["bin"] == b) & (out_df["n_calib_bin"] >= MIN_CALIB_PER_BIN)]
        bin_df = bin_df.dropna(subset=["actual_rank"]) if "actual_rank" in bin_df.columns else bin_df
        if bin_df.empty:
            continue
        for a in ALPHAS:
            lvl = int((1 - a) * 100)
            cov = float(bin_df[f"covered_{lvl}"].mean())
            width = float(bin_df[f"width_{lvl}"].mean())
            summary_rows.append({
                "bin": b, "alpha": a, "target_coverage": 1 - a,
                "empirical_coverage": cov, "mean_width_positions": width,
                "n_eval": len(bin_df),
            })
            print(f"  bin={b:8s}  alpha={a:.2f}  target={1-a:.0%}  "
                  f"empirical={cov:.4f}  width={width:.2f}  n={len(bin_df):4d}")

    # marginal totals (all bins combined) for direct comparison with script 56
    print("\n  Marginal (all bins combined):")
    for a in ALPHAS:
        lvl = int((1 - a) * 100)
        sub = out_df[out_df["n_calib_bin"] >= MIN_CALIB_PER_BIN].dropna(subset=["actual_rank"])
        if sub.empty:
            continue
        cov = float(sub[f"covered_{lvl}"].mean())
        width = float(sub[f"width_{lvl}"].mean())
        print(f"    alpha={a:.2f}  target={1-a:.0%}  empirical={cov:.4f}  width={width:.2f}  n={len(sub)}")
        summary_rows.append({
            "bin": "MARGINAL", "alpha": a, "target_coverage": 1 - a,
            "empirical_coverage": cov, "mean_width_positions": width, "n_eval": len(sub),
        })

    pd.DataFrame(summary_rows).to_csv(
        PROCESSED_DIR / "cqr_grid_summary.csv", index=False)

    # save per-bin calibration residuals so the live CLI can reuse them
    resid_rows = []
    for b in BIN_ORDER:
        for s in calib[b]:
            resid_rows.append({"bin": b, "abs_rank_error": s})
    pd.DataFrame(resid_rows).to_csv(
        PROCESSED_DIR / "cqr_grid_residuals_by_bin.csv", index=False)
    print(f"\nSaved per-bin calibration residuals "
          f"(sizes: {[len(calib[b]) for b in BIN_ORDER]})")


if __name__ == "__main__":
    main()
