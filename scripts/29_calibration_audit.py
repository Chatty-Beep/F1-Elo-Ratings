"""
Script 29 — Calibration audit.

For each top model:
  - Reliability diagram (10 bins, actual vs predicted)
  - ECE (Expected Calibration Error)
  - MCE (Maximum Calibration Error)
  - Brier score decomposition: Reliability, Resolution, Uncertainty

Saves:
  data/processed/calibration_metrics.csv
  data/processed/plots/reliability_{model}.png
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import PROCESSED_DIR
from src.evaluation.metrics import (
    normalise, dedup, reliability_diagram_data, ece, brier_decomposition, EPS,
)

MODELS = [
    # QUALI
    ("quali_calib_prior",      "calibrated_pairwise_quali_prior_preds.csv",    "quali"),
    ("quali_h2h_elo",          "elo_pairwise_quali_best_preds.csv",            "quali"),
    ("quali_margin_elo",       "margin_elo_pairwise_quali_best_preds.csv",     "quali"),
    ("quali_experience_stack", "experience_stack_quali_preds.csv",             "quali"),
    ("quali_field_model",      "field_model_quali_best_preds.csv",             "quali"),
    ("quali_orthogonal",       "orthogonal_quali_best_preds.csv",              "quali"),
    ("quali_gbm",              "gbm_quali_best_preds.csv",                     "quali"),
    ("quali_multistack",       "multistack_quali_best_preds.csv",              "quali"),
    ("quali_avg",              "avg_quali_best_preds.csv",                     "quali"),
    # RACE
    ("race_tuned_prior",       "strict_race_prior_tuned_best_preds.csv",       "race"),
    ("race_h2h_elo",           "elo_pairwise_race_best_preds.csv",             "race"),
    ("race_margin_elo",        "margin_elo_pairwise_race_best_preds.csv",      "race"),
    ("race_experience_stack",  "experience_stack_race_preds.csv",              "race"),
    ("race_field_model",       "field_model_race_best_preds.csv",              "race"),
    ("race_orthogonal",        "orthogonal_race_best_preds.csv",               "race"),
    ("race_gbm",               "gbm_race_best_preds.csv",                      "race"),
    ("race_multistack",        "multistack_race_best_preds.csv",               "race"),
    ("race_avg",               "avg_race_best_preds.csv",                      "race"),
]


def plot_reliability(rd: pd.DataFrame, label: str, task: str, out_path: Path, metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.bar(rd["bin_mid"], rd["mean_actual"], width=0.09,
           alpha=0.6, color="steelblue", label="Actual frequency")
    ax.plot(rd["bin_mid"], rd["mean_pred"], "o-", color="steelblue",
            lw=2, ms=6, label="Mean predicted")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Actual frequency")
    ax.set_title(f"{label}  ({task})\nECE={metrics['ece']:.4f}  MCE={metrics['mce']:.4f}")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # bar chart of bin counts
    ax2 = axes[1]
    ax2.bar(rd["bin_mid"], rd["n"], width=0.09, color="coral", alpha=0.7)
    ax2.set_xlabel("Predicted probability bin")
    ax2.set_ylabel("Count")
    ax2.set_title(f"Prediction distribution\nBrier={metrics['brier']:.5f}  "
                  f"REL={metrics['reliability']:.5f}  RES={metrics['resolution']:.5f}")
    ax2.set_xlim(0, 1)

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    plot_dir = PROCESSED_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for label, fname, task in MODELS:
        path = PROCESSED_DIR / fname
        if not path.exists():
            print(f"  SKIP: {fname}")
            continue

        try:
            df = dedup(normalise(pd.read_csv(path)))
        except Exception as e:
            print(f"  SKIP ({e}): {fname}")
            continue

        y = df["target"].values.astype(int)
        p = np.clip(df["prob"].values, EPS, 1 - EPS)

        rd = reliability_diagram_data(y, p, n_bins=10)
        ece_val = ece(y, p, n_bins=10)
        mce_val = float((rd["mean_pred"] - rd["mean_actual"]).abs().max())
        decomp = brier_decomposition(y, p, n_bins=10)

        metrics = {
            "ece": ece_val,
            "mce": mce_val,
            **decomp,
        }

        out_png = plot_dir / f"reliability_{label}.png"
        plot_reliability(rd, label, task, out_png, metrics)

        row = {
            "model": label,
            "task": task,
            "n_unique": len(df),
            "ece":          round(ece_val, 6),
            "mce":          round(mce_val, 6),
            "brier":        round(decomp["brier"], 6),
            "reliability":  round(decomp["reliability"], 6),   # lower = better calibration
            "resolution":   round(decomp["resolution"], 6),    # higher = more informative
            "uncertainty":  round(decomp["uncertainty"], 6),   # constant
        }
        rows.append(row)
        print(f"  {label:35s}  ECE={ece_val:.4f}  REL={decomp['reliability']:.5f}  RES={decomp['resolution']:.5f}")

    df_out = pd.DataFrame(rows)
    out = PROCESSED_DIR / "calibration_metrics.csv"
    df_out.to_csv(out, index=False)

    print(f"\nSaved metrics: {out}")
    print(f"Saved plots:   {plot_dir}/reliability_*.png")

    print("\nBrier decomposition interpretation:")
    print("  Brier = Reliability - Resolution + Uncertainty")
    print("  Reliability: avg squared gap between predicted prob and bin freq (LOWER = better calibration)")
    print("  Resolution:  how much bin frequencies vary around the base rate (HIGHER = more discriminative)")
    print("  Uncertainty: irreducible = base_rate * (1 - base_rate) ~ 0.25 for balanced classes")

    print("\n--- Full table ---")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
