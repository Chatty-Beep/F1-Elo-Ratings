"""
Script 32 — Conformal prediction intervals.

Produces distribution-free prediction SETS for each test event.  Unlike a
point probability, a conformal prediction set {0}, {1}, or {0,1} comes with
a finite-sample marginal coverage guarantee:

  P(true label ∈ prediction_set) >= 1 - alpha

This is guaranteed WITHOUT any distributional assumptions.

Method: inductive (split) conformal classification.
  At each test event t, calibration set = all past test predictions.
  Nonconformity score:
    s(x, y) = 1 - hat_p_y     (1 minus the predicted prob of the true class)
  Threshold:
    q = quantile(calibration_scores, (n_cal + 1)(1 - alpha) / n_cal)
  Prediction set at level alpha:
    C(x) = {y : s(x, y) <= q}
           = {1} if pred_prob >= 1 - q
           = {0} if 1 - pred_prob >= 1 - q  (i.e., pred_prob <= q)
           = {0, 1} if both conditions hold (uncertain, q > 0.5)
           = {} if neither (should not happen with valid q)

Coverage levels tested: alpha in {0.10, 0.20, 0.30}

Saves:
  data/processed/conformal_predictions_{task}.csv
  data/processed/conformal_summary.csv
  data/processed/plots/conformal_coverage_{task}.png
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
from src.evaluation.metrics import normalise, dedup, EPS

BEST_MODELS = {
    "quali": "calibrated_pairwise_quali_prior_preds.csv",
    "race":  "strict_race_prior_tuned_best_preds.csv",
}

ALPHA_LEVELS = [0.10, 0.20, 0.30]   # target miscoverage rates


def add_event_idx(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round"]].drop_duplicates()
        .sort_values(["season", "round"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round"], how="left")


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """
    Compute conformal threshold q such that the prediction set has marginal
    coverage >= 1 - alpha.

    Uses the finite-sample correction: q = quantile at level
    ceil((n+1)(1-alpha)) / n, clamped to [0, 1].
    """
    n = len(scores)
    if n == 0:
        return 1.0
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = np.clip(level, 0.0, 1.0)
    return float(np.quantile(scores, level))


def make_prediction_set(p: float, q: float) -> tuple:
    """Return prediction set as a frozenset {0}, {1}, or {0,1}."""
    include_1 = (1.0 - p) <= q    # nonconformity for class 1 <= threshold
    include_0 = p          <= q    # nonconformity for class 0 <= threshold
    pset = set()
    if include_1:
        pset.add(1)
    if include_0:
        pset.add(0)
    if not pset:
        # edge case: neither class included — fall back to most likely
        pset.add(1 if p >= 0.5 else 0)
    return frozenset(pset)


def run_conformal(df: pd.DataFrame, alpha: float):
    """
    Walk-forward conformal prediction.
    At each event, calibrate on all previous test predictions, then predict.
    Returns per-row prediction set info.
    """
    event_ids = sorted(df["event_idx"].unique())
    rows = []
    calib_scores = []   # nonconformity scores accumulated from past test events

    for eid in event_ids:
        test = df[df["event_idx"] == eid].copy()
        if test.empty:
            continue

        if len(calib_scores) > 0:
            q = conformal_threshold(np.array(calib_scores), alpha)
        else:
            q = 1.0  # no calibration data yet — include everything

        for _, row in test.iterrows():
            p = float(row["prob"])
            y = int(row["target"])
            pset = make_prediction_set(p, q)
            covered = y in pset

            rows.append({
                "season": row["season"],
                "round": row["round"],
                "event_name": row["event_name"],
                "team": row["team"],
                "driver_a": row["driver_a"],
                "driver_b": row["driver_b"],
                "target": y,
                "pred_prob": p,
                "threshold_q": round(q, 5),
                "pred_set_size": len(pset),
                "pred_set": str(sorted(pset)),
                "covered": int(covered),
                "n_calib": len(calib_scores),
            })

            # update calibration: nonconformity for true class
            nc_score = 1.0 - p if y == 1 else p
            calib_scores.append(nc_score)

    return pd.DataFrame(rows)


def coverage_by_event(conf_df: pd.DataFrame) -> pd.DataFrame:
    return (
        conf_df.groupby(["season", "round", "event_name"])
        .agg(coverage=("covered", "mean"), set_size=("pred_set_size", "mean"), n=("covered", "count"))
        .reset_index()
    )


def plot_coverage(conf_df: pd.DataFrame, alpha: float, task: str, out_path: Path):
    ev = coverage_by_event(conf_df)
    ev = ev.sort_values(["season", "round"]).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    x = np.arange(len(ev))
    # rolling 5-event coverage
    roll = ev["coverage"].rolling(5, min_periods=1).mean()

    ax1.plot(x, roll, "steelblue", lw=2, label="Rolling (5-event) coverage")
    ax1.axhline(1 - alpha, color="red", ls="--", lw=1.5, label=f"Target {1-alpha:.0%}")
    ax1.set_ylabel("Empirical coverage")
    ax1.set_ylim(0, 1.05)
    ax1.legend(fontsize=9)
    ax1.set_title(f"{task} — Conformal coverage  (alpha={alpha})\n"
                  f"Overall: {conf_df['covered'].mean():.3f}  "
                  f"Avg set size: {conf_df['pred_set_size'].mean():.3f}")

    ax2.bar(x, ev["set_size"], color="coral", alpha=0.7)
    ax2.set_ylabel("Avg prediction set size")
    ax2.set_ylim(0, 2.1)
    ax2.set_xticks(x[::4])
    ax2.set_xticklabels(ev["event_name"].iloc[::4].str.replace(" Grand Prix", ""),
                         rotation=45, ha="right", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    plot_dir = PROCESSED_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for task, fname in BEST_MODELS.items():
        path = PROCESSED_DIR / fname
        if not path.exists():
            print(f"SKIP: {fname}")
            continue

        df = add_event_idx(dedup(normalise(pd.read_csv(path))))
        # filter to only rows where we have both target and prob
        df = df.dropna(subset=["target", "prob"]).copy()

        print(f"\n{'='*60}\nTASK: {task.upper()}\n{'='*60}")

        all_alpha_rows = []

        for alpha in ALPHA_LEVELS:
            conf_df = run_conformal(df, alpha)
            # only evaluate after calibration has >= 20 samples
            eval_df = conf_df[conf_df["n_calib"] >= 20]

            empirical_cov = eval_df["covered"].mean()
            singleton_rate = (eval_df["pred_set_size"] == 1).mean()
            empty_rate     = (eval_df["pred_set_size"] == 0).mean()
            size1_cov      = eval_df[eval_df["pred_set_size"] == 1]["covered"].mean()

            print(f"\n  alpha={alpha}  (target coverage={(1-alpha):.0%})")
            print(f"    Empirical coverage : {empirical_cov:.4f}")
            print(f"    Singleton rate     : {singleton_rate:.4f}  (confident single-class predictions)")
            print(f"    Coverage|singleton : {size1_cov:.4f}  (accuracy when confident)")
            print(f"    Empty set rate     : {empty_rate:.4f}")

            summary_rows.append({
                "task": task, "alpha": alpha,
                "target_coverage": 1 - alpha,
                "empirical_coverage": round(empirical_cov, 5),
                "singleton_rate": round(singleton_rate, 5),
                "coverage_given_singleton": round(size1_cov, 5) if not np.isnan(size1_cov) else None,
                "n_eval": len(eval_df),
            })

            all_alpha_rows.append(conf_df.assign(alpha=alpha))

            if alpha == 0.20:   # plot for 80% coverage level
                plot_coverage(eval_df, alpha, task,
                              plot_dir / f"conformal_coverage_{task}.png")

        # save full predictions for alpha=0.20
        main_conf = next(d for d in all_alpha_rows if float(d["alpha"].iloc[0]) == 0.20)
        out = PROCESSED_DIR / f"conformal_predictions_{task}.csv"
        main_conf.to_csv(out, index=False)
        print(f"\n  Saved: {out}")

    summary_df = pd.DataFrame(summary_rows)
    summary_out = PROCESSED_DIR / "conformal_summary.csv"
    summary_df.to_csv(summary_out, index=False)
    print(f"\nSaved summary: {summary_out}")

    print("\nConformal interpretation:")
    print("  Singleton rate > 0.5 means the model is confident on most predictions.")
    print("  coverage|singleton ~ accuracy on those confident calls.")
    print("  If empirical_coverage < target: the model is over-confident (bad calibration).")
    print("  If singleton_rate is low: model is rarely confident (everything is uncertain).")


if __name__ == "__main__":
    main()
