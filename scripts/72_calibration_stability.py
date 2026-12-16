"""
Script 72 — Rolling-window calibration stability.

Scripts 68-71 fit calibrators once on a fixed training set, validated
once OOS. This tells us *whether* calibration helps, but not whether
the calibration parameters are stable over time. If T* drifts year-on-year,
re-fitting after every event is necessary; if it's stable, fit-once
is fine.

Method:
  - Walk through events with a rolling window of 80 events.
  - At each window position w, fit T* and isotonic top-N calibrators
    on events w..w+80, score on events w+80..w+95 (next 15 events as
    out-of-window test).
  - Track T* per window, OOS ECE per window, and compare drift.

Saves:
  data/processed/calibration_stability_per_window.csv
  data/processed/calibration_stability_summary.csv
  data/processed/plots/calibration_stability.png
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.config import PROCESSED_DIR

EPS = 1e-12
WINDOW_SIZE = 80
TEST_BLOCK = 15
STEP = 10


def softmax_winprob(scores, T):
    z = -scores / max(T, 1e-3)
    z = z - z.max()
    p = np.exp(z); p = p / p.sum()
    return p


def fit_T(events_df: pd.DataFrame) -> float:
    def loss(T):
        ll = []
        for (s, r), grp in events_df.groupby(["season", "round"]):
            scores = grp["pred_position_score"].values
            actual = grp["finish_position"].astype(float).values
            if (actual == 1).sum() != 1:
                continue
            wi = int(np.argmax(actual == 1))
            p = softmax_winprob(scores, T)
            ll.append(-np.log(max(p[wi], EPS)))
        return float(np.mean(ll)) if ll else 1e10
    res = minimize_scalar(loss, bounds=(0.2, 5.0), method="bounded",
                          options={"xatol": 0.05})
    return float(res.x)


def winner_metrics(events_df: pd.DataFrame, T: float) -> dict:
    flat = []
    for (s, r), grp in events_df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        if (actual == 1).sum() != 1:
            continue
        p = softmax_winprob(scores, T)
        for prob, is_w in zip(p, (actual == 1).astype(int)):
            flat.append((float(prob), int(is_w)))
    if not flat:
        return {"n": 0, "ece": np.nan, "log_loss": np.nan}
    df = pd.DataFrame(flat, columns=["p", "y"])
    bins = [0, 0.025, 0.05, 0.10, 0.20, 0.40, 1.0]
    df["bin"] = pd.cut(df["p"], bins=bins, include_lowest=True)
    rel = df.groupby("bin", observed=True).agg(n=("y", "size"), mp=("p", "mean"),
                                                ef=("y", "mean")).reset_index()
    ece = float(((rel["ef"] - rel["mp"]).abs() * rel["n"] / rel["n"].sum()).sum())
    p_arr = np.clip(df["p"].values, EPS, 1 - EPS)
    y_arr = df["y"].values
    ll = float(np.mean(-(y_arr * np.log(p_arr) + (1 - y_arr) * np.log(1 - p_arr))))
    return {"n": len(df), "ece": ece, "log_loss": ll}


def main():
    print("=" * 72)
    print(" Calibration parameter stability across rolling windows")
    print("=" * 72)

    df = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")
    df = df.dropna(subset=["pred_position_score", "finish_position"]).copy()
    events = (df[["season", "round"]].drop_duplicates()
              .sort_values(["season", "round"]).reset_index(drop=True))
    n_events = len(events)
    print(f"\nTotal events: {n_events}")
    print(f"Window size: {WINDOW_SIZE} train events + {TEST_BLOCK} test events")
    print(f"Step: {STEP} events between windows\n")

    rows = []
    win_start = 0
    while win_start + WINDOW_SIZE + TEST_BLOCK <= n_events:
        train_keys = set(zip(events.iloc[win_start:win_start + WINDOW_SIZE]["season"],
                              events.iloc[win_start:win_start + WINDOW_SIZE]["round"]))
        test_keys = set(zip(events.iloc[win_start + WINDOW_SIZE:
                                         win_start + WINDOW_SIZE + TEST_BLOCK]["season"],
                             events.iloc[win_start + WINDOW_SIZE:
                                         win_start + WINDOW_SIZE + TEST_BLOCK]["round"]))
        train_df = df[df.apply(lambda r: (r["season"], r["round"]) in train_keys, axis=1)]
        test_df = df[df.apply(lambda r: (r["season"], r["round"]) in test_keys, axis=1)]

        # Fit T*
        T_star = fit_T(train_df)
        # Heuristic T (median per-event std on train)
        heur_Ts = []
        for _, grp in train_df.groupby(["season", "round"]):
            scores = grp["pred_position_score"].values
            heur_Ts.append(float(np.std(scores)))
        T_heur = float(np.median(heur_Ts)) if heur_Ts else np.nan

        # Score test winner ECE / log-loss with both T*
        test_metrics_star = winner_metrics(test_df, T_star)
        test_metrics_heur = winner_metrics(test_df, T_heur) if not np.isnan(T_heur) else {"ece": np.nan, "log_loss": np.nan, "n": 0}

        # Window labels
        train_first = events.iloc[win_start]
        train_last = events.iloc[win_start + WINDOW_SIZE - 1]
        test_first = events.iloc[win_start + WINDOW_SIZE]
        test_last = events.iloc[win_start + WINDOW_SIZE + TEST_BLOCK - 1]

        rows.append({
            "win_start_idx": win_start,
            "train_start": f"{int(train_first['season'])}-R{int(train_first['round'])}",
            "train_end":   f"{int(train_last['season'])}-R{int(train_last['round'])}",
            "test_start":  f"{int(test_first['season'])}-R{int(test_first['round'])}",
            "test_end":    f"{int(test_last['season'])}-R{int(test_last['round'])}",
            "T_star": T_star, "T_heur": T_heur,
            "test_n": test_metrics_star["n"],
            "ece_star": test_metrics_star["ece"],
            "ll_star":  test_metrics_star["log_loss"],
            "ece_heur": test_metrics_heur["ece"],
            "ll_heur":  test_metrics_heur["log_loss"],
        })

        print(f"  Win {win_start:3d}  train [{rows[-1]['train_start']:>10s} → {rows[-1]['train_end']:>10s}]  "
              f"test [{rows[-1]['test_start']:>10s} → {rows[-1]['test_end']:>10s}]  "
              f"T*={T_star:.3f}  T_h={T_heur:.3f}  "
              f"ECE_star={test_metrics_star['ece']:.4f}  ECE_heur={test_metrics_heur['ece']:.4f}")

        win_start += STEP

    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED_DIR / "calibration_stability_per_window.csv", index=False)

    # Summary statistics
    print(f"\n{'='*72}\n  Summary across {len(out)} rolling windows\n{'='*72}")
    print(f"\n  T* statistics:")
    print(f"    median: {out['T_star'].median():.3f}")
    print(f"    mean:   {out['T_star'].mean():.3f}")
    print(f"    std:    {out['T_star'].std():.3f}")
    print(f"    range:  [{out['T_star'].min():.3f}, {out['T_star'].max():.3f}]")
    cv = out['T_star'].std() / out['T_star'].mean()
    print(f"    CV:     {cv:.3f}  ({'stable' if cv < 0.15 else 'drifting'})")

    print(f"\n  Heuristic T (per-event std median):")
    print(f"    median: {out['T_heur'].median():.3f}")
    print(f"    range:  [{out['T_heur'].min():.3f}, {out['T_heur'].max():.3f}]")

    print(f"\n  ECE on the next-15-events test block:")
    print(f"    Heuristic T: median ECE {out['ece_heur'].median():.4f}, "
          f"range [{out['ece_heur'].min():.4f}, {out['ece_heur'].max():.4f}]")
    print(f"    Optimal T*:  median ECE {out['ece_star'].median():.4f}, "
          f"range [{out['ece_star'].min():.4f}, {out['ece_star'].max():.4f}]")

    n_wins = (out['ece_star'] < out['ece_heur']).sum()
    print(f"    T* beats heuristic on test ECE in {n_wins}/{len(out)} windows")

    print(f"\n  Log-loss on the next-15-events test block:")
    print(f"    Heuristic T: median LL {out['ll_heur'].median():.4f}")
    print(f"    Optimal T*:  median LL {out['ll_star'].median():.4f}")
    n_wins_ll = (out['ll_star'] < out['ll_heur']).sum()
    print(f"    T* beats heuristic on test log-loss in {n_wins_ll}/{len(out)} windows")

    summary = pd.DataFrame([{
        "n_windows": len(out),
        "T_star_median": out['T_star'].median(),
        "T_star_std": out['T_star'].std(),
        "T_star_cv": cv,
        "T_star_range_low": out['T_star'].min(),
        "T_star_range_high": out['T_star'].max(),
        "ECE_T_star_median": out['ece_star'].median(),
        "ECE_T_heur_median": out['ece_heur'].median(),
        "n_T_star_beats_heuristic_ece": int(n_wins),
        "n_T_star_beats_heuristic_ll": int(n_wins_ll),
    }])
    summary.to_csv(PROCESSED_DIR / "calibration_stability_summary.csv", index=False)

    # Optional: quick matplotlib visualisation
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_dir = PROCESSED_DIR / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        x = np.arange(len(out))
        ax = axes[0]
        ax.plot(x, out["T_star"].values, "o-", color="steelblue", label="T* (optimal fit on train)")
        ax.plot(x, out["T_heur"].values, "s--", color="coral", alpha=0.6, label="T_heur (per-event std median)")
        ax.axhline(out["T_star"].median(), color="steelblue", ls=":", lw=1, alpha=0.5,
                    label=f"T* median = {out['T_star'].median():.3f}")
        ax.set_ylabel("Temperature")
        ax.set_title("Calibration parameter stability across rolling windows")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        ax = axes[1]
        ax.plot(x, out["ece_star"].values, "o-", color="steelblue", label="OOS ECE @ T*")
        ax.plot(x, out["ece_heur"].values, "s--", color="coral", alpha=0.6, label="OOS ECE @ heuristic")
        ax.set_ylabel("OOS test-window ECE")
        ax.set_xlabel("Rolling window index (10-event step)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # X-tick labels: show test window date ranges
        if len(out) <= 30:
            xticks = x[::max(1, len(out) // 8)]
            xtick_labels = [out["test_start"].iloc[i] for i in xticks]
            ax.set_xticks(xticks)
            ax.set_xticklabels(xtick_labels, rotation=45, ha="right", fontsize=8)

        plt.tight_layout()
        out_png = plot_dir / "calibration_stability.png"
        plt.savefig(out_png, dpi=120)
        plt.close()
        print(f"\nSaved plot: {out_png}")
    except ImportError:
        pass

    print(f"\nSaved: data/processed/calibration_stability_per_window.csv")
    print(f"Saved: data/processed/calibration_stability_summary.csv")


if __name__ == "__main__":
    main()
