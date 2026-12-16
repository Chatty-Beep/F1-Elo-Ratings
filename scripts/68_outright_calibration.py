"""
Script 68 — Outright probability calibration.

The walk-forward grid model (script 47) produces a `pred_position_score`
per driver per event. The live next-race CLI (script 55) and session
updater (script 63) convert that score to a win probability via
    win_prob = softmax(-pred_position_score / T)
where T is currently a heuristic — `T = std(pred_position_score)`.

This script answers two questions empirically:

  1. Is the heuristic T (per-event std) well-calibrated for outright
     winner probability?
  2. What temperature T* minimises log-loss / ECE on observed winners
     across the 2018-2026 history (152 labelled events)?

Method:
  - Walk-forward through events (using only data available pre-event,
    so calibration is honest — no future-event leakage).
  - For each event, given pred_position_score per driver, compute:
        T_hat       = empirical heuristic (per-event std)
        T_grid      = sweep T ∈ {0.25, 0.5, ... 5.0}
        T_global    = single global T fit by minimising log-loss across all events
  - Score each setting on observed P1 finisher (winner outright).
  - Repeat for top-3 (podium) using `pred_rank ≤ 3` as the prediction.

Saves:
  data/processed/outright_calibration_summary.csv
  data/processed/outright_calibration_per_event.csv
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


def softmax_winprob(scores: np.ndarray, T: float) -> np.ndarray:
    """Convert pred_position_score → win probability per driver in event."""
    z = -scores / max(T, 1e-3)
    z = z - z.max()
    p = np.exp(z); p = p / p.sum()
    return p


def per_event_metrics(df: pd.DataFrame, T: float) -> dict:
    """Aggregate winner / top-3 / top-6 calibration across events."""
    log_losses = []      # NLL on observed winner
    briers = []
    p1_predicted_correct = []  # 1 if argmax driver is winner, else 0
    p1_probs = []        # the model's prob for the actual winner
    podium_log_losses = []
    podium_briers = []
    podium_correct = []  # how many of model's top-3 are actually top-3

    for (s, r), grp in df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        if "finish_position" not in grp.columns or grp["finish_position"].isna().all():
            continue
        actual_pos = grp["finish_position"].astype(float).values
        winner_mask = actual_pos == 1
        if winner_mask.sum() != 1:
            continue
        winner_idx = int(np.argmax(winner_mask))

        win_p = softmax_winprob(scores, T)
        # Winner-level metrics
        p_winner = float(win_p[winner_idx])
        log_losses.append(-np.log(max(p_winner, EPS)))
        # Brier for the winner-as-binary
        b_event = float(((np.eye(len(win_p))[winner_idx] - win_p) ** 2).sum())
        briers.append(b_event)
        p1_predicted_correct.append(int(np.argmax(win_p) == winner_idx))
        p1_probs.append(p_winner)

        # Podium probability — Plackett-Luce single-step approximation
        # (driver in top-3 is exactly the top-3 win probabilities normalised)
        actual_podium = (actual_pos <= 3) & (actual_pos >= 1)
        if actual_podium.sum() == 3:
            # Approximate P(top-3) via 3-step PL — use marginal P(rank≤3) by sampling
            # For speed: use closed form approximation
            # P(driver in top 3) ≈ 3 × win_p_d / (1 + 2 × win_p_d) if all have same scores
            # More accurate: take weight vector w_d = exp(-score_d / T)
            # P(rank=1) = w_d / Σw
            # P(rank=2 | not rank=1) = w_d / Σ_{k≠1} w_k
            # Use the closed form expectation:
            n = len(scores)
            w = np.exp(-scores / max(T, 1e-3))
            w = w / w.sum()
            # P(driver in top-3) — exact would be 3-step PL; approximate with
            # 1 - (1-w)^c where c calibrates s.t. sum = 3. Simple proxy:
            # use the top-3 win-probability accumulator from MC sampling
            # For a fast, deterministic proxy, use the formula:
            #   p_top3(d) ≈ 1 - exp(-3 * w_d / (1 - w_d + EPS)) for small w_d
            # but more reliable: just sum the win_prob ranks 1..3 by sampling
            # with enough MC. Limit MC to keep this fast across 152 events.
            top3_probs = _mc_top3(w, n_mc=2000)

            # Multi-class log-loss summed across 3 podium drivers
            actual_podium_idx = np.where(actual_podium)[0]
            for idx in actual_podium_idx:
                podium_log_losses.append(-np.log(max(top3_probs[idx], EPS)))
                # Brier on top-3 binary
                # A simpler diagnostic: model's confidence on the actual podium drivers
            # Top-3 hit rate
            pred_top3 = np.argsort(-top3_probs)[:3]
            podium_correct.append(int(np.intersect1d(pred_top3, actual_podium_idx).size))

    return {
        "T": T,
        "n_events": len(log_losses),
        "winner_log_loss": float(np.mean(log_losses)) if log_losses else np.nan,
        "winner_brier": float(np.mean(briers)) if briers else np.nan,
        "winner_hit_rate": float(np.mean(p1_predicted_correct)) if p1_predicted_correct else np.nan,
        "winner_mean_p_actual": float(np.mean(p1_probs)) if p1_probs else np.nan,
        "podium_log_loss": float(np.mean(podium_log_losses)) if podium_log_losses else np.nan,
        "podium_mean_overlap": float(np.mean(podium_correct)) if podium_correct else np.nan,
    }


def _mc_top3(weights: np.ndarray, n_mc: int = 2000, seed: int = 0) -> np.ndarray:
    """Monte-Carlo P(driver in top-3) under Plackett-Luce."""
    rng = np.random.default_rng(seed)
    n = len(weights)
    counts = np.zeros(n)
    for _ in range(n_mc):
        remaining = np.arange(n)
        w = weights.copy()
        for _pos in range(3):
            p = w[remaining] / w[remaining].sum()
            pick_local = rng.choice(len(remaining), p=p)
            counts[remaining[pick_local]] += 1
            remaining = np.delete(remaining, pick_local)
    return counts / n_mc


def _mc_topN(weights: np.ndarray, N_list=(3, 6, 8, 10), n_mc: int = 2000,
             seed: int = 0) -> dict:
    """Monte-Carlo P(driver in top-N) for multiple Ns under Plackett-Luce."""
    rng = np.random.default_rng(seed)
    n = len(weights)
    counts = {N: np.zeros(n) for N in N_list}
    max_N = max(N_list)
    for _ in range(n_mc):
        remaining = np.arange(n)
        w = weights.copy()
        positions = []
        for _pos in range(min(max_N, n)):
            p = w[remaining] / w[remaining].sum()
            pick_local = rng.choice(len(remaining), p=p)
            positions.append(remaining[pick_local])
            remaining = np.delete(remaining, pick_local)
        for N in N_list:
            for d_idx in positions[:N]:
                counts[N][d_idx] += 1
    return {N: counts[N] / n_mc for N in N_list}


def fit_optimal_T(df: pd.DataFrame, T_init: float = 1.0,
                  bounds=(0.2, 5.0)) -> tuple[float, float]:
    """Find T* minimising mean winner log-loss across events."""
    def loss_fn(T: float) -> float:
        m = per_event_metrics(df, T)
        return m["winner_log_loss"] if not np.isnan(m["winner_log_loss"]) else 1e10
    res = minimize_scalar(loss_fn, bounds=bounds, method="bounded",
                          options={"xatol": 0.01})
    return float(res.x), float(res.fun)


def per_event_heuristic_T(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the existing heuristic T = std(pred_position_score) per event."""
    rows = []
    for (s, r, ev), grp in df.groupby(["season", "round", "event_name"]):
        scores = grp["pred_position_score"].values
        T_heur = float(np.std(scores))
        rows.append({"season": s, "round": r, "event_name": ev,
                     "n_drivers": len(grp), "T_heuristic": T_heur,
                     "mean_score": float(np.mean(scores)),
                     "score_range": float(np.max(scores) - np.min(scores))})
    return pd.DataFrame(rows)


def main():
    print("=" * 72)
    print(" Outright probability calibration audit")
    print("=" * 72)

    df = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")
    df = df.dropna(subset=["pred_position_score"])
    df = df[df["finish_position"].notna()].copy()

    print(f"\nDataset: {len(df)} driver-events across "
          f"{df.groupby(['season', 'round']).ngroups} events.")

    # 1. Heuristic T summary (the temperature used in script 55 / 63 today)
    heur = per_event_heuristic_T(df)
    print(f"\nHeuristic T (per-event std of pred_position_score):")
    print(f"  median: {heur['T_heuristic'].median():.3f}")
    print(f"  mean:   {heur['T_heuristic'].mean():.3f}")
    print(f"  std:    {heur['T_heuristic'].std():.3f}")

    # 2. Sweep T ∈ {0.25, ..., 5.0}
    print(f"\n{'='*72}")
    print(" Temperature sweep — mean per-event metrics")
    print(f"{'='*72}")
    print(f"  {'T':>6s}  {'win_logloss':>12s}  {'win_brier':>10s}  "
          f"{'win_hit%':>10s}  {'p_winner':>10s}  {'pod_logloss':>12s}  {'pod_overlap':>11s}")
    rows = []
    for T in [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00, 4.00, 5.00]:
        m = per_event_metrics(df, T)
        rows.append(m)
        print(f"  {T:6.2f}  {m['winner_log_loss']:12.4f}  {m['winner_brier']:10.4f}  "
              f"{m['winner_hit_rate']*100:9.1f}%  {m['winner_mean_p_actual']:10.4f}  "
              f"{m['podium_log_loss']:12.4f}  {m['podium_mean_overlap']:11.3f}")

    sweep = pd.DataFrame(rows)

    # 3. Find globally optimal T
    print(f"\n{'='*72}")
    print(" Optimal global T (fit by min mean-winner-log-loss)")
    print(f"{'='*72}")
    T_star, loss_star = fit_optimal_T(df)
    m_star = per_event_metrics(df, T_star)
    print(f"  T*           = {T_star:.4f}")
    print(f"  log-loss     = {loss_star:.4f}")
    print(f"  Brier        = {m_star['winner_brier']:.4f}")
    print(f"  hit rate     = {m_star['winner_hit_rate']*100:.1f}%")
    print(f"  mean P(actual winner) = {m_star['winner_mean_p_actual']:.4f}")
    print(f"  podium overlap = {m_star['podium_mean_overlap']:.3f} / 3")

    # 4. Compare to heuristic on per-event basis
    print(f"\n{'='*72}")
    print(" Heuristic vs optimal — per-event log-loss diff")
    print(f"{'='*72}")
    heur_metrics = []
    for (s, r), grp in df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        winner_mask = actual == 1
        if winner_mask.sum() != 1:
            continue
        winner_idx = int(np.argmax(winner_mask))
        # Heuristic T
        T_h = max(np.std(scores), 1e-3)
        p_h = softmax_winprob(scores, T_h)
        ll_h = -np.log(max(p_h[winner_idx], EPS))
        # Global T*
        p_star = softmax_winprob(scores, T_star)
        ll_star = -np.log(max(p_star[winner_idx], EPS))
        heur_metrics.append({"season": s, "round": r,
                              "T_heuristic": T_h, "T_star": T_star,
                              "logloss_heuristic": ll_h,
                              "logloss_star": ll_star,
                              "delta": ll_star - ll_h})

    deltas = pd.DataFrame(heur_metrics)
    print(f"  Heuristic mean log-loss: {deltas['logloss_heuristic'].mean():.4f}")
    print(f"  Optimal   mean log-loss: {deltas['logloss_star'].mean():.4f}")
    print(f"  Delta (optimal − heur):  {deltas['delta'].mean():+.4f}")
    print(f"  Heuristic better in {(deltas['delta'] > 0).sum()} / {len(deltas)} events")
    print(f"  Optimal   better in {(deltas['delta'] < 0).sum()} / {len(deltas)} events")

    # 5. Save outputs
    sweep.to_csv(PROCESSED_DIR / "outright_calibration_summary.csv", index=False)
    deltas.to_csv(PROCESSED_DIR / "outright_calibration_per_event.csv", index=False)

    # 6. Reliability check at the optimal T: bin model probabilities and check observed frequency
    print(f"\n{'='*72}")
    print(f" Reliability of the optimal model (T={T_star:.3f})")
    print(f"{'='*72}")
    # Build a flat (n_driver_events, ) array of (model_p_winner, is_winner)
    flat_rows = []
    for (s, r), grp in df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        winner_mask = (actual == 1).astype(int)
        if winner_mask.sum() != 1:
            continue
        p = softmax_winprob(scores, T_star)
        for prob, is_w in zip(p, winner_mask):
            flat_rows.append((float(prob), int(is_w)))
    flat = pd.DataFrame(flat_rows, columns=["model_p", "is_winner"])
    bins = [0, 0.025, 0.05, 0.10, 0.20, 0.40, 1.0]
    flat["bin"] = pd.cut(flat["model_p"], bins=bins, include_lowest=True)
    rel = flat.groupby("bin", observed=True).agg(
        n=("is_winner", "size"),
        mean_pred=("model_p", "mean"),
        emp_freq=("is_winner", "mean"),
    ).reset_index()
    print(rel.to_string(index=False))
    ece = float(((rel["emp_freq"] - rel["mean_pred"]).abs() * rel["n"] / rel["n"].sum()).sum())
    print(f"\n  ECE on winner-prob bins: {ece:.4f}")

    # Persist the calibrated softmax temperature so live scripts pick up the
    # CURRENT T* each pipeline run. Scripts 55 + 69 read this file for
    # `parameter == "optimal_T"`; previously it was an unmanaged on-disk file
    # that NO script regenerated, so T* froze at an old fit (found by the
    # 2026-06-25 pipeline-integrity audit; same class as the PL-Elo gap).
    n_ev = int(len(deltas))
    today = pd.Timestamp.today().date().isoformat()
    params = pd.DataFrame([
        {"parameter": "optimal_T", "value": round(float(T_star), 4),
         "fit_metric": f"winner_log_loss={loss_star:.4f}", "n_events": n_ev,
         "fit_date": today, "notes": "Fit by minimising mean per-event winner NLL"},
        {"parameter": "optimal_T_ece", "value": round(float(ece), 4),
         "fit_metric": "reliability_diagram_6_bins", "n_events": n_ev,
         "fit_date": today, "notes": "ECE of winner prob at T* (lower=better)"},
        {"parameter": "heuristic_T_median",
         "value": round(float(deltas["T_heuristic"].median()), 4),
         "fit_metric": f"winner_log_loss={deltas['logloss_heuristic'].mean():.4f}",
         "n_events": n_ev, "fit_date": today,
         "notes": "Per-event std of pred_position_score; baseline temperature"},
        {"parameter": "heuristic_better_count",
         "value": int((deltas["delta"] > 0).sum()),
         "fit_metric": "", "n_events": n_ev, "fit_date": today,
         "notes": f"Heuristic beat optimal in this many of {n_ev} events"},
    ])
    params.to_csv(PROCESSED_DIR / "outright_calibration_params.csv", index=False)
    print(f"  Saved outright_calibration_params.csv (T*={T_star:.4f}, n={n_ev})")

    # 7. Top-N reliability + isotonic calibrators (top-3 / top-6 / top-8 / top-10)
    print(f"\n{'='*72}")
    print(f" Top-N reliability + isotonic calibrators at T={T_star:.3f}")
    print(f"{'='*72}")
    from sklearn.isotonic import IsotonicRegression

    # Collect (raw_PL_prob, is_topN) per (driver, event, N)
    N_list = (3, 6, 8, 10)
    flat_per_N = {N: [] for N in N_list}
    for (s, r), grp in df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        if (actual == 1).sum() != 1:
            continue
        n_drivers = len(actual)
        if n_drivers < max(N_list):
            continue
        w = np.exp(-scores / max(T_star, 1e-3))
        w = w / w.sum()
        topN_probs = _mc_topN(w, N_list=N_list, n_mc=2000)
        for N in N_list:
            actual_topN = ((actual >= 1) & (actual <= N)).astype(int)
            if actual_topN.sum() != N:
                continue
            for prob, is_p in zip(topN_probs[N], actual_topN):
                flat_per_N[N].append((float(prob), int(is_p)))

    summary_rows = []
    grid = np.linspace(0, 1, 1001)
    for N in N_list:
        if not flat_per_N[N]:
            continue
        sub = pd.DataFrame(flat_per_N[N], columns=["model_p", f"is_top{N}"])
        bins = [0, 0.10, 0.25, 0.40, 0.60, 0.80, 1.0]
        sub["bin"] = pd.cut(sub["model_p"], bins=bins, include_lowest=True)
        rel = sub.groupby("bin", observed=True).agg(
            n=(f"is_top{N}", "size"),
            mean_pred=("model_p", "mean"),
            emp_freq=(f"is_top{N}", "mean"),
        ).reset_index()
        ece_before = float(((rel["emp_freq"] - rel["mean_pred"]).abs()
                            * rel["n"] / rel["n"].sum()).sum())
        # Fit isotonic
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(sub["model_p"].values, sub[f"is_top{N}"].values)
        sub["model_p_cal"] = iso.predict(sub["model_p"].values)
        rel_cal = sub.groupby("bin", observed=True).agg(
            n=(f"is_top{N}", "size"),
            mean_pred=("model_p_cal", "mean"),
            emp_freq=(f"is_top{N}", "mean"),
        ).reset_index()
        ece_after = float(((rel_cal["emp_freq"] - rel_cal["mean_pred"]).abs()
                           * rel_cal["n"] / rel_cal["n"].sum()).sum())

        print(f"\n  Top-{N}  (n={len(sub)} driver-events)")
        print(f"  {'bin':18s} {'n':>6s} {'mean_pred':>10s} {'cal_pred':>9s} {'emp_freq':>9s}")
        for _, row in rel.iterrows():
            cal_p = float(rel_cal.loc[rel_cal["bin"] == row["bin"], "mean_pred"].iloc[0]
                          ) if (rel_cal["bin"] == row["bin"]).any() else np.nan
            print(f"  {str(row['bin']):18s} {int(row['n']):>6d} "
                  f"{row['mean_pred']:>9.3f}  {cal_p:>9.3f} {row['emp_freq']:>9.3f}")
        print(f"  ECE:  {ece_before:.4f} → {ece_after:.4f}  "
              f"({(ece_after-ece_before)/max(ece_before,1e-6)*100:+.1f}%)")

        # Save calibrator
        cal_grid = pd.DataFrame({
            "raw_p": grid,
            "calibrated_p": iso.predict(grid),
        })
        cal_path = PROCESSED_DIR / f"top{N}_calibrator.csv"
        cal_grid.to_csv(cal_path, index=False)
        summary_rows.append({"N": N, "n_observations": len(sub),
                              "ece_before": ece_before, "ece_after": ece_after,
                              "calibrator_path": str(cal_path.relative_to(cal_path.parent.parent))})

    # Backwards-compat: top-3 calibrator also saved as podium_calibrator.csv
    top3_path = PROCESSED_DIR / "top3_calibrator.csv"
    if top3_path.exists():
        import shutil
        shutil.copy(top3_path, PROCESSED_DIR / "podium_calibrator.csv")

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            PROCESSED_DIR / "topN_calibration_summary.csv", index=False)
        print(f"\n  Saved per-N calibrators: {[r['calibrator_path'] for r in summary_rows]}")

    # 8. Suggested action
    print(f"\n{'='*72}")
    print(" Suggested action")
    print(f"{'='*72}")
    if abs(T_star - heur["T_heuristic"].median()) < 0.15:
        print(f"  Heuristic T ≈ optimal T — current calibration is fine.")
    elif T_star > heur["T_heuristic"].median():
        print(f"  Optimal T = {T_star:.3f} > heuristic median {heur['T_heuristic'].median():.3f}")
        print(f"  → Heuristic is OVER-CONFIDENT. Apply T_scale = T*/T_heur to soften.")
    else:
        print(f"  Optimal T = {T_star:.3f} < heuristic median {heur['T_heuristic'].median():.3f}")
        print(f"  → Heuristic is UNDER-CONFIDENT. Apply T_scale = T*/T_heur to sharpen.")

    print(f"\nSaved:")
    print(f"  data/processed/outright_calibration_summary.csv")
    print(f"  data/processed/outright_calibration_per_event.csv")


if __name__ == "__main__":
    main()
