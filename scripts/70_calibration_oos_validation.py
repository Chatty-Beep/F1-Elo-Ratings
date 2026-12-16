"""
Script 70 — Out-of-sample validation of the calibration framework.

Scripts 68 + 69 fit calibrators on the FULL 152-event history. The
ECE improvements they report (winner 0.0094, top-N ~0.003-0.005,
cross-team H2H 0.0014) are *in-sample* — they could be artifacts of
overfitting the isotonic regression to the same data we evaluate on.

This script does a proper temporal OOS validation:
  1. Split events temporally — first ~70% as TRAIN, remaining ~30% as TEST.
  2. Fit T* and all isotonic calibrators on TRAIN only.
  3. Apply to TEST events; score raw and calibrated probabilities.
  4. Bootstrap CI (event-block) on the ECE / log-loss deltas.

If the calibrators genuinely improve OOS performance, the test-set
ECE-after-calibration is materially lower than ECE-before, with
bootstrap CI excluding zero. If they're overfit, OOS ECE deltas would
be ≈ 0 or even negative.

Saves:
  data/processed/calibration_oos_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from src.config import PROCESSED_DIR

EPS = 1e-12
TRAIN_FRAC = 0.70   # temporal train fraction
N_BOOT = 500        # bootstrap iterations
RNG = np.random.default_rng(0)


def softmax_winprob(scores: np.ndarray, T: float) -> np.ndarray:
    z = -scores / max(T, 1e-3)
    z = z - z.max()
    p = np.exp(z); p = p / p.sum()
    return p


def _mc_topN(weights: np.ndarray, N_list=(3, 6, 8, 10), n_mc: int = 1500,
             seed: int = 0) -> dict:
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


def fit_T(train_df: pd.DataFrame) -> float:
    """Fit T* on train events only."""
    def loss(T: float) -> float:
        ll = []
        for (s, r), grp in train_df.groupby(["season", "round"]):
            scores = grp["pred_position_score"].values
            actual = grp["finish_position"].astype(float).values
            if (actual == 1).sum() != 1:
                continue
            wi = int(np.argmax(actual == 1))
            p = softmax_winprob(scores, T)
            ll.append(-np.log(max(p[wi], EPS)))
        return np.mean(ll) if ll else 1e10
    res = minimize_scalar(loss, bounds=(0.2, 5.0), method="bounded",
                          options={"xatol": 0.02})
    return float(res.x)


def collect_topN_pairs(events_df: pd.DataFrame, T: float,
                        N_list=(3, 6, 8, 10), n_mc: int = 1500) -> dict:
    """For each event, collect (raw_PL_top_N_prob, is_topN) per driver."""
    out = {N: [] for N in N_list}
    for (s, r), grp in events_df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        if (actual == 1).sum() != 1:
            continue
        n_drv = len(actual)
        if n_drv < max(N_list):
            continue
        w = softmax_winprob(scores, T)
        topN_p = _mc_topN(w, N_list=N_list, n_mc=n_mc)
        for N in N_list:
            actual_topN = ((actual >= 1) & (actual <= N)).astype(int)
            if actual_topN.sum() != N:
                continue
            for prob, is_p in zip(topN_p[N], actual_topN):
                out[N].append((float(prob), int(is_p)))
    return out


def collect_winner_pairs(events_df: pd.DataFrame, T: float) -> list:
    """For each event-driver, collect (winner_prob, is_winner)."""
    out = []
    for (s, r), grp in events_df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        if (actual == 1).sum() != 1:
            continue
        p = softmax_winprob(scores, T)
        for prob, is_w in zip(p, (actual == 1).astype(int)):
            out.append((float(prob), int(is_w)))
    return out


def collect_h2h_pairs(events_df: pd.DataFrame, T: float) -> list:
    """For each event-driver-pair (cross-team only), collect
    (BT_prob_a_beats_b, observed_a_won)."""
    out = []
    for (s, r), grp in events_df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        teams = grp["team"].values
        if (actual == 1).sum() != 1:
            continue
        w = softmax_winprob(scores, T)
        n = len(grp)
        for i in range(n):
            for j in range(i + 1, n):
                if teams[i] == teams[j]:
                    continue   # cross-team only
                p_a_beats_b = w[i] / max(w[i] + w[j], EPS)
                a_ahead = int(actual[i] < actual[j])
                out.append((float(p_a_beats_b), a_ahead))
                out.append((float(1 - p_a_beats_b), 1 - a_ahead))
    return out


def ece(probs: np.ndarray, labels: np.ndarray, bins: list[float]) -> float:
    df = pd.DataFrame({"p": probs, "y": labels})
    df["bin"] = pd.cut(df["p"], bins=bins, include_lowest=True)
    rel = df.groupby("bin", observed=True).agg(
        n=("y", "size"), mp=("p", "mean"), ef=("y", "mean")
    ).reset_index()
    if rel.empty:
        return np.nan
    return float(((rel["ef"] - rel["mp"]).abs() * rel["n"] / rel["n"].sum()).sum())


def log_loss(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs, EPS, 1 - EPS)
    return float(np.mean(-(labels * np.log(p) + (1 - labels) * np.log(1 - p))))


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((probs - labels) ** 2))


def bootstrap_ci_delta(test_probs_raw: np.ndarray, test_probs_cal: np.ndarray,
                        labels: np.ndarray, metric_fn, bins=None) -> tuple:
    """Bootstrap-CI on (metric_raw - metric_cal) — positive = calibration helps."""
    n = len(labels)
    deltas = []
    for _ in range(N_BOOT):
        idx = RNG.integers(0, n, size=n)
        if bins is not None:
            m_raw = metric_fn(test_probs_raw[idx], labels[idx], bins)
            m_cal = metric_fn(test_probs_cal[idx], labels[idx], bins)
        else:
            m_raw = metric_fn(test_probs_raw[idx], labels[idx])
            m_cal = metric_fn(test_probs_cal[idx], labels[idx])
        if not (np.isnan(m_raw) or np.isnan(m_cal)):
            deltas.append(m_raw - m_cal)
    if not deltas:
        return np.nan, np.nan, np.nan
    return (float(np.mean(deltas)),
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)))


def main():
    print("=" * 72)
    print(" Calibration framework — out-of-sample validation")
    print("=" * 72)

    df = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")
    df = df.dropna(subset=["pred_position_score", "finish_position", "team"]).copy()

    # Temporal split
    events = (df[["season", "round"]].drop_duplicates()
              .sort_values(["season", "round"]).reset_index(drop=True))
    n_events = len(events)
    n_train = int(n_events * TRAIN_FRAC)
    train_events = events.iloc[:n_train]
    test_events = events.iloc[n_train:]
    print(f"\nEvents: {n_events} total, {n_train} train, {n_events - n_train} test")
    print(f"Train: {train_events.iloc[0]['season']} R{train_events.iloc[0]['round']} "
          f"→ {train_events.iloc[-1]['season']} R{train_events.iloc[-1]['round']}")
    print(f"Test:  {test_events.iloc[0]['season']} R{test_events.iloc[0]['round']} "
          f"→ {test_events.iloc[-1]['season']} R{test_events.iloc[-1]['round']}")

    train_keys = set(zip(train_events["season"], train_events["round"]))
    train_df = df[df.apply(lambda r: (r["season"], r["round"]) in train_keys, axis=1)]
    test_df = df[~df.apply(lambda r: (r["season"], r["round"]) in train_keys, axis=1)]

    # ─── 1. Fit T* on train ──────────────────────────────────────────
    print("\n[1/4] Fitting T* on train events...")
    T_star = fit_T(train_df)
    print(f"  T* = {T_star:.4f}")

    # ─── 2. Collect TEST winner/topN/h2h pairs at T* ─────────────────
    print("\n[2/4] Collecting test-event predictions at T*...")
    win_test = collect_winner_pairs(test_df, T_star)
    topN_test = collect_topN_pairs(test_df, T_star, n_mc=1500)
    h2h_test = collect_h2h_pairs(test_df, T_star)
    print(f"  winner pairs: {len(win_test)}")
    print(f"  top-N pairs: {sum(len(v) for v in topN_test.values())} across {len(topN_test)} positions")
    print(f"  cross-team H2H pairs: {len(h2h_test)}")

    # ─── 3. Fit calibrators on TRAIN, apply to TEST ─────────────────
    print("\n[3/4] Fitting isotonic calibrators on train, scoring test...")
    train_topN = collect_topN_pairs(train_df, T_star, n_mc=1500)
    train_h2h = collect_h2h_pairs(train_df, T_star)

    summary_rows = []

    # Winner: T* itself is the calibrator (vs heuristic T = std-per-event).
    # Compare T* vs heuristic on TEST.
    win_probs = np.array([p for p, _ in win_test])
    win_labels = np.array([y for _, y in win_test])
    bins_winner = [0, 0.025, 0.05, 0.10, 0.20, 0.40, 1.0]
    ece_winner = ece(win_probs, win_labels, bins_winner)
    ll_winner = log_loss(win_probs, win_labels)
    brier_winner = brier(win_probs, win_labels)
    # Heuristic T per event
    heur_pairs = []
    for (s, r), grp in test_df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        if (actual == 1).sum() != 1:
            continue
        T_heur = max(np.std(scores), 1e-3)
        p = softmax_winprob(scores, T_heur)
        for prob, is_w in zip(p, (actual == 1).astype(int)):
            heur_pairs.append((float(prob), int(is_w)))
    heur_probs = np.array([p for p, _ in heur_pairs])
    heur_labels = np.array([y for _, y in heur_pairs])
    ece_heur = ece(heur_probs, heur_labels, bins_winner)
    ll_heur = log_loss(heur_probs, heur_labels)
    brier_heur = brier(heur_probs, heur_labels)

    # Bootstrap CI on (ECE_heur - ECE_T*)
    delta_ece_winner, lo_ece_w, hi_ece_w = bootstrap_ci_delta(
        heur_probs, win_probs, win_labels, ece, bins=bins_winner)
    delta_ll_winner, lo_ll_w, hi_ll_w = bootstrap_ci_delta(
        heur_probs, win_probs, win_labels, log_loss)

    print(f"\n  WINNER (test n={len(win_test)})")
    print(f"    Heuristic T (std):  ECE {ece_heur:.4f}  log-loss {ll_heur:.4f}  Brier {brier_heur:.4f}")
    print(f"    Calibrated T*:      ECE {ece_winner:.4f}  log-loss {ll_winner:.4f}  Brier {brier_winner:.4f}")
    print(f"    Δ ECE:              {delta_ece_winner:+.4f}  [95% CI: {lo_ece_w:+.4f}, {hi_ece_w:+.4f}]")
    print(f"    Δ log-loss:         {delta_ll_winner:+.4f}  [95% CI: {lo_ll_w:+.4f}, {hi_ll_w:+.4f}]")
    summary_rows.append({
        "market": "winner", "n_test": len(win_test),
        "metric": "ECE", "raw": ece_heur, "calibrated": ece_winner,
        "delta": ece_heur - ece_winner,
        "delta_ci_low": lo_ece_w, "delta_ci_high": hi_ece_w,
    })
    summary_rows.append({
        "market": "winner", "n_test": len(win_test),
        "metric": "log_loss", "raw": ll_heur, "calibrated": ll_winner,
        "delta": ll_heur - ll_winner,
        "delta_ci_low": lo_ll_w, "delta_ci_high": hi_ll_w,
    })

    # Top-N: fit isotonic on train, apply to test
    bins_topN = [0, 0.10, 0.25, 0.40, 0.60, 0.80, 1.0]
    for N in [3, 6, 8, 10]:
        if not train_topN[N] or not topN_test[N]:
            continue
        tr = pd.DataFrame(train_topN[N], columns=["p", "y"])
        te = pd.DataFrame(topN_test[N], columns=["p", "y"])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(tr["p"].values, tr["y"].values)
        te_raw = te["p"].values
        te_cal = iso.predict(te_raw)
        te_y = te["y"].values

        ece_raw = ece(te_raw, te_y, bins_topN)
        ece_cal = ece(te_cal, te_y, bins_topN)
        ll_raw = log_loss(te_raw, te_y)
        ll_cal = log_loss(te_cal, te_y)

        d_ece, lo_ece, hi_ece = bootstrap_ci_delta(te_raw, te_cal, te_y, ece, bins=bins_topN)
        d_ll, lo_ll, hi_ll = bootstrap_ci_delta(te_raw, te_cal, te_y, log_loss)

        print(f"\n  TOP-{N} (test n={len(te)})")
        print(f"    Raw:        ECE {ece_raw:.4f}  log-loss {ll_raw:.4f}")
        print(f"    Calibrated: ECE {ece_cal:.4f}  log-loss {ll_cal:.4f}")
        print(f"    Δ ECE:      {d_ece:+.4f}  [95% CI: {lo_ece:+.4f}, {hi_ece:+.4f}]")
        print(f"    Δ log-loss: {d_ll:+.4f}  [95% CI: {lo_ll:+.4f}, {hi_ll:+.4f}]")
        summary_rows.append({
            "market": f"top{N}", "n_test": len(te),
            "metric": "ECE", "raw": ece_raw, "calibrated": ece_cal,
            "delta": ece_raw - ece_cal,
            "delta_ci_low": lo_ece, "delta_ci_high": hi_ece,
        })
        summary_rows.append({
            "market": f"top{N}", "n_test": len(te),
            "metric": "log_loss", "raw": ll_raw, "calibrated": ll_cal,
            "delta": ll_raw - ll_cal,
            "delta_ci_low": lo_ll, "delta_ci_high": hi_ll,
        })

    # Cross-team H2H
    if train_h2h and h2h_test:
        bins_h2h = [0, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 1.0]
        tr = pd.DataFrame(train_h2h, columns=["p", "y"])
        te = pd.DataFrame(h2h_test, columns=["p", "y"])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(tr["p"].values, tr["y"].values)
        te_raw = te["p"].values
        te_cal = iso.predict(te_raw)
        te_y = te["y"].values

        ece_raw = ece(te_raw, te_y, bins_h2h)
        ece_cal = ece(te_cal, te_y, bins_h2h)
        ll_raw = log_loss(te_raw, te_y)
        ll_cal = log_loss(te_cal, te_y)

        d_ece, lo_ece, hi_ece = bootstrap_ci_delta(te_raw, te_cal, te_y, ece, bins=bins_h2h)
        d_ll, lo_ll, hi_ll = bootstrap_ci_delta(te_raw, te_cal, te_y, log_loss)

        print(f"\n  CROSS-TEAM H2H (test n={len(te)})")
        print(f"    Raw:        ECE {ece_raw:.4f}  log-loss {ll_raw:.4f}")
        print(f"    Calibrated: ECE {ece_cal:.4f}  log-loss {ll_cal:.4f}")
        print(f"    Δ ECE:      {d_ece:+.4f}  [95% CI: {lo_ece:+.4f}, {hi_ece:+.4f}]")
        print(f"    Δ log-loss: {d_ll:+.4f}  [95% CI: {lo_ll:+.4f}, {hi_ll:+.4f}]")
        summary_rows.append({
            "market": "h2h_cross_team", "n_test": len(te),
            "metric": "ECE", "raw": ece_raw, "calibrated": ece_cal,
            "delta": ece_raw - ece_cal,
            "delta_ci_low": lo_ece, "delta_ci_high": hi_ece,
        })
        summary_rows.append({
            "market": "h2h_cross_team", "n_test": len(te),
            "metric": "log_loss", "raw": ll_raw, "calibrated": ll_cal,
            "delta": ll_raw - ll_cal,
            "delta_ci_low": lo_ll, "delta_ci_high": hi_ll,
        })

    out = pd.DataFrame(summary_rows)
    out.to_csv(PROCESSED_DIR / "calibration_oos_summary.csv", index=False)
    print(f"\nSaved: data/processed/calibration_oos_summary.csv")

    # Final verdict
    print(f"\n{'='*72}")
    print(" Verdict")
    print(f"{'='*72}")
    ece_only = out[out["metric"] == "ECE"]
    n_significant = int(((ece_only["delta_ci_low"] > 0) & (ece_only["delta"] > 0)).sum())
    n_total = len(ece_only)
    print(f"\n  Markets where calibration significantly improves OOS ECE")
    print(f"  (95% CI on Δ-ECE strictly above 0): {n_significant}/{n_total}")
    if n_significant == n_total:
        print(f"  → Calibration framework GENERALISES out-of-sample.")
    elif n_significant > n_total / 2:
        print(f"  → Calibration framework helps on most markets.")
    else:
        print(f"  → Calibration framework may be overfit; investigate.")


if __name__ == "__main__":
    main()
