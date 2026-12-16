"""
Script 71 — Platt-scaling vs isotonic calibration head-to-head.

Script 70 found that isotonic top-3 calibrator improves OOS ECE
significantly (+0.0162 [+0.002, +0.029]) but slightly HURTS OOS log-loss
(−0.0154 [−0.090, +0.021]). This is a known artifact of isotonic
regression over-fitting at the extremes.

Platt scaling fits a 2-parameter logistic transform:
    p_cal = sigmoid(a + b · logit(p_raw))
which has many fewer degrees of freedom and tends to generalise
better at the tails — at the cost of less flexibility in the middle.

This script does the same 70/30 temporal split as script 70, but fits
BOTH calibrators on train and compares them on test. Whichever has the
better OOS log-loss wins for that market.

Saves:
  data/processed/calibrator_method_choice.csv
  data/processed/top{N}_calibrator.csv  (overwrites with winning method)
  data/processed/h2h_cross_team_calibrator.csv  (likewise)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.config import PROCESSED_DIR

EPS = 1e-12
TRAIN_FRAC = 0.70
N_BOOT = 500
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


def collect_topN_pairs(events_df, T, N_list=(3, 6, 8, 10), n_mc=1500):
    out = {N: [] for N in N_list}
    for (s, r), grp in events_df.groupby(["season", "round"]):
        scores = grp["pred_position_score"].values
        actual = grp["finish_position"].astype(float).values
        if (actual == 1).sum() != 1:
            continue
        if len(actual) < max(N_list):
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


def collect_h2h_pairs(events_df, T):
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
                    continue
                p_a_beats_b = w[i] / max(w[i] + w[j], EPS)
                a_ahead = int(actual[i] < actual[j])
                out.append((float(p_a_beats_b), a_ahead))
                out.append((float(1 - p_a_beats_b), 1 - a_ahead))
    return out


def fit_platt(probs: np.ndarray, labels: np.ndarray) -> callable:
    """Fit Platt logistic on (logit(p), y). Returns a callable for new probs."""
    p = np.clip(probs, EPS, 1 - EPS)
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(logits, labels)
    a = float(lr.intercept_[0])
    b = float(lr.coef_[0, 0])

    def predict(new_probs):
        np_clip = np.clip(new_probs, EPS, 1 - EPS)
        new_logits = np.log(np_clip / (1 - np_clip))
        return 1.0 / (1.0 + np.exp(-(a + b * new_logits)))
    predict.params = (a, b)
    return predict


def fit_isotonic(probs: np.ndarray, labels: np.ndarray):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(probs, labels)
    return iso.predict


def ece(probs, labels, bins):
    df = pd.DataFrame({"p": probs, "y": labels})
    df["bin"] = pd.cut(df["p"], bins=bins, include_lowest=True)
    rel = df.groupby("bin", observed=True).agg(
        n=("y", "size"), mp=("p", "mean"), ef=("y", "mean")
    ).reset_index()
    if rel.empty:
        return np.nan
    return float(((rel["ef"] - rel["mp"]).abs() * rel["n"] / rel["n"].sum()).sum())


def log_loss(probs, labels):
    p = np.clip(probs, EPS, 1 - EPS)
    return float(np.mean(-(labels * np.log(p) + (1 - labels) * np.log(1 - p))))


def main():
    print("=" * 72)
    print(" Calibrator method choice — isotonic vs Platt (OOS-validated)")
    print("=" * 72)

    df = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")
    df = df.dropna(subset=["pred_position_score", "finish_position", "team"]).copy()
    events = (df[["season", "round"]].drop_duplicates()
              .sort_values(["season", "round"]).reset_index(drop=True))
    n_events = len(events)
    n_train = int(n_events * TRAIN_FRAC)
    train_keys = set(zip(events.iloc[:n_train]["season"],
                          events.iloc[:n_train]["round"]))
    train_df = df[df.apply(lambda r: (r["season"], r["round"]) in train_keys, axis=1)]
    test_df = df[~df.apply(lambda r: (r["season"], r["round"]) in train_keys, axis=1)]

    T_star = fit_T(train_df)
    print(f"\nT* (train-only fit) = {T_star:.4f}")

    train_topN = collect_topN_pairs(train_df, T_star, n_mc=1500)
    test_topN = collect_topN_pairs(test_df, T_star, n_mc=1500)
    train_h2h = collect_h2h_pairs(train_df, T_star)
    test_h2h = collect_h2h_pairs(test_df, T_star)

    bins_topN = [0, 0.10, 0.25, 0.40, 0.60, 0.80, 1.0]
    bins_h2h = [0, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 1.0]

    rows = []
    print(f"\n{'='*72}\n  Top-N markets — isotonic vs Platt\n{'='*72}")
    for N in [3, 6, 8, 10]:
        if not train_topN[N] or not test_topN[N]:
            continue
        tr = pd.DataFrame(train_topN[N], columns=["p", "y"])
        te = pd.DataFrame(test_topN[N], columns=["p", "y"])

        iso_predict = fit_isotonic(tr["p"].values, tr["y"].values)
        platt_predict = fit_platt(tr["p"].values, tr["y"].values)

        te_iso = iso_predict(te["p"].values)
        te_platt = platt_predict(te["p"].values)

        ece_raw = ece(te["p"].values, te["y"].values, bins_topN)
        ece_iso = ece(te_iso, te["y"].values, bins_topN)
        ece_platt = ece(te_platt, te["y"].values, bins_topN)
        ll_raw = log_loss(te["p"].values, te["y"].values)
        ll_iso = log_loss(te_iso, te["y"].values)
        ll_platt = log_loss(te_platt, te["y"].values)

        # Pick winner by log-loss (proper scoring rule)
        winner = "isotonic" if ll_iso < ll_platt else "platt"
        print(f"\n  Top-{N}  (test n={len(te)})")
        print(f"    Raw:        ECE {ece_raw:.4f}  log-loss {ll_raw:.4f}")
        print(f"    Isotonic:   ECE {ece_iso:.4f}  log-loss {ll_iso:.4f}")
        print(f"    Platt:      ECE {ece_platt:.4f}  log-loss {ll_platt:.4f}  "
              f"(a={platt_predict.params[0]:+.3f}, b={platt_predict.params[1]:+.3f})")
        print(f"    Winner (by OOS log-loss): {winner.upper()}")

        rows.append({"market": f"top{N}", "n_test": len(te),
                     "ece_raw": ece_raw, "ll_raw": ll_raw,
                     "ece_iso": ece_iso, "ll_iso": ll_iso,
                     "ece_platt": ece_platt, "ll_platt": ll_platt,
                     "winner": winner})

        # Save the winning calibrator (refit on FULL data, not train-only,
        # for production use)
        full_pairs = train_topN[N] + test_topN[N]
        full_df = pd.DataFrame(full_pairs, columns=["p", "y"])
        if winner == "isotonic":
            iso_full = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            iso_full.fit(full_df["p"].values, full_df["y"].values)
            grid = np.linspace(0, 1, 1001)
            cal_grid = pd.DataFrame({"raw_p": grid, "calibrated_p": iso_full.predict(grid),
                                      "method": "isotonic"})
        else:
            pl_full = fit_platt(full_df["p"].values, full_df["y"].values)
            grid = np.linspace(0, 1, 1001)
            cal_grid = pd.DataFrame({"raw_p": grid, "calibrated_p": pl_full(grid),
                                      "method": "platt"})
        cal_grid.to_csv(PROCESSED_DIR / f"top{N}_calibrator.csv", index=False)

    # Cross-team H2H
    print(f"\n{'='*72}\n  Cross-team H2H — isotonic vs Platt\n{'='*72}")
    if train_h2h and test_h2h:
        tr = pd.DataFrame(train_h2h, columns=["p", "y"])
        te = pd.DataFrame(test_h2h, columns=["p", "y"])
        iso_predict = fit_isotonic(tr["p"].values, tr["y"].values)
        platt_predict = fit_platt(tr["p"].values, tr["y"].values)
        te_iso = iso_predict(te["p"].values)
        te_platt = platt_predict(te["p"].values)
        ece_raw = ece(te["p"].values, te["y"].values, bins_h2h)
        ece_iso = ece(te_iso, te["y"].values, bins_h2h)
        ece_platt = ece(te_platt, te["y"].values, bins_h2h)
        ll_raw = log_loss(te["p"].values, te["y"].values)
        ll_iso = log_loss(te_iso, te["y"].values)
        ll_platt = log_loss(te_platt, te["y"].values)
        winner = "isotonic" if ll_iso < ll_platt else "platt"
        print(f"\n  H2H cross-team  (test n={len(te)})")
        print(f"    Raw:        ECE {ece_raw:.4f}  log-loss {ll_raw:.4f}")
        print(f"    Isotonic:   ECE {ece_iso:.4f}  log-loss {ll_iso:.4f}")
        print(f"    Platt:      ECE {ece_platt:.4f}  log-loss {ll_platt:.4f}  "
              f"(a={platt_predict.params[0]:+.3f}, b={platt_predict.params[1]:+.3f})")
        print(f"    Winner (by OOS log-loss): {winner.upper()}")
        rows.append({"market": "h2h_cross_team", "n_test": len(te),
                     "ece_raw": ece_raw, "ll_raw": ll_raw,
                     "ece_iso": ece_iso, "ll_iso": ll_iso,
                     "ece_platt": ece_platt, "ll_platt": ll_platt,
                     "winner": winner})

        full_pairs = train_h2h + test_h2h
        full_df = pd.DataFrame(full_pairs, columns=["p", "y"])
        if winner == "isotonic":
            iso_full = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            iso_full.fit(full_df["p"].values, full_df["y"].values)
            grid = np.linspace(0, 1, 1001)
            cal_grid = pd.DataFrame({"raw_p": grid, "calibrated_p": iso_full.predict(grid),
                                      "method": "isotonic"})
        else:
            pl_full = fit_platt(full_df["p"].values, full_df["y"].values)
            grid = np.linspace(0, 1, 1001)
            cal_grid = pd.DataFrame({"raw_p": grid, "calibrated_p": pl_full(grid),
                                      "method": "platt"})
        cal_grid.to_csv(PROCESSED_DIR / "h2h_cross_team_calibrator.csv", index=False)

    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED_DIR / "calibrator_method_choice.csv", index=False)

    # Final summary
    print(f"\n{'='*72}\n  Final method choice per market\n{'='*72}")
    print(out[["market", "n_test", "ll_raw", "ll_iso", "ll_platt", "winner"]].to_string(index=False))
    n_platt = (out["winner"] == "platt").sum()
    n_iso = (out["winner"] == "isotonic").sum()
    print(f"\n  Isotonic wins: {n_iso}")
    print(f"  Platt wins:    {n_platt}")
    print(f"\nSaved: data/processed/calibrator_method_choice.csv")
    print(f"All calibrator files have been overwritten with the OOS-best method.")


if __name__ == "__main__":
    main()
