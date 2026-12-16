"""
Script 73 — Decompose the 2026 out-of-sample degradation.

2026 is the first season under a major regulation reset (new car/PU
formula, new teams, rookie influx). The OOS evaluation (script 53) shows
2026 pairwise/grid metrics markedly worse than 2025. This script asks
*why* and *whether the signal is genuinely gone or just noisier*:

  1. Per-event 2026 race & quali log-loss / accuracy / brier (which
     events are hardest?).
  2. Split 2026 R1-3 (already validated) vs R4-7 (newly ingested).
  3. Calibration (ECE + reliability bins) on 2026 vs 2025 — is the
     degradation miscalibration (overconfidence) or loss of
     discrimination (wrong direction)?
  4. New-vs-returning attribution — are errors concentrated on pairs
     involving drivers/teams that did not exist pre-2026?
  5. Confidence-stratified accuracy — when the model is confident, is it
     still right on 2026?

Read-only; saves data/processed/oos_2026_decomposition.csv and prints a
report. Pure diagnostics — does not touch any model.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score, brier_score_loss

from src.config import PROCESSED_DIR

EPS = 1e-9


def load_pairwise(fname):
    df = pd.read_csv(PROCESSED_DIR / fname)
    # Dedupe to one row per matchup (driver_a < driver_b), matching script 53.
    df = df[df["driver_a"] < df["driver_b"]].copy()
    df = df.dropna(subset=["pred_prob", "y"])
    df["y"] = df["y"].astype(int)
    df["p"] = np.clip(df["pred_prob"].values, EPS, 1 - EPS)
    return df


def metrics(sub):
    if len(sub) == 0:
        return dict(n=0, ll=np.nan, brier=np.nan, acc=np.nan)
    y = sub["y"].values
    p = sub["p"].values
    return dict(
        n=len(sub),
        ll=float(log_loss(y, p, labels=[0, 1])),
        brier=float(brier_score_loss(y, p)),
        acc=float(accuracy_score(y, (p >= 0.5).astype(int))),
    )


def ece(sub, n_bins=10):
    """Expected calibration error on the pairwise probability.
    Folds each row so the predicted prob is for the *realised* label's
    direction is NOT done — instead we treat p as P(y=1) directly."""
    if len(sub) == 0:
        return np.nan
    y = sub["y"].values
    p = sub["p"].values
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        conf = p[m].mean()
        acc = y[m].mean()
        e += (m.sum() / len(p)) * abs(conf - acc)
    return float(e)


def report_block(title, df, seasons_rounds):
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    rows = []
    for label, mask in seasons_rounds:
        sub = df[mask]
        m = metrics(sub)
        m["ece"] = ece(sub)
        m["slice"] = label
        rows.append(m)
        print(f"  {label:24s} n={m['n']:4d}  ll={m['ll']:.4f}  "
              f"brier={m['brier']:.4f}  acc={m['acc']:.4f}  ece={m['ece']:.4f}")
    return rows


def main():
    race = load_pairwise("avg_race_best_preds.csv")
    quali = load_pairwise("avg_quali_best_preds.csv")

    out_rows = []

    for task, df in [("race", race), ("quali", quali)]:
        # ---- Season / split slices ----
        max_r26 = int(df.loc[df["season"] == 2026, "round"].max())
        slices = [
            ("2025 (all)",      df["season"] == 2025),
            ("2026 R1-3 (old)", (df["season"] == 2026) & (df["round"] <= 3)),
            (f"2026 R4-{max_r26} (new)", (df["season"] == 2026) & (df["round"] >= 4)),
            ("2026 (all)",      df["season"] == 2026),
        ]
        rows = report_block(f"{task.upper()} — season/split metrics", df, slices)
        for r in rows:
            r["task"] = task
            r["analysis"] = "season_split"
            out_rows.append(r)

        # ---- Per-event 2026 ----
        print(f"\n  --- {task.upper()} per-event 2026 ---")
        ev2026 = df[df["season"] == 2026]
        for (rnd, ev), g in ev2026.groupby(["round", "event_name"]):
            m = metrics(g)
            print(f"    R{int(rnd):<2d} {str(ev)[:26]:26s} n={m['n']:3d}  "
                  f"ll={m['ll']:.4f}  acc={m['acc']:.4f}")
            out_rows.append({**m, "task": task, "analysis": "per_event_2026",
                             "slice": f"R{int(rnd)} {ev}"})

        # ---- Confidence-stratified accuracy (discrimination) ----
        print(f"\n  --- {task.upper()} confidence-stratified accuracy ---")
        for label, lo, hi in [("uncertain |p-.5|<=.1", 0.0, 0.1),
                              ("moderate .1-.25",       0.1, 0.25),
                              ("confident >.25",        0.25, 0.51)]:
            for season_lbl, season in [("2025", 2025), ("2026", 2026)]:
                s = df[df["season"] == season].copy()
                conf = (s["p"] - 0.5).abs()
                m_mask = (conf > lo) & (conf <= hi)
                sub = s[m_mask]
                if len(sub) == 0:
                    continue
                # When confident, does the model pick the right side?
                pred = (sub["p"] >= 0.5).astype(int)
                acc = accuracy_score(sub["y"].values, pred.values)
                print(f"    {season_lbl}  {label:22s} n={len(sub):4d}  acc={acc:.4f}")
                out_rows.append({"task": task, "analysis": "confidence_strat",
                                 "slice": f"{season_lbl} {label}", "n": len(sub),
                                 "acc": float(acc), "ll": np.nan,
                                 "brier": np.nan, "ece": np.nan})

    # ---- New-vs-returning driver attribution (race task) ----
    print(f"\n{'='*70}\nNEW vs RETURNING driver attribution\n{'='*70}")
    # Drivers/teams seen in 2018-2025 (across both pred files for coverage)
    hist = pd.concat([race, quali], ignore_index=True)
    pre2026 = hist[hist["season"] < 2026]
    seen_drivers = set(pre2026["driver_a"]).union(set(pre2026["driver_b"]))
    seen_teams = set(pre2026["team"].dropna())
    print(f"  drivers seen pre-2026: {len(seen_drivers)}; teams: {len(seen_teams)}")

    for task, df in [("race", race), ("quali", quali)]:
        s = df[df["season"] == 2026].copy()
        new_driver = (~s["driver_a"].isin(seen_drivers)) | (~s["driver_b"].isin(seen_drivers))
        new_team = ~s["team"].isin(seen_teams)
        involves_new = new_driver | new_team
        for label, mask in [("pair w/ NEW driver/team", involves_new),
                            ("pair all RETURNING",      ~involves_new)]:
            sub = s[mask]
            m = metrics(sub)
            print(f"  {task} {label:26s} n={m['n']:3d}  ll={m['ll']:.4f}  acc={m['acc']:.4f}")
            out_rows.append({**m, "task": task, "analysis": "new_vs_returning",
                             "slice": label})
        # Name the new drivers/teams present in 2026
        nd = (set(s["driver_a"]).union(set(s["driver_b"]))) - seen_drivers
        nt = set(s["team"].dropna()) - seen_teams
        if nd or nt:
            print(f"    [{task}] new drivers in 2026: {sorted(nd)}")
            print(f"    [{task}] new teams in 2026:   {sorted(nt)}")

    pd.DataFrame(out_rows).to_csv(PROCESSED_DIR / "oos_2026_decomposition.csv", index=False)
    print(f"\nSaved: {PROCESSED_DIR / 'oos_2026_decomposition.csv'}")


if __name__ == "__main__":
    main()
