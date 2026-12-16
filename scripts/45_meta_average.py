"""
Script 45 — Meta-average across ensembles.

Average the three top aggregators: simple-average, multistack, orthogonal-best.
Each aggregator collapses the same signal differently; averaging them again
might smooth residual aggregator-specific noise.

Saves:
  data/processed/meta_avg_{task}_preds.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR

EPS = 1e-6


def clip_p(p): return np.clip(p, EPS, 1 - EPS)


INPUTS = {
    "quali": [
        ("avg",        "avg_quali_best_preds.csv",         "pred_prob"),
        ("multistack", "multistack_quali_best_preds.csv",  "pred_prob"),
        ("ortho",      "orthogonal_quali_best_preds.csv",  "pred_prob"),
    ],
    "race": [
        ("avg",        "avg_race_best_preds.csv",         "pred_prob"),
        ("multistack", "multistack_race_best_preds.csv",  "pred_prob"),
        ("ortho",      "orthogonal_race_best_preds.csv",  "pred_prob"),
    ],
}


def load_and_join(task: str) -> pd.DataFrame:
    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    base = None
    for tag, fname, prob_col in INPUTS[task]:
        df = pd.read_csv(PROCESSED_DIR / fname)
        keep = merge_keys + [prob_col] + (["target", "y"] if "target" in df.columns or "y" in df.columns else [])
        # filter keep to actual columns
        keep = [c for c in keep if c in df.columns]
        df = df[keep].rename(columns={prob_col: f"p_{tag}"})
        if "target" in df.columns and "y" not in df.columns:
            df = df.rename(columns={"target": "y"})
        if base is None:
            base = df
        else:
            if "y" in df.columns and "y" in base.columns:
                df = df.drop(columns=["y"])
            base = base.merge(df, on=merge_keys, how="inner")
    return base.dropna(subset=["y"])


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for task in ["quali", "race"]:
        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        try:
            df = load_and_join(task)
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
            continue
        cols = [f"p_{tag}" for tag, _, _ in INPUTS[task]]
        avg = clip_p(df[cols].mean(axis=1).values)
        y   = df["y"].astype(int).values
        ll  = log_loss(y, avg)
        acc = accuracy_score(y, (avg >= 0.5).astype(int))
        brier = float(((y - avg) ** 2).mean())

        print(f"  inputs: {cols}")
        print(f"  rows: {len(df)}")
        print(f"  log_loss: {ll:.5f}  brier: {brier:.5f}  acc: {acc:.4f}")

        # also show each input's standalone metrics for context
        for c in cols:
            p = clip_p(df[c].values)
            ll_i = log_loss(y, p)
            print(f"    [{c:13s}] alone: ll={ll_i:.5f}  acc={accuracy_score(y, (p>=0.5).astype(int)):.4f}")

        out = df[["season", "round", "event_name", "team", "driver_a", "driver_b", "y"]].copy()
        out["pred_prob"]  = avg
        out["pred_label"] = (avg >= 0.5).astype(int)
        out.to_csv(PROCESSED_DIR / f"meta_avg_{task}_preds.csv", index=False)


if __name__ == "__main__":
    main()
