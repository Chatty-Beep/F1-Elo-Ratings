"""
Script 42 — Simple equal-weight probability average across top models.

The multistack (script 37) learns weights walk-forward, which adds estimation
noise on small training sets. A flat probability-space average has zero
training noise.  Averaging in probability space preserves p(a>b)+p(b>a)=1
because:
   avg_a + avg_b = mean(p_i_a) + mean(p_i_b) = mean(p_i_a + p_i_b) = mean(1) = 1

Tries multiple subsets to find the best combination.

Saves:
  data/processed/avg_{task}_{combo}_preds.csv
  data/processed/avg_{task}_best_preds.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR
from src.selection import select_best

EPS = 1e-6


def clip_p(p): return np.clip(p, EPS, 1 - EPS)


INPUTS = {
    "quali": {
        "prior":  ("calibrated_pairwise_quali_prior_preds.csv", "calib_prob"),
        "ortho":  ("orthogonal_quali_best_preds.csv",            "pred_prob"),
        "margin": ("margin_elo_pairwise_quali_best_preds.csv",   "pred_prob"),
        "elo":    ("elo_pairwise_quali_best_preds.csv",          "pred_prob"),
        "field":  ("field_model_quali_best_preds.csv",           "pred_prob"),
        "gbm":    ("gbm_quali_best_preds.csv",                   "pred_prob"),
    },
    "race": {
        "prior":  ("strict_race_prior_tuned_best_preds.csv",     "calib_prob"),
        "ortho":  ("orthogonal_race_best_preds.csv",             "pred_prob"),
        "margin": ("margin_elo_pairwise_race_best_preds.csv",    "pred_prob"),
        "elo":    ("elo_pairwise_race_best_preds.csv",           "pred_prob"),
        "field":  ("field_model_race_best_preds.csv",            "pred_prob"),
        "gbm":    ("gbm_race_best_preds.csv",                    "pred_prob"),
    },
}


COMBOS = {
    "quali": [
        ["prior", "ortho"],
        ["prior", "margin"],
        ["prior", "ortho", "margin"],
        ["prior", "ortho", "margin", "elo"],
        ["prior", "ortho", "margin", "elo", "field"],
        ["prior", "ortho", "margin", "elo", "field", "gbm"],
    ],
    "race": [
        ["prior", "ortho"],
        ["prior", "ortho", "field"],
        ["prior", "ortho", "field", "margin"],
        ["prior", "ortho", "field", "margin", "elo"],
        ["prior", "ortho", "field", "margin", "elo", "gbm"],
    ],
}


def load_and_join(task: str, tags: list[str]) -> pd.DataFrame:
    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    base = None
    for tag in tags:
        fname, prob_col = INPUTS[task][tag]
        df = pd.read_csv(PROCESSED_DIR / fname)
        keep = merge_keys + [prob_col] + (["target"] if "target" in df.columns else [])
        df = df[keep].rename(columns={prob_col: f"p_{tag}"})
        if "target" in df.columns:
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
        results = []
        cands, cmplx = {}, {}

        for tags in COMBOS[task]:
            try:
                df = load_and_join(task, tags)
            except FileNotFoundError as e:
                print(f"  SKIP {'_'.join(tags)}: {e}")
                continue
            cols = [f"p_{t}" for t in tags]
            avg = clip_p(df[cols].mean(axis=1).values)
            y = df["y"].astype(int).values
            ll = log_loss(y, avg)
            acc = accuracy_score(y, (avg >= 0.5).astype(int))

            combo = "_".join(tags)
            results.append({"task": task, "combo": combo, "n_models": len(tags),
                            "log_loss": round(ll, 5), "accuracy": round(acc, 4),
                            "rows": len(df)})
            print(f"  [{len(tags):d}] {combo:55s}  ll={ll:.5f}  acc={acc:.4f}  n={len(df)}")

            out = df[["season", "round", "event_name", "team", "driver_a", "driver_b", "y"]].copy()
            out["pred_prob"] = avg
            out["pred_label"] = (avg >= 0.5).astype(int)
            out.to_csv(PROCESSED_DIR / f"avg_{task}_{combo}_preds.csv", index=False)

            cands[combo] = out.assign(y=y)
            cmplx[combo] = len(tags)

        best_name, sel_scores = select_best(cands, cmplx, label=task)
        if best_name is not None:
            # Keep `y`: downstream consumers (e.g. scripts/74) read the target from this file.
            best_preds = cands[best_name]
            best_preds.to_csv(PROCESSED_DIR / f"avg_{task}_best_preds.csv", index=False)
            print(f"\n  Best: {best_name}  (selection log_loss={sel_scores[best_name]:.5f})")

        pd.DataFrame(results).to_csv(PROCESSED_DIR / f"avg_{task}_ablation.csv", index=False)


if __name__ == "__main__":
    main()
