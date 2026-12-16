"""
Script 37 — Multi-model stack ensemble.

Stacks N pairwise model probability outputs via L2-regularised logistic
regression on the logits, walk-forward, fit_intercept=False to preserve
pairwise symmetry.

Tries several combinations to find the diversity sweet spot.

Saves:
  data/processed/multistack_{task}_{combo}_preds.csv
  data/processed/multistack_{task}_best_preds.csv
  data/processed/multistack_{task}_ablation.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR
from src.selection import select_best

EPS = 1e-6
MIN_TRAIN_ROWS = 120
STACK_C = 0.3


def clip_p(p): return np.clip(p, EPS, 1 - EPS)
def logit(p):  return np.log(clip_p(p) / (1 - clip_p(p)))


def add_event_index(df):
    events = (df[["season", "round", "event_name"]]
              .drop_duplicates().sort_values(["season", "round", "event_name"])
              .reset_index(drop=True))
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


# Each entry: (tag, file, prob_col)
MODEL_FILES = {
    "quali": {
        "prior":     ("calibrated_pairwise_quali_prior_preds.csv", "calib_prob"),
        "ortho":     ("orthogonal_quali_best_preds.csv",            "pred_prob"),
        "gbm":       ("gbm_quali_best_preds.csv",                   "pred_prob"),
        "elo":       ("elo_pairwise_quali_best_preds.csv",          "pred_prob"),
        "margin":    ("margin_elo_pairwise_quali_best_preds.csv",   "pred_prob"),
        "inter":     ("interaction_quali_best_preds.csv",           "pred_prob"),
    },
    "race": {
        "prior":     ("strict_race_prior_tuned_best_preds.csv",     "calib_prob"),
        "ortho":     ("orthogonal_race_best_preds.csv",             "pred_prob"),
        "gbm":       ("gbm_race_best_preds.csv",                    "pred_prob"),
        "elo":       ("elo_pairwise_race_best_preds.csv",           "pred_prob"),
        "margin":    ("margin_elo_pairwise_race_best_preds.csv",    "pred_prob"),
        "field":     ("field_model_race_best_preds.csv",            "pred_prob"),
        "inter":     ("interaction_race_best_preds.csv",            "pred_prob"),
    },
}


COMBOS = {
    "quali": [
        ["prior", "ortho"],
        ["prior", "ortho", "gbm"],
        ["prior", "ortho", "elo"],
        ["prior", "ortho", "margin"],
        ["prior", "ortho", "elo", "margin"],
        ["prior", "ortho", "gbm", "elo", "margin"],
        ["prior", "ortho", "gbm", "elo", "margin", "inter"],
    ],
    "race": [
        ["prior", "ortho"],
        ["prior", "ortho", "gbm"],
        ["prior", "ortho", "elo"],
        ["prior", "ortho", "field"],
        ["prior", "ortho", "elo", "field"],
        ["prior", "ortho", "gbm", "elo", "margin", "field"],
        ["prior", "ortho", "gbm", "elo", "margin", "field", "inter"],
    ],
}


def load_combo(task: str, tags: list[str]) -> pd.DataFrame:
    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    base = None
    target_kept = False

    for tag in tags:
        fname, prob_col = MODEL_FILES[task][tag]
        path = PROCESSED_DIR / fname
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        keep_cols = merge_keys + [prob_col]
        # find target col
        tgt_col = None
        for c in ["target", "y"]:
            if c in df.columns:
                tgt_col = c
                break
        if tgt_col and not target_kept:
            keep_cols = keep_cols + [tgt_col]
        df = df[keep_cols].rename(columns={prob_col: f"p_{tag}", tgt_col or "_x": "y"})
        if not target_kept and tgt_col is not None:
            target_kept = True
        if base is None:
            base = df
        else:
            base = base.merge(df, on=merge_keys, how="inner")

    base = base.dropna(subset=["y"])
    base["y"] = base["y"].astype(int)
    base = add_event_index(base)
    return base


def walk_forward(df, tags):
    event_ids = sorted(df["event_idx"].dropna().unique())
    preds = []
    coefs = []
    for eid in event_ids:
        train = df[df["event_idx"] < eid]
        test  = df[df["event_idx"] == eid]
        if len(train) < MIN_TRAIN_ROWS or len(test) == 0 or train["y"].nunique() < 2:
            continue
        X_tr = np.column_stack([logit(train[f"p_{t}"].values) for t in tags])
        X_te = np.column_stack([logit(test[f"p_{t}"].values)  for t in tags])
        mdl = LogisticRegression(C=STACK_C, fit_intercept=False, max_iter=2000, solver="lbfgs")
        mdl.fit(X_tr, train["y"].values)
        p = clip_p(mdl.predict_proba(X_te)[:, 1])
        out = test[["season", "round", "event_name", "team", "driver_a", "driver_b", "y"]].copy()
        out["pred_prob"]  = p
        out["pred_label"] = (p >= 0.5).astype(int)
        preds.append(out)
        coefs.append(dict(zip(tags, mdl.coef_[0].tolist())))
    if not preds:
        return None, None, None
    pred_df = pd.concat(preds, ignore_index=True)
    coef_df = pd.DataFrame(coefs)
    y = pred_df["y"].values
    p = pred_df["pred_prob"].values
    return pred_df, coef_df, {
        "rows": len(pred_df),
        "log_loss": round(log_loss(y, p), 5),
        "accuracy": round(accuracy_score(y, pred_df["pred_label"]), 4),
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for task in ["quali", "race"]:
        print(f"\n{'=' * 60}\nTASK: {task.upper()}\n{'=' * 60}")
        results = []
        cands, cmplx = {}, {}

        for tags in COMBOS[task]:
            combo_name = "_".join(tags)
            try:
                df = load_combo(task, tags)
            except FileNotFoundError as e:
                print(f"  SKIP {combo_name}: missing {e}")
                continue

            pred_df, coef_df, metrics = walk_forward(df, tags)
            if pred_df is None:
                print(f"  {combo_name:60s}  SKIP")
                continue
            mean_w = {f"w_{t}": round(coef_df[t].mean(), 3) for t in tags}
            print(f"  [{len(tags):d}] {combo_name:55s}  ll={metrics['log_loss']:.5f}  acc={metrics['accuracy']:.4f}  weights={mean_w}")
            results.append({"task": task, "combo": combo_name, "n_models": len(tags),
                            **metrics, **mean_w})
            pred_df.to_csv(PROCESSED_DIR / f"multistack_{task}_{combo_name}_preds.csv", index=False)
            cands[combo_name] = pred_df
            cmplx[combo_name] = len(tags)

        best_combo_name, sel_scores = select_best(cands, cmplx, label=task)
        if best_combo_name is not None:
            cands[best_combo_name].to_csv(PROCESSED_DIR / f"multistack_{task}_best_preds.csv", index=False)
            print(f"\n  Best: {best_combo_name} (selection log_loss={sel_scores[best_combo_name]:.5f})")
        pd.DataFrame(results).to_csv(PROCESSED_DIR / f"multistack_{task}_ablation.csv", index=False)


if __name__ == "__main__":
    main()
