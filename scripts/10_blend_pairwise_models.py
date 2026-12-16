import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR
from src.evaluation.missing_members import report_missing_members


WEIGHT_GRID = np.linspace(0.0, 1.0, 21)  # 0.00, 0.05, ..., 1.00


def add_event_index(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round", "event_name"]]
        .drop_duplicates()
        .sort_values(["season", "round", "event_name"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


def load_and_merge(task: str) -> pd.DataFrame:
    if task == "quali":
        base_path = PROCESSED_DIR / "pairwise_quali_priors_preds.csv"
        cond_path = PROCESSED_DIR / "pairwise_quali_conditioned_preds.csv"
    elif task == "race":
        base_path = PROCESSED_DIR / "pairwise_race_priors_preds.csv"
        cond_path = PROCESSED_DIR / "pairwise_race_conditioned_preds.csv"
    else:
        raise ValueError("task must be 'quali' or 'race'")

    base = pd.read_csv(base_path)
    cond = pd.read_csv(cond_path)

    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]

    base = base.rename(columns={
        "target": "y",
        "pred_prob": "base_prob",
        "pred_label": "base_label",
    })
    cond = cond.rename(columns={
        "target": "y_cond",
        "pred_prob": "cond_prob",
        "pred_label": "cond_label",
    })

    # Report (never silently drop) events where one member has no prediction,
    # e.g. stage 09 abstains on a circuit with no track profile.
    report_missing_members({"base": base, "conditioned": cond}, f"blend {task}", merge_keys)

    df = base.merge(cond, on=merge_keys, how="inner")

    # sanity: same target
    if not (df["y"] == df["y_cond"]).all():
        raise ValueError(f"Target mismatch when merging {task} predictions.")

    df = df.drop(columns=["y_cond"])
    df = add_event_index(df)

    return df


def choose_best_weight(train_df: pd.DataFrame, target_col: str = "y") -> float:
    y = train_df[target_col].values
    best_w = None
    best_loss = np.inf

    for w in WEIGHT_GRID:
        p = w * train_df["base_prob"].values + (1 - w) * train_df["cond_prob"].values
        p = np.clip(p, 1e-6, 1 - 1e-6)
        loss = log_loss(y, p)

        if loss < best_loss:
            best_loss = loss
            best_w = w

    return float(best_w)


def walk_forward_blend(df: pd.DataFrame, min_train_rows: int = 80):
    event_ids = sorted(df["event_idx"].dropna().unique())
    preds = []
    chosen_weights = []

    for event_idx in event_ids:
        train_df = df[df["event_idx"] < event_idx].copy()
        test_df = df[df["event_idx"] == event_idx].copy()

        if len(train_df) < min_train_rows or len(test_df) == 0:
            continue

        w = choose_best_weight(train_df, target_col="y")
        chosen_weights.append({
            "event_idx": int(event_idx),
            "season": int(test_df["season"].iloc[0]),
            "round": int(test_df["round"].iloc[0]),
            "event_name": test_df["event_name"].iloc[0],
            "weight_on_base_model": w,
            "weight_on_conditioned_model": 1.0 - w,
        })

        p = w * test_df["base_prob"].values + (1 - w) * test_df["cond_prob"].values
        p = np.clip(p, 1e-6, 1 - 1e-6)
        pred = (p >= 0.5).astype(int)

        out = test_df[[
            "season", "round", "event_name", "team",
            "driver_a", "driver_b", "y"
        ]].copy()
        out["base_prob"] = test_df["base_prob"].values
        out["cond_prob"] = test_df["cond_prob"].values
        out["blend_prob"] = p
        out["blend_label"] = pred
        out["chosen_weight_base"] = w

        preds.append(out)

    if not preds:
        return None, None, None

    pred_df = pd.concat(preds, ignore_index=True)
    weights_df = pd.DataFrame(chosen_weights)

    y = pred_df["y"].values
    p = pred_df["blend_prob"].values
    yhat = pred_df["blend_label"].values

    metrics = {
        "rows": len(pred_df),
        "accuracy": round(accuracy_score(y, yhat), 4),
        "log_loss": round(log_loss(y, p), 4),
    }

    return pred_df, weights_df, metrics


def main():
    for task in ["quali", "race"]:
        df = load_and_merge(task)

        pred_df, weights_df, metrics = walk_forward_blend(df, min_train_rows=80)

        if pred_df is None:
            print(f"\nNo blended predictions generated for task={task}")
            continue

        pred_out = PROCESSED_DIR / f"blend_{task}_preds.csv"
        weights_out = PROCESSED_DIR / f"blend_{task}_weights.csv"

        pred_df.to_csv(pred_out, index=False)
        weights_df.to_csv(weights_out, index=False)

        print(f"\nBlended model — {task}")
        print("Rows:", metrics["rows"])
        print("Accuracy:", metrics["accuracy"])
        print("Log loss:", metrics["log_loss"])
        print(f"Saved predictions: {pred_out}")
        print(f"Saved weights: {weights_out}")


if __name__ == "__main__":
    main()