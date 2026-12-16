import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR


EPS = 1e-6
MIN_TRAIN_ROWS = 120
STACK_C = 0.5


def clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1.0 - EPS)


def logit(p: np.ndarray) -> np.ndarray:
    p = clip_probs(p)
    return np.log(p / (1.0 - p))


def add_event_index(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round", "event_name"]]
        .drop_duplicates()
        .sort_values(["season", "round", "event_name"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


def load_quali_inputs() -> pd.DataFrame:
    prior = pd.read_csv(PROCESSED_DIR / "pairwise_quali_priors_preds.csv")
    prior = prior[[
        "season", "round", "event_name", "team", "driver_a", "driver_b",
        "target", "pred_prob", "pred_label"
    ]].copy()
    prior = prior.rename(columns={
        "target": "y",
        "pred_prob": "prior_prob",
        "pred_label": "prior_label",
    })

    elo = pd.read_csv(PROCESSED_DIR / "elo_pairwise_quali_elo_only_preds.csv")
    elo = elo[[
        "season", "round", "event_name", "team", "driver_a", "driver_b",
        "target", "pred_prob", "pred_label"
    ]].copy()
    elo = elo.rename(columns={
        "target": "y_elo",
        "pred_prob": "elo_prob",
        "pred_label": "elo_label",
    })

    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    df = prior.merge(elo, on=merge_keys, how="inner")

    if not (df["y"] == df["y_elo"]).all():
        raise ValueError("Quali target mismatch when merging prior and Elo predictions.")

    df = df.drop(columns=["y_elo"])

    if "event_idx" in df.columns:
        df = df.drop(columns=["event_idx"])

    df = add_event_index(df)

    df["prior_prob"] = clip_probs(df["prior_prob"].values)
    df["elo_prob"] = clip_probs(df["elo_prob"].values)
    return df


def load_race_inputs() -> pd.DataFrame:
    prior = pd.read_csv(PROCESSED_DIR / "calibrated_pairwise_race_prior_preds.csv")
    prior = prior[[
        "season", "round", "event_name", "team", "driver_a", "driver_b",
        "target", "calib_prob", "calib_label"
    ]].copy()
    prior = prior.rename(columns={
        "target": "y",
        "calib_prob": "prior_prob",
        "calib_label": "prior_label",
    })

    elo = pd.read_csv(PROCESSED_DIR / "elo_pairwise_race_recent_priors_plus_elo_preds.csv")
    elo = elo[[
        "season", "round", "event_name", "team", "driver_a", "driver_b",
        "target", "pred_prob", "pred_label"
    ]].copy()
    elo = elo.rename(columns={
        "target": "y_elo",
        "pred_prob": "elo_prob",
        "pred_label": "elo_label",
    })

    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    df = prior.merge(elo, on=merge_keys, how="inner")

    if not (df["y"] == df["y_elo"]).all():
        raise ValueError("Race target mismatch when merging prior and Elo predictions.")

    df = df.drop(columns=["y_elo"])

    if "event_idx" in df.columns:
        df = df.drop(columns=["event_idx"])

    df = add_event_index(df)

    df["prior_prob"] = clip_probs(df["prior_prob"].values)
    df["elo_prob"] = clip_probs(df["elo_prob"].values)
    return df


def fit_stack_model(train_df: pd.DataFrame):
    X = np.column_stack([
        logit(train_df["prior_prob"].values),
        logit(train_df["elo_prob"].values),
    ])
    y = train_df["y"].astype(int).values

    # fit_intercept=False to preserve pairwise symmetry: a non-zero intercept
    # breaks p(a>b) + p(b>a) = 1.
    model = LogisticRegression(
        C=STACK_C,
        fit_intercept=False,
        max_iter=2000,
        solver="lbfgs"
    )
    model.fit(X, y)
    return model


def walk_forward_stack(df: pd.DataFrame, min_train_rows: int = MIN_TRAIN_ROWS):
    event_ids = sorted(df["event_idx"].dropna().unique())
    preds = []
    params = []

    for event_idx in event_ids:
        train_df = df[df["event_idx"] < event_idx].copy()
        test_df = df[df["event_idx"] == event_idx].copy()

        if len(train_df) < min_train_rows or len(test_df) == 0:
            continue
        if train_df["y"].nunique() < 2:
            continue

        model = fit_stack_model(train_df)

        X_test = np.column_stack([
            logit(test_df["prior_prob"].values),
            logit(test_df["elo_prob"].values),
        ])

        stack_prob = model.predict_proba(X_test)[:, 1]
        stack_prob = clip_probs(stack_prob)
        stack_label = (stack_prob >= 0.5).astype(int)

        out = test_df[[
            "season", "round", "event_name", "team",
            "driver_a", "driver_b", "y",
            "prior_prob", "elo_prob"
        ]].copy()
        out["stack_prob"] = stack_prob
        out["stack_label"] = stack_label
        preds.append(out)

        params.append({
            "event_idx": int(event_idx),
            "season": int(test_df["season"].iloc[0]),
            "round": int(test_df["round"].iloc[0]),
            "event_name": test_df["event_name"].iloc[0],
            "train_rows": int(len(train_df)),
            "intercept": float(model.intercept_[0]),
            "coef_prior_logit": float(model.coef_[0][0]),
            "coef_elo_logit": float(model.coef_[0][1]),
        })

    if not preds:
        return None, None, None

    pred_df = pd.concat(preds, ignore_index=True)
    params_df = pd.DataFrame(params)

    y = pred_df["y"].astype(int).values

    prior_p = clip_probs(pred_df["prior_prob"].values)
    elo_p = clip_probs(pred_df["elo_prob"].values)
    stack_p = clip_probs(pred_df["stack_prob"].values)

    prior_yhat = (prior_p >= 0.5).astype(int)
    elo_yhat = (elo_p >= 0.5).astype(int)
    stack_yhat = pred_df["stack_label"].astype(int).values

    metrics = {
        "rows": len(pred_df),

        "prior_accuracy": round(accuracy_score(y, prior_yhat), 4),
        "prior_log_loss": round(log_loss(y, prior_p), 4),

        "elo_accuracy": round(accuracy_score(y, elo_yhat), 4),
        "elo_log_loss": round(log_loss(y, elo_p), 4),

        "stack_accuracy": round(accuracy_score(y, stack_yhat), 4),
        "stack_log_loss": round(log_loss(y, stack_p), 4),
    }

    return pred_df, params_df, metrics


def run_task(task: str):
    if task == "quali":
        df = load_quali_inputs()
    elif task == "race":
        df = load_race_inputs()
    else:
        raise ValueError("task must be 'quali' or 'race'")

    pred_df, params_df, metrics = walk_forward_stack(df, min_train_rows=MIN_TRAIN_ROWS)

    if pred_df is None:
        print(f"\nNo stacked predictions generated for task={task}")
        return

    pred_out = PROCESSED_DIR / f"stack_{task}_preds.csv"
    params_out = PROCESSED_DIR / f"stack_{task}_params.csv"

    pred_df.to_csv(pred_out, index=False)
    params_df.to_csv(params_out, index=False)

    print(f"\nStacked model — {task}")
    print("Rows:", metrics["rows"])
    print("Prior accuracy:", metrics["prior_accuracy"])
    print("Prior log loss:", metrics["prior_log_loss"])
    print("Elo accuracy:", metrics["elo_accuracy"])
    print("Elo log loss:", metrics["elo_log_loss"])
    print("Stack accuracy:", metrics["stack_accuracy"])
    print("Stack log loss:", metrics["stack_log_loss"])
    print(f"Saved predictions: {pred_out}")
    print(f"Saved stack params: {params_out}")


def main():
    run_task("quali")
    run_task("race")


if __name__ == "__main__":
    main()