import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR


EPS = 1e-6
MIN_CALIB_ROWS = 100
CALIB_C = 0.25


def clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1 - EPS)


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


def load_race_prior_preds() -> pd.DataFrame:
    path = PROCESSED_DIR / "weather_prior_race_global_prior_baseline_preds.csv"
    df = pd.read_csv(path)

    # normalize names
    df = df.rename(columns={
        "target": "y",
        "pred_prob": "raw_prob",
        "pred_label": "raw_label",
    })

    if "event_idx" in df.columns:
        df = df.drop(columns=["event_idx"])

    df = add_event_index(df)
    df["raw_prob"] = clip_probs(df["raw_prob"].values)
    return df


def fit_platt(train_df: pd.DataFrame):
    y = train_df["y"].astype(int).values
    if pd.Series(y).nunique() < 2:
        return None

    x = logit(train_df["raw_prob"].values).reshape(-1, 1)

    model = LogisticRegression(
        C=CALIB_C,
        fit_intercept=True,
        max_iter=2000,
        solver="lbfgs"
    )
    model.fit(x, y)
    return model


def apply_platt(model, probs: np.ndarray) -> np.ndarray:
    if model is None:
        return clip_probs(probs)

    x = logit(probs).reshape(-1, 1)
    out = model.predict_proba(x)[:, 1]
    return clip_probs(out)


def expanding_calibration(df: pd.DataFrame, min_calib_rows: int = MIN_CALIB_ROWS):
    event_ids = sorted(df["event_idx"].dropna().unique())
    preds = []
    params = []

    for event_idx in event_ids:
        train_df = df[df["event_idx"] < event_idx].copy()
        test_df = df[df["event_idx"] == event_idx].copy()

        if len(test_df) == 0:
            continue

        use_raw = (
            len(train_df) < min_calib_rows
            or train_df["y"].nunique() < 2
        )

        model = None if use_raw else fit_platt(train_df)

        raw_p = clip_probs(test_df["raw_prob"].values)
        calib_p = apply_platt(model, raw_p)
        calib_label = (calib_p >= 0.5).astype(int)

        out = test_df[[
            "season", "round", "event_name", "team",
            "driver_a", "driver_b", "y"
        ]].copy()
        out["raw_prob"] = raw_p
        out["calib_prob"] = calib_p
        out["raw_label"] = (raw_p >= 0.5).astype(int)
        out["calib_label"] = calib_label
        preds.append(out)

        if model is None:
            intercept = np.nan
            slope = np.nan
            was_calibrated = 0
        else:
            intercept = float(model.intercept_[0])
            slope = float(model.coef_[0][0])
            was_calibrated = 1

        params.append({
            "event_idx": int(event_idx),
            "season": int(test_df["season"].iloc[0]),
            "round": int(test_df["round"].iloc[0]),
            "event_name": test_df["event_name"].iloc[0],
            "train_rows_used": int(len(train_df)),
            "was_calibrated": was_calibrated,
            "intercept": intercept,
            "slope": slope,
        })

    pred_df = pd.concat(preds, ignore_index=True)
    params_df = pd.DataFrame(params)
    return pred_df, params_df


def summarize(pred_df: pd.DataFrame):
    y = pred_df["y"].astype(int).values

    raw_p = clip_probs(pred_df["raw_prob"].values)
    calib_p = clip_probs(pred_df["calib_prob"].values)

    raw_yhat = pred_df["raw_label"].astype(int).values
    calib_yhat = pred_df["calib_label"].astype(int).values

    metrics = {
        "rows": len(pred_df),
        "raw_accuracy": round(accuracy_score(y, raw_yhat), 4),
        "raw_log_loss": round(log_loss(y, raw_p), 4),
        "calib_accuracy": round(accuracy_score(y, calib_yhat), 4),
        "calib_log_loss": round(log_loss(y, calib_p), 4),
    }
    return metrics


def main():
    df = load_race_prior_preds()
    pred_df, params_df = expanding_calibration(df, min_calib_rows=MIN_CALIB_ROWS)
    metrics = summarize(pred_df)

    pred_out = PROCESSED_DIR / "calibrated_strict_race_prior_preds.csv"
    params_out = PROCESSED_DIR / "calibrated_strict_race_prior_params.csv"

    pred_df.to_csv(pred_out, index=False)
    params_df.to_csv(params_out, index=False)

    print("\nCalibrated strict race prior model")
    print("Rows:", metrics["rows"])
    print("Raw accuracy:", metrics["raw_accuracy"])
    print("Raw log loss:", metrics["raw_log_loss"])
    print("Calibrated accuracy:", metrics["calib_accuracy"])
    print("Calibrated log loss:", metrics["calib_log_loss"])
    print(f"Saved predictions: {pred_out}")
    print(f"Saved calibrator params: {params_out}")


if __name__ == "__main__":
    main()