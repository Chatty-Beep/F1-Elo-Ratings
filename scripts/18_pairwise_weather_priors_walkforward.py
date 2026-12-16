import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DIR


MIN_TRAIN_ROWS = 80


def add_event_index(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round", "event_name"]]
        .drop_duplicates()
        .sort_values(["season", "round", "event_name"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


def safe_strength(x):
    return 0.0 if pd.isna(x) else float(x)


def safe_recent_strength(delta_value):
    if pd.isna(delta_value):
        return 0.0
    return -float(delta_value)


def safe_winrate(x):
    return 0.5 if pd.isna(x) else float(x)


def pick_conditioned_prior(row, task: str, which: str, kind: str):
    """
    which in {"a","b"} is implicit through caller passing values.
    kind in {"strength","winrate"}.
    """
    if task == "quali":
        if row["is_wet_event"] == 1:
            return row[f"quali_wet_prior_{kind}"]
        return row[f"quali_dry_prior_{kind}"]
    else:
        if row["is_wet_event"] == 1:
            return row[f"race_wet_prior_{kind}"]
        return row[f"race_dry_prior_{kind}"]


def build_pairwise_dataset(df: pd.DataFrame, task: str) -> pd.DataFrame:
    df = add_event_index(df)
    rows = []

    target_col = "quali_h2h_win" if task == "quali" else "racepace_h2h_win"
    delta_col = "quali_delta_sec" if task == "quali" else "race_pace_delta_sec"

    recent_delta_col = "rolling_quali_delta_mean" if task == "quali" else "rolling_race_pace_delta_mean"
    recent_wr_col = "rolling_quali_h2h_winrate" if task == "quali" else "rolling_racepace_h2h_winrate"

    global_prior_strength_col = "quali_prior_strength" if task == "quali" else "race_prior_strength"
    global_prior_wr_col = "quali_prior_winrate" if task == "quali" else "race_prior_winrate"

    for (season, rnd, event_name, team), grp in df.groupby(
        ["season", "round", "event_name", "team"], sort=True
    ):
        if len(grp) != 2:
            continue

        grp = grp.sort_values("driver").reset_index(drop=True)
        a = grp.iloc[0]
        b = grp.iloc[1]

        for left, right in [(a, b), (b, a)]:
            valid_target = pd.notna(left.get(delta_col)) and pd.notna(right.get(delta_col))

            left_ctx_strength = pick_conditioned_prior(left, task, "a", "strength")
            right_ctx_strength = pick_conditioned_prior(right, task, "b", "strength")
            left_ctx_wr = pick_conditioned_prior(left, task, "a", "winrate")
            right_ctx_wr = pick_conditioned_prior(right, task, "b", "winrate")

            rows.append({
                "season": left["season"],
                "round": left["round"],
                "event_name": left["event_name"],
                "team": left["team"],
                "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"],
                "driver_b": right["driver"],
                "target": float(left[target_col]) if valid_target else np.nan,

                "delta_recent_strength": (
                    safe_recent_strength(left[recent_delta_col]) -
                    safe_recent_strength(right[recent_delta_col])
                ),
                "delta_recent_winrate": (
                    safe_winrate(left[recent_wr_col]) -
                    safe_winrate(right[recent_wr_col])
                ),

                "delta_global_prior_strength": (
                    safe_strength(left[global_prior_strength_col]) -
                    safe_strength(right[global_prior_strength_col])
                ),
                "delta_global_prior_winrate": (
                    safe_winrate(left[global_prior_wr_col]) -
                    safe_winrate(right[global_prior_wr_col])
                ),

                "delta_weather_prior_strength": (
                    safe_strength(left_ctx_strength) -
                    safe_strength(right_ctx_strength)
                ),
                "delta_weather_prior_winrate": (
                    safe_winrate(left_ctx_wr) -
                    safe_winrate(right_ctx_wr)
                ),

                "is_wet_event": int(left["is_wet_event"]),
            })

    return pd.DataFrame(rows)


QUALI_MODELS = {
    "global_prior_baseline": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "delta_global_prior_strength",
        "delta_global_prior_winrate",
    ],
    "weather_prior_only": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "delta_weather_prior_strength",
        "delta_weather_prior_winrate",
    ],
    "global_plus_weather_priors": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "delta_global_prior_strength",
        "delta_global_prior_winrate",
        "delta_weather_prior_strength",
        "delta_weather_prior_winrate",
    ],
}

RACE_MODELS = {
    "global_prior_baseline": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "delta_global_prior_strength",
        "delta_global_prior_winrate",
    ],
    "weather_prior_only": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "delta_weather_prior_strength",
        "delta_weather_prior_winrate",
    ],
    "global_plus_weather_priors": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "delta_global_prior_strength",
        "delta_global_prior_winrate",
        "delta_weather_prior_strength",
        "delta_weather_prior_winrate",
    ],
}


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.5,
            fit_intercept=False,
            max_iter=2000,
        ))
    ])


def walk_forward(pair_df: pd.DataFrame, features: list[str], min_train_rows: int = MIN_TRAIN_ROWS):
    event_ids = sorted(pair_df["event_idx"].dropna().unique())
    preds = []

    for event_idx in event_ids:
        train_df = pair_df[pair_df["event_idx"] < event_idx].copy()
        test_df = pair_df[pair_df["event_idx"] == event_idx].copy()

        train_df = train_df.dropna(subset=features + ["target"])
        test_df = test_df.dropna(subset=features + ["target"])

        if len(train_df) < min_train_rows or len(test_df) == 0:
            continue
        if train_df["target"].nunique() < 2:
            continue

        X_train = train_df[features]
        y_train = train_df["target"].astype(int)

        X_test = test_df[features]

        model = make_model()
        model.fit(X_train, y_train)

        p = model.predict_proba(X_test)[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        yhat = (p >= 0.5).astype(int)

        out = test_df[[
            "season", "round", "event_name", "team",
            "driver_a", "driver_b", "target"
        ]].copy()
        out["pred_prob"] = p
        out["pred_label"] = yhat
        preds.append(out)

    if not preds:
        return None, None

    pred_df = pd.concat(preds, ignore_index=True)
    y = pred_df["target"].astype(int).values
    p = pred_df["pred_prob"].values
    yhat = pred_df["pred_label"].astype(int).values

    metrics = {
        "rows": len(pred_df),
        "accuracy": round(accuracy_score(y, yhat), 4),
        "log_loss": round(log_loss(y, p), 4),
    }
    return pred_df, metrics


def run_task(pair_df: pd.DataFrame, model_map: dict[str, list[str]], task_name: str):
    results = []

    for model_name, features in model_map.items():
        pred_df, metrics = walk_forward(pair_df, features)

        if pred_df is None:
            results.append({
                "task": task_name,
                "model": model_name,
                "n_features": len(features),
                "rows": 0,
                "accuracy": None,
                "log_loss": None,
                "features": ", ".join(features),
            })
            continue

        pred_out = PROCESSED_DIR / f"weather_prior_{task_name}_{model_name}_preds.csv"
        pred_df.to_csv(pred_out, index=False)

        results.append({
            "task": task_name,
            "model": model_name,
            "n_features": len(features),
            "rows": metrics["rows"],
            "accuracy": metrics["accuracy"],
            "log_loss": metrics["log_loss"],
            "features": ", ".join(features),
        })

    return pd.DataFrame(results)


def main():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    pair_quali = build_pairwise_dataset(df, task="quali")
    pair_race = build_pairwise_dataset(df, task="race")

    out_q_ds = PROCESSED_DIR / "weather_prior_quali_dataset.csv"
    out_r_ds = PROCESSED_DIR / "weather_prior_race_dataset.csv"
    pair_quali.to_csv(out_q_ds, index=False)
    pair_race.to_csv(out_r_ds, index=False)

    print(f"Saved: {out_q_ds}")
    print(f"Saved: {out_r_ds}")

    quali_results = run_task(pair_quali, QUALI_MODELS, "quali")
    race_results = run_task(pair_race, RACE_MODELS, "race")

    final_results = pd.concat([quali_results, race_results], ignore_index=True)
    outpath = PROCESSED_DIR / "weather_prior_ablation.csv"
    final_results.to_csv(outpath, index=False)

    print("\nWeather-prior pairwise walk-forward results\n")
    print(final_results[["task", "model", "n_features", "rows", "accuracy", "log_loss"]])
    print(f"\nSaved ablation table: {outpath}")


if __name__ == "__main__":
    main()