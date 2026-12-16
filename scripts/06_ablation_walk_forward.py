import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR


QUALI_MODELS = {
    "driver_only": [
        "rolling_quali_delta_mean",
        "rolling_quali_h2h_winrate",
    ],
    "driver_team": [
        "rolling_quali_delta_mean",
        "rolling_quali_h2h_winrate",
        "team_rolling_quali_strength",
    ],
    "driver_track": [
        "rolling_quali_delta_mean",
        "rolling_quali_h2h_winrate",
        "straight_demand",
        "slow_demand",
        "high_speed_demand",
        "traction_demand",
        "deg_severity",
    ],
    "driver_team_track": [
        "rolling_quali_delta_mean",
        "rolling_quali_h2h_winrate",
        "team_rolling_quali_strength",
        "straight_demand",
        "slow_demand",
        "high_speed_demand",
        "traction_demand",
        "deg_severity",
    ],
}

RACE_MODELS = {
    "driver_only": [
        "rolling_race_pace_delta_mean",
        "rolling_racepace_h2h_winrate",
    ],
    "driver_team": [
        "rolling_race_pace_delta_mean",
        "rolling_racepace_h2h_winrate",
        "team_rolling_race_strength",
    ],
    "driver_track": [
        "rolling_race_pace_delta_mean",
        "rolling_racepace_h2h_winrate",
        "straight_demand",
        "slow_demand",
        "high_speed_demand",
        "traction_demand",
        "deg_severity",
    ],
    "driver_team_track": [
        "rolling_race_pace_delta_mean",
        "rolling_racepace_h2h_winrate",
        "team_rolling_race_strength",
        "straight_demand",
        "slow_demand",
        "high_speed_demand",
        "traction_demand",
        "deg_severity",
    ],
}


def run_walk_forward(df: pd.DataFrame, features: list[str], target: str, min_train_rows: int = 20):
    df = df.sort_values(["season", "round", "driver"]).copy()
    rounds = sorted(df["round"].dropna().unique())

    preds = []

    for r in rounds:
        train_df = df[df["round"] < r].copy()
        test_df = df[df["round"] == r].copy()

        train_df = train_df.dropna(subset=features + [target])
        test_df = test_df.dropna(subset=features + [target])

        if len(train_df) < min_train_rows or len(test_df) == 0:
            continue

        X_train = train_df[features]
        y_train = train_df[target]

        X_test = test_df[features]
        y_test = test_df[target]

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train, y_train)

        prob = clf.predict_proba(X_test)[:, 1]
        pred = clf.predict(X_test)

        out = test_df[["season", "round", "event_name", "driver", "teammate", target]].copy()
        out["pred_prob"] = prob
        out["pred_label"] = pred
        preds.append(out)

    if not preds:
        return {
            "rows": 0,
            "accuracy": None,
            "log_loss": None
        }

    pred_df = pd.concat(preds, ignore_index=True)

    y = pred_df[target]
    p = pred_df["pred_prob"]
    yhat = pred_df["pred_label"]

    return {
        "rows": len(pred_df),
        "accuracy": accuracy_score(y, yhat),
        "log_loss": log_loss(y, p)
    }


def build_ablation_table(df: pd.DataFrame, model_map: dict, target: str, task_name: str) -> pd.DataFrame:
    results = []

    for model_name, features in model_map.items():
        metrics = run_walk_forward(df, features, target)
        results.append({
            "task": task_name,
            "model": model_name,
            "n_features": len(features),
            "rows": metrics["rows"],
            "accuracy": None if metrics["accuracy"] is None else round(metrics["accuracy"], 4),
            "log_loss": None if metrics["log_loss"] is None else round(metrics["log_loss"], 4),
            "features": ", ".join(features)
        })

    return pd.DataFrame(results)


def main():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    quali_results = build_ablation_table(
        df=df,
        model_map=QUALI_MODELS,
        target="quali_h2h_win",
        task_name="quali"
    )

    race_results = build_ablation_table(
        df=df,
        model_map=RACE_MODELS,
        target="racepace_h2h_win",
        task_name="racepace"
    )

    final_results = pd.concat([quali_results, race_results], ignore_index=True)

    outpath = PROCESSED_DIR / "ablation_walk_forward_results.csv"
    final_results.to_csv(outpath, index=False)

    print("\nWalk-forward ablation results\n")
    print(final_results[["task", "model", "n_features", "rows", "accuracy", "log_loss"]])

    print(f"\nSaved ablation table: {outpath}")


if __name__ == "__main__":
    main()