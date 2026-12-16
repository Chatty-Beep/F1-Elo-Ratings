import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from src.config import PROCESSED_DIR


QUALI_FEATURES = [
    "rolling_quali_delta_mean",
    "rolling_quali_h2h_winrate",
    "straight_demand",
    "slow_demand",
    "high_speed_demand",
    "traction_demand",
    "deg_severity",
    "team_rolling_quali_strength",
]

RACE_FEATURES = [
    "rolling_race_pace_delta_mean",
    "rolling_racepace_h2h_winrate",
    "straight_demand",
    "slow_demand",
    "high_speed_demand",
    "traction_demand",
    "deg_severity",
    "team_rolling_race_strength",
]


def walk_forward_quali(df: pd.DataFrame):
    df = df.sort_values(["season", "round", "driver"]).copy()
    rounds = sorted(df["round"].dropna().unique())

    preds = []

    for r in rounds:
        train_df = df[df["round"] < r].copy()
        test_df = df[df["round"] == r].copy()

        train_df = train_df.dropna(subset=QUALI_FEATURES + ["quali_h2h_win"])
        test_df = test_df.dropna(subset=QUALI_FEATURES + ["quali_h2h_win"])

        if len(train_df) < 20 or len(test_df) == 0:
            continue

        X_train = train_df[QUALI_FEATURES]
        y_train = train_df["quali_h2h_win"]

        X_test = test_df[QUALI_FEATURES]
        y_test = test_df["quali_h2h_win"]

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train, y_train)

        prob = clf.predict_proba(X_test)[:, 1]
        pred = clf.predict(X_test)

        out = test_df[["season", "round", "event_name", "driver", "teammate", "quali_h2h_win"]].copy()
        out["pred_prob"] = prob
        out["pred_label"] = pred
        preds.append(out)

    if not preds:
        print("No quali walk-forward predictions generated.")
        return

    pred_df = pd.concat(preds, ignore_index=True)
    outpath = PROCESSED_DIR / "walkforward_quali_preds.csv"
    pred_df.to_csv(outpath, index=False)

    y = pred_df["quali_h2h_win"]
    p = pred_df["pred_prob"]
    yhat = pred_df["pred_label"]

    print("Walk-forward Quali")
    print("Rows:", len(pred_df))
    print("Accuracy:", round(accuracy_score(y, yhat), 4))
    print("Log loss:", round(log_loss(y, p), 4))
    print(f"Saved quali predictions: {outpath}")
    print()


def walk_forward_racepace(df: pd.DataFrame):
    df = df.sort_values(["season", "round", "driver"]).copy()
    rounds = sorted(df["round"].dropna().unique())

    preds = []

    for r in rounds:
        train_df = df[df["round"] < r].copy()
        test_df = df[df["round"] == r].copy()

        train_df = train_df.dropna(subset=RACE_FEATURES + ["racepace_h2h_win"])
        test_df = test_df.dropna(subset=RACE_FEATURES + ["racepace_h2h_win"])

        if len(train_df) < 20 or len(test_df) == 0:
            continue

        X_train = train_df[RACE_FEATURES]
        y_train = train_df["racepace_h2h_win"]

        X_test = test_df[RACE_FEATURES]
        y_test = test_df["racepace_h2h_win"]

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train, y_train)

        prob = clf.predict_proba(X_test)[:, 1]
        pred = clf.predict(X_test)

        out = test_df[["season", "round", "event_name", "driver", "teammate", "racepace_h2h_win"]].copy()
        out["pred_prob"] = prob
        out["pred_label"] = pred
        preds.append(out)

    if not preds:
        print("No race pace walk-forward predictions generated.")
        return

    pred_df = pd.concat(preds, ignore_index=True)
    outpath = PROCESSED_DIR / "walkforward_racepace_preds.csv"
    pred_df.to_csv(outpath, index=False)

    y = pred_df["racepace_h2h_win"]
    p = pred_df["pred_prob"]
    yhat = pred_df["pred_label"]

    print("Walk-forward Race Pace")
    print("Rows:", len(pred_df))
    print("Accuracy:", round(accuracy_score(y, yhat), 4))
    print("Log loss:", round(log_loss(y, p), 4))
    print(f"Saved race pace predictions: {outpath}")
    print()


def main():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    walk_forward_quali(df)
    walk_forward_racepace(df)


if __name__ == "__main__":
    main()