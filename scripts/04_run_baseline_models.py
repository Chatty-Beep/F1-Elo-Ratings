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

def run_quali_model(df: pd.DataFrame):
    model_df = df.dropna(subset=QUALI_FEATURES + ["quali_h2h_win"]).copy()

    X = model_df[QUALI_FEATURES]
    y = model_df["quali_h2h_win"]

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)

    probs = clf.predict_proba(X)[:, 1]
    preds = clf.predict(X)

    print("Quali model")
    print("Rows:", len(model_df))
    print("Accuracy:", round(accuracy_score(y, preds), 4))
    print("Log loss:", round(log_loss(y, probs), 4))
    print()


def run_racepace_model(df: pd.DataFrame):
    model_df = df.dropna(subset=RACE_FEATURES + ["racepace_h2h_win"]).copy()

    X = model_df[RACE_FEATURES]
    y = model_df["racepace_h2h_win"]

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)

    probs = clf.predict_proba(X)[:, 1]
    preds = clf.predict(X)

    print("Race pace model")
    print("Rows:", len(model_df))
    print("Accuracy:", round(accuracy_score(y, preds), 4))
    print("Log loss:", round(log_loss(y, probs), 4))
    print()


def main():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    run_quali_model(df)
    run_racepace_model(df)


if __name__ == "__main__":
    main()