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


def add_event_index(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round", "event_name"]]
        .drop_duplicates()
        .sort_values(["season", "round", "event_name"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)

    return df.merge(events, on=["season", "round", "event_name"], how="left")


def safe_recent_strength(delta_value):
    # negative delta = stronger, missing means no recent edge
    if pd.isna(delta_value):
        return 0.0
    return -delta_value


def safe_recent_winrate(winrate_value):
    if pd.isna(winrate_value):
        return 0.5
    return winrate_value


def make_row(a: pd.Series, b: pd.Series, target_col: str) -> dict:
    row = {
        "season": a["season"],
        "round": a["round"],
        "event_name": a["event_name"],
        "team": a["team"],
        "event_idx": a["event_idx"],
        "driver_a": a["driver"],
        "driver_b": b["driver"],
        "target": int(a[target_col]) if pd.notna(a[target_col]) else np.nan,
    }

    # --- Recent form ---
    a_quali_recent_strength = safe_recent_strength(a["rolling_quali_delta_mean"])
    b_quali_recent_strength = safe_recent_strength(b["rolling_quali_delta_mean"])
    a_quali_recent_wr = safe_recent_winrate(a["rolling_quali_h2h_winrate"])
    b_quali_recent_wr = safe_recent_winrate(b["rolling_quali_h2h_winrate"])

    a_race_recent_strength = safe_recent_strength(a["rolling_race_pace_delta_mean"])
    b_race_recent_strength = safe_recent_strength(b["rolling_race_pace_delta_mean"])
    a_race_recent_wr = safe_recent_winrate(a["rolling_racepace_h2h_winrate"])
    b_race_recent_wr = safe_recent_winrate(b["rolling_racepace_h2h_winrate"])

    row["delta_quali_recent_strength"] = a_quali_recent_strength - b_quali_recent_strength
    row["delta_quali_recent_winrate"] = a_quali_recent_wr - b_quali_recent_wr

    row["delta_race_recent_strength"] = a_race_recent_strength - b_race_recent_strength
    row["delta_race_recent_winrate"] = a_race_recent_wr - b_race_recent_wr

    # --- Long-run shrunk priors ---
    row["delta_quali_prior_strength"] = a["quali_prior_strength"] - b["quali_prior_strength"]
    row["delta_quali_prior_winrate"] = a["quali_prior_winrate"] - b["quali_prior_winrate"]

    row["delta_race_prior_strength"] = a["race_prior_strength"] - b["race_prior_strength"]
    row["delta_race_prior_winrate"] = a["race_prior_winrate"] - b["race_prior_winrate"]

    return row


def build_symmetric_pairwise_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = add_event_index(df)
    rows = []

    for (season, rnd, event_name, team), grp in df.groupby(
        ["season", "round", "event_name", "team"], sort=True
    ):
        if len(grp) != 2:
            continue

        grp = grp.sort_values("driver").reset_index(drop=True)
        a = grp.iloc[0]
        b = grp.iloc[1]

        # mirrored rows for symmetry + more stable calibration
        rows.append(make_row(a, b, "quali_h2h_win"))
        rows.append(make_row(b, a, "quali_h2h_win"))

    pair_quali = pd.DataFrame(rows)

    rows = []
    for (season, rnd, event_name, team), grp in df.groupby(
        ["season", "round", "event_name", "team"], sort=True
    ):
        if len(grp) != 2:
            continue

        grp = grp.sort_values("driver").reset_index(drop=True)
        a = grp.iloc[0]
        b = grp.iloc[1]

        rows.append(make_row(a, b, "racepace_h2h_win"))
        rows.append(make_row(b, a, "racepace_h2h_win"))

    pair_race = pd.DataFrame(rows)

    return pair_quali, pair_race


QUALI_FEATURES = [
    "delta_quali_recent_strength",
    "delta_quali_recent_winrate",
    "delta_quali_prior_strength",
    "delta_quali_prior_winrate",
]

RACE_FEATURES = [
    "delta_race_recent_strength",
    "delta_race_recent_winrate",
    "delta_race_prior_strength",
    "delta_race_prior_winrate",
]


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.5,
            max_iter=2000,
            fit_intercept=False
        ))
    ])


def walk_forward(pair_df: pd.DataFrame, features: list[str], min_train_rows: int = 80):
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
        y_train = train_df["target"]

        X_test = test_df[features]
        y_test = test_df["target"]

        model = make_model()
        model.fit(X_train, y_train)

        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)

        out = test_df[[
            "season", "round", "event_name", "team",
            "driver_a", "driver_b", "target"
        ]].copy()
        out["pred_prob"] = prob
        out["pred_label"] = pred
        preds.append(out)

    if not preds:
        return None, None

    pred_df = pd.concat(preds, ignore_index=True)
    y = pred_df["target"]
    p = pred_df["pred_prob"]
    yhat = pred_df["pred_label"]

    metrics = {
        "rows": len(pred_df),
        "accuracy": round(accuracy_score(y, yhat), 4),
        "log_loss": round(log_loss(y, p), 4),
    }
    return pred_df, metrics


def main():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    pair_quali, pair_race = build_symmetric_pairwise_dataset(df)

    pair_quali_path = PROCESSED_DIR / "pairwise_quali_priors_dataset.csv"
    pair_race_path = PROCESSED_DIR / "pairwise_race_priors_dataset.csv"
    pair_quali.to_csv(pair_quali_path, index=False)
    pair_race.to_csv(pair_race_path, index=False)

    print(f"Saved: {pair_quali_path}")
    print(f"Saved: {pair_race_path}")

    quali_preds, quali_metrics = walk_forward(
        pair_df=pair_quali,
        features=QUALI_FEATURES,
        min_train_rows=80,
    )

    race_preds, race_metrics = walk_forward(
        pair_df=pair_race,
        features=RACE_FEATURES,
        min_train_rows=80,
    )

    if quali_preds is not None:
        outpath = PROCESSED_DIR / "pairwise_quali_priors_preds.csv"
        quali_preds.to_csv(outpath, index=False)
        print("\nPairwise prior model — Quali")
        print("Rows:", quali_metrics["rows"])
        print("Accuracy:", quali_metrics["accuracy"])
        print("Log loss:", quali_metrics["log_loss"])
        print(f"Saved: {outpath}")

    if race_preds is not None:
        outpath = PROCESSED_DIR / "pairwise_race_priors_preds.csv"
        race_preds.to_csv(outpath, index=False)
        print("\nPairwise prior model — Race Pace")
        print("Rows:", race_metrics["rows"])
        print("Accuracy:", race_metrics["accuracy"])
        print("Log loss:", race_metrics["log_loss"])
        print(f"Saved: {outpath}")


if __name__ == "__main__":
    main()