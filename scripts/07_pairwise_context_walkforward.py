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


def build_pairwise_dataset(df: pd.DataFrame) -> pd.DataFrame:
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

        row = {
            "season": season,
            "round": rnd,
            "event_name": event_name,
            "team": team,
            "event_idx": a["event_idx"],
            "driver_a": a["driver"],
            "driver_b": b["driver"],

            # Targets: does A beat B?
            "quali_target": int(a["quali_h2h_win"]) if pd.notna(a["quali_h2h_win"]) else np.nan,
            "race_target": int(a["racepace_h2h_win"]) if pd.notna(a["racepace_h2h_win"]) else np.nan,
        }

        # Convert rolling deltas into "strength" where higher = better
        a_quali_strength = -a["rolling_quali_delta_mean"] if pd.notna(a["rolling_quali_delta_mean"]) else np.nan
        b_quali_strength = -b["rolling_quali_delta_mean"] if pd.notna(b["rolling_quali_delta_mean"]) else np.nan

        a_race_strength = -a["rolling_race_pace_delta_mean"] if pd.notna(a["rolling_race_pace_delta_mean"]) else np.nan
        b_race_strength = -b["rolling_race_pace_delta_mean"] if pd.notna(b["rolling_race_pace_delta_mean"]) else np.nan

        row["delta_quali_form"] = a_quali_strength - b_quali_strength
        row["delta_quali_winrate"] = (
            a["rolling_quali_h2h_winrate"] - b["rolling_quali_h2h_winrate"]
            if pd.notna(a["rolling_quali_h2h_winrate"]) and pd.notna(b["rolling_quali_h2h_winrate"])
            else np.nan
        )

        row["delta_race_form"] = a_race_strength - b_race_strength
        row["delta_race_winrate"] = (
            a["rolling_racepace_h2h_winrate"] - b["rolling_racepace_h2h_winrate"]
            if pd.notna(a["rolling_racepace_h2h_winrate"]) and pd.notna(b["rolling_racepace_h2h_winrate"])
            else np.nan
        )

        # Common context
        for feat in [
            "straight_demand",
            "slow_demand",
            "high_speed_demand",
            "traction_demand",
            "deg_severity",
        ]:
            row[feat] = a[feat]

        # Common team environment (higher = stronger/faster car)
        row["team_quali_env"] = -a["team_rolling_quali_strength"] if pd.notna(a["team_rolling_quali_strength"]) else np.nan
        row["team_race_env"] = -a["team_rolling_race_strength"] if pd.notna(a["team_rolling_race_strength"]) else np.nan

        # Context interactions: this is the key
        row["delta_quali_x_straight"] = row["delta_quali_form"] * row["straight_demand"] if pd.notna(row["delta_quali_form"]) else np.nan
        row["delta_quali_x_slow"] = row["delta_quali_form"] * row["slow_demand"] if pd.notna(row["delta_quali_form"]) else np.nan
        row["delta_quali_x_high_speed"] = row["delta_quali_form"] * row["high_speed_demand"] if pd.notna(row["delta_quali_form"]) else np.nan
        row["delta_quali_x_traction"] = row["delta_quali_form"] * row["traction_demand"] if pd.notna(row["delta_quali_form"]) else np.nan
        row["delta_quali_x_team"] = (
            row["delta_quali_form"] * row["team_quali_env"]
            if pd.notna(row["delta_quali_form"]) and pd.notna(row["team_quali_env"])
            else np.nan
        )

        row["delta_race_x_straight"] = row["delta_race_form"] * row["straight_demand"] if pd.notna(row["delta_race_form"]) else np.nan
        row["delta_race_x_slow"] = row["delta_race_form"] * row["slow_demand"] if pd.notna(row["delta_race_form"]) else np.nan
        row["delta_race_x_high_speed"] = row["delta_race_form"] * row["high_speed_demand"] if pd.notna(row["delta_race_form"]) else np.nan
        row["delta_race_x_traction"] = row["delta_race_form"] * row["traction_demand"] if pd.notna(row["delta_race_form"]) else np.nan
        row["delta_race_x_deg"] = row["delta_race_form"] * row["deg_severity"] if pd.notna(row["delta_race_form"]) else np.nan
        row["delta_race_x_team"] = (
            row["delta_race_form"] * row["team_race_env"]
            if pd.notna(row["delta_race_form"]) and pd.notna(row["team_race_env"])
            else np.nan
        )

        rows.append(row)

    pair_df = pd.DataFrame(rows)
    return pair_df


QUALI_FEATURES = [
    "delta_quali_form",
    "delta_quali_winrate",
    "delta_quali_x_straight",
    "delta_quali_x_slow",
    "delta_quali_x_high_speed",
    "delta_quali_x_traction",
    "delta_quali_x_team",
]

RACE_FEATURES = [
    "delta_race_form",
    "delta_race_winrate",
    "delta_race_x_straight",
    "delta_race_x_slow",
    "delta_race_x_high_speed",
    "delta_race_x_traction",
    "delta_race_x_deg",
    "delta_race_x_team",
]


def make_model(y_train: pd.Series = None):
    """Symmetric by construction: features are antisymmetric (delta_* and
    delta_* x common context), so with NO intercept, a scale-only scaler
    (with_mean=False, odd map) and no sigmoid calibration (which adds an
    intercept), p(a>b) + p(b>a) = 1 exactly. Fixed 2026-12-05."""
    return Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(fit_intercept=False, max_iter=2000)),
    ])


def walk_forward(pair_df: pd.DataFrame, features: list[str], target: str, min_train_rows: int = 40):
    event_ids = sorted(pair_df["event_idx"].dropna().unique())
    preds = []

    for event_idx in event_ids:
        train_df = pair_df[pair_df["event_idx"] < event_idx].copy()
        test_df = pair_df[pair_df["event_idx"] == event_idx].copy()

        n_tr0, n_te0 = len(train_df), len(test_df)
        train_df = train_df.dropna(subset=features + [target])
        test_df = test_df.dropna(subset=features + [target])
        if n_te0 and (len(test_df) < n_te0 or len(train_df) < n_tr0):
            ev = pair_df.loc[pair_df["event_idx"] == event_idx, ["season", "round", "event_name"]].iloc[0]
            print(
                f"[DROP] {target} {ev['season']} R{ev['round']} {ev['event_name']}: "
                f"NaN-feature drop removed {n_te0 - len(test_df)}/{n_te0} test rows, "
                f"{n_tr0 - len(train_df)}/{n_tr0} train rows"
                + ("  -> NO PREDICTIONS FOR THIS EVENT" if len(test_df) == 0 else "")
            )

        if len(train_df) < min_train_rows or len(test_df) == 0:
            continue
        if train_df[target].nunique() < 2:
            continue

        X_train = train_df[features]
        y_train = train_df[target]

        X_test = test_df[features]
        y_test = test_df[target]

        model = make_model(y_train)
        model.fit(X_train, y_train)

        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)

        out = test_df[[
            "season", "round", "event_name", "team",
            "driver_a", "driver_b", target
        ]].copy()
        out["pred_prob"] = prob
        out["pred_label"] = pred
        # Reverse orientation (b vs a): antisymmetric features => exactly 1-p.
        rev = out.copy()
        rev["driver_a"], rev["driver_b"] = out["driver_b"].values, out["driver_a"].values
        rev[target] = 1 - out[target].values
        prob_rev = model.predict_proba(-X_test)[:, 1]  # genuinely re-scored reversed features
        rev["pred_prob"] = prob_rev
        rev["pred_label"] = (prob_rev >= 0.5).astype(int)
        preds.append(out)
        preds.append(rev)

    if not preds:
        return None, None

    pred_df = pd.concat(preds, ignore_index=True)
    y = pred_df[target]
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
    pair_df = build_pairwise_dataset(df)

    pair_path = PROCESSED_DIR / "pairwise_matchups.csv"
    pair_df.to_csv(pair_path, index=False)

    print(f"Saved pairwise dataset: {pair_path}")
    print(pair_df.head())

    quali_preds, quali_metrics = walk_forward(
        pair_df=pair_df,
        features=QUALI_FEATURES,
        target="quali_target",
        min_train_rows=40,
    )

    race_preds, race_metrics = walk_forward(
        pair_df=pair_df,
        features=RACE_FEATURES,
        target="race_target",
        min_train_rows=40,
    )

    if quali_preds is not None:
        outpath = PROCESSED_DIR / "pairwise_quali_preds.csv"
        quali_preds.to_csv(outpath, index=False)
        print("\nPairwise walk-forward Quali")
        print("Rows:", quali_metrics["rows"])
        print("Accuracy:", quali_metrics["accuracy"])
        print("Log loss:", quali_metrics["log_loss"])
        print(f"Saved: {outpath}")

    if race_preds is not None:
        outpath = PROCESSED_DIR / "pairwise_race_preds.csv"
        race_preds.to_csv(outpath, index=False)
        print("\nPairwise walk-forward Race Pace")
        print("Rows:", race_metrics["rows"])
        print("Accuracy:", race_metrics["accuracy"])
        print("Log loss:", race_metrics["log_loss"])
        print(f"Saved: {outpath}")


if __name__ == "__main__":
    main()