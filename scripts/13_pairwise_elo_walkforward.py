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
from src.selection import select_best
from src.ratings.elo import add_event_index


MIN_TRAIN_ROWS = 80


def safe_strength(x):
    return 0.0 if pd.isna(x) else float(x)


def safe_recent_strength(delta_value):
    # negative delta is better, so flip sign
    if pd.isna(delta_value):
        return 0.0
    return -float(delta_value)


def safe_winrate(x):
    return 0.5 if pd.isna(x) else float(x)


def build_pairwise_dataset(df: pd.DataFrame, task: str) -> pd.DataFrame:
    df = add_event_index(df)
    elo = pd.read_csv(PROCESSED_DIR / "elo_symmetric_matchups.csv")

    rows = []

    target_col = "quali_h2h_win" if task == "quali" else "racepace_h2h_win"
    delta_col = "quali_delta_sec" if task == "quali" else "race_pace_delta_sec"

    recent_delta_col = "rolling_quali_delta_mean" if task == "quali" else "rolling_race_pace_delta_mean"
    recent_wr_col = "rolling_quali_h2h_winrate" if task == "quali" else "rolling_racepace_h2h_winrate"

    prior_strength_col = "quali_prior_strength" if task == "quali" else "race_prior_strength"
    prior_wr_col = "quali_prior_winrate" if task == "quali" else "race_prior_winrate"

    elo_delta_col = "quali_elo_delta_pre" if task == "quali" else "race_elo_delta_pre"
    elo_prob_col = "quali_elo_prob_a" if task == "quali" else "race_elo_prob_a"
    elo_ma_col = "quali_elo_matches_a_pre" if task == "quali" else "race_elo_matches_a_pre"
    elo_mb_col = "quali_elo_matches_b_pre" if task == "quali" else "race_elo_matches_b_pre"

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

                "delta_prior_strength": (
                    safe_strength(left[prior_strength_col]) -
                    safe_strength(right[prior_strength_col])
                ),
                "delta_prior_winrate": (
                    safe_winrate(left[prior_wr_col]) -
                    safe_winrate(right[prior_wr_col])
                ),
            })

    pair_df = pd.DataFrame(rows)

    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    pair_df = pair_df.merge(
        elo[merge_keys + [elo_delta_col, elo_prob_col, elo_ma_col, elo_mb_col]],
        on=merge_keys,
        how="left"
    )

    pair_df["elo_delta_pre"] = pair_df[elo_delta_col]
    pair_df["elo_prob_pre"] = pair_df[elo_prob_col]
    pair_df["elo_match_diff_pre"] = pair_df[elo_ma_col] - pair_df[elo_mb_col]
    pair_df["elo_match_total_pre"] = pair_df[elo_ma_col] + pair_df[elo_mb_col]

    pair_df = pair_df.drop(columns=[elo_delta_col, elo_prob_col, elo_ma_col, elo_mb_col])

    return pair_df


QUALI_MODELS = {
    "recent_only": [
        "delta_recent_strength",
        "delta_recent_winrate",
    ],
    "elo_only": [
        "elo_delta_pre",
        "elo_match_diff_pre",
    ],
    "recent_plus_elo": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "elo_delta_pre",
        "elo_match_diff_pre",
    ],
    "recent_priors_plus_elo": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "delta_prior_strength",
        "delta_prior_winrate",
        "elo_delta_pre",
        "elo_match_diff_pre",
    ],
}

RACE_MODELS = {
    "recent_only": [
        "delta_recent_strength",
        "delta_recent_winrate",
    ],
    "elo_only": [
        "elo_delta_pre",
        "elo_match_diff_pre",
    ],
    "recent_plus_elo": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "elo_delta_pre",
        "elo_match_diff_pre",
    ],
    "recent_priors_plus_elo": [
        "delta_recent_strength",
        "delta_recent_winrate",
        "delta_prior_strength",
        "delta_prior_winrate",
        "elo_delta_pre",
        "elo_match_diff_pre",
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
        y_test = test_df["target"].astype(int)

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
    cands, cmplx = {}, {}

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

        pred_out = PROCESSED_DIR / f"elo_pairwise_{task_name}_{model_name}_preds.csv"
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

        cands[model_name] = pred_df
        cmplx[model_name] = len(features)

    best_model, sel_scores = select_best(cands, cmplx, label=task_name)
    if best_model is not None:
        best_preds = cands[best_model]
        best_log_loss = sel_scores[best_model]
        best_out = PROCESSED_DIR / f"elo_pairwise_{task_name}_best_preds.csv"
        best_preds.to_csv(best_out, index=False)
        print(f"\nBest {task_name} model by selection log loss (season<=cutoff): {best_model} ({best_log_loss:.10f})")
        print(f"Saved best predictions: {best_out}")

    return pd.DataFrame(results)


def main():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    pair_quali = build_pairwise_dataset(df, task="quali")
    pair_race = build_pairwise_dataset(df, task="race")

    quali_ds_out = PROCESSED_DIR / "elo_pairwise_quali_dataset.csv"
    race_ds_out = PROCESSED_DIR / "elo_pairwise_race_dataset.csv"
    pair_quali.to_csv(quali_ds_out, index=False)
    pair_race.to_csv(race_ds_out, index=False)

    print(f"Saved: {quali_ds_out}")
    print(f"Saved: {race_ds_out}")

    quali_results = run_task(pair_quali, QUALI_MODELS, "quali")
    race_results = run_task(pair_race, RACE_MODELS, "race")

    final_results = pd.concat([quali_results, race_results], ignore_index=True)
    outpath = PROCESSED_DIR / "elo_pairwise_ablation.csv"
    final_results.to_csv(outpath, index=False)

    print("\nElo pairwise walk-forward results\n")
    print(final_results[["task", "model", "n_features", "rows", "accuracy", "log_loss"]])
    print(f"\nSaved ablation table: {outpath}")


if __name__ == "__main__":
    main()