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


EPS = 1e-6
MIN_TRAIN_ROWS = 120
STACK_C = 0.25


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


def load_driver_history_counts() -> pd.DataFrame:
    """
    Build leakage-safe pre-event history counts for each driver,
    then convert to symmetric pairwise rows.
    """
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    df = add_event_index(df)
    df = df.sort_values(["driver", "season", "round", "event_name"]).copy()

    df["quali_history_n_pre"] = (
        df.groupby("driver")["quali_h2h_win"]
        .transform(lambda s: s.notna().cumsum().shift(1).fillna(0))
    )

    df["race_history_n_pre"] = (
        df.groupby("driver")["racepace_h2h_win"]
        .transform(lambda s: s.notna().cumsum().shift(1).fillna(0))
    )

    rows = []

    for (_, _, _, team), grp in df.groupby(["season", "round", "event_name", "team"], sort=True):
        if len(grp) != 2:
            continue

        grp = grp.sort_values("driver").reset_index(drop=True)
        a = grp.iloc[0]
        b = grp.iloc[1]

        for left, right in [(a, b), (b, a)]:
            rows.append({
                "season": left["season"],
                "round": left["round"],
                "event_name": left["event_name"],
                "team": left["team"],
                "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"],
                "driver_b": right["driver"],

                "quali_prior_hist_a_pre": float(left["quali_history_n_pre"]),
                "quali_prior_hist_b_pre": float(right["quali_history_n_pre"]),
                "quali_prior_hist_total_pre": float(left["quali_history_n_pre"] + right["quali_history_n_pre"]),
                "quali_prior_hist_diff_pre": float(left["quali_history_n_pre"] - right["quali_history_n_pre"]),

                "race_prior_hist_a_pre": float(left["race_history_n_pre"]),
                "race_prior_hist_b_pre": float(right["race_history_n_pre"]),
                "race_prior_hist_total_pre": float(left["race_history_n_pre"] + right["race_history_n_pre"]),
                "race_prior_hist_diff_pre": float(left["race_history_n_pre"] - right["race_history_n_pre"]),
            })

    return pd.DataFrame(rows)


def load_elo_count_features() -> pd.DataFrame:
    elo = pd.read_csv(PROCESSED_DIR / "elo_symmetric_matchups.csv")

    keep = [
        "season", "round", "event_name", "team", "driver_a", "driver_b",
        "quali_elo_matches_a_pre", "quali_elo_matches_b_pre",
        "race_elo_matches_a_pre", "race_elo_matches_b_pre",
    ]
    elo = elo[keep].copy()

    elo["quali_elo_hist_total_pre"] = elo["quali_elo_matches_a_pre"] + elo["quali_elo_matches_b_pre"]
    elo["quali_elo_hist_diff_pre"] = elo["quali_elo_matches_a_pre"] - elo["quali_elo_matches_b_pre"]

    elo["race_elo_hist_total_pre"] = elo["race_elo_matches_a_pre"] + elo["race_elo_matches_b_pre"]
    elo["race_elo_hist_diff_pre"] = elo["race_elo_matches_a_pre"] - elo["race_elo_matches_b_pre"]

    return elo


def load_quali_predictions() -> pd.DataFrame:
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
    return df


def load_race_predictions() -> pd.DataFrame:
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
    return df


def build_meta_dataset(task: str) -> pd.DataFrame:
    if task == "quali":
        preds = load_quali_predictions()
        prior_total_col = "quali_prior_hist_total_pre"
        prior_diff_col = "quali_prior_hist_diff_pre"
        elo_total_col = "quali_elo_hist_total_pre"
        elo_diff_col = "quali_elo_hist_diff_pre"
    elif task == "race":
        preds = load_race_predictions()
        prior_total_col = "race_prior_hist_total_pre"
        prior_diff_col = "race_prior_hist_diff_pre"
        elo_total_col = "race_elo_hist_total_pre"
        elo_diff_col = "race_elo_hist_diff_pre"
    else:
        raise ValueError("task must be 'quali' or 'race'")

    hist = load_driver_history_counts()
    elo_counts = load_elo_count_features()

    merge_keys = ["season", "round", "event_name", "team", "driver_a", "driver_b"]

    df = preds.merge(hist, on=merge_keys, how="left")
    df = df.merge(elo_counts, on=merge_keys, how="left")

    if "event_idx" in df.columns:
        df = df.drop(columns=["event_idx"])
    df = add_event_index(df)

    df["prior_prob"] = clip_probs(df["prior_prob"].values)
    df["elo_prob"] = clip_probs(df["elo_prob"].values)

    df[prior_total_col] = df[prior_total_col].fillna(0.0)
    df[prior_diff_col] = df[prior_diff_col].fillna(0.0)
    df[elo_total_col] = df[elo_total_col].fillna(0.0)
    df[elo_diff_col] = df[elo_diff_col].fillna(0.0)

    # Core meta features
    df["prior_logit"] = logit(df["prior_prob"].values)
    df["elo_logit"] = logit(df["elo_prob"].values)

    df["log_prior_hist_total"] = np.log1p(df[prior_total_col].values)
    df["log_elo_hist_total"] = np.log1p(df[elo_total_col].values)

    df["prior_hist_diff"] = df[prior_diff_col].values
    df["elo_hist_diff"] = df[elo_diff_col].values

    df["abs_prob_gap"] = np.abs(df["prior_prob"].values - df["elo_prob"].values)

    # Experience-weighted interactions
    df["prior_logit_x_hist"] = df["prior_logit"] * df["log_prior_hist_total"]
    df["elo_logit_x_hist"] = df["elo_logit"] * df["log_elo_hist_total"]

    df["prior_logit_x_gap"] = df["prior_logit"] * df["abs_prob_gap"]
    df["elo_logit_x_gap"] = df["elo_logit"] * df["abs_prob_gap"]

    return df


# Only antisymmetric features: swapping driver_a <-> driver_b negates every
# feature value. Combined with fit_intercept=False, this guarantees
# p(a beats b) + p(b beats a) = 1 for every pair.
META_FEATURES = [
    "prior_logit",
    "elo_logit",
    "prior_hist_diff",
    "elo_hist_diff",
    "prior_logit_x_hist",   # antisymmetric x symmetric -> antisymmetric
    "elo_logit_x_hist",
    "prior_logit_x_gap",
    "elo_logit_x_gap",
]


def make_stack_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=STACK_C,
            fit_intercept=False,
            max_iter=3000,
            solver="lbfgs"
        ))
    ])


def choose_fallback_base(train_df: pd.DataFrame) -> str:
    if len(train_df) == 0 or train_df["y"].nunique() < 2:
        return "prior"

    y = train_df["y"].astype(int).values
    prior_loss = log_loss(y, clip_probs(train_df["prior_prob"].values))
    elo_loss = log_loss(y, clip_probs(train_df["elo_prob"].values))

    return "prior" if prior_loss <= elo_loss else "elo"


def walk_forward_stack(df: pd.DataFrame, min_train_rows: int = MIN_TRAIN_ROWS):
    event_ids = sorted(df["event_idx"].dropna().unique())
    preds = []
    params = []

    for event_idx in event_ids:
        train_df = df[df["event_idx"] < event_idx].copy()
        test_df = df[df["event_idx"] == event_idx].copy()

        if len(test_df) == 0:
            continue

        use_fallback = (
            len(train_df) < min_train_rows
            or train_df["y"].nunique() < 2
        )

        if use_fallback:
            base_choice = choose_fallback_base(train_df)

            if base_choice == "prior":
                stack_prob = clip_probs(test_df["prior_prob"].values)
            else:
                stack_prob = clip_probs(test_df["elo_prob"].values)

            stack_label = (stack_prob >= 0.5).astype(int)

            params.append({
                "event_idx": int(event_idx),
                "season": int(test_df["season"].iloc[0]),
                "round": int(test_df["round"].iloc[0]),
                "event_name": test_df["event_name"].iloc[0],
                "mode": "fallback",
                "fallback_base": base_choice,
                "train_rows": int(len(train_df)),
                "intercept": np.nan,
                "coef_prior_logit": np.nan,
                "coef_elo_logit": np.nan,
            })
        else:
            model = make_stack_model()
            X_train = train_df[META_FEATURES]
            y_train = train_df["y"].astype(int)

            X_test = test_df[META_FEATURES]

            model.fit(X_train, y_train)

            stack_prob = model.predict_proba(X_test)[:, 1]
            stack_prob = clip_probs(stack_prob)
            stack_label = (stack_prob >= 0.5).astype(int)

            clf = model.named_steps["clf"]
            params.append({
                "event_idx": int(event_idx),
                "season": int(test_df["season"].iloc[0]),
                "round": int(test_df["round"].iloc[0]),
                "event_name": test_df["event_name"].iloc[0],
                "mode": "stack",
                "fallback_base": "",
                "train_rows": int(len(train_df)),
                "intercept": float(clf.intercept_[0]),
                "coef_prior_logit": float(clf.coef_[0][0]),
                "coef_elo_logit": float(clf.coef_[0][1]),
            })

        out = test_df[[
            "season", "round", "event_name", "team",
            "driver_a", "driver_b", "y",
            "prior_prob", "elo_prob",
            "log_prior_hist_total", "log_elo_hist_total",
            "prior_hist_diff", "elo_hist_diff",
            "abs_prob_gap"
        ]].copy()
        out["stack_prob"] = stack_prob
        out["stack_label"] = stack_label
        out["mode_used"] = params[-1]["mode"]
        out["fallback_base"] = params[-1]["fallback_base"]
        preds.append(out)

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
    df = build_meta_dataset(task)
    pred_df, params_df, metrics = walk_forward_stack(df, min_train_rows=MIN_TRAIN_ROWS)

    pred_out = PROCESSED_DIR / f"experience_stack_{task}_preds.csv"
    params_out = PROCESSED_DIR / f"experience_stack_{task}_params.csv"

    pred_df.to_csv(pred_out, index=False)
    params_df.to_csv(params_out, index=False)

    print(f"\nExperience-aware stacked model — {task}")
    print("Rows:", metrics["rows"])
    print("Prior accuracy:", metrics["prior_accuracy"])
    print("Prior log loss:", metrics["prior_log_loss"])
    print("Elo accuracy:", metrics["elo_accuracy"])
    print("Elo log loss:", metrics["elo_log_loss"])
    print("Stack accuracy:", metrics["stack_accuracy"])
    print("Stack log loss:", metrics["stack_log_loss"])
    print(f"Saved predictions: {pred_out}")
    print(f"Saved params: {params_out}")


def main():
    run_task("quali")
    run_task("race")


if __name__ == "__main__":
    main()