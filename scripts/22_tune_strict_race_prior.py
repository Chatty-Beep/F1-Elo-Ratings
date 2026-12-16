import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DIR


EPS = 1e-6
MIN_TRAIN_ROWS = 80


def clip_probs(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def logit(p):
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


def safe_recent_strength(x):
    if pd.isna(x):
        return 0.0
    return -float(x)


def safe_winrate(x):
    if pd.isna(x):
        return 0.5
    return float(x)


def compute_race_priors(
    df: pd.DataFrame,
    delta_shrink: float,
    win_alpha: float,
    win_beta: float,
) -> pd.DataFrame:
    df = df.sort_values(["driver", "season", "round", "event_name"]).copy()

    def per_driver(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()

        strengths = []
        winrates = []

        past_sum = 0.0
        past_n = 0.0
        past_wins = 0.0

        for _, row in g.iterrows():
            strengths.append(-(past_sum / (past_n + delta_shrink)))
            winrates.append((past_wins + win_alpha) / (past_n + win_alpha + win_beta))

            if pd.notna(row["race_pace_delta_sec"]) and pd.notna(row["racepace_h2h_win"]):
                past_sum += float(row["race_pace_delta_sec"])
                past_n += 1.0
                past_wins += float(row["racepace_h2h_win"])

        g["race_prior_strength_tuned"] = strengths
        g["race_prior_winrate_tuned"] = winrates
        return g

    cols = list(df.columns)
    return (
        df.groupby("driver", group_keys=False)[cols]
        .apply(per_driver)
        .reset_index(drop=True)
    )


def build_pairwise_race_dataset(df: pd.DataFrame) -> pd.DataFrame:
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

        for left, right in [(a, b), (b, a)]:
            valid_target = pd.notna(left.get("race_pace_delta_sec")) and pd.notna(right.get("race_pace_delta_sec"))

            rows.append({
                "season": left["season"],
                "round": left["round"],
                "event_name": left["event_name"],
                "team": left["team"],
                "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"],
                "driver_b": right["driver"],
                "target": float(left["racepace_h2h_win"]) if valid_target else np.nan,

                "delta_recent_strength": (
                    safe_recent_strength(left["rolling_race_pace_delta_mean"]) -
                    safe_recent_strength(right["rolling_race_pace_delta_mean"])
                ),
                "delta_recent_winrate": (
                    safe_winrate(left["rolling_racepace_h2h_winrate"]) -
                    safe_winrate(right["rolling_racepace_h2h_winrate"])
                ),
                "delta_global_prior_strength": (
                    float(left["race_prior_strength_tuned"]) -
                    float(right["race_prior_strength_tuned"])
                ),
                "delta_global_prior_winrate": (
                    float(left["race_prior_winrate_tuned"]) -
                    float(right["race_prior_winrate_tuned"])
                ),
            })

    return pd.DataFrame(rows)


FEATURES = [
    "delta_recent_strength",
    "delta_recent_winrate",
    "delta_global_prior_strength",
    "delta_global_prior_winrate",
]


def make_base_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.5,
            fit_intercept=False,
            max_iter=2000,
        ))
    ])


def fit_platt(train_df: pd.DataFrame, calib_c: float):
    y = train_df["target"].astype(int).values
    if pd.Series(y).nunique() < 2:
        return None

    x = logit(train_df["raw_prob"].values).reshape(-1, 1)

    model = LogisticRegression(
        C=calib_c,
        fit_intercept=True,
        max_iter=2000,
        solver="lbfgs"
    )
    model.fit(x, y)
    return model


def apply_platt(model, probs):
    if model is None:
        return clip_probs(probs)
    x = logit(probs).reshape(-1, 1)
    out = model.predict_proba(x)[:, 1]
    return clip_probs(out)


def walk_forward_race(pair_df: pd.DataFrame, calib_c: float, min_calib_rows: int):
    event_ids = sorted(pair_df["event_idx"].dropna().unique())
    preds = []

    for event_idx in event_ids:
        train_df = pair_df[pair_df["event_idx"] < event_idx].copy()
        test_df = pair_df[pair_df["event_idx"] == event_idx].copy()

        train_df = train_df.dropna(subset=FEATURES + ["target"])
        test_df = test_df.dropna(subset=FEATURES + ["target"])

        if len(train_df) < MIN_TRAIN_ROWS or len(test_df) == 0:
            continue
        if train_df["target"].nunique() < 2:
            continue

        X_train = train_df[FEATURES]
        y_train = train_df["target"].astype(int)
        X_test = test_df[FEATURES]

        base = make_base_model()
        base.fit(X_train, y_train)

        raw_prob = clip_probs(base.predict_proba(X_test)[:, 1])

        # calibration fitted only on past training predictions
        calib_train_raw = clip_probs(base.predict_proba(X_train)[:, 1])
        calib_train_df = pd.DataFrame({
            "raw_prob": calib_train_raw,
            "target": y_train.values,
        })

        if len(calib_train_df) >= min_calib_rows and calib_train_df["target"].nunique() == 2:
            calibrator = fit_platt(calib_train_df, calib_c=calib_c)
            calib_prob = apply_platt(calibrator, raw_prob)
        else:
            calib_prob = raw_prob

        out = test_df[[
            "season", "round", "event_name", "team", "driver_a", "driver_b", "target"
        ]].copy()
        out["raw_prob"] = raw_prob
        out["calib_prob"] = calib_prob
        preds.append(out)

    if not preds:
        return None

    pred_df = pd.concat(preds, ignore_index=True)
    y = pred_df["target"].astype(int).values
    raw_ll = log_loss(y, clip_probs(pred_df["raw_prob"].values))
    calib_ll = log_loss(y, clip_probs(pred_df["calib_prob"].values))

    return {
        "rows": len(pred_df),
        "raw_log_loss": raw_ll,
        "calib_log_loss": calib_ll,
        "pred_df": pred_df,
    }


def main():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    grid = {
        "delta_shrink": [6.0, 8.0, 10.0, 12.0],
        "win_alpha": [1.0, 2.0, 3.0],
        "win_beta": [1.0, 2.0, 3.0],
        "calib_c": [0.1, 0.25, 0.5, 1.0],
        "min_calib_rows": [80, 100, 120],
    }

    results = []
    best = None
    best_ll = np.inf

    combos = list(itertools.product(
        grid["delta_shrink"],
        grid["win_alpha"],
        grid["win_beta"],
        grid["calib_c"],
        grid["min_calib_rows"],
    ))

    print(f"Trying {len(combos)} parameter combinations...")

    for delta_shrink, win_alpha, win_beta, calib_c, min_calib_rows in combos:
        tuned = compute_race_priors(
            df,
            delta_shrink=delta_shrink,
            win_alpha=win_alpha,
            win_beta=win_beta,
        )
        pair_df = build_pairwise_race_dataset(tuned)
        out = walk_forward_race(pair_df, calib_c=calib_c, min_calib_rows=min_calib_rows)

        if out is None:
            continue

        row = {
            "delta_shrink": delta_shrink,
            "win_alpha": win_alpha,
            "win_beta": win_beta,
            "calib_c": calib_c,
            "min_calib_rows": min_calib_rows,
            "rows": out["rows"],
            "raw_log_loss": round(out["raw_log_loss"], 6),
            "calib_log_loss": round(out["calib_log_loss"], 6),
        }
        results.append(row)

        if out["calib_log_loss"] < best_ll:
            best_ll = out["calib_log_loss"]
            best = {
                "params": row,
                "pred_df": out["pred_df"],
            }

    results_df = pd.DataFrame(results).sort_values("calib_log_loss").reset_index(drop=True)
    results_out = PROCESSED_DIR / "strict_race_prior_tuning_results.csv"
    results_df.to_csv(results_out, index=False)

    print("\nTop tuning results:\n")
    print(results_df.head(10))

    print("\nBest parameters:\n")
    print(best["params"])

    best_pred_out = PROCESSED_DIR / "strict_race_prior_tuned_best_preds.csv"
    best["pred_df"].to_csv(best_pred_out, index=False)

    print(f"\nSaved tuning table: {results_out}")
    print(f"Saved best predictions: {best_pred_out}")


if __name__ == "__main__":
    main()