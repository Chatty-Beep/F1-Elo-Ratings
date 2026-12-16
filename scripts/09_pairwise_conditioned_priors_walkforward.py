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


def safe_strength(x):
    return 0.0 if pd.isna(x) else x


def safe_winrate(x):
    return 0.5 if pd.isna(x) else x


def safe_bucket(x):
    """Bucket gate (0/1) for a circuit; NaN when the circuit has no profile.

    ``is_*_track`` is NaN when the circuit has no established demand profile
    (see src/features/add_track_buckets.py), e.g. a brand-new circuit.

    FINAL RULING (REBUILD_ORDER.md, D1): return ``np.nan`` for unknown input.
    ``bucket*_active`` is a multiplicative GATE, not a feature
    (``delta_ctx1_strength * bucket1_active``).  Returning 0 would file an
    unprofiled circuit under the well-populated "known not high-speed" class,
    indistinguishable from a real non-high-speed event, and a raw 0 also
    standardises to a definite non-zero contribution under StandardScaler.
    NaN propagates through the gate into the ``*_active`` features, so the
    ``dropna(subset=FEATURES)`` in ``walk_forward`` excises the row -- an
    auditable abstention rather than an invisible wrong value.

    The change is three-part and ships together:
      1. this function returns NaN (known values still return int 0/1);
      2. ``report_track_profile_drops`` prints, before that dropna, how many
         rows are dropped for a missing track profile, by event;
      3. downstream blends (scripts/10) report events where a member has no
         prediction instead of silently averaging over the survivors.
    The gate is shared by both drivers of a pairing, so the pairwise feature
    stays antisymmetric.
    """
    return np.nan if pd.isna(x) else int(x)


def build_pairwise(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    df = add_event_index(df)
    rows = []

    for (_, _, _, team), grp in df.groupby(["season", "round", "event_name", "team"], sort=True):
        if len(grp) != 2:
            continue

        grp = grp.sort_values("driver").reset_index(drop=True)
        a = grp.iloc[0]
        b = grp.iloc[1]

        for left, right in [(a, b), (b, a)]:
            row = {
                "season": left["season"],
                "round": left["round"],
                "event_name": left["event_name"],
                "team": team,
                "event_idx": left["event_idx"],
                "driver_a": left["driver"],
                "driver_b": right["driver"],
                "target": int(left[target_col]) if pd.notna(left[target_col]) else np.nan,
            }

            # Global priors + recent form
            if target_col == "quali_h2h_win":
                row["delta_recent_strength"] = (
                    (-left["rolling_quali_delta_mean"] if pd.notna(left["rolling_quali_delta_mean"]) else 0.0)
                    - (-right["rolling_quali_delta_mean"] if pd.notna(right["rolling_quali_delta_mean"]) else 0.0)
                )
                row["delta_recent_winrate"] = safe_winrate(left["rolling_quali_h2h_winrate"]) - safe_winrate(right["rolling_quali_h2h_winrate"])
                row["delta_prior_strength"] = safe_strength(left["quali_prior_strength"]) - safe_strength(right["quali_prior_strength"])
                row["delta_prior_winrate"] = safe_winrate(left["quali_prior_winrate"]) - safe_winrate(right["quali_prior_winrate"])

                # Conditioned priors
                row["delta_ctx1_strength"] = safe_strength(left["quali_high_speed_prior_strength"]) - safe_strength(right["quali_high_speed_prior_strength"])
                row["delta_ctx1_winrate"] = safe_winrate(left["quali_high_speed_prior_winrate"]) - safe_winrate(right["quali_high_speed_prior_winrate"])

                row["delta_ctx2_strength"] = safe_strength(left["quali_traction_prior_strength"]) - safe_strength(right["quali_traction_prior_strength"])
                row["delta_ctx2_winrate"] = safe_winrate(left["quali_traction_prior_winrate"]) - safe_winrate(right["quali_traction_prior_winrate"])

                row["bucket1_active"] = safe_bucket(left["is_high_speed_track"])
                row["bucket2_active"] = safe_bucket(left["is_traction_track"])

            else:
                row["delta_recent_strength"] = (
                    (-left["rolling_race_pace_delta_mean"] if pd.notna(left["rolling_race_pace_delta_mean"]) else 0.0)
                    - (-right["rolling_race_pace_delta_mean"] if pd.notna(right["rolling_race_pace_delta_mean"]) else 0.0)
                )
                row["delta_recent_winrate"] = safe_winrate(left["rolling_racepace_h2h_winrate"]) - safe_winrate(right["rolling_racepace_h2h_winrate"])
                row["delta_prior_strength"] = safe_strength(left["race_prior_strength"]) - safe_strength(right["race_prior_strength"])
                row["delta_prior_winrate"] = safe_winrate(left["race_prior_winrate"]) - safe_winrate(right["race_prior_winrate"])

                row["delta_ctx1_strength"] = safe_strength(left["race_traction_prior_strength"]) - safe_strength(right["race_traction_prior_strength"])
                row["delta_ctx1_winrate"] = safe_winrate(left["race_traction_prior_winrate"]) - safe_winrate(right["race_traction_prior_winrate"])

                row["delta_ctx2_strength"] = safe_strength(left["race_high_deg_prior_strength"]) - safe_strength(right["race_high_deg_prior_strength"])
                row["delta_ctx2_winrate"] = safe_winrate(left["race_high_deg_prior_winrate"]) - safe_winrate(right["race_high_deg_prior_winrate"])

                row["bucket1_active"] = safe_bucket(left["is_traction_track"])
                row["bucket2_active"] = safe_bucket(left["is_high_deg_track"])

            # Gate conditioned priors by whether that bucket is active this weekend
            row["delta_ctx1_strength_active"] = row["delta_ctx1_strength"] * row["bucket1_active"]
            row["delta_ctx1_winrate_active"] = row["delta_ctx1_winrate"] * row["bucket1_active"]
            row["delta_ctx2_strength_active"] = row["delta_ctx2_strength"] * row["bucket2_active"]
            row["delta_ctx2_winrate_active"] = row["delta_ctx2_winrate"] * row["bucket2_active"]

            rows.append(row)

    return pd.DataFrame(rows)


FEATURES = [
    "delta_recent_strength",
    "delta_recent_winrate",
    "delta_prior_strength",
    "delta_prior_winrate",
    "delta_ctx1_strength_active",
    "delta_ctx1_winrate_active",
    "delta_ctx2_strength_active",
    "delta_ctx2_winrate_active",
]


def report_track_profile_drops(pair_df: pd.DataFrame, label: str) -> int:
    """Print rows that walk_forward's dropna will drop for a missing track profile."""
    miss = pair_df["bucket1_active"].isna() | pair_df["bucket2_active"].isna()
    n = int(miss.sum())
    if n == 0:
        print(f"[{label}] 0 rows dropped for missing track profile")
        return 0
    print(f"[{label}] {n} rows dropped for missing track profile (of {len(pair_df)}), by event:")
    by_event = (
        pair_df[miss].groupby(["season", "round", "event_name"]).size().rename("rows").reset_index()
    )
    for r in by_event.itertuples(index=False):
        print(f"[{label}]   {r.season} R{r.round} {r.event_name}: {r.rows} rows")
    return n


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.5,
            max_iter=2000,
            fit_intercept=False
        ))
    ])


def walk_forward(pair_df: pd.DataFrame, min_train_rows: int = 80):
    event_ids = sorted(pair_df["event_idx"].dropna().unique())
    preds = []

    for event_idx in event_ids:
        train_df = pair_df[pair_df["event_idx"] < event_idx].copy()
        test_df = pair_df[pair_df["event_idx"] == event_idx].copy()

        train_df = train_df.dropna(subset=FEATURES + ["target"])
        test_df = test_df.dropna(subset=FEATURES + ["target"])

        if len(train_df) < min_train_rows or len(test_df) == 0:
            continue
        if train_df["target"].nunique() < 2:
            continue

        X_train = train_df[FEATURES]
        y_train = train_df["target"]

        X_test = test_df[FEATURES]
        y_test = test_df["target"]

        model = make_model()
        model.fit(X_train, y_train)

        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)

        out = test_df[["season", "round", "event_name", "team", "driver_a", "driver_b", "target"]].copy()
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

    pair_quali = build_pairwise(df, "quali_h2h_win")
    pair_race = build_pairwise(df, "racepace_h2h_win")

    out_q_ds = PROCESSED_DIR / "pairwise_quali_conditioned_dataset.csv"
    out_r_ds = PROCESSED_DIR / "pairwise_race_conditioned_dataset.csv"
    pair_quali.to_csv(out_q_ds, index=False)
    pair_race.to_csv(out_r_ds, index=False)

    print(f"Saved: {out_q_ds}")
    print(f"Saved: {out_r_ds}")

    report_track_profile_drops(pair_quali, "stage09 quali")
    report_track_profile_drops(pair_race, "stage09 race")

    quali_preds, quali_metrics = walk_forward(pair_quali, min_train_rows=80)
    race_preds, race_metrics = walk_forward(pair_race, min_train_rows=80)

    if quali_preds is not None:
        outpath = PROCESSED_DIR / "pairwise_quali_conditioned_preds.csv"
        quali_preds.to_csv(outpath, index=False)
        print("\nConditioned prior model — Quali")
        print("Rows:", quali_metrics["rows"])
        print("Accuracy:", quali_metrics["accuracy"])
        print("Log loss:", quali_metrics["log_loss"])
        print(f"Saved: {outpath}")

    if race_preds is not None:
        outpath = PROCESSED_DIR / "pairwise_race_conditioned_preds.csv"
        race_preds.to_csv(outpath, index=False)
        print("\nConditioned prior model — Race Pace")
        print("Rows:", race_metrics["rows"])
        print("Accuracy:", race_metrics["accuracy"])
        print("Log loss:", race_metrics["log_loss"])
        print(f"Saved: {outpath}")


if __name__ == "__main__":
    main()
