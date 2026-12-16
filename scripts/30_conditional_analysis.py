"""
Script 30 — Conditional performance analysis.

Slices model performance along four axes to identify where the model is strong/weak:

  1. H2H history depth  — how many prior races has this pair competed together?
                          Bins: [0,3), [3,8), [8,15), [15+)
  2. Track cluster      — street / high_speed / traction / power_balanced
  3. Season             — 2023 train → 2023 test (within-year WF)
                          vs 2023 train → 2024 test (true season holdout)
  4. Lead/trail         — is driver_a the dominant driver (prior_wr > 0.65)?
                          Bins: dominant (>0.65), contested (0.35–0.65), trailing (<0.35)

Saves:
  data/processed/conditional_performance.csv
  data/processed/season_holdout_results.csv
  data/processed/plots/conditional_*.png
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DIR
from src.evaluation.metrics import normalise, dedup, compute_metrics, EPS
from src.ratings.field_elo import get_track_cluster

BEST_MODELS = [
    ("quali", "quali_calib_prior", "calibrated_pairwise_quali_prior_preds.csv"),
    ("quali", "quali_orthogonal",  "orthogonal_quali_best_preds.csv"),
    ("quali", "quali_multistack",  "multistack_quali_best_preds.csv"),
    ("race",  "race_tuned_prior",  "strict_race_prior_tuned_best_preds.csv"),
    ("race",  "race_orthogonal",   "orthogonal_race_best_preds.csv"),
    ("race",  "race_multistack",   "multistack_race_best_preds.csv"),
]

H2H_DEPTH_BINS = [0, 3, 8, 15, 999]
H2H_DEPTH_LABELS = ["0-2", "3-7", "8-14", "15+"]


def load_processed():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    return df


def compute_h2h_depth(wdt: pd.DataFrame, task: str) -> pd.DataFrame:
    """
    For each (driver, season, round), count how many prior rounds this driver
    had a valid H2H observation.  Returns driver-level depth table.
    """
    wdt = wdt.sort_values(["driver", "season", "round"]).copy()
    valid_col = "quali_delta_sec" if task == "quali" else "race_pace_delta_sec"

    wdt["h2h_depth"] = wdt.groupby("driver")[valid_col].transform(
        lambda s: s.notna().cumsum().shift(1).fillna(0)
    ).astype(int)
    return wdt[["season", "round", "event_name", "driver", "h2h_depth"]]


def add_metadata(pred_df: pd.DataFrame, wdt: pd.DataFrame, task: str) -> pd.DataFrame:
    depth_df = compute_h2h_depth(wdt, task)

    # merge depth for driver_a
    depth_a = depth_df.rename(columns={"driver": "driver_a", "h2h_depth": "depth_a"})
    depth_b = depth_df.rename(columns={"driver": "driver_b", "h2h_depth": "depth_b"})
    pred_df = pred_df.merge(
        depth_a[["season", "round", "driver_a", "depth_a"]],
        on=["season", "round", "driver_a"], how="left"
    )
    pred_df = pred_df.merge(
        depth_b[["season", "round", "driver_b", "depth_b"]],
        on=["season", "round", "driver_b"], how="left"
    )
    pred_df["depth_min"] = pred_df[["depth_a", "depth_b"]].min(axis=1)

    # track cluster
    pred_df["track_cluster"] = [
        get_track_cluster(s, n)
        for s, n in zip(pred_df["season"], pred_df["event_name"])
    ]

    # prior win rate (from wdt — use driver_a's expanding prior_winrate)
    prior_col = "quali_prior_winrate" if task == "quali" else "race_prior_winrate"
    prior_a = wdt[["season", "round", "driver", prior_col]].rename(
        columns={"driver": "driver_a", prior_col: "prior_wr_a"}
    )
    pred_df = pred_df.merge(
        prior_a[["season", "round", "driver_a", "prior_wr_a"]],
        on=["season", "round", "driver_a"], how="left"
    )
    pred_df["prior_wr_a"] = pred_df["prior_wr_a"].fillna(0.5)

    return pred_df


def slice_metrics(df: pd.DataFrame, col: str, labels: list, bins) -> pd.DataFrame:
    df = df.copy()
    df["_bin"] = pd.cut(df[col], bins=bins, labels=labels, right=False, include_lowest=True)
    rows = []
    for lbl in labels:
        sub = df[df["_bin"] == lbl].dropna(subset=["target", "prob"])
        if len(sub) < 5:
            continue
        y = sub["target"].values.astype(int)
        p = np.clip(sub["prob"].values, EPS, 1 - EPS)
        rows.append({
            "slice": lbl, "n": len(sub),
            "log_loss": round(log_loss(y, p), 5),
            "brier": round(brier_score_loss(y, p), 5),
            "accuracy": round((y == (p >= 0.5).astype(int)).mean(), 4),
        })
    return pd.DataFrame(rows)


def season_holdout(wdt: pd.DataFrame, task: str) -> dict:
    """
    Walk-forward trained purely on 2023, evaluated on 2024.
    Uses the same feature set as the best baseline model.
    """
    from src.ratings.elo import add_event_index

    target_col = "quali_h2h_win" if task == "quali" else "racepace_h2h_win"
    delta_col  = "quali_delta_sec" if task == "quali" else "race_pace_delta_sec"
    recent_col = "rolling_quali_delta_mean" if task == "quali" else "rolling_race_pace_delta_mean"
    rwr_col    = "rolling_quali_h2h_winrate" if task == "quali" else "rolling_racepace_h2h_winrate"
    pstr_col   = "quali_prior_strength" if task == "quali" else "race_prior_strength"
    pwr_col    = "quali_prior_winrate" if task == "quali" else "race_prior_winrate"

    wdt = add_event_index(wdt)
    rows = []

    for (season, rnd, event_name, team), grp in wdt.groupby(
        ["season", "round", "event_name", "team"], sort=True
    ):
        if len(grp) != 2:
            continue
        grp = grp.sort_values("driver").reset_index(drop=True)
        a, b = grp.iloc[0], grp.iloc[1]
        for left, right in [(a, b), (b, a)]:
            valid = pd.notna(left.get(delta_col)) and pd.notna(right.get(delta_col))
            rows.append({
                "season": season, "round": rnd, "event_name": event_name,
                "team": team, "event_idx": int(left["event_idx"]),
                "driver_a": left["driver"], "driver_b": right["driver"],
                "target": float(left[target_col]) if valid else np.nan,
                "f1": -float(left[recent_col]) if pd.notna(left.get(recent_col)) else 0.0,
                "f2": float(left.get(rwr_col, 0.5)) if pd.notna(left.get(rwr_col)) else 0.5,
                "f3": -float(right[recent_col]) if pd.notna(right.get(recent_col)) else 0.0,
                "f4": float(right.get(rwr_col, 0.5)) if pd.notna(right.get(rwr_col)) else 0.5,
                "f5": float(left.get(pstr_col, 0.0)) if pd.notna(left.get(pstr_col)) else 0.0,
                "f6": float(left.get(pwr_col, 0.5)) if pd.notna(left.get(pwr_col)) else 0.5,
                "f7": float(right.get(pstr_col, 0.0)) if pd.notna(right.get(pstr_col)) else 0.0,
                "f8": float(right.get(pwr_col, 0.5)) if pd.notna(right.get(pwr_col)) else 0.5,
            })

    pair_df = pd.DataFrame(rows)
    feats = ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"]

    train = pair_df[pair_df["season"] == 2023].dropna(subset=feats + ["target"])
    test  = pair_df[pair_df["season"] == 2024].dropna(subset=feats + ["target"])

    if len(train) < 50 or len(test) == 0:
        return {"error": "insufficient data"}

    if train["target"].nunique() < 2:
        return {"error": "single class in train"}

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, fit_intercept=False, max_iter=2000)),
    ])
    model.fit(train[feats], train["target"].astype(int))

    p = np.clip(model.predict_proba(test[feats])[:, 1], EPS, 1 - EPS)
    y = test["target"].astype(int).values

    # also compute walk-forward on 2024 only (within-year baseline)
    wf_preds = []
    event_ids = sorted(pair_df[pair_df["season"] == 2024]["event_idx"].unique())
    for eid in event_ids:
        tr = pair_df[pair_df["event_idx"] < eid].dropna(subset=feats + ["target"])
        te = pair_df[(pair_df["event_idx"] == eid) & (pair_df["season"] == 2024)].dropna(subset=feats + ["target"])
        if len(tr) < 60 or len(te) == 0 or tr["target"].nunique() < 2:
            continue
        m = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.5, fit_intercept=False, max_iter=2000))])
        m.fit(tr[feats], tr["target"].astype(int))
        pw = np.clip(m.predict_proba(te[feats])[:, 1], EPS, 1 - EPS)
        out = te[["season", "round", "team", "driver_a", "driver_b", "target"]].copy()
        out["prob"] = pw
        wf_preds.append(out)

    if wf_preds:
        wf_df = pd.concat(wf_preds)
        wf_df = dedup(wf_df)
        wf_y = wf_df["target"].astype(int).values
        wf_p = np.clip(wf_df["prob"].values, EPS, 1 - EPS)
        wf_ll = log_loss(wf_y, wf_p)
    else:
        wf_ll = np.nan

    # dedup for holdout
    test_out = test[["season", "round", "team", "driver_a", "driver_b", "target"]].copy()
    test_out["prob"] = p
    test_out = dedup(test_out)
    y2 = test_out["target"].astype(int).values
    p2 = np.clip(test_out["prob"].values, EPS, 1 - EPS)

    return {
        "holdout_log_loss":   round(log_loss(y2, p2), 5),
        "walkforward_2024_ll": round(wf_ll, 5) if not np.isnan(wf_ll) else None,
        "n_train": len(train),
        "n_test":  len(test_out),
    }


def plot_slices(df: pd.DataFrame, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(df))
    bars = ax.bar(x, df["log_loss"], width=0.5, color="steelblue", alpha=0.75)
    ax.axhline(0.6931, color="red", ls="--", lw=1, label="Null (0.5 pred)")
    for bar, n in zip(bars, df["n"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["slice"].astype(str), rotation=25, ha="right")
    ax.set_ylabel("Log-loss (lower is better)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    plot_dir = PROCESSED_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    wdt = load_processed()
    all_cond_rows = []
    holdout_rows = []

    holdout_done = set()
    for task, label, fname in BEST_MODELS:
        path = PROCESSED_DIR / fname
        if not path.exists():
            print(f"SKIP {fname}")
            continue

        pred_df = dedup(normalise(pd.read_csv(path)))
        pred_df = add_metadata(pred_df, wdt, task)

        print(f"\n{'='*60}")
        print(f"TASK: {task.upper()}  model={label}")
        print(f"{'='*60}")

        # --- slice 1: H2H depth ---
        depth_slices = slice_metrics(
            pred_df, "depth_min",
            labels=H2H_DEPTH_LABELS,
            bins=H2H_DEPTH_BINS,
        )
        print("\nH2H history depth slices:")
        print(depth_slices.to_string(index=False))
        for _, r in depth_slices.iterrows():
            all_cond_rows.append({"task": task, "model": label, "slice_type": "h2h_depth",
                                   **r.to_dict()})
        plot_slices(depth_slices, f"{task} — log-loss by H2H depth", plot_dir / f"cond_h2h_{task}.png")

        # --- slice 2: track cluster (categorical, use groupby directly) ---
        cluster_rows = []
        for cl in ["street", "high_speed", "traction", "power_balanced"]:
            sub = pred_df[pred_df["track_cluster"] == cl].dropna(subset=["target", "prob"])
            if len(sub) < 3:
                continue
            y = sub["target"].values.astype(int)
            p = np.clip(sub["prob"].values, EPS, 1 - EPS)
            cluster_rows.append({
                "slice": cl, "n": len(sub),
                "log_loss": round(log_loss(y, p), 5),
                "brier": round(brier_score_loss(y, p), 5),
                "accuracy": round((y == (p >= 0.5).astype(int)).mean(), 4),
            })
        cluster_df = pd.DataFrame(cluster_rows)
        print("\nTrack cluster slices:")
        print(cluster_df.to_string(index=False))
        for _, r in cluster_df.iterrows():
            all_cond_rows.append({"task": task, "model": label, "slice_type": "track_cluster",
                                   **r.to_dict()})
        if not cluster_df.empty:
            plot_slices(cluster_df, f"{task} — log-loss by track cluster", plot_dir / f"cond_cluster_{task}.png")

        # --- slice 3: lead vs trail ---
        lead_bins   = [0.0, 0.35, 0.65, 1.01]
        lead_labels = ["trailing_a (<0.35)", "contested (0.35-0.65)", "dominant_a (>0.65)"]
        lead_slices = slice_metrics(pred_df, "prior_wr_a", labels=lead_labels, bins=lead_bins)
        print("\nLead/trail slices (based on driver_a prior win rate):")
        print(lead_slices.to_string(index=False))
        for _, r in lead_slices.iterrows():
            all_cond_rows.append({"task": task, "model": label, "slice_type": "lead_trail",
                                   **r.to_dict()})
        if not lead_slices.empty:
            plot_slices(lead_slices, f"{task} — log-loss by dominance", plot_dir / f"cond_lead_{task}.png")

        # --- season holdout (run once per task; baseline-only) ---
        if task not in holdout_done:
            print("\nSeason holdout (train=2023, test=2024):")
            holdout = season_holdout(wdt, task)
            holdout["task"] = task
            holdout_rows.append(holdout)
            for k, v in holdout.items():
                print(f"  {k}: {v}")
            holdout_done.add(task)

    out_cond = PROCESSED_DIR / "conditional_performance.csv"
    pd.DataFrame(all_cond_rows).to_csv(out_cond, index=False)
    print(f"\nSaved: {out_cond}")

    out_holdout = PROCESSED_DIR / "season_holdout_results.csv"
    pd.DataFrame(holdout_rows).to_csv(out_holdout, index=False)
    print(f"Saved: {out_holdout}")


if __name__ == "__main__":
    main()
