"""
Shared evaluation utilities used across scripts 27–32.

All metrics operate on deduped unique matchups (driver_a < driver_b alphabetically).
Symmetric row datasets report the same point metric but halved effective N, which
is why bootstrap CIs must use N_events not N_rows.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, accuracy_score


EPS = 1e-9

# ---------------------------------------------------------------------------
# Column normalisation
# ---------------------------------------------------------------------------

def get_prob_col(df: pd.DataFrame) -> str:
    for col in ["calib_prob", "stack_prob", "pred_prob", "raw_prob"]:
        if col in df.columns:
            return col
    raise ValueError(f"No prob column in {list(df.columns)}")


def get_target_col(df: pd.DataFrame) -> str:
    for col in ["target", "y", "quali_h2h_win", "racepace_h2h_win"]:
        if col in df.columns:
            return col
    raise ValueError(f"No target column in {list(df.columns)}")


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with unified columns: season, round, event_name, team,
    driver_a, driver_b, target (int), prob (float)."""
    df = df.copy()
    prob_col = get_prob_col(df)
    tgt_col = get_target_col(df)
    df["prob"] = pd.to_numeric(df[prob_col], errors="coerce")
    df["target"] = pd.to_numeric(df[tgt_col], errors="coerce")

    # Older walkforward format uses driver/teammate instead of driver_a/driver_b
    if "driver" in df.columns and "driver_a" not in df.columns:
        df = df.rename(columns={"driver": "driver_a", "teammate": "driver_b"})

    needed = ["season", "round", "event_name", "team", "driver_a", "driver_b", "target", "prob"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df[needed].dropna(subset=["target", "prob"])


def dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the canonical row (driver_a < driver_b) for each matchup."""
    return df[df["driver_a"] < df["driver_b"]].copy().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def compute_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, EPS, 1 - EPS)
    y = y.astype(int)
    return {
        "log_loss": log_loss(y, p),
        "brier":    brier_score_loss(y, p),
        "accuracy": accuracy_score(y, (p >= 0.5).astype(int)),
        "roc_auc":  roc_auc_score(y, p),
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def null_baseline(y: np.ndarray) -> dict:
    p = np.full_like(y, 0.5, dtype=float)
    return compute_metrics(y, p)


def last_result_baseline(df: pd.DataFrame) -> dict:
    """Predict 0.5 if no prior encounter, else predict last observed target."""
    df = df.sort_values(["driver_a", "driver_b", "season", "round"]).copy()
    last = (
        df.groupby(["driver_a", "driver_b"])["target"]
        .transform(lambda s: s.shift(1))
    )
    p = last.fillna(0.5).values
    y = df["target"].values
    return compute_metrics(y, p)


def season_winrate_baseline(df: pd.DataFrame) -> dict:
    """Expanding season-specific win rate (no shrinkage)."""
    df = df.sort_values(["driver_a", "driver_b", "season", "round"]).copy()

    def expanding_wr(g):
        wins = g["target"].fillna(0.5).cumsum().shift(1).fillna(0)
        n = g["target"].notna().cumsum().shift(1).fillna(0)
        return (wins + 1) / (n + 2)  # Laplace smoothing

    df["sw_prob"] = df.groupby(["driver_a", "driver_b", "season"], group_keys=False).apply(expanding_wr).values
    return compute_metrics(df["target"].values, df["sw_prob"].values)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def reliability_diagram_data(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    bins = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.digitize(p, bins) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    rows = []
    for k in range(n_bins):
        mask = bin_idx == k
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_mid":     (bins[k] + bins[k + 1]) / 2,
            "mean_pred":   p[mask].mean(),
            "mean_actual": y[mask].mean(),
            "n":           int(mask.sum()),
        })
    return pd.DataFrame(rows)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    rd = reliability_diagram_data(y, p, n_bins)
    n_total = len(y)
    return ((rd["n"] / n_total) * (rd["mean_pred"] - rd["mean_actual"]).abs()).sum()


def brier_decomposition(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    """Brier = Reliability - Resolution + Uncertainty."""
    y_bar = y.mean()
    uncertainty = y_bar * (1 - y_bar)

    rd = reliability_diagram_data(y, p, n_bins)
    n_total = len(y)
    reliability = ((rd["n"] / n_total) * (rd["mean_pred"] - rd["mean_actual"]) ** 2).sum()
    resolution  = ((rd["n"] / n_total) * (rd["mean_actual"] - y_bar) ** 2).sum()
    brier = reliability - resolution + uncertainty

    return {
        "brier": brier,
        "reliability": reliability,   # lower is better (calibration error)
        "resolution":  resolution,    # higher is better (spread of predictions)
        "uncertainty": uncertainty,   # constant = y_bar*(1-y_bar)
    }


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------

def block_bootstrap_ci(
    df: pd.DataFrame,
    metric_fn,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Bootstrap by resampling events (blocks) with replacement.
    metric_fn(y, p) -> scalar.
    Returns point estimate + (1-alpha) CI.
    """
    rng = np.random.default_rng(seed)
    events = df["event_idx"].unique() if "event_idx" in df.columns else (
        df.groupby(["season", "round"]).ngroup().unique()
    )
    event_col = "event_idx" if "event_idx" in df.columns else "_eidx"
    if event_col == "_eidx":
        df = df.copy()
        df["_eidx"] = df.groupby(["season", "round"]).ngroup()

    boot_stats = []
    for _ in range(n_boot):
        sampled = rng.choice(events, size=len(events), replace=True)
        boot_df = pd.concat([df[df[event_col] == e] for e in sampled], ignore_index=True)
        y = boot_df["target"].values
        p = np.clip(boot_df["prob"].values, EPS, 1 - EPS)
        try:
            boot_stats.append(metric_fn(y, p))
        except Exception:
            pass

    boot_stats = np.array(boot_stats)
    point = metric_fn(df["target"].values, np.clip(df["prob"].values, EPS, 1 - EPS))
    lo = float(np.percentile(boot_stats, 100 * alpha / 2))
    hi = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))
    return {"point": point, "ci_low": lo, "ci_high": hi}


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------

def dm_test(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    loss_fn=None,
) -> dict:
    """
    Harvey-Leybourne-Newbold modified Diebold-Mariano test.
    H0: E[L(a)] = E[L(b)]  (equal forecast accuracy)

    Loss function default: squared error (Brier component).
    Returns: dm_stat, p_value (two-sided), mean_loss_diff (a - b, negative = a better)
    """
    from scipy import stats

    if loss_fn is None:
        loss_fn = lambda y, p: (y - p) ** 2

    # align on canonical matchup key
    key = ["season", "round", "team", "driver_a", "driver_b"]
    la = df_a.set_index(key)[["target", "prob"]].rename(columns={"prob": "prob_a"})
    lb = df_b.set_index(key)[["prob"]].rename(columns={"prob": "prob_b"})
    merged = la.join(lb, how="inner").reset_index()

    y = merged["target"].values
    p_a = np.clip(merged["prob_a"].values, EPS, 1 - EPS)
    p_b = np.clip(merged["prob_b"].values, EPS, 1 - EPS)

    d = loss_fn(y, p_a) - loss_fn(y, p_b)

    # aggregate by event to get event-level loss differentials
    merged["d"] = d
    event_d = merged.groupby(["season", "round"])["d"].mean().values
    T = len(event_d)
    d_bar = event_d.mean()
    var_d = event_d.var(ddof=1) / T
    dm_stat = d_bar / np.sqrt(var_d + EPS)

    # HLN correction (h=1 step ahead)
    dm_star = np.sqrt((T + 1) / T) * dm_stat
    p_val = float(2 * stats.t.sf(abs(dm_star), df=T - 1))

    return {
        "dm_stat": float(dm_star),
        "p_value": p_val,
        "mean_loss_diff": float(d_bar),
        "n_events": int(T),
    }
