"""Audit the frozen regime-aware qualifying probabilities on the 2026 holdout.

Script 74 tunes shrinkage only on the 2022 regulation boundary and applies the
fixed (s_min=0.6, K=24) transformation to 2026.  This audit checks that file
contract and evaluates probability scores on one canonical direction per
teammate pair. It reports paired deltas (regime minus avg): negative is better
for log loss and Brier score.

Uncertainty is shown two ways: resampling whole race weekends and the project's
paired driver-dyadic resample. The latter is deliberately conservative for the
shared-driver structure. Shrinkage preserves the 0.5 decision boundary, so an
accuracy delta must be exactly zero; accuracy is not evidence for this model.

Saves data/interim/regime_probability_audit_summary.csv and
data/interim/regime_probability_audit_events.csv.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import INTERIM_DIR, PROCESSED_DIR

EPS = 1e-12


def load_74():
    path = Path(__file__).resolve().parent / "74_regime_aware_quali.py"
    spec = importlib.util.spec_from_file_location("regime74_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_rows(df: pd.DataFrame, label: str) -> pd.DataFrame:
    required = {"season", "round", "event_name", "team", "driver_a", "driver_b", "y", "pred_prob"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {sorted(missing)}")
    keys = ["season", "round", "event_name", "team"]
    d = df.copy()
    d["lo"] = d[["driver_a", "driver_b"]].min(axis=1)
    d["hi"] = d[["driver_a", "driver_b"]].max(axis=1)
    pair_keys = keys + ["lo", "hi"]
    sizes = d.groupby(pair_keys, dropna=False).size()
    if not sizes.eq(2).all():
        raise AssertionError(f"{label}: expected exactly two directions per pair")
    sums = d.groupby(pair_keys, dropna=False)[["pred_prob", "y"]].sum()
    if not np.allclose(sums["pred_prob"], 1.0, atol=1e-12):
        raise AssertionError(f"{label}: directional probabilities are not symmetric")
    # The old artifact contains one exact-tie pair (2019 Japanese GP Red Bull)
    # encoded as two y=0 directions. Keep it visible rather than letting an
    # unrelated historical tie block a strictly 2026 audit; the evaluated cohort
    # is checked below.
    out = d[d["driver_a"] < d["driver_b"]].copy()
    if out.duplicated(pair_keys).any():
        raise AssertionError(f"{label}: canonical pair duplicate")
    out = out.drop(columns=["lo", "hi"])
    out.attrs["noncomplementary_target_pairs"] = int((~np.isclose(sums["y"], 1.0)).sum())
    return out


def dyadic_draws(delta: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Paired Aronow-Samii-Assenova driver-dyadic bootstrap mean deltas."""
    drivers = np.unique(np.concatenate([a, b]))
    index = {d: i for i, d in enumerate(drivers)}
    ia = np.array([index[d] for d in a])
    ib = np.array([index[d] for d in b])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(drivers), size=(n_boot, len(drivers)))
    counts = np.zeros((n_boot, len(drivers)), dtype=np.int16)
    np.add.at(counts, (np.repeat(np.arange(n_boot), len(drivers)), sampled.ravel()), 1)
    weights = counts[:, ia] * counts[:, ib]
    denom = weights.sum(axis=1)
    return (weights @ delta) / np.where(denom == 0, np.nan, denom)


def event_draws(delta: np.ndarray, events: pd.Series, n_boot: int, seed: int) -> np.ndarray:
    codes, uniques = pd.factorize(events, sort=True)
    event_sum = np.bincount(codes, weights=delta, minlength=len(uniques))
    event_n = np.bincount(codes, minlength=len(uniques))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniques), size=(n_boot, len(uniques)))
    return event_sum[pick].sum(axis=1) / event_n[pick].sum(axis=1)


def ci(draws: np.ndarray) -> tuple[float, float, float]:
    draws = draws[np.isfinite(draws)]
    return tuple(map(float, np.quantile(draws, [0.025, 0.5, 0.975])))


def metric_rows(d: pd.DataFrame, n_boot: int, seed: int) -> list[dict]:
    y = d["y"].to_numpy(float)
    p_avg = d["p_avg"].to_numpy(float)
    p_regime = d["p_regime"].to_numpy(float)
    losses = {
        "log_loss": (-y * np.log(np.clip(p_regime, EPS, 1 - EPS)) - (1 - y) * np.log(np.clip(1 - p_regime, EPS, 1 - EPS)),
                     -y * np.log(np.clip(p_avg, EPS, 1 - EPS)) - (1 - y) * np.log(np.clip(1 - p_avg, EPS, 1 - EPS))),
        "brier": ((p_regime - y) ** 2, (p_avg - y) ** 2),
        "accuracy": (((p_regime >= 0.5) == y).astype(float), ((p_avg >= 0.5) == y).astype(float)),
    }
    rows = []
    for i, (metric, (regime, avg)) in enumerate(losses.items()):
        delta = regime - avg
        ev_lo, ev_med, ev_hi = ci(event_draws(delta, d["event_name"], n_boot, seed + 11 * i))
        dy_lo, dy_med, dy_hi = ci(dyadic_draws(delta, d["driver_a"], d["driver_b"], n_boot, seed + 11 * i + 1))
        rows.append({
            "season": int(d["season"].iat[0]), "metric": metric, "n_pairs": len(d),
            "n_events": d["event_name"].nunique(), "n_drivers": len(set(d.driver_a) | set(d.driver_b)),
            "avg": float(avg.mean()), "regime": float(regime.mean()), "delta_regime_minus_avg": float(delta.mean()),
            "event_boot_ci_lo": ev_lo, "event_boot_ci_med": ev_med, "event_boot_ci_hi": ev_hi,
            "dyadic_boot_ci_lo": dy_lo, "dyadic_boot_ci_med": dy_med, "dyadic_boot_ci_hi": dy_hi,
            "n_boot": n_boot,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--n-bootstrap", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=12601)
    args = ap.parse_args()
    if args.season != 2026:
        raise SystemExit("This audit is deliberately restricted to the frozen 2026 holdout.")

    avg_full = pd.read_csv(PROCESSED_DIR / "avg_quali_best_preds.csv")
    regime_full = pd.read_csv(PROCESSED_DIR / "regime_quali_best_preds.csv")
    # Check the serving artifact still equals script 74's frozen transform.
    s74 = load_74()
    with_tenure = s74.add_era_tenure(avg_full)
    # Parameters come from script 74's own tuning on 2022-2025 (never 2026). They used to be
    # hard-coded (0.6, 24); that pair was tuned against the leaky pre-2026-12-05 ensemble.
    import json
    params = json.loads((PROCESSED_DIR / "regime_shrink_params.json").read_text())
    print(f"regime params from scripts/74: s_min={params['s_min']}, K={params['K']} ({params['tuned_on']})")
    expected = s74.apply_shrink(with_tenure["pred_prob"].to_numpy(), with_tenure["era_tenure"].to_numpy(),
                                with_tenure["era"].to_numpy(), s_min=params["s_min"], K=params["K"])
    key = ["season", "round", "event_name", "team", "driver_a", "driver_b", "y"]
    observed = regime_full[key + ["pred_prob"]].merge(
        with_tenure[key].assign(expected_regime=expected), on=key, how="outer", validate="one_to_one", indicator=True
    )
    if not observed["_merge"].eq("both").all() or not np.allclose(observed["pred_prob"], observed["expected_regime"], atol=1e-12):
        raise AssertionError(f"regime serving file is not the s_min={params['s_min']}, K={params['K']} transform of avg")

    avg = canonical_rows(avg_full, "avg")
    regime = canonical_rows(regime_full, "regime")
    cohort = avg[key + ["pred_prob"]].merge(regime[key + ["pred_prob"]], on=key, validate="one_to_one", suffixes=("_avg", "_regime"))
    cohort = cohort.rename(columns={"pred_prob_avg": "p_avg", "pred_prob_regime": "p_regime"})
    cohort = cohort[cohort["season"].eq(args.season)].copy()
    if cohort.empty:
        raise AssertionError("no holdout rows")
    for label, full in [("avg", avg_full), ("regime", regime_full)]:
        held = full[full["season"].eq(args.season)].copy()
        held["lo"] = held[["driver_a", "driver_b"]].min(axis=1)
        held["hi"] = held[["driver_a", "driver_b"]].max(axis=1)
        target_sums = held.groupby(["season", "round", "event_name", "team", "lo", "hi"])["y"].sum()
        if not np.allclose(target_sums, 1.0, atol=1e-12):
            raise AssertionError(f"{label}: 2026 directional targets are not complementary")
    if not ((cohort["p_avg"] >= 0.5) == (cohort["p_regime"] >= 0.5)).all():
        raise AssertionError("shrinkage changed a decision boundary; investigate artifact contract")

    summary = pd.DataFrame(metric_rows(cohort, args.n_bootstrap, args.seed))
    summary["historical_noncomplementary_target_pairs"] = avg.attrs["noncomplementary_target_pairs"]
    events = cohort.groupby(["season", "round", "event_name"], as_index=False).apply(
        lambda g: pd.Series({
            "n_pairs": len(g),
            "avg_log_loss": float((-g.y * np.log(g.p_avg) - (1 - g.y) * np.log(1 - g.p_avg)).mean()),
            "regime_log_loss": float((-g.y * np.log(g.p_regime) - (1 - g.y) * np.log(1 - g.p_regime)).mean()),
            "delta_log_loss": float(((-g.y * np.log(g.p_regime) - (1 - g.y) * np.log(1 - g.p_regime)) - (-g.y * np.log(g.p_avg) - (1 - g.y) * np.log(1 - g.p_avg))).mean()),
        }), include_groups=False
    )
    summary.to_csv(INTERIM_DIR / "regime_probability_audit_summary.csv", index=False)
    events.to_csv(INTERIM_DIR / "regime_probability_audit_events.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved: {INTERIM_DIR / 'regime_probability_audit_summary.csv'}")


if __name__ == "__main__":
    main()
