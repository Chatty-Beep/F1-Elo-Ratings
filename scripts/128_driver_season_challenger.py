"""Causal driver-season gap challenger (M2 from SPEC_NONADDITIVE_RATING).

The model is fit only on prior car-exact teammate qualifying gaps:
    gap_ab,t = theta_a - theta_b + u_a,season - u_b,season + error,
where u is ridge-shrunk toward zero.  It diagnoses season-level driver-form
drift; it is still additive conditional on season and is not a global-rating
replacement.  A small penalty grid is selected using 2018--22 causal
predictions, then locked and evaluated on 2023--26 against shipped speed Elo.

Saves separate interim artifacts only.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import binomtest
from sklearn.linear_model import Ridge

from src.config import INTERIM_DIR, PROCESSED_DIR
from src.ratings.elo import expected_score
from src.ratings.teammate_laplacian import teammate_events

GLOBAL_GRID = (0.01, 0.1, 1.0)
DEV_GRID = (1.0, 10.0, 100.0)
EPS = 1e-12


def add_event_index(d: pd.DataFrame) -> pd.DataFrame:
    events = d[["season", "round", "event_name"]].drop_duplicates().sort_values(
        ["season", "round", "event_name"]
    ).reset_index(drop=True)
    events["event_idx"] = np.arange(len(events))
    return d.merge(events, on=["season", "round", "event_name"], how="left", validate="many_to_one")


def make_design(events: pd.DataFrame):
    drivers = sorted(set(events.driver_a) | set(events.driver_b))
    driver_idx = {d: i for i, d in enumerate(drivers)}
    devs = sorted({f"{d}|{s}" for d, s in zip(events.driver_a, events.season)} |
                  {f"{d}|{s}" for d, s in zip(events.driver_b, events.season)})
    dev_idx = {d: i for i, d in enumerate(devs)}
    xg = np.zeros((len(events), len(drivers)))
    xd = np.zeros((len(events), len(devs)))
    for i, row in events.iterrows():
        xg[i, driver_idx[row.driver_a]] = 1.0
        xg[i, driver_idx[row.driver_b]] = -1.0
        xd[i, dev_idx[f"{row.driver_a}|{row.season}"]] = 1.0
        xd[i, dev_idx[f"{row.driver_b}|{row.season}"]] = -1.0
    return xg, xd


def causal_predictions(events: pd.DataFrame, xg: np.ndarray, xd: np.ndarray, lam_g: float, lam_d: float):
    """One forecast per row, fit on strictly earlier complete events."""
    n = len(events)
    p = np.full(n, 0.5)
    gap_hat = np.zeros(n)
    sigma = np.full(n, np.nan)
    scale = np.r_[np.full(xg.shape[1], 1 / np.sqrt(lam_g)),
                  np.full(xd.shape[1], 1 / np.sqrt(lam_d))]
    x = np.hstack([xg, xd])
    xs = x * scale
    y = events.gap.to_numpy(float)
    for _, cur in events.groupby("event_idx", sort=True):
        idx = cur.index.to_numpy()
        start = int(idx.min())
        if start < 10:
            continue
        model = Ridge(alpha=1.0, fit_intercept=False, solver="lsqr", tol=1e-8)
        model.fit(xs[:start], y[:start])
        coef = model.coef_ * scale
        fitted = x[:start] @ coef
        s = float(np.sqrt(np.mean((y[:start] - fitted) ** 2)))
        if not np.isfinite(s) or s <= 0:
            continue
        pred = x[idx] @ coef
        gap_hat[idx] = pred
        sigma[idx] = s
        p[idx] = ndtr(-pred / s)
    return p, gap_hat, sigma


def speed_probability(rows: pd.DataFrame) -> pd.DataFrame:
    speed = pd.read_csv(PROCESSED_DIR / "speed_elo.csv")
    keys = ["season", "round", "event_name"]
    a = speed[keys + ["driver", "speed_elo_pre", "speed_elo_n_pre"]].rename(
        columns={"driver": "driver_a", "speed_elo_pre": "elo_a", "speed_elo_n_pre": "n_a"})
    b = speed[keys + ["driver", "speed_elo_pre", "speed_elo_n_pre"]].rename(
        columns={"driver": "driver_b", "speed_elo_pre": "elo_b", "speed_elo_n_pre": "n_b"})
    out = rows.merge(a, on=keys + ["driver_a"], how="left", validate="one_to_one")
    out = out.merge(b, on=keys + ["driver_b"], how="left", validate="one_to_one")
    out["speed_prob"] = [expected_score(a_, b_) if np.isfinite(a_) and np.isfinite(b_) else np.nan
                         for a_, b_ in zip(out.elo_a, out.elo_b)]
    out["speed_warm"] = (out.n_a > 0) & (out.n_b > 0)
    return out


def logloss(y, p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -y * np.log(p) - (1 - y) * np.log(1 - p)


def metrics(d: pd.DataFrame) -> dict:
    y = d.y.to_numpy(int)
    cp = (d.m2_prob.to_numpy() >= 0.5) == y
    sp = (d.speed_prob.to_numpy() >= 0.5) == y
    only_m2, only_speed = int(np.sum(cp & ~sp)), int(np.sum(sp & ~cp))
    n_disc = only_m2 + only_speed
    return {
        "n": len(d), "m2_accuracy": float(cp.mean()), "speed_accuracy": float(sp.mean()),
        "accuracy_delta_m2_minus_speed": float(cp.mean() - sp.mean()),
        "m2_log_loss": float(logloss(y, d.m2_prob).mean()), "speed_log_loss": float(logloss(y, d.speed_prob).mean()),
        "log_loss_delta_m2_minus_speed": float((logloss(y, d.m2_prob) - logloss(y, d.speed_prob)).mean()),
        "m2_brier": float(np.mean((d.m2_prob - y) ** 2)), "speed_brier": float(np.mean((d.speed_prob - y) ** 2)),
        "brier_delta_m2_minus_speed": float(np.mean((d.m2_prob - y) ** 2 - (d.speed_prob - y) ** 2)),
        "m2_only_correct": only_m2, "speed_only_correct": only_speed,
        "mcnemar_two_sided_p": float(binomtest(min(only_m2, only_speed), n=n_disc, p=0.5).pvalue if n_disc else 1.0),
    }


def main():
    weekends = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    events = add_event_index(teammate_events(weekends)).sort_values(["event_idx", "team", "driver_a"]).reset_index(drop=True)
    xg, xd = make_design(events)
    selection = []
    predictions = {}
    select_mask = events.season.le(2022).to_numpy()
    for lam_g in GLOBAL_GRID:
        for lam_d in DEV_GRID:
            p, gap, sigma = causal_predictions(events, xg, xd, lam_g, lam_d)
            key = (lam_g, lam_d)
            predictions[key] = (p, gap, sigma)
            usable = select_mask & np.isfinite(sigma)
            selection.append({"lambda_global": lam_g, "lambda_driver_season": lam_d,
                              "n_selection": int(usable.sum()),
                              "selection_log_loss": float(logloss(events.y.to_numpy()[usable], p[usable]).mean())})
    selection = pd.DataFrame(selection).sort_values(["selection_log_loss", "lambda_global", "lambda_driver_season"])
    winner = selection.iloc[0]
    key = (float(winner.lambda_global), float(winner.lambda_driver_season))
    p, gap, sigma = predictions[key]
    out = events.copy()
    out["m2_prob"] = p; out["m2_gap_hat"] = gap; out["m2_sigma_pre"] = sigma
    out["lambda_global"] = key[0]; out["lambda_driver_season"] = key[1]
    out = speed_probability(out)
    out["overlap"] = out.speed_warm & np.isfinite(out.m2_sigma_pre)
    summary = []
    for label, mask in [("selection_2018_2022", out.season.le(2022)),
                        ("holdout_2023_2026", out.season.ge(2023)),
                        ("heldout_2024_2026", out.season.ge(2024)), ("2026", out.season.eq(2026))]:
        d = out[mask & out.overlap]
        row = {"slice": label, "lambda_global": key[0], "lambda_driver_season": key[1],
               "n_rows": int(mask.sum()), "n_overlap": len(d)}
        if len(d): row.update(metrics(d))
        summary.append(row)
    out.to_csv(INTERIM_DIR / "driver_season_challenger_rows.csv", index=False)
    selection.to_csv(INTERIM_DIR / "driver_season_challenger_selection.csv", index=False)
    pd.DataFrame(summary).to_csv(INTERIM_DIR / "driver_season_challenger_summary.csv", index=False)
    print("Selected penalties from 2018-22 causal predictions:", key)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
