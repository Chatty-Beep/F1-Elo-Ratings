"""Walk-forward benchmark of the existing additive teammate Laplacian.

This is M1 in SPEC_NONADDITIVE_RATING.md, not a production rating proposal.
Cycle closure has already rejected the stable additive model as a complete
description.  The purpose here is narrower: quantify whether its causal
probabilities add predictive value over shipped speed Elo on the identical,
estimable teammate rows, and report where it abstains because the pre-event
comparison graph is disconnected.

Saves data/interim/additive_laplacian_benchmark_rows.csv and
data/interim/additive_laplacian_benchmark_summary.csv. Nothing is served or
written to the published rating artifacts.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from src.config import INTERIM_DIR, PROCESSED_DIR
from src.ratings.elo import expected_score
from src.ratings.teammate_laplacian import teammate_events, walk_forward

EPS = 1e-12


def speed_probabilities(rows: pd.DataFrame) -> pd.DataFrame:
    speed = pd.read_csv(PROCESSED_DIR / "speed_elo.csv")
    keys = ["season", "round", "event_name"]
    cols = keys + ["driver", "speed_elo_pre", "speed_elo_n_pre"]
    a = speed[cols].rename(columns={"driver": "driver_a", "speed_elo_pre": "elo_a_pre",
                                    "speed_elo_n_pre": "elo_a_n_pre"})
    b = speed[cols].rename(columns={"driver": "driver_b", "speed_elo_pre": "elo_b_pre",
                                    "speed_elo_n_pre": "elo_b_n_pre"})
    out = rows.merge(a, on=keys + ["driver_a"], how="left", validate="one_to_one")
    out = out.merge(b, on=keys + ["driver_b"], how="left", validate="one_to_one")
    available = out[["elo_a_pre", "elo_b_pre"]].notna().all(axis=1)
    out["speed_prob"] = np.nan
    out.loc[available, "speed_prob"] = [expected_score(x, y) for x, y in
                                          zip(out.loc[available, "elo_a_pre"], out.loc[available, "elo_b_pre"])]
    out["speed_warm"] = (out["elo_a_n_pre"] > 0) & (out["elo_b_n_pre"] > 0)
    return out


def loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -y * np.log(p) - (1 - y) * np.log(1 - p)


def summarize(d: pd.DataFrame, label: str) -> dict:
    y = d["y"].to_numpy(int)
    p_l = d["pred_prob"].to_numpy(float)
    p_s = d["speed_prob"].to_numpy(float)
    c_l = (p_l >= 0.5) == y
    c_s = (p_s >= 0.5) == y
    only_l = int(np.sum(c_l & ~c_s))
    only_s = int(np.sum(c_s & ~c_l))
    discordant = only_l + only_s
    p_mcnemar = (stats.binomtest(min(only_l, only_s), n=discordant, p=0.5).pvalue
                 if discordant else 1.0)
    return {
        "slice": label, "n_overlap": len(d),
        "laplacian_accuracy": float(c_l.mean()), "speed_elo_accuracy": float(c_s.mean()),
        "accuracy_delta_laplacian_minus_speed": float(c_l.mean() - c_s.mean()),
        "laplacian_log_loss": float(loss(y, p_l).mean()), "speed_elo_log_loss": float(loss(y, p_s).mean()),
        "log_loss_delta_laplacian_minus_speed": float((loss(y, p_l) - loss(y, p_s)).mean()),
        "laplacian_only_correct": only_l, "speed_only_correct": only_s,
        "mcnemar_two_sided_p": float(p_mcnemar),
    }


def main():
    weekends = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    events = teammate_events(weekends)
    rows, _, _ = walk_forward(events)
    rows = speed_probabilities(rows)
    rows["laplacian_available"] = rows["pred_prob"].notna()
    rows["overlap"] = rows["laplacian_available"] & rows["speed_prob"].notna() & rows["speed_warm"]
    rows["laplacian_pick"] = np.where(rows["laplacian_available"], (rows["pred_prob"] >= 0.5).astype(float), np.nan)
    rows["speed_pick"] = np.where(rows["speed_prob"].notna(), (rows["speed_prob"] >= 0.5).astype(float), np.nan)

    summary = []
    for label, mask in [
        ("all_rows", pd.Series(True, index=rows.index)),
        ("heldout_2024_2026", rows["season"] >= 2024),
        ("2026", rows["season"] == 2026),
    ]:
        s = rows.loc[mask]
        summary.append({"slice": label, "n_rows": len(s),
                        "laplacian_available": int(s["laplacian_available"].sum()),
                        "laplacian_availability": float(s["laplacian_available"].mean()),
                        "n_disconnected_or_unseen": int((~s["laplacian_available"]).sum()),
                        "n_speed_warm": int(s["speed_warm"].sum())})
        overlap = s[s["overlap"]].copy()
        if len(overlap):
            summary[-1].update(summarize(overlap, label))

    out_rows = INTERIM_DIR / "additive_laplacian_benchmark_rows.csv"
    out_summary = INTERIM_DIR / "additive_laplacian_benchmark_summary.csv"
    rows.to_csv(out_rows, index=False)
    pd.DataFrame(summary).to_csv(out_summary, index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"Saved: {out_rows}, {out_summary}")


if __name__ == "__main__":
    main()
