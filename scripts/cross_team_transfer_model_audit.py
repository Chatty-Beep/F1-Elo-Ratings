"""Audit first-meeting teammate transfer across shipped qualifying models.

This is deliberately an analysis artifact, not pipeline wiring.  It reconstructs
the published transfer cohort: a team's first observed pairing of two drivers,
where both already have at least 20 teammate SPEED-Elo comparisons elsewhere.
It then scores the contemporaneous, walk-forward predictions in every available
``*quali*best_preds.csv`` artifact against the same realised teammate outcome.

The key diagnostic is prospective graph connectivity.  For each row, graph
components are built from strictly earlier teammate comparisons.  A disconnected
pair is reported as such; no model is assigned a hidden fallback prediction.

Outputs are new files in data/interim by default:
  cross_team_transfer_model_audit_summary.csv
  cross_team_transfer_model_audit_rows.csv

Run with the canonical conda environment when comparing pipeline artifacts:
  C:\\Users\\Admin\\miniconda3\\envs\\f1-quant\\python.exe scripts/cross_team_transfer_model_audit.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index


MIN_PRIOR_COMPARISONS = 20
N_BOOT = 50_000
SEED = 20260911

# The reproduction checkpoint the (23, 12, 9) triple was frozen against, before
# the 2026-09-23 ingest of rounds 8-14. Passing --as-of 2026:7 reruns the audit
# truncated to exactly this data cut, so the hard assertion below remains a
# live "did anything drift" detector instead of a landmine on newer data.
FROZEN_AS_OF: tuple[int, int] = (2026, 7)


def parse_as_of(s: str | None) -> tuple[int, int] | None:
    if s is None:
        return None
    season_s, round_s = s.split(":")
    return int(season_s), int(round_s)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def components(edges: pd.DataFrame, drivers: list[str]) -> dict[str, int]:
    """Component labels for the graph made solely from prior teammate edges."""
    parent = {d: d for d in drivers}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for e in edges.itertuples(index=False):
        union(e.driver_a, e.driver_b)
    roots = {d: find(d) for d in drivers}
    labels = {r: i for i, r in enumerate(sorted(set(roots.values())))}
    return {d: labels[r] for d, r in roots.items()}


def build_transfer_cohort(as_of: tuple[int, int] | None = None) -> pd.DataFrame:
    """Reconstruct the first-meeting transfer cohort.

    ``as_of`` = (season, round) truncates the source table to events at or
    before that point, so the frozen (2026, 7) checkpoint can be reproduced
    exactly even after later rounds are ingested. ``None`` uses everything
    currently available.
    """
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    if as_of is not None:
        cutoff_season, cutoff_round = as_of
        w = w[(w["season"] < cutoff_season) |
              ((w["season"] == cutoff_season) & (w["round"] <= cutoff_round))]
    w = add_event_index(w).sort_values(["event_idx", "team", "driver"])
    speed = pd.read_csv(PROCESSED_DIR / "speed_elo.csv")
    speed = speed[["season", "round", "driver", "speed_elo_pre", "speed_elo_n_pre"]]

    rows: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    prior_edges: list[dict] = []
    all_drivers: set[str] = set()

    for event_idx, event in w.groupby("event_idx", sort=True):
        # Strictly prior events form the graph.  All same-weekend comparisons are
        # excluded before any prediction is made.
        prior = pd.DataFrame(prior_edges, columns=["driver_a", "driver_b"])
        event_drivers = set(event["driver"].dropna())
        comps = components(prior, sorted(all_drivers | event_drivers))

        event_pairs: list[dict] = []
        for (season, rnd, name, team), g in event.groupby(
            ["season", "round", "event_name", "team"], sort=True
        ):
            g = g.dropna(subset=["quali_h2h_win", "quali_delta_sec"]).sort_values("driver")
            if len(g) != 2:
                continue
            a, b = g.iloc[0], g.iloc[1]
            if float(a["quali_delta_sec"]) == 0:
                continue
            pair = (str(a["driver"]), str(b["driver"]))
            event_pairs.append({"driver_a": pair[0], "driver_b": pair[1]})
            if pair in seen_pairs:
                continue

            sa = speed[(speed.season == season) & (speed["round"] == rnd) &
                       (speed.driver == pair[0])]
            sb = speed[(speed.season == season) & (speed["round"] == rnd) &
                       (speed.driver == pair[1])]
            if len(sa) != 1 or len(sb) != 1:
                continue
            sa, sb = sa.iloc[0], sb.iloc[0]
            if sa.speed_elo_n_pre < MIN_PRIOR_COMPARISONS or sb.speed_elo_n_pre < MIN_PRIOR_COMPARISONS:
                continue
            if sa.speed_elo_pre == sb.speed_elo_pre:
                raise AssertionError(f"SPEED-Elo tie in eligible cohort: {pair} at {season} R{rnd}")
            connected = comps[pair[0]] == comps[pair[1]]
            rows.append({
                "event_idx": int(event_idx), "season": int(season), "round": int(rnd),
                "event_name": name, "team": team, "driver_a": pair[0], "driver_b": pair[1],
                "target": int(a["quali_h2h_win"]), "gap_sec": float(a["quali_delta_sec"]),
                "speed_elo_a": float(sa.speed_elo_pre), "speed_elo_b": float(sb.speed_elo_pre),
                "speed_elo_pred": float(sa.speed_elo_pre > sb.speed_elo_pre),
                "speed_elo_correct": int((sa.speed_elo_pre > sb.speed_elo_pre) == bool(a["quali_h2h_win"])),
                "component_a": comps[pair[0]], "component_b": comps[pair[1]], "connected": int(connected),
                "roll_a": float(a["rolling_quali_delta_mean"]), "roll_b": float(b["rolling_quali_delta_mean"]),
                "pl_a": float(a["pl_skill_pre"]), "pl_b": float(b["pl_skill_pre"]),
            })
        # A pair becomes observed only after its first qualifying outcome.
        seen_pairs.update((e["driver_a"], e["driver_b"]) for e in event_pairs)
        prior_edges.extend(event_pairs)
        all_drivers.update(event_drivers)

    cohort = pd.DataFrame(rows)
    if as_of == FROZEN_AS_OF:
        # Reproduction mode: this triple is load-bearing. A mismatch here means
        # the historical reconstruction logic itself changed, not just the data.
        if len(cohort) != 23 or int(cohort.speed_elo_correct.sum()) != 12:
            raise AssertionError(
                f"Transfer reconstruction drifted at the frozen {FROZEN_AS_OF} checkpoint: "
                f"n={len(cohort)}, speed-Elo hits={int(cohort.speed_elo_correct.sum())}; "
                "expected 23 and 12. Do not score models until the cohort is reconciled."
            )
        if int((cohort.connected == 0).sum()) != 9:
            raise AssertionError(
                f"Connectivity reconstruction drifted at the frozen {FROZEN_AS_OF} checkpoint: "
                f"disconnected={int((cohort.connected == 0).sum())}; expected 9."
            )
    else:
        print(f"[cohort report, as_of={as_of or 'latest'}] n={len(cohort)}, "
              f"speed-Elo hits={int(cohort.speed_elo_correct.sum())}, "
              f"disconnected={int((cohort.connected == 0).sum())}  "
              f"(frozen {FROZEN_AS_OF} checkpoint = 23 / 12 / 9 — run --as-of "
              f"{FROZEN_AS_OF[0]}:{FROZEN_AS_OF[1]} to reproduce it)")
    if (cohort.roll_a == cohort.roll_b).any():
        raise AssertionError("Persistence tie in transfer cohort; no tiebreak rule is authorised.")
    cohort["persistence_pred"] = (cohort.roll_a < cohort.roll_b).astype(float)
    cohort["persistence_correct"] = (cohort.persistence_pred == cohort.target).astype(int)
    if (cohort.pl_a == cohort.pl_b).any():
        raise AssertionError("PL-skill tie in transfer cohort; no tiebreak rule is authorised.")
    cohort["pl_elo_pred"] = (cohort.pl_a > cohort.pl_b).astype(float)
    cohort["pl_elo_correct"] = (cohort.pl_elo_pred == cohort.target).astype(int)
    return cohort


def prediction_files(include_orthogonal_variants: bool) -> list[Path]:
    files = sorted(PROCESSED_DIR.glob("*quali*best_preds.csv"))
    if include_orthogonal_variants:
        files.extend(PROCESSED_DIR.glob("orthogonal_quali_*_preds.csv"))
    for name in ["calibrated_pairwise_quali_prior_preds.csv"]:
        path = PROCESSED_DIR / name
        if path.exists() and path not in files:
            files.append(path)
    return sorted(set(files))


def load_model_predictions(path: Path) -> tuple[dict[tuple[int, int, str, str], float], str]:
    d = pd.read_csv(path)
    required = {"season", "round", "driver_a", "driver_b"}
    if not required.issubset(d.columns):
        raise ValueError(f"{path.name}: missing pair keys")
    prob_col = next((c for c in ["pred_prob", "calib_prob", "stack_prob", "raw_prob"] if c in d.columns), None)
    if prob_col is None:
        raise ValueError(f"{path.name}: no recognised probability column")
    d = d.dropna(subset=[prob_col])
    keys = ["season", "round", "driver_a", "driver_b"]
    if d.duplicated(keys).any():
        raise ValueError(f"{path.name}: duplicate oriented prediction keys")
    out = {(int(r.season), int(r.round), str(r.driver_a), str(r.driver_b)): float(getattr(r, prob_col))
           for r in d[keys + [prob_col]].itertuples(index=False)}
    return out, prob_col


def orient_probability(pred: dict[tuple[int, int, str, str], float], row: pd.Series) -> float:
    direct = (int(row.season), int(row["round"]), row.driver_a, row.driver_b)
    reverse = (int(row.season), int(row["round"]), row.driver_b, row.driver_a)
    if direct in pred:
        return pred[direct]
    if reverse in pred:
        return 1.0 - pred[reverse]
    return np.nan


def bootstrap_weights(cohort: pd.DataFrame) -> np.ndarray:
    """One shared driver-dyadic resample matrix for every model comparison."""
    drivers = sorted(set(cohort.driver_a) | set(cohort.driver_b))
    di = {d: i for i, d in enumerate(drivers)}
    ia = cohort.driver_a.map(di).to_numpy()
    ib = cohort.driver_b.map(di).to_numpy()
    rng = np.random.default_rng(SEED)
    counts = np.zeros((N_BOOT, len(drivers)), dtype=np.int16)
    sampled = rng.integers(0, len(drivers), size=(N_BOOT, len(drivers)))
    np.add.at(counts, (np.repeat(np.arange(N_BOOT), len(drivers)), sampled.ravel()), 1)
    return counts[:, ia] * counts[:, ib]


def dyadic_bootstrap_diff(a: np.ndarray, b: np.ndarray, cohort: pd.DataFrame,
                          full_weights: np.ndarray) -> tuple[float, float, float]:
    """Paired driver-dyadic bootstrap of a correct-prediction difference."""
    weights = full_weights[:, cohort.index.to_numpy()]
    denom = weights.sum(axis=1)
    draws = (weights @ (a - b)) / np.where(denom == 0, np.nan, denom)
    draws = draws[np.isfinite(draws)]
    return tuple(map(float, np.quantile(draws, [0.025, 0.5, 0.975])))


def evaluate_model(cohort: pd.DataFrame, label: str, pred: np.ndarray, full_weights: np.ndarray,
                   *, deterministic: bool = False) -> dict:
    m = np.isfinite(pred)
    d = cohort.loc[m].copy()
    p = pred[m]
    if not len(d):
        return {"model": label, "n": 0}
    if not deterministic and np.any((p <= 0) | (p >= 1)):
        raise AssertionError(f"{label}: probability exactly 0 or 1 in transfer cohort")
    correct = ((p > 0.5).astype(int) == d.target.to_numpy()).astype(int)
    if np.any(p == 0.5):
        raise AssertionError(f"{label}: probability tie in transfer cohort; no tiebreak rule is authorised.")
    elo = d.speed_elo_correct.to_numpy()
    pers = d.persistence_correct.to_numpy()
    model_only = int(((correct == 1) & (elo == 0)).sum())
    elo_only = int(((correct == 0) & (elo == 1)).sum())
    mcnemar = stats.binomtest(model_only, model_only + elo_only, 0.5).pvalue if model_only + elo_only else 1.0
    blo, bmed, bhi = dyadic_bootstrap_diff(correct.astype(float), elo.astype(float), d, full_weights)
    lo, hi = wilson(int(correct.sum()), len(correct))
    result = {
        "model": label, "n": int(len(d)), "coverage": float(len(d) / len(cohort)),
        "correct": int(correct.sum()), "accuracy": float(correct.mean()), "wilson_lo": lo, "wilson_hi": hi,
        # Elo and persistence provide signs in this audit, not calibrated
        # probabilities.  Do not invent probabilities merely to fill a table.
        "log_loss": (np.nan if deterministic else float(
            -(d.target.to_numpy() * np.log(p) + (1 - d.target.to_numpy()) * np.log(1 - p)).mean())),
        "brier": (np.nan if deterministic else float(np.mean((p - d.target.to_numpy()) ** 2))),
        "connected_n": int(d.connected.sum()), "connected_correct": int(correct[d.connected.to_numpy().astype(bool)].sum()),
        "disconnected_n": int((1 - d.connected).sum()), "disconnected_correct": int(correct[~d.connected.to_numpy().astype(bool)].sum()),
        "elo_only": elo_only, "model_only": model_only, "mcnemar_p_two_sided": float(mcnemar),
        "model_minus_elo_boot_lo": blo, "model_minus_elo_boot_median": bmed, "model_minus_elo_boot_hi": bhi,
        "model_minus_persistence_pp": float((correct - pers).mean() * 100),
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/interim"))
    ap.add_argument("--include-orthogonal-variants", action="store_true",
                    help="score every frozen orthogonal variant as an exploratory robustness check")
    ap.add_argument("--as-of", type=str, default=None,
                    help="SEASON:ROUND cutoff, e.g. 2026:7 to reproduce the frozen "
                         "checkpoint exactly. Omit to use all available data "
                         "(reports the current triple instead of asserting it).")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    as_of = parse_as_of(args.as_of)

    cohort = build_transfer_cohort(as_of=as_of)
    full_weights = bootstrap_weights(cohort)
    print("FIRST-MEETING TRANSFER COHORT")
    print(f"  n={len(cohort)}, speed-Elo={int(cohort.speed_elo_correct.sum())}/{len(cohort)}, "
          f"persistence={int(cohort.persistence_correct.sum())}/{len(cohort)}, "
          f"full-field PL={int(cohort.pl_elo_correct.sum())}/{len(cohort)}, "
          f"connected={int(cohort.connected.sum())}, disconnected={int((1-cohort.connected).sum())}")

    rows = [evaluate_model(cohort, "speed_elo", cohort.speed_elo_pred.to_numpy(), full_weights, deterministic=True),
            evaluate_model(cohort, "persistence", cohort.persistence_pred.to_numpy(), full_weights, deterministic=True),
            evaluate_model(cohort, "pl_elo", cohort.pl_elo_pred.to_numpy(), full_weights, deterministic=True)]
    row_columns: dict[str, np.ndarray] = {}
    for path in prediction_files(args.include_orthogonal_variants):
        try:
            pred_map, prob_col = load_model_predictions(path)
            pred = np.array([orient_probability(pred_map, r) for _, r in cohort.iterrows()])
            row = evaluate_model(cohort, path.stem, pred, full_weights)
            row["probability_column"] = prob_col
            rows.append(row)
            row_columns[f"{path.stem}_prob"] = pred
            row_columns[f"{path.stem}_correct"] = np.where(
                np.isfinite(pred), ((pred > 0.5).astype(int) == cohort.target.to_numpy()).astype(int), np.nan)
        except (ValueError, AssertionError) as exc:
            rows.append({"model": path.stem, "error": str(exc)})

    summary = pd.DataFrame(rows).sort_values(["accuracy", "coverage"], ascending=False, na_position="last")
    if row_columns:
        cohort = pd.concat([cohort, pd.DataFrame(row_columns, index=cohort.index)], axis=1)
    print("\nMODEL SCORES (same 23 rows unless coverage says otherwise)")
    cols = ["model", "n", "correct", "accuracy", "connected_correct", "connected_n",
            "disconnected_correct", "disconnected_n", "model_only", "elo_only", "mcnemar_p_two_sided"]
    print(summary.reindex(columns=cols).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    summary.to_csv(args.out_dir / "cross_team_transfer_model_audit_summary.csv", index=False)
    cohort.to_csv(args.out_dir / "cross_team_transfer_model_audit_rows.csv", index=False)
    print(f"\nSaved {args.out_dir / 'cross_team_transfer_model_audit_summary.csv'}")
    print(f"Saved {args.out_dir / 'cross_team_transfer_model_audit_rows.csv'}")


if __name__ == "__main__":
    main()
