"""Exploratory car-confounding audit for first-meeting transfer predictions.

This extends, but does not alter, ``cross_team_transfer_model_audit.py``.  It
uses two strictly pre-event proxies for the quality of the car a driver brought
into a new teammate pairing:

* rolling gap-to-pole of that driver's *previous teammates* (not the driver),
  computed through the preceding event; and
* the adaptive car-Elo snapshot at the driver's preceding event.

Neither proxy identifies a causal car effect.  The first may still reflect
teammate quality; the second uses team-best race pace.  The purpose is narrower:
test whether the PL direction is plainly explained by either observed former-car
proxy, and report a transparent residualisation sensitivity.  It must not be
used to claim that confounding is absent.

Outputs (new files only):
  data/interim/cross_team_transfer_car_confounding_rows.csv
  data/interim/cross_team_transfer_car_confounding_summary.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index


def load_transfer_module():
    path = Path(__file__).with_name("cross_team_transfer_model_audit.py")
    spec = importlib.util.spec_from_file_location("transfer_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def history_with_car_proxies() -> pd.DataFrame:
    """Driver-event history with features available before each event starts."""
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w).sort_values(["event_idx", "driver"]).reset_index(drop=True)
    w["quali_sec"] = pd.to_timedelta(w["quali_time"], errors="coerce").dt.total_seconds()
    w["pole_sec"] = w.groupby("event_idx")["quali_sec"].transform("min")
    w["gap_to_pole_frac"] = (w["quali_sec"] - w["pole_sec"]) / w["pole_sec"]

    # A teammate-only car proxy: on each past event, score a driver's car from
    # the OTHER driver's gap.  This removes the focal driver's qualifying pace
    # mechanically, though not all selection or teammate-quality confounding.
    mate_gap = {}
    for _, g in w.groupby(["event_idx", "team"], sort=False):
        g = g.dropna(subset=["gap_to_pole_frac"]).sort_values("driver")
        if len(g) == 2:
            a, b = g.iloc[0], g.iloc[1]
            mate_gap[(int(a.event_idx), a.driver)] = float(b.gap_to_pole_frac)
            mate_gap[(int(b.event_idx), b.driver)] = float(a.gap_to_pole_frac)
    w["mate_gap_frac"] = [mate_gap.get((int(e), d), np.nan) for e, d in zip(w.event_idx, w.driver)]
    # Shift prevents a same-event qualifying result from predicting that event's
    # PL snapshot.  At the next event it contains all information available from
    # the prior event, including the former teammate's pace.
    w["prior_mate_gap_roll5"] = (w.groupby("driver", group_keys=False)["mate_gap_frac"]
                                    .apply(lambda s: s.shift(1).rolling(5, min_periods=2).mean()))

    car = pd.read_csv(PROCESSED_DIR / "car_elo.csv")
    car = car[car["axis"] == "car_overall"][["season", "round", "team", "car_overall_elo_pre"]]
    w = w.merge(car, on=["season", "round", "team"], how="left", validate="many_to_one")
    # The immediately preceding observed car is the relevant historical car for
    # a driver entering a new pairing.  This is strictly prior to the target.
    w["former_team"] = w.groupby("driver")["team"].shift(1)
    w["former_car_elo"] = w.groupby("driver")["car_overall_elo_pre"].shift(1)
    w["former_event_idx"] = w.groupby("driver")["event_idx"].shift(1)
    return w


def attach_states(cohort: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    keys = ["season", "round", "driver"]
    use = keys + ["prior_mate_gap_roll5", "former_team", "former_car_elo", "former_event_idx"]
    a = hist[use].rename(columns={
        "driver": "driver_a", "prior_mate_gap_roll5": "mate_gap_a", "former_team": "former_team_a",
        "former_car_elo": "former_car_elo_a", "former_event_idx": "former_event_idx_a"})
    b = hist[use].rename(columns={
        "driver": "driver_b", "prior_mate_gap_roll5": "mate_gap_b", "former_team": "former_team_b",
        "former_car_elo": "former_car_elo_b", "former_event_idx": "former_event_idx_b"})
    out = cohort.merge(a, on=["season", "round", "driver_a"], how="left", validate="one_to_one")
    out = out.merge(b, on=["season", "round", "driver_b"], how="left", validate="one_to_one")
    # Positive means A's previous car was faster under the proxy.
    out["mate_car_adv_a"] = out.mate_gap_b - out.mate_gap_a
    out["former_car_elo_adv_a"] = out.former_car_elo_a - out.former_car_elo_b
    out["pl_diff_a"] = out.pl_a - out.pl_b
    out["pl_pred_a"] = (out.pl_diff_a > 0).astype(int)
    out["mate_car_proxy_pred"] = (out.mate_car_adv_a > 0).astype(int)
    out["mate_car_proxy_correct"] = (out.mate_car_proxy_pred == out.target).astype(int)
    out["former_car_elo_proxy_pred"] = (out.former_car_elo_adv_a > 0).astype(int)
    out["former_car_elo_proxy_correct"] = (out.former_car_elo_proxy_pred == out.target).astype(int)
    out["pl_matches_mate_car"] = ((out.pl_diff_a > 0) == (out.mate_car_adv_a > 0)).astype(int)
    out["pl_matches_car_elo"] = ((out.pl_diff_a > 0) == (out.former_car_elo_adv_a > 0)).astype(int)
    if (out.former_event_idx_a >= out.event_idx).any() or (out.former_event_idx_b >= out.event_idx).any():
        raise AssertionError("Former-car state is not strictly prior to its target event.")
    return out


def residualised_pl(out: pd.DataFrame, hist: pd.DataFrame, features: list[str], suffix: str) -> pd.DataFrame:
    """Expanding, pre-event residualisation sensitivity; not causal adjustment."""
    rows = []
    train_cols = ["event_idx", "driver", "pl_skill_pre"] + features
    base = hist[train_cols].dropna().copy()
    for row in out.itertuples(index=False):
        train = base[base.event_idx < row.event_idx]
        # Ridge stabilises the two noisy proxies without selecting on target rows.
        if len(train) < 80:
            rows.append(np.nan)
            continue
        mdl = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        mdl.fit(train[features], train["pl_skill_pre"])
        xa = pd.DataFrame([[getattr(row, f"{f}_a") for f in features]], columns=features)
        xb = pd.DataFrame([[getattr(row, f"{f}_b") for f in features]], columns=features)
        if not np.isfinite(xa.to_numpy()).all() or not np.isfinite(xb.to_numpy()).all():
            rows.append(np.nan)
            continue
        resid_diff = (row.pl_a - float(mdl.predict(xa)[0])) - (row.pl_b - float(mdl.predict(xb)[0]))
        rows.append(resid_diff)
    out[f"pl_resid_{suffix}_diff_a"] = rows
    m = out[f"pl_resid_{suffix}_diff_a"].notna()
    out.loc[m, f"pl_resid_{suffix}_pred"] = (out.loc[m, f"pl_resid_{suffix}_diff_a"] > 0).astype(int)
    out.loc[m, f"pl_resid_{suffix}_correct"] = (
        out.loc[m, f"pl_resid_{suffix}_pred"].astype(int) == out.loc[m, "target"].astype(int)).astype(int)
    return out


def proxy_summary(out: pd.DataFrame, proxy: str, alignment: str) -> dict:
    d = out.dropna(subset=[proxy]).copy()
    rho, rho_p = stats.spearmanr(d.pl_diff_a, d[proxy])
    align = int(d[alignment].sum())
    align_p = stats.binomtest(align, len(d), 0.5).pvalue
    pl_only = d[(d.pl_elo_correct == 1) & (d.speed_elo_correct == 0)][proxy].abs()
    elo_only = d[(d.pl_elo_correct == 0) & (d.speed_elo_correct == 1)][proxy].abs()
    mw_p = (float(stats.mannwhitneyu(pl_only, elo_only, alternative="two-sided", method="asymptotic").pvalue)
            if len(pl_only) and len(elo_only) else np.nan)
    return {
        "n": int(len(d)), "spearman_pl_diff_vs_car_adv": float(rho), "spearman_p": float(rho_p),
        "pl_direction_car_aligned": align, "alignment_exact_p": float(align_p),
        "former_car_proxy_correct": int(((d[proxy] > 0).astype(int) == d.target.astype(int)).sum()),
        "former_car_proxy_accuracy": float(((d[proxy] > 0).astype(int) == d.target.astype(int)).mean()),
        "pl_only_n": int(len(pl_only)), "elo_only_n": int(len(elo_only)),
        "median_abs_car_gap_pl_only": float(pl_only.median()),
        "median_abs_car_gap_elo_only": float(elo_only.median()), "mann_whitney_p": mw_p,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/interim"))
    ap.add_argument("--as-of", type=str, default=None,
                    help="SEASON:ROUND cutoff, e.g. 2026:7 to reproduce the frozen "
                         "checkpoint exactly. Omit to use all available data "
                         "(reports the current triple instead of asserting it).")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    transfer = load_transfer_module()
    as_of = transfer.parse_as_of(args.as_of)
    cohort = transfer.build_transfer_cohort(as_of=as_of)
    if as_of == transfer.FROZEN_AS_OF:
        if len(cohort) != 23 or int(cohort.pl_elo_correct.sum()) != 18:
            raise AssertionError(
                f"The transfer cohort or PL reproduction changed at the frozen "
                f"{transfer.FROZEN_AS_OF} checkpoint; stop and reconcile before auditing proxies.")
    else:
        print(f"[cohort report, as_of={as_of or 'latest'}] n={len(cohort)}, "
              f"pl_elo hits={int(cohort.pl_elo_correct.sum())}  "
              f"(frozen {transfer.FROZEN_AS_OF} checkpoint = 23 / 18 — run --as-of "
              f"{transfer.FROZEN_AS_OF[0]}:{transfer.FROZEN_AS_OF[1]} to reproduce it)")
    hist = history_with_car_proxies()
    out = attach_states(cohort, hist)
    # Map state columns to the generic feature names expected by residualiser.
    out = out.rename(columns={"mate_gap_a": "prior_mate_gap_roll5_a", "mate_gap_b": "prior_mate_gap_roll5_b",
                              "former_car_elo_a": "former_car_elo_a", "former_car_elo_b": "former_car_elo_b"})
    out = residualised_pl(out, hist, ["prior_mate_gap_roll5"], "mate_proxy")
    out = residualised_pl(out, hist, ["former_car_elo"], "car_elo_proxy")
    out = residualised_pl(out, hist, ["prior_mate_gap_roll5", "former_car_elo"], "both_proxies")

    result = {
        "cohort": {"n": int(len(out)), "pl_correct": int(out.pl_elo_correct.sum()),
                   "speed_elo_correct": int(out.speed_elo_correct.sum()),
                   "persistence_correct": int(out.persistence_correct.sum())},
        "former_teammate_gap_proxy": proxy_summary(out, "mate_car_adv_a", "pl_matches_mate_car"),
        "former_car_elo_proxy": proxy_summary(out, "former_car_elo_adv_a", "pl_matches_car_elo"),
        "residualised_pl": {},
    }
    for suffix in ["mate_proxy", "car_elo_proxy", "both_proxies"]:
        c = f"pl_resid_{suffix}_correct"
        d = out.dropna(subset=[c])
        result["residualised_pl"][suffix] = {"n": int(len(d)), "correct": int(d[c].sum()),
                                               "accuracy": float(d[c].mean())}

    print("CAR-CONFOUNDING SENSITIVITY — exploratory, not causal identification")
    print(json.dumps(result, indent=2))
    out.to_csv(args.out_dir / "cross_team_transfer_car_confounding_rows.csv", index=False)
    (args.out_dir / "cross_team_transfer_car_confounding_summary.json").write_text(json.dumps(result, indent=2))
    print(f"Saved {args.out_dir / 'cross_team_transfer_car_confounding_rows.csv'}")
    print(f"Saved {args.out_dir / 'cross_team_transfer_car_confounding_summary.json'}")


if __name__ == "__main__":
    main()
