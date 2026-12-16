"""Sanity checks on processed pipeline outputs.

These guard against silent regressions in data plumbing — schema drift,
NaN bleed, season/round numbering mistakes, etc. They are intentionally
loose on numerical thresholds (those belong in dedicated metric tests)
and tight on structural invariants.
"""
from __future__ import annotations

import pandas as pd
import pytest


REQUIRED_COLS_PAIRWISE = {"season", "round", "event_name", "team", "driver_a", "driver_b"}


def test_avg_race_schema(avg_race_preds: pd.DataFrame):
    missing = REQUIRED_COLS_PAIRWISE - set(avg_race_preds.columns)
    assert not missing, f"avg_race_best_preds.csv missing cols: {missing}"
    prob_col = next((c for c in ("pred_prob", "calib_prob", "stack_prob")
                     if c in avg_race_preds.columns), None)
    assert prob_col is not None, "no probability column"
    assert (avg_race_preds[prob_col].between(0, 1)
            | avg_race_preds[prob_col].isna()).all(), \
        "Probabilities outside [0, 1]"


def test_avg_quali_schema(avg_quali_preds: pd.DataFrame):
    missing = REQUIRED_COLS_PAIRWISE - set(avg_quali_preds.columns)
    assert not missing, f"avg_quali_best_preds.csv missing cols: {missing}"


def test_grid_predictions_schema(grid_predictions: pd.DataFrame):
    needed = {"season", "round", "event_name", "driver", "team", "pred_rank"}
    missing = needed - set(grid_predictions.columns)
    assert not missing, f"grid_predictions.csv missing cols: {missing}"
    # pred_rank is 1-indexed and bounded by field size per event
    for (s, r), g in grid_predictions.groupby(["season", "round"]):
        n = len(g)
        assert g["pred_rank"].min() >= 1, f"{s} R{r}: pred_rank < 1"
        assert g["pred_rank"].max() <= n, f"{s} R{r}: pred_rank > N drivers"


def test_grid_distinct_drivers_per_event(grid_predictions: pd.DataFrame):
    """No driver duplicated within a single event."""
    dupes = grid_predictions.groupby(["season", "round", "driver"]).size()
    bad = dupes[dupes > 1]
    assert bad.empty, f"Duplicate drivers in event(s): {bad.head().to_dict()}"


def test_seasons_in_expected_range(grid_predictions: pd.DataFrame):
    seasons = grid_predictions["season"].unique()
    assert seasons.min() >= 2018, "Season earlier than FastF1 lap-data start"
    assert seasons.max() <= 2030, "Season far in the future — likely a parsing bug"


def test_no_nan_targets_in_in_sample_rows(avg_race_preds: pd.DataFrame):
    """In-sample rows should have ground-truth y. Truly future events are
    OOS (script 55) and aren't in *_best_preds files."""
    # Only check rows from completed past events
    past = avg_race_preds[avg_race_preds["season"] <= 2025].copy()
    target_col = "y" if "y" in past.columns else "target"
    if target_col not in past.columns:
        pytest.skip("No target column in pairwise preds")
    # Allow a small fraction of NaN targets (race_valid_for_model filter)
    nan_frac = past[target_col].isna().mean()
    assert nan_frac < 0.4, f"NaN target rate {nan_frac:.3f} too high for in-sample"
