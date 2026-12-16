"""Verify the load-bearing pairwise invariant: p(a>b) + p(b>a) = 1.

Every pairwise prediction CSV in `data/processed/` that exposes both
directions of each matchup must satisfy this for each (season, round,
event_name, team) group, to float tolerance. Files that store only one
direction per group (legacy single-row pairwise preds, walk-forward
files without a `team` column) are skipped — that's the same rule
applied by `scripts/test_pairwise_symmetry.py`.

Violations expose non-antisymmetric features sneaking into a model —
historically four such bugs have been caught by this test
(`elo_match_total_pre`, `log_prior_hist_total`, `is_wet_event`,
`is_cold_start`).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import PROCESSED_DIR

TOLERANCE = 1e-6

PROB_COL_CANDIDATES = ("pred_prob", "calib_prob", "stack_prob")
REQUIRED_COLS = {"season", "round", "team", "driver_a", "driver_b"}

EXCLUDE_NAMES = {
    # Non-pairwise outputs that happen to end in _preds.csv
    "next_race_predictions.csv",
}


def _pairwise_files() -> list[Path]:
    if not PROCESSED_DIR.exists():
        pytest.skip(f"{PROCESSED_DIR} does not exist")
    files = sorted(p for p in PROCESSED_DIR.glob("*_preds.csv")
                   if p.name not in EXCLUDE_NAMES)
    if not files:
        pytest.skip("No pairwise prediction files found")
    return files


def _check(path: Path) -> tuple[bool, float, int]:
    """Return (ok, max_abs_dev, n_pair_groups)."""
    df = pd.read_csv(path)
    if not REQUIRED_COLS.issubset(df.columns):
        return True, 0.0, 0  # skip — wrong schema
    prob_col = next((c for c in PROB_COL_CANDIDATES if c in df.columns), None)
    if prob_col is None:
        return True, 0.0, 0  # skip — no prob column
    df = df.dropna(subset=[prob_col])
    if df.empty:
        return True, 0.0, 0

    keys = ["season", "round", "team"]
    if "event_name" in df.columns:
        keys.append("event_name")

    sums = df.groupby(keys, dropna=False)[prob_col].sum()
    counts = df.groupby(keys, dropna=False).size()
    pair_groups = sums[counts == 2]
    if pair_groups.empty:
        return True, 0.0, 0  # skip — file stores one direction per matchup

    max_dev = float((pair_groups - 1.0).abs().max())
    return max_dev <= TOLERANCE, max_dev, len(pair_groups)


@pytest.mark.parametrize("path", _pairwise_files(), ids=lambda p: p.name)
def test_pairwise_symmetry(path: Path):
    ok, max_dev, n = _check(path)
    if n == 0:
        pytest.skip(f"{path.name}: no two-row pair groups (file structure)")
    assert ok, (
        f"{path.name}: max |sum-1| = {max_dev:.2e} on {n} groups (>{TOLERANCE}). "
        "An asymmetric feature has leaked into the model."
    )
