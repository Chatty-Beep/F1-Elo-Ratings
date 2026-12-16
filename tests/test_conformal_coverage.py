"""Empirical coverage check: conformal prediction intervals must hit
the lower bound `≥ 1 − α` within finite-sample tolerance.

The conformal guarantee is one-sided: it requires the empirical coverage
be at least the nominal target. Over-coverage is fine — it just means
intervals are conservatively wide. Only under-coverage signals a broken
implementation (data leak, exchangeability violation, threshold bug).

We additionally check that intervals aren't *absurdly* over-conservative
(coverage > target + 0.10), which would indicate a too-large q.
"""
from __future__ import annotations

import pandas as pd
import pytest


# Lower-bound slack: how far below target we tolerate due to finite-sample noise
LOWER_SLACK = 0.04
# Upper-bound slack: how far above target before intervals are uselessly wide
UPPER_SLACK = 0.10


def _check_coverage(target: float, empirical: float, label: str,
                    lower=LOWER_SLACK, upper=UPPER_SLACK):
    assert empirical >= target - lower, (
        f"{label}: target={target:.0%}, empirical={empirical:.4f}, "
        f"under-coverage by {target - empirical:.4f} (> {lower}). "
        "Conformal calibration is broken — interval threshold too small."
    )
    assert empirical <= target + upper, (
        f"{label}: target={target:.0%}, empirical={empirical:.4f}, "
        f"over-coverage by {empirical - target:.4f} (> {upper}). "
        "Intervals are wider than needed — threshold too large."
    )


def test_marginal_conformal_grid_coverage(conformal_summary: pd.DataFrame):
    for _, row in conformal_summary.iterrows():
        _check_coverage(
            target=float(row["target_coverage"]),
            empirical=float(row["empirical_coverage"]),
            label=f"marginal grid α={row['alpha']}",
        )


def test_mondrian_per_bin_coverage(processed_dir):
    p = processed_dir / "cqr_grid_summary.csv"
    if not p.exists():
        pytest.skip("Mondrian summary missing")
    df = pd.read_csv(p)
    for _, row in df.iterrows():
        if row["bin"] == "MARGINAL":
            continue
        # Per-bin samples are smaller — looser slack
        _check_coverage(
            target=float(row["target_coverage"]),
            empirical=float(row["empirical_coverage"]),
            label=f"Mondrian bin={row['bin']} α={row['alpha']}",
            lower=0.06, upper=0.10,
        )


def test_pairwise_conformal_coverage(processed_dir):
    p = processed_dir / "conformal_summary.csv"
    if not p.exists():
        pytest.skip("Pairwise conformal summary missing")
    df = pd.read_csv(p)
    for _, row in df.iterrows():
        _check_coverage(
            target=float(row["target_coverage"]),
            empirical=float(row["empirical_coverage"]),
            label=f"pairwise {row['task']} α={row['alpha']}",
        )
