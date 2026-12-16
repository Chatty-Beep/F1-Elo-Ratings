"""Contracts for the frozen-regime probability audit."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "126_regime_probability_audit.py"


@pytest.fixture(scope="module")
def audit():
    spec = importlib.util.spec_from_file_location("regime126_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _directions(p=0.7):
    return pd.DataFrame({
        "season": [2026, 2026], "round": [1, 1], "event_name": ["Test GP", "Test GP"],
        "team": ["Team", "Team"], "driver_a": ["AAA", "BBB"], "driver_b": ["BBB", "AAA"],
        "y": [1, 0], "pred_prob": [p, 1 - p],
    })


def test_canonical_rows_requires_probability_symmetry(audit):
    d = _directions()
    out = audit.canonical_rows(d, "fixture")
    assert len(out) == 1
    assert out.iloc[0].driver_a == "AAA"

    bad = _directions()
    bad.loc[1, "pred_prob"] = 0.4
    with pytest.raises(AssertionError, match="not symmetric"):
        audit.canonical_rows(bad, "bad")


def test_paired_resamples_preserve_zero_delta(audit):
    delta = np.zeros(3)
    a = np.array(["A", "A", "B"])
    b = np.array(["B", "C", "C"])
    draws = audit.dyadic_draws(delta, a, b, n_boot=200, seed=1)
    assert np.allclose(draws[np.isfinite(draws)], 0.0)
    assert np.allclose(audit.event_draws(delta, pd.Series(["e1", "e1", "e2"]), n_boot=200, seed=1), 0.0)


def test_metric_rows_reports_accuracy_invariance_for_boundary_preserving_shrinkage(audit):
    d = pd.DataFrame({
        "season": [2026, 2026], "event_name": ["e1", "e2"], "driver_a": ["A", "B"],
        "driver_b": ["B", "C"], "y": [1, 0], "p_avg": [0.7, 0.2], "p_regime": [0.6, 0.3],
    })
    rows = pd.DataFrame(audit.metric_rows(d, n_boot=200, seed=3)).set_index("metric")
    assert rows.loc["accuracy", "delta_regime_minus_avg"] == pytest.approx(0.0)
