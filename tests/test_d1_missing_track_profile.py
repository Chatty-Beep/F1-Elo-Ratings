"""D1: unprofiled circuit -> NaN gate (not 0), loud drop report, missing-member report."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.missing_members import find_missing_members, report_missing_members

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "stage09", ROOT / "scripts" / "09_pairwise_conditioned_priors_walkforward.py")
stage09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage09)

KEYS = ["season", "round", "event_name", "team", "driver_a", "driver_b"]


def test_safe_bucket_nan_and_known_values():
    assert np.isnan(stage09.safe_bucket(np.nan))
    assert np.isnan(stage09.safe_bucket(None))
    for v, want in [(0, 0), (1, 1), (0.0, 0), (1.0, 1)]:
        out = stage09.safe_bucket(v)
        assert out == want and isinstance(out, int)


def test_nan_gate_propagates_and_drop_is_reported(capsys):
    pair = pd.DataFrame({
        "season": [2026, 2026, 2026], "round": [13, 14, 14],
        "event_name": ["A", "Madrid", "Madrid"],
        "bucket1_active": [1, np.nan, np.nan], "bucket2_active": [0, 1, 1],
    })
    assert stage09.report_track_profile_drops(pair, "t") == 2
    out = capsys.readouterr().out
    assert "2 rows dropped for missing track profile" in out and "Madrid" in out
    clean = pair.iloc[:1]
    assert stage09.report_track_profile_drops(clean, "t") == 0
    assert "0 rows dropped for missing track profile" in capsys.readouterr().out


def _members():
    base = pd.DataFrame({"season": [2026] * 3, "round": [13, 14, 14],
                         "event_name": ["A", "M", "M"], "team": ["x"] * 3,
                         "driver_a": ["a", "a", "b"], "driver_b": ["b", "b", "a"]})
    return {"base": base, "cond": base.iloc[:1]}


def test_find_missing_members():
    rep = find_missing_members(_members(), KEYS)
    assert len(rep) == 1
    r = rep.iloc[0]
    assert (r.event_name, r.member, r.n_missing, r.n_union) == ("M", "cond", 2, 2)


def test_report_missing_members_prints(capsys):
    report_missing_members(_members(), "lbl", KEYS)
    assert "member 'cond'" in capsys.readouterr().out
    full = {"base": _members()["base"], "cond": _members()["base"]}
    assert report_missing_members(full, "lbl", KEYS).empty
    assert "0 events with a missing ensemble member" in capsys.readouterr().out
