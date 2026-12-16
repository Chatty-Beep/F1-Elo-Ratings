"""Causality and orientation checks for the driver-season challenger."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "128_driver_season_challenger.py"


@pytest.fixture(scope="module")
def challenger():
    spec = importlib.util.spec_from_file_location("challenger128_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _events(future_gap=-0.2):
    rows = []
    for event_idx in range(12):
        rows.append({"season": 2020, "round": event_idx + 1, "event_name": f"E{event_idx}",
                     "team": "T", "driver_a": "A", "driver_b": "B",
                     "gap": future_gap if event_idx == 11 else -0.2 + 0.01 * (event_idx % 2),
                     "y": 1, "event_idx": event_idx})
    return pd.DataFrame(rows)


def test_design_is_antisymmetric(challenger):
    e = _events()
    xg, xd = challenger.make_design(e)
    assert np.allclose(xg.sum(axis=1), 0.0)
    assert np.allclose(xd.sum(axis=1), 0.0)


def test_prediction_does_not_use_a_later_event(challenger):
    e1, e2 = _events(-0.2), _events(3.0)
    xg1, xd1 = challenger.make_design(e1)
    xg2, xd2 = challenger.make_design(e2)
    p1, gap1, _ = challenger.causal_predictions(e1, xg1, xd1, 1.0, 10.0)
    p2, gap2, _ = challenger.causal_predictions(e2, xg2, xd2, 1.0, 10.0)
    # Event 10 is forecast before event 11 is observed.
    assert p1[10] == pytest.approx(p2[10])
    assert gap1[10] == pytest.approx(gap2[10])
