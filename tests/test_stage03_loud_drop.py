import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "03_build_processed_dataset.py"


def _load():
    spec = importlib.util.spec_from_file_location("s03_loud", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_filter_reports_nan_and_outlier_drops_per_event(capsys):
    m = _load()
    df = pd.DataFrame({
        "season": [2026] * 6, "round": [21, 21, 22, 22, 1, 1],
        "event_name": ["A", "A", "Qatar Grand Prix", "Qatar Grand Prix", "B", "B"],
        "quali_delta_sec": [11.8, -11.8, np.nan, np.nan, 0.2, -0.2],
    })
    out = m.filter_quali_outliers(df, 3.0)
    txt = capsys.readouterr().out
    assert len(out) == 2 and set(out["round"]) == {1}
    assert "Qatar Grand Prix" in txt            # silent drop would print nothing
    assert "dropped ENTIRELY" in txt


def test_filter_silent_when_nothing_dropped(capsys):
    m = _load()
    df = pd.DataFrame({"season": [2026], "round": [1], "event_name": ["B"], "quali_delta_sec": [0.1]})
    assert len(m.filter_quali_outliers(df)) == 1
    assert capsys.readouterr().out == ""
