"""The opt-in regime forecast must never silently fall back to avg predictions."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "46_forecast.py"


@pytest.fixture(scope="module")
def forecast():
    spec = importlib.util.spec_from_file_location("forecast46_gate", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_regime_missing_file_has_no_fallback(forecast, monkeypatch, tmp_path):
    monkeypatch.setattr(forecast, "PROCESSED_DIR", tmp_path)

    with pytest.raises(SystemExit, match="opt-in with no fallback"):
        forecast.load("quali", "regime")


def test_regime_stale_coverage_exits_even_when_avg_covers(forecast, monkeypatch, tmp_path):
    monkeypatch.setattr(forecast, "PROCESSED_DIR", tmp_path)
    pd.DataFrame({"season": [2026], "round": [7]}).to_csv(
        tmp_path / "avg_quali_best_preds.csv", index=False
    )
    regime = pd.DataFrame({
        "season": [2026], "round": [6], "pred_prob": [0.5], "y": [1],
    })

    with pytest.raises(SystemExit, match="is stale") as exc:
        forecast.require_coverage(regime, "quali", "regime", tmp_path / "regime.csv", 2026, 7)
    assert "No fallback is applied" in str(exc.value)


def test_regime_is_not_available_for_race(forecast):
    with pytest.raises(SystemExit, match="No model 'regime' for task 'race'"):
        forecast.load("race", "regime")
