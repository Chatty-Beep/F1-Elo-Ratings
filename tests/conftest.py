"""Shared pytest fixtures for F1 Quant Signal tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure project root is on sys.path so `from src.config import …` works
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DIR


@pytest.fixture(scope="session")
def processed_dir() -> Path:
    return PROCESSED_DIR


@pytest.fixture(scope="session")
def avg_race_preds() -> pd.DataFrame:
    p = PROCESSED_DIR / "avg_race_best_preds.csv"
    if not p.exists():
        pytest.skip("Pipeline outputs not present; run scripts/run_full_pipeline.sh")
    return pd.read_csv(p)


@pytest.fixture(scope="session")
def avg_quali_preds() -> pd.DataFrame:
    p = PROCESSED_DIR / "avg_quali_best_preds.csv"
    if not p.exists():
        pytest.skip("Pipeline outputs not present")
    return pd.read_csv(p)


@pytest.fixture(scope="session")
def grid_predictions() -> pd.DataFrame:
    p = PROCESSED_DIR / "grid_predictions.csv"
    if not p.exists():
        pytest.skip("Pipeline outputs not present")
    return pd.read_csv(p)


@pytest.fixture(scope="session")
def conformal_summary() -> pd.DataFrame:
    p = PROCESSED_DIR / "conformal_grid_summary.csv"
    if not p.exists():
        pytest.skip("Conformal summary not present")
    return pd.read_csv(p)
