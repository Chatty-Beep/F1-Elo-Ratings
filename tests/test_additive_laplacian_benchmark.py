"""Basic paired-metric contract for the additive Laplacian benchmark."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "127_additive_laplacian_benchmark.py"


@pytest.fixture(scope="module")
def benchmark():
    spec = importlib.util.spec_from_file_location("laplacian127_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summary_is_paired_and_reports_probability_loss(benchmark):
    d = pd.DataFrame({
        "y": [1, 0, 1, 0],
        "pred_prob": [0.9, 0.1, 0.6, 0.4],
        "speed_prob": [0.6, 0.4, 0.6, 0.4],
    })
    result = benchmark.summarize(d, "fixture")

    assert result["n_overlap"] == 4
    assert result["accuracy_delta_laplacian_minus_speed"] == pytest.approx(0.0)
    assert result["log_loss_delta_laplacian_minus_speed"] < 0
    assert result["laplacian_only_correct"] == 0
    assert result["speed_only_correct"] == 0
