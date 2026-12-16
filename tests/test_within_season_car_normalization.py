"""Regression tests for the identified car-effect basis used by scripts 75/77."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "75_driver_car_decomposition.py"
SCRIPT_82 = Path(__file__).resolve().parents[1] / "scripts" / "82_bayesian_decomposition.py"


@pytest.fixture(scope="module")
def decomp75():
    spec = importlib.util.spec_from_file_location("s75_normalization", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def decomp82():
    spec = importlib.util.spec_from_file_location("s82_normalization", SCRIPT_82)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_within_season_centring_uses_row_weights_and_preserves_rank(decomp75):
    # Car A occurs twice, so a simple unweighted average would be wrong here.
    df = pd.DataFrame({
        "team_season": ["A|2020", "A|2020", "B|2020", "C|2021", "D|2021", "D|2021"],
        "season": [2020, 2020, 2020, 2021, 2021, 2021],
    })
    raw = pd.Series({"A|2020": 1.0, "B|2020": 3.0, "C|2021": -2.0, "D|2021": 5.0})

    centred = decomp75.centre_within_season(raw, df)
    mapped = df["team_season"].map(centred)
    season_mean = mapped.groupby(df["season"]).mean()

    assert np.allclose(season_mean.to_numpy(), 0.0, atol=1e-12)
    assert centred["A|2020"] == pytest.approx(-2 / 3)
    assert centred["B|2020"] == pytest.approx(4 / 3)
    for _, group in raw.groupby(raw.index.str.rsplit("|", n=1).str[-1]):
        assert group.rank(method="min").equals(centred[group.index].rank(method="min"))


def test_bayesian_projection_matches_mean_basis_and_removes_null_direction(decomp75, decomp82):
    df = pd.DataFrame({
        "team_season": ["A|2020", "A|2020", "B|2020", "C|2021", "D|2021", "D|2021"],
        "season": [2020, 2020, 2020, 2021, 2021, 2021],
    })
    cars = pd.Index(["A|2020", "B|2020", "C|2021", "D|2021"])
    raw = pd.Series([1.0, 3.0, -2.0, 5.0], index=cars)

    projection, _, weights = decomp82.within_season_car_projection(cars, df)
    expected = decomp75.centre_within_season(raw, df).to_numpy()

    assert np.allclose(projection @ raw.to_numpy(), expected, atol=1e-12)
    for ix, w in weights.values():
        assert np.allclose(w @ projection[ix, :], 0.0, atol=1e-12)
