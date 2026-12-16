"""Stage-07-style model (no intercept, scale-only scaler, no sigmoid) must be
exactly antisymmetric on antisymmetric features."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_p = Path(__file__).resolve().parents[1] / "scripts" / "07_pairwise_context_walkforward.py"
_spec = importlib.util.spec_from_file_location("stage07", _p)
stage07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage07)


def test_stage07_model_is_symmetric():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 5)) * [1, 3, 0.5, 2, 1] + [0.3, -1, 0.7, 2, 0]  # off-centre columns
    X[:, 1] = X[:, 0] * rng.normal(size=n)  # interaction-like
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * X[:, 0] + 0.2 * X[:, 2])))).astype(int)
    Xtr = np.vstack([X, -X]); ytr = np.concatenate([y, 1 - y])  # balanced, enough for old calibrator path
    m = stage07.make_model(pd.Series(y))
    m.fit(pd.DataFrame(X), pd.Series(y))
    Xt = rng.normal(size=(100, 5)) * 2 + 1
    pa = m.predict_proba(pd.DataFrame(Xt))[:, 1]
    pb = m.predict_proba(pd.DataFrame(-Xt))[:, 1]
    assert np.max(np.abs(pa + pb - 1)) < 1e-9
