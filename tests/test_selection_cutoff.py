"""select_best must ignore rows after SELECTION_CUTOFF_SEASON and break ties deterministically."""
import numpy as np
import pandas as pd

from src.config import SELECTION_CUTOFF_SEASON
from src.selection import select_best, selection_score


def _df(seasons, y, p, ycol="target"):
    return pd.DataFrame({"season": seasons, ycol: y, "pred_prob": p})


def _base():
    seasons = [2023] * 4 + [2024] * 4
    y = [1, 0, 1, 0] * 2
    good = [0.8, 0.2, 0.8, 0.2] * 2
    bad = [0.6, 0.4, 0.6, 0.4] * 2
    return seasons, y, good, bad


def test_rows_after_cutoff_do_not_change_pick():
    seasons, y, good, bad = _base()
    cands = {"good": _df(seasons, y, good), "bad": _df(seasons, y, bad)}
    pick0, s0 = select_best(cands, verbose=False)
    assert pick0 == "good"
    # 2025/2026 rows where "bad" is perfect and "good" is terrible: an all-sample pick would flip.
    extra_s = [SELECTION_CUTOFF_SEASON + 1] * 200 + [SELECTION_CUTOFF_SEASON + 2] * 200
    extra_y = [1, 0] * 200
    extra_good = [0.01, 0.99] * 200
    extra_bad = [0.99, 0.01] * 200
    cands2 = {
        "good": _df(seasons + extra_s, y + extra_y, good + extra_good),
        "bad": _df(seasons + extra_s, y + extra_y, bad + extra_bad),
    }
    from sklearn.metrics import log_loss
    full = {k: log_loss(v["target"], v["pred_prob"]) for k, v in cands2.items()}
    assert min(full, key=full.get) == "bad"  # sanity: all-sample pick would differ
    pick1, s1 = select_best(cands2, verbose=False)
    assert pick1 == "good"
    assert s1 == s0  # scores identical, full float precision


def test_score_not_rounded():
    seasons, y, good, _ = _base()
    s = selection_score(_df(seasons, y, good))
    assert s != round(s, 4)


def test_ties_break_by_complexity_then_name_not_dict_order():
    seasons, y, good, _ = _base()
    mk = lambda: _df(seasons, y, good)
    for order in (["b", "a", "c"], ["c", "b", "a"], ["a", "c", "b"]):
        cands = {n: mk() for n in order}
        assert select_best(cands, {"a": 3, "b": 2, "c": 2}, verbose=False)[0] == "b"
        assert select_best(cands, verbose=False)[0] == "a"


def test_no_rows_within_cutoff_returns_none():
    df = _df([SELECTION_CUTOFF_SEASON + 1] * 4, [1, 0, 1, 0], [0.7, 0.3, 0.7, 0.3])
    best, scores = select_best({"x": df}, verbose=False)
    assert best is None and np.isnan(scores["x"])


def test_y_column_name_supported():
    seasons, y, good, _ = _base()
    assert not np.isnan(selection_score(_df(seasons, y, good, ycol="y")))
