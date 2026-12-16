"""Fallback in extract_quali_results: lap-derived time only when Q1-Q3 are ALL NaN."""
import pandas as pd

from src.data.extract_quali_results import extract_quali_results

T = pd.Timedelta
NAT = pd.NaT


class _Laps(pd.DataFrame):
    """DataFrame with the FastF1 split_qualifying_sessions hook (None -> unsplittable)."""
    _stages = None

    def split_qualifying_sessions(self):
        if self._stages is None:
            raise ValueError("no session status")
        return self._stages


class _Session:
    def __init__(self, results, laps):
        self.results = results
        self.laps = laps


def _results(rows):
    return pd.DataFrame(rows, columns=["Abbreviation", "FullName", "TeamName", "Position", "Q1", "Q2", "Q3"])


def _laps(rows):
    return _Laps(rows, columns=["Driver", "LapTime", "Deleted", "IsAccurate"])


def test_fallback_only_when_all_q_nan_and_never_overrides_real_time():
    res = _results([
        ["AAA", "A", "T1", 1, T(seconds=90), T(seconds=89), T(seconds=88)],   # real Q3
        ["BBB", "B", "T1", 2, NAT, NAT, NAT],                                  # needs fallback
        ["CCC", "C", "T2", 3, NAT, NAT, NAT],                                  # no laps -> missing
    ])
    laps = _laps([
        ["AAA", T(seconds=80), False, True],     # faster lap exists but real time must win
        ["BBB", T(seconds=91), False, True],
        ["BBB", T(seconds=87.5), True, True],    # deleted -> must be ignored
        ["BBB", T(seconds=90), False, False],    # inaccurate but kept
        ["BBB", NAT, False, True],               # no laptime -> ignored
    ])
    out = extract_quali_results(_Session(res, laps), 2026, 22, "X").set_index("driver")
    assert out.loc["AAA", "quali_time"] == T(seconds=88)
    assert out.loc["AAA", "quali_time_source"] == "results"
    assert out.loc["BBB", "quali_time"] == T(seconds=90)
    assert out.loc["BBB", "quali_time_source"] == "laps_fallback"
    assert pd.isna(out.loc["CCC", "quali_time"])
    assert out.loc["CCC", "quali_time_source"] == "missing"
    assert str(out["quali_time"].dtype).startswith("timedelta64")


def test_partial_q_times_are_not_overridden():
    res = _results([["AAA", "A", "T1", 20, T(seconds=95), NAT, NAT]])   # Q1 only
    laps = _laps([["AAA", T(seconds=70), False, True]])
    out = extract_quali_results(_Session(res, laps), 2026, 22, "X")
    assert out.loc[0, "quali_time"] == T(seconds=95)
    assert out.loc[0, "quali_time_source"] == "results"


def test_fallback_uses_last_stage_when_splittable():
    res = _results([["AAA", "A", "T1", 1, NAT, NAT, NAT]])
    q1 = _laps([["AAA", T(seconds=85), False, True]])
    q3 = _laps([["AAA", T(seconds=88), False, True]])     # slower Q3 lap still defines quali_time
    laps = _laps([["AAA", T(seconds=85), False, True], ["AAA", T(seconds=88), False, True]])
    laps._stages = [q1, None, q3]
    out = extract_quali_results(_Session(res, laps), 2026, 22, "X")
    assert out.loc[0, "quali_time"] == T(seconds=88)
    assert out.loc[0, "quali_time_source"] == "laps_fallback"


def test_all_nan_results_dtype_and_loud_print(capsys):
    res = _results([["AAA", "A", "T1", 1, NAT, NAT, NAT]])
    laps = _laps([["AAA", T(seconds=70), False, False]])
    out = extract_quali_results(_Session(res, laps), 2026, 22, "X")
    assert out.loc[0, "quali_time"] == T(seconds=70)
    msg = capsys.readouterr().out
    assert "quali fallback" in msg and "1/1" in msg and "1 of those laps flagged IsAccurate=False" in msg
