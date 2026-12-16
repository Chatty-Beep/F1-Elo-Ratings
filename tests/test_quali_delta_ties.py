"""Qualifying H2H targets are defined only for a nonzero observed gap."""
import numpy as np
import pandas as pd

from src.features.compute_quali_delta import add_quali_delta


def test_tied_or_missing_qualifying_times_have_no_binary_h2h_target():
    df = pd.DataFrame({
        "season": [2026, 2026, 2026, 2026, 2026, 2026],
        "round": [1, 1, 2, 2, 3, 3],
        "event_name": ["Tie", "Tie", "Win", "Win", "Missing", "Missing"],
        "driver": ["A", "B", "A", "B", "A", "B"],
        "teammate": ["B", "A", "B", "A", "B", "A"],
        "quali_time": ["0 days 00:01:30", "0 days 00:01:30",
                       "0 days 00:01:30", "0 days 00:01:31", None, "0 days 00:01:31"],
    })

    out = add_quali_delta(df)
    tie = out[out.event_name.eq("Tie")]
    win = out[out.event_name.eq("Win")].sort_values("driver")
    missing = out[out.event_name.eq("Missing")]

    assert tie["quali_h2h_win"].isna().all()
    assert np.allclose(win["quali_h2h_win"].to_numpy(), [1.0, 0.0])
    assert missing["quali_h2h_win"].isna().all()
