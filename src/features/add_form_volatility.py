"""
Form-volatility & momentum-acceleration features.

The existing rolling-mean features capture *level*. These capture:
  - volatility:    rolling stdev of teammate gap (instability proxy)
  - acceleration:  mean(last 3) - mean(prev 5)  (form change before Elo catches up)

Per-driver scalars; antisymmetric under pair-diff.
"""
import pandas as pd


def _shifted_rolling_std(g: pd.Series, window: int) -> pd.Series:
    return g.shift(1).rolling(window, min_periods=2).std()


def _momentum_accel(g: pd.Series, short_w: int, long_w: int) -> pd.Series:
    short = g.shift(1).rolling(short_w, min_periods=1).mean()
    long_ = g.shift(1 + short_w).rolling(long_w, min_periods=1).mean()
    return short - long_


def add_form_volatility(
    df: pd.DataFrame,
    vol_window: int = 6,
    short_w: int = 3,
    long_w: int = 5,
) -> pd.DataFrame:
    df = df.sort_values(["driver", "season", "round"]).copy()

    df["quali_delta_volatility"] = (
        df.groupby("driver")["quali_delta_sec"]
        .transform(lambda s: _shifted_rolling_std(s, vol_window))
    )
    df["race_pace_delta_volatility"] = (
        df.groupby("driver")["race_pace_delta_sec"]
        .transform(lambda s: _shifted_rolling_std(s, vol_window))
    )

    df["quali_delta_momentum"] = (
        df.groupby("driver")["quali_delta_sec"]
        .transform(lambda s: _momentum_accel(s, short_w, long_w))
    )
    df["race_pace_delta_momentum"] = (
        df.groupby("driver")["race_pace_delta_sec"]
        .transform(lambda s: _momentum_accel(s, short_w, long_w))
    )

    return df
