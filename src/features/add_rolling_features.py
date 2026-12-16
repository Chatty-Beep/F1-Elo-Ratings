import pandas as pd

def add_rolling_teammate_features(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    df = df.sort_values(["driver", "season", "round"]).copy()

    df["rolling_quali_delta_mean"] = (
        df.groupby("driver")["quali_delta_sec"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    df["rolling_race_pace_delta_mean"] = (
        df.groupby("driver")["race_pace_delta_sec"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    df["rolling_quali_h2h_winrate"] = (
        df.groupby("driver")["quali_h2h_win"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    df["rolling_racepace_h2h_winrate"] = (
        df.groupby("driver")["racepace_h2h_win"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    return df