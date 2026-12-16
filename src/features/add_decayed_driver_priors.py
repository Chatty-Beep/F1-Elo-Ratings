import pandas as pd


def _decayed_strength_prior(df: pd.DataFrame, value_col: str, out_col: str, gamma: float, shrink: float):
    def per_driver(g: pd.DataFrame) -> pd.Series:
        vals = []
        past_num = 0.0
        past_den = 0.0

        for _, row in g.iterrows():
            vals.append(-(past_num / (past_den + shrink)))
            if pd.notna(row[value_col]):
                past_num = gamma * past_num + float(row[value_col])
                past_den = gamma * past_den + 1.0
            else:
                past_num = gamma * past_num
                past_den = gamma * past_den

        return pd.Series(vals, index=g.index)

    df[out_col] = (
        df.groupby("driver", group_keys=False)[[value_col]]
        .apply(per_driver)
        .sort_index()
    )
    return df


def _decayed_winrate_prior(df: pd.DataFrame, win_col: str, out_col: str, gamma: float, alpha: float, beta: float):
    def per_driver(g: pd.DataFrame) -> pd.Series:
        vals = []
        past_wins = 0.0
        past_den = 0.0

        for _, row in g.iterrows():
            vals.append((past_wins + alpha) / (past_den + alpha + beta))
            if pd.notna(row[win_col]):
                past_wins = gamma * past_wins + float(row[win_col])
                past_den = gamma * past_den + 1.0
            else:
                past_wins = gamma * past_wins
                past_den = gamma * past_den

        return pd.Series(vals, index=g.index)

    df[out_col] = (
        df.groupby("driver", group_keys=False)[[win_col]]
        .apply(per_driver)
        .sort_index()
    )
    return df


def add_decayed_driver_priors(
    df: pd.DataFrame,
    gamma_quali: float = 0.90,
    gamma_race: float = 0.92,
    delta_shrink: float = 8.0,
    win_alpha: float = 2.0,
    win_beta: float = 2.0,
) -> pd.DataFrame:
    df = df.sort_values(["driver", "season", "round"]).copy()

    df = _decayed_strength_prior(
        df, "quali_delta_sec", "quali_decayed_prior_strength",
        gamma=gamma_quali, shrink=delta_shrink
    )
    df = _decayed_winrate_prior(
        df, "quali_h2h_win", "quali_decayed_prior_winrate",
        gamma=gamma_quali, alpha=win_alpha, beta=win_beta
    )

    df = _decayed_strength_prior(
        df, "race_pace_delta_sec", "race_decayed_prior_strength",
        gamma=gamma_race, shrink=delta_shrink
    )
    df = _decayed_winrate_prior(
        df, "racepace_h2h_win", "race_decayed_prior_winrate",
        gamma=gamma_race, alpha=win_alpha, beta=win_beta
    )

    return df