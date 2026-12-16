import pandas as pd


def _expanding_strength_prior(df: pd.DataFrame, value_col: str, bucket_col: str, out_col: str, shrink: float):
    def per_driver(g: pd.DataFrame) -> pd.Series:
        vals = []
        past_sum = 0.0
        past_n = 0.0

        for _, row in g.iterrows():
            vals.append(-(past_sum / (past_n + shrink)))
            if pd.notna(row[value_col]) and row[bucket_col] == 1:
                past_sum += row[value_col]
                past_n += 1.0

        return pd.Series(vals, index=g.index)

    df[out_col] = (
        df.groupby("driver", group_keys=False)
        .apply(per_driver)
        .sort_index()
    )
    return df


def _expanding_winrate_prior(
    df: pd.DataFrame,
    win_col: str,
    bucket_col: str,
    out_col: str,
    alpha: float,
    beta: float
):
    def per_driver(g: pd.DataFrame) -> pd.Series:
        vals = []
        past_wins = 0.0
        past_n = 0.0

        for _, row in g.iterrows():
            vals.append((past_wins + alpha) / (past_n + alpha + beta))
            if pd.notna(row[win_col]) and row[bucket_col] == 1:
                past_wins += float(row[win_col])
                past_n += 1.0

        return pd.Series(vals, index=g.index)

    df[out_col] = (
        df.groupby("driver", group_keys=False)
        .apply(per_driver)
        .sort_index()
    )
    return df


def add_conditioned_driver_priors(
    df: pd.DataFrame,
    delta_shrink: float = 5.0,
    win_alpha: float = 2.0,
    win_beta: float = 2.0,
) -> pd.DataFrame:
    df = df.sort_values(["driver", "season", "round"]).copy()

    # Quali on high-speed tracks
    df = _expanding_strength_prior(
        df, "quali_delta_sec", "is_high_speed_track",
        "quali_high_speed_prior_strength", delta_shrink
    )
    df = _expanding_winrate_prior(
        df, "quali_h2h_win", "is_high_speed_track",
        "quali_high_speed_prior_winrate", win_alpha, win_beta
    )

    # Quali on traction tracks
    df = _expanding_strength_prior(
        df, "quali_delta_sec", "is_traction_track",
        "quali_traction_prior_strength", delta_shrink
    )
    df = _expanding_winrate_prior(
        df, "quali_h2h_win", "is_traction_track",
        "quali_traction_prior_winrate", win_alpha, win_beta
    )

    # Race on traction tracks
    df = _expanding_strength_prior(
        df, "race_pace_delta_sec", "is_traction_track",
        "race_traction_prior_strength", delta_shrink
    )
    df = _expanding_winrate_prior(
        df, "racepace_h2h_win", "is_traction_track",
        "race_traction_prior_winrate", win_alpha, win_beta
    )

    # Race on high-deg tracks
    df = _expanding_strength_prior(
        df, "race_pace_delta_sec", "is_high_deg_track",
        "race_high_deg_prior_strength", delta_shrink
    )
    df = _expanding_winrate_prior(
        df, "racepace_h2h_win", "is_high_deg_track",
        "race_high_deg_prior_winrate", win_alpha, win_beta
    )

    return df