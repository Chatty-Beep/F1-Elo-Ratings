import pandas as pd


def add_driver_skill_priors(
    df: pd.DataFrame,
    delta_shrink: float = 8.0,
    win_alpha: float = 2.0,
    win_beta: float = 2.0,
) -> pd.DataFrame:
    """
    Leakage-safe expanding priors per driver.

    For delta metrics:
      - shrink toward 0.0 (equal teammate performance)
      - convert to strength later with negative sign if needed

    For win-rate metrics:
      - Beta prior centered at 0.5
    """
    df = df.sort_values(["driver", "season", "round"]).copy()

    # --- Qualifying priors ---
    quali_past_n = df.groupby("driver")["quali_delta_sec"].transform(
        lambda s: s.notna().cumsum().shift(1).fillna(0)
    )
    quali_past_sum = df.groupby("driver")["quali_delta_sec"].transform(
        lambda s: s.fillna(0).cumsum().shift(1).fillna(0)
    )

    # Negative delta is better, so higher "strength" should be better
    df["quali_prior_strength"] = -(quali_past_sum / (quali_past_n + delta_shrink))

    quali_past_wins = df.groupby("driver")["quali_h2h_win"].transform(
        lambda s: s.fillna(0).cumsum().shift(1).fillna(0)
    )
    quali_past_win_n = df.groupby("driver")["quali_h2h_win"].transform(
        lambda s: s.notna().cumsum().shift(1).fillna(0)
    )
    df["quali_prior_winrate"] = (
        (quali_past_wins + win_alpha)
        / (quali_past_win_n + win_alpha + win_beta)
    )

    # --- Race pace priors ---
    race_past_n = df.groupby("driver")["race_pace_delta_sec"].transform(
        lambda s: s.notna().cumsum().shift(1).fillna(0)
    )
    race_past_sum = df.groupby("driver")["race_pace_delta_sec"].transform(
        lambda s: s.fillna(0).cumsum().shift(1).fillna(0)
    )

    df["race_prior_strength"] = -(race_past_sum / (race_past_n + delta_shrink))

    race_past_wins = df.groupby("driver")["racepace_h2h_win"].transform(
        lambda s: s.fillna(0).cumsum().shift(1).fillna(0)
    )
    race_past_win_n = df.groupby("driver")["racepace_h2h_win"].transform(
        lambda s: s.notna().cumsum().shift(1).fillna(0)
    )
    df["race_prior_winrate"] = (
        (race_past_wins + win_alpha)
        / (race_past_win_n + win_alpha + win_beta)
    )

    return df