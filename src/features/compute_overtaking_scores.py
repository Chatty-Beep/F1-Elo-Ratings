import pandas as pd


def compute_overtaking_features(
    results_df: pd.DataFrame,
    window: int = 5,
) -> pd.DataFrame:
    """
    Compute rolling positions-gained feature per driver from race results.

    positions_gained = grid_position - finish_position
      positive → driver gained places (overtaking)
      negative → driver lost places (defence failure / safety car etc.)

    Only computed for classified finishers who started from the grid.
    DNFs are excluded — their final position reflects mechanical/crash
    failure, not racecraft.

    rolling_positions_gained: shift(1) rolling mean over the last `window`
    races where positions_gained is valid (leakage-safe).
    """
    df = results_df.copy()
    df = df.sort_values(["driver", "season", "round"]).reset_index(drop=True)

    valid_mask = (
        df["classified"].astype(bool)
        & df["did_start"].astype(bool)
        & df["finish_position"].notna()
        & df["grid_position"].notna()
    )

    df["positions_gained"] = None
    df.loc[valid_mask, "positions_gained"] = (
        df.loc[valid_mask, "grid_position"] - df.loc[valid_mask, "finish_position"]
    )
    df["positions_gained"] = pd.to_numeric(df["positions_gained"], errors="coerce")

    df["rolling_positions_gained"] = df.groupby("driver")["positions_gained"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )

    return df[[
        "season", "round", "event_name",
        "driver", "positions_gained", "rolling_positions_gained",
    ]]
