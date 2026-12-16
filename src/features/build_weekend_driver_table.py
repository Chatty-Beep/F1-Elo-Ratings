import pandas as pd

def build_weekend_driver_table(quali_df: pd.DataFrame, pace_df: pd.DataFrame) -> pd.DataFrame:
    df = quali_df.merge(
        pace_df,
        on=["season", "round", "event_name", "driver"],
        how="left"
    )
    return df