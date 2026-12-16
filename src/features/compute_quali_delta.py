import pandas as pd
import numpy as np

def add_quali_delta(df: pd.DataFrame) -> pd.DataFrame:
    teammate_map = df[["season", "round", "event_name", "driver", "quali_time"]].rename(columns={
        "driver": "teammate",
        "quali_time": "teammate_quali_time"
    })

    merged = df.merge(
        teammate_map,
        on=["season", "round", "event_name", "teammate"],
        how="left"
    )

    merged["quali_delta_sec"] = (
        pd.to_timedelta(merged["quali_time"]).dt.total_seconds()
        - pd.to_timedelta(merged["teammate_quali_time"]).dt.total_seconds()
    )

    # A tie has no binary H2H winner, and a missing teammate time has no
    # observed outcome.  Encoding either as 0 creates two apparent losses for
    # the same pair, violating the directional target contract.
    valid_h2h = merged["quali_delta_sec"].notna() & merged["quali_delta_sec"].ne(0)
    merged["quali_h2h_win"] = np.where(
        valid_h2h, (merged["quali_delta_sec"] < 0).astype(float), np.nan
    )

    return merged
