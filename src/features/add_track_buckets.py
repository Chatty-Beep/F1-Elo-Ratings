import pandas as pd


# (output column, source demand, threshold)
_BUCKETS = [
    ("is_high_speed_track", "high_speed_demand", 0.75),
    ("is_traction_track", "traction_demand", 0.70),
    ("is_high_deg_track", "deg_severity", 0.65),
]


def add_track_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Threshold the circuit demands into binary track buckets.

    A NaN demand means the circuit has no established profile, and the bucket
    must stay NaN.  The obvious spelling is a trap:

        (df["high_speed_demand"] >= 0.75).astype(int)

    evaluates ``NaN >= 0.75`` to False and then to 0, which asserts "this
    circuit is NOT high-speed" -- a confident claim derived from no information,
    fed onward to the conditioned priors, the grid model and the live predictor.
    Keeping it NaN is what makes abstention actually abstain.
    """
    df = df.copy()

    for out_col, src_col, thresh in _BUCKETS:
        src = df[src_col]
        df[out_col] = (src >= thresh).astype(float).where(src.notna())

    return df
