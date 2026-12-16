"""
Quali-vs-race style asymmetry — per-driver structural signature.

style_asymmetry = expanding_mean(quali_delta_sec - race_pace_delta_sec)

A negative value means the driver consistently performs better in race than in
quali (race specialist).  A positive value means they hold their teammate
better in qualifying than in the race (qualifier).  This signature is
orthogonal to overall pace level: it captures *style*, not *strength*.

Computed as expanding (not rolling) since style is a slower-moving trait.
Always shifted by 1 to avoid leakage.
"""
import pandas as pd


def add_style_asymmetry(df: pd.DataFrame, min_periods: int = 3) -> pd.DataFrame:
    df = df.sort_values(["driver", "season", "round"]).copy()

    valid = df["quali_delta_sec"].notna() & df["race_pace_delta_sec"].notna()
    df["_qr_gap"] = (df["quali_delta_sec"] - df["race_pace_delta_sec"]).where(valid)

    df["style_asymmetry"] = (
        df.groupby("driver")["_qr_gap"]
        .transform(lambda s: s.shift(1).expanding(min_periods=min_periods).mean())
    )

    df = df.drop(columns=["_qr_gap"])
    return df
