"""
Plackett-Luce holistic skill features.

Joins `data/processed/pl_elo_driver.csv` (built by script 48) into the
weekend driver table, exposing `pl_skill_pre` and `pl_n_pre` as standard
features.  This lets every downstream script consume PL skill without
having to merge it themselves.
"""
import pandas as pd

from src.config import PROCESSED_DIR


def add_pl_features(df: pd.DataFrame) -> pd.DataFrame:
    pl_path = PROCESSED_DIR / "pl_elo_driver.csv"
    if not pl_path.exists():
        out = df.copy()
        out["pl_skill_pre"] = pd.NA
        out["pl_n_pre"] = pd.NA
        return out

    pl = pd.read_csv(pl_path)
    return df.merge(
        pl[["season", "round", "event_name", "driver", "pl_skill_pre", "pl_n_pre"]],
        on=["season", "round", "event_name", "driver"], how="left"
    )
