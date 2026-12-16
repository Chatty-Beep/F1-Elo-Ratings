import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import PROCESSED_DIR
from src.ratings.elo import (
    build_unique_teammate_matchups,
    compute_expanding_elo_features,
    build_symmetric_elo_rows,
)


K_QUALI = 16.0
K_RACE = 12.0
INITIAL_RATING = 1500.0
OFFSEASON_REVERSION = 0.90
ELO_SCALE = 400.0


def main():
    df = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")

    matchups = build_unique_teammate_matchups(df)

    matchups = compute_expanding_elo_features(
        matchups=matchups,
        target_col="quali_a_wins",
        prefix="quali",
        k_factor=K_QUALI,
        initial_rating=INITIAL_RATING,
        offseason_reversion=OFFSEASON_REVERSION,
        scale=ELO_SCALE,
    )

    matchups = compute_expanding_elo_features(
        matchups=matchups,
        target_col="race_a_wins",
        prefix="race",
        k_factor=K_RACE,
        initial_rating=INITIAL_RATING,
        offseason_reversion=OFFSEASON_REVERSION,
        scale=ELO_SCALE,
    )

    unique_out = PROCESSED_DIR / "elo_unique_matchups.csv"
    matchups.to_csv(unique_out, index=False)

    symmetric = build_symmetric_elo_rows(matchups)
    sym_out = PROCESSED_DIR / "elo_symmetric_matchups.csv"
    symmetric.to_csv(sym_out, index=False)

    print(f"Saved unique Elo matchups: {unique_out}")
    print(f"Saved symmetric Elo matchups: {sym_out}")
    print(matchups.head())


if __name__ == "__main__":
    main()