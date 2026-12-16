import numpy as np
import pandas as pd


def add_event_index(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round", "event_name"]]
        .drop_duplicates()
        .sort_values(["season", "round", "event_name"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


def build_unique_teammate_matchups(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per team per weekend, alphabetically ordered driver_a / driver_b.
    Targets are defined as:
      - quali_a_wins = 1 if driver_a beat driver_b in qualifying
      - race_a_wins  = 1 if driver_a beat driver_b on race pace

    Invalid targets are set to NaN so Elo does not update on bad rows.
    """
    df = add_event_index(df)
    rows = []

    for (season, rnd, event_name, team), grp in df.groupby(
        ["season", "round", "event_name", "team"], sort=True
    ):
        if len(grp) != 2:
            continue

        grp = grp.sort_values("driver").reset_index(drop=True)
        a = grp.iloc[0]
        b = grp.iloc[1]

        quali_valid = pd.notna(a.get("quali_delta_sec")) and pd.notna(b.get("quali_delta_sec"))
        race_valid = pd.notna(a.get("race_pace_delta_sec")) and pd.notna(b.get("race_pace_delta_sec"))

        rows.append({
            "season": season,
            "round": rnd,
            "event_name": event_name,
            "team": team,
            "event_idx": int(a["event_idx"]),
            "driver_a": a["driver"],
            "driver_b": b["driver"],
            "quali_a_wins": float(a["quali_h2h_win"]) if quali_valid else np.nan,
            "race_a_wins": float(a["racepace_h2h_win"]) if race_valid else np.nan,
        })

    return pd.DataFrame(rows)


def expected_score(r_a: float, r_b: float, scale: float = 400.0) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(r_a - r_b) / scale))


def apply_offseason_mean_reversion(
    ratings: dict[str, float],
    initial_rating: float = 1500.0,
    reversion: float = 0.90,
) -> dict[str, float]:
    out = {}
    for driver, rating in ratings.items():
        out[driver] = initial_rating + reversion * (rating - initial_rating)
    return out


def compute_expanding_elo_features(
    matchups: pd.DataFrame,
    target_col: str,
    prefix: str,
    k_factor: float,
    initial_rating: float = 1500.0,
    offseason_reversion: float = 0.90,
    scale: float = 400.0,
) -> pd.DataFrame:
    """
    Leakage-safe Elo:
      - ratings are recorded BEFORE each event
      - updates are applied AFTER the event
      - offseason reversion happens at the first event of a new season
    """
    matchups = matchups.sort_values(["event_idx", "team", "driver_a", "driver_b"]).copy()

    ratings: dict[str, float] = {}
    n_matches: dict[str, int] = {}

    current_season = None
    out_rows = []

    for event_idx, event_grp in matchups.groupby("event_idx", sort=True):
        event_records = event_grp.to_dict("records")
        season = int(event_records[0]["season"])

        if current_season is None:
            current_season = season
        elif season != current_season:
            ratings = apply_offseason_mean_reversion(
                ratings,
                initial_rating=initial_rating,
                reversion=offseason_reversion,
            )
            current_season = season

        pre_event_rows = []

        # record pre-event ratings first
        for row in event_records:
            a = row["driver_a"]
            b = row["driver_b"]

            r_a = float(ratings.get(a, initial_rating))
            r_b = float(ratings.get(b, initial_rating))

            p_a = expected_score(r_a, r_b, scale=scale)

            pre_event_rows.append({
                "season": row["season"],
                "round": row["round"],
                "event_name": row["event_name"],
                "team": row["team"],
                "event_idx": row["event_idx"],
                "driver_a": a,
                "driver_b": b,
                f"{prefix}_elo_a_pre": r_a,
                f"{prefix}_elo_b_pre": r_b,
                f"{prefix}_elo_delta_pre": r_a - r_b,
                f"{prefix}_elo_prob_a": p_a,
                f"{prefix}_elo_matches_a_pre": int(n_matches.get(a, 0)),
                f"{prefix}_elo_matches_b_pre": int(n_matches.get(b, 0)),
            })

        out_rows.extend(pre_event_rows)

        # then update ratings after the event
        for row, pre in zip(event_records, pre_event_rows):
            y = row[target_col]
            if pd.isna(y):
                continue

            a = row["driver_a"]
            b = row["driver_b"]

            r_a = float(ratings.get(a, initial_rating))
            r_b = float(ratings.get(b, initial_rating))
            p_a = float(pre[f"{prefix}_elo_prob_a"])
            p_b = 1.0 - p_a

            s_a = float(y)
            s_b = 1.0 - s_a

            ratings[a] = r_a + k_factor * (s_a - p_a)
            ratings[b] = r_b + k_factor * (s_b - p_b)

            n_matches[a] = int(n_matches.get(a, 0)) + 1
            n_matches[b] = int(n_matches.get(b, 0)) + 1

    pre_df = pd.DataFrame(out_rows)

    merge_keys = ["season", "round", "event_name", "team", "event_idx", "driver_a", "driver_b"]
    out = matchups.merge(pre_df, on=merge_keys, how="left")
    return out


def build_symmetric_elo_rows(elo_matchups: pd.DataFrame) -> pd.DataFrame:
    """
    Convert unique (alphabetical) matchups into oriented rows:
      driver_a vs driver_b
      driver_b vs driver_a

    This makes merging into pairwise models easy.
    """
    rows = []

    for _, row in elo_matchups.iterrows():
        common = {
            "season": row["season"],
            "round": row["round"],
            "event_name": row["event_name"],
            "team": row["team"],
            "event_idx": row["event_idx"],
        }

        # forward orientation
        rows.append({
            **common,
            "driver_a": row["driver_a"],
            "driver_b": row["driver_b"],

            "quali_elo_delta_pre": row["quali_elo_delta_pre"],
            "quali_elo_prob_a": row["quali_elo_prob_a"],
            "quali_elo_matches_a_pre": row["quali_elo_matches_a_pre"],
            "quali_elo_matches_b_pre": row["quali_elo_matches_b_pre"],

            "race_elo_delta_pre": row["race_elo_delta_pre"],
            "race_elo_prob_a": row["race_elo_prob_a"],
            "race_elo_matches_a_pre": row["race_elo_matches_a_pre"],
            "race_elo_matches_b_pre": row["race_elo_matches_b_pre"],
        })

        # reverse orientation
        rows.append({
            **common,
            "driver_a": row["driver_b"],
            "driver_b": row["driver_a"],

            "quali_elo_delta_pre": -row["quali_elo_delta_pre"],
            "quali_elo_prob_a": 1.0 - row["quali_elo_prob_a"],
            "quali_elo_matches_a_pre": row["quali_elo_matches_b_pre"],
            "quali_elo_matches_b_pre": row["quali_elo_matches_a_pre"],

            "race_elo_delta_pre": -row["race_elo_delta_pre"],
            "race_elo_prob_a": 1.0 - row["race_elo_prob_a"],
            "race_elo_matches_a_pre": row["race_elo_matches_b_pre"],
            "race_elo_matches_b_pre": row["race_elo_matches_a_pre"],
        })

    return pd.DataFrame(rows)