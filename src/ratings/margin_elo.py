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

            "quali_margin_sec": abs(float(a["quali_delta_sec"])) if quali_valid else np.nan,
            "race_margin_sec": abs(float(a["race_pace_delta_sec"])) if race_valid else np.nan,
        })

    return pd.DataFrame(rows)


def expected_score(r_a: float, r_b: float, scale: float = 400.0) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(r_a - r_b) / scale))


def margin_multiplier(delta_sec: float, tau: float, cap: float = 2.0) -> float:
    if pd.isna(delta_sec) or delta_sec <= 0:
        return 1.0
    return min(np.log1p(delta_sec / tau), cap)


def apply_offseason_mean_reversion(
    ratings: dict[str, float],
    initial_rating: float = 1500.0,
    reversion: float = 0.90,
) -> dict[str, float]:
    out = {}
    for driver, rating in ratings.items():
        out[driver] = initial_rating + reversion * (rating - initial_rating)
    return out


def compute_expanding_margin_elo_features(
    matchups: pd.DataFrame,
    target_col: str,
    margin_col: str,
    prefix: str,
    k_factor: float,
    tau: float,
    cap: float = 2.0,
    initial_rating: float = 1500.0,
    offseason_reversion: float = 0.90,
    scale: float = 400.0,
) -> pd.DataFrame:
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
                ratings, initial_rating=initial_rating, reversion=offseason_reversion
            )
            current_season = season

        pre_rows = []

        for row in event_records:
            a = row["driver_a"]
            b = row["driver_b"]

            r_a = float(ratings.get(a, initial_rating))
            r_b = float(ratings.get(b, initial_rating))
            p_a = expected_score(r_a, r_b, scale=scale)

            pre_rows.append({
                "season": row["season"],
                "round": row["round"],
                "event_name": row["event_name"],
                "team": row["team"],
                "event_idx": row["event_idx"],
                "driver_a": a,
                "driver_b": b,
                f"{prefix}_margin_elo_a_pre": r_a,
                f"{prefix}_margin_elo_b_pre": r_b,
                f"{prefix}_margin_elo_delta_pre": r_a - r_b,
                f"{prefix}_margin_elo_prob_a": p_a,
                f"{prefix}_margin_elo_matches_a_pre": int(n_matches.get(a, 0)),
                f"{prefix}_margin_elo_matches_b_pre": int(n_matches.get(b, 0)),
            })

        out_rows.extend(pre_rows)

        for row, pre in zip(event_records, pre_rows):
            y = row[target_col]
            if pd.isna(y):
                continue

            a = row["driver_a"]
            b = row["driver_b"]

            r_a = float(ratings.get(a, initial_rating))
            r_b = float(ratings.get(b, initial_rating))
            p_a = float(pre[f"{prefix}_margin_elo_prob_a"])
            p_b = 1.0 - p_a

            s_a = float(y)
            s_b = 1.0 - s_a

            m = margin_multiplier(float(row[margin_col]), tau=tau, cap=cap)

            ratings[a] = r_a + k_factor * m * (s_a - p_a)
            ratings[b] = r_b + k_factor * m * (s_b - p_b)

            n_matches[a] = int(n_matches.get(a, 0)) + 1
            n_matches[b] = int(n_matches.get(b, 0)) + 1

    pre_df = pd.DataFrame(out_rows)
    merge_keys = ["season", "round", "event_name", "team", "event_idx", "driver_a", "driver_b"]
    return matchups.merge(pre_df, on=merge_keys, how="left")


def build_symmetric_margin_elo_rows(matchups: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in matchups.iterrows():
        common = {
            "season": row["season"],
            "round": row["round"],
            "event_name": row["event_name"],
            "team": row["team"],
            "event_idx": row["event_idx"],
        }

        rows.append({
            **common,
            "driver_a": row["driver_a"],
            "driver_b": row["driver_b"],

            "quali_margin_elo_delta_pre": row["quali_margin_elo_delta_pre"],
            "quali_margin_elo_prob_a": row["quali_margin_elo_prob_a"],
            "quali_margin_elo_matches_a_pre": row["quali_margin_elo_matches_a_pre"],
            "quali_margin_elo_matches_b_pre": row["quali_margin_elo_matches_b_pre"],

            "race_margin_elo_delta_pre": row["race_margin_elo_delta_pre"],
            "race_margin_elo_prob_a": row["race_margin_elo_prob_a"],
            "race_margin_elo_matches_a_pre": row["race_margin_elo_matches_a_pre"],
            "race_margin_elo_matches_b_pre": row["race_margin_elo_matches_b_pre"],
        })

        rows.append({
            **common,
            "driver_a": row["driver_b"],
            "driver_b": row["driver_a"],

            "quali_margin_elo_delta_pre": -row["quali_margin_elo_delta_pre"],
            "quali_margin_elo_prob_a": 1.0 - row["quali_margin_elo_prob_a"],
            "quali_margin_elo_matches_a_pre": row["quali_margin_elo_matches_b_pre"],
            "quali_margin_elo_matches_b_pre": row["quali_margin_elo_matches_a_pre"],

            "race_margin_elo_delta_pre": -row["race_margin_elo_delta_pre"],
            "race_margin_elo_prob_a": 1.0 - row["race_margin_elo_prob_a"],
            "race_margin_elo_matches_a_pre": row["race_margin_elo_matches_b_pre"],
            "race_margin_elo_matches_b_pre": row["race_margin_elo_matches_a_pre"],
        })

    return pd.DataFrame(rows)