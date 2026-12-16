"""
Field-relative Elo and track-cluster Elo.

Unlike the H2H teammate Elo, these ratings compare each driver against the full
race field (all pairwise classified-finisher comparisons per race).  Because each
race generates O(N²) comparisons the K-factor is kept small (K=4) so that the
per-race update magnitude stays comparable to H2H Elo.

Track clusters assign each circuit to one of four archetypes based on its dominant
demand dimension.  Separate Elo pools are maintained per cluster; only the relevant
pool is updated at each event.  Drivers enter all pools at the same initial rating,
so sparse clusters simply stay near 1500 until enough data accumulates.
"""

import numpy as np
import pandas as pd

from src.config import track_demands


# ---------------------------------------------------------------------------
# Track cluster assignment
# ---------------------------------------------------------------------------

def get_track_cluster(season, event_name: str) -> str:
    """
    Assign a circuit to one of four clusters using a priority rule on the
    dominant demand dimension.

    Priority: street (slow >= 0.70) > high_speed (hs >= 0.75)
              > traction (trac >= 0.65) > power_balanced

    power_balanced captures: Monza, Las Vegas, Mexico, Austria, China, Brazil,
    Australia, Miami.

    A circuit with no established profile returns ``"unknown"`` and gets its own
    Elo pool, in which every driver starts at initial_rating.  That is the
    neutral, information-free answer.  It used to return "power_balanced", which
    silently handed the event a real cluster's accumulated ratings.

    The lookup is season-aware: an event name is not a circuit identity.
    """
    feats = track_demands(season, event_name)
    if feats is None:
        return "unknown"

    if feats["slow_demand"] >= 0.70:
        return "street"
    if feats["high_speed_demand"] >= 0.75:
        return "high_speed"
    if feats["traction_demand"] >= 0.65:
        return "traction"
    return "power_balanced"


# ---------------------------------------------------------------------------
# Shared Elo primitives
# ---------------------------------------------------------------------------

def _expected_score(r_a: float, r_b: float, scale: float = 400.0) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(r_a - r_b) / scale))


def _apply_offseason_reversion(
    ratings: dict,
    initial: float,
    reversion: float,
) -> dict:
    return {d: initial + reversion * (r - initial) for d, r in ratings.items()}


def _add_event_index(df: pd.DataFrame) -> pd.DataFrame:
    events = (
        df[["season", "round", "event_name"]]
        .drop_duplicates()
        .sort_values(["season", "round"])
        .reset_index(drop=True)
    )
    events["event_idx"] = np.arange(1, len(events) + 1)
    return df.merge(events, on=["season", "round", "event_name"], how="left")


# ---------------------------------------------------------------------------
# Field Elo (single global pool, race finishing order)
# ---------------------------------------------------------------------------

def compute_expanding_field_elo(
    results_df: pd.DataFrame,
    k_factor: float = 4.0,
    initial_rating: float = 1500.0,
    offseason_reversion: float = 0.90,
    scale: float = 400.0,
) -> pd.DataFrame:
    """
    Compute a global field Elo for every driver from race finishing positions.

    Input columns required: season, round, event_name, driver, finish_position,
                            classified, did_start.

    Output: one row per (driver × event) with pre-event Elo and match count.
    """
    df = _add_event_index(results_df.copy())
    df = df.sort_values(["event_idx", "driver"]).copy()

    ratings: dict = {}
    n_matches: dict = {}
    current_season = None
    out_rows = []

    for event_idx, event_grp in df.groupby("event_idx", sort=True):
        season = int(event_grp["season"].iloc[0])

        if current_season is None:
            current_season = season
        elif season != current_season:
            ratings = _apply_offseason_reversion(ratings, initial_rating, offseason_reversion)
            current_season = season

        # drivers who participated and are classified finishers
        classified = event_grp[
            event_grp["classified"] & event_grp["did_start"] &
            event_grp["finish_position"].notna()
        ].sort_values("finish_position").copy()

        drivers_in_event = event_grp["driver"].unique()

        # record pre-event Elo for everyone in the event (including DNFs)
        pre_ratings = {d: float(ratings.get(d, initial_rating)) for d in drivers_in_event}
        pre_n = {d: int(n_matches.get(d, 0)) for d in drivers_in_event}

        for d in drivers_in_event:
            row = event_grp[event_grp["driver"] == d].iloc[0]
            out_rows.append({
                "season": int(row["season"]),
                "round": int(row["round"]),
                "event_name": row["event_name"],
                "event_idx": int(event_idx),
                "driver": d,
                "field_elo_pre": pre_ratings[d],
                "field_elo_n_pre": pre_n[d],
            })

        # update ratings using all pairwise classified comparisons
        classified_list = classified["driver"].tolist()
        n = len(classified_list)

        for i in range(n):
            for j in range(i + 1, n):
                winner = classified_list[i]   # lower finish_position = ahead
                loser = classified_list[j]

                r_w = float(ratings.get(winner, initial_rating))
                r_l = float(ratings.get(loser, initial_rating))
                p_w = _expected_score(r_w, r_l, scale)

                ratings[winner] = r_w + k_factor * (1.0 - p_w)
                ratings[loser] = r_l + k_factor * (0.0 - (1.0 - p_w))

                n_matches[winner] = int(n_matches.get(winner, 0)) + 1
                n_matches[loser] = int(n_matches.get(loser, 0)) + 1

    return pd.DataFrame(out_rows)


# ---------------------------------------------------------------------------
# Quali field Elo (same logic, driven by qualifying positions)
# ---------------------------------------------------------------------------

def compute_expanding_quali_field_elo(
    quali_df: pd.DataFrame,
    k_factor: float = 4.0,
    initial_rating: float = 1500.0,
    offseason_reversion: float = 0.90,
    scale: float = 400.0,
) -> pd.DataFrame:
    """
    Compute global field Elo from qualifying grid positions.

    Input columns required: season, round, event_name, driver, quali_position.
    Only drivers with a valid quali_position are used.
    """
    df = _add_event_index(quali_df.copy())
    df = df.sort_values(["event_idx", "driver"]).copy()

    ratings: dict = {}
    n_matches: dict = {}
    current_season = None
    out_rows = []

    for event_idx, event_grp in df.groupby("event_idx", sort=True):
        season = int(event_grp["season"].iloc[0])

        if current_season is None:
            current_season = season
        elif season != current_season:
            ratings = _apply_offseason_reversion(ratings, initial_rating, offseason_reversion)
            current_season = season

        valid = event_grp[event_grp["quali_position"].notna()].sort_values("quali_position").copy()
        drivers_in_event = event_grp["driver"].unique()

        pre_ratings = {d: float(ratings.get(d, initial_rating)) for d in drivers_in_event}
        pre_n = {d: int(n_matches.get(d, 0)) for d in drivers_in_event}

        for d in drivers_in_event:
            row = event_grp[event_grp["driver"] == d].iloc[0]
            out_rows.append({
                "season": int(row["season"]),
                "round": int(row["round"]),
                "event_name": row["event_name"],
                "event_idx": int(event_idx),
                "driver": d,
                "quali_field_elo_pre": pre_ratings[d],
                "quali_field_elo_n_pre": pre_n[d],
            })

        quali_list = valid["driver"].tolist()
        n = len(quali_list)

        for i in range(n):
            for j in range(i + 1, n):
                winner = quali_list[i]
                loser = quali_list[j]

                r_w = float(ratings.get(winner, initial_rating))
                r_l = float(ratings.get(loser, initial_rating))
                p_w = _expected_score(r_w, r_l, scale)

                ratings[winner] = r_w + k_factor * (1.0 - p_w)
                ratings[loser] = r_l + k_factor * (0.0 - (1.0 - p_w))

                n_matches[winner] = int(n_matches.get(winner, 0)) + 1
                n_matches[loser] = int(n_matches.get(loser, 0)) + 1

    return pd.DataFrame(out_rows)


# ---------------------------------------------------------------------------
# Track-cluster Elo (four separate pools)
# ---------------------------------------------------------------------------

def compute_expanding_cluster_elo(
    results_df: pd.DataFrame,
    k_factor: float = 6.0,
    initial_rating: float = 1500.0,
    offseason_reversion: float = 0.90,
    scale: float = 400.0,
) -> pd.DataFrame:
    """
    Maintain four independent Elo pools (street, high_speed, traction, power_balanced).
    Each race updates only the pool matching that circuit's cluster.

    Output: one row per (driver × event) with the relevant cluster label and
    pre-event cluster Elo.  Drivers who have never raced on a cluster type start
    at initial_rating when that cluster is first encountered.
    """
    df = _add_event_index(results_df.copy())
    df["track_cluster"] = [
        get_track_cluster(s, n) for s, n in zip(df["season"], df["event_name"])
    ]
    df = df.sort_values(["event_idx", "driver"]).copy()

    # one ratings/n_matches dict per cluster
    cluster_ratings: dict = {}   # cluster -> {driver -> elo}
    cluster_n: dict = {}         # cluster -> {driver -> count}
    current_season = None
    out_rows = []

    for event_idx, event_grp in df.groupby("event_idx", sort=True):
        season = int(event_grp["season"].iloc[0])
        cluster = event_grp["track_cluster"].iloc[0]

        if current_season is None:
            current_season = season
        elif season != current_season:
            for cl in cluster_ratings:
                cluster_ratings[cl] = _apply_offseason_reversion(
                    cluster_ratings[cl], initial_rating, offseason_reversion
                )
            current_season = season

        ratings = cluster_ratings.setdefault(cluster, {})
        n_matches = cluster_n.setdefault(cluster, {})

        classified = event_grp[
            event_grp["classified"] & event_grp["did_start"] &
            event_grp["finish_position"].notna()
        ].sort_values("finish_position").copy()

        drivers_in_event = event_grp["driver"].unique()

        for d in drivers_in_event:
            row = event_grp[event_grp["driver"] == d].iloc[0]
            out_rows.append({
                "season": int(row["season"]),
                "round": int(row["round"]),
                "event_name": row["event_name"],
                "event_idx": int(event_idx),
                "driver": d,
                "track_cluster": cluster,
                "cluster_elo_pre": float(ratings.get(d, initial_rating)),
                "cluster_elo_n_pre": int(n_matches.get(d, 0)),
            })

        classified_list = classified["driver"].tolist()
        n = len(classified_list)

        for i in range(n):
            for j in range(i + 1, n):
                winner = classified_list[i]
                loser = classified_list[j]

                r_w = float(ratings.get(winner, initial_rating))
                r_l = float(ratings.get(loser, initial_rating))
                p_w = _expected_score(r_w, r_l, scale)

                ratings[winner] = r_w + k_factor * (1.0 - p_w)
                ratings[loser] = r_l + k_factor * (0.0 - (1.0 - p_w))

                n_matches[winner] = int(n_matches.get(winner, 0)) + 1
                n_matches[loser] = int(n_matches.get(loser, 0)) + 1

    return pd.DataFrame(out_rows)
