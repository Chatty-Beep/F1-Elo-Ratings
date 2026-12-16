import pandas as pd

from src.config import resolve_track_key, track_demands


def add_track_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the five hand-written circuit demands to each event.

    The join key is the SEASON-AWARE circuit key, not the event name.  One event
    name can denote different circuits in different seasons -- the 2026 "Spanish
    Grand Prix" is Madrid, while 2018-2025 "Spanish Grand Prix" is Catalunya --
    so an event-name join silently gives Madrid Catalunya's profile.

    Events at an acknowledged-unprofiled circuit get NaN demands and
    ``track_profile_known == 0``.  An unregistered circuit raises from
    ``track_demands``; it is not defaulted.
    """
    df = df.copy()
    df["track_key"] = [
        resolve_track_key(s, n) for s, n in zip(df["season"], df["event_name"])
    ]

    # One lookup per distinct (season, event_name).  track_demands raises here
    # if a circuit was never registered, which is the behaviour we want: the
    # pipeline stops rather than quietly inventing a profile.
    demands: dict = {}
    for s, n in df[["season", "event_name"]].drop_duplicates().itertuples(index=False):
        demands[resolve_track_key(s, n)] = track_demands(s, n)

    profiled = {k: v for k, v in demands.items() if v is not None}
    track_df = (
        pd.DataFrame.from_dict(profiled, orient="index")
        .reset_index()
        .rename(columns={"index": "track_key"})
    )

    out = df.merge(track_df, on="track_key", how="left")
    out["track_profile_known"] = (
        out["track_key"].map(lambda k: 0 if demands.get(k) is None else 1).astype(int)
    )
    return out
