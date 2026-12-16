"""Report ensemble members that have no prediction for an event.

An ensemble / blend that inner-joins its members silently averages over the
survivors when one member abstains (e.g. stage 09 drops rows for a circuit
with no track profile).  This helper makes that visible: it prints, and
returns, every (season, round, event_name) where a member is missing rows
that at least one other member has.  It never alters the data.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

EVENT_KEYS = ["season", "round", "event_name"]


def find_missing_members(
    members: Mapping[str, pd.DataFrame],
    keys: Sequence[str] = ("season", "round", "event_name", "team", "driver_a", "driver_b"),
) -> pd.DataFrame:
    """Rows (per event) present in some member but absent from another.

    Returns columns season, round, event_name, member, n_missing, n_union.
    Empty frame when every member covers the union of keys.
    """
    keys = list(keys)
    cols = EVENT_KEYS + ["member", "n_missing", "n_union"]
    frames = {n: d[keys].drop_duplicates() for n, d in members.items()}
    union = pd.concat(frames.values(), ignore_index=True).drop_duplicates()
    out = []
    for name, f in frames.items():
        m = union.merge(f, on=keys, how="left", indicator=True)
        miss = m[m["_merge"] == "left_only"]
        if miss.empty:
            continue
        g = miss.groupby(EVENT_KEYS).size().rename("n_missing").reset_index()
        tot = union.groupby(EVENT_KEYS).size().rename("n_union").reset_index()
        g = g.merge(tot, on=EVENT_KEYS, how="left")
        g.insert(3, "member", name)
        out.append(g)
    if not out:
        return pd.DataFrame(columns=cols)
    return (
        pd.concat(out, ignore_index=True)[cols]
        .sort_values(EVENT_KEYS + ["member"])
        .reset_index(drop=True)
    )


def report_missing_members(
    members: Mapping[str, pd.DataFrame],
    label: str,
    keys: Sequence[str] = ("season", "round", "event_name", "team", "driver_a", "driver_b"),
) -> pd.DataFrame:
    """Print the missing-member report for ``label`` and return it."""
    rep = find_missing_members(members, keys)
    if rep.empty:
        print(f"[{label}] 0 events with a missing ensemble member "
              f"(members: {', '.join(members)})")
        return rep
    n_events = rep[EVENT_KEYS].drop_duplicates().shape[0]
    print(f"[{label}] WARNING: {n_events} event(s) with a missing ensemble member; "
          f"these rows are NOT predicted by every member:")
    for r in rep.itertuples(index=False):
        print(f"[{label}]   {r.season} R{r.round} {r.event_name}: member '{r.member}' "
              f"missing {r.n_missing}/{r.n_union} rows")
    return rep
