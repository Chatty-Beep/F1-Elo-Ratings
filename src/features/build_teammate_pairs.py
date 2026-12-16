import pandas as pd

def add_teammates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (season, rnd, event, team), grp in df.groupby(["season", "round", "event_name", "team"]):
        drivers = grp["driver"].tolist()

        if len(drivers) != 2:
            continue

        d1, d2 = drivers

        g1 = grp[grp["driver"] == d1].copy()
        g2 = grp[grp["driver"] == d2].copy()

        g1["teammate"] = d2
        g2["teammate"] = d1

        rows.append(g1)
        rows.append(g2)

    if not rows:
        return pd.DataFrame(columns=list(df.columns) + ["teammate"])

    return pd.concat(rows, ignore_index=True)