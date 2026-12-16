"""
Track-cluster-conditioned momentum.

For each (driver, cluster), track the rolling mean of teammate gap restricted
to events of that same cluster.  Then for each event we look up the rolling
mean for the driver's *current* event cluster.

This answers: "How is this driver performing on tracks like THIS one,
specifically?"  — orthogonal to season-wide rolling form.

Cluster is derived from existing track-bucket columns:
  street          : street_demand or low_speed dominant — use existing demand cols
  high_speed      : is_high_speed_track == 1
  traction        : is_traction_track == 1
  high_deg        : is_high_deg_track == 1
  power_balanced  : default
  unknown         : circuit has no demand profile — abstains into its own pool

Since the buckets are not mutually exclusive, we map to a single dominant
cluster per event using a deterministic priority: street > high_speed >
traction > high_deg > power_balanced.  (Street is rarest and most distinctive,
hence highest priority.)
"""
import pandas as pd


def _assign_cluster(row) -> str:
    # Street tracks have low straight_demand AND low high_speed_demand
    straight = row.get("straight_demand")
    high_sp = row.get("high_speed_demand")

    # No profile for this circuit.  Abstain into its own pool rather than fall
    # through to power_balanced: "we have no demands for this track" and "this
    # track is power-balanced" are different statements, and the second is an
    # unearned positive claim.  Its own pool also stops an unprofiled circuit's
    # results from contaminating a real cluster's momentum history.
    if pd.isna(straight) or pd.isna(high_sp):
        return "unknown"

    if straight < 0.45 and high_sp < 0.45:
        return "street"
    # `int(row.get(col, 0) or 0) == 1` looks like a NaN guard and is not one:
    # NaN is truthy, so `or 0` never fires and int(NaN) raises.  Compare
    # directly -- NaN == 1 is False, which is the abstention we want.
    if row.get("is_high_speed_track") == 1:
        return "high_speed"
    if row.get("is_traction_track") == 1:
        return "traction"
    if row.get("is_high_deg_track") == 1:
        return "high_deg"
    return "power_balanced"


def add_cluster_momentum(df: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    df = df.copy()

    df["track_cluster"] = df.apply(_assign_cluster, axis=1)

    df = df.sort_values(["driver", "season", "round"]).copy()

    df["cluster_quali_delta_mean"] = (
        df.groupby(["driver", "track_cluster"])["quali_delta_sec"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )
    df["cluster_race_pace_delta_mean"] = (
        df.groupby(["driver", "track_cluster"])["race_pace_delta_sec"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    return df
