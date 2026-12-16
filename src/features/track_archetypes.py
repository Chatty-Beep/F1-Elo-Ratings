"""
Track archetypes — reusable per-event circuit-character infrastructure.

WHY THIS EXISTS
---------------
An earlier attempt (scripts/106) labelled each event by the *argmax* of the
five hand-written ``src.config.TRACK_FEATURES`` demands. That has three
problems:

  1. argmax throws away all the information except which demand happens to be
     largest, so Monza (straight 0.98) and Baku (straight 0.90) get the same
     label as Las Vegas even though Baku is also the most traction-limited
     circuit on the calendar;
  2. the demands are *hand-written priors*, not measurements — nothing in them
     came from the data;
  3. a hard label is a bad weighting device. What a conditioned model actually
     wants is "how Monaco-ish is this event", a continuous quantity.

This module fixes all three: it builds a per-event descriptor vector that
combines the config demands with **empirically measured** circuit character,
clusters *circuits* (not events) into k archetypes chosen by silhouette, and
returns both a stable named label and a continuous fuzzy-membership vector.

WHAT IS MEASURED (all from data already on disk, no network)
------------------------------------------------------------
  practice telemetry  data/raw/results/telemetry_practice_{season}.csv
        field-median top speed, apex speed, minimum speed, % full throttle,
        % braking, brake-zone count, apex count, gear changes, apex-speed
        spread; derived apex/top ratio and speed range.
        NOTE: practice is used in preference to the race-session telemetry
        because practice PRECEDES qualifying and the race, so a downstream
        model conditioned on these descriptors cannot pick up the
        temporal-ordering artefact that killed the telemetry-skill axis.
  sector pace         data/raw/results/sector_pace_{season}.csv
        field-median lap time and the three sector time shares.
  duels               data/raw/results/racecraft_laps_{season}.csv
        green-flag position-change frequency: passes per race, passes per lap,
        pass conversion rate, duel density, median duel deficit.
  race results        data/raw/results/race_results_{season}.csv
        attrition (DNF rate), grid->finish Spearman (order stability),
        mean absolute position change.
  safety car          data/interim/event_track_status.csv  (optional)
        SC/VSC/red-flag deployment counts and neutralised-lap fraction,
        extracted once from the warm FastF1 cache by
        ``extract_safety_car_stats()``. Everything degrades gracefully if the
        file is absent.

ERA NORMALISATION (important)
-----------------------------
Raw top speed, passes-per-race and DNF rate all move with the regulations
(2022 ground effect changed overtaking; 2014-era cars were faster in a
straight line than 2022 ones). If you average raw values over editions you
end up clustering *eras* as much as circuits. Every empirical descriptor is
therefore z-scored **within season** first, and only then averaged per
circuit. The config demands are static per circuit and are z-scored across
circuits instead.

LEAKAGE
-------
The clustering itself is unsupervised (no driver outcome is ever a target),
but several descriptors — passes, attrition, safety cars — are *race outcomes*
of the very event they describe. Using the contemporaneous value to predict
that same race is exactly the temporal-ordering trap. Two guards:

  * ``build_track_archetypes(...)`` writes the contemporaneous descriptors,
    which is correct for description, calendar analysis and post-hoc study;
  * ``event_membership_asof(...)`` builds each event's descriptor vector from
    **strictly prior editions of that circuit only** (plus, optionally, the
    current event's practice telemetry, which genuinely precedes quali/race).
    Use that one inside any walk-forward model.

For a fully strict walk-forward you should also refit the centroids per fold:
``fit_archetypes`` accepts any subset of circuit profiles, so pass the profiles
built from prior seasons only.
"""
from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.config import (
    INTERIM_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    resolve_track_key,
    track_demands,
)

RESULTS_DIR = RAW_DIR / "results"
TRACK_STATUS_CACHE = INTERIM_DIR / "event_track_status.csv"
ARCHETYPE_PATH = PROCESSED_DIR / "track_archetypes.csv"

SEASONS = (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026)

CONFIG_DEMAND_COLS = [
    "straight_demand", "slow_demand", "high_speed_demand",
    "traction_demand", "deg_severity",
]

# ---------------------------------------------------------------------------
# Circuit identity. Several circuits appear under more than one event name
# (double-headers in 2020, national renames). Cluster the CIRCUIT, not the
# event name, so repeated editions reinforce one profile instead of splitting.
# ---------------------------------------------------------------------------
CIRCUIT_ALIASES: Dict[str, str] = {
    "Brazilian Grand Prix": "Interlagos",
    "São Paulo Grand Prix": "Interlagos",
    "Sao Paulo Grand Prix": "Interlagos",
    "Mexican Grand Prix": "Mexico City",
    "Mexico City Grand Prix": "Mexico City",
    "Spanish Grand Prix": "Catalunya",
    "Barcelona Grand Prix": "Catalunya",
    "Madrid Grand Prix": "Madring",          # 2026 R14: a real, different track
    "Sepang Grand Prix": "Sepang",           # 2026 R16: FastF1 names it "Bahrain Grand Prix"; real, different track
    "Styrian Grand Prix": "Red Bull Ring",
    "Austrian Grand Prix": "Red Bull Ring",
    "70th Anniversary Grand Prix": "Silverstone",
    "British Grand Prix": "Silverstone",
    "Emilia Romagna Grand Prix": "Imola",
    "Italian Grand Prix": "Monza",
    "Belgian Grand Prix": "Spa",
    "Azerbaijan Grand Prix": "Baku",
    "Saudi Arabian Grand Prix": "Jeddah",
    "Japanese Grand Prix": "Suzuka",
    "Dutch Grand Prix": "Zandvoort",
    "Hungarian Grand Prix": "Hungaroring",
    "Monaco Grand Prix": "Monaco",
    "Singapore Grand Prix": "Singapore",
    "Bahrain Grand Prix": "Bahrain",
    "Sakhir Grand Prix": "Bahrain Outer",       # 2020 outer layout: a real, different track
    "Australian Grand Prix": "Albert Park",
    "Chinese Grand Prix": "Shanghai",
    "Miami Grand Prix": "Miami",
    "Canadian Grand Prix": "Montreal",
    "United States Grand Prix": "COTA",
    "Las Vegas Grand Prix": "Las Vegas",
    "Qatar Grand Prix": "Losail",
    "Abu Dhabi Grand Prix": "Yas Marina",
    "French Grand Prix": "Paul Ricard",
    "German Grand Prix": "Hockenheim",
    "Russian Grand Prix": "Sochi",
    "Turkish Grand Prix": "Istanbul",
    "Portuguese Grand Prix": "Portimao",
    "Tuscan Grand Prix": "Mugello",
    "Eifel Grand Prix": "Nurburgring",
}


def circuit_key(event_name: str, season) -> str:
    """Canonical circuit name for an event (identity if unknown).

    ``season`` is REQUIRED, deliberately.  An optional season would default to
    the season-blind behaviour that caused the bug this function exists to
    prevent -- "Spanish Grand Prix" is Catalunya through 2025 and the Madring
    from 2026, so a season-blind key pools Madrid into Catalunya and lets each
    contaminate the other's measured circuit character.  A docstring warning is
    not an invariant; a required argument is.
    """
    name = resolve_track_key(season, event_name)
    return CIRCUIT_ALIASES.get(name, name)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _read_seasons(prefix: str, seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    frames = []
    for s in seasons:
        p = RESULTS_DIR / f"{prefix}_{s}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _td_seconds(s: pd.Series) -> pd.Series:
    return pd.to_timedelta(s, errors="coerce").dt.total_seconds()


EVENT_KEYS = ["season", "round", "event_name"]


# ---------------------------------------------------------------------------
# (a) descriptors
# ---------------------------------------------------------------------------
def event_index(seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    """Every (season, round, event_name) with a race result, plus circuit key."""
    rr = _read_seasons("race_results", seasons)
    ev = rr[EVENT_KEYS].drop_duplicates().sort_values(EVENT_KEYS).reset_index(drop=True)
    ev["circuit"] = [
        circuit_key(n, s) for n, s in zip(ev["event_name"], ev["season"])
    ]
    return ev


def config_demands(seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    """The five hand-written demands from src.config, per (season, event).

    Keyed on (season, event_name), not event_name: the same name can denote
    different circuits in different seasons.  An unprofiled circuit yields NaN
    demands, which the descriptor pipeline must treat as missing rather than as
    a measurement.
    """
    ev = event_index(seasons)
    rows = []
    for s, name in ev[["season", "event_name"]].drop_duplicates().itertuples(index=False):
        d = track_demands(s, name)
        if d is None:
            warnings.warn(
                f"no demand profile for {resolve_track_key(s, name)!r} "
                f"(season {s}, event {name!r}) — demands will be NaN"
            )
            d = {}
        rows.append({
            "season": s, "event_name": name,
            **{c: d.get(c, np.nan) for c in CONFIG_DEMAND_COLS},
        })
    return ev.merge(pd.DataFrame(rows), on=["season", "event_name"], how="left")


TELEMETRY_RENAME = {
    "speed_max_mean": "top_speed",
    "speed_mean_mean": "mean_speed",
    "apex_speed_mean_mean": "apex_speed",
    "min_speed_mean": "min_speed",
    "apex_speed_std_mean": "apex_speed_spread",
    "n_apexes_mean": "n_apexes",
    "n_brake_zones_mean": "n_brake_zones",
    "brake_pct": "brake_pct",
    "brake_pct_mean": "brake_pct",
    "full_throttle_pct_mean": "full_throttle_pct",
    "gear_changes_mean": "gear_changes",
    "mean_brake_len_mean": "mean_brake_len",
}

TELEMETRY_COLS = [
    "top_speed", "mean_speed", "apex_speed", "min_speed", "apex_speed_spread",
    "n_apexes", "n_brake_zones", "brake_pct", "full_throttle_pct",
    "gear_changes", "mean_brake_len", "apex_to_top_ratio", "speed_range",
]


def telemetry_descriptors(source: str = "practice",
                          seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    """Field-median circuit shape from telemetry.

    ``source='practice'`` (default) uses ``telemetry_practice_*`` — the session
    that PRECEDES qualifying, so it is safe to condition on. ``source='race'``
    uses ``telemetry_skill_*`` (race session) and is descriptive only.
    """
    prefix = {"practice": "telemetry_practice", "race": "telemetry_skill"}[source]
    t = _read_seasons(prefix, seasons)
    if t.empty:
        return pd.DataFrame(columns=EVENT_KEYS + TELEMETRY_COLS)

    keep = {src: dst for src, dst in TELEMETRY_RENAME.items() if src in t.columns}
    t = t[EVENT_KEYS + list(keep)].rename(columns=keep)
    # a driver may contribute several rows only if the extractor changed; median
    # over drivers is the robust field-level circuit signature
    g = t.groupby(EVENT_KEYS, as_index=False).median(numeric_only=True)
    g["apex_to_top_ratio"] = g["apex_speed"] / g["top_speed"]
    g["speed_range"] = g["top_speed"] - g["min_speed"]
    for c in TELEMETRY_COLS:
        if c not in g.columns:
            g[c] = np.nan
    return g[EVENT_KEYS + TELEMETRY_COLS]


SECTOR_COLS = ["lap_time_sec", "sector_share_1", "sector_share_2", "sector_share_3",
               "sector_share_imbalance"]


def sector_descriptors(seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    """Lap length proxy and sector time shares (field medians)."""
    s = _read_seasons("sector_pace", seasons)
    if s.empty:
        return pd.DataFrame(columns=EVENT_KEYS + SECTOR_COLS)
    for i in (1, 2, 3):
        s[f"s{i}"] = _td_seconds(s[f"sector{i}_pace"])
    s = s.dropna(subset=["s1", "s2", "s3"])
    g = s.groupby(EVENT_KEYS, as_index=False)[["s1", "s2", "s3"]].median()
    g["lap_time_sec"] = g[["s1", "s2", "s3"]].sum(axis=1)
    for i in (1, 2, 3):
        g[f"sector_share_{i}"] = g[f"s{i}"] / g["lap_time_sec"]
    g["sector_share_imbalance"] = g[[f"sector_share_{i}" for i in (1, 2, 3)]].std(axis=1)
    return g[EVENT_KEYS + SECTOR_COLS]


OVERTAKING_COLS = ["race_laps", "n_duels", "n_passes", "passes_per_race",
                   "passes_per_lap", "pass_conversion", "duel_density",
                   "median_duel_deficit"]


def overtaking_descriptors(seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    """Green-flag position-change frequency from the per-lap duel table.

    A 'duel' is a lap on which the car in position p+1 set a faster lap than
    the car in position p under green flags; 'passed' means it was ahead the
    next lap. Aggregated over a race this is a clean measure of how easily
    order changes at a circuit.
    """
    d = _read_seasons("racecraft_laps", seasons)
    if d.empty:
        return pd.DataFrame(columns=EVENT_KEYS + OVERTAKING_COLS)
    d["passed"] = d["passed"].astype(bool)
    g = d.groupby(EVENT_KEYS).agg(
        race_laps=("lap", "max"),
        n_duels=("passed", "size"),
        n_passes=("passed", "sum"),
        median_duel_deficit=("deficit_sec", "median"),
    ).reset_index()
    g["passes_per_race"] = g["n_passes"].astype(float)
    g["passes_per_lap"] = g["n_passes"] / g["race_laps"].clip(lower=1)
    g["pass_conversion"] = g["n_passes"] / g["n_duels"].clip(lower=1)
    g["duel_density"] = g["n_duels"] / g["race_laps"].clip(lower=1)
    return g[EVENT_KEYS + OVERTAKING_COLS]


ATTRITION_COLS = ["dnf_rate", "n_starters", "grid_finish_spearman",
                  "mean_abs_pos_change"]


def attrition_descriptors(seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    """Attrition and finishing-order stability from the race classification."""
    r = _read_seasons("race_results", seasons)
    if r.empty:
        return pd.DataFrame(columns=EVENT_KEYS + ATTRITION_COLS)
    r = r[r["did_start"].astype(bool)]
    rows = []
    for keys, g in r.groupby(EVENT_KEYS):
        cl = g[g["classified"].astype(bool)].dropna(subset=["grid_position", "finish_position"])
        rho = np.nan
        if len(cl) >= 5:
            rho = float(pd.Series(cl["grid_position"].values).corr(
                pd.Series(cl["finish_position"].values), method="spearman"))
        rows.append({
            **dict(zip(EVENT_KEYS, keys)),
            "dnf_rate": float(1.0 - g["classified"].astype(bool).mean()),
            "n_starters": int(len(g)),
            "grid_finish_spearman": rho,
            "mean_abs_pos_change": float((cl["finish_position"] - cl["grid_position"]).abs().mean())
            if len(cl) else np.nan,
        })
    return pd.DataFrame(rows)[EVENT_KEYS + ATTRITION_COLS]


SAFETY_CAR_COLS = ["n_sc", "n_vsc", "n_red", "sc_lap_frac", "neutralised_lap_frac",
                   "n_corners"]


def safety_car_descriptors(path: Path = TRACK_STATUS_CACHE) -> pd.DataFrame:
    """Safety-car / VSC / red-flag stats, if the cache has been built.

    Build it once with ``extract_safety_car_stats()`` (reads the warm FastF1
    cache, no network). Returns an empty frame if absent so callers degrade
    gracefully.
    """
    if not Path(path).exists():
        return pd.DataFrame(columns=EVENT_KEYS + SAFETY_CAR_COLS)
    df = pd.read_csv(path)
    for c in SAFETY_CAR_COLS:
        if c not in df.columns:
            df[c] = np.nan
    return df[EVENT_KEYS + SAFETY_CAR_COLS]


EMPIRICAL_COLS = TELEMETRY_COLS + SECTOR_COLS + OVERTAKING_COLS + ATTRITION_COLS + SAFETY_CAR_COLS


def build_event_descriptors(seasons: Iterable[int] = SEASONS,
                            telemetry_source: str = "practice",
                            include_safety_car: bool = True) -> pd.DataFrame:
    """One row per event: circuit key, config demands and every measured descriptor."""
    out = config_demands(seasons)
    for part in (telemetry_descriptors(telemetry_source, seasons),
                 sector_descriptors(seasons),
                 overtaking_descriptors(seasons),
                 attrition_descriptors(seasons)):
        if not part.empty:
            out = out.merge(part, on=EVENT_KEYS, how="left")
    if include_safety_car:
        sc = safety_car_descriptors()
        if not sc.empty:
            out = out.merge(sc, on=EVENT_KEYS, how="left")
    for c in EMPIRICAL_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out.sort_values(["season", "round"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# era normalisation + circuit profiles
# ---------------------------------------------------------------------------
def era_normalise(desc: pd.DataFrame, cols: Sequence[str],
                  by: str = "season", min_n: int = 5,
                  expanding: bool = False, window_seasons: int = 2) -> pd.DataFrame:
    """z-score each descriptor so eras cannot drive the clustering.

    ``expanding=False`` (default) standardises within season — correct for the
    descriptive/clustering path, where the whole calendar is in hand.

    ``expanding=True`` standardises each event against only events that
    happened STRICTLY BEFORE it, restricted to the trailing
    ``window_seasons`` seasons so regulation eras are still handled. Use this
    on any path that feeds a walk-forward model: the within-season version
    would reference later races in the same season, which is a (mild, but
    real) look-ahead.
    """
    out = desc.copy()
    cols = [c for c in cols if c in out.columns]
    if not expanding:
        for c in cols:
            def _z(s: pd.Series) -> pd.Series:
                if s.notna().sum() < min_n:
                    return pd.Series(np.nan, index=s.index)
                sd = s.std(ddof=0)
                return (s - s.mean()) / sd if sd and np.isfinite(sd) and sd > 0 else s * 0.0
            out[f"z_{c}"] = out.groupby(by)[c].transform(_z)
        return out

    out = out.sort_values(["season", "round"]).reset_index(drop=True)
    order = out["season"].astype(int) * 100 + out["round"].astype(int)
    for c in cols:
        vals = out[c].to_numpy(dtype=float)
        z = np.full(len(out), np.nan)
        for i in range(len(out)):
            ref = (order < order.iloc[i]) & (out["season"] >= out["season"].iloc[i] - window_seasons)
            v = vals[ref.to_numpy()]
            v = v[np.isfinite(v)]
            if len(v) < min_n or not np.isfinite(vals[i]):
                continue
            sd = v.std(ddof=0)
            z[i] = (vals[i] - v.mean()) / sd if sd > 0 else 0.0
        out[f"z_{c}"] = z
    return out


def build_circuit_profiles(desc: pd.DataFrame,
                           empirical_cols: Sequence[str],
                           config_cols: Sequence[str] = tuple(CONFIG_DEMAND_COLS),
                           min_editions: int = 1) -> pd.DataFrame:
    """Per-circuit profile: mean of within-season z-scores (era-free) for the
    empirical descriptors, plus the static config demands z-scored across
    circuits. Index = circuit."""
    d = era_normalise(desc, empirical_cols)
    zcols = [f"z_{c}" for c in empirical_cols if f"z_{c}" in d.columns]
    prof = d.groupby("circuit")[zcols].mean()
    prof["n_editions"] = d.groupby("circuit").size()

    cfg = d.groupby("circuit")[list(config_cols)].mean()
    cfg = (cfg - cfg.mean()) / cfg.std(ddof=0)
    prof = prof.join(cfg.add_prefix("z_"))

    prof["seasons"] = d.groupby("circuit")["season"].apply(
        lambda s: f"{int(s.min())}-{int(s.max())}")
    return prof[prof["n_editions"] >= min_editions]


# ---------------------------------------------------------------------------
# (b) clustering
# ---------------------------------------------------------------------------
# Interpretable axis definitions used for DETERMINISTIC cluster naming. Each is
# a (name, {z_col: weight}) pair. Axis scores are standardised ACROSS clusters
# so axes with more terms cannot out-shout shorter ones, then names are assigned
# greedily, strongest match first. This makes labels stable across refits
# instead of depending on KMeans' arbitrary cluster ids. The vocabulary is
# deliberately larger than k so the data chooses which names apply.
NAMING_AXES: List[Tuple[str, Dict[str, float]]] = [
    # low-braking, high-minimum-speed circuits (Spa/Suzuka/Silverstone family)
    ("flowing_high_speed", {"z_apex_speed": 1.0, "z_high_speed_demand": 1.0,
                            "z_apex_to_top_ratio": 0.7, "z_full_throttle_pct": 0.7,
                            "z_brake_pct": -1.0, "z_n_brake_zones": -0.7}),
    # long straights INTO heavy braking zones (Baku/Bahrain/Montreal family)
    ("stop_go_power", {"z_top_speed": 1.0, "z_straight_demand": 1.0,
                       "z_n_brake_zones": 0.7, "z_brake_pct": 0.7,
                       "z_apex_speed": -1.0}),
    # low speed everywhere, traction limited (Monaco/Singapore family)
    ("slow_technical_street", {"z_slow_demand": 1.0, "z_traction_demand": 1.0,
                               "z_top_speed": -1.0, "z_straight_demand": -1.0,
                               "z_apex_speed": -0.7}),
    ("high_deg_thermal", {"z_deg_severity": 1.0, "z_lap_time_sec": 0.3,
                          "z_traction_demand": 0.3}),
    ("chaotic_attrition", {"z_dnf_rate": 1.0, "z_sc_lap_frac": 1.0,
                           "z_n_sc": 0.7, "z_grid_finish_spearman": -1.0}),
    ("balanced_permanent", {}),   # fallback: whatever is left / least extreme
]


@dataclass
class ArchetypeModel:
    """A fitted archetype clustering. Everything needed to label new events."""
    k: int
    feature_cols: List[str]
    centroids: np.ndarray                  # (k, n_features) in standardised space
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    names: List[str]
    silhouette_by_k: Dict[int, float] = field(default_factory=dict)
    stability_by_k: Dict[int, float] = field(default_factory=dict)
    labels: Optional[pd.Series] = None     # circuit -> archetype name
    pca: Optional[object] = None
    fuzzifier: float = 2.0

    # -- projection -------------------------------------------------------
    def _standardise(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.scaler_mean) / self.scaler_std
        if self.pca is not None:
            Z = self.pca.transform(Z)
        return Z

    def distances(self, profiles: pd.DataFrame) -> np.ndarray:
        X = profiles.reindex(columns=self.feature_cols).to_numpy(dtype=float)
        X = np.where(np.isnan(X), self.scaler_mean, X)      # impute to the mean
        Z = self._standardise(X)
        return np.linalg.norm(Z[:, None, :] - self.centroids[None, :, :], axis=2)

    def predict(self, profiles: pd.DataFrame) -> pd.Series:
        d = self.distances(profiles)
        return pd.Series([self.names[i] for i in d.argmin(axis=1)], index=profiles.index)

    def membership(self, profiles: pd.DataFrame) -> pd.DataFrame:
        """Fuzzy c-means membership: w_i ∝ d_i^(-2/(m-1)), rows sum to 1.

        This is the continuous 'how Monaco-ish is this event' vector — far more
        useful for weighting than the hard label.
        """
        d = self.distances(profiles)
        d = np.maximum(d, 1e-9)
        p = -2.0 / (self.fuzzifier - 1.0)
        w = d ** p
        w = w / w.sum(axis=1, keepdims=True)
        return pd.DataFrame(w, index=profiles.index,
                            columns=[f"w_{n}" for n in self.names])


# The unnamed fallback axis is down-weighted so it only claims a cluster when no
# descriptive axis matches at all — an informative name beats "balanced".
FALLBACK_SCORE_SCALE = 0.5


def _name_clusters(centroids_orig: np.ndarray, feature_cols: Sequence[str]) -> List[str]:
    """Greedy deterministic naming from the interpretable axes.

    Match quality is the COSINE similarity between a centroid and an axis's
    weight vector, which is scale free: axes with more terms, and clusters that
    sit further from the origin, cannot win just by being bigger.
    """
    k = centroids_orig.shape[0]
    idx = {c: i for i, c in enumerate(feature_cols)}
    norms = np.linalg.norm(centroids_orig, axis=1)
    norms_safe = np.where(norms > 0, norms, 1.0)
    scores = np.zeros((k, len(NAMING_AXES)))
    for j, (_, weights) in enumerate(NAMING_AXES):
        if not weights:
            # "least extreme" cluster; scaled down so named axes win ties
            scores[:, j] = FALLBACK_SCORE_SCALE * (1.0 - norms / max(norms.max(), 1e-9))
            continue
        w = np.zeros(len(feature_cols))
        for col, wgt in weights.items():
            if col in idx:
                w[idx[col]] = wgt
        wn = np.linalg.norm(w)
        if wn == 0:
            continue
        scores[:, j] = (centroids_orig @ w) / (wn * norms_safe)
    names = [None] * k
    taken_axis, taken_cluster = set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-scores, axis=None), scores.shape))[0]
    for ci, aj in order:
        if ci in taken_cluster or aj in taken_axis:
            continue
        names[ci] = NAMING_AXES[aj][0]
        taken_cluster.add(ci); taken_axis.add(aj)
    for i in range(k):
        if names[i] is None:
            names[i] = f"archetype_{i}"
    return names


def fit_archetypes(profiles: pd.DataFrame,
                   feature_cols: Sequence[str],
                   k_range: Sequence[int] = (3, 4, 5),
                   pca_var: Optional[float] = 0.90,
                   n_init: int = 200,
                   random_state: int = 0,
                   stability_reps: int = 50,
                   verbose: bool = True) -> ArchetypeModel:
    """Cluster circuits into archetypes; pick k by silhouette.

    Unsupervised: no driver/race outcome is a target, so choosing k by
    silhouette is a fit-quality criterion, not outcome tuning.

    ``stability_reps`` bootstrap resamples of the circuits are clustered and
    compared to the full fit by adjusted Rand index — a cluster structure that
    is an artefact of 30 rows will show a low score.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    feature_cols = [c for c in feature_cols if c in profiles.columns]
    X = profiles[feature_cols].to_numpy(dtype=float)
    mu = np.nanmean(X, axis=0)
    X = np.where(np.isnan(X), mu, X)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd

    pca = None
    Zp = Z
    if pca_var is not None and Z.shape[1] > 3:
        pca = PCA(n_components=pca_var, svd_solver="full", random_state=random_state).fit(Z)
        Zp = pca.transform(Z)
        if verbose:
            print(f"  PCA: {Z.shape[1]} descriptors -> {Zp.shape[1]} components "
                  f"({100 * pca.explained_variance_ratio_.sum():.1f}% variance)")

    sil, models = {}, {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(Zp)
        sil[k] = float(silhouette_score(Zp, km.labels_))
        models[k] = km
        if verbose:
            print(f"  k={k}: silhouette {sil[k]:.3f}   sizes {np.bincount(km.labels_).tolist()}")

    stability = {}
    rng = np.random.default_rng(random_state)
    n = Zp.shape[0]
    for k in k_range:
        base = models[k].labels_
        aris = []
        for _ in range(stability_reps):
            idx = rng.choice(n, size=n, replace=True)
            uniq = np.unique(idx)
            if len(uniq) < k + 2:
                continue
            km2 = KMeans(n_clusters=k, n_init=20,
                         random_state=int(rng.integers(1 << 30))).fit(Zp[uniq])
            aris.append(adjusted_rand_score(base[uniq], km2.labels_))
        stability[k] = float(np.mean(aris)) if aris else np.nan
        if verbose:
            print(f"  k={k}: bootstrap ARI stability {stability[k]:.3f}")

    best_k = max(sil, key=sil.get)
    km = models[best_k]
    cent_pca = km.cluster_centers_
    # centroid back in standardised-descriptor space, for naming/profiling
    cent_orig = pca.inverse_transform(cent_pca) if pca is not None else cent_pca
    names = _name_clusters(cent_orig, feature_cols)

    model = ArchetypeModel(
        k=best_k, feature_cols=list(feature_cols), centroids=cent_pca,
        scaler_mean=mu, scaler_std=sd, names=names,
        silhouette_by_k=sil, stability_by_k=stability, pca=pca,
    )
    model.labels = pd.Series([names[i] for i in km.labels_], index=profiles.index,
                             name="archetype")
    model.centroid_profile = pd.DataFrame(cent_orig, index=names, columns=feature_cols)
    return model


# ---------------------------------------------------------------------------
# (c) per-event assignment
# ---------------------------------------------------------------------------
def assign_events(desc: pd.DataFrame, profiles: pd.DataFrame,
                  model: ArchetypeModel) -> pd.DataFrame:
    """Attach the circuit's archetype label and membership vector to each event."""
    memb = model.membership(profiles)
    lab = model.labels if model.labels is not None else model.predict(profiles)
    tbl = memb.join(lab.rename("archetype")).join(profiles[["n_editions"]])
    return desc.merge(tbl, left_on="circuit", right_index=True, how="left")


def build_track_archetypes(seasons: Iterable[int] = SEASONS,
                           telemetry_source: str = "practice",
                           k_range: Sequence[int] = (3, 4, 5),
                           feature_cols: Optional[Sequence[str]] = None,
                           verbose: bool = True
                           ) -> Tuple[pd.DataFrame, pd.DataFrame, ArchetypeModel]:
    """End-to-end: descriptors -> circuit profiles -> clusters -> per-event table."""
    desc = build_event_descriptors(seasons, telemetry_source)
    empirical = [c for c in EMPIRICAL_COLS if desc[c].notna().any()]
    profiles = build_circuit_profiles(desc, empirical)
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURE_COLS
    model = fit_archetypes(profiles, feature_cols, k_range=k_range, verbose=verbose)
    events = assign_events(desc, profiles, model)
    return events, profiles, model


# Curated clustering features: the descriptors that describe circuit CHARACTER.
# Counting-noise columns (n_starters, n_duels, race_laps) and near-duplicates are
# deliberately excluded; PCA handles the residual correlation.
SHAPE_FEATURE_COLS = [
    # what the lap DEMANDS — knowable before a wheel is turned in anger
    "z_straight_demand", "z_slow_demand", "z_high_speed_demand",
    "z_traction_demand", "z_deg_severity",
    "z_top_speed", "z_apex_speed", "z_min_speed", "z_apex_speed_spread",
    "z_apex_to_top_ratio", "z_full_throttle_pct", "z_brake_pct",
    "z_n_brake_zones", "z_gear_changes", "z_n_corners",
    "z_lap_time_sec", "z_sector_share_imbalance",
]

RACE_FEATURE_COLS = [
    # how the RACE tends to unfold there — measured from race outcomes
    "z_passes_per_lap", "z_pass_conversion",
    "z_dnf_rate", "z_grid_finish_spearman",
    "z_sc_lap_frac", "z_n_sc",
]

FULL_FEATURE_COLS = SHAPE_FEATURE_COLS + RACE_FEATURE_COLS

# The clustering DEFAULT is lap shape only. Measured, not assumed: adding the
# six race-outcome descriptors leaves the partition literally identical
# (adjusted Rand index 1.000) while *lowering* the silhouette 0.232 -> 0.192,
# so they contribute nothing to the structure and only import a class of
# leakage. They stay in the saved table as descriptor columns — a circuit's
# passing rate and safety-car frequency are worth having — they just do not
# define the archetypes. Pass ``FULL_FEATURE_COLS`` to reproduce the other fit.
DEFAULT_FEATURE_COLS = SHAPE_FEATURE_COLS


# ---------------------------------------------------------------------------
# leak-free variant for walk-forward consumers
# ---------------------------------------------------------------------------
def event_membership_asof(desc: pd.DataFrame, model: ArchetypeModel,
                          allow_current_practice: bool = True,
                          window_seasons: int = 2) -> pd.DataFrame:
    """Membership for each event using only information available BEFORE it.

    Three separate guards, because there are three ways to peek:

      * descriptors measured from a RACE (sector times, passes, attrition,
        safety cars) are averaged over *strictly earlier editions of that
        circuit only*;
      * practice telemetry from event e itself is kept when
        ``allow_current_practice`` — practice runs before qualifying and the
        race, so it is not a temporal-ordering artefact;
      * the z-score reference set is expanding (prior events only, trailing
        ``window_seasons`` seasons), so even the standardisation cannot
        reference later races in the same season.

    Config demands are static and always available, so a circuit's first ever
    visit still gets a membership — flagged with ``is_first_visit``.

    Use this, not the contemporaneous table, inside walk-forward models.
    """
    empirical = [c for c in EMPIRICAL_COLS if c in desc.columns and desc[c].notna().any()]
    d = era_normalise(desc, empirical, expanding=True, window_seasons=window_seasons)
    d = d.sort_values(["season", "round"]).reset_index(drop=True)

    cfg_raw = d.groupby("circuit")[CONFIG_DEMAND_COLS].mean()
    cfg_z = ((cfg_raw - cfg_raw.mean()) / cfg_raw.std(ddof=0)).add_prefix("z_")

    live_now = [f"z_{c}" for c in TELEMETRY_COLS if f"z_{c}" in d.columns] \
        if allow_current_practice else []
    hist_cols = [f"z_{c}" for c in empirical if f"z_{c}" in d.columns and f"z_{c}" not in live_now]

    rows, seen = [], {}
    for _, r in d.iterrows():
        c = r["circuit"]
        prior = seen.get(c)
        vec = {col: (np.nan if prior is None else float(np.nanmean(prior[col])))
               for col in hist_cols}
        for col in live_now:
            vec[col] = r.get(col, np.nan)
        if c in cfg_z.index:
            vec.update(cfg_z.loc[c].to_dict())
        rows.append({**{k: r[k] for k in EVENT_KEYS}, "circuit": c,
                     "is_first_visit": prior is None, "n_prior_editions":
                         0 if prior is None else len(prior[hist_cols[0]]) if hist_cols else 0,
                     **vec})
        store = seen.setdefault(c, {col: [] for col in hist_cols})
        for col in hist_cols:
            store[col].append(r.get(col, np.nan))

    out = pd.DataFrame(rows)
    feat = out.reindex(columns=model.feature_cols)
    memb = model.membership(feat)
    memb.index = out.index
    res = pd.concat([out[EVENT_KEYS + ["circuit", "is_first_visit", "n_prior_editions"]],
                     memb], axis=1)
    res["archetype_asof"] = memb.to_numpy().argmax(axis=1)
    res["archetype_asof"] = res["archetype_asof"].map(lambda i: model.names[i])
    return res


def load_track_archetypes(path: Path = ARCHETYPE_PATH) -> pd.DataFrame:
    """Load the saved per-event archetype table (built by scripts/112)."""
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# one-off extractor: safety car / track status, from the warm FastF1 cache
# ---------------------------------------------------------------------------
def extract_safety_car_stats(seasons: Optional[Dict[int, int]] = None,
                             out_path: Path = TRACK_STATUS_CACHE,
                             n_jobs: int = 8, verbose: bool = True) -> pd.DataFrame:
    """Per-race SC/VSC/red-flag counts + neutralised-lap fraction + corner count.

    Reads only the warm FastF1 cache (no telemetry, no weather -> fast). Writes
    ``data/interim/event_track_status.csv``. Idempotent-ish: rerun to refresh.
    """
    from joblib import Parallel, delayed
    from src.data.load_fastf1_data import enable_cache, load_session

    if seasons is None:
        seasons = {2018: 21, 2019: 21, 2020: 17, 2021: 22, 2022: 22,
                   2023: 23, 2024: 24, 2025: 24, 2026: 23}
    enable_cache(str(RAW_DIR / "cache"))

    def one(season: int, rnd: int):
        try:
            s = load_session(season, rnd, "R", telemetry=False, weather=False,
                             messages=True, laps=True)
        except Exception as e:                                   # pragma: no cover
            if verbose:
                print(f"  FAIL {season} R{rnd}: {e}", flush=True)
            return None
        try:
            ev = s.event["EventName"]
            ts = s.track_status
            st = ts["Status"].astype(str) if ts is not None and len(ts) else pd.Series(dtype=str)
            laps = s.laps
            total = int(laps["LapNumber"].max()) if len(laps) else 0
            neutral = sc = 0
            if total and "TrackStatus" in laps.columns:
                per_lap = laps.groupby("LapNumber")["TrackStatus"].apply(
                    lambda v: "".join(v.astype(str)))
                sc = int(per_lap.str.contains("4").sum())
                neutral = int(per_lap.str.contains("4|5|6").sum())
            n_corners = np.nan
            try:
                n_corners = int(len(s.get_circuit_info().corners))
            except Exception:
                pass
            return {"season": season, "round": rnd, "event_name": ev,
                    "n_sc": int((st == "4").sum()), "n_vsc": int((st == "6").sum()),
                    "n_red": int((st == "5").sum()),
                    "sc_lap_frac": sc / total if total else np.nan,
                    "neutralised_lap_frac": neutral / total if total else np.nan,
                    "race_laps_total": total, "n_corners": n_corners}
        except Exception as e:                                   # pragma: no cover
            if verbose:
                print(f"  PARSE FAIL {season} R{rnd}: {e}", flush=True)
            return None

    jobs = [(s, r) for s, n in seasons.items() for r in range(1, n + 1)]
    res = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(one)(s, r) for s, r in jobs)
    df = pd.DataFrame([r for r in res if r is not None]).sort_values(["season", "round"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    if verbose:
        print(f"Saved {out_path} ({len(df)} races)")
    return df
