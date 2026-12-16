"""Circuit identity must be season-aware, and ignorance must stay visible.

The bug these tests exist to prevent: in 2026 Spain hosts two races at two
different circuits -- R7 "Barcelona Grand Prix" at Catalunya and R14 "Spanish
Grand Prix" at the new Madring.  Because "Spanish Grand Prix" is *also* the
Catalunya event name for 2018-2025, TRACK_FEATURES held that key already, so
Madrid silently inherited Catalunya's aero and degradation profile AND the
missing-track guard could not fire, because nothing was missing.
"""
import numpy as np
import pandas as pd
import pytest

from src.config import (
    TRACK_FEATURES,
    UNPROFILED_TRACKS,
    resolve_track_key,
    track_demands,
)
from src.features.add_track_buckets import add_track_buckets
from src.features.add_track_features import add_track_features
from src.features.add_cluster_momentum import _assign_cluster
from src.features.track_archetypes import CIRCUIT_ALIASES, circuit_key
from src.ratings.field_elo import get_track_cluster


# --- the specific bug -------------------------------------------------------

def test_2026_spain_is_two_different_circuits():
    barcelona = resolve_track_key(2026, "Barcelona Grand Prix")
    madrid = resolve_track_key(2026, "Spanish Grand Prix")
    assert barcelona != madrid
    assert circuit_key("Barcelona Grand Prix", 2026) == "Catalunya"
    assert circuit_key("Spanish Grand Prix", 2026) == "Madring"


@pytest.mark.parametrize("season", range(2018, 2026))
def test_historical_spanish_gp_is_still_catalunya(season):
    """The pre-2026 profile must be untouched — this is the no-op guarantee."""
    assert resolve_track_key(season, "Spanish Grand Prix") == "Spanish Grand Prix"
    assert track_demands(season, "Spanish Grand Prix") == TRACK_FEATURES["Spanish Grand Prix"]
    assert circuit_key("Spanish Grand Prix", season) == "Catalunya"


def test_madrid_abstains_rather_than_inheriting_catalunya():
    assert track_demands(2026, "Spanish Grand Prix") is None
    assert resolve_track_key(2026, "Spanish Grand Prix") in UNPROFILED_TRACKS
    # and it must not be silently bucketed into a real Elo pool
    assert get_track_cluster(2026, "Spanish Grand Prix") == "unknown"
    assert get_track_cluster(2026, "Barcelona Grand Prix") == "high_speed"


# --- the general invariants -------------------------------------------------

def test_unregistered_circuit_raises_rather_than_defaulting():
    with pytest.raises(KeyError):
        track_demands(2026, "Definitely Not A Real Grand Prix")


def test_distinct_circuits_never_share_a_profile():
    """A copied TRACK_FEATURES key is exactly how Madrid got Catalunya's profile.

    Identical profiles are legitimate when the keys denote the SAME physical
    circuit (Austrian/Styrian at the Red Bull Ring, British/70th Anniversary at
    Silverstone, the Mexico and Brazil renames).  They are a bug when the keys
    denote different circuits.
    """
    by_profile: dict = {}
    for key, profile in TRACK_FEATURES.items():
        by_profile.setdefault(tuple(sorted(profile.items())), []).append(key)

    for keys in by_profile.values():
        if len(keys) == 1:
            continue
        circuits = {CIRCUIT_ALIASES.get(k, k) for k in keys}
        assert len(circuits) == 1, (
            f"{keys} share a byte-identical demand profile but map to different "
            f"circuits {sorted(circuits)}. Either they are the same circuit (add "
            "the alias) or one of them needs its own profile."
        )


def test_every_profiled_key_is_not_also_declared_unknown():
    assert not (set(TRACK_FEATURES) & UNPROFILED_TRACKS)


# --- ignorance must survive the feature pipeline ----------------------------

def test_nan_demands_do_not_become_confident_zero_buckets():
    """(NaN >= 0.75).astype(int) == 0 asserts 'not high-speed' from no data."""
    df = pd.DataFrame({
        "high_speed_demand": [0.85, np.nan],
        "traction_demand": [0.40, np.nan],
        "deg_severity": [0.65, np.nan],
    })
    out = add_track_buckets(df)
    assert out.loc[0, "is_high_speed_track"] == 1
    assert out.loc[0, "is_high_deg_track"] == 1
    for col in ["is_high_speed_track", "is_traction_track", "is_high_deg_track"]:
        assert pd.isna(out.loc[1, col]), f"{col} silently became {out.loc[1, col]!r}"


def test_unprofiled_event_gets_nan_demands_and_a_known_flag():
    df = pd.DataFrame({
        "season": [2026, 2026, 2024],
        "event_name": ["Barcelona Grand Prix", "Spanish Grand Prix", "Spanish Grand Prix"],
    })
    out = add_track_features(df)
    assert out.loc[0, "track_profile_known"] == 1
    assert out.loc[1, "track_profile_known"] == 0
    assert out.loc[2, "track_profile_known"] == 1
    assert pd.isna(out.loc[1, "straight_demand"])
    # Catalunya, reached by two different event names in two seasons, agrees
    assert out.loc[0, "high_speed_demand"] == out.loc[2, "high_speed_demand"]


def _load_script_55():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "55_predict_next_race.py"
    spec = importlib.util.spec_from_file_location("s55", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_wdt():
    """Eight Catalunya editions named "Spanish Grand Prix", plus one 2026 round."""
    rows = []
    for i, season in enumerate(range(2018, 2026), start=1):
        for drv in ["AAA", "BBB"]:
            rows.append({"season": season, "round": 5, "event_name": "Spanish Grand Prix",
                         "driver": drv, "event_idx": i,
                         "high_speed_demand": 0.85, "straight_demand": 0.40,
                         "is_high_speed_track": 1.0})
    for drv in ["AAA", "BBB"]:
        rows.append({"season": 2026, "round": 7, "event_name": "Barcelona Grand Prix",
                     "driver": drv, "event_idx": 9,
                     "high_speed_demand": 0.85, "straight_demand": 0.40,
                     "is_high_speed_track": 1.0})
    return pd.DataFrame(rows)


def test_live_predictor_does_not_hand_madrid_catalunyas_profile():
    """The serving path had the same bug: a season-blind substring match on the
    event name ("Spanish") pulled all eight Catalunya editions onto Madrid's
    race card -- output a user acts on."""
    m = _load_script_55()
    wdt = _fake_wdt()

    madrid = m.build_next_event_rows(wdt, "Spanish Grand Prix", 2026)
    assert int(madrid["track_profile_known"].iloc[0]) == 0
    for col in ["high_speed_demand", "straight_demand", "is_high_speed_track"]:
        assert pd.isna(madrid[col].iloc[0]), f"{col} was imputed for an unprofiled circuit"

    # the same event name in a season where it really is Catalunya is unaffected
    catalunya = m.build_next_event_rows(wdt, "Spanish Grand Prix", 2025)
    assert int(catalunya["track_profile_known"].iloc[0]) == 1
    assert catalunya["high_speed_demand"].iloc[0] == 0.85


def test_cluster_momentum_abstains_on_an_unprofiled_circuit():
    unprofiled = {"straight_demand": np.nan, "high_speed_demand": np.nan,
                  "is_high_speed_track": np.nan}
    assert _assign_cluster(unprofiled) == "unknown"
    # a real circuit is unaffected
    known = {"straight_demand": 0.40, "high_speed_demand": 0.85,
             "is_high_speed_track": 1}
    assert _assign_cluster(known) == "high_speed"


# --- 2026 R16: Sepang is run under the "Bahrain Grand Prix" name ------------

def test_2026_bahrain_name_is_sepang_not_sakhir():
    assert resolve_track_key(2026, "Bahrain Grand Prix") == "Sepang Grand Prix"
    assert resolve_track_key(2026, "Bahrain Grand Prix") != resolve_track_key(2025, "Bahrain Grand Prix")
    assert resolve_track_key(2026, "Bahrain Grand Prix") in UNPROFILED_TRACKS
    assert track_demands(2026, "Bahrain Grand Prix") is None
    assert circuit_key("Bahrain Grand Prix", 2026) == "Sepang"
    assert get_track_cluster(2026, "Bahrain Grand Prix") == "unknown"


@pytest.mark.parametrize("season", range(2018, 2026))
def test_historical_bahrain_gp_is_still_sakhir(season):
    """No real Sakhir "Bahrain Grand Prix" round exists in 2026 (checked against
    quali/race_results R1-14), so the (2026, name) override cannot catch one;
    every earlier season must be untouched."""
    assert resolve_track_key(season, "Bahrain Grand Prix") == "Bahrain Grand Prix"
    assert track_demands(season, "Bahrain Grand Prix") == TRACK_FEATURES["Bahrain Grand Prix"]
    assert circuit_key("Bahrain Grand Prix", season) == "Bahrain"
