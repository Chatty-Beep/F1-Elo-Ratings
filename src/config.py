from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

TRACK_FEATURES = {
    "Bahrain Grand Prix": {
        "straight_demand": 0.75,
        "slow_demand": 0.65,
        "high_speed_demand": 0.35,
        "traction_demand": 0.70,
        "deg_severity": 0.80
    },
    "Saudi Arabian Grand Prix": {
        "straight_demand": 0.80,
        "slow_demand": 0.25,
        "high_speed_demand": 0.90,
        "traction_demand": 0.35,
        "deg_severity": 0.35
    },
    "Australian Grand Prix": {
        "straight_demand": 0.55,
        "slow_demand": 0.45,
        "high_speed_demand": 0.65,
        "traction_demand": 0.45,
        "deg_severity": 0.45
    },
    "Japanese Grand Prix": {
        "straight_demand": 0.35,
        "slow_demand": 0.25,
        "high_speed_demand": 0.95,
        "traction_demand": 0.40,
        "deg_severity": 0.65
    },
    "Chinese Grand Prix": {
        "straight_demand": 0.70,
        "slow_demand": 0.45,
        "high_speed_demand": 0.55,
        "traction_demand": 0.55,
        "deg_severity": 0.50
    },
    "Miami Grand Prix": {
        "straight_demand": 0.60,
        "slow_demand": 0.50,
        "high_speed_demand": 0.45,
        "traction_demand": 0.60,
        "deg_severity": 0.55
    },
    "Emilia Romagna Grand Prix": {
        "straight_demand": 0.45,
        "slow_demand": 0.45,
        "high_speed_demand": 0.75,
        "traction_demand": 0.45,
        "deg_severity": 0.45
    },
    "Monaco Grand Prix": {
        "straight_demand": 0.05,
        "slow_demand": 0.98,
        "high_speed_demand": 0.05,
        "traction_demand": 0.95,
        "deg_severity": 0.30
    },
    "Canadian Grand Prix": {
        "straight_demand": 0.70,
        "slow_demand": 0.55,
        "high_speed_demand": 0.35,
        "traction_demand": 0.65,
        "deg_severity": 0.40
    },
    "Spanish Grand Prix": {
        "straight_demand": 0.40,
        "slow_demand": 0.35,
        "high_speed_demand": 0.85,
        "traction_demand": 0.40,
        "deg_severity": 0.65
    },
    # 2026 renamed the Circuit de Barcelona-Catalunya race "Barcelona Grand Prix"
    # (the 2026 "Spanish Grand Prix" is a separate new Madrid circuit). Same
    # Catalunya track profile as the historical Spanish GP.
    "Barcelona Grand Prix": {
        "straight_demand": 0.40,
        "slow_demand": 0.35,
        "high_speed_demand": 0.85,
        "traction_demand": 0.40,
        "deg_severity": 0.65
    },
    "Austrian Grand Prix": {
        "straight_demand": 0.75,
        "slow_demand": 0.40,
        "high_speed_demand": 0.55,
        "traction_demand": 0.55,
        "deg_severity": 0.50
    },
    "British Grand Prix": {
        "straight_demand": 0.45,
        "slow_demand": 0.25,
        "high_speed_demand": 0.98,
        "traction_demand": 0.35,
        "deg_severity": 0.60
    },
    "Hungarian Grand Prix": {
        "straight_demand": 0.20,
        "slow_demand": 0.75,
        "high_speed_demand": 0.55,
        "traction_demand": 0.70,
        "deg_severity": 0.55
    },
    "Belgian Grand Prix": {
        "straight_demand": 0.80,
        "slow_demand": 0.25,
        "high_speed_demand": 0.85,
        "traction_demand": 0.30,
        "deg_severity": 0.40
    },
    "Dutch Grand Prix": {
        "straight_demand": 0.25,
        "slow_demand": 0.50,
        "high_speed_demand": 0.90,
        "traction_demand": 0.55,
        "deg_severity": 0.55
    },
    "Italian Grand Prix": {
        "straight_demand": 0.98,
        "slow_demand": 0.20,
        "high_speed_demand": 0.20,
        "traction_demand": 0.30,
        "deg_severity": 0.30
    },
    "Azerbaijan Grand Prix": {
        "straight_demand": 0.90,
        "slow_demand": 0.65,
        "high_speed_demand": 0.20,
        "traction_demand": 0.75,
        "deg_severity": 0.35
    },
    "Singapore Grand Prix": {
        "straight_demand": 0.15,
        "slow_demand": 0.92,
        "high_speed_demand": 0.10,
        "traction_demand": 0.85,
        "deg_severity": 0.85
    },
    "United States Grand Prix": {
        "straight_demand": 0.50,
        "slow_demand": 0.45,
        "high_speed_demand": 0.75,
        "traction_demand": 0.50,
        "deg_severity": 0.60
    },
    "Mexico City Grand Prix": {
        "straight_demand": 0.85,
        "slow_demand": 0.55,
        "high_speed_demand": 0.30,
        "traction_demand": 0.60,
        "deg_severity": 0.35
    },
    "São Paulo Grand Prix": {
        "straight_demand": 0.60,
        "slow_demand": 0.45,
        "high_speed_demand": 0.70,
        "traction_demand": 0.45,
        "deg_severity": 0.55
    },
    "Sao Paulo Grand Prix": {
    "straight_demand": 0.60,
    "slow_demand": 0.45,
    "high_speed_demand": 0.70,
    "traction_demand": 0.45,
    "deg_severity": 0.55
    },
    "Las Vegas Grand Prix": {
        "straight_demand": 0.95,
        "slow_demand": 0.55,
        "high_speed_demand": 0.15,
        "traction_demand": 0.65,
        "deg_severity": 0.25
    },
    "Qatar Grand Prix": {
        "straight_demand": 0.35,
        "slow_demand": 0.20,
        "high_speed_demand": 0.92,
        "traction_demand": 0.35,
        "deg_severity": 0.75
    },
    "Abu Dhabi Grand Prix": {
        "straight_demand": 0.60,
        "slow_demand": 0.50,
        "high_speed_demand": 0.40,
        "traction_demand": 0.65,
        "deg_severity": 0.40
    },
    "French Grand Prix": {
        "straight_demand": 0.55,
        "slow_demand": 0.35,
        "high_speed_demand": 0.75,
        "traction_demand": 0.45,
        "deg_severity": 0.55
    },
    "German Grand Prix": {
        "straight_demand": 0.65,
        "slow_demand": 0.45,
        "high_speed_demand": 0.55,
        "traction_demand": 0.55,
        "deg_severity": 0.50
    },
    "Russian Grand Prix": {
        "straight_demand": 0.75,
        "slow_demand": 0.55,
        "high_speed_demand": 0.40,
        "traction_demand": 0.70,
        "deg_severity": 0.30
    },
    "Mexican Grand Prix": {
        "straight_demand": 0.85,
        "slow_demand": 0.55,
        "high_speed_demand": 0.30,
        "traction_demand": 0.60,
        "deg_severity": 0.35
    },
    "Brazilian Grand Prix": {
        "straight_demand": 0.60,
        "slow_demand": 0.45,
        "high_speed_demand": 0.70,
        "traction_demand": 0.45,
        "deg_severity": 0.55
    },
    "Styrian Grand Prix": {
        "straight_demand": 0.75,
        "slow_demand": 0.40,
        "high_speed_demand": 0.55,
        "traction_demand": 0.55,
        "deg_severity": 0.50
    },
    "70th Anniversary Grand Prix": {
        "straight_demand": 0.45,
        "slow_demand": 0.25,
        "high_speed_demand": 0.98,
        "traction_demand": 0.35,
        "deg_severity": 0.60
    },
    "Tuscan Grand Prix": {
        "straight_demand": 0.40,
        "slow_demand": 0.20,
        "high_speed_demand": 0.95,
        "traction_demand": 0.30,
        "deg_severity": 0.70
    },
    "Eifel Grand Prix": {
        "straight_demand": 0.50,
        "slow_demand": 0.45,
        "high_speed_demand": 0.65,
        "traction_demand": 0.55,
        "deg_severity": 0.50
    },
    "Portuguese Grand Prix": {
        "straight_demand": 0.40,
        "slow_demand": 0.35,
        "high_speed_demand": 0.85,
        "traction_demand": 0.45,
        "deg_severity": 0.60
    },
    "Turkish Grand Prix": {
        "straight_demand": 0.55,
        "slow_demand": 0.35,
        "high_speed_demand": 0.85,
        "traction_demand": 0.40,
        "deg_severity": 0.65
    },
    "Sakhir Grand Prix": {
        "straight_demand": 0.85,
        "slow_demand": 0.45,
        "high_speed_demand": 0.30,
        "traction_demand": 0.65,
        "deg_severity": 0.55
    }
}


# ---------------------------------------------------------------------------
# Circuit identity
# ---------------------------------------------------------------------------
# An event NAME is not a circuit identity.  The same name can denote different
# circuits in different seasons, and 2026 is the first case in this dataset:
# Spain hosts TWO races, at DIFFERENT circuits.
#
#   2026 R7   "Barcelona Grand Prix"  -> Circuit de Catalunya
#   2026 R14  "Spanish Grand Prix"    -> the new Madrid circuit (Madring)
#
# "Spanish Grand Prix" is Catalunya in every season 2018-2025, so its
# TRACK_FEATURES entry is CORRECT for those seasons and wrong only for 2026.
# That is why this is a season-aware remap and not an edit to the profile:
# editing the profile would silently re-describe eight seasons of Catalunya.
#
# Any (season, event_name) not listed here resolves to the event name itself.
SEASON_EVENT_TRACK_OVERRIDES = {
    (2026, "Spanish Grand Prix"): "Madrid Grand Prix",
    (2026, "Bahrain Grand Prix"): "Sepang Grand Prix",  # R16 Sepang; FastF1 reuses the Bahrain name (no real Sakhir round in 2026)
}

# Circuits that are genuinely on the calendar but have NO established demand
# profile.  Membership here is a deliberate declaration of ignorance: consumers
# must ABSTAIN rather than substitute a neighbouring circuit's profile or fall
# through to a default cluster.  It is what separates "we know that we do not
# know" from "somebody forgot to register a circuit", which is an error.
#
# Madrid has never been run, and the 2026 telemetry / sector / compound
# extracts currently stop at round 7, so there is nothing measured to derive a
# profile from either.  Inventing five numbers for it would be precisely the
# confident wrongness this project exists to avoid.
UNPROFILED_TRACKS = {
    "Madrid Grand Prix",
    "Sepang Grand Prix",
}


def resolve_track_key(season, event_name) -> str:
    """Season-aware circuit key for an event.

    This is the ONLY correct way to look a circuit up.  Keying on ``event_name``
    alone is what let 2026 Madrid inherit Catalunya's profile.
    """
    return SEASON_EVENT_TRACK_OVERRIDES.get(
        (int(season), str(event_name)), str(event_name)
    )


def track_demands(season, event_name):
    """The five demands for an event, or ``None`` if the circuit is unprofiled.

    Raises ``KeyError`` for a circuit that is neither profiled nor acknowledged
    as unprofiled.  That is the point: a genuinely new circuit has to be
    registered explicitly in one list or the other.  It must never reach a
    silent default, because a silent default is indistinguishable from a
    measurement.
    """
    key = resolve_track_key(season, event_name)
    if key in TRACK_FEATURES:
        return TRACK_FEATURES[key]
    if key in UNPROFILED_TRACKS:
        return None
    raise KeyError(
        f"Unregistered circuit {key!r} (season={season}, event={event_name!r}). "
        f"Add a profile to TRACK_FEATURES, or add {key!r} to UNPROFILED_TRACKS "
        "to declare it explicitly unknown. Do not leave it to a default."
    )
# Model/variant/combo selection ("best" picks) may only use rows with
# season <= SELECTION_CUTOFF_SEASON, so later seasons are genuinely
# out-of-sample for model choice. See src/selection.py.
SELECTION_CUTOFF_SEASON = 2024
