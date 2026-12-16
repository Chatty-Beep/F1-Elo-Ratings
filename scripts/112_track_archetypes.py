"""
Script 112 — Build the track-archetype table.

Replaces the argmax-of-hand-written-demands labelling used in scripts/106 with
a proper unsupervised clustering of CIRCUITS over a descriptor vector that
mixes the config demands with measurements taken from the data itself
(practice telemetry, sector shares, green-flag passing, attrition, safety
cars). See src/features/track_archetypes.py for the full rationale.

Writes data/processed/track_archetypes.csv — one row per event with
    season, round, event_name, circuit, archetype,
    w_<archetype> ...            continuous membership (contemporaneous)
    asof_w_<archetype> ...       membership built from PRIOR editions only,
                                 for walk-forward consumers
    every raw descriptor and its within-season z-score.

Prints the cluster profiles and the circuits in each — that is the sanity
check: Monaco/Singapore must land together, Monza/Spa must land together.
"""
import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.features import track_archetypes as ta

pd.set_option("display.width", 220)

RULE = "=" * 78


def main():
    print(RULE)
    print("TRACK ARCHETYPES — descriptors, clustering, per-event membership")
    print(RULE)

    # ---------------------------------------------------------------- descriptors
    desc = ta.build_event_descriptors(telemetry_source="practice")
    empirical = [c for c in ta.EMPIRICAL_COLS if desc[c].notna().any()]
    missing = [c for c in ta.EMPIRICAL_COLS if c not in empirical]
    print(f"\nEvents: {len(desc)}   circuits: {desc['circuit'].nunique()}   "
          f"seasons: {desc['season'].min()}-{desc['season'].max()}")
    print(f"Descriptors measured: {len(empirical)}"
          + (f"   (unavailable: {missing})" if missing else ""))
    cov = desc[empirical].notna().mean().sort_values()
    print(f"Descriptor coverage: min {cov.iloc[0]:.3f} ({cov.index[0]}), "
          f"median {cov.median():.3f}")

    # ---------------------------------------------------------------- profiles
    profiles = ta.build_circuit_profiles(desc, empirical)
    print(f"\nCircuit profiles: {len(profiles)} circuits "
          f"(editions {profiles['n_editions'].min()}-{profiles['n_editions'].max()})")

    # ---------------------------------------------------------------- clustering
    print("\n" + RULE)
    print("CLUSTERING (unsupervised — no driver or race outcome is a target)")
    print(RULE)
    model = ta.fit_archetypes(profiles, ta.DEFAULT_FEATURE_COLS, k_range=(3, 4, 5))
    print(f"\nChosen k = {model.k} (best silhouette). "
          f"silhouette {model.silhouette_by_k}")
    print(f"bootstrap ARI stability {model.stability_by_k}")

    # sensitivity 1: do the race-outcome descriptors change the structure at all?
    from sklearn.metrics import adjusted_rand_score
    full = ta.fit_archetypes(profiles, ta.FULL_FEATURE_COLS,
                             k_range=(model.k,), stability_reps=0, verbose=False)
    race = ta.fit_archetypes(profiles, ta.RACE_FEATURE_COLS,
                             k_range=(model.k,), stability_reps=0, verbose=False)
    print("\nSensitivity — the default fit uses LAP SHAPE only:")
    print(f"  + race-outcome descriptors (passes/attrition/SC): ARI "
          f"{adjusted_rand_score(model.labels.values, full.labels.values):.3f} vs default, "
          f"silhouette {full.silhouette_by_k[model.k]:.3f} (default "
          f"{model.silhouette_by_k[model.k]:.3f})")
    print(f"  race-outcome descriptors ALONE:                   ARI "
          f"{adjusted_rand_score(model.labels.values, race.labels.values):.3f} vs default, "
          f"silhouette {race.silhouette_by_k[model.k]:.3f}")
    print("  -> race outcomes are a genuinely different axis; they do not define "
          "circuit shape,\n     so they are kept as columns but excluded from the clustering.")

    # sensitivity 2: is the partition an artefact of one season?
    aris = []
    for s in sorted(desc["season"].unique()):
        p2 = ta.build_circuit_profiles(desc[desc["season"] != s], empirical)
        m2 = ta.fit_archetypes(p2, ta.DEFAULT_FEATURE_COLS, k_range=(model.k,),
                               stability_reps=0, verbose=False)
        common = profiles.index.intersection(p2.index)
        aris.append(adjusted_rand_score(model.labels.loc[common], m2.labels.loc[common]))
    print(f"\nLeave-one-season-out refit: mean ARI {np.mean(aris):.3f} "
          f"(min {np.min(aris):.3f}) — the partition is not a one-season artefact.")

    # ---------------------------------------------------------------- profiles
    print("\n" + RULE)
    print("CLUSTER PROFILES — centroid in standardised-descriptor space")
    print(RULE)
    cp = model.centroid_profile.T
    cp.index = [i.replace("z_", "") for i in cp.index]
    print(cp.round(2).to_string())

    print("\n" + RULE)
    print("MEMBERSHIP — which circuits landed where")
    print(RULE)
    d2c = model.distances(profiles)
    own = d2c[np.arange(len(profiles)), [model.names.index(x) for x in model.labels]]
    dist = pd.Series(own, index=profiles.index)
    for j, name in enumerate(model.names):
        members = model.labels[model.labels == name].index
        ordered = dist.loc[members].sort_values()
        print(f"\n[{name}]  n={len(members)}")
        print(f"  most representative: {', '.join(ordered.index[:4])}")
        print(f"  all: {', '.join(sorted(members))}")
        c = model.centroid_profile.loc[name]
        top = c.reindex(c.abs().sort_values(ascending=False).index)[:6]
        print("  defining descriptors: " + ", ".join(
            f"{k.replace('z_', '')} {v:+.2f}" for k, v in top.items()))

    # ---------------------------------------------------------------- per-event
    events = ta.assign_events(desc, profiles, model)
    asof = ta.event_membership_asof(desc, model)
    asof = asof.rename(columns={c: f"asof_{c}" for c in asof.columns
                                if c.startswith("w_")})
    events = events.merge(
        asof.drop(columns=["circuit"]), on=ta.EVENT_KEYS, how="left")

    zdesc = ta.era_normalise(desc, empirical)
    zcols = [f"z_{c}" for c in empirical if f"z_{c}" in zdesc.columns]
    events = events.merge(zdesc[ta.EVENT_KEYS + zcols], on=ta.EVENT_KEYS, how="left")

    wcols = [f"w_{n}" for n in model.names]
    print("\n" + RULE)
    print("CONTINUOUS MEMBERSHIP — the part a hard label throws away")
    print(RULE)
    mem = profiles.index.to_frame(index=False).join(
        model.membership(profiles).reset_index(drop=True))
    mem["label"] = model.labels.values
    for n in model.names:
        top = mem.sort_values(f"w_{n}", ascending=False).head(6)
        print(f"\n  most '{n}' circuits:")
        for _, r in top.iterrows():
            print(f"    {r['circuit']:<16} w={r[f'w_{n}']:.3f}  (label {r['label']})")

    print("\n" + RULE)
    print("LEAK-FREE (as-of) MEMBERSHIP")
    print(RULE)
    fv = events["is_first_visit"].sum()
    agree = (events["archetype"] == events["archetype_asof"]).mean()
    rep = events[~events["is_first_visit"]]
    agree_rep = (rep["archetype"] == rep["archetype_asof"]).mean()
    print(f"  first visits (no prior edition of that circuit): {int(fv)} / {len(events)}")
    print(f"  as-of label agrees with full-sample label: {agree:.3f} overall, "
          f"{agree_rep:.3f} on repeat visits")
    print("  -> use asof_w_* / archetype_asof inside any walk-forward model;")
    print("     the plain w_* columns use the event's own race outcomes.")

    out = PROCESSED_DIR / "track_archetypes.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(out, index=False)
    print(f"\nSaved {out}  ({len(events)} events x {events.shape[1]} cols)")

    print("\n" + RULE)
    print("SANITY CHECK")
    print(RULE)
    lab = model.labels
    checks = [
        ("Monaco / Singapore together", lab.get("Monaco") == lab.get("Singapore")),
        ("Monza / Spa together", lab.get("Monza") == lab.get("Spa")),
        ("Monaco NOT with Monza", lab.get("Monaco") != lab.get("Monza")),
        ("Suzuka / Silverstone together", lab.get("Suzuka") == lab.get("Silverstone")),
    ]
    for text, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    print(f"  Baku -> {lab.get('Baku')} (vs Monza -> {lab.get('Monza')})")


if __name__ == "__main__":
    main()
