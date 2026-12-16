# Plan — Holistic, multi-component F1 rating system

Status: PLAN, not yet implemented. Created 2026-04-23.

## Goal

Replace the pairwise teammate-H2H Elo with a unified rating model that
captures:

1. **Holistic skill** updated from full-field results, not just teammate pairs
2. **Defensive ability** — slower cars that hold off faster ones get rewarded
3. **Tire-management skill** — gentler on rubber = bonus
4. **Track-shape × driver-strength interaction** — corners vs straights vs
   per-sector specialism
5. **Weather conditioning** — separate wet/dry skill tracks
6. **Car performance** — disentangle driver skill from car package per dimension

The output is a Bayesian generative model: each driver has a *skill vector*
(corner, straight, tire-deg, defense, wet, overall), each car a
*performance vector*, each track a *demand vector*. Lap times and finish
positions are sampled from these. Bayesian updates after each event.

This is much bigger than the current pairwise model. The plan below is
phased — each phase produces a usable artifact and is independently
evaluable. We can stop after any phase and still have a real improvement.

---

## Phase 1 — Holistic single-skill Elo (Plackett-Luce update)

**What**: replace the current `field_elo` (pairwise updates per event with
K=4) with a true multi-player Plackett-Luce update that uses the full
finishing order. Each event updates every driver's rating based on actual
vs expected position given the field that day.

**Why first**: it's a cleaner foundation that everything else builds on.
Existing field_elo is only updated against the median; it doesn't fully
exploit the full ordering. Plackett-Luce naturally handles arbitrary
field sizes and gives proper rating updates for every driver.

**Files**:
- `src/ratings/plackett_luce.py` — MLE / iterative update solver
- `scripts/48_build_pl_elo.py` — walk-forward PL Elo builder
- Output: `data/processed/pl_elo_driver.csv` (`driver, season, round, pl_skill_pre`)

**Symmetry/leakage**: skill is per-driver, not per-pair. Walk-forward (use
only events with `event_idx < current` to update before current).

**Evaluation**: feed `pl_skill_pre` into the existing pairwise model as a
new feature; see if it beats the existing `field_elo_pre`. Also feed into
`scripts/47_grid_prediction.py` and check winner-hit improvement.

**Risk**: PL fit at small per-event sample (~20 drivers) may be noisy.
Mitigate with shrinkage prior toward 0.

**Scope**: ~250 LOC, 1 session.

---

## Phase 2 — Track-demand vectors + per-sector driver/car ratings

**What**: Extend the rating from a scalar skill to a per-axis skill vector.
- Track demand: derived from sector-time variance and lap-time decomposition
  - `corner_intensity`, `straight_intensity`, `traction_intensity`,
    `braking_intensity` per track
- Driver skill: `corner_skill`, `straight_skill`, `traction_skill`,
  `braking_skill` (4-dim instead of 1)
- Car package: `corner_perf`, `straight_perf`, ... (4-dim)
- Predicted relative lap time = T(driver_skill · track_demand) +
  T(car_perf · track_demand) + noise

**Why**: this is the biggest signal we're not currently using. Mercedes is
fast in slow corners but slow on straights; Red Bull was the opposite in
2022. Currently the model averages this out.

**Data**: we already have sector_pace_*.csv (script 38). Extend to per-mini-
sector if FastF1 telemetry has per-marshalling-sector data (it does — there
are typically 25-30 micro-sectors per lap available via `session.get_circuit_info()`).

**Files**:
- `src/features/extract_track_demand_vectors.py` — derives per-track demand
  vector from session sector-time data
- `src/ratings/multi_axis_skill.py` — per-driver/per-car axis updates
- `scripts/49_extract_micro_sectors.py` — optional micro-sector extraction
  if we go beyond the 3 fastf1 sector splits

**Evaluation**: do per-axis skills + per-axis car perf jointly explain
finishing position better than the current scalar field_elo? Walk-forward,
compare to Phase-1 and to baseline.

**Risk**: identifiability — driver skill and car perf may not be separable
without more constraints. Common workaround: assume car_perf is constant
within a season per team; driver_skill is per-driver and continuous.

**Scope**: ~600 LOC across multiple files, 2-3 sessions. Largest single phase.

---

## Phase 3 — Defensive / attacking lap-by-lap rating

**What**: detect "defensive stints" — laps where a chasing car is faster
but doesn't pass — and credit the defender with a rating bonus
proportional to (pace deficit × laps held). Symmetric for successful
overtakes by faster-than-expected cars.

**Concrete signal**:
1. From cached lap data: per-lap (driver, position, lap_time)
2. For each chase pair (car at position p, car at position p+1):
   - If trailing-car_lap_time < leading-car_lap_time for ≥3 consecutive
     laps without passing → this is a "successful defense"
   - Defense quality = (mean pace deficit) × (laps held without passing)
3. Aggregate per driver per event → "defense_quality_event"
4. Walk-forward driver-level "defense_skill" rating

**Why**: currently the model treats finishing 8th vs 9th the same regardless
of how much you fought to keep that position. Drivers like Alonso and
Pérez are renowned defenders; the current model can't see that.

**Data**: requires lap-by-lap *position* data per driver. FastF1's
`session.laps` has `Position` column AND `LapNumber`, so we can reconstruct
the chasing pairs.

**Caveat**: we saw warnings earlier ("Car position data is unavailable")
on some sessions. Need to verify per-lap position is available across the
2018-2024 cache; fall back gracefully when it isn't.

**Files**:
- `src/features/compute_defense_features.py` — per-event defense quality
- `scripts/50_extract_defense_features.py` — walk the cache
- Output: `data/raw/results/defense_quality_{season}.csv`
- Add to `scripts/03_build_processed_dataset.py` and to all relevant models

**Evaluation**: does adding `rolling_defense_quality` improve race
prediction on contested-finish slices specifically? Test as a feature in
script 33's orthogonal model.

**Risk**: noisy signal; one-lap blocking moves may not be telemetrically
distinguishable from organic gap dynamics.

**Scope**: ~400 LOC, 2 sessions. Significant data-extraction work.

---

## Phase 4 — Tire-degradation skill

**What**: per-driver per-stint pace decay slope. Drivers who are gentle on
tires have a flatter slope. Compare to teammate same-compound same-event
(controls for car).

**Concrete signal**:
1. From cached lap data: per-lap (driver, compound, tyre_life, lap_time)
2. Within a stint, fit `lap_time = a + b * tyre_life` per driver
3. Driver's "deg_skill" = -b (more positive = gentler)
4. Walk-forward rolling mean per driver

**Why**: Hamilton and Alonso are famously tire-management masters; the
current `compound_pace` features collapse this into a single median per
compound, losing the *slope* information.

**Data**: already in cache. We extracted `compound_pace` (median lap time
per compound); now we'd extract per-stint slopes.

**Files**:
- `src/features/compute_degradation_skill.py`
- `scripts/51_extract_degradation_skill.py`
- Output: `data/raw/results/deg_skill_{season}.csv`
- Wire into `scripts/03_build_processed_dataset.py` and downstream

**Evaluation**: does `rolling_deg_skill` improve race prediction on long
high-deg events (Spain, Bahrain)?

**Risk**: stint truncation by safety cars/strategy creates noisy slopes.
Need to filter to "clean" stints (≥10 laps, no SC).

**Scope**: ~250 LOC, 1 session.

---

## Phase 5 — Weather-conditional skill

**What**: separate wet/dry rating tracks per driver.
`wet_skill_pre` and `dry_skill_pre` updated independently from wet vs dry
events.  At prediction time, use the appropriate rating based on
forecast weather.

**Why**: Hamilton in 2008 was a different driver in the wet than dry. We
already have `is_wet_event` flag and wet-conditional priors. This phase
formalizes them as proper Elo tracks.

**Files**:
- Update existing `src/ratings/field_elo.py` to maintain both tracks
- Or: `src/ratings/weather_conditional_elo.py` — new module
- Output: `weather_elo_driver.csv`

**Evaluation**: improvement on the wet-event slice specifically.

**Risk**: small wet-event sample (~10-15 wet events across 2018-2024)
makes the wet rating high-variance.

**Scope**: ~200 LOC, 1 session.

---

## Phase 6 — Integrated generative model

**What**: combine Phases 1-5 into one coherent likelihood:

```
For each driver d in event e:
  baseline_pace(d,e)
    = car_perf[team(d,e)] · track_demand[e]
    + driver_skill[d] · track_demand[e]
    + weather_skill[d, e.weather]
    + tire_deg_skill[d] · expected_stint_length[e]
    + defense_bonus[d] · prob_defense_situation[e]
  predicted_finish_position[d,e] = rank-by-baseline_pace + crash_noise
```

Fit jointly via maximum-likelihood walk-forward. Evaluate with the existing
pairwise + grid metrics.

**Why**: the per-component ratings only realize their full value if we
combine them coherently. Doing them ad-hoc in script 33 leaves interaction
gains on the table.

**Files**:
- `scripts/52_integrated_model.py`
- `src/models/generative_rating.py`

**Evaluation**: must beat the current `avg_*_best_preds.csv` on log-loss,
Brier, accuracy, and grid-prediction winner hit-rate.

**Risk**: identifiability + complexity. Many parameters, finite data.
Bayesian shrinkage / regularization is essential.

**Scope**: ~800 LOC, 2-3 sessions. Highest risk, highest payoff.

---

## Suggested order

Strongest payoff per session:
1. **Phase 1** (holistic PL Elo) — 1 session, foundation, low risk
2. **Phase 4** (tire deg skill) — 1 session, low risk, possibly meaningful
3. **Phase 2** (track demand × driver skill axes) — 2-3 sessions, biggest single signal
4. **Phase 5** (weather conditional) — 1 session, easy extension
5. **Phase 3** (defense detection) — 2 sessions, depends on FastF1 position data quality
6. **Phase 6** (integrated model) — 2-3 sessions, combines everything

Total: 9-12 sessions of work for the full system.

---

## Stop-and-evaluate gates

After each phase, the new feature should improve at least one of:
- pairwise log-loss / accuracy / ECE (existing eval)
- grid winner hit-rate / podium overlap / Spearman ρ

If a phase shows no improvement on any axis, stop and reassess before
continuing. Don't pile on features that don't pay off.

---

## What stays unchanged

- Walk-forward evaluation (no leakage)
- `p(a>b)+p(b>a)=1` symmetry for pairwise outputs (still required)
- Use the existing 7-season dataset
- Existing pipeline runner stays as the regression test
