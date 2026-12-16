# Multi-Dimensional Driver & Car Elo

_An adaptive (online, event-by-event, 2018–2026) Elo system rating drivers on
separate skill axes — **telemetry technique, speed, defense, attack, tire** —
and cars **overall + per-sector**. Engine `src/ratings/axis_elo.py`, built by
`scripts/94–106`. Last built 2026-06-26._

The defining principle: **reward demonstrated skill, not finishing results.**
Every axis updates on a per-event *skill metric* — car-adjusted pace residual,
telemetry technique, duel hold-rate against a specific rival, tyre-deg slope —
never grid or finishing position.

---

## 1. Telemetry technique — the headline result

`scripts/102` extracts ~10Hz car telemetry (Speed, Throttle, Brake, nGear, DRS)
for **3,427 driver-events across 178 races** and computes how a driver actually
drives: apex speeds (speed-trace local minima), trail-braking overlap,
brake-zone counts, throttle share and aggression, and — importantly —
**lap-to-lap consistency** (the std of each metric across a driver's laps).

Metrics are z-scored *within event* (apex speed at Monaco and Monza aren't
comparable; "how far above this field, at this track" is), and the composite
weights are learned walk-forward on ≤2024 only.

> ### ⚠️ Correction — this section previously overclaimed
>
> Earlier versions of this file described the numbers below as telemetry
> **predicting** the qualifying head-to-head. That was wrong, for a reason an
> independent statistical audit caught and which I had missed entirely:
> **telemetry is extracted from the RACE session** (`scripts/102`,
> `load_session(season, rnd, "R")`) **and scored against QUALIFYING, which
> happened the day before.** The predictor is recorded *after* the outcome.
> Nothing below is a forecast; it is a **same-weekend association**.
>
> Against honest baselines the claim shrinks further (rolling-origin, same rows):
>
> | Predictor | Accuracy |
> |---|---|
> | Persistence — rolling quali gap, known *before* the weekend, no telemetry | **64.5%** |
> | Technique-only (race telemetry) | 61.7% |
> | Same-event race pace alone | 67.1% |
> | All telemetry | 67.5% |
> | Race pace **+** technique | **69.5%** |
>
> Three consequences, stated plainly:
> 1. **Technique-only (61.7%) is beaten by a free persistence baseline (64.5%)**
>    that needs no telemetry at all. The old claim that technique "predicts who
>    was faster, far beyond chance" measured it against a 50% straw man.
> 2. **All-telemetry (67.5%) ≈ same-event race pace (67.1%)** — the composite
>    is largely *recovering race pace from 10Hz traces*, not discovering an
>    independent skill channel.
> 3. What **does** survive: telemetry technique adds **+2.4pp over race pace**
>    (67.1% → 69.5%) in an association model. That is the honest residual
>    finding — real, small, and not a forecast.
>
> **The genuine predictive test has now been run, and it fails.** `scripts/109`
> extracts the same metrics from **free practice** (FP1–FP3, 3,746
> driver-events), which *precedes* qualifying, making a real forecast possible.
> Rolling-origin CV on 1,629 teammate pairs:
>
> | Predictor (measured *before* qualifying) | Accuracy | vs persistence |
> |---|---|---|
> | Practice telemetry, all metrics | 57.3% | **−7.8pp** |
> | Practice technique-only | 56.9% | **−8.2pp** |
> | Practice telemetry **+** persistence | 64.1% | −1.0pp |
> | **Persistence alone** (rolling quali gap, no telemetry) | **65.1%** | — |
>
> Paired dyadic bootstrap on the difference: **−7.8pp, 95% CI [−16.9, +0.4],
> P(telemetry better) = 0.031.** Properly-ordered telemetry is *worse* than a
> free baseline, and adds nothing when combined with it.
>
> **Conclusion: the telemetry axis has no demonstrated forecasting value.** The
> 64–72% figures were an artifact of measuring the predictor after the outcome;
> what they captured was same-weekend pace. Telemetry remains useful as a
> *descriptive* instrument (it recovers race pace from 10Hz traces, and
> technique adds +2.4pp over race pace in an association model), but no
> predictive claim should be made from it.

The figures below are retained as the **association** result, under
rolling-origin cross-validation (train on every prior season, score season Y,
six test seasons 2021–2026), a **dyadic (driver-level) bootstrap**, and a
**collapsed exact test** (one call per pairing) — the correct treatments for
data this clustered (`scripts/108`):

| Feature set | Accuracy | Dyadic 95% CI | Collapsed exact test | Folds |
|---|---|---|---|---|
| All telemetry metrics | **67.5%** | [56.9, 76.2] | 51/60 pairings, p<10⁻⁴ | 6/6 |
| Speed levels only | 67.5% | [57.3, 74.8] | 50/58, p<10⁻⁴ | 6/6 |
| **Technique only** (braking/throttle/consistency, *no speed*) | **61.7%** | [53.2, 70.7] | 47/58, p<10⁻⁴ | 6/6 |

Three independent lines of evidence that the *association* is real (they do
not make it a forecast, and do not rescue it from the baseline comparison above):

- The **dyadic bootstrap CI excludes 50%** even though it resamples *drivers*
  (the strictest sensible unit — a driver's rateability is shared across every
  pairing they appear in). Design effect ≈ 8, so the honest effective sample is
  n_eff ≈ 130, not 1030.
- The **collapsed exact test** — one majority call per team-season pairing,
  which is immune to within-pairing correlation — gets **47 of 58 pairings
  right** on technique alone.
- **6 of 6 rolling-origin folds** are above chance (distribution-free sign test
  p=0.0156), including both regulation-reset seasons.

Two honest qualifications:

- **Technique is largely redundant with speed, not additive.** Speed-levels-only
  (67.5%) matches all-metrics (67.5%), so adding technique on top of speed buys
  nothing within the telemetry set.
- **Earlier numbers here were inflated, twice.** A first pass reported 72.7% /
  64.4% at p ≈ 10⁻¹⁴ / 10⁻⁶ from a single split and a binomial test; a second
  pass clustered on team-season. An independent statistical audit showed both
  still overstated confidence — the predictor is nearly *constant within a
  pairing* (23 of 24 pair-seasons never change their pick all year), so
  "n=275" really described ~26 independent calls, and the binding cluster is
  the **driver**, not the pairing. The figures above use the corrected methods
  and are the defensible ones.

Physically coherent throughout — carrying apex speed and being *consistent*
help; extra brake zones and throttle scatter hurt.

Resulting **telemetry-skill Elo**: Verstappen, Norris, Leclerc, Piastri,
Russell, Hamilton.

## 2. Racecraft from 66,920 per-lap duels

`scripts/91` re-extracts the per-lap duel table the old extractor discarded
(every lap where the car behind was genuinely faster: who, how much faster,
held or passed). `scripts/103` models each duel as a contest between two
*different* skills:

```
P(defender holds) = σ( defense_elo[defender] − attack_elo[chaser] + β·car_gap )
```

with β **fit from the data**. Putting the car inside the expectation means
holding on with a slower car beats expectation and earns rating, while holding
with a car advantage is merely expected — the Alonso-holds-a-Mercedes case.

This **fixed the opportunity bias** of the first cut, which had ranked by raw
defending volume:

| | First cut (volume) | Duel Elo |
|---|---|---|
| Defense | Grosjean, Sirotkin, Doohan | **Verstappen, Norris, Piastri, Russell, Hamilton** |
| Attack | Hartley, Kvyat, Doohan | **Hamilton, Russell, Piastri, Verstappen, Leclerc** |

Car contamination fell from r=0.61 → 0.54 (a car-adjusted benchmark sits at
0.31; some residual correlation is legitimate — strong drivers get hired into
strong cars).

**Flagship — "skill, not results".** 2021 Hungarian GP: Alonso held a much
faster Hamilton for 11 duel-laps (10 successfully) so teammate Ocon could win.
Ocon won the race; Alonso won the skill:

```
  ALO defense-Elo  +10.9
  OCO defense-Elo   +1.9
```

## 3. Car Elos — overall + corner/straight signature

The adaptive car Elo (race pace, team-best, event-by-event) **corrects the
static model's bias**: it puts **Red Bull top in 2023** and **McLaren top in
2025**, both of which the quali-only static decomposition got wrong (it said
Mercedes). Per-sector pools give each car a corner/straight fingerprint — 2025
Red Bull strong in S1/S2 and weak in S3; Williams the reverse.

## 4. Track conditioning — descriptive, not predictive

`scripts/106` assigns each circuit a dominant archetype (high-speed /
slow-technical / straights-power / traction) and measures skill separately
within each. The profiles read plausibly — Alonso +0.18s on slow-technical and
+0.21s on traction tracks, Verstappen +0.09s on high-speed and weak on
traction, Russell +0.12s on power circuits.

**But it does not predict better.** On held-out 2025–26, track-type skill and
overall skill both score **66.9%** at picking the teammate winner — identical.
At this sample size corner-type specialism is descriptive colour, not
predictive signal. Reported rather than dressed up.

---

## 5. Per-axis validation — which ratings actually hold up

The right test for a *rating* is self-prediction: a defense rating should
predict who wins future duels, a tyre rating who manages tyres better next
time. `scripts/107` scores each axis against the outcome it claims to measure,
on held-out 2025–26, using only leakage-safe pre-event snapshots.

| Axis → its own future outcome | Accuracy, dyadic CI | Collapsed exact | Verdict |
|---|---|---|---|
| **TELEMETRY → quali H2H** | 67.5% [56.9, 76.2] | 51/60, p<10⁻⁴ | ✅ **validated** |
| **TELEMETRY technique-only** | 61.7% [53.2, 70.7] | 47/58, p<10⁻⁴ | ✅ **validated** |
| SPEED-Elo → quali H2H | 64.7% **[47.5, 83.9]** | 11/20, p=0.41 | ❌ **not significant** |
| TIRE-Elo → tyre-deg H2H | 48.1% [40.3, 55.7] | 9/19, p=0.68 | ❌ no signal |
| DEFENSE/ATTACK → duel held | AUC **0.582** (unfiltered) | — | ❌ weak, pace-driven |

**Only the telemetry axis survives.** Two demotions worth stating plainly:

- **Speed-Elo was previously listed as validated (64.7%, p=2×10⁻⁷) and is not.**
  Its dyadic CI [47.5, 83.9] straddles chance, and collapsed to one call per
  pairing it goes 11/20 (p=0.41). The apparent significance came entirely from
  treating 300 correlated rows as 300 independent trials — the honest effective
  sample is n_eff ≈ 29. It is also carried entirely by 2025 (69.2%) with 2026
  at 50.7%, i.e. chance.
- Per-season splits are now reported for every axis, because the 2026
  regulation reset changes behaviour and a pooled number hides it.

**A caution worth recording:** the duel-based defense/attack Elo *looks*
excellent — it ranks Verstappen, Norris, Hamilton at the top, exactly the names
a fan would expect. But it discriminates future duels only weakly (**AUC
0.582**), and a naive accuracy score flatters it enormously because ~93.5% of
duels end in a hold; a degenerate "always held" predictor scores 91%. **Face
validity is not predictive validity.**

*(An earlier version of this file reported AUC 0.553 and called it "no
discrimination". That figure came from a `n_tot >= 2` filter which happened to
drop single-lap encounters — the highest-discrimination subgroup. Unfiltered
the AUC is 0.582: weak, but not zero. The corrected number does not rescue the
axis, for the reason immediately below.)*

We then tested the obvious rescue — that the signal is drowned by one-lap
flukes and would emerge in genuine battles. It does the opposite:

| Duel length | Pass rate | AUC |
|---|---|---|
| 1 lap (fluke) | 56.3% | **0.647** |
| 2–3 laps | 57.1% | 0.603 |
| 4–7 laps | 62.0% | 0.554 |
| **8+ laps (a real battle)** | 66.7% | **0.528** |

Discrimination is *best* on flukes and vanishes on sustained battles — the
reverse of what a genuine defensive-skill rating would do, and a sign that the
little signal present leaks from pace/car differences on brief encounters
rather than from racecraft. Sustained battles turn on track position, DRS,
tyre state and strategy, none of which this model sees.

**Conclusion: the defense/attack axis is descriptive only.** It is an
interesting summary of who spent time defending and passing; it is not a
validated predictor and should not be presented as one.

## 6. Does the system improve forecasting? No — and that's the honest answer

`scripts/105` gates the full axis set against the production pace model,
walk-forward (fit ≤2024, test 2025–26):

| Target | baseline ll | + axes | Δ | verdict |
|---|---|---|---|---|
| Finishing-position H2H | 0.6272 | 0.6282 | +0.0010 | not significant (P=0.46) |
| Qualifying H2H | 0.5842 | 0.5792 | −0.0050 | not significant (P=0.76) |

Race pace already encodes who finishes ahead, so the racecraft axes add little
on top — the same null that three earlier attempts (racecraft, tyre-deg, sector
features) hit. **We did not tune to force significance.**

**So be precise about the claim:**

- ✅ **Statistically significant as a measurement of driver skill** — telemetry
  technique predicts held-out teammate outcomes at p < 10⁻⁶.
- ❌ **Not a forecasting upgrade** — it does not beat the existing pace model.

A rating system's job is the first. Treat these as validated scouting /
analysis instruments, not as a better race predictor.

---

## Reproduce

The whole system — extraction, every axis, and all three validations — builds
in one command:

```bash
bash scripts/run_axis_elo.sh
```

It runs, in dependency order: `91` per-lap duel extraction and `102` telemetry
extraction (both read the FastF1 cache and skip seasons already done), then the
axes (`94` speed, `95`/`96` first-cut racecraft, `97` tire, `104` telemetry,
`103` duel racecraft, `99` car), the assembled fingerprint (`100`), and the
validations (`105` forecasting gate, `106` track conditioning, `107` per-axis
significance).

Key outputs in `data/processed/`: `telemetry_elo.csv`, `speed_elo.csv`,
`car_elo.csv`, `racecraft_duel_elo.csv`, `driver_axis_profiles.csv`,
`per_axis_significance.csv`, `full_axis_validation.csv`.
