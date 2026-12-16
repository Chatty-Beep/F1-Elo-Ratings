# Project Plan — An Absolute F1 Driver Skill Index

_Written 2026-07-31, after a long empirical phase whose main product was a set
of hard constraints. This plan is built around those constraints rather than
around what would be nice to have._

---

## 0. The goal, stated precisely

**Measure driver skill, separated from the car, on an absolute scale.**

"Absolute" is the hard word. The project currently produces *relative* ratings:
a teammate head-to-head tells you A beats B, in the same machinery. That is the
cleanest car control available — but the numbers do not connect across the
grid. A direct test showed that for a pairing's first-ever meeting, with both
drivers already well-rated elsewhere, prediction is **52.2% (n=23) — chance**.
The pairwise islands do not join up.

So the goal is not "a better Elo". It is: **produce per-driver quantities that
require no opponent, on one scale, each validated as a real and stable property
of the driver.**

---

## 1. Constraints established empirically (do not re-litigate these)

These cost weeks to establish. Every phase below is designed around them.

| Finding | Number | Consequence for the plan |
|---|---|---|
| Event noise dominates | ICC **0.219** (σ_noise 0.62s vs skill sd 0.33s) | Single-event signals are ~78% noise. Never build a rating on one event; always aggregate with shrinkage. |
| Persistence is a strong baseline | ~65% on teammate H2H | Every predictive claim benchmarks against it. **50% is a straw man.** |
| Teammate Elo beats it | 68.3% / 70.3%, McNemar p=0.0006/0.021 | Keep as the pace core, but scope it to teammate claims only. |
| Ratings do not transfer across pairings | 52.2% on first meetings | Cross-team ranking is **interpretive**, not validated. |
| No stable circuit-identity effect | split-half r = **−0.027** | "This car suits Monza" is not a thing across car generations. |
| No car × track-type effect | out-of-half r = **−0.005**, p=0.87 | Do not weight by track for the *car*. |
| Racecraft is pace-driven | AUC 0.582, falling to 0.528 on long battles | Current defense/attack metrics measure opportunity, not skill. Needs redesign, §4. |
| Telemetry ≠ prediction | properly-ordered 57.3% vs 65.1% | Telemetry is descriptive. Never score a predictor measured after its outcome. |
| Consistency is a real trait but not quality | teammate r 0.27, split-half **0.85**; corr with pace **−0.06** | The *method* (self-referential traits) works. The *trait* measures style. Find traits that track quality. |

**Methodological rules, now mandatory:**
1. Establish that a signal **exists** (reliability + discriminant validity) before building any rating on it.
2. Cluster inference by **driver**; nominal n is fiction when a predictor is constant within a pairing.
3. Verify the predictor **precedes** the outcome.
4. Check base rates before believing any accuracy figure.
5. Face-validity check every output. Two real bugs were caught this way.

---

## 2. The measurement framework (Phase 1 — build this first)

Every candidate trait passes the same gate before it is allowed into the index.
This is infrastructure, and it is what makes the rest defensible.

`src/validation/trait_gate.py` — for any per-driver-per-event quantity:

- **Discriminant validity** — teammate correlation at the same event. High
  correlation ⇒ it is the car or the circuit. *Threshold: r < 0.35.*
- **Reliability** — split-half (odd vs even events), Spearman-Brown corrected.
  *Threshold: r > 0.50.* This is the trait test, and it does not require a
  comparison.
- **Convergent validity** — does it relate to anything independent (pace,
  results, a different session)? Reported, never used to build the score.
- **Coverage** — how many drivers get a number, and with how many events.
- **Uncertainty** — per-driver bootstrap over that driver's own events.

Output: a one-page scorecard per candidate. **A trait that fails the gate is
documented as a negative and not shipped.** This is the single highest-value
component in the plan; it turns "we tried stuff" into a method.

---

## 3. Pace (Phase 2) — the validated core, correctly scoped

Keep what works, stop overselling it.

- Retain the car-exact teammate Elo with margin weighting, bootstrap CIs and the
  separability statement.
- **Scope it honestly**: it is a *teammate* predictor. Cross-team positions are
  labelled interpretive.
- **New work — absolute pace anchoring.** The reason ratings do not transfer is
  that the car is unidentified. One genuinely promising anchor: drivers who
  change teams mid-career give overlapping observations of two cars. Fit a
  joint driver+car model *restricted to the move graph's largest connected
  component*, and report **which drivers are actually connected** and how far
  apart they are in the graph. Drivers separated by many hops get wide
  intervals — honestly reflecting that the comparison is weakly identified.
- Deliverable: pace rating + an explicit **identifiability map** showing which
  cross-driver comparisons the data can and cannot support.

---

## 4. Racecraft, done properly (Phase 3) — defense and attack

The previous attempts failed for a diagnosable reason: they counted
*opportunity*, not *skill*. A driver under constant attack accumulates defensive
"credit" for being slow. The fix is **expected-versus-actual conditioning**.

**Defense.** Build the engagement table from `position_detail` (already
extracted): a chaser within ~1.0s for N consecutive laps.
- Model P(position conceded) from *situation only* — pace delta between the
  cars, laps of exposure, DRS availability, tyre-age delta, circuit overtaking
  difficulty. **No driver identity.**
- The defensive skill of a driver is their **actual holds minus expected holds**,
  aggregated with shrinkage.
- This is the standard "expected goals" construction, and it removes the
  opportunity bias by design.

**Attack.** Symmetric: model P(pass completed) from the situation, then score
overtakes-above-expectation. Overtaking a car that is 1.5s/lap slower earns
nearly nothing; passing an equal car in a hard-to-pass circuit earns a lot.

**Gate:** both must clear §2, and must beat the *situation-only* model
out-of-sample under driver-clustered inference. Prior evidence says this is
unlikely to be large — treat a null as a probable outcome and report it.

---

## 5. Track and conditions (Phase 4)

The car×track question is settled (no effect). The **driver**×track question is
not — and it is the more interesting one anyway.

- Use the empirical archetypes already built (`scripts/112`): street / high-speed
  / technical / power, derived from data rather than asserted.
- Test **driver × archetype**: does a driver's teammate advantage differ by
  archetype *beyond noise*? Use the §2 gate — split-half within archetype is the
  right reliability test, and the previous null test was uninformative because
  the two predictors almost never disagreed. Report the **discordant-pair count**
  and use McNemar.
- **Wet.** Already measured: only 1 of 31 drivers reaches significance, because
  there are ~20 wet races in nine seasons. Ship the wet swing as a *descriptive*
  column with intervals; do not build a wet rating. Revisit only if the sample
  grows.
- Deliverable: a per-driver **conditions profile** with honest intervals, and an
  explicit statement of which differences are distinguishable from noise (most
  will not be).

---

## 6. Intrinsic traits (Phase 5) — the route to an absolute scale

The most promising new direction, because it needs **no opponent at all**.

Established: braking and throttle-modulation consistency are stable
(split-half 0.85 / 0.68) and driver-specific (teammate r 0.27 / 0.29). But they
correlate only −0.06 with pace — they measure *style*, not *quality*. So:

- **Ship consistency as its own axis**, honestly labelled as a style dimension,
  not as skill. It is the first genuinely absolute per-driver measurement here.
- **Hunt for intrinsic traits that do track quality.** Candidates, each through
  the §2 gate:
  - **Error rate** — offs, lock-ups, spins per 100 laps, from lap invalidation,
    track-status and speed-trace anomalies. Errors are unambiguously bad, unlike
    variance.
  - **Session ramp** — how quickly a driver reaches their own best lap. A driver
    at pace on lap 3 has an adaptation skill a driver needing 15 laps lacks.
  - **Quali→race conversion** — own long-run pace relative to own single-lap.
  - **Tyre deg vs own early-stint baseline** — self-normalised, so no car term.
  - **Recovery** — pace after an incident or a mistake, relative to own baseline.
- Deliverable: an **intrinsic profile** per driver, on one scale, covering every
  driver who ever ran — including rookies, substitutes and backmarkers, which
  the teammate approach structurally cannot rate well.

---

## 7. What is deliberately NOT in this plan

- More Elo variants. The pace core is done; further tuning is overfitting.
- Car × track weighting. Tested twice, no effect.
- Rain weighting of the rating. The weight tuned itself to zero.
- A telemetry-based *predictor*. It fails the properly-ordered test.
- Beating a real betting market. Not possible without historical odds; the
  current simulator measures edge over a proxy and must keep saying so.

---

## 8. THE FINAL DELIVERABLE

Three artefacts, in priority order.

### 8.1 `F1 Driver Skill Index` — the product

A single table, one row per driver, published in `RATINGS_FINAL.md` and
`data/processed/driver_skill_index.csv`:

| Column | Type | Scale |
|---|---|---|
| Pace (teammate Elo) | **Validated predictor** | relative, teammate-scoped |
| Pace identifiability | metadata | graph distance / interval width |
| Consistency | **Validated trait** | absolute, no opponent |
| Error rate | trait (pending gate) | absolute, per 100 laps |
| Adaptation (session ramp) | trait (pending gate) | absolute |
| Racecraft: defense above expected | pending gate | absolute |
| Racecraft: attack above expected | pending gate | absolute |
| Tyre management | pending gate | absolute, self-normalised |
| Wet swing | descriptive | relative to own dry |
| Peak weekend | descriptive | performance rating |

Rules, non-negotiable: **every cell carries an interval**; every column is
labelled *validated predictor* / *validated trait* / *descriptive*; adjacent
ranks state separability; no column enters without passing §2.

### 8.2 `REPORT.md` — the methods paper

Already drafted. Final version states: the validated result, the ceiling
analysis (ICC 0.219), every negative, and the seven errors found and corrected.
The errors section is the most valuable part and stays.

### 8.3 Reproducibility

`bash scripts/run_all.sh` rebuilds everything from the FastF1 cache; the trait
gate runs as a test so a regression in any rating fails loudly.

---

## 9. Sequence and honest expectations

| Phase | Work | Prior odds it ships |
|---|---|---|
| 1 | Trait gate infrastructure | certain — it is measurement, not a hypothesis |
| 2 | Pace scoping + identifiability map | high |
| 5a | Consistency axis (already measured) | high |
| 5b | Error rate, session ramp, conversion | medium — genuinely new signals |
| 3 | Racecraft above expectation | low-medium — prior attempts failed |
| 4 | Driver × archetype, wet profile | low — probably descriptive only |

Expect roughly half of the new axes to fail the gate. **That is the plan
working, not the plan failing** — the gate exists so failures are cheap and
documented rather than shipped and later withdrawn.

The defining commitment: *nothing enters the index that has not passed a
reliability and discriminant-validity test, and every published number carries
an interval.*
