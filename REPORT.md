# F1-Quant-Signal — Project Report

_A probabilistic forecasting and driver-rating system for Formula 1, built on
2018–2026 FastF1 data (180 race weekends). This report states what the project
establishes, what it does not, and — most usefully — what went wrong along the
way and how it was caught._

---

## 1. What the system is

Two problems, attacked separately.

**Forecasting.** Walk-forward probabilistic models for the teammate
head-to-head (who out-qualifies / out-races their own teammate) and for the
full finishing order, with calibrated probabilities and conformal prediction
intervals.

**Rating.** Separating *driver* from *car* — the central identification problem
in motorsport, since a result is always the two combined. Teammates share a
car, which makes their comparison car-exact; drivers who change teams tie the
scale together across machinery.

Everything is walk-forward: a rating is snapshotted **before** an event and
updated after, so no prediction sees its own outcome.

---

## 2. The headline result

**The car-exact teammate Elo beats a free baseline, out-of-sample.**

The baseline that matters is not a coin flip — it is *persistence*: the sign of
a driver's rolling teammate qualifying gap, which costs nothing to compute.
Measured on identical rows:

| | all seasons (n=1645) | held-out 2024–26 (n=518) |
|---|---|---|
| persistence (free) | 64.9% | 65.8% |
| pair-only causal oracle | 66.9% | 68.3% |
| **teammate Elo** | **68.3%** | **70.3%** |

Elo − persistence = **+3.4pp / +4.4pp**.

| Test | all seasons | held-out |
|---|---|---|
| McNemar (paired, discordant pairs; two-sided exact) | **p = 0.0006** | **p = 0.021** |
| Team-season cluster test (ONE-sided exact, as published) | **39/59, p = 0.009** | **14/19, p = 0.032** |
| Team-season cluster test (TWO-sided exact) | 39/59, p = 0.018 | 14/19, p = 0.064 — does NOT clear 95% |
| Driver-level (dyadic) bootstrap, 100k resamples | P = 0.959; 95% CI [-0.48, +6.71]pp — contains 0 | P = 0.953; 95% CI [-0.61, +10.03]pp — contains 0 |

**How strong is this, honestly?** The effect is positive and in the same
direction in every test and both samples. But whether it is *significant*
depends on the convention used. McNemar clears comfortably. The team-season
cluster test clears one-sided in both samples, but **two-sided only in the
all-seasons sample** — held-out is p = 0.064. And the most conservative test,
a dyadic bootstrap resampling *drivers*, of which there are only ~40, has a
**95% interval containing zero in both samples**.

The published 0.009 / 0.032 cluster p-values are **one-sided**. That is
defensible for a directional hypothesis, but it was previously left implicit,
and no justification for pairing one-sided clustering with two-sided McNemar
appears anywhere in this repo. Read the headline as a **real but marginal**
effect, not a settled one.

_Verified 2026-09-11 by `scripts/123_headline_reproduction.py`, which
reproduces every number above and prints every test, including the ones that
fail._

**Why it wins — and an important limit.** It beats a *pair-only causal oracle*
(perfect knowledge of a pairing's own past) by ~1.7pp. An earlier draft of this
report attributed that to Elo pooling information **across** pairings (A>B and
B>C informing A vs C). **That explanation is not supported by the data.** A
direct transfer test splits accuracy by how often a pairing has met:

| pairing history | n | accuracy | p |
|---|---|---|---|
| first-ever meeting | 65 | 58.5% | 0.11 |
| 2nd–3rd meeting | 115 | 53.9% | 0.23 |
| 4th–10th meeting | 363 | **70.5%** | 1.6e-15 |
| 11th+ meeting | 1133 | **69.5%** | 2.4e-40 |

And decisively: for a pairing's **first-ever** meeting where *both* drivers
already carry ≥20 comparisons earned against other teammates — the case where
cross-network transfer is the only available information — accuracy is
**52.2% (n=23, p=0.50)**, i.e. chance.

So the predictive power comes from **within-pairing history**, not from the
driver network. The +1.7pp edge over the pair-only oracle is more plausibly due
to Elo's use of the *margin* (how large each gap was) and its recency weighting
within a pairing, rather than transitivity.

**Consequence — the scope of the published ranking.** The validated claim is
about predicting a *teammate* head-to-head. Cross-team rating differences
("Verstappen is 183 Elo above Alonso", who were never teammates) are an
extrapolation through the comparison graph that this project does **not**
validate. Treat the global ordering as interpretive; treat teammate
comparisons as the validated quantity. (The transfer test is underpowered at
n=23 — this is a failure to demonstrate transfer, not proof of its absence.)

The final ratings are in [RATINGS_FINAL.md](RATINGS_FINAL.md). Verstappen leads
at 1866 [1808, 1915]; **only 1 of 11 adjacent pairs is separable at 95%**, so
the order below the leader is a band, not a ranking.

### 2.1 The transfer test cannot be fixed with this dataset (2026-09-11)

The n=23 test above is not merely underpowered — **a properly powered
version is structurally unreachable from 2018-2026 data.** A pre-declared
promotion bar for a global cross-team rating required >=64 *prospective
identifiable* cross-team first meetings. The data contains:

- **65** first observed pairing rows in total;
- of which only **20** have a connected prefix graph at prediction time.

The other 45 are **non-estimable**: when the prediction is made, no path
exists between the two drivers in the comparison graph. Relaxing the
minimum-prior-comparisons threshold from 20 to 0 moves the identifiable
count only from 14 to 20. Counting all 65 would silently convert 45
non-estimable contrasts into evidence.

> Note this **qualifies the "fully connected graph" claim** made elsewhere.
> The graph is connected in its FINAL state. Prospectively, at the moment a
> prediction is made, it frequently is not. A separate audit independently
> found 9 of the 23 first-meeting pairs disconnected at prediction time.

**Conclusion: collect future data rather than weaken identifiability.** The
global ordering stays interpretive. This is a structural limit, not a
modelling gap, and no estimator choice removes it.

### 2.2 Additivity is rejected (2026-09-11)

A cycle-closure test on the mobility graph
(`scripts/129_cycle_closure_test.py`) rejects the additive,
season-invariant model on its own degrees of freedom:

| statistic | value | df | bootstrap p |
|---|---|---|---|
| T68 (multigraph) | 118.7 | 68 | **0.0001** |
| T22 (additivity component) | 53.7 | 22 | **0.0002** |

Estimated interaction scale **tau = 0.099 s** (95% CI 0 to 0.14 s), against
a skill-gap SD of 0.328 s; cross-team SE inflation **x1.20**. A
between-ladder Wald test gives **p = 0.93**, so the Red Bull junior ladder
is *not* driving the rejection — it is not an endogenous-mobility artifact.

**Labelled exploratory, not confirmatory**, because noise diagnostics
informed the weighting before registration. A confirmatory version needs
fresh (2027) data. Provenance was audited: the design was fixed before any
real statistic existed, and the two post-hoc changes *lowered* the statistic
(131.2 -> 118.7). The brief-specified homoskedastic weighting, which has no
free choices, gives T22 = 50.3. Every real-data construction rejects.

**Consequence.** Driver x car interaction is real at ~0.1 s. Any purely
additive estimator — including the Laplacian `theta_hat = L^+ B'g` that
earlier drafts proposed as the successor to Elo — assumes what this test
rejects.

### 2.3 Two challengers were built and both lost (2026-09-11)

Held-out 2024-26, identical rows (n=518):

| model | accuracy | log-loss | vs Elo |
|---|---|---|---|
| **teammate Elo (shipped)** | **70.27%** | **.576758** | — |
| additive Laplacian (`scripts/127`) | 67.76% | .591405 | -2.51pp, McNemar .187 |
| driver-season challenger (`scripts/128`) | 68.53% | .586843 | -1.74pp, McNemar .362 |
| persistence (free) | 65.83% | — | — |

The Laplacian beats free persistence but **loses to the shipped Elo**, is
not significant either way, and inherits the additivity assumption rejected
above. **Neither challenger is promoted.** The teammate Elo remains the best
available estimator.

---

## 3. How much is knowable at all

Before concluding that a model is weak, it is worth asking what the ceiling is.
Decomposing the teammate qualifying gap into a stable component and event noise
(`scripts/121`, n=1652 over 97 pair-seasons):

- event noise **σ = 0.620 s**
- stable skill gap **sd = 0.328 s**
- **ICC = 0.219** — only ~22% of a single weekend's gap is stable skill
- perfect-oracle ceiling **67.1%**; split-half reliability r = 0.63

So roughly three quarters of what happens on a given Saturday is not a stable
property of the drivers. That single number explains most of this project's
negative results: elaborate features chase event-specific signal that is mostly
irreducible. **Caveat on scope:** this ceiling applies to *pair-only*
predictors. The Elo exceeds it precisely because it is not one.

---

## 4. Validated elsewhere in the project

| Result | Evidence |
|---|---|
| SOTA pairwise models | quali log-loss 0.591 [0.572, 0.613]; race 0.644 [0.628, 0.660] (bootstrap CI) |
| Significance vs baselines | Diebold–Mariano with Benjamini–Hochberg FDR |
| Calibration | ECE ≈ 0.012–0.024 pairwise; winner probability 0.0094; podium 0.0312 → 0.0023 after isotonic |
| Conformal intervals | 80/90% targets met on held-out 2025 (0.808 / 0.887) |
| Driver-vs-car decomposition | Skill transfers across team changes; movers predicted as accurately as non-movers |
| Adaptive car Elo | Correctly ranks Red Bull 2022–24 and McLaren 2025–26, fixing the static model |
| Variance split | **RETIRED 2026-09-11 — the single number was never meaningful.** The driver share is strongly era-dependent: 4% (2018) to 60% (2023), with car variance varying ~20x across seasons, so a pooled figure is a row-weighted average dominated by the most car-dominated seasons. KSS leave-out also **reverses** the assumed bias direction — the driver share is *overstated* by ~2pp, not understated. See `scripts/124_kss_leave_out_decomposition.py`. |

---

## 5. What does **not** work

Reported because they were tested properly, not because they were expected to
fail.

| Attempt | Result |
|---|---|
| **Telemetry skill** | Apparent 64–72% was an artefact — telemetry came from the *race* session but was scored against *qualifying*, the day before. The properly-ordered test (practice telemetry, which precedes qualifying) gives **57.3% vs persistence 65.1%**. |
| **GPU neural Plackett-Luce** | Full finishing-order likelihood with driver×wet and driver×track interactions: **61.9% vs 63.8%** persistence. |
| **Track / circuit weighting** | No stable effect. Circuit identity split-half **r = −0.027**; car×track-type out-of-half **r = −0.005 (p = 0.87)**. Cars are rebuilt annually, so no signature survives. |
| **Rain weighting** | The weight λ **tuned itself to 0.0** on training data. |
| **Wet-weather skill** | Only **1 of 31** drivers (Albon, −0.36s [−0.64, −0.08]) reaches significance; ~20 wet races in nine seasons is too few. |
| **Defense / attack racecraft** | AUC 0.582, and discrimination *falls* to 0.528 on sustained battles while being highest (0.647) on one-lap encounters — the signature of pace, not racecraft. |
| **Tyre management** | 48.1% — no signal. |
| **Track-conditioned skill** | Identical accuracy to overall skill out-of-sample. |

---

## 6. Errors found, and how

The most transferable part of this project. Each of these was caught *after*
being believed, and each would have survived casual review.

**Temporal-ordering violation.** The loudest claim in the project — telemetry
predicting qualifying — used a predictor recorded *after* the outcome. Caught
by an independent audit; confirmed by reading `load_session(season, rnd, "R")`
against a `quali_delta_sec` target. Fixed by extracting practice-session
telemetry, which then failed honestly.

**Clustered-inference inflation.** p-values were computed as if teammate pairs
were independent. They are not: the predictor is near-constant within a pairing
(23 of 24 pair-seasons never change their pick all year), so a nominal n=275
described **~26 independent decisions**. Corrected p-values moved by up to
eight orders of magnitude, and one "validated" axis did not survive.

**Base-rate artefact.** A duel model reported **91.1% accuracy, p = 10⁻²⁵¹** —
but 93.5% of duels end in a hold, so "always predict held" scores 91%. The
model was *worse than the majority-class baseline* (p = 1.000 against the
correct null). Real discrimination was AUC 0.553.

**Circular validation.** The speed Elo agreed with an "independent" method at
r = 0.87 — because both consumed the same full-sample car ratings. Removing the
leak dropped it to r = 0.43; the honest configuration (teammate-only, which
needs no car adjustment) gives r = 0.67. *Removing that leak is what made the
headline result in §2 possible.*

**Leakage into walk-forward code.** `car_perf_ratings.csv`, fit on all seasons
including holdouts, was consumed inside supposedly leakage-safe Elo updates.
Replaced with an expanding prior-events-only estimate.

**Straw-man nulls.** Everything was initially benchmarked against 50%. Against
the free persistence baseline (~65%), most results evaporated.

**Sign error caught by face validity.** The per-race performance rating
initially ranked Sargeant the best driver ever and Verstappen worst at Hungary
2021. `quali_delta_sec` is stored per-driver and was being negated twice. The
implausible output is what prompted the check.

---

## 7. Limitations

- The strongest claim rests on ~40 drivers and 92 team-season clusters; the
  most conservative test just misses 95%.
- **The ranking is a teammate-comparison ranking.** All evidence is same-car
  comparisons, and a direct test found no demonstrable transfer to first-time
  pairings (52.2%, n=23). Cross-team positions on the list are not validated —
  see §2. Establishing them would need a design that identifies the car
  independently, not more Elo.
- Published orderings are mostly not separable — see the separability line in
  `RATINGS_FINAL.md`.
- Car ratings remain partly non-identified for teams with stable lineups.
- The betting simulator measures edge over a *classical-Elo proxy market*, not
  over real bookmaker odds. It is not evidence of beating a real market.
- 2026 is a regulation-reset season and behaves differently; per-season splits
  are reported rather than pooled.

---

## 8. Reproduce

```bash
bash scripts/run_full_pipeline.sh    # forecasting models + calibration + conformal
bash scripts/run_axis_elo.sh         # multi-axis ratings + validation
python scripts/117_final_ratings.py  # the final rating table
python scripts/121_predictability_ceiling.py   # the ceiling analysis
python scripts/120_neural_pl_rating.py         # GPU Plackett-Luce model
```

GPU scripts require `KMP_DUPLICATE_LIB_OK=TRUE`, and `torch` must be imported
before `pandas` (both handled in the runners).

**Exploratory extractions not used in the final results.** `scripts/111`
(per-lap position/proximity detail) and `scripts/112` (empirical track
archetypes) run and produce data, but nothing in the conclusions above consumes
them: the defence analysis used the duel table from `scripts/91`, and the
track-effect tests used `TRACK_FEATURES` directly. They are retained because
both hypotheses they were built for — a proximity-based defence rating and
track-conditioned skill — were tested and came back negative (§5), so the
follow-on scripts were deliberately not written rather than left unfinished.

Detail: [RATINGS_FINAL.md](RATINGS_FINAL.md) ·
[RESULTS.md](RESULTS.md) · [DRIVER_AXES.md](DRIVER_AXES.md) ·
[RATINGS.md](RATINGS.md) · [CHANGELOG.md](CHANGELOG.md)
