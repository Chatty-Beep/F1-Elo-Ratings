# Changelog

All notable changes to F1-Quant-Signal.

## [Unreleased]

### 2026-09-11 — independent audit day: three published claims corrected, additivity rejected, cross-team rating shown unreachable

A seven-part independent review. Every headline number was
independently reproduced, and several supporting arguments were found wrong.

**Published claims corrected.**

- **Significance was overstated by an undisclosed convention.** `REPORT.md` and
  `RATINGS_FINAL.md` reported cluster p-values of 0.009 / 0.032 without stating
  they were ONE-SIDED, and claimed "three of four tests are significant in both
  samples" — true only under that convention. Two-sided they are 0.018 and
  **0.064**, so the held-out cluster test does **not** clear 95%. The
  driver-dyadic bootstrap 95% intervals ([-0.48,+6.71] and [-0.61,+10.03]pp)
  **both contain zero**. The effect is now stated as **real but marginal**.
- **The 74-80% car / 20-26% driver variance split is RETIRED.** A KSS leave-out
  decomposition (`scripts/124_kss_leave_out_decomposition.py`) found the bias
  direction REVERSED — the driver share is *overstated* by ~2pp, not understated
  — and, more importantly, that the split is strongly **era-dependent**: 4%
  (2018) to 60% (2023), with car variance varying ~20x by season. The pooled
  figure was a row-weighted average dominated by the most car-dominated seasons.
  Quote per-era shares on the identified within-season basis; never one number.
- **`scripts/75` identification repair.** Car FE and event FE are collinear
  within season (8 hidden rank deficiencies); the ridge silently pushed ~83% of
  each season's field-compression level into the CAR effects. Fixed by
  within-season centring — exact, because the unidentified direction lies in the
  design's null space. Driver point estimates unchanged to <1e-16, within-season
  ranks unchanged. Follow-through in 77 and 82; 82's car SDs were also projected
  onto the contrast basis (mobility Spearman -0.352 -> -0.489, descriptive).

**New results.**

- **Additivity is REJECTED** (`scripts/129_cycle_closure_test.py`): T68 = 118.7
  on 68 df, p = 0.0001; additivity component T22 = 53.7 on 22 df, p = 0.0002.
  Interaction scale tau = 0.099 s. Between-ladder Wald p = 0.93, so not a Red
  Bull ladder artifact. Labelled **exploratory**, not confirmatory.
- **A validated global cross-team rating is structurally unreachable** with
  2018-26 data: only **20 of 65** first pairings are identifiable at prediction
  time, against a pre-declared bar of 64. No threshold relaxation reaches it.
- **The project's "central open question" was mis-specified.** The 63.2%
  predicted vs 52.2% measured gap is ~half artifact — the 63.2% presupposed an
  estimator that existed nowhere in the code, evaluated at a static full-sample
  SE, while the measurement was prospective on an expanding graph. Design-matched
  prediction is 57.4%, so the real figure is a **5.2pp shortfall on 23 draws**,
  9 of which are non-estimable.
- **Both rating challengers lost to the shipped Elo** (held-out n=518): additive
  Laplacian 67.76% and driver-season challenger 68.53%, vs Elo 70.27%.
- **Cross-team model comparison closed as car-confounded.** Orthogonal/PL score
  18/23 on cross-team rows vs Elo's 12/23, but a pre-event former-car proxy
  scores 18/23 too and PL differences correlate rho=0.932 with the car gap. Not
  driver-skill transfer. No hybrid to be built from it.
- **The 67.1% ceiling audit**: the conclusion ("task is saturated" does not
  follow) survives, but two supporting arguments were wrong — the bias magnitude
  is assumption-dependent (not a single +1.33pp), and the "LOO exceeds the
  Gaussian ceiling, therefore impossible" inference is **refuted** (LOO uses
  future events and overlapping training sets).

**Fixes and infrastructure.**

- **Data bug**: 2019 Japanese GP ALB/VER set identical qualifying times
  (1:27.851); the source labelled *both* directions y=0.
  `src/features/compute_quali_delta.py` now emits NaN for exact ties and missing
  gaps. Pipeline rebuilt; blast radius was one row; **headline delta zero**.
- **`--model regime` is now served** in `scripts/46_forecast.py` — named,
  non-default, availability-gated, never silently falling back, with the served
  model and source printed. Previously the validated regime-aware shrinkage was
  computed every pipeline run and discarded before reaching anything queryable.
- **`scripts/123_headline_reproduction.py`**: the headline was previously not
  regenerable by any saved script. It now is, and prints every test including
  the ones that fail.
- `scripts/121` was found orphaned from every pipeline; `run_full_pipeline.sh`
  tops out at script 74.
- Test suite 252 -> **279 passed, 7 skipped**.

### 2026-07-30 — the car-exact teammate Elo BEATS the free baseline (positive result)

- Correcting an earlier claim in this log that no approach beats the
  "persistence" baseline. That was true of telemetry, the neural Plackett-Luce
  model and the racecraft axes — but NOT of the teammate-only speed Elo, which
  only became testable once the field channel was disabled (its cross-car
  adjustment was either leaked or too noisy; the teammate channel is car-exact
  and needs none).
- Measured on identical rows, predicting the teammate qualifying H2H:

  | | all seasons (n=1645) | held-out 2024-26 (n=518) |
  |---|---|---|
  | persistence (free) | 64.9% | 65.8% |
  | pair-only causal oracle | 66.9% | 68.3% |
  | **teammate Elo** | **68.3%** | **70.3%** |

  Elo − persistence = **+3.4pp / +4.4pp**. McNemar on discordant pairs
  **p=0.0006 / p=0.021**; team-season cluster test **39/59 p=0.009 /
  14/19 p=0.032**. The most conservative driver-level (dyadic) bootstrap just
  misses at P=0.959/0.953. Three of four tests significant in both samples.
- **Why it wins:** it beats even the pair-only causal oracle by ~+1.7pp,
  because Elo pools information ACROSS pairings (A>B and B>C inform A vs C) —
  which a pair-history predictor structurally cannot do. This also scopes the
  ceiling analysis in `scripts/121`: its 66.8% is the ceiling for *pair-only*
  predictors, not for all predictors.
- New `scripts/110_extract_weather.py` output verified: real per-event
  `rainfall_fraction` for all 180 races replaces the hardcoded 10-event stub
  (2022 Japan 0.98, 2019 Germany 0.97, 2021 Belgium 0.84 — all genuinely wet).
- New `scripts/114_rain_weighted_elo.py`: (a) wet/dry swing per driver — only
  **1 of 31** drivers (Albon, −0.36s [−0.64, −0.08]) has a significant wet
  advantage, so individual wet skill is essentially unmeasurable at ~20 wet
  races in 9 seasons; (b) rain-weighting the Elo **does not help** — the
  weight λ tuned itself to 0.0 on training data. Documented negative, not shipped.
- New `scripts/113_performance_elo.py`: per-race performance rating (the Elo a
  driver performed AT that weekend), inverting the Elo expectation with a
  continuous margin score so it is finite for a single comparison. Verstappen
  tops the career mean; a sign bug (quali_delta_sec is stored per-driver and
  was being negated twice) was caught by face validity and fixed.

### 2026-07-30 — GPU Plackett-Luce rating model (4th approach to lose to persistence)

- CUDA enabled: torch 2.11.0+cu128 on an RTX 5070 (sm_120, 12.8 GB, ~18 TFLOP/s).
  Two Windows gotchas fixed and documented: `KMP_DUPLICATE_LIB_OK=TRUE` is
  required (conda MKL's libiomp5md vs torch's libomp), and **torch must be
  imported BEFORE pandas/numpy** or torch's shm.dll fails to resolve
  (WinError 127). Both are now set in all three runner scripts.
- New `scripts/120_neural_pl_rating.py`: a Plackett-Luce likelihood over the
  FULL finishing order (not just teammate pairs), with additive driver + car
  (team-season) effects plus driver×wet and driver×track-demand interactions.
  The GPU is used where it actually helps — **256 event-block bootstrap
  replicates fitted simultaneously as one batched tensor (9.3 s)** — so every
  rating carries a real interval rather than a point estimate.
- Ratings are credible (VER 2.413 [2.10, 3.18] clear first, then NOR/HAD/PIA/LEC)
  and the variance decomposition (**driver 26% / car 74%**) independently
  corroborates the static decomposition's ~20/80. But **0 of 11 adjacent pairs
  are separable at 95%** — the ordering below first place is not statistically
  distinguishable.
- **Honest negative on prediction:** walk-forward over 5 held-out seasons
  (n=904 teammate pairs), the model scores **61.9% vs the free persistence
  baseline's 63.8%** (Δ −1.9pp, dyadic 95% CI [−17.0, +8.6], P(better)=0.377).
  It does not beat persistence. This is the **fourth** independent approach to
  fail that bar (telemetry, speed-Elo, the multi-axis system, and now a full
  likelihood model with interactions) — the consistency is itself the result.

### 2026-06-26 — MAJOR CORRECTION: the telemetry "prediction" was not a prediction

- An independent statistical audit caught a **temporal-ordering violation** that
  invalidates the framing of the project's loudest recent claim. `scripts/102`
  extracts telemetry from the **race** session (`load_session(s, r, "R")`), and
  `scripts/104` scores it against **`quali_delta_sec`** — qualifying, which
  happens the day *before* the race. The predictor is recorded after the
  outcome, so every telemetry→quali number is a **same-weekend association**,
  never a forecast. The word "predicts" has been removed from DRIVER_AXES.md §1.
- Against honest baselines the claim shrinks further (rolling-origin, same rows):
  persistence (rolling quali gap, pre-event, no telemetry) **64.5%** BEATS
  technique-only **61.7%**; all-telemetry **67.5%** ≈ same-event race pace
  **67.1%**, i.e. the composite largely recovers race pace from 10Hz traces.
  The 50%-chance null used previously was a straw man.
- **What survives:** telemetry technique adds **+2.4pp over same-event race
  pace** (67.1% → 69.5%). Real, small, and explicitly not a forecast.
- **The genuine predictive test was then run, and it fails.** New
  `scripts/109_extract_practice_telemetry.py` extracts the identical metrics
  from **free practice** (FP1-FP3, 3,746 driver-events over 180 events), which
  precedes qualifying. Rolling-origin CV, 1,629 teammate pairs: practice
  telemetry **57.3%** vs persistence **65.1%** (**−7.8pp**); technique-only
  56.9% (−8.2pp); telemetry+persistence 64.1%, i.e. no increment. Paired
  dyadic bootstrap −7.8pp, 95% CI [−16.9, +0.4], P(better)=0.031.
  **Conclusion: the telemetry axis has no demonstrated forecasting value** —
  the earlier 64-72% was an artifact of measuring the predictor after the
  outcome. It stays as a descriptive instrument only.
- Shared metric definitions moved to `src/features/telemetry_metrics.py` so
  both extractors use one definition (and so joblib worker processes can
  import them — a dynamically-loaded numbered script cannot be).
- Also flagged by the audit and not yet actioned: the "DEFENSE/ATTACK AUC 0.553,
  no discrimination" verdict was produced by filters (`n_tot>=2`,
  `hold_rate!=0.5`) that drop the signal-carrying subgroup — unfiltered the duel
  Elo does discriminate. That conclusion needs revisiting too.

### 2026-06-26 — post-audit statistical rewrite (Speed-Elo demoted)

- An independent five-part statistical audit found the first rigorous pass STILL
  overstated confidence. Two binding problems: (a) the predictor is nearly
  **constant within a teammate pairing** — 23 of 24 pair-seasons never change
  their pick all year — so "n=275" described ~26 independent binary calls; and
  (b) the binding cluster is the **driver**, not the team-season (a driver's
  rateability is shared across every pairing they appear in; dyadic SE is ~2.2×
  the team-season SE).
- `scripts/108` rewritten to report, for every hypothesis: a **dyadic
  (driver-level) bootstrap** (Aronow-Samii-Assenova, weighting each pair by
  cnt[a]·cnt[b]), a **collapsed exact test** (one majority call per pairing,
  immune to within-pairing correlation), a **distribution-free fold sign test**,
  **per-season splits**, and honest **n_eff / design effect** alongside every
  accuracy. Bootstrap p-values are flagged when floored at 1/N_BOOT.
- **Result: telemetry survives every test; Speed-Elo is demoted.** Telemetry
  technique-only 61.7%, dyadic CI [53.2, 70.7], 47/58 pairings correct, 6/6
  folds above chance. **Speed-Elo → quali H2H is NOT significant** (dyadic CI
  [47.5, 83.9] straddles chance; collapsed 11/20, p=0.41; n_eff≈29; carried
  entirely by 2025 at 69.2% with 2026 at 50.7%). DRIVER_AXES.md corrected.

### 2026-06-26 — statistically rigorous re-validation (corrects earlier inflation)

- New `scripts/108_rigorous_validation.py` replaces the single-split /
  binomial-test protocol with: **rolling-origin cross-validation** (six test
  seasons 2021-2026, train on all prior), a **clustered bootstrap** resampling
  whole team-season pairings (pair-level observations are not independent — the
  same pairing recurs ~24×/season), **no selection leakage** (all telemetry
  metrics passed to RidgeCV with alpha chosen on the training fold only, rather
  than a metric list picked after inspecting full-data correlations), and
  **Benjamini-Hochberg** FDR control across the hypothesis family.
- **Corrected headline numbers.** Telemetry all-metrics 72.7%→**67.5%**
  [63.6, 71.2]; technique-only 64.4%→**61.7%** [57.8, 65.4]; p-values move from
  ~1e-14/1e-6 (inflated by the independence assumption) to **p_BH=0.0004**.
  4/5 hypotheses survive FDR. The technique result is stable across all six
  folds (63/63/62/60/64/56%), including both regulation-reset seasons.
- Two honest qualifications now recorded: technique-only is **redundant with**
  speed levels rather than additive (speed-only 67.5% = all-metrics 67.5%), and
  the Speed-Elo interval is wide [53.0, 75.6] on just 21 clusters.

### 2026-06-26 — per-axis significance validation (3 of 5 axes hold up)

- New `scripts/107_per_axis_significance.py`: tests whether each rating
  predicts ITS OWN future outcome on held-out 2025-26 (the appropriate test for
  a rating system, distinct from the incremental-forecasting gate in 105).
  **Validated:** telemetry→quali H2H 69.8% (p=2e-11), telemetry→technique H2H
  66.5% (p=2e-8), speed→quali H2H 64.7% (p=2e-7). **Not validated:** tyre
  Elo→tyre-deg 48.1% (p=0.75, no signal); defense/attack duel Elo AUC 0.553
  (no discrimination).
- Caught and fixed a serious evaluation artifact: the duel test initially
  reported 91.1% accuracy / p=1e-251, but ~93.5% of duels end in a hold, so a
  degenerate "always held" predictor scores 91% and the model was actually
  WORSE than the majority-class baseline (p=1.000 against the correct null).
  The test now reports AUC and compares against the majority baseline.
  Recorded as a caution: the racecraft ratings have strong face validity
  (Verstappen/Norris/Hamilton on top) but weak predictive validity.
- Tested the obvious rescue for the racecraft axis (that one-lap flukes drown
  the signal, which should emerge in sustained battles) and it **failed in the
  informative direction**: AUC by duel length is 0.647 (1 lap) → 0.603 (2-3) →
  0.554 (4-7) → **0.528 (8+ laps)**. Discrimination is best on flukes and
  absent in real battles — consistent with pace/car leakage rather than
  racecraft skill. **The defense/attack axis is now labelled descriptive-only**
  in DRIVER_AXES.md rather than presented as a predictor.

### 2026-06-26 — telemetry-based driver skill + duel-based racecraft Elo

- **First use of actual car telemetry in the project.** New
  `scripts/102_extract_telemetry_skill.py` pulls ~10Hz Speed/Throttle/Brake/
  nGear/DRS traces from the FastF1 cache (14-worker parallel) and computes
  per-driver-per-event technique metrics — apex speeds (speed-trace local
  minima), trail-braking overlap, brake-zone counts, full/partial-throttle
  share, throttle aggression — plus lap-to-lap **consistency** (std) terms.
  3,427 driver-events over 178 races, 22 metrics.
- New `scripts/104_build_telemetry_elo.py`: within-event z-scoring (removes the
  track signature), composite weights learned walk-forward (≤2024), fed to the
  axis-Elo engine. **The composite predicts the teammate qualifying winner at
  72.7% out-of-sample (p=1.3e-14)**, and — the key result — a **technique-only**
  variant with all speed levels removed still scores **64.4% (p=1.1e-6)**, so
  driving *style* carries skill signal independent of raw pace.
- New `scripts/103_build_racecraft_duel_elo.py`: coupled DEFENSE-vs-ATTACK Elo
  over 66,920 per-lap duels, `P(hold)=σ(defense[def] − attack[chaser] + β·car_gap)`
  with β fit from the data. This **fixes the opportunity bias** of the
  volume-based first cut — defense/attack leaders go from backmarker noise
  (Grosjean, Sirotkin, Hartley) to credible (VER/NOR/PIA/RUS/HAM; HAM #1 attack).
  Car contamination drops r=0.61→0.54 (car-adjusted benchmark 0.31 — residual
  correlation partly reflects good drivers being hired into good cars).
  Flagship holds: 2021 Hungary Alonso +10.9 defense-Elo vs Ocon +1.9.
- **Honest gate (`scripts/105`):** adding the full axis set to the production
  pace model is **NOT** significant on either target (finishing H2H
  Δll=+0.0010, P(help)=0.46; quali H2H Δll=−0.0050, P=0.76). Pace already
  encodes finishing order — the same null the prior racecraft/deg/sector
  attempts hit. The axes are validated **measurements** (significant in their
  own right), not a forecasting upgrade. Not tuned to force significance.

### 2026-06-26 — adaptive multi-dimensional driver/car Elo system

- New system (`scripts/94–101`, engine `src/ratings/axis_elo.py`, runner
  `scripts/run_axis_elo.sh`, writeup `DRIVER_AXES.md`): online event-by-event
  Elos rating drivers on separate axes — **speed, defense, attack, tire** —
  and cars **overall + per-sector**, updated on per-event *skill metrics*
  (car-adjusted pace residual, seconds-of-faster-car-deficit held, overtakes,
  tyre-deg slope), never finishing position. Teammate (K=24, car-exact) +
  car-adjusted field (K=4) channels; leakage-safe pre-event snapshots.
- **Validated:** speed-Elo converges to the static decomposition (r=0.87);
  the adaptive **overall car Elo fixes the static Mercedes bias** (correctly
  Red Bull 2023, McLaren 2025). Flagship "reward skill not results" unit test
  passes — 2021 Hungary: Alonso's defense-Elo rises and overtakes Ocon's
  despite Ocon winning the race.
- **Honest gate (`scripts/101`):** walk-forward OOS finishing-H2H lift from
  adding all axes is directional (ll 0.627→0.615, P(help)=0.917) but not
  significant at 95% (n=232), and carried by speed; racecraft axes are
  near-redundant with pace for prediction (the prior racecraft/deg/sector
  null holds). Value is in ratings/diagnostics, not (yet) forecasting; not
  tuned to force significance. Racecraft refinements (per-lap defense
  hold-rate, attack grid-bucket norm, real weather flag + wet axis) designed
  but deferred pending a ship-vs-refine decision. Outputs:
  `{speed,defense,attack,tire,car}_elo.csv`, `driver_axis_profiles.csv`,
  `axis_elo_validation.csv`.

### 2026-06-26 — one-command rating pipeline (`scripts/run_ratings.sh`)

- New `scripts/run_ratings.sh` builds + validates the whole driver-vs-car
  rating system (scripts 75→83) in dependency order, one command, each in
  its own process (avoids in-process module-state issues). Verified to
  reproduce all rating + validation artefacts cleanly from scratch.
  RATINGS.md "Reproduce" now points to it. Minor: simplified script 83's
  per-event groupby.

### 2026-06-26 — rating predictive-value test (interpretive, not a forecast edge)

- New `scripts/83_rating_predictive_value.py`: strict walk-forward test of
  whether the decomposition predicts race finishing order. Mean per-event
  Spearman over 99 held-out events: production grid model 0.578, full-field
  Elo 0.544, decomposition pace (skill+car) 0.525, car-adjusted skill alone
  0.383. Honest conclusions: the decomposition does not beat the production
  model; reconstructed pace ≈ full-field Elo; and removing the car (skill
  alone) costs ~0.14 ρ — confirming the car-adjustment does real work (the
  driver component is correctly a poor *finishing* predictor by itself).
  The rating's value is interpretive, quantified rather than overclaimed.
  Output `rating_predictive_value.csv`.

### 2026-06-26 — Bayesian posterior for the decomposition

- New `scripts/82_bayesian_decomposition.py`: the ridge decomposition is
  the MAP of a Gaussian-prior Bayesian linear model, so the full posterior
  is closed-form (no MCMC/GPU). Posterior mean matches the ridge/bootstrap
  point estimates exactly (r=1.000); centred-contrast credible intervals
  (removing the unidentified global level) cleanly separate the top tier
  (VER [+0.61, +1.33]). Elegantly, the car non-identifiability is now
  *quantified*: car posterior width correlates −0.35 (Spearman) with the
  mobility of a team's drivers — teams whose drivers move around get
  tighter car posteriors (moves identify the car). Outputs
  `bayesian_driver_ratings.csv`, `bayesian_car_ratings.csv`.

### 2026-06-26 — driver-move transfer test (capstone car-adjustment validation)

- New `scripts/81_driver_move_transfer.py`: the most direct test that the
  rating captures transferable *driver* skill. For drivers who change
  teams, skill estimated from their old car (strict walk-forward) predicts
  their new-team teammate H2H with accuracy identical to non-movers
  (0.629 vs 0.628; bootstrap gap 95% CI [−0.06, +0.06]). Skill ordering
  transfers cleanly across a car change. Honest nuance: mover log-loss is
  slightly worse (0.73 vs 0.62) — ordering transfers, confidence is a
  touch noisier in a new environment. Output `driver_move_transfer.csv`.

### 2026-06-26 — overall driver rating + cross-method validation

- New `scripts/79_overall_driver_rating.py`: combines the car-adjusted
  quali skill (75) and race skill (77) into a standardised overall rating
  (VER +2.50 clear #1; Pérez rises to 7th on race pace). Anti-overfit by
  construction — averages two already-validated signals, no new tuning.
- Cross-method validation: the overall car-adjusted rating correlates
  r=0.78 with the project's field-Elo and r=0.77 with PL-Elo (both
  full-field, computed by independent Elo/PL machinery) — three
  methodologies substantially agree. The full-field-minus-skill gap
  cleanly recovers Alonso as the most car-handicapped driver (Δ−1.05) and
  flags recent Mercedes/McLaren drivers as car-flattered (with the
  non-identifiability caveat). Outputs `overall_driver_ratings.csv`,
  `rating_crossmethod.csv`. Documented in RATINGS.md.
- New `scripts/80_rating_robustness.py`: refits the decomposition under 35
  alternative settings. Driver ranking is robust (Spearman vs baseline
  median 0.89, top-8 overlap 7/8) — not an artifact. On the car side the
  honest finding is the opposite of a fix: a median reference lowers the
  Mercedes-top-car count (2.9→1.6 of 3, 2023-25) but only *shuffles* the
  error — neither pole nor median recovers Red Bull's 2023 dominance
  (Verstappen's skill absorbs the car), so the car non-identifiability is
  robust to the reference choice, a structural limit not a tunable knob.
  Output `rating_robustness.csv`.

### 2026-06-25 — Phase 6 first cut: driver-vs-car decomposition

- New `scripts/75_driver_car_decomposition.py`: separates driver skill
  from car performance via a regularised two-way effects model on
  field-relative qualifying pace (`gap = event + driver_global +
  driver_season_dev[shrunk] + car_perf[team,season]`), identified by
  teammates (car cancels) + cross-season driver moves.
- Driver side is strong and validated: credible car-adjusted ranking
  (VER clear #1, then NOR/PIA/ALO/LEC/SAI), per-driver bootstrap 95% CIs
  (joblib across 14/16 threads — Ryzen 9700X), split-half skill stability
  r=0.50 across eras, and a car≈80% / driver≈20% qualifying-pace variance
  split (matches the F1 rule of thumb).
- Car side is directional with an honest caveat: absolute per-team levels
  hit the classic driver-car non-identifiability for stable lineups
  (Mercedes over-credited 2023-26); 2022 Ferrari correctly tops. Next:
  anchor with race-pace / stronger move likelihood. Outputs:
  `driver_skill_ratings.csv`, `car_perf_ratings.csv`. Standalone
  (rating-analysis tool; outputs not consumed by the prediction pipeline).
- `scripts/76_decomp_oos_validation.py`: strict walk-forward OOS test
  (driver skill fit on past seasons predicts held-out teammate H2H).
  Honest negative — pooled OOS log-loss 0.664 vs 0.593 for the production
  pairwise model (the decomposition is interpretive, not a better
  predictor) — but in the 2025/2026 regulation-reset years the stable
  career skill beats the feature-rich model (2026: 0.694 vs 0.728),
  because the reset disrupts form features. Not tuned to the test.
- `scripts/77_racepace_car_anchor.py`: independent race-pace decomposition
  to triangulate the car ratings. Driver skill agrees quali-vs-race
  (r=0.86; PER rates a better racer than qualifier, PIA/ALO the reverse);
  car ratings agree r=0.93 and triangulation correctly elevates McLaren in
  2025 — but 2023-24 still over-credit Mercedes under both signals,
  confirming the car bias is a structural identification limit, not a
  data-source artifact. Outputs `racepace_car_ratings.csv`,
  `car_anchor_crosscheck.csv` (disagreement flags = car-level uncertainty).
- `scripts/78_regime_robust_blend.py`: tests blending the decomposition's
  stable skill with the pairwise model in reset years, weight tuned on the
  2022 boundary and frozen for 2026. The blend robustly beats raw avg
  (2026 ll 0.728→0.720, bootstrap CI [-0.012, -0.005]) — confirming stable
  skill is regime-robust signal — but the leakage-free weight (w*=0.16,
  2022 being a milder reset than 2026) is too conservative to beat the
  existing regime-shrinkage (0.694). Honest negative vs the current fix;
  NOT shipped. A clean don't-overfit case: the test-optimal weight (~1.0)
  is much higher than the honestly-knowable one.

### 2026-06-25 — pipeline-integrity audit + calibration-temperature orphan fix

- Audited every producer→consumer artifact dependency in
  `run_full_pipeline.sh`. Result: after wiring PL-Elo (script 48), the
  only remaining gap was an **orphan** — `outright_calibration_params.csv`
  (the calibrated softmax temperature T*) was *read* by scripts 55 and 69
  but *written by no script*. It had frozen at the 2026-05-02 fit (T*
  1.6996, 152 events).
- Fix: `scripts/68_outright_calibration.py` now persists
  `outright_calibration_params.csv` (parameter/value schema, incl.
  `optimal_T` + ECE) every run, so live scripts use the current T*.
  Regenerated on the full 2018-2026 R7 data: T* 1.6996 → 1.6968
  (156 events, winner ECE 0.0095). Small numeric move, but the
  temperature no longer silently drifts stale as 2026 races accrue.
- Audit confirmed all other producers are correctly wired; the FastF1
  extractors (01/23/38/44/49/51/52, download_data.py) are intentionally
  left out of the model pipeline (they belong to the separate
  data-ingestion phase, run when new events are added).

### 2026-06-25 — regime-aware quali shrinkage (recovers the 2026 quali edge)

- New `scripts/74_regime_aware_quali.py` (RESULTS §4.5.2): post-hoc
  shrinkage toward 0.5 for quali predictions early in a new technical-
  regulation era (`p_adj = 0.5 + (p−0.5)·s(era_tenure)`). Parameters
  tuned on the 2022 ground-effect reset (in-sample) and applied frozen
  to 2026 — a leakage-free cross-regime transfer.
- Recovers 2026 quali OOS log-loss 0.728 → 0.694 (event-block bootstrap
  95% CI [−0.051, −0.016]; pulls it from worse-than-random to ≈random),
  ECE 0.149 → 0.095, with 2025 and in-sample untouched (the era-tenure
  gate is essential — a regime-blind constant shrink selects "no shrink"
  because the historical grid is well-calibrated). Calibration fix, not
  discrimination recovery (accuracy unchanged). Diagnostic confirms the
  effect is quali-only; race shows no consistent regime boundary.
- Graduated to a first-class model variant: script 74 is wired into
  `run_full_pipeline.sh` (after `42_simple_average.py`), emits
  `regime_quali_best_preds.csv` (full both-direction schema, passes the
  pairwise-symmetry test — now 252 files), and is tracked by the OOS
  evaluator (`53`) as `quali_regime`. Combined 2025+2026 OOS quali
  log-loss 0.5916 → 0.5834, with 2025 identical (no collateral damage).
- Still applied only at evaluation; not yet threaded into the live H2H
  calibrator / market scanners (documented follow-up — it would improve
  the calibration of live 2026 quali H2H betting probabilities).

### 2026-06-25 — mid-2026-season OOS expansion + first significant degradation

- Ingested 2026 rounds R4-R7 (Miami, Canada, Monaco, Barcelona); the
  2026 out-of-sample holdout grows 3 → 7 events. `download_data.py` and
  feature extractors 38/44/49/51 extended to `range(1, 8)`.
- New `scripts/73_oos_2026_decomposition.py` (RESULTS §4.5.1): per-event,
  R1-3-vs-R4-7, calibration, confidence-stratified, and new-vs-returning
  breakdown of the 2026 OOS result.
- **First statistically significant OOS degradation**: 2026 quali
  generalisation drop is real (permutation p=0.003) — a regulation-reset
  regime shift, driven co-equally by lost discrimination and worse
  calibration. The race drop is within sampling noise (p=0.53). Findings
  were adversarially verified by an adversarial review, which corrected
  three initial over-claims (notably an "overconfidence" claim that was
  backwards — the model became *less* sharp in 2026).
- **Bug fixes:**
  - `48_build_pl_elo.py` (Plackett-Luce, Phase 1) was never in
    `run_full_pipeline.sh`, so `pl_elo_driver.csv` went stale and
    `pl_skill_pre` was undercovered for newly-ingested events. Now wired
    in as Stage 0 (before script 03, which consumes it).
  - 2026 renamed the Catalunya race "Barcelona Grand Prix" (distinct
    from the new Madrid "Spanish Grand Prix", R14) — added to
    `TRACK_FEATURES`.
  - `55_predict_next_race.py`: track-feature borrowing was hardcoded to
    Miami → now generic to the target event; cold-start lineups no
    longer collapse to zero (median-impute instead of `dropna`); default
    target advanced to R8 Austria.
  - `run_full_pipeline.sh`: force `PYTHONUTF8=1` so unicode in script 68
    no longer crashes when stdout is redirected to a log on Windows.

### Added
- pytest test suite (`tests/`) with 260+ checks: pairwise symmetry on
  every prediction file, schema integrity, conformal coverage at the
  nominal lower bound.
- MIT LICENSE.
- Static HTML race card (`scripts/60_render_race_card.py`) — a
  zero-dependency artefact suitable for GitHub Pages or recruiter
  sharing.
- Streamlit dashboard scaffolding (`scripts/58_streamlit_app.py`)
  exposing next-race grid, historical accuracy, calibration plots, and
  Kelly equity curves. `pip install -e ".[dashboard]"` to enable.
- Calibration-aware ROI sensitivity (`scripts/59_calibration_aware_roi.py`,
  RESULTS §4.6.1). Empirical answer to *what is calibration worth?* —
  flat-stake ROI peaks at the SOTA's actual calibration; over-confidence
  destroys Kelly bankroll geometrically (down 99% at k=2 race).
- Mondrian (locally-adaptive) conformal grid intervals
  (`scripts/57_cqr_grid.py`, RESULTS §4.4.2). Per-bin thresholds give
  conditional coverage rather than just marginal; front-runner 80%
  interval width −21.5% vs the marginal procedure.
- Marginal conformal grid intervals (`scripts/56_conformal_grid.py`,
  RESULTS §4.4.1). 80% / 90% empirical coverage 0.849 / 0.922 over
  2823 driver-events, holding to target on 2025 OOS (0.808 / 0.887).
  Live CLI emits per-driver `[lo–hi]` intervals.
- Generalised OOS evaluator (`scripts/53_oos_2025_eval.py --seasons
  2025 2026`). Per-season breakdown saved to
  `data/processed/oos_per_season_summary.csv`.
- Console scripts via pyproject.toml: `f1q-forecast`, `f1q-predict-next`,
  `f1q-oos-2025`, `f1q-kelly`.

### Changed
- Pipeline rerun extends pairwise predictions through 2026 R3
  (was stopping at 2025 R23). 251 pairwise files satisfy the symmetry
  invariant; race_avg in-sample log-loss 0.6420 (was 0.6356), quali_avg
  0.5877 (was 0.5945). DM-FDR significance: 3 race comparisons (was 4)
  — multistack and stack_orthogonal closed the gap, field_model is now
  significant.
- `next_race_predictions.csv` now stamps target-event metadata
  correctly (was inheriting the most-recent-event's metadata).
- `scripts/52_extract_practice_pace.py` handles FastF1 rate-limit
  errors with a 65-min sleep + retry instead of silently failing.

### Documentation
- Full README rewrite as portfolio landing page.
- RESULTS.md regenerated with the v9-season state and §4.4 conformal
  sections.

## 2026-04-24 — `v0.0.1` predecessor (informal)

### Added
- 2025 out-of-sample validation (script 53). Race ROI 95% bootstrap CI
  strictly excludes zero across margins 0–7.5%; quali OOS log-loss
  0.5536 (better than in-sample 0.5945).
- Kelly betting simulator with bootstrap CIs and edge-tier monotonicity
  check (script 54).
- Live next-race prediction CLI (script 55) — predicted grid, win
  probabilities, fair odds, podium probabilities.

## 2026-04-23 — multi-phase rating system

- Phase 1: Plackett-Luce holistic Elo (script 48). New SOTA on race
  log-loss + ECE; grid winner-hit 44.1% → 47.2%.
- Phase 2: per-axis driver skill × per-event sector demand. Race
  ensemble new SOTA log-loss 0.63564.
- Phase 3 (negative): racecraft features (lap-by-lap defense/attack)
  did not improve the model.
- Phase 4 (negative): tire-degradation per-stint slopes did not
  improve the model.
- Phase 5 (marginal): weather-conditional features did not improve the
  model (only 8 wet events in 148).
- Practice-pace partial (28/148 events): no SOTA lift on subset.
- Simple-equal-weight ensemble (`avg`) outperformed the 5-way logit
  stack — first FDR-significant race result in the project.

## 2026-04-21 — initial 7-season extension

- Walk-forward training extended to 2018-2024 (148 events, 1141 race
  pairs). Added in-script symmetry assertion that catches asymmetric
  feature leaks.

## Earlier

- See `memory/` directory for the full sequence of milestone notes.
