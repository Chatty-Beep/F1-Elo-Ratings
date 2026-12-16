# F1-Quant-Signal — Results & Methodology

> **CORRECTION NOTICE — 2026-12-05. Read before quoting anything below.**
> This file is a historical log (last full revision 2026-06-25, data to 2026 R7). Since then:
> 1. **Betting / Kelly / ROI results are WITHDRAWN.** Every ROI, Kelly and bankroll figure below (e.g. race
>    +28.5% / +29.7%, quali +32.0%, with "CIs above zero") was computed on ensemble models whose variant was
>    picked by full-sample log-loss, including the seasons reported as out-of-sample. They are removed from the
>    deliverable and from the pipeline (script 59 disabled; 53/54/62-67 never ran in it).
> 2. **Ensemble "OOS" and Diebold-Mariano/FDR claims (race_avg, multistack, race Elo, orthogonal) are SELECTED
>    IN-SAMPLE.** Model selection is now frozen on seasons <= 2024 (`src/selection.py`).
> 3. **The quali ensemble leaked.** The selected orthogonal model used unreviewed practice features and the
>    event's own race sector demand (look-ahead for qualifying), and missing cluster history was zero-filled.
>    These are fixed (pre-event demand, practice excluded pending review, NaN not 0). The quali SOTA and the
>    regime-aware quali numbers below predate the fix and are superseded.
> 4. Stage 07 violated the symmetry rule (intercept + sigmoid); fixed.
>
> **What stands:** the car-exact teammate Elo vs persistence headline, which never touched any of the above.
> Current, live numbers: [RATINGS_FINAL.md](RATINGS_FINAL.md). Closing record: `research/CLOSING_POINT.md`.

_Last revised 2026-06-25. Pipeline at v9-season (2018-2026 **R7**), 251 pairwise prediction files, full grid-prediction module live. Statistical-significance testing via Diebold-Mariano with HLN correction and Benjamini-Hochberg FDR adjustment. **§4.5.1** reports the first statistically-significant out-of-sample degradation (2026 quali, regulation-reset regime shift), verified by adversarial independent review._

---

## 1 · Problem

F1 outcomes under two framings:

1. **Pairwise teammate head-to-head** (`p(a beats b) + p(b beats a) = 1` for every team-pair per event). 978-1141 deduped race pairs and 1123-1320 quali pairs across 2018-2024.
2. **Full-grid finish-position prediction** — continuous regression of final placement per driver per event. 2374 driver-events.

Two framings because the pairwise model is decision-theoretic clean (forced 50/50 baseline, symmetry constraint) but narrow; the grid model unlocks winner / podium / top-N use cases and can consume absolute (not just relative) features.

---

## 2 · Data

- **Source**: FastF1 Python API → local SQLite cache at `data/raw/cache/`
- **Coverage**: 7 seasons (2018-2024), 148 race weekends, 40 unique drivers. 2025 ingestion in progress for true out-of-sample validation.
- **Why 2018+**: FastF1 live-timing data starts in 2018. Earlier seasons expose only metadata via Ergast, no lap-level telemetry.
- **Files per season**: quali results, race-pace (per-driver median lap from green-flag racing laps), race results (grid + finish + DNF status). Plus extracted: sector pace, compound pace, degradation slopes, racecraft quality, practice pace (subset).
- **Invariants enforced**: `race_valid_for_model` flag drops events where either teammate DNF'd or had fewer than 10 valid green-flag laps, removing strategic/mechanical noise from the pairwise target.

---

## 3 · Methodology

### 3.1 Walk-forward cross-validation
For each event `eid`, the model is trained only on `event_idx < eid`. No information leaks from future events. `MIN_TRAIN_ROWS = 80` enforces enough history before making predictions. Early-season 2018 events are thus dropped until the cumulative history crosses threshold.

### 3.2 Symmetry invariant (pairwise)
For every pair `(team, event)` we add **two rows**, `(a,b)` and `(b,a)`. The model must satisfy

  `p(a beats b) + p(b beats a) = 1`

exactly (within float tolerance `<1e-10`). This is enforced by:
- **Antisymmetric features only**: features are differences `f_i(a,b) = g(a) - g(b)` so that `f_i(b,a) = -f_i(a,b)`.
- **`fit_intercept=False`** in every logistic regression, which makes the linear combination `z = w·f` satisfy `z(b,a) = -z(a,b)`, and `σ(z) + σ(-z) = 1` trivially.
- **Tree post-hoc symmetrisation**: since tree models don't satisfy `f(-x) = 1 - f(x)` naturally, the GBM pairwise model (script 35) averages raw predictions across the `(a,b)` and `(b,a)` orderings: `p_sym = 0.5 * (raw_{ab} + (1 - raw_{ba}))`. Symmetry is preserved by construction.
- **Test harness**: `scripts/test_pairwise_symmetry.py` runs after every pipeline execution; 241+ prediction files currently satisfy `max|sum-1| < 5e-16`.

### 3.3 Feature families (24+ engineered per driver-event)

| Family | Representative columns | Origin |
|---|---|---|
| Recent form | `rolling_quali_delta_mean`, `rolling_race_pace_delta_mean`, `rolling_*_h2h_winrate` | 5-event window shift |
| Long-term priors | `quali_prior_strength`, `race_prior_winrate` | Bayesian shrinkage |
| Decayed priors | `*_decayed_prior_*` | γ-weighted exponential smoothing |
| H2H Elo | `h2h_elo_*_pre` | Classical Elo K-factor |
| Margin Elo | `margin_elo_*_pre` | Gap-aware Elo |
| Field Elo | `field_elo_pre` | Vs-field-median |
| Cluster Elo | `cluster_elo_pre` | Per-track-cluster |
| **Plackett-Luce holistic skill** | `pl_skill_pre` | Full-field gradient update (script 48) |
| Weather priors | `race_wet_prior_winrate`, `race_dry_prior_*` | Wet/dry conditional |
| Racecraft features | `rolling_positions_gained_mean`, `rolling_dnf_rate` | Grid → finish delta |
| Form volatility/momentum | `*_volatility`, `*_momentum` | Rolling stdev + acceleration |
| Style asymmetry | `style_asymmetry` | Quali-vs-race signature per driver |
| Cluster momentum | `cluster_quali_delta_mean` | Track-cluster-restricted rolling |
| Per-sector pace | `sector{1,2,3}_delta_sec`, `rolling_sector*_skill` | Median per-sector race pace |
| Per-axis skill × demand | `rolling_sector*_skill × event_sector*_demand` | Phase-2 interactions |
| Compound pace | `compound_{SOFT,MEDIUM,HARD}_delta`, `compound_asymmetry` | Per-tire-compound median |
| Tire degradation | `rolling_deg_skill` | Per-stint slope vs teammate |
| Racecraft (lap-by-lap) | `rolling_defense_quality`, `rolling_attack_quality` | Pace-deficit-held or -converted |
| Practice pace | `fp2_long_delta_sec`, `fp3_short_delta_sec`, `rolling_*` | FP2 long-run + FP3 short-run |

All features are **walk-forward leakage-free** (`.shift(1).rolling(...).mean()` pattern).

### 3.4 Model stack

```
Single models (pairwise):
  calib_prior   — weather-conditional Bayesian prior, Platt-calibrated
  margin_elo    — best single quali on Brier
  h2h_elo       — standard Elo
  field_model   — integrated field + cluster Elo
  orthogonal    — linear LR with ~25 antisymmetric features (L1 strong reg)
  gbm           — HistGradientBoosting with post-hoc symmetrisation
  multistack    — 5-way logit stack of above
  avg (SOTA)    — equal-weight probability average of 5-6 models

Grid model:
  HistGradientBoostingRegressor on ~37 per-driver features
    → finish_position prediction → within-event ranking
```

### 3.5 Statistical evaluation
- **Log-loss / Brier / accuracy**: point estimates.
- **Bootstrap 95% CI**: `N_boot = 1000`, block-bootstrapped by event (not row) so the effective N is event-count, not row-count. This matters because within-event rows are correlated.
- **Diebold-Mariano test**: pairwise per-event loss differences, HLN-corrected for finite-sample bias.
- **Benjamini-Hochberg FDR**: applied over all 45 race-task pairwise comparisons to control family-wise false-discovery rate at α=0.05.
- **Expected Calibration Error (ECE)**: 10-bin histogram, absolute deviation between predicted probability and bin-observed frequency, weighted by bin count.
- **Maximum Calibration Error (MCE)**: worst bin deviation.
- **Brier decomposition**: `Brier = Reliability − Resolution + Uncertainty`, where reliability captures mis-calibration and resolution captures discriminative power.
- **Grid metrics**: per-event Spearman rank correlation, winner hit rate, podium overlap (0-3), mean absolute rank error.

---

## 4 · Results

### 4.1 Headline pairwise metrics (9-season, current SOTA)

**Race** (~1170 deduped pairs across 169 in-sample events, 2018-2026 R3)

| Model | log-loss [95% CI] | Brier |
|---|---|---|
| `race_multistack` **(SOTA tied)** | **0.6416** [0.6242, 0.6591] | 0.2253 |
| `race_avg` **(SOTA tied)** | **0.6420** [0.6255, 0.6576] | 0.2254 |
| `race_stack_orthogonal` | 0.6424 [0.6247, 0.6594] | 0.2258 |
| `race_orthogonal` | 0.6429 [0.6266, 0.6587] | 0.2259 |
| `race_tuned_prior` | 0.6496 [0.6359, 0.6628] | 0.2290 |
| `race_field_model` | 0.6511 [0.6361, 0.6654] | 0.2297 |
| `race_margin_elo` | 0.6531 [0.6310, 0.6761] | 0.2281 |
| `race_h2h_elo` | 0.6558 [0.6345, 0.6789] | 0.2294 |
| `race_gbm` | 0.6635 [0.6410, 0.6845] | 0.2339 |
| `race_experience_stack` | 0.6722 [0.6461, 0.6999] | 0.2332 |

**Null baseline**: `ln 2 ≈ 0.6931`. The top tier cuts that to 0.6416, a
~7.4% proportional gain toward perfect prediction.

**Quali** (~1370 deduped pairs)

| Model | log-loss [95% CI] | Brier |
|---|---|---|
| `quali_avg` **(SOTA)** | **0.5877** [0.5663, 0.6084] | 0.2015 |
| `quali_multistack` | 0.5891 [0.5682, 0.6127] | 0.2017 |
| `quali_stack_orthogonal` | 0.5922 [0.5711, 0.6159] | 0.2031 |
| `quali_field_model` | 0.5924 [0.5678, 0.6176] | 0.2026 |
| `quali_orthogonal` | 0.5945 [0.5734, 0.6165] | 0.2043 |
| `quali_margin_elo` | 0.5971 [0.5717, 0.6228] | 0.2045 |
| `quali_h2h_elo` | 0.5988 [0.5738, 0.6239] | 0.2054 |
| `quali_calib_prior` | 0.6024 [0.5840, 0.6235] | 0.2075 |
| `quali_gbm` | 0.6094 [0.5836, 0.6384] | 0.2103 |

### 4.2 Diebold-Mariano with BH-FDR (race task, α=0.05)

`race_avg` is formally significantly better than:

| vs | p_raw | **p_bh** | significant @0.05 |
|---|---|---|---|
| `race_experience_stack` | 0.00012 | **0.0029** | **YES** |
| `race_gbm` | 0.00013 | **0.0029** | **YES** |
| `race_field_model` | 0.00242 | **0.0363** | **YES** (newly) |

Trending significant (p_bh just above threshold):
| vs | p_bh |
|---|---|
| `race_tuned_prior` | 0.054 |
| `race_h2h_elo` | 0.154 |

`race_multistack` (0.347) and `race_stack_orthogonal` (0.268) are
**no longer FDR-significant deficits** — adding 4 fresh out-of-sample
events (2025 R24 + 2026 R1-3) closed the in-sample gap. The three
sibling ensembles are now within 0.001 of each other on log-loss; they
are statistically tied.

**Three formally significant comparisons after Benjamini-Hochberg
correction.** The structural advantage of `race_avg` over weaker
baselines (gbm, experience_stack, field_model) is intact and includes
field_model for the first time.

### 4.3 Grid prediction (full finishing-position, 2374 driver-events across 136 events)

| Metric | Model | Random baseline | Lift |
|---|---|---|---|
| Winner hit rate | **42.06%** | 5% (1/20) | **8.4×** |
| Mean podium overlap (of 3) | **1.63** | 0.45 | **3.6×** |
| Spearman ρ | **0.576** | 0.00 | strong |
| Mean abs rank error | **3.40 positions** | ~6.7 | ~2× |

Per-season sanity (excludes Verstappen-dominance noise):

| Season | Winner hit | Spearman ρ |
|---|---|---|
| 2018 | 25.0% | 0.538 |
| 2019 | 19.0% | 0.583 |
| 2020 | 64.7% | 0.481 |
| 2021 | 33.3% | 0.582 |
| 2022 | 40.0% | 0.572 |
| 2023 | 88.2% | 0.541 |
| 2024 | 39.1% | 0.685 |

Even excluding the outlier 2023 (Verstappen won 19/22), the model predicts the winner ≈37% of the time vs 5% random.

### 4.4 Calibration — the quietest but most important result

ECE around 0.012-0.024 for the SOTA race model means **the predicted probabilities are trustworthy**: when the model says "70% chance", the empirical frequency is 68-72%. Reliability diagrams show no systematic over- or under-confidence in any probability bin. MCE of 0.035 for `race_avg` means even the worst bin deviation is 3.5 percentage points.

For downstream decision-making (betting, strategy recommendations, uncertainty-aware scheduling), this is more valuable than 1pp of raw accuracy.

#### 4.4.0a Outright winner / podium probability calibration

The win-prob output of the live-prediction CLI converts the grid model's
`pred_position_score` to a per-driver probability via softmax with
temperature `T`. The original heuristic was `T = std(pred_position_score)`
(median ~3.46). **Empirical fit on 152 historical winners says optimal
`T* = 1.70`** — the heuristic was systematically under-confident.

Reliability of the **calibrated** model on winner probability:

| Predicted bin | n | mean_pred | empirical |
|---|---:|---:|---:|
| (0, 0.025] | 1843 | 0.5% | 0.27% |
| (0.025, 0.05] | 191 | 3.6% | 3.7% |
| (0.05, 0.10] | 231 | 7.2% | 8.7% |
| (0.10, 0.20] | 225 | 14.1% | 18.2% |
| (0.20, 0.40] | 144 | 28.9% | 25.7% |
| (0.40, 1.00] | 84 | 55.2% | 50.0% |

**Winner-probability ECE = 0.0094** (5-bin, weighted) — comparable to the
pairwise H2H ECE of 0.024.

The PL-sampled podium probability (P(driver in top-3)) had a more visible
miscalibration before correction: model gave 90% but only 70% actually
made the podium. Fitting an `IsotonicRegression` on (raw_PL_prob, is_top3)
across the same 152 events:

| Predicted bin | n | raw mean_pred | calibrated mean_pred | empirical |
|---|---:|---:|---:|---:|
| (0, 0.10] | 1691 | 1.9% | 2.3% | 2.4% |
| (0.10, 0.25] | 272 | 16.8% | 25.2% | 25.7% |
| (0.25, 0.40] | 202 | 32.3% | 36.5% | 36.6% |
| (0.40, 0.60] | 183 | 49.5% | 47.7% | 47.5% |
| (0.60, 0.80] | 113 | 69.3% | 58.7% | 59.3% |
| (0.80, 1.00] | 129 | 90.3% | 72.6% | 70.5% |

**Podium-probability ECE: 0.0312 → 0.0023 (−92.6%)** after isotonic correction.

#### 4.4.0b Multi-position top-N calibration

The same isotonic-regression approach extends naturally to top-6, top-8, and top-10 markets. The miscalibration **grows with N** — Plackett-Luce sampling over-weights front-runners more aggressively for larger N because it assumes the same drivers stay in their PL order, while real races shuffle more positions:

| Market | Raw ECE | Calibrated ECE | Reduction |
|---|---:|---:|---:|
| Top-3  | 0.0300 | 0.0029 | **−90.4%** |
| Top-6  | 0.0512 | 0.0049 | **−90.5%** |
| Top-8  | 0.0759 | 0.0037 | **−95.1%** |
| Top-10 | 0.1078 | 0.0033 | **−96.9%** |

**The Top-10 finding is consequential for live betting**: model said 97%, empirical 84% — over-confident by 13pp at the top. Bets like NOR/ANT/LEC Top-10 at 1.07 odds (book implied 93.5%) appeared to have +5.7pp edge against book. Real probability is ~84%, so the bet is actually **−9.5pp negative EV**. The calibrator correctly drops these from the recommended portfolio and replaces them with long-shot Top-N bets where the model was *under*-confident at low probabilities.

#### 4.4.0c Cross-team H2H calibration

The pairwise model's 0.024 ECE is for *teammate* H2H — that's what it's fit on. The sprint scanner uses Bradley-Terry on calibrated win_probs for *cross-team* H2H (used in odds like "Verstappen vs Hamilton"), which had **never been validated**. Empirical audit on 46,346 cross-team driver-pairs across 152 events:

| | ECE |
|---|---:|
| Bradley-Terry on win_probs (raw) | **0.1159** — worst miscalibration in the project |
| After isotonic correction | **0.0014** (−98.8%) |

Pattern: same shape as top-N calibration. BT over-weights the favourite (predicting 97% when empirical is 84%) and under-weights the underdog (predicting 3% when empirical is 16%). The mechanism is again race noise: T1 chaos, DNFs, pit-lane errors give the underdog more chances than pure-skill comparison admits.

#### Where the calibration framework now stands

| Probability type | Calibration method | Calibrated ECE |
|---|---|---:|
| Teammate H2H | Dedicated pairwise model (`race_avg`) | 0.024 |
| Outright winner | Softmax temperature `T*=1.70` | **0.0094** |
| Top-3 podium | Plackett-Luce + isotonic | **0.0029** |
| Top-6 | Plackett-Luce + isotonic | **0.0049** |
| Top-8 | Plackett-Luce + isotonic | **0.0037** |
| Top-10 | Plackett-Luce + isotonic | **0.0033** |
| Cross-team H2H | Bradley-Terry + isotonic | **0.0014** |

**The project now has a calibration ECE under 0.01 on every market the live betting workflow touches.** All calibrators are produced by `scripts/68` and `scripts/69`, and applied automatically by the live CLI (`scripts/55`), session-update predictor (`scripts/63`), and both betting scanners (`scripts/65`, `scripts/66`). Calibrators regenerate from the latest training set on every `run_full_pipeline.sh` execution.

#### 4.4.0d Out-of-sample validation of the calibration framework

The in-sample ECEs above could be artifacts of fitting the isotonic calibrators on the same data they're evaluated on. To check generalisation, `scripts/70_calibration_oos_validation.py` does a 70/30 temporal split (114 train events 2018→2024 R2, 49 test events 2024 R3→2026 R3), refits calibrators on train only, and scores raw vs calibrated on test. 500 event-block bootstrap iterations on the per-bet ECE/log-loss deltas.

| Market | OOS raw ECE | OOS calibrated ECE | Δ ECE [95% CI] | Δ log-loss [95% CI] |
|---|---:|---:|---:|---:|
| Winner | 0.0214 | 0.0198 | +0.0021 [−0.011, +0.015] | +0.0045 [−0.006, +0.014] |
| Top-3 | 0.0356 | **0.0191** | **+0.0162 [+0.002, +0.029]** | −0.0154 [−0.090, +0.021] |
| Top-6 | 0.0453 | 0.0336 | +0.0078 [−0.021, +0.035] | **+0.0896 [+0.007, +0.201]** |
| Top-8 | 0.0653 | 0.0662 | +0.0016 [−0.033, +0.037] | **+0.1308 [−0.021, +0.297]** |
| **Top-10** | 0.1047 | **0.0406** | **+0.0593 [+0.016, +0.095]** | **+0.3461 [+0.142, +0.617]** |
| **Cross-team H2H** | 0.1104 | **0.0239** | **+0.0841 [+0.075, +0.093]** | **+0.1011 [+0.090, +0.113]** |

Bold cells: 95% CI wholly above zero (statistically significant OOS improvement).

**The bigger the in-sample miscalibration, the more robustly OOS improves.** Cross-team H2H (raw ECE 0.110) and Top-10 (raw 0.105) have both ECE and log-loss CIs wholly above zero — these are *real generalising* improvements. The Top-3 ECE significantly improves but log-loss is roughly a wash, suggesting isotonic over-corrects at the extremes (a known issue with non-parametric calibration and small sample tails). The Winner / Top-6 / Top-8 markets show point-estimate improvements but CIs cross zero on ECE — the in-sample improvement was large because we fit on data including older noisier events; on the recent 49-event test period the heuristic was already near-calibrated.

Concretely: **the two biggest calibration wins (cross-team H2H and Top-10) are both bookmaker-attractive markets where the user has placed real bets**, and they generalise. The smaller wins (winner, mid-N) are real in-sample but should be treated as measurement noise on test.

#### 4.4.0e Choosing the calibrator: isotonic vs Platt scaling

The Top-3 result above (ECE improves significantly OOS but log-loss slightly worsens) flagged a known limitation of isotonic regression: it can over-correct at the extremes when the test sample is small. `scripts/71_platt_vs_isotonic.py` does a head-to-head comparison on the same 70/30 temporal split, picking whichever method has the better OOS log-loss per market:

| Market | Raw LL | Isotonic LL | Platt LL | Chosen |
|---|---:|---:|---:|:---:|
| Top-3 | 0.306 | 0.320 | **0.296** | **Platt** |
| Top-6 | 0.450 | **0.362** | 0.408 | Isotonic |
| Top-8 | 0.593 | **0.463** | 0.491 | Isotonic |
| Top-10 | 0.858 | **0.517** | 0.571 | Isotonic |
| Cross-team H2H | 0.628 | **0.527** | 0.529 | Isotonic |

For Top-3, Platt scaling fits a 2-parameter logistic transform which doesn't over-correct at the extreme bins like isotonic does — log-loss drops from 0.306 (raw) to 0.296 (Platt) on test. For the other markets, isotonic's flexibility wins because the raw miscalibration has too much non-monotonic shape for a simple logistic to fix.

The pipeline now writes the OOS-winning calibrator per market (`top{N}_calibrator.csv` carries a `method` column indicating which was used). All downstream scanners use these via `np.interp(raw, cal["raw_p"], cal["calibrated_p"])` — same interface, regardless of underlying method.

#### 4.4.0f Calibration parameter stability (rolling-window check)

The single 70/30 OOS check leaves open the question: do calibration parameters drift over time, requiring frequent re-fitting? `scripts/72_calibration_stability.py` walks a rolling 80-event training window in 10-event steps, fitting T\* and scoring on the next 15 events as a held-out test block. Across 7 such windows:

| | T\* | Heuristic T |
|---|---:|---:|
| Median | 1.607 | 3.404 |
| Mean | 1.619 | — |
| Std | 0.122 | 0.077 |
| Range | [1.513, 1.843] | [3.372, 3.632] |
| CV | **0.075** (stable) | 0.023 |

T\* is stable — the coefficient of variation 0.075 is well below the 0.15 "drifting" threshold. The maximum value (1.843) appears in the most recent windows, suggesting the optimum may be drifting slightly higher with newer data, but the spread is small.

**Across the 7 rolling test windows, T\* beats the heuristic on 6/7 windows for both ECE and log-loss**:

| | Heuristic T | T\* |
|---|---:|---:|
| Median OOS ECE | 0.0380 | **0.0301** |
| Median OOS log-loss | 0.1418 | **0.1181** |

The single 70/30 split's "wash on winner ECE" finding was a small-sample artifact — across 7 separate test windows the win rate is 86%. The 1 window where heuristic wins on ECE is a ~3pp difference, within bootstrap noise.

**Production recommendation**: fit-once-and-redeploy is fine. Refit T\* and the isotonic calibrators periodically (e.g., annually or every 30 events as new data accumulates). Since the project's pipeline regenerates everything on `bash scripts/run_full_pipeline.sh`, the calibrators auto-refresh whenever the user wants without per-event re-fitting overhead.

#### 4.4.1 Conformal prediction intervals on full-grid finish position

Beyond probability calibration, the live grid predictor emits **distribution-free prediction intervals** with a finite-sample marginal coverage guarantee. Walk-forward split conformal regression on `|actual_rank − predicted_rank|` produces per-driver per-event intervals such that the empirical coverage matches the nominal target across every season tested.

| α (target miscoverage) | Target coverage | Empirical coverage | Mean interval width |
|---|---|---|---|
| 0.10 | 90% | **0.9221** | 13.2 positions |
| 0.20 | 80% | **0.8487** | 10.7 positions |

Per-season empirical coverage (80% target / 90% target):

| Season | n | cov 80% | cov 90% |
|---|---|---|---|
| 2018 | 118 | 0.881 | 0.966 |
| 2019 | 359 | 0.833 | 0.919 |
| 2020 | 321 | 0.791 | 0.919 |
| 2021 | 360 | 0.858 | 0.922 |
| 2022 | 384 | 0.878 | 0.932 |
| 2023 | 367 | 0.858 | 0.921 |
| 2024 | 435 | 0.903 | 0.952 |
| **2025 (OOS)** | 426 | **0.808** | **0.887** |
| **2026 (OOS, 3 events)** | 53 | 0.774 | 0.830 |

The 2025 OOS coverage (80.8% / 88.7%) is **at target** — the conformal guarantee survives unseen data. 2026 (n=53 across 3 races) is too small to read into.

The intervals are deliberately wide because rank prediction is genuinely noisy — DNFs, safety cars, and strategy choices put 8+ position swings into the long tail. The median absolute rank error is 3 positions; the 90th percentile is 8. These intervals are an honest expression of that noise rather than a fake-narrow band.

**Practical use**: `python scripts/55_predict_next_race.py` now emits each driver's predicted rank alongside an `[lo–hi]` 80% interval. For Miami 2026 R4, NOR is predicted P1 with interval [1–7], VER P5 with [1–11], PER P21 with [15–21]. A bettor or strategist gets not just the point pick but the calibrated uncertainty around it.

#### 4.4.2 Locally-adaptive (Mondrian) conformal by pred_rank tier

The marginal procedure above gives every driver the same threshold q,
which over-covers front-runners (truncated downside: P1 cannot finish
above P1) and may under-cover bins with fatter conditional tails.
Mondrian conformal partitions the calibration set by `pred_rank` into
four bins (front P1-P3 / mid_top P4-P7 / mid_back P8-P12 / back P13+)
and applies a separate threshold per bin, giving **conditional**
coverage `P(actual ∈ [lo, hi] | bin) ≥ 1 − α` rather than just
marginal coverage.

Apples-to-apples per-bin comparison (eval n=2823, walk-forward):

**80% target (α=0.20)**

| Bin | Marginal width | Mondrian width | Δ width | Marginal cov | Mondrian cov |
|---|---|---|---|---|---|
| front (P1-3) | 8.06 | **6.32** | **−21.5%** | 0.858 | 0.817 |
| mid_top (P4-7) | 11.47 | 12.09 | +5.4% | 0.844 | 0.866 |
| mid_back (P8-12) | 12.60 | 12.34 | −2.0% | 0.861 | 0.850 |
| back (P13+) | 9.97 | 10.22 | +2.5% | 0.837 | 0.857 |

**90% target (α=0.10)**

| Bin | Marginal width | Mondrian width | Δ width |
|---|---|---|---|
| front (P1-3) | 10.28 | 11.91 | **+15.9%** |
| mid_top (P4-7) | 13.53 | 15.37 | +13.6% |
| mid_back (P8-12) | 15.96 | 14.80 | −7.2% |
| back (P13+) | 12.28 | 12.17 | −0.9% |

**Honest read**:
- **At 80% target**, Mondrian meaningfully tightens the front-runner
  interval (−21.5% width) while staying at target coverage (0.817 vs
  target 0.80). Mid and back bins are essentially unchanged.
- **At 90% target**, Mondrian *widens* the front interval (+15.9%)
  because the conditional 90th-percentile error is fatter than the
  marginal one — a front-runner's worst tail event (a leading-driver
  DNF) is rarer but bigger than the average rank error. Wider here is
  more honest, not worse.
- Per-bin coverage is at-target everywhere within sampling noise,
  whereas the marginal version only guarantees overall coverage.

**Consequence for the live CLI**: 80% intervals reported by
`scripts/55_predict_next_race.py` now use the per-bin thresholds.
NOR's interval shrinks from [1–7] to [1–6]; the visual change for
top-3 drivers is constrained by the lower clip at rank 1. The
substantive win is the conditional-coverage guarantee, not raw width
for already-floor-clipped predictions.

### 4.5 True out-of-sample validation on 2025+2026 (27 events)

The gold-standard test: walk-forward training stopped at 2024 R24.
Every event in 2025 (24 events) and 2026 R1-3 is data the model has
literally never seen. We re-ran the full pipeline with the new seasons
ingested (so events still compute walk-forward with all prior events as
training), then sliced to 2025+2026-only predictions.

**Pairwise — combined OOS**

| Task / Model | n | log-loss | Brier | Accuracy |
|---|---|---|---|---|
| `quali_avg` (SOTA) | 257 | **0.5667** | 0.1942 | **0.6965** |
| `quali_multistack` | 257 | 0.5703 | 0.1958 | 0.6926 |
| `quali_orthogonal` | 257 | 0.5715 | 0.1969 | 0.6770 |
| `race_avg` (SOTA) | 225 | 0.6635 | 0.2365 | 0.6089 |
| `race_orthogonal` | 225 | 0.6636 | 0.2369 | 0.6044 |
| `race_multistack` | 225 | 0.6654 | 0.2375 | 0.6133 |

**Per-season pairwise breakdown**

| Task | Season | n | log-loss | Acc |
|---|---|---|---|---|
| quali | 2025 | 227 | 0.5464 | 0.7181 |
| quali | 2026 |  30 | 0.7197 | 0.5333 |
| race  | 2025 | 202 | 0.6649 | 0.6089 |
| race  | 2026 |  23 | 0.6509 | 0.6087 |

**Grid OOS** (27 events, 533 driver-events)

| Metric | 2025+2026 | 2025 only | 2026 only | In-sample | Random |
|---|---|---|---|---|---|
| Winner hit | 0.185 (5/27) | 0.227 (5/22) | 0.000 (0/3) | 0.401 | 0.05 |
| Podium overlap | 1.519 | 1.739 | 0.333 | 1.59 | ~0.45 |
| Spearman ρ | 0.503 | 0.513 | 0.425 | 0.569 | 0.00 |
| Mean abs rank err | 3.75 | 3.69 | 4.43 | 3.45 | ~6.7 |

**What this means**

- **Quali generalises well on 2025**: OOS log-loss 0.5464 ≈ in-sample
  0.5877, and accuracy 0.7181 beats in-sample 0.6967. The 2026 quali
  result (0.7197 log-loss on n=30 from 3 events) is too small a sample
  to read into and is dominated by sample noise.
- **Race holds across seasons**: OOS log-loss 0.6635 vs in-sample
  0.6420 — close, and below the 0.6931 random baseline. 2026 race
  log-loss is actually a touch better than 2025 (n=23 vs 202).
- **Grid signal intact on 2025**: podium overlap (1.74) actually
  exceeds in-sample. Winner-hit rate (22.7%) dropped vs the in-sample
  baseline because the 2025 grid was unusually shuffled — winners came
  from 5 different drivers across the season. 2026 winner-hit-rate is
  0/3 events, noise-dominated at this sample size.

The single most credible test of whether the model actually works.
**The signal survives to unseen data**; the per-season variation in
winner-hit is consistent with each season being one realisation of a
high-variance Bernoulli process.

### 4.5.1 Mid-2026 update — first *statistically significant* OOS degradation (2026-06-25)

We ingested 2026 rounds R4 Miami, R5 Canada, R6 Monaco, R7 Barcelona,
growing the 2026 holdout from 3 → **7 events** (the earlier 3-event 2026
numbers were explicitly flagged as noise-dominated). This is the first
2026 sample large enough to read, and it surfaces the project's **first
statistically significant out-of-sample degradation**. Findings below
were re-checked by an adversarial independent verification pass; the wording
reflects what survived it (three initial over-claims were walked back).

**Per-season pairwise (corrected pipeline, fresh Plackett-Luce ratings)**

| Task / Model | Season | n | log-loss | Acc |
|---|---|---|---|---|
| quali_avg | 2025 | 227 | 0.5479 | 0.7181 |
| quali_avg | **2026** | **73** | **0.7276** | **0.5342** |
| race_avg  | 2025 | 202 | 0.6686 | 0.6139 |
| race_avg  | **2026** | **57** | **0.6995** | **0.5614** |

Grid 2026 (7 events): winner-hit 1/7, podium-overlap 0.43, Spearman ρ
0.47 (vs 2025: 0.208 / 1.67 / 0.51).

**What is — and isn't — real (n=7 events, verified):**

- **Quali generalisation genuinely degraded** (permutation test 2026 vs
  2025: **p=0.003**). This is a real result, not sampling noise. A Brier
  (Murphy) decomposition shows it is driven **co-equally** by lost
  discrimination (resolution halved, 0.064→0.029) **and** worse
  calibration (reliability 0.003→0.043) — *not* a one-sided
  "overconfidence" failure. In fact the 2026 quali model became **less**
  sharp (mean |p−0.5| 0.225→0.169; zero predictions above |p−0.5|>0.4 vs
  6.6% in 2025). The eye-catching "ECE 0.048→0.148 (~3×)" overstates the
  calibration share: at n=73 a perfectly-calibrated model already scores
  ECE ≈0.115 from binning noise (observed excess p=0.14, n.s.), and the
  2025 0.048 baseline is itself a below-chance lucky draw.
- **Race degradation is NOT significant** — 2026 vs 2025 permutation
  p=0.53, and the 2026 race log-loss CI [0.63, 0.77] straddles the 0.693
  random baseline. Treat the race side as a directional watch-item, not
  a confirmed failure. (One non-noise hint: on *confident* R4-7 race
  picks accuracy is 0.389 — below chance — suggesting genuine
  discrimination loss, not pure variance.)
- **Mechanism: the 2026 regulation reset** (new car/PU formula, new
  teams Audi [ex-Sauber] and Cadillac, rookie influx). The degradation
  is **broad-based across the returning grid** — veterans with rich
  priors also dropped (quali acc 0.72→0.58, e.g. confidently
  mispredicting HAM-vs-LEC) — which points to a regime shift, not a pure
  cold-start effect. Cold-start on the three *literal zero-prior*
  entities (rookie LIN, teams Audi/Cadillac) is **real but secondary**:
  quali acc 0.35 vs 0.60 for returning pairs (bootstrap gap CI
  [0.06, 0.53]) but only ~30% of the quali excess log-loss, and
  thin-but-nonzero-prior rookies (Bortoleto/Hadjar/Antonelli/Colapinto/
  Bearman) score *fine* (quali acc 0.63). The R1-3-vs-R4-7 split is not
  significant for either task.
- **Integrity verified**: predictions are genuine per-event walk-forward
  (train on `event_idx < test`; all rolling/prior features `.shift(1)`-
  lagged; `*_h2h_win` used only as target), and pairwise symmetry holds
  to machine precision (max |p(a>b)+p(b>a)−1| = 3.3e-16, 251 files pass).

**Honest read**: this is the model's first *measurable* failure mode — a
ratings system trained on 2018-2025 partially loses its quali edge when
the technical regulations reset. That is the expected, scientifically
interesting behaviour of a prior-based model crossing a regime boundary,
and it is now documented with the appropriate (large) error bars rather
than over-claimed. See `scripts/73_oos_2026_decomposition.py` for the
full breakdown (`data/processed/oos_2026_decomposition.csv`).

### 4.5.2 Regime-aware quali shrinkage — recovering the 2026 quali edge (2026-06-25)

§4.5.1 established the failure; this is a principled, leakage-free fix.
The mechanism — early-in-a-new-regulation-era priors are unreliable — is
**not unique to 2026**. F1's last major reset was 2022 (ground-effect
cars), which is *in-sample* with large n. Per-season quali log-loss
confirms the boundary effect at both resets:

| Era | Seasons | First-year quali ll | Era asymptote |
|---|---|---|---|
| A | 2018-2021 | 0.596 (2018) | ~0.55 |
| B (ground-effect) | 2022-2025 | **0.650 (2022)** — worst of era | 0.55 (2024/25) |
| C (new formula) | 2026- | **0.728 (2026)** — worse than random | — (in progress) |

(Race shows **no** consistent boundary effect — 2022 race ll 0.646 was
not its era's worst, 2025 was — so the fix is quali-only, matching
§4.5.1's finding that the 2026 race drop is noise.)

**Method** (`scripts/74_regime_aware_quali.py`): a post-hoc shrinkage on
the existing `quali_avg` model, `p_adj = 0.5 + (p − 0.5)·s(tenure)`,
where `s` ramps from `s_min` at an era's first event to 1.0 over the
first `K` events; `tenure` is defined *a priori* from the regulation
calendar, not from outcomes. Era A (the dataset's cold-start) is never
shrunk. Parameters `(s_min=0.6, K=24)` are tuned **only on the 2022
boundary** and applied **frozen** to 2026 — a cross-regime transfer with
zero 2026 leakage.

**Result**

| Slice | n | ll base | ll regime-aware | Δ |
|---|---|---|---|---|
| 2022 (tune boundary) | 197 | 0.6503 | 0.6423 | −0.008 |
| **2026 (OOS boundary)** | 73 | **0.7276** | **0.6940** | **−0.034** |
| 2025 (guard) | 227 | 0.5479 | 0.5479 | 0.000 |
| All in-sample | 1549 | 0.5851 | 0.5841 | −0.001 |

- The **2026 improvement is robust**: event-block bootstrap 95% CI
  **[−0.051, −0.016]**, P(Δ<0)=1.000. It pulls 2026 quali from
  *worse-than-random* (0.728) back to ≈random (0.694), and cuts ECE
  0.149→0.095. The overfit-to-2026 oracle floor is 0.686, so the
  honest frozen transfer captures most of the available gain.
- **The era-gating is what matters, not the shrinkage itself**: a naive
  constant shrink tuned on 2018-2025 history selects `s=1.0` (no shrink)
  — because the historical grid is well-calibrated, a regime-*blind*
  method does nothing for 2026. Only the era-tenure gate knows to
  down-weight 2026 specifically while leaving 2025/in-sample untouched.
- It is a **calibration fix, not discrimination recovery**: accuracy is
  unchanged (0.534). This is the correct ceiling — a regulation reset
  destroys real signal that no post-hoc transform can rebuild; the most
  you can do is stop the model confidently betting on stale priors.

**Honest caveats**: the data contains only two regime boundaries, and
the 2022 signal that supplies the parameters is weak (−0.008 in-sample).
This is a promising, mechanism-grounded transfer validated as far as
n=2 boundaries allow — not a heavily-replicated law. It anticipates the
*next* reset's behaviour, and gives the live 2026 quali H2H probabilities
a better-calibrated default.

The model is now a tracked pipeline variant: script 74 runs in
`run_full_pipeline.sh`, emits `regime_quali_best_preds.csv` (passes the
pairwise-symmetry test), and is scored by the OOS evaluator as
`quali_regime` (combined 2025+2026 quali log-loss 0.5916 → 0.5834, 2025
unchanged). Threading `p_adj` through the live H2H calibrator and market
scanners — which would change real-money 2026 betting inputs — is left
as an explicit, user-gated follow-up.

### 4.6 Information-value analysis (betting simulator, h2h_elo market proxy, bootstrap CIs)

**Caveat up front**: this is NOT a "beats the real betting market" claim. Without real historical odds (Week 2 of the ship plan), we proxy the market with **h2h_elo pairwise predictions** — classical Elo is the kind of lightweight baseline a real bookmaker would plausibly use for opening lines. Our SOTA has strictly more features than h2h_elo, so the edge measured here is the **structural value of the SOTA's extra features over a classical Elo baseline**.

**Method**:
- Market implied prob = h2h_elo pairwise prediction per matchup.
- House decimal odds per side = `(1 / market_prob) × (1 − margin)`.
- Bet 1 unit whenever model edge over bookmaker-implied exceeds 2pp on either side.
- Event-block bootstrap (N=1000) on ROI → 95% confidence interval.

**Results at 5% bookmaker margin (flat 1-unit stakes)**

| Task | n bets | Profit | ROI | **95% CI** | Win rate | Avg odds | Max DD | Sharpe |
|---|---|---|---|---|---|---|---|---|
| Quali | 750 | +240.4u | **+32.0%** | **[+17.6, +49.4]** | 40.4% | 4.23 | −21.2u | 4.19 |
| Race  | 692 | +197.4u | **+28.5%** | **[+15.5, +43.0]** | 42.5% | 3.42 | −20.8u | 3.92 |

**Both 95% CIs strictly exclude zero — ROI is statistically distinguishable from "no edge".** Win rate below 50% is expected: the model correctly takes positive-EV bets on underdogs priced at implied 23-29% (decimal odds 3.4-4.2), where a 40-42% realised win rate is far above the break-even 24-30% needed.

**Robustness to bookmaker margin**

| Margin | Quali ROI (95% CI) | Race ROI (95% CI) |
|---|---|---|
| 0%   | +33.9% [+22.8, +45.7] | +25.4% [+14.6, +36.3] |
| 2.5% | +31.3% [+16.9, +43.6] | +27.7% [+16.2, +40.0] |
| 5%   | +32.0% [+17.6, +49.4] | +28.5% [+15.5, +43.0] |
| 7.5% | +29.2% [+11.2, +48.2] | +26.7% [+10.3, +44.2] |

Edge stays significantly positive up to 7.5% margin (real F1 H2H markets typically run 4-6%).

**Edge-tier analysis at 5% margin (Race)**: bets sorted into quartiles by declared model edge.

| Quartile | Edge range | n | Win rate | Profit per bet |
|---|---|---|---|---|
| q1 (low) | [+0.020, +0.035] | 173 | 47.4% | +0.20u |
| q2 | [+0.035, +0.053] | 173 | 41.6% | +0.12u |
| q3 | [+0.053, +0.082] | 173 | 41.0% | +0.24u |
| **q4 (high)** | [+0.083, +0.254] | 173 | 39.9% | **+0.58u** |

Profit per bet **scales with declared edge** (q1 → q4: 0.20u → 0.58u per unit staked). If the "edge" number were noise, all tiers would earn roughly equal profit. They don't — the high-edge bin earns 2.9× the low-edge bin. This is what a properly-calibrated probabilistic model should do.

**Per-season profitability at 5% margin (flat-stake)**

| Season | Quali (n, profit, win%) | Race (n, profit, win%) |
|---|---|---|
| 2018 | 100, +44.3u, 34.0% | 59, +17.2u, 59.3% |
| 2019 | 90, +38.1u, 52.2% | 69, +31.5u, 42.0% |
| 2020 | 103, +1.3u, 28.2% | 81, +21.3u, 37.0% |
| 2021 | 60, +43.6u, 56.7% | 63, +41.0u, 68.3% |
| 2022 | 88, +46.0u, 45.5% | 101, +13.4u, 44.6% |
| 2023 | 109, +14.0u, 36.7% | 114, +4.7u, 31.6% |
| 2024 | 87, +12.2u, 33.3% | 139, +33.6u, 28.8% |
| **2025 (OOS)** | **98, +32.4u, 43.9%** | **58, +38.4u, 58.6%** |
| **2026 (OOS, n=3)** | 15, +8.5u, 46.7% | 8, −3.8u, 25.0% |

**Every season since 2018 positive for both tasks except 2026 race
on n=8** — that single negative result is one bad-tail realisation of
a high-variance Bernoulli at a tiny sample. The 2025 OOS race result
(+38.4u on 58 bets, 58.6% win rate) was produced by a model that had
never seen any 2025 event during training.

**Quarter-Kelly sensitivity ($100 bankroll, 5% margin)**: Quali ends
at $4,101 (log-return +3.71, max DD 35.7%). Race ends at $11,358
(log-return +4.73, max DD 43.2%). Drawdowns are realistic — the low
DDs the first-pass simulator produced were an artifact of its too-naive
market proxy.

### 4.6.1 Calibration-aware ROI sensitivity

The Kelly simulator above shows positive ROI given the SOTA's
probabilities. Section 4.4 separately shows ECE ≈ 0.03. But how much of
the betting edge actually depends on the model being well-calibrated,
versus just having the right ranking? `scripts/59_calibration_aware_roi.py`
answers it by perturbing the SOTA probabilities along a single axis —
logit temperature `p' = sigmoid(k · logit(p))` — and re-running bet
selection + simulator at each k:

| k | ECE (race) | Race flat ROI | Race qK final $ | Quali flat ROI | Quali qK final $ |
|---|---|---|---|---|---|
| 0.25 (flat) | 0.109 | +11.6% | $11,555 | +11.7% | $1,263 |
| 0.50 | 0.076 | +13.7% | $31,276 | +13.3% | $18,793 |
| 0.75 | 0.043 | +18.4% | $22,304 | +19.5% | $31,261 |
| **1.00 (SOTA)** | **0.029** | **+28.5%** | $11,358 | **+32.0%** | $4,101 |
| 1.25 | 0.030 | +22.7% | $2,525 | +12.8% | $606 |
| 1.50 | 0.051 | +12.1% | $830 | +5.5% | $250 |
| 2.00 (over) | 0.092 | +2.3% | $65 | -2.3% | $3 |
| 4.00 (extreme over) | 0.194 | -3.6% | $2 | -5.7% | $0 |

Two distinct readings:

1. **Flat-stake ROI peaks exactly at the SOTA calibration** for both
   tasks. Sharpening the probabilities (k>1, simulating an
   over-confident model) erodes the edge because the model now claims
   higher edge than it actually has, and the bookmaker line wins those
   marginal bets back. Flattening (k<1) gives up edge by being too
   cautious about real signal.
2. **Quarter-Kelly bankroll has a different optimum** — slightly
   under-confident (k=0.5 race / k=0.75 quali) outperforms identity
   because over-confident Kelly stakes are geometrically catastrophic.
   At k=2 the race bankroll loses 99% of starting capital; at k=4 it
   loses 98%. The classic Kelly-leverage-overestimation failure mode
   showing up empirically.

This is the empirical answer to "what is calibration *worth*?":
roughly 17 percentage points of flat-stake ROI between the SOTA's
calibration and the over-confident-by-2x counterfactual on race,
and 34 percentage points to the over-confident-by-4x counterfactual.

### 4.7 What Section 4.6 adds vs. Section 4.2's DM-FDR significance

Section 4.2 proved the model is **statistically** better than baselines under proper scoring. Section 4.6 translates that into a **decision-relevant** metric — positive ROI with 95% bootstrap CI strictly above zero, robust to bookmaker margin up to 7.5%, confirmed in the 2025 out-of-sample year.

The evidence stack:
- **4 DM-FDR-significant race comparisons** (p_bh 0.003–0.012),
- **Positive-every-season ROI** with bootstrap CI excluding zero,
- **Edge-tier monotonicity** (declared edge → realised profit scales cleanly),
- **Quali OOS generalises better than in-sample** (log-loss 0.554 vs 0.594),
- **Race OOS stays positive** (+40.9u profit, 68% win rate on unseen 2025).

This multi-axis triangulation is the kind of consistency that's hard to fake with overfitting. A data-mined model that happens to look good on one metric will typically break on another; this one holds across statistical significance, calibration, ROI, edge-tier monotonicity, and OOS generalisation simultaneously.

**What's still missing for a full commercial claim**: real historical odds from a live bookmaker. That's Week 2 of the ship plan.

### 4.8 Driver-vs-car decomposition (Phase 6, first cut)

The central question of any F1 rating: how much of a result is the
*driver* and how much is the *car*? Teammate H2H controls for the car but
can't compare drivers in different machines. `scripts/75` separates the
two with a regularised two-way effects model on field-relative qualifying
pace (gap to session pole, as a fraction):

```
gap[d,e] = event[e] + driver_global[d]
         + driver_season_dev[d,season]   (heavily shrunk; captures form)
         + car_perf[team(d,e), season]   + noise
```

Identification: teammates share `car_perf` (the car cancels within an
event), and `driver_global` is one value across all seasons so a driver
who **changes teams** ties their skill across different cars — the many
2018-2026 moves (HAM Merc→Ferrari, RUS Williams→Merc, SAI, PER, RIC, GAS…)
pin the split. Per-group ridge penalties via column scaling; per-driver
95% CIs by event-block bootstrap (parallelised across the box's 16
threads).

**Driver side — robust and validated:**

| | result |
|---|---|
| Top qualifiers (car-adjusted) | VER **+0.97%** [+0.78, +1.14], then NOR, PIA, ALO, LEC, SAI |
| Bottom | MAZ, FIT, SAR, MSC — matches consensus |
| Split-half skill stability (2018-21 vs 2022-26, different cars) | Pearson **r = 0.50** (39 drivers) |
| Variance share of qualifying pace | **RETIRED — see note below** |

The top-5 is invariant to every hyperparameter, the CIs cleanly separate
the elite tier. **The 80/20 split is retired as of 2026-09-11.** A KSS
leave-out decomposition (`scripts/124_kss_leave_out_decomposition.py`)
shows the driver share is strongly **era-dependent** — 4% in 2018 rising to
60% in 2023 and back to 4% in 2026, with car variance varying ~20x across
seasons. The pooled figure is a row-weighted average dominated by the most
car-dominated seasons, so it summarises nothing. Fitting 2019-25 gives 35%;
2022-25 gives 45-49%. KSS also reverses the bias direction assumed in
`RESEARCH_BRIEF.md`: the driver share is **overstated** by ~2pp (noise bias
+2.1pp [+0.6, +4.4]), not understated. Quote per-era shares with KSS
intervals on the identified within-season basis; do not quote a single
number. That it "matched the paddock rule of thumb" was never evidence.

**Walk-forward OOS validation (`scripts/76`) — the anti-overfit test.**
Teammate H2H is car-free, so a driver's skill fit on *past seasons only*
should predict their *held-out future* teammate qualifying H2H. Pooled
across 2020-2026, the decomposition is a **weaker predictor** than the
production `avg_quali` pairwise model (OOS log-loss **0.664 vs 0.593**,
accuracy 0.629 vs 0.679) — an honest negative, exactly as expected for a
parsimonious one-skill-per-driver model with no recency or track
features. The decomposition's value is *interpretive* (who is the best
driver, car-adjusted), not predictive.

But there is a real twist: in the two **regulation-reset** years the
ranking flips — the stable career skill *beats* the feature-rich model
(2025: 0.517 vs 0.534; 2026: **0.694 vs 0.728**), because the reset
disrupts the recent-form features the pairwise model leans on while a
driver's long-run skill stays put. Stability wins under regime change —
which both corroborates §4.5.2 and points at a genuine (carefully
validated) use for the decomposition as a regime-robust complement,
*not* as a general-purpose predictor. We deliberately did **not** tune
the decomposition to beat the pairwise model in normal years — that would
be fitting to the test.

**Independent race-pace anchor (`scripts/77`).** To pin the car levels we
ran the *same* decomposition on field-relative **race** pace — a second,
largely-independent measurement — adding data, not parameters. Driver
skill agrees across quali and race (Pearson **r = 0.86**), with credible
archetype splits that validate the model: Pérez rates as a better racer
than qualifier (his well-known trait), Piastri and Alonso the reverse.
Car ratings agree even more tightly (**r = 0.93**), so they are robust,
not a qualifying artifact; triangulating the two correctly elevates
**McLaren to the top in 2025** (race pace tipped it). But 2023-24 still
over-credit Mercedes under *both* signals — confirming the bias is a
**structural identification limit**, not a data-source artifact: more
same-type data cannot fix it, so we report the triangulated rating with
per-team-season disagreement flags as honest uncertainty rather than
forcing a "correct" answer.

**Robustness sweep (`scripts/80`).** Refitting under 35 alternative
modelling choices (pole vs median reference, lap-validity cutoff
0.05–0.10, two shrinkage levels, three ridge strengths), the **driver
ranking barely moves**: Spearman vs baseline median **0.89** (min 0.80),
top-8 overlap median **7/8**. The ranking is a real signal, not an
artifact of any one choice. The sweep also probes the car bias, and the
honest result is that it is *not* a reference artifact: a **median**
reference (which does not anchor on the dominant team) lowers the
Mercedes-top-car count across 2023-25 from **2.9/3 → 1.6/3**, but
inspecting the actual orderings shows it merely *shuffles* the error
rather than fixing it — neither pole nor median recovers Red Bull's
crushing 2023 dominance (median even puts Ferrari top in 2023), because
Verstappen's large skill estimate absorbs Red Bull's car advantage. So the
car non-identifiability is robust to the reference choice — a deeper
structural limit, not a knob to tune. (The driver ranking is invariant to
all of this.)

**Cross-method check (`scripts/79`).** The car-adjusted overall rating
(quali+race composite) correlates **r = 0.78** with the project's
field-Elo and **r = 0.77** with Plackett-Luce — independent rating
machinery, *full-field* — so three methodologies substantially agree.
The full-field-minus-skill gap recovers Alonso as the most
car-handicapped driver (Δ −1.05, the classic elite-driver-in-midfield
case) and flags recent Mercedes/McLaren drivers as car-flattered.

**Predictive value (`scripts/83`) — is the rating useful for forecasting,
or purely interpretive?** Strict walk-forward, predicting *race finishing
order* on 99 held-out events (mean per-event Spearman ρ): the production
grid model leads at **0.578**, single full-field Elo **0.544**, the
decomposition's reconstructed pace (skill + last-known car) **0.525**, and
car-adjusted **skill alone 0.383**. Three honest readings: (1) the
decomposition does *not* beat the production model — as expected; (2)
reconstructing full-field pace it predicts finishing about as well as a
full-field Elo; (3) most tellingly, removing the car (skill alone) costs
~0.14 ρ, which *confirms the car-adjustment does real work* — the isolated
driver component is correctly a poor finishing predictor on its own (a
quick driver in a slow car finishes low). So the rating's value is
**interpretive** (cleanly separating driver from car), which we quantify
here rather than overclaim a forecasting edge it does not have.

**Car side — directional, with an honest non-identifiability caveat:** the
model correctly puts Ferrari top in 2022, but over-credits Mercedes as
the fastest car in 2023-2026 (Red Bull dominated 2023, McLaren 2024-25).
This is the *classic driver-car non-identifiability*: for a team with a
stable strong lineup, "great car + average drivers" and "average car +
great drivers" fit the same grid equally well — only driver moves break
the tie, and the available moves don't fully overcome the prior for
Mercedes. It is a property of the identification problem, not a bug
(confirmed invariant to the regularisation sweep). Pinning absolute car
levels needs an extra anchor — a race-pace cross-check or a stronger
cross-team-move likelihood — which is the natural next step. The
**driver ranking**, the actual deliverable, does not depend on it.

---

## 5 · Novel contributions

These are the specific architectural choices that distinguish this project from standard sports-prediction pipelines:

1. **Symmetry-invariant pairwise modelling**: A forced binary teammate-H2H framing that enforces `p(a>b)+p(b>a)=1` exactly. The invariant is tested after every pipeline run (241+ files). Violations would expose latent non-antisymmetric features; catching them is how the 2019-2024 data extension surfaced four latent feature bugs (`elo_match_total_pre`, `log_prior_hist_total`, `is_wet_event`, `is_cold_start`).
2. **Plackett-Luce holistic Elo** as input feature (script 48): each event's full finishing order updates every driver's skill. Improved grid winner hit rate from 44.1% → 47.2% and reduced race ensemble ECE by 11%.
3. **Post-hoc tree symmetrisation**: `p_sym = 0.5 * (p(x) + (1 - p(-x)))` makes GBM satisfy the pairwise invariant at predict time without restricting the model class.
4. **Per-axis driver skill × per-event demand**: decomposes each driver's speed into S1/S2/S3 components relative to field median, then interacts with each event's sector-time-share demand. Drove race log-loss from 0.63805 → 0.63564.
5. **Simple averaging beats learned stacking at small sample**: a 5-way equal-weight probability average outperformed 5-way logit-stack on both log-loss AND Brier, achieving the first FDR-significant improvements in the project. Lesson: when each training fold has only a few hundred rows, stack-weight estimation noise can dominate stack-weight benefit.
6. **Honest negative-result logging**: sector features, compound decomposition, tire-degradation slopes, racecraft (lap-by-lap defense), and weather-conditional features were all tested and documented as **not** improving the model at our sample size. Each negative result is a memory file.

---

## 6 · What's under construction (ship in 4 weeks)

Per [PLAN_SHIP_IN_4_WEEKS.md](PLAN_SHIP_IN_4_WEEKS.md):

### Week 1 (in progress)
- **2025 OOS download** (currently running, round 19/24 at time of writing) — models have NEVER seen 2025 events; their performance on 2025 is the single best test of generalization. This is a true holdout, impossible to accidentally leak.
- **Phase 6 integrated generative model** — Bayesian joint fit of `driver_skill × car_perf × track_demand × weather` with uncertainty quantification

### Week 2
- **Betting-market benchmark** — scrape historical Pinnacle / Betfair F1 H2H odds, compute market log-loss on the same outcomes. Compare to our model. If we beat the market (net of bookmaker margin), that's provable quantitative alpha.
- **Kelly-stake simulator** — given model probabilities + market prices, simulate optimal-stake bankroll over 2023-2024. Report Sharpe, max drawdown, ROI.

### Week 3
- **Live prediction module** — `python scripts/46_forecast.py predict 2025 24` for a post-event accuracy audit, or `predict-next` for the upcoming weekend.
- **Optional**: FastAPI JSON endpoint + Streamlit dashboard. Clean entry points via `pyproject.toml`.

### Week 4
- **Technical writeup** — README with methodology, reproduce instructions, ablations.
- **Portfolio PDF** — one-page recruiter-friendly summary with headline numbers + significance tests.
- **Tag `v1.0`** — pinned dependencies, `scripts/run_full_pipeline.sh` as regression test.

---

## 7 · Limitations & honest caveats

- **Sample size**: ~140 events × ~8 team-pairs = ~1140 race pairs. This is the binding constraint on detecting small log-loss differences via DM tests. Adding 2025 brings us to ~1400 — helps but doesn't make it easy.
- **Irreducible noise**: ~22% per-driver DNF rate in our data means ~40% of events have at least one teammate DNF. When a DNF happens, the outcome is noise-dominated from a pace-prediction standpoint. Theoretical race log-loss floor is probably 0.55-0.58; we're at 0.636 — there's ~0.08 of gap to close, most of which may be irreducible.
- **Driver-car entanglement**: we cannot cleanly separate driver skill from car performance. Per-axis skill ratings assume teams have roughly stable performance within a season, which breaks down during mid-season upgrades or driver swaps.
- **Dominance-era sensitivity**: 2023 Verstappen-dominance year inflates winner-hit metrics. Per-season breakdowns are shown to make this transparent; a fair "what's the model actually seeing" number is the 37% 2018-22 & 2024 average.
- **No market comparison yet**: "better than random" and "better than baselines" are established; "better than the implied probabilities from betting markets" is not. That's Week 2 work.
- **Negative results cost**: ~8 hours of this project's time went into feature families (sectors, compounds, degradation, racecraft) that did not lift the SOTA. These are documented as learnings rather than hidden.

---

## 8 · Reproducibility

```bash
# one-command full pipeline from scratch
bash scripts/run_full_pipeline.sh

# model summary (auto-generated)
cat data/processed/SUMMARY.md

# specific event prediction
python scripts/46_forecast.py grid 2024 24   # Abu Dhabi 2024
python scripts/46_forecast.py race 2024 24   # pairwise H2H

# symmetry regression test
python scripts/test_pairwise_symmetry.py
```

All walk-forward splits, seeds, and hyper-parameters are deterministic. Running the pipeline end-to-end on a fresh checkout produces the same 241+ prediction files to bit-level.

---

## 9 · References / prior art

- Plackett-Luce ranking model: Plackett (1975), Luce (1959). Applied to sports in, e.g., Stern (1990), Gumbel-distributed performance rankings.
- Diebold-Mariano: Diebold & Mariano (1995). HLN correction: Harvey-Leybourne-Newbold (1997).
- Benjamini-Hochberg FDR: Benjamini & Hochberg (1995).
- Brier decomposition: Murphy (1973).
- Conformal prediction: Vovk, Gammerman & Shafer (2005). Used in script 32 for calibrated prediction sets.
- FastF1: public Python library for F1 timing / telemetry, backed by the official F1 live-timing feed (2018+) and Ergast (historical results).

---

_This document auto-regenerates the headline numbers from `data/processed/bootstrap_ci.csv`, `calibration_metrics.csv`, `dm_test_results.csv`, and `grid_summary.csv`, which are produced by the canonical pipeline run. Point-estimates quoted here are frozen at 2026-04-23; CIs and significance tests may shift as 2025 data is integrated._
