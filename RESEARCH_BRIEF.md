# Research Brief — Methods for an Absolute F1 Driver Rating

_Produced by a parallel literature-research effort against `PLAN.md`, `REPORT.md`,
`RATINGS_FINAL.md` and `DRIVER_AXES.md`. Every empirical number in §2 was computed
directly from this repository's own data during the research phase and is
reproducible. Citations were checked for existence by an adversarial pass;
anything that could not be confirmed is marked or dropped._

---

## 0. Coverage and status — read this first

This brief is **partial by area**, and the gaps are stated rather than hidden.

| Area | Topic | Researchers | Section |
|---|---|---|---|
| **A** | Two-way fixed effects, AKM, identifiability | 8 / 8 | **complete** |
| **B** | Item Response Theory, latent ability | 5 / 5 | **complete** |
| **C** | Expected-vs-actual (xG-style) models | 6 / 6 | **complete** |
| D | Individual-vs-team (RAPM, WOWY, WAR) | 2 / 6 | pending |
| E | Psychometrics: validating a trait | 0 / 5 | pending |
| F | Hierarchical / empirical-Bayes shrinkage | 0 / 4 | pending |
| G | Motorsport-specific literature | 0 / 5 | pending |
| H | Telemetry / driving-technique measurement | 0 / 4 | pending |
| I | Causal inference and selection | 0 / 4 | pending |
| J | Ceiling / irreducible-noise estimation | 0 / 3 | pending |

Area A was the designated high-priority area and is the one that answers the
central question, so the partial state is the least damaging one available.
Areas D–J remain to be run.

**Confidence labels used throughout:** *verified* = recomputed from repo data in
this session; *literature* = supported by a citation confirmed to exist;
*inferred* = an interpretation conditional on stated assumptions, not an empirical
finding; *unverified* = asserted by a reviewer and not independently confirmed.

**Correction record — 2026-09-11.** The ceiling audit and graph-rank recomputation
overturned parts of the original reasoning in §§1–3 and their later repetitions.
Dated notes below identify the superseded claims and evidence; earlier numerical
estimates not independently reproduced in this correction remain explicitly marked.

---

## 1. Executive summary — the highest-value methods to adopt

**1. The car-exact teammate-gap Laplacian, with effective-resistance standard
errors.** *(Area A — adopt.)* This is the single biggest win available and it is
milliseconds of dense linear algebra. Differencing within (team-season × event)
cancels the car non-parametrically; the resulting weighted graph Laplacian `L`
gives both the rating `θ̂ = L⁺B'g` and an **exact** standard error for every one
of the 946 driver contrasts, `Var(θ̂ₐ − θ̂_b) = σ_g²·R_ab`. It replaces Elo,
which supplies no covariance matrix at all, and it directly produces the
"identifiability map" `PLAN.md` §3 asks for.

**2. The cycle-closure test, to replace the n=23 first-meeting test.**
*(Areas A and B — adopt.)* Transitivity — the assumption under every cross-team
number in `RATINGS_FINAL.md` — is directly testable on cycles in the comparison
graph. *(verified; corrected 2026-09-11)* The pooled car-exact graph has
**22 cycle-space dimensions = 65 − 44 + 1**, not the original ~22–36 range.
The 36 came from 79 pairs sharing a team-season, including pairs that never met
at an event (§2.2). Recomputed from the same-event edges: triangles and four-cycles
span only **16 of 22 dimensions**. Use a full-rank cycle-space basis and its full
covariance, or the equivalent weighted projection; summing short-cycle closures
both leaves six dimensions untested and ignores dependence. A chi-square reference
requires additional noise assumptions (Area B, E3). This diagnostic complements
causal transfer validation; its dimension alone does not establish better power.
The n=23 test's Wilson interval [33.0%, 70.8%] contains both 50% and the
**57.37% prefix-design benchmark** (§3); the original 63.2% comparison used
the wrong estimator/design.

**3. Robust empirical-Bayes intervals and simultaneous rank confidence sets.**
*(Area A — adopt.)* The block bootstrap in `RATINGS_FINAL.md` cannot resample
network structure, which is where cross-team uncertainty actually lives. Ranking
shrunken estimates without a simultaneous correction is a known error.

**4. The KSS leave-out correction on the variance decomposition.** *(Areas A and
B — adapt, with a hard caveat.)* The published car ≈ 74–80% / driver ≈ 20–26%
split is exactly the quantity limited-mobility bias distorts. **But** run the KSS
pruning algorithm on the real spell list *before* committing: the leave-one-out
connected set may be far smaller than the observed graph.

**5. A falsification battery as a precondition, not an option.** *(Area A —
adopt.)* Permute driver labels within team-season pairs (Jarosiewicz–Ross) and
fit the whole pipeline to a no-skill placebo outcome (Bitler et al.). Both
literatures show standard fixed-effect machinery recovering large "effects" from
noise. Nothing cross-team should be published before these pass.

---

## 2. Empirical diagnostics computed for this brief

These were measured from the repo's own data and each is reproducible. Several
correct statements currently in `PLAN.md` / `REPORT.md`.

### 2.1 The final mobility graph is fully connected — prospective graphs need separate checks

*(verified)*

| Quantity | Value |
|---|---|
| Drivers / teams / team-seasons / events | 44 / 21 / 92 / 180 |
| Driver-event observations | 3,354 |
| Driver × team-season spells | 203 (median 19–20 events) |
| Movers / team changes / mid-season switches | 25 / 53 / 8 |
| Connected components, firm = team | **1** (44 drivers, 21 teams) |
| Connected components, firm = team-season | **1** (44 drivers, 92 firms) |

`PLAN.md` §3 proposes fitting "restricted to the move graph's largest connected
component". **On the final full-sample graph**, this is 100% of drivers under
both firm definitions. All 946 driver contrasts are formally identified on one
scale under the model; `rank(L) = 43` as required.

*(verified; second correction — 2026-09-11)* The original heading “identification
was never the problem” conflated final-sample and prediction-time connectivity.
Rebuilding the same-event teammate graph using only events strictly before each
of the 23 transfer predictions leaves **9/23 contrasts across disconnected
components** (§3). Those Laplacian contrasts are not estimable at that time.
Separate normalisations of disconnected components do not identify their relative
levels. Final-graph connectivity cannot justify a historical prediction.

### 2.2 The car-exact graph has 65 edges, not 79 — and it is well-conditioned

*(verified)* Seventy-nine driver pairs shared a team-season, but only **65 were
ever teammates at the same event**. The 14 differences (RUS/HAM 2020, BEA/SAI
2024, LAW/RIC 2025, …) are substitutions, and under a car-exact rule they carry
no information. Every distance-based statement in `PLAN.md` §3 needs recomputing
on the 65-edge graph.

| Diagnostic | Value |
|---|---|
| Nodes / edges / connected | 44 / 65 / yes |
| `rank(L)` | 43 ✓ |
| Bridges (car-exact graph) | 17 |
| λ₂ (normalised Laplacian) | 0.0678 |
| Median driver VIF | 1.66 |
| **Median cross-team contrast SE** | **0.185 s** |
| Cross-team SE range (min / p90 / max) | 0.061 / ~0.34 / 0.780 s |
| Median contrast reliability | **≈ 0.76** |
| Foster identity Σκ_s = n−1 | **43.0000** ✓ |

*(Scope correction — 2026-09-11, prefix-design audit in §3)* These are
**full-sample static diagnostics**. The 0.185 s median SE is not the median for
the 23 historical prediction dates: among their 14 estimable contrasts, the
prefix-graph median is **0.21420 s**; the other nine are disconnected.

Against a true skill-gap SD of 0.328 s, the typical cross-team comparison is
**not** hopeless. This overturns the pessimistic reading — cross-team comparison
is estimable and honestly quantifiable, pair by pair.

### 2.3 The predictability ceiling is derived incorrectly

*(verified; corrected 2026-09-11)* `scripts/121_predictability_ceiling.py:90–92`
computes `Σ_p w_p·Φ(|mean_p|/σ)`, evaluating at the **observed** pair mean as if
it were the true gap. Correcting the between-pair variance at line 79 does not
correct these inputs. The independent audit reproduced 1,652 observations over
97 pair-seasons, σ = 0.6204274 s and τ = 0.3281885 s.

The original **+1.33 pp** bias claim is superseded by the assumption-specific
calculations below. Its convexity justification was also wrong: `Φ(|g|/σ)` is
concave on either side of zero, with a cusp at zero, not globally convex.
Upward bias is demonstrated under the specified simulation models; neither its
size nor its direction for every possible true-gap distribution follows from
the plug-in form alone.

| Estimate | Value |
|---|---|
| [A] Plug-in estimate, reproduced | 67.11834% |
| [B] Centered Gaussian-gap/common-Gaussian-noise benchmark | 65.48754% |
| [C] EB-shrunk plug-in estimate from original research; *unverified* in this correction | 64.63% |
| [D] Posterior-integrated estimate from original research; *unverified* in this correction | 65.74% |
| [E1] Centered Gaussian random-effects bootstrap bias, 50,000 draws | **+1.27719 pp**, Monte Carlo SE 0.00355 pp |
| [E2] Same Gaussian gap model, fixed σ: exact expected plug-in bias | **+1.27133 pp** |
| [E3] Gaussian-noise bootstrap fixing true gaps at observed pair means | **+1.02606 pp**, Monte Carlo SE 0.00340 pp |
| [F] Retrospective half-sample classifier, no Gaussian assumption | 68.03874% |
| [G] Leave-one-out empirical classifier | **1,161/1,652 = 70.27845%** |

*(verified)* The non-normality is in the **within-pair residuals**: excess
kurtosis **3.339**, nominal normality-test p = 2.99e−32. Residual dependence makes
that p-value approximate. Observed pair means instead have excess kurtosis
**−0.368**, p = **0.319**; their normality is not rejected, and the shape of the
latent true-gap distribution is not established. This overturns the original
assertion that the true gaps were demonstrably heavy-tailed.

*(inferred; corrected 2026-09-11)* The original argument that [G] exceeding [B]
is **impossible under a valid ceiling is refuted**. A finite-sample accuracy can
exceed an expected-accuracy bound through sampling. Moreover, [G] excludes the
target event but uses later events in the same season and overlapping training
sets (`scripts/121:126–129`); it is retrospective, not walk-forward validation.
[B] also adds a centered Gaussian distribution for true gaps. Neither score is
a distribution-free ceiling for predictors using event-specific information.

**“The task is saturated” still does not follow.** Sampling bias, the unsupported
common-Gaussian noise model, and the restricted information set prevent [A] or
[B] from establishing a general ceiling. The current script's own branch selects
“Some headroom remains” (`scripts/121:134–151`), but its retrospective comparison
does not quantify exploitable causal headroom either. A defensible estimate must
specify the prediction information available before an event, its assumptions
and uncertainty; if those do not identify a useful bound, report headroom as
unknown rather than force a number.

The closed form worth keeping, **conditional on centered Gaussian gaps and
independent common-variance Gaussian event noise**, is
`P(correct) = ½ + arcsin(√ICC)/π = ½ + arctan(τ/σ)/π`.

### 2.4 The ICC has no interval, and the derived ceiling inherits that

*(verified)* ICC = 0.219 is published as a bare point estimate. An approximate
95% interval is **[0.158, 0.279]**, which maps to **[63.0%, 67.7%]** under the
Gaussian formula. *(Clarification — 2026-09-11, §2.3 audit)* That transformation
does not provide an interval for a distribution-free empirical ceiling; the
original ICC interval itself was not independently re-audited in this correction.

### 2.5 The n=23 transfer test is underpowered, not decisive

*(verified)* Against the project's own headline effect (68.3%), a one-sided
binomial test at n=23 has **54.8% power**; n ≈ 49 is needed for 80% against a 50%
null, and far more against the ~65% persistence baseline. Observed was 12/23.

| True accuracy | Power at n=23 |
|---|---|
| 0.600 | 23.7% |
| 0.650 | 41.4% |
| 0.683 | 54.8% |
| 0.750 | 80.4% |

`RATINGS_FINAL.md` states the no-transfer conclusion more strongly than the data
supports; `REPORT.md` §2 hedges it correctly. Align the two.

### 2.6 Attenuation checks — one negative survives, one does not

*(verified)*

- **Consistency vs pace survives.** `r = −0.06` disattenuates to **−0.082** using
  the project's own reliabilities (0.85, 0.63). "Style, not quality" is correct
  as stated. No change needed.
- **The circuit-identity null does not.** `r = −0.027` has a 95% CI covering
  +0.2 to +0.4 at plausible n. What is established is "no *large* effect", not
  "no effect". The correct instrument is an equivalence test (TOST) against a
  smallest effect of interest.
- **State the attenuation ceiling.** A single-event trait (ICC 0.219) can
  correlate at most **|r| = 0.37** with pace even if the constructs are
  identical. Every single-event null needs this stated.

---

## 3. The cross-team question — the direct answer

**Yes, there is a defensible route, and the obstacle is not the one expected.**

Cross-team contrasts are identified on the **final full-sample graph** (§2.1),
whose static diagnostics (§2.2) give median SE 0.185–0.194 s and median
reliability ≈ 0.74–0.76. These are not prospective connectivity guarantees. The deliverable
is the pair *(point estimate, effective-resistance interval)*, reported in an
interpretable currency — `n_eff(a,b) = 2/R_ab`, i.e. *"this cross-team comparison
carries as much information as N direct head-to-head races."*

What is **not** defensible is a cross-team *ordering* presented as validated.

**The original 63.2%-versus-52.2% comparison was not commensurable.**
*(verified; second correction — 2026-09-11)* The first correction withdrew
“not at noise” and left estimator/design comparability unresolved. The subsequent
independent design audit, independently reproduced here using the same-event rows and
cached pre-event speed Elo, establishes two mismatches:

- **Estimator:** 63.2% came from the proposed least-squares Laplacian
  `theta_hat = L^+ B'g`; **12/23** was produced by the shipped fixed-K logistic
  speed Elo (`src/ratings/elo.py`, `scripts/94_build_speed_elo.py`). The original
  transfer statistic was not a Laplacian evaluation. A new exploratory Laplacian
  implementation now exists in `scripts/129_cycle_closure_test.py`; it does not
  retroactively change which estimator produced those 23 predictions.
- **Design:** 63.2% used the **static full-sample median SE 0.185 s**. The
  observations were predictions on **expanding, strictly prior-event graphs**.
  At their prediction dates, only **14/23 contrasts were connected**, with median
  SE **0.21420 s**; the remaining **9/23 were not estimable** under the Laplacian.

The nine disconnected cases are LEC|VET, PER|STR and HUL|RIC (2019 R1);
OCO|RIC (2020 R1); BOT|RUS (2020 R16); ALO|OCO, STR|VET and LEC|SAI
(2021 R1); and HUL|MAG (2023 R1).

Re-evaluating the brief's own Gaussian formula **row by row** using σ =
0.6204274 s, τ = 0.3281885 s and the prefix-graph SEs gives:

| Prediction-time graph | n | Elo correct | Observed accuracy | Formula benchmark |
|---|---:|---:|---:|---:|
| Connected contrast | 14 | 8 | 57.14% | 62.106% |
| Disconnected contrast | 9 | 4 | 44.44% | 50.000%* |
| **All transfer rows** | **23** | **12** | **52.174%** | **57.369%** |

\*The 50% value is a **symmetric no-information convention**, equivalently the
formula's infinite-uncertainty limit, not an estimable Laplacian contrast or a
calibrated forecast learned across components. Elo can still emit a numerical
prediction, but the disconnected graph does not identify a relative level.

*(inferred)* The apparent shortfall is therefore **5.195 percentage points
(about 5.2pp) on 23 draws**, not 11pp; approximately half the original gap came
from applying the wrong graph/design benchmark. This corrects the design, not
the remaining estimator mismatch: **57.37% is still a conditional Laplacian-model
benchmark, not the demonstrated expected accuracy of fixed-K Elo**. The Wilson
interval **[33.0%, 70.8%] contains 57.37%**. Section 2.5's 54.8% power is against
68.3%, not this lower benchmark. **Additivity failure and endogenous mobility
remain untested explanations for this shortfall, not established causes.**

**Negative findings retained.** *(verified)* The outcome axis matches: σ =
0.620 s was estimated from same-car teammate qualifying gaps (`scripts/121:55–77`),
so no missing cross-car noise term explains the comparison. The 12/23 count and
the connected/disconnected split reproduce exactly; the defect was its benchmark,
not that measurement. *(unverified here; reported by the 2026-09-11 independent audit)*
The transfer-pair gap SD is 0.366 s, with a reported 95% interval containing
0.328 s. That supplies no evidence for the proposed gap-scale mismatch, but
does not establish equivalence or prove absence of population bias.

As a separate identification and selection concern, Crippa (2025) shows the driver × car complementarity term is
identified only within four-cycles of the matching network. There are 27 such
cycles, but **15 of 23 rebrand-merged four-cycle pairs run through the Red Bull
senior/junior ladder**, where promotion and demotion are explicitly
performance-contingent. The parameter is technically identified and
substantively poisoned.

---

## 4. What this project is currently doing wrong

Ordered by severity. Sources: §2 (verified) and Areas A–C (literature).

1. **Ranking shrunken estimates without simultaneous inference.**
   `RATINGS_FINAL.md` publishes an ordering where only 1 of 11 adjacent pairs is
   separable. The literature answer is simultaneous rank confidence sets, not a
   ranked table with a caveat.
2. **The ceiling is not established** (§2.3; corrected 2026-09-11): the observed-mean
   plug-in is biased under the audited models and the common-Gaussian residual
   assumption is unsupported. Saturation does not follow; LOO exceeding an
   expected benchmark is not itself a contradiction.
3. **Elo is the wrong engine for the rating goal.** It is an online stochastic
   approximation with no covariance matrix, and its ordering across weakly
   connected comparisons has no principled meaning. The Laplacian estimator is
   the same model fitted properly, and it yields exact contrast SEs.
4. **Treating underpowered nulls as evidence of absence** — the n=23 transfer
   test (§2.5), the circuit-identity null (§2.6), the 1-of-31 wet result. None
   reports power or an equivalence test.
5. **Quoting the 74–80% / 20–26% variance split as settled.** It is the exact
   quantity limited-mobility bias distorts, and it needs the KSS correction.
6. **Citing the 86% / 88% F1 literature as corroboration of it.** Bell et al.
   (2016) and van Kesteren & Bergkamp (2023) use rank and points outcomes, which
   *mechanically* compress the driver share. Not corroboration.
7. **Building the mobility graph from shared team-seasons rather than same-event
   teammate pairs** (§2.2) — 79 edges where the car-exact rule permits 65.
8. **`in_drs_window` is degenerate on the engagement table.** `PLAN.md` §4 lists
   DRS availability as a situation feature for the expected-defence model, but
   `src/features/position_detail.py:159-160` derives both `in_drs_window` and
   `under_pressure` from the same `PROXIMITY_SEC = 1.0` used to *define* an
   engagement. On those rows the feature carries no information. *(mechanism
   verified; the exact lap count is unverified)*
9. **The trait gate's discriminant test is mis-specified.** "Teammate r < 0.35"
   is not a discriminant-validity test in the psychometric sense. Area E will
   settle the correct form; treat the current threshold as provisional.

---

## 5. Per-area findings

## A. Two-Way Fixed Effects and Identifiability (AKM)

_Verdict: **MIXED**_

### State of the art

The driver-versus-car problem is formally the worker-firm problem of Abowd, Kramarz & Margolis (1999): an outcome is written as an additive sum of a person effect, a firm effect and noise, and the two sets of effects are separated only by people who move between firms. Everything since has been about what that separation actually costs.

Four results define the current frontier. (1) **Identification is a graph property**: within a connected component of the worker-firm graph, all *contrasts* of person effects are estimable, and levels are not — an estimable-function statement that is the same theorem the least-squares ranking literature derives from the Laplacian pseudoinverse (Csató 2015). (2) **Connectedness is necessary but says nothing about precision.** Jochmans & Weidner (2019) formalise how network structure — not connectedness — governs the accuracy of two-way fixed-effect estimation and the validity of asymptotic inference. Hendrickx, Olshevsky & Saligrama (2019) sharpen this for pairwise comparisons: the governing quantity is the *effective resistance* of the comparison graph, and they give a matching minimax lower bound. (3) **Plug-in variance decompositions are biased when mobility is thin.** Andrews, Gill, Schank & Upward (2008) named this "limited mobility bias"; Kline, Saggio & Sølvsten (2020, hereafter KSS) give the leave-out correction that is unbiased under unrestricted heteroskedasticity. (4) **Additivity is the assumption nobody can test cheaply.** Crippa (2025) shows an identification trade-off between the flexibility of the interaction function and the density of the matching network; even the one-parameter (Tukey) complementarity model is identified only by variation *within four-cycles* of the observed matching network. Jackson (2010/2013), using teacher output rather than wages, finds match quality "explains away a quarter of, and has two-thirds the explanatory power of, teacher quality."

The methodological critique literature is genuinely three-way and should not be flattened. Bertrand & Schoar (2003) established the mover-dummy design outside labour. Fee, Hadlock & Pierce (2013) find *no* abnormal policy variability after exogenous CEO departures but abnormally *large* changes after endogenous ones — which they read as causal style that the board anticipated, i.e. performance-contingent turnover makes selection *informative*, not merely contaminating. Jarosiewicz & Ross (2023) is the damaging one: they replicate Bertrand-Schoar, find weaker effects, then randomise manager spells across firms and get placebo effects "generally as strong" as the real data. Bitler et al. (2021) is the same warning in education — standard value-added machinery applied to student *height* recovers teacher effects with SD nearly as large as for maths and reading, though their own leading explanation is classroom-level idiosyncratic variation rather than a failure of the FE machinery as such.

F1-specific precedents exist and all three make the same omission. Bell et al. (2016) report an ~86% constructor share on standardised race points 1950-2014; van Kesteren & Bergkamp (2023) report an 88% constructor share (sigma_c 1.63 [1.14, 2.27], sigma_d 0.54 [0.35, 0.76] — 89% credible intervals, not 95%) on finishing rank 2014-2021 with 590 DNFs dropped; Phillips (2014) ranks drivers all-time on adjusted scoring rates and does compare model predictions to 2010-2013 lap-time data. None validates a cross-team *ordering* out of sample. Note that 86% and 88% are **not** corroboration of this project's 74-80%: rank and points outcomes mechanically compress the driver share, because a car half a second clear wins regardless of driver.

### The estimator(s)

**E1 — Car-exact teammate-gap Laplacian (the specification to build).** Difference within (team-season × event) cells so the car cancels non-parametrically. For every event `e` where drivers `a` and `b` are teammates:

```
g_{a,b,e} = y_{a,e} - y_{b,e} = theta_a - theta_b + u_{a,b,e},   u ~ (0, sigma_g^2)
```

`y_{d,e}` = driver d's pace at event e (seconds); `theta_d` = driver d's skill effect (seconds, lower = faster); `sigma_g` = SD of the teammate-gap event noise = **0.620 s** (measured). Stack as `g = B theta + u`, row of `B` = `(e_a - e_b)'`, `e_a` the a-th basis vector in R^44. Then

```
L = B'B = SUM_{a<b} m_ab (e_a - e_b)(e_a - e_b)'      (weighted graph Laplacian)
theta_hat = L^+ B' g                                   (min-norm; imposes SUM_d theta_hat_d = 0)
Var(theta_hat_a - theta_hat_b) = sigma_g^2 * R_ab,     R_ab = (e_a-e_b)' L^+ (e_a-e_b)
```

`m_ab` = number of events a and b were teammates; `L^+` = Moore-Penrose pseudoinverse; `R_ab` = effective resistance. For cells with 3+ drivers use `L_gen = SUM_{(j,e)} [ I_{S_je} - (1/k_je) 1 1' ]` and `sigma_eps^2 = sigma_g^2 / 2`. Report `n_eff(a,b) = 2 / R_ab`, calibrated so a pair connected only by T shared teammate events has `n_eff = T` exactly. Implementation: `numpy.linalg.pinv(L)`; `R = diag(Lp)[:,None] + diag(Lp)[None,:] - 2*Lp`. Unit test: `rank(L) == 43`. Milliseconds.

**E2 — Spell leverage and the identification budget.** For edge s with weight `w_s = m_s`, `kappa_s = w_s * R_{ab}` is exactly the diagonal of the hat matrix, and `SUM_s kappa_s = n - 1 = 43` (Foster's identity — a strong correctness test). `kappa_s = 1` iff s is a bridge. Report the inverse-Herfindahl `1 / SUM_s (kappa_s/43)^2` as the honest replacement for "we have 1,622 comparisons". Cross-check bridges against `networkx.bridges`.

**E3 — Leave-out SE for a single contrast (KSS without pruning).** Target `th_v = v'b` with `v = e_{alpha_A} - e_{alpha_B}`. Then

```
w_i = v' S^+ x_i ;   V_hat = SUM_i w_i^2 * s2_hat_i ;   s2_hat_i = y_i * ehat_i / (1 - P_ii)
if P_ii >= 0.99:  s2_hat_i <- (y_i - ybar)^2          [conservative substitution]
CI: th_hat_v +/- 1.96*sqrt(V_hat)
```

`S = X'X`, `P_ii` = observation leverage, `ehat_i` = residual. This is a **rank-1** target, so it requires only that each `s2_hat_i` be defined — it does *not* require the leave-out connected set, and inference is asymptotically normal. The degradation rule is taken from Sølvsten's `manyRegressors::LOvcov` (software; not independently verified this session).

**E4 — Robust empirical-Bayes intervals (Armstrong, Kolesár & Plagborg-Møller 2022).** `tau_hat^2 = max(0, (1/44) SUM_d [(theta_hat_d - mu_hat)^2 - s_d^2])`; `w_hat_d = tau_hat^2/(tau_hat^2 + s_d^2)`; `theta_til_d = mu_hat + w_hat_d (theta_hat_d - mu_hat)`; interval `theta_til_d +/- cva_{0.95}(s_d^2/tau_hat^2) * w_hat_d * s_d`, where `cva` is AKP's critical value (a one-dimensional LP over two-point distributions). Reference implementation: R package `ebci`. This makes no Normality assumption on the true effects — the point, given one large outlier at the top of the F1 distribution.

**E5 — Over-identification test for additivity.** The saturated model gives one effect per spell; AKM restricts `m_{(d,c)} = a_d + p_c`. The number of restrictions is the circuit rank, `#spells - #drivers - #firms + #components`. Test as an over-dispersion chi-squared against the event-level noise floor: `Q = (SUM_g n_g rbar_g^2) / sigmahat_eps^2 ~ chi^2_df`, `rbar_g` = spell-mean residual. Separate match effects from drift with a split-spell (odd/even) reliability check against the project's existing r > 0.50 gate.

**E6 — Forecast-coefficient transfer test (Chetty-Friedman-Rockoff analogue).** For each seat change with a stayer P present in both seasons: `D_j = [ybar_{Z,j,s+1} - ybar_{X,j,s}] - [ybar_{P,j,s+1} - ybar_{P,j,s}]`; predictor `S_j = thetahat^{(-j)}_Z - thetahat^{(-j)}_X` refit excluding **all** observations at team j. Regress `D_j = lambda_0 + lambda S_j + u_j`. `lambda = 1` means ratings transfer unbiased; `lambda = 0` means no cross-team information. Mandatory: split-sample IV (build `S^A` from odd events, `S^B` from even, 2SLS) to undo attenuation; and a Rothstein-style pre-period falsification with `D_j` replaced by team j's own pace change from s-1 to s.

**E7 — Falsification battery (mandatory, not optional).** Permute driver labels within team-season pairs and re-run the whole pipeline (Jarosiewicz-Ross); fit the same machinery to a placebo outcome with no skill content (Bitler et al.). Report both alongside any cross-team rating.

Software: `pytwoway` (Python; `FEEstimator` with `he=True` gives KSS), `bipartitepandas` (connectedness menu), `LeaveOutKSS` v0.1.0 (CRAN, Moghani 2026 — includes `rsquared_comp()`, a ready-made saturated-vs-additive comparison), `lfe` (R, estimable functions), `ebci` (R).

### Data requirements

I computed the real graph this session from `data/processed/avg_quali_best_preds.csv` (2018-2026, 174 events, 3,244 rows → **1,622** unique teammate-event pairs after de-duplicating the symmetric (a,b)/(b,a) rows).

| Quantity | This project | Comment |
|---|---|---|
| Drivers / teammate edges | 44 / **65** | Not 79. Seventy-nine pairs shared a *team-season*; only 65 were teammates at an *event*. Under the car-exact rule the other 14 (e.g. RUS/HAM 2020) carry zero information. |
| Edge weights m_ab | min 1, p25 9, median 20, mean 25.0, max 82; 10 edges with m ≤ 3 | ~20 replicate comparisons per edge is *high* by comparison-graph standards. |
| Circuit rank (driver graph) | 65 − 44 + 1 = **22** | Not 36. |
| Bridges | **17 of 65 edges**, kappa = 1 | Consume 17 of the 43 units of identification budget (40%). Foster check passed: SUM kappa = 43.0000. |
| Effective independent comparisons | **53.1** (inverse Herfindahl) | vs 1,622 nominal. |
| lambda_2, normalised Laplacian | **0.0666** | Jochmans-Weidner's teacher graph is reported at 0.0039 and their occupation graph at 0.3289 (numbers from the source research, not independently verified). F1 sits an order of magnitude *better* than the hard case. |
| Variance inflation VIF_i = (S^+)_ii | median **1.66**, mean 2.06, p90 3.45, max 4.82 | JW's teacher-graph mean is reported at 2.5. F1 is better conditioned. |
| n_eff over all 946 driver pairs | min 1.26, p10 7.0, **median 20.5**, max 202 | |
| SE of a driver-pair contrast (sigma_g = 0.620) | direct pairs median **0.110 s**; indirect median **0.197 s**, p90 0.340 s, max 0.781 s | |
| Reliability tau²/(tau²+SE²), tau = 0.328 s | median **0.741** | |
| Pairs resolvable at 95% | 0/946 at 0.10 s; **56/946 (6%)** at 0.20 s | A direct pair needs T = 295 shared events to resolve 0.10 s, 74 to resolve 0.20 s. |
| Four-cycles, firm = constructor | **27 cycles over 16 driver pairs** | Rebrand-merged: 27 cycles over 23 pairs, of which **15 pairs are the Red Bull senior/junior ladder**. |

### Known failure modes

**1. The old transfer comparison used the wrong estimator and graph design.** *(verified/inferred; second correction — 2026-09-11, §3)* The original **63.2%** applied a Laplacian-model formula at a static full-sample median SE to **12/23 fixed-K Elo predictions on expanding graphs**. Estimator/design mismatch is now established, not merely possible. The prefix-graph calculation gives **57.37%**, including a symmetric 50% no-information convention for nine disconnected contrasts, against **52.17% observed**: a **5.2pp** shortfall. Its Wilson interval contains the revised benchmark. The formula's 65.5% zero-estimation-error limit remains Gaussian-model-dependent (§2.3). The original claim that arithmetic proved additivity was the binding constraint is withdrawn; this comparison establishes neither additivity failure nor endogenous mobility.

**2. Four-cycles are contaminated, not absent.** Crippa's condition is met (27 cycles), so the one-parameter complementarity model is nominally identified. But 15 of 23 rebrand-merged pairs run through Red Bull's promotion/demotion ladder, where the seat move is *caused by* the driver's realised form. That is the exact configuration in which Fee-Hadlock-Pierce say the selection is informative and Rothstein says the quasi-experiment is invalid. A complementarity estimate identified almost entirely off Red Bull promotions is not a complementarity estimate.

**3. The mover event study has no power.** With 53 moves and 8 mid-season switches, the Card-Heining-Kline origin × destination quartile design has ~3 moves per cell. It will return noise. Report the cell counts, not a p-value.

**4. Leave-out level matters and the two answers are opposite.** At leave-out-*spell*/*match*, 17 bridge edges over ~15 drivers out of 25 movers means the KSS pruning cascade (articulation points → drop the driver's entire history → largest component → iterate) plausibly does not terminate anywhere useful. At leave-out-*observation* — the level KSS Lemma 1 actually needs (`max_i P_ii < 1`) — a spell with ~20 events gives `P_ii ≈ 0.05` and the condition is comfortably satisfied. These are different verdicts and must not be conflated.

**5. "Absolute scale" is not identified.** AKM pins driver effects down only up to a normalisation within a component. Seconds give absolute *units*, not an absolute *origin*. Any absolute claim must state the normalisation (field-mean-zero per event, or a fixed reference driver) and must acknowledge that cross-era comparison then rests on constant field-mean skill over 2018-2026 — which this project's own 2026 regime-shift finding contradicts.

**6. Movers-per-firm is the wrong diagnostic.** The AGSU (2012) thresholds circulating in the source research (M/J < 5 bad, > 20 good) could not be verified by anyone: no published abstract states them. Drop them. They are also not scale-free — transplanting a ratio calibrated on 20,000-85,000 German firms with multi-year wage panels to a design with exactly two workers per firm and ~20 replicates per spell is unargued. Worse, the survey simultaneously recommends firm = team-season (which quadruples J from 21 to 92 and quarters M/J) *and* uses M/J as the governing statistic. Effective resistance and lambda_2 supersede it, and on those measures F1 looks fine.

**7. F1 is easier than labour panels on one axis the literature never studies.** All 20 cars run the same event under shared conditions, with block size k = 2 and ~20 replicates. That is an incomplete block design (Bailey & Cameron 2009), not a matched employer-employee panel. The labour literature's *connectivity* pessimism largely does not transfer; its *additivity* and *endogenous-mobility* pessimism transfers with full force.

### Verdict for this project: **MIXED — split by sub-method**

**ADOPT (build now):**
- **E1 car-exact teammate Laplacian + E2 leverage.** It is 44×44 dense linear algebra, it is antisymmetric by construction (satisfying the project's pairwise-symmetry constraint), and it gives the exact covariance matrix that the existing teammate Elo does not. The graph supports it: connected, lambda_2(norm) = 0.0666, median VIF 1.66, median reliability 0.741.
- **E3 leave-out contrast SEs.** Cheap, needs no pruning, `P_ii ≈ 0.05`.
- **E4 robust EBCIs** on the 44 driver ratings, plus simultaneous rank confidence sets. This is the *deliverable*, per the project's own "ratings, not betting" guardrail — not a footnote.
- **E7 falsification battery.** A precondition for publishing any cross-team number, not an optional extra.

**REJECT:**
- **Movers-per-firm / M/J as a diagnostic.** Superseded, unverified, not scale-free, and internally contradicted by the firm = team-season recommendation.
- **KSS at leave-out-spell or leave-out-match.** 17 bridges over 65 edges makes the pruning cascade a coin flip; run `pruning_unbal_v3` on the real spell list before anyone writes "adapt".
- **Variance shares as the headline.** Kline (2024) argues attention should be on effect sizes; the 74-80% figure is not comparable to the 86%/88% F1 literature anyway (different response variable), and it is not what the user wants.
- **"Absolute scale"** as currently stated. Restate as a named normalisation.

**ADAPT (conditional):**
- **E5/E6 additivity and transfer tests.** Run them; they are the go/no-go gate. But size them honestly: 22 circuit-rank restrictions on the driver graph (68 at firm = team-season), 53 moves, 8 mid-season switches.
- **Crippa complementarity.** Identified (27 four-cycles) but 65% Red Bull-ladder. Fit it, report the leave-Red-Bull-out estimate alongside, and expect them to disagree.
- **Grouped fixed effects / car tiers** (Bonhomme, Lamadon & Manresa 2022) and **Sorkin-style flow-based car ranking** as secondary specifications. The move network carries information about car quality that is orthogonal to pace — orthogonal information is exactly what a 44-node graph needs.

### What this changes about what they are currently doing

Concretely, five things.

1. **Rebuild the graph from same-event teammate pairs, not shared team-seasons.** The 79/16-bridge/distance statistics in PLAN.md were computed on the team-season graph and do not carry over: the car-exact graph has **65 edges, 22 independent cycles, 17 bridges**. Every distance-based statement in section 3 needs recomputing.

2. **Replace "graph distance" with the identifiability map.** Publish the 44×44 matrix `n_eff[a,b] = 2/R_ab` and `SE[a,b] = 0.620*sqrt(R_ab)` next to every rating. This converts "only 1 of 11 adjacent pairs in the top 12 is separable" from an apology into a design fact with a number attached (6% of all 946 pairs are separable at a 0.20 s true gap).

3. **Swap the bootstrap CIs in RATINGS_FINAL.md for robust EBCIs.** A block bootstrap resamples events but cannot resample the network structure, which is the actual source of cross-team uncertainty. Expect the AKP intervals to be wider. If they are not, the bootstrap is under-covering.

4. **Supplement the n=23 transfer test with E6.** *(Comparison corrected 2026-09-11, §3)* The existing test's Wilson interval [33%, 71%] contains both chance and the **57.37% prefix-design benchmark**; its 12/23 measurement is sound, while its original 63.2% comparator was not commensurable. E6 on ~45 seat changes gives an OLS slope SE of ~0.09 (~0.13 after split-sample IV) — enough to separate lambda = 1 from lambda = 0.7 at t ≈ 3.3. Cluster by driver (25 movers), not by seat change, and jackknife by driver.

5. **Use the corrected 57.37%-vs-52.17% comparison, with its limitations.** *(inferred; second correction — 2026-09-11, §3)* The design audit establishes that the original 63.2% comparator used future graph information and a different estimator. Prefix SEs plus a 50% no-information convention for nine disconnected contrasts reduce the apparent gap to **5.2pp**. The remaining comparison is still Laplacian-model expectation versus Elo outcomes, not a matched-estimator validation. E5 and E6 must evaluate the same estimator on genuinely available prediction-time information before diagnosing a mechanism.

---

## B. Item Response Theory and Latent-Ability Models

_Verdict: **MIXED**_

### State of the art

IRT's core object is the two-way additive kernel `theta_p - b_i`: a person parameter and an item parameter on one scale. The modern statement of the field is that this is a mixed model. Rijmen, Tuerlinckx, De Boeck & Kuppens (2003) show Rasch/LLTM/2PL and multidimensional variants are all (generalized) nonlinear mixed models, and that the framework extends to **continuous** responses via the identity link with Gaussian residuals; De Boeck & Wilson (2004) and De Boeck et al. (2011) make this operational — Rasch is `glmer(y ~ 1 + (1|person) + (1|item))`. The facet generalisation you want already exists by name: Linacre's many-facet Rasch model (Linacre 1989; MESA Memo 61), `log(P_nijk/P_nij(k-1)) = B_n - D_i - C_j - F_k`, which maps to driver + event + car directly.

The continuous branch is real and is not a dead end. Samejima (1973) gives the Continuous Response Model; Deonovic, Bolsinova, Bechger & Maris (2020) give a continuous-response **Rasch** model with a sufficient statistic; Tutz & Jordan (2024, JEBS) argue explicitly against the reading that this is classical test theory relabelled, and Tutz (2024) fits a continuous latent-trait model to **decathlon** data — athletes as persons, ten differently-scaled events as items, continuous performance as the response. That is the closest published structural analogue to your problem in this entire literature, and the draft brief written for you dismissed it as unverifiable without reading it. Kandanaarachchi & Smith-Miles (2023, JMLR) do the same inversion for algorithms-as-persons.

One correction you must carry forward. The claim that continuous IRT "is just a linear factor model relabelled" rests on Ferrando (2002, 2004, 2009), and none of those papers says it. Ferrando (2002) derives *conditions under which* the congeneric model is a good **approximation** to the CRM; Ferrando (2004, APM 28(2), 95–109) found kernel-smoothed ICFs "essentially sigmoid" and well approximated by both models "for most of the items" under conditions that "were approximately correct"; Ferrando (2009) derives IRT-style indices *inside* the linear model. Three approximation results, not an equivalence theorem. The decisive objection to the CRM here is different and much cleaner — see below.

Two structural results from the adjacent literature matter more than any of this. Ford (1957) gives the necessary and sufficient condition for a unique Bradley–Terry MLE: the outcome digraph must be **strongly** connected — stronger than the undirected connectivity you have verified. And Hamilton, Kalenkova & Roughan (2024) prove that once transitivity is relaxed, Elo's "estimated ratings are dependent on who plays who." That is the exact formal statement of your finding 2 (52.2%, n=23, at first cross-network meeting), and it applies to *every* transitive rating model — Rasch, MFRM, Bradley–Terry, and your current Elo alike.

### The estimator(s)

**E1 — Gaussian conditional Rasch (CML) on the co-teammate graph.** Model: `y[d,e] = mu + g[c(d,e),e] - theta[d] + eps[d,e]`, `eps ~ N(0, sigma^2)`. Symbols: `d` = driver (D = 44); `e` = event (E = 180); `c(d,e)` = the team-season d occupied at e; `y[d,e]` = event-normalised qualifying pace (percentage gap to session best, or log lap time minus event mean — **not** raw seconds); `g[c,e]` = car-event effect (~1,700 incidental parameters); `theta[d]` = driver skill in seconds, larger = faster; `mu` = grand mean, absorbed into g.

For a team-event `p` with seats `a`, `b`, reparameterise to `S[p] = y[a,e]+y[b,e]` (sufficient for `g`) and `D[p] = y[a,e]-y[b,e]`. Then `D[p] ~ N(theta[b]-theta[a], tau^2)` with `tau^2 = 2*sigma^2`, **free of g**. That is Rasch conditioning done exactly, on a continuous outcome. Design row `z[p]` has `+1` at b, `-1` at a, zeros elsewhere — antisymmetric, no intercept, so your pairwise-symmetry constraint holds by construction. With `W = diag(1/tau_p^2)`:

```
L = Z' W Z                (weighted Laplacian of the driver graph)
theta_hat = L^+ (Z' W D)  subject to sum_d theta_hat[d] = 0
```

`L^+` = Moore–Penrose pseudo-inverse (`scipy.linalg.pinvh`, never `inv`). Wu, Junker & Niezink (2022) prove sum-to-zero minimises the total variance of the estimated scores among linear constraints; a reference-driver constraint is strictly worse and makes every SE depend on an arbitrary choice.

**E2 — Effective-resistance standard errors (the deliverable).** For any contrast `c = e_a - e_b`:

```
Var(theta_hat[a] - theta_hat[b]) = c' L^+ c = R_eff(a,b)
```

the effective resistance between a and b in a network where the edge for pair-season (a,b) has conductance `m_ab / tau^2`. Convert to a publishable number with the orthant identity (exact for centred bivariate normals):

```
rho(a,b) = V_g / ( sqrt(V_g + R_eff(a,b)) * sqrt(V_g + V_e) )
Acc(a,b) = 0.5 + arcsin(rho(a,b)) / pi
```

with `V_g = 0.328^2 = 0.10758 s^2` (estimated stable skill-gap variance) and `V_e = 0.620^2 = 0.3844 s^2` (estimated event noise). **Check the algebra without treating it as empirical validation**: at `R_eff = 0` this returns `0.5 + arcsin(sqrt(0.219))/pi = 65.5%`. *(Corrected 2026-09-11, §2.3 audit)* This is the Gaussian-model benchmark; its proximity to the biased 67.1% plug-in estimate does not validate an empirical ceiling.

With a mean of ~17 shared events per pair-season, per-hop resistance is `0.3844/17 = 0.0226 s^2`, per-hop SE 0.150 s. Path-length bounds: 1 hop SE 0.150 s / Acc 64.0%; 2 hops 0.213 s / 62.8%; 3 hops 0.260 s / 61.9%; 4 hops 0.301 s / 61.2%; 7 hops 0.398 s / 59.6%. True `R_eff` is lower wherever parallel paths exist. **Run this diagnostic first**, five lines: cross-tabulate your 16 bridge spells against spell length. A 3-event edge has SE `sqrt(0.3844/3) = 0.358 s`, larger than the entire between-driver skill SD of 0.328 s. If any bridge is among the 12 spells with m ≤ 3, an entire subgraph's position is set by an edge carrying less information than the prior.

Edge criticality: `crit(k;a,b) = w_k * ((e_a-e_b)' L^+ (u_k-v_k))^2 / R_eff(a,b)`, the share of a→b current flowing through edge k; sums to 1 over edges, equals 1 for a bridge.

**E3 — Cycle-closure test (a structural diagnostic alongside causal transfer validation).** *(verified graph correction — 2026-09-11)* Rebuilding the same-event teammate graph gives **65 edges, 44 drivers, one component**, hence **m = 65 − 44 + 1 = 22**, not 36. The superseded 79-edge graph included pairs sharing only a team-season (§2.2). Re-enumerating its short cycles gives 8 triangles and 22 four-cycles whose combined signed cycle-edge matrix has rank **16**, leaving six of the 22 cycle dimensions untested. These are cycles in the driver comparison graph, not the separate driver–constructor four-cycles discussed in Area A.

Orient each actual driver-pair edge and form `g_hat_uv = mean over shared events of (y_ue - y_ve)`. Under independent homoskedastic event noise, `Var(g_hat_uv) = sigma_E^2 / n_uv`. Use a **full-rank** 22×65 signed cycle-edge basis `B`, `r = B g_hat`, and **full covariance** `Sigma_r = B V B'`. Here `V = diag(sigma_E^2/n_uv)` only under the stated independence assumptions. Overlapping cycle closures are dependent even when edge estimates are independent; do not sum their individually standardised squares. Any full-rank cycle basis with the corresponding covariance gives the same quadratic form as the weighted cycle-space projection.

```
T = r' Sigma_r^{-1} r  ~  chi^2_22
    under additivity + invariance, Gaussian edge errors, and known covariance
```

*(inferred)* The chi-square expression is a reference model, not a guaranteed finite-sample null when covariance is estimated or residuals are serially dependent/non-Gaussian; calibrate the test under a stated noise model. Disaggregate same-pair, different-season restrictions (**time-invariance**) from pooled-pair closure (**additivity conditional on invariance**). With the unfiltered same-event inclusion rule in `scripts/129_cycle_closure_test.py:load_edges`, the independently recomputed **111 pair-season edges** imply **68 = 111 − 44 + 1** total restrictions, split into **46 = 111 − 65** within-pair season restrictions and **22** pooled-pair closure restrictions. This supersedes the original unverified 54-df working figure for this inclusion rule; any filtered design needs its own rank calculation. Bridges carry no cycle and are untestable by closure alone. None of these dimensions, by itself, establishes power or validates prospective cross-team prediction.

**E4 — The driver×car interaction variance (DIF as a variance component).** Add `lambda[d,s] ~ N(0, sigma_lambda^2)` over the 203 spells. Then

```
SE(a,b) = sqrt( R_eff(a,b) + 2*k*sigma_lambda^2 )
```

for a k-hop contrast, and the second term **does not shrink with more races**. Equivalently, re-weight the Laplacian with `w_ab = 1/(sigma_E^2/m_ab + 2*sigma_lambda^2)`; conductance saturates at `1/(2 sigma_lambda^2)`. Sensitivity at `sigma_theta_gap = 0.328 s`, 4 hops: `sigma_lambda = 0` → SE 0.277 s; 0.05 → 0.311 s; 0.10 → 0.397 s (larger than the whole skill SD — cross-team dead); 0.15 → 0.507 s. Fit by DerSimonian–Laird on the pair-season means (df = K − 43, so relative SE of `sigma_lambda^2` ≈ `sqrt(2/54) = 0.19`), or by profiling the single ratio `sigma_lambda^2/sigma_E^2` with `scipy.optimize.minimize_scalar`. **Deconfounding is essential**: the full-data estimate mixes interaction with genuine year-on-year drift. Only the mid-season switches separate them — and of your 8, drop OCO'18 and PER'18 (Force India→Racing Point is a rebrand) and RUS'20 (one event), leaving ALB'19, BEA'24, GAS'19, LAW'25, TSU'25. Report the interval between the full-data upper bound and the near-unpowered clean estimate.

**E5 — Leave-one-edge-out separability.** Delete edge k; if the graph disconnects, record UNVALIDATABLE (that is exactly the bridge set) and skip; else refit E1 and predict edge k's gap. Report `r_LOEO` with a **driver**-clustered bootstrap. Under separability `E[r_LOEO] = sqrt(rel_obs * rel_pred)`; with `rel_obs = 0.1076/(0.1076+0.0226) = 0.827` and a typical 3-hop alternate path `rel_pred = 0.614`, expect ≈ 0.71. At K ≈ 60–80 validatable edges that is a 7–8 sigma test; even `r = 0.40` is 3.7 sigma, against 0.9 sigma for the current first-meeting test.

**E6 — Continuous IRT proper, and why it is inadmissible.** Samejima's CRM requires `X_ij` in the **open interval (0, k_j)** with `k_j` a known finite maximum, then `Z_ij = ln(X_ij/(k_j - X_ij))`, `Z_ij|theta ~ N(alpha_j(theta_i - b_j), alpha_j^2/a_j^2)`. `EstCRM` makes `max.item`/`min.item` **required** arguments, and Zopluoglu & Lockwood (2024) confirm the Samejima-type density is a logit transform of a (0,1)-bounded response. A lap-time delta is unbounded. Any `k` you invent is an analyst choice that non-affinely warps the outcome and can reorder ratings. That is the decisive, model-definitional objection — not the contested FA-equivalence argument. Its information is also flat: `I_j(theta) = a_j^2` for all theta, so the informative-band and adaptive-targeting benefits that justify IRT for dichotomous items are mathematically absent here. If you want a continuous IRT that *does* fit timing data, it is van der Linden's lognormal response-time model, `ln t_ij ~ N(beta_j - tau_i, 1/alpha_j^2)` — but with two seats per car-event, `beta_j` cancels within-item and you are back at the teammate delta.

**Software.** numpy/scipy/networkx for E1–E5 (the Laplacian is 44×44; everything runs in under a second). `lme4`/`glmmTMB`/`brms` or PyMC/NumPyro for the crossed random-effects versions — `statsmodels.MixedLM` does *not* do crossed effects. `BradleyTerry2` with `brglm` (Firth 1993 penalised likelihood) for the dichotomous cross-check, which you need because 12 spells have m ≤ 3 and a 3–0 sweep gives an infinite MLE. `DIFlasso` (Tutz & Schauberger 2015) if you ever want penalised DIF instead of anchor selection. `LeaveOutTwoWay` (Kline, Saggio & Sølvsten 2020) for the variance decomposition.

### Data requirements

What IRT wants versus what you have: a rectangular or richly overlapping person×item design; you have 3,354 observations in a **block** design where a driver occupies one car for a contiguous run of 19–20 events, giving ~5% driver × team-season cell density. Anchor-based linking wants long anchors (Albano & Wiberg 2019: error improves by >0.10 moving from 8 to 20 anchor items, and anchor length matters far more when groups are non-equivalent — F1 teams are maximally non-equivalent by design; Fischer, Rohm, Carstensen & Gnambs 2021: under moderate misfit the 20% guideline is insufficient, ~28–36% anchors are needed, and linking error **accumulates** across chained links, which is what a 7-hop driver path is).

Delete the "sparse-Rasch density test" from your notes. Peng et al. (2025) prove consistency under **Erdős–Rényi random sampling**, where individuals respond to items independently with probability p. Your incidence is a structured block design, maximally far from i.i.d. Bernoulli, and the threshold is a proxy for connectivity you have already **measured** directly under two firm definitions. A measured connectivity fact dominates a probabilistic proxy; the "FAILS" labels were a category error. The better-matched source is Eggen & Verhelst (Psicologica 32(1), 107–132) on item calibration in incomplete designs, whose connectedness condition is stated on a **directed** graph — converging with Ford (1957).

On sample size, the literature you were handed contradicts itself and you should not paper over it: Şahin & Anıl (2017, Table 4) give 3PL minima of 750/750/350 at 10/20/30 items, from a complete rectangular 50-item test with 6,288 examinees; a low-tier regional paper (JP3I 2023) recommends N ≥ 3,000; Schroeders & Gnambs (2025) reject fixed rules entirely and prescribe design-specific simulation (n ≈ 150 for a Rasch linking item; n ≈ 500 for 2PL precision). None of these speaks to your binding constraint, which is **44 drivers, 25 movers, 53 moves, 16 bridge spells** — not 3,354 responses. Follow Schroeders & Gnambs: simulate your own design.

Finally, note what you do *not* have and would need for the invariance test IRT would demand: Alexandrowicz & Draxler (2016) report that Andersen's conditional LR test needs ~500 persons with 10 items for a stable chi-square approximation. At 44 drivers the asymptotic test is unusable; a parametric bootstrap null is mandatory, and Draxler & Alexandrowicz (2015) exist to tell you in advance how underpowered it will be.

### Known failure modes

1. **Unbounded response kills the CRM.** Bounded support is a model requirement, not a convenience.
2. **The 3PL pseudo-guessing parameter is inadmissible by identity.** For symmetric contests, `P(A>B) = c + (1-c)F(x)` and `P(B>A) = c + (1-c)(1-F(x))` sum to `1 + c`, which equals 1 iff `c = 0`. It violates your standing pairwise-symmetry constraint algebraically. The admissible replacement is a symmetric lapse: `P = lambda_e/2 + (1-lambda_e)*Phi((theta_A-theta_B)/sigma_e)`, with `lambda_e` **fixed** from observable session facts (red flag in the final run, no time set, mechanical retirement, deleted lap: ~4–8% in F1 quali), never estimated freely — it is weakly separated from `sigma_e`.
3. **Intransitivity voids every transitive model.** Hamilton, Kalenkova & Roughan (2024). If driver×car fit is real, no transitive rating transfers — MFRM included. E4 measures how much.
4. **Simultaneous ability/difficulty updating inflates variance.** Bolsinova, Gergely & Brinkhuis (2026, BJMSP 79(1), 95–110) show Elo ratings are generally not unbiased, variances are context-dependent, and variance inflates artificially over time **when item difficulties are updated alongside abilities**. Your system updates driver and car ratings simultaneously. This is the properly-sourced rebuttal to Pelánek's (2016) "Elo ≈ Rasch JML" reassurance, and the two should not be cited side by side without noting one refutes the other. It does not devalue finding 1 (68.3% vs 64.9%, McNemar p = 0.0006) — accuracy and unbiasedness are different claims — but it does mean the *uncertainty* your Elo reports is not trustworthy.
5. **Local dependence is structural, not incidental.** The shared car is a testlet. Ferrando, Navarro-González & Morales-Vives (2024) show that unmodelled dependence costs far more information than reliability suggests (worked example: omega 0.90→0.85, information 9→5.67, relative efficiency 0.63). Christensen, Makransky & Horton (2017) show there is no valid published Q3 cutoff — bootstrap it per dataset.
6. **Limited mobility bias.** With 25 movers and 53 moves your finding 8 (car 74–80% / driver 20–26%) is almost certainly biased, in a known direction: the driver share is understated and the covariance term contaminated. Andrews et al. (2008) diagnose it; Kline, Saggio & Sølvsten (2020) fix it.
7. **Do not use ECV as a unidimensionality verdict.** Liu et al. (2023) define ECV inside a **bifactor** model where group factors are subsets of *items*. Your driver/car split is a crossed two-way decomposition; the car is a crossed facet, not a bifactor group factor. Mapping 0.22 onto ECV and declaring a 3× failure is a structural category error — and the same paper recommends omega-H over ECV anyway.
8. **Monotone positive discrimination is contested inside the precedent.** Kandanaarachchi & Smith-Miles had to modify EstCRM for negative discrimination. Wet/street/high-degradation specialists are the F1 analogue; that argues for a multidimensional model, not a unidimensional one.
9. **LLTM without a residual gives invalid tests.** Cho, De Boeck & Lee (2017): with residual item variance present, plain LLTM produces "largely invalid tests and an extremely high proportion of false positives"; LLTM-R is "clearly the better choice"; power ≥ .90 needs >80 items. You have a handful of car-covariate levels.
10. **MNAR seat allocation.** Drivers get seats because of past performance. CML for incomplete designs assumes ignorable assignment. Nothing in this literature fixes it, and `R_eff` prices sampling variance only — not anchor drift, which is bias.

### Verdict for this project: ADOPT / ADAPT / REJECT

**REJECT — Samejima CRM, Beta IRT, EstCRM/AIRT-style continuous IRT as an estimator.** Reason: unbounded outcome, mandatory `k_j`, flat information. But reject on *that* ground, and read Tutz (2024, decathlon) and Tutz & Jordan (2024, JEBS) before writing it up — the FA-equivalence argument you were handed is an approximation result three times over, and the decathlon paper is the closest structural analogue in print. Its disqualifying difference from F1 is not relabelling: decathlon is **fully crossed** (every athlete does all ten events), as is the AIRT algorithm-portfolio design. Yours is a block design with 5% cell density. That is what carries the verdict.

**REJECT — 3PL, hard.** No F1 quantity plays the role of pseudo-guessing; a lower asymptote on `P(A beats B)` has no construct interpretation, and if it did (mechanical DNF) it is censoring, not guessing. San Martín, González & Tuerlinckx (2015) and Wu (2016) establish the fixed-effect 3PL is identified only up to linear transformation under regularity conditions. Do not spend a week on it.

**REJECT — LLTM on the car side.** The LLTM assumes a known, correct Q-matrix. Your finding 4 says every plausible column is empty (car×circuit split-half r = −0.027; car×track-type out-of-half r = −0.005, p = 0.87; cars rebuilt annually). With Q empty, LLTM-R collapses to a plain random team-season effect — which script 75 already fits. The one importable piece is the **person**-side version, `theta[d] = gamma'x[d] + U[d]`, as a cold-start prior for the 12 spells with ≤3 events and 9 driver-seasons with <5 events (Park et al. 2019). Expect a small gain confined to rookies.

**ADAPT — many-facet Rasch, as a reporting layer only.** MFRM is the one genuine structural match (driver + event + car = person + item + judge). But restate the deliverable: **the standard error of a cross-team contrast, not the point estimate.** *(Second correction — 2026-09-11, §§2.1 and 3)* Connectedness is established for the **final** graph under both firm definitions, not every historical prefix: nine of the 23 transfer contrasts were disconnected at prediction time. Report non-estimability for those contrasts instead of applying a final-graph SE. The original claim that 52.2% demonstrated a generalisation failure is withdrawn; the revised conditional benchmark is **57.37%**, within the observed Wilson interval, and still refers to a different estimator from Elo.

**ADOPT — the graph-Laplacian estimability calculus (E1–E5).** This is the part of the literature that actually answers your central question. It runs on the ~1,650 teammate quali-gap rows you already have, in roughly 200–300 lines, with no new FastF1 extraction. Ranked by value: E3 cycle-closure (**22 pooled-pair restrictions; corrected 2026-09-11**, not 36; see E3 for the 68-restriction pair-season design and null assumptions), E4 `sigma_lambda` (its residual df depends on the inclusion rule; the original 54 was not a universal count), E5 LOEO (~7 sigma under separability), E2 the 44×44 SE matrix, E1 the fit itself.

**One framing correction that outranks all of the above.** 44 drivers, 92 team-seasons, 25 movers, 53 moves, 8 mid-season switches, ICC 0.219, connected with 16 bridges — this is a matched worker–firm panel with thin mobility. The honest verdict is: reject IRT as the *framing*, adopt two-way fixed effects with the Kline–Saggio–Sølvsten (2020) leave-out variance correction, add grouped fixed effects on the car facet (Bonhomme, Lamadon & Manresa 2019 — collapsing 92 team-seasons to a handful of car-tiers is exactly the dimension reduction that makes 53 moves informative, and it is designed for short panels), and use MFRM/IRT only to *report*. Your 8 mid-season switches are the highest-value observations in the dataset for this estimator, because they hold driver form roughly fixed while the car changes.

**Also missing entirely and cheaper than any of this: generalizability theory** (Cronbach, Gleser, Nanda & Rajaratnam 1972; Brennan 2001). `ICC = 0.219`, `sigma_event = 0.620 s`, `sigma_gap = 0.328 s`, split-half `r = 0.63` are all G-theory quantities. A D-study answers "how many events before a driver's rating reaches reliability 0.8" in closed form — `rho(n) = n a^2/(1 + n a^2)` with `a^2 = ICC/(1-ICC) = 0.280` — with no IRT, no anchors, no connectivity assumption. *(Clarification — 2026-09-11, §2.3)* This sizes repeated-measure reliability under a stable-signal/independent-noise model; it does not establish that event variation is irreducible or set a general predictive ceiling.

### What this changes about what they are currently doing

Concretely, in run order:

1. **Before anything else**, cross-tabulate the 16 bridge spells against spell length. Five lines. If a bridge has m ≤ 3, name it in `RATINGS_FINAL.md`.
2. **Run E3 (cycle-closure) before fitting anything.** It needs only edge means and their variances, not a fitted rating, and if it fails badly there is no point building the rest. Disaggregate length-2 from length-≥3 cycles. Pre-register which outcome means what.
3. **Run E4.** `sigma_lambda` is the single number that decides your central question. Report the full-data estimate (upper bound: interaction + drift) and the 5-clean-switch estimate (nearly unpowered) as an interval. If `sigma_lambda ≈ 0.10 s`, cross-team ratings should be withdrawn, not caveated.
4. **Replace the pooled 52.2% first-meeting test.** Two replacements, both better powered: E5 (LOEO, ~80 continuous replicates instead of 23 binary ones), and a driver-clustered, `fit_intercept=False` logistic regression of correctness on the uncertainty-standardised margin `m_ij = (theta_i - theta_j)/sqrt(s_ij^2 + sigma_E^2)`, which uses magnitudes rather than signs and may make the n=65 loose sample usable. Your current Wilson interval on 52.2% is roughly [0.33, 0.71] — it does not even exclude perfect transfer. The finding is "underpowered", not "refuted".
5. **Ship E2 into `RATINGS_FINAL.md`.** Add a per-pair SE column and model-implied accuracy alongside the caveat "cross-team positions are an interpretive extrapolation". Add a footnote that the zero point is a gauge choice (sum-to-zero, per Wu, Junker & Niezink 2022) and only differences are measurements. **Warning**: `R_eff` prices design variance conditional on additivity. It does not price anchor drift. *(Corrected 2026-09-11, §3)* A clean 44×44 matrix does not validate prospective transfer; the n=23 test neither established transfer nor decisively refuted it, so the original "already failed" wording is withdrawn.
6. **Re-run the variance decomposition (scripts 75/82) with the leave-out correction.** Every downstream statement resting on "driver ≈ 20%" is currently uncorrected for limited-mobility bias.
7. **Stop citing Pelánek (2016) as reassurance** that your simultaneous driver/car Elo updating is Rasch-equivalent. Cite Bolsinova, Gergely & Brinkhuis (2026) alongside it, and treat your Elo's uncertainty estimates as unvalidated until E2 replaces them.
8. **Do not** build a CRM, a 3PL, a car-side LLTM, or a driver×circuit DIF sweep. The last is a category error (DIF compares groups of *persons*; this is a person×item interaction at ~2.5 observations per cell) and is underpowered by 3–35× — Li's (2015) formula gives 838 total for medium DIF at power .80. Your existing split-half `r = −0.027` is a better-powered null than any DIF sweep could produce.

---

## C. Expected-vs-Actual (Situation-Conditioned) Models

_Verdict: **MIXED**_

### State of the art

The construction is two layers. Layer 1 is a situation-only expectation `h(Z) = E[Y|Z]` with no actor identity in `Z` (Carter & Machol 1971, *metadata unverified*; modern instances: gradient-boosted xG, nflfastR expected points, Statcast Catch Probability). Layer 2 sums `Y − h(Z)` per actor and calls it skill. Layer 1 is solved engineering (AUC 0.79–0.82, log loss ~0.28, ECE ~0.002). Layer 2 is not, and the field does not agree it is possible.

The negative record is long. Baron, Sandholtz, Pleuler & Chan (2024) report within-season split-half self-correlation of goals-above-expected of 0.035 (all players) and −0.025 (≥40 shots) on 77,315 shots; their *proposed replacements* reach only 0.219–0.232. Pipping, Feng & Sabin (2025) report year-to-year goals-over-expected at 0.12; NFL RYOE repeats at 0.21 even with graded line blocks in `Z`, EPA on third-and-short at 0.002. Macdonald, Lennon & Sturdivant (2012), the hockey ancestor of all of it, conclude weighted-shot statistics "perform well, but not better than traditional statistics" at predicting future performance.

It is not settled, though. Kwiatkowski (2017) is routinely quoted for "only a handful of ~4,000 players differ from zero at 75% credibility", but his stated conclusion is the opposite — finishing skill "leaves a measurable trace in small samples" — and his N(0, 0.01) prior on the skill coefficient, which he calls arbitrary, mechanically manufactures the pessimistic half. Scholtes & Karakuş (2024) find surviving player random effects — but Iapteff, Le Coz, Rioland, Houde, Carling & Imbach (2025) benchmark that same Bayes-xG model at AUC 0.578 against their own 0.781 and StatsBomb's 0.801, then deliberately fit team-level random effects only. The paper claiming surviving player effects is the one whose discrimination is worst.

Two facts matter more. First, the only external result on cross-team transfer: Outs Above Average repeats within-team at R² ≈ 0.62 but falls to Spearman 0.31 and Pearson value-consistency 0.13 for team-changers (Baseball Prospectus 2022, *paywalled, numbers not independently verified*) — a ~60% loss on exactly the operation this project cannot do, corroborating finding #2 (first meeting 52.2%, n=23).

Second, F1 has a published driver-vs-car literature the xG line never touches. Bell, Smith, Sabel & Jones (2016) fit a cross-classified multilevel model with driver, team and team-year random effects on standardised points, 1950–2014: team effects dominate driver effects and increasingly so, narrowing in wet weather and on street circuits. Phillips (2014) estimates adjusted scoring rates with team and competition effects. Both are the mixed-model template, already fitted on F1 data. Conversely, de Groote (2021) is miscited when used for driver-vs-car shares: it decomposes the *time trend* in league-wide overtaking counts 2011–2018 (~50% cars, 20–30% field size, ~20% strategy), which is silent on cross-sectional variance shares for an individual driver.

### The estimator(s)

**Unit.** An *engagement episode* `e`: a maximal run of consecutive green (`track_status == 1.0`), non-pit laps in which chaser `j` is within 1.0 s of defender `i` at event `v`. `Y_e = 1` if the defender conceded. `X_e^i = 1` if driver `i` is the defender. `n_i` = driver `i`'s episodes; `D` = 44 drivers; `N` = total episodes. Rebuild from `position_detail_*.csv`.

**E0 — go/no-go arithmetic (one hour, before any pipeline).** With `T` = observed per-driver-per-event hold rate, `S` = its situation-only expectation, `beta = Cov(T,S)/Var(S)`, `R = T − beta·S`:

`rel(R) = (rho_TT + rho_TS^2*rho_SS − 2*rho_TS^2) / (1 − rho_TS^2)`

`rho_TT` = single-event ICC of `T`; `rho_SS` = reliability of `S` (≈1 when `Z` is measured, not estimated); `rho_TS` = Pearson correlation of `T` and `S` across driver-events. With `rho_SS = 1` this is `(rho_TT − rho_TS^2)/(1 − rho_TS^2)`, ≤ 0 when `rho_TT ≤ rho_TS^2`. **This is not the law "a better expected model means a less reliable residual."** The bound bites only insofar as `S` correlates with the *stable* part of `T`; a covariate predicting only noise in `T` raises residual reliability.

**E1 — the reliability ladder (the deliverable).** For nested conditioning sets `Z_0 ⊂ Z_1 ⊂ …` (rung 0 = leave-one-event-out circuit difficulty + gap at onset; each rung adds one covariate), fit `h_hat` and compute `m_i = (1/n_i)·SUM_e (Y_e − h_hat(Z_e))·X_e^i`. Split episodes by event parity into halves A/B, require `n_i^A, n_i^B ≥ 60`, and report `rho = corr_i(m_i^A, m_i^B)`, `rho_SB = 2·rho/(1+rho)` (Spearman–Brown), and `t` = correlation over same-event teammate pairs of `(m_i, m_teammate)` — each bootstrapped over **drivers** (B = 2000), never episodes. Plot `rho_SB` against `t` at every rung; select the rung maximising `rho_SB` subject to `t < 0.35`. If reliability falls faster than `t` as covariates enter, you are absorbing driver skill, not car advantage. Run pooled and within-era; regulation resets otherwise read as unreliability.

**E2 — D-study projection (Cronbach, Rajaratnam & Gleser 1963).** Invert Spearman–Brown to per-episode reliability and project the requirement: `rho_1 = rho_SB / (k − (k−1)·rho_SB)` for the `k` episodes used; `k*(0.50) = (1−rho_1)/rho_1`; `k*(0.70) = 2.3333·(1−rho_1)/rho_1`.

**E3 — excess dispersion with a design-effect correction.** Cross-fit `h_hat` with `GroupKFold(groups=event_id)`, K = 5. Then `R_i = SUM_e (Y_e − h_hat)·X_e^i`, `V_i = SUM_e h_hat(1−h_hat)·X_e^i`, `Q = SUM_i R_i^2/V_i ~ chi2_{D−1}` under H0 of no driver effect; report `Q/DEFF` with `DEFF = median_i [Var_clusterboot(R_i)/V_i]` clustered on (event × pairing). Minimum detectable between-driver sd at 80% power, one-sided α = 0.05: solve `lambda* − 0.8416·sqrt(2D + 4·lambda*) = 1.645·sqrt(2D)`, then `sigma_MDE = sqrt(lambda*·pbar(1−pbar)·DEFF/N)`, `pbar` = base rate. Testing `sigma^2_driver = 0` inside a GLMM instead puts the null **on the boundary**: the reference law is a 50:50 mixture of `chi2_0` and `chi2_1`, shaky at 44 groups — prefer a parametric bootstrap (`Y* ~ Bernoulli(h_hat)`, empirical null).

**E4 — permutation placebo (run first; seconds).** Within each event permute defender identity across episodes, preserving each driver's episode count and each episode's `Z`; recompute `rho_SB`, `t` and `max_i |z_i|` for B = 1000 with `h_hat` held fixed (legitimate — it is driver-blind). Report `p = (1 + #{b: stat_b ≥ stat_obs})/(B+1)`. This folds base-rate artefacts, clustering inflation and leakage into one number.

**E5 — leakage audits.** (a) Feature-level: balanced multiclass accuracy `L` of predicting driver id from `Z` alone under event-blocked CV, `leakage_ratio = L·D`; per-feature permutation attribution `Delta_L(z_k)`; coarsen (terciles, archetypes) any feature with `Delta_L > 0.02` rather than deleting it. (b) Training-composition: fit `h_hat^(−i)` excluding every episode where driver `i` appears in either role and report `bias_i = SUM_e (h_hat^(−i) − h_hat^(all))(Z_e)·X_e^i`. Do **not** import Davis & Robberechts' 17% Messi attenuation as a prior — their mechanism assumes the focal player is ~0.3% of the corpus, whereas each driver here is 1.7–6.3%. Measure it.

**E6 — good/bad-controls pre-registration (Cinelli, Forney & Pearl 2024).** Classify every candidate feature on the DAG before it enters `Z`: circuit difficulty and a DRS-enabled flag are pre-treatment (admissible); realised pace delta is a **mediator** (Models 11/12, overcontrol — inadmissible); car quality is a *cause* of the mediator (Model 13 — admissible, bias-neutral, precision-positive). On exposure, a rate model needs `log(laps of exposure)` as an **offset with coefficient fixed at 1**, which is a different object from adjusting for exposure as a covariate: the offset is admissible, the covariate is not.

**Sensitivity only — rDAX/GCM.** `rDAX_i = SUM_e (Y_e − h_hat(Z_e))·(X_e^i − f_hat_i(Z_e))`, `z_i = rDAX_i/sqrt(SUM_e (Y_e − h_hat)^2 (X_e^i − f_hat_i)^2)`, `f_hat_i(z) = P(driver i is defender | Z=z)`. The normalised statistic is asymptotically normal at rate **1/sqrt(N)** (Shah & Peters 2020) — root-N, not 1/N; that error misstates every standard error by a square. Robustness column only.

**Software.** `sklearn` (`HistGradientBoostingClassifier`, `GroupKFold`, `IsotonicRegression`), `xgboost`, `statsmodels.MixedLM`, R `brms`/Stan.

### Data requirements

Everything needed exists. Measured on this repo (`position_detail_*.csv`; green, both cars non-pit, `gap_behind_sec ≤ 1.0`, next-lap positions resolvable): **32,319 engagement laps** of 173,421 green driver-laps; **14,617 episodes** (mean 2.34 laps, 659 of ≥8); 44 drivers, 179 events, 815 usable same-event teammate pairs; 4,940 concessions, lap-level concede rate **0.1529**. Per driver: episodes q25 119 / median 248 / max 851. That is ~9.6 engagement laps per driver-event, roughly six times the teammate-qualifying sample — on raw count, the best-powered design in the project.

Four features must be built. (1) **Pre-engagement** pace delta: median fuel-corrected green lap time over laps `t−5..t−2`, both cars unpressured. The existing `deficit_sec` is same-lap — the timestamp was checked, so the post-treatment objection is confirmed rather than asserted, and the signature is visible: hold rate 88.9% → 55.5% → 76.6% across deficit buckets, non-monotonic. (2) Tyre-age delta **at onset**, frozen. (3) Circuit overtaking difficulty computed **leave-one-event-out**. (4) A real DRS variable: `in_drs_window` is **constant** across all 32,319 engagement laps because `src/features/position_detail.py` derives it and `under_pressure` from the same `PROXIMITY_SEC = 1.0` threshold.

Missing and material: no radio log, so team-ordered hand-backs cannot be separated from lost positions and they concentrate in the top teams; no damage flag, so sequential ignorability is untestable. Also reconcile the base rate: `racecraft_laps_*.csv` gives 82.5% hold, not the 93.5% in finding #5.

### Known failure modes

1. **Skill absorption — measured, already binding.** Spearman–Brown reliability of the defence residual falls **0.662 → 0.392 → 0.372** as tyre-age delta then pace delta enter `Z`, while the same-event teammate correlation barely moves, **0.308 → 0.295 → 0.276**. The controls remove the driver about four times faster than the car.
2. **Identity leakage — measured, severe.** Driver identity is recoverable from six driver-blind features at **25.5% vs 2.27% chance** (11.2×). In a two-seat sport with median spell 19 events, the car *is* the driver's identity to first order.
3. **Design effect 1.8–2.7.** Binomial-implied reliability was 0.678–0.779 for the same fits whose honest split-half is 0.372–0.662. Any nominal p is inflated by that factor.
4. **Multicalibration by team-season or car tier is estimand-destroying, not a safeguard.** Each team-season holds exactly two drivers in one car; forcing calibration within it forces the residual to sum to ≈0 within each car, deleting precisely the between-car driver signal an absolute scale needs and reducing the problem back to teammate differences. Any subgroup calibration must use subgroups **orthogonal to the estimand** (circuit archetype, weather, stint phase) — never team-season, never car tier.
5. **The opportunity channel is the car.** "Shots-over-expected repeats at 0.63 vs goals-over-expected 0.12" is a *warning* here, not a design recommendation: a stable opportunity-side residual in F1 is a stable car rating wearing a driver's name — finding #5 restated.
6. **Positivity failure.** A backmarker is almost never the faster car; a front-runner is almost never under pressure, so any standardised residual extrapolates for exactly the drivers you most want to rate. Report Kish ESS and refuse to publish below ESS < 0.3·n.
7. **Base rate 84.7%.** Report AUC and log loss against the situation-only model, never accuracy. Also live: era non-stationarity, in-sample circuit-difficulty leakage, team orders, and the publication trap (Bajons & Kook's GSAX-to-rGSAX R = 0.999 means "we residualised" is not validity evidence).

### Verdict for this project: **MIXED — REJECT the metric, ADOPT the gate, ADAPT one variant**

**REJECT the post-hoc residual as a published racecraft rating axis.** At the planned specification (pace delta, DRS, tyre-age delta, circuit difficulty), the measured `rho_SB = 0.372` at k = 248 episodes implies per-episode `rho_1 = 0.0024`: reliability 0.50 then needs **419 episodes**, 0.70 needs **977**, against a median of 248 and a maximum of 851. Power agrees: at N = 32,319, `pbar = 0.1529`, D = 44 and DEFF 1.8–2.7, `sigma_MDE = 1.40–1.72 pp`, while the true between-driver sd implied by the measured reliability is `2.58·sqrt(0.372) = 1.57 pp`. The design sits on its own detection threshold — hence the reliability CI of [−0.29, 0.74]. Against the project's gate (`rho_SB > 0.50`, teammate `r < 0.35`) the target specification fails; the only rung that passes (0.662) is the near-unconditioned one, i.e. the raw hold rate — the opportunity metric already rejected on AUC grounds. Even Baron et al.'s proposed improvement, at 0.219–0.232, fails this gate.

**REJECT multicalibration by team-season/car tier** (failure mode 4) and **REJECT double-ML/GCM as primary estimator** — its whole value is asymptotic inference, and 44 drivers with a design effect near 8 is not asymptopia (Brill, Yurko & Wyner 2026: dependence inflates bias and variance and lowers effective sample size). Where a one-step model is wanted, use a Bayesian crossed GLMM with weakly informative priors (the Jensen, Shirley & Wyner 2009 route) and posterior intervals, so shrinkage is a stated choice rather than an asymptotic hope.

**ADOPT the diagnostic apparatus permanently.** E1, E4, E5 and E6 are cheap, correct at any n, and reusable on every future axis where base rates are friendlier. The ladder curve *is* the publishable artefact: it quantifies the reliability/validity trade-off the current plan assumes away.

**ADAPT exactly one untried variant.** Condition on **car quality via the teammate's clean-air pace** — a cause of the mediator (Cinelli Model 13) — instead of on realised pace delta, the mediator itself. Pre-register the kill switch: ship only if `rho_SB > 0.50` **and** teammate `r < 0.20`. Prior odds: even at best. The one further idea worth building on is counterfactual-opportunity imputation (Deshpande & Evans 2020) for the fact that a fast car is almost never the defender.

Why not a flat reject: this is the **only** route whose identification does not traverse the mobility graph. It never needs a team change, so the 25 movers, 53 moves, 16 bridge spells and the 52.2% first-meeting failure are irrelevant to it, and it reaches rookies and backmarkers the teammate design cannot. Worth one week and a pre-registered null.

### What this changes about what they are currently doing

**(1) Fix the DRS bug** in `src/features/position_detail.py`: `in_drs_window` is constant by construction, so conditioning on it conditions on nothing, and a naive join to the *defender's* flag (7.9% vs 20.9% concede rates) is a field-compression proxy that would read as a large spurious defensive effect. **(2) Retire `racecraft_laps_*.csv`** as an analysis table — adjacency-based duels, same-lap `deficit_sec`, 1.09% pit-lap rows — and reconcile 82.5% against the 93.5% hold rate in finding #5, which is load-bearing for every accuracy claim there. **(3) Make the permutation placebo a standing pipeline step** for every new axis. **(4) Add a movers-only validation slice**: score any absolute rating on the 25 movers / 53 moves subset, especially the 8 mid-season switches where calendar and regulations are held fixed. The external analogue (OAA R² 0.62 within-team → 0.31/0.13 for team-changers, *unverified*) says that is where ratings die. **(5) Re-home the cross-team question.** Nothing in the expected-vs-actual literature answers it. For 44 drivers × 92 team-seasons × 53 moves the estimator class is two-way fixed effects with the limited-mobility-bias diagnostic (Andrews, Gill, Schank & Upward 2008): sparse mover counts bias the variance decomposition and the driver–firm correlation toward spurious negative assortativity — precisely the Phase 6 pathology (Mercedes over-credited). And price the 16 bridge spells: ship every cross-team contrast with a leave-one-spell-out sensitivity, and report any contrast that moves materially when one bridge spell is dropped as **not estimable**.

---

## D–J. Areas not yet researched

These were scoped but the research run did not reach them. Area D has 2 of 6
researchers banked (collinearity in plus-minus; baseball WAR). Nothing in this
brief depends on them, and none of the verdicts above should be read as
pre-judging them.

| Area | Topic | Why it still matters |
|---|---|---|
| D | RAPM / WOWY / WAR | The collinearity problem is more severe here than in basketball: 2 seats per team, ~20 events of co-occurrence, 25 movers. |
| E | Psychometrics | Settles whether the trait gate is correctly specified (see §4.9). Highest priority of the remainder. |
| F | Empirical-Bayes shrinkage | Needed for the 7 drivers with <20 events, and for the ranking problem in §4.1. |
| G | Motorsport literature | Bell et al. and van Kesteren & Bergkamp are already covered in §A; the rest is unsurveyed. |
| H | Telemetry / vehicle dynamics | Whether any technique metric tracks quality rather than style. |
| I | Causal inference / selection | Directly addresses the endogenous-mobility half of the §3 open question. Promoted in priority by that finding. |
| J | Ceiling estimation | §2.3–2.4 partly pre-empt this, but the distribution-free ceiling still needs proper treatment. |

---

## 6. Implementation order

Effort assumes one competent implementer on the existing codebase. Ordered so the
cheap, decisive checks come first.

| # | Task | Effort | Success criterion |
|---|---|---|---|
| 1 | Rebuild the mobility graph from same-event teammate pairs; recompute every distance claim in `PLAN.md` §3 | 1–2 h | 65 edges, rank(L)=43, Foster identity Σκ = 43 |
| 2 | Car-exact Laplacian rating + 44×44 identifiability map (`n_eff`, SE) | 1 day | Reproduces teammate SE = σ_g/√m on direct pairs |
| 3 | Run the KSS pruning algorithm on the real spell list | 2–4 h | Reports how many drivers survive leave-one-out; decides whether KSS is usable at all |
| 4 | Cycle-closure diagnostic alongside causal transfer validation | 1 day | Full-rank 22-dimensional pooled-pair cycle space; rank/null/power stated separately for any pair-season design (corrected 2026-09-11, E3) |
| 5 | Falsification battery: label permutation + placebo outcome | 1 day | Placebo driver effects indistinguishable from zero |
| 6 | Audit whether a useful ceiling is identifiable; fix `scripts/121` | 3–4 h | State prediction information, assumptions and uncertainty, or report headroom unknown; no requirement to dominate an observed retrospective LOO score (corrected 2026-09-11, §2.3) |
| 7 | Robust EB intervals + simultaneous rank confidence sets in `RATINGS_FINAL.md` | 2 days | Published ordering carries a simultaneous-coverage guarantee |
| 8 | KSS-corrected variance decomposition (conditional on step 3) | 1–2 days | Car/driver split with an interval, or a documented refusal |
| 9 | Racecraft reliability ladder + permutation placebo *before* pipeline work | 1 day | Kill switch: ρ_SB > 0.50 AND teammate r < 0.20 |
| 10 | Research areas D–J | — | — |

Steps 1, 3, 5, 6 and 9 are all cheap and several have a *documented negative* as
the most likely outcome. That is the intended use.

---

## 7. Bibliography

_Only citations an adversarial verification pass confirmed to exist. 90 entries, deduplicated across areas A-C._

- A. J. K. Phillips (2014). *Uncovering Formula One driver performances from 1950 to 2013 by adjusting for team and competition effects*. Journal of Quantitative Analysis in Sports 10(2), 261-278, DOI 10.1515/jqas-2013-0031. [peer-reviewed] <https://ideas.repec.org/a/bpj/jqsprt/v10y2014i2p18n1.html>
- Albano, A. D., & Wiberg, M. (2019). *Linking With External Covariates: Examining Accuracy by Anchor Type, Test Length, Ability Difference, and Sample Size*. Applied Psychological Measurement, 43(8), 597-610. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC6745630/>
- Alexander Scholtes, Oktay Karakus (2024). *Bayes-xG: Player and Position Correction on Expected Goals (xG) using Bayesian Hierarchical Approach*. Frontiers in Sports and Active Living, vol. 6; arXiv:2311.13707. [peer-reviewed] <https://arxiv.org/abs/2311.13707>
- Alexandrowicz, R. W., & Draxler, C. (2016). *Testing the Rasch model with the conditional likelihood ratio test: sample size requirements and bootstrap algorithms*. Journal of Statistical Distributions and Applications, 3. [peer-reviewed] <https://doi.org/10.1186/s40488-016-0039-y>
- Andrew Bell, James Smith, Clive E. Sabel, Kelvyn Jones (2016). *Formula for success: Multilevel modelling of Formula One Driver and Constructor performance, 1950-2014*. Journal of Quantitative Analysis in Sports 12(2), 99-112, DOI 10.1515/jqas-2015-0050. [peer-reviewed (metadata not independently re-verified by the referee)] <https://eprints.whiterose.ac.uk/96995>
- Baseball Prospectus (Jonathan Judge et al.; byline not captured) (2022). *Prospectus Feature: Introducing Range Defense Added*. Baseball Prospectus, article 80209. [blog-technical — ARTICLE CONFIRMED TO EXIST, NUMBERS PAYWALLED AND NOT INDEPENDENTLY VERIFIED] <https://www.baseballprospectus.com/news/article/80209/prospectus-feature-introducing-range-defense-added/>
- Bolsinova, M., Gergely, B., & Brinkhuis, M. J. S. (2026). *Keeping Elo alive: Evaluating and improving measurement properties of learning systems based on Elo ratings*. British Journal of Mathematical and Statistical Psychology, 79(1), 95-110. [peer-reviewed] <https://doi.org/10.1111/bmsp.12395>
- Bonhomme, S., Lamadon, T., & Manresa, E. (2019). *A Distributional Framework for Matched Employer Employee Data*. Econometrica, 87(3), 699-739. [peer-reviewed] <https://doi.org/10.3982/ECTA15722>
- Bozena Borovickova, Robert Shimer (2017). *High Wage Workers Work For High Wage Firms*. NBER Working Paper 24074. [working-paper (referee-identified gap; not independently read this session)] <https://www.nber.org/system/files/working_papers/w24074/w24074.pdf>
- Brian Macdonald (2012). *Adjusted Plus-Minus for NHL Players using Ridge Regression with Goals, Shots, Fenwick, and Corsi*. arXiv preprint 1201.0317. [working-paper] <https://arxiv.org/abs/1201.0317>
- Brian Macdonald, Craig Lennon, Rodney Sturdivant (2012). *Evaluating NHL Goalies, Skaters, and Teams Using Weighted Shots*. arXiv:1205.1746. [working-paper] <https://arxiv.org/abs/1205.1746>
- C. Edward Fee, Charles J. Hadlock, Joshua R. Pierce (2013). *Managers with and Without Style: Evidence Using Exogenous Variation*. Review of Financial Studies 26(3), 567-601. [peer-reviewed] <https://academic.oup.com/rfs/article/26/3/567/1596500>
- C. Kirabo Jackson (2013). *Match Quality, Worker Productivity, and Worker Mobility: Direct Evidence from Teachers*. Review of Economics and Statistics 95(4), 1096-1116 (NBER Working Paper 15990). [peer-reviewed] <https://www.nber.org/papers/w15990>
- Carlos Cinelli, Andrew Forney, Judea Pearl (2024). *A Crash Course in Good and Bad Controls*. Sociological Methods & Research 53(3): 1071-1104 (DOI 10.1177/00491241221099552). [peer-reviewed] <https://journals.sagepub.com/doi/10.1177/00491241221099552>
- Cho, S.-J., De Boeck, P., & Lee, W.-Y. (2017). *Evaluating Testing, Profile Likelihood Confidence Interval Estimation, and Model Comparisons for Item Covariate Effects in Linear Logistic Test Models*. Applied Psychological Measurement, 41(5), 353-371. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC5978674/>
- Christensen, K. B., Makransky, G., & Horton, M. (2017). *Critical Values for Yen's Q3: Identification of Local Dependence in the Rasch Model Using Residual Correlations*. Applied Psychological Measurement, 41(3), 178-194. [peer-reviewed] <https://pubmed.ncbi.nlm.nih.gov/29881087/>
- David Card, Jorg Heining, Patrick Kline (2013). *Workplace Heterogeneity and the Rise of West German Wage Inequality*. Quarterly Journal of Economics 128(3), 967-1015. [peer-reviewed (not independently verified by the referee)] <https://ideas.repec.org/a/oup/qjecon/v128y2013i3p967-1015.html>
- David Molitor (2018). *The Evolution of Physician Practice Styles: Evidence from Cardiologist Migration*. American Economic Journal: Economic Policy 10(1), 326-356. [peer-reviewed] <https://www.nber.org/papers/w22478>
- De Boeck, P. (2008). *Random Item IRT Models*. Psychometrika, 73(4), 533-559. [peer-reviewed] <https://eric.ed.gov/?id=EJ822826>
- De Boeck, P., & Wilson, M. (eds.) (2004). *Explanatory Item Response Models: A Generalized Linear and Nonlinear Approach*. Springer, New York. ISBN 0387402756. [textbook] <https://doi.org/10.1007/978-1-4757-3990-9_12>
- De Boeck, P., Bakker, M., Zwitser, R., Nivard, M., Hofman, A., Tuerlinckx, F., & Partchev, I. (2011). *The Estimation of Item Response Models with the lmer Function from the lme4 Package in R*. Journal of Statistical Software, 39(12), 1-28. [peer-reviewed] <https://www.jstatsoft.org/article/view/v039i12>
- Deonovic, B., Bolsinova, M., Bechger, T., & Maris, G. (2020). *A Rasch Model and Rating System for Continuous Responses Collected in Large-Scale Learning Systems*. Frontiers in Psychology, 11, 500039. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC7775507/>
- Eggen, T. J. H. M., & Verhelst, N. D. (2011). *Item calibration in incomplete testing designs*. Psicologica, 32(1), 107-132. [peer-reviewed] <https://www.uv.es/revispsi/>
- Elliott, M., & Buttery, P. (2021). *Non-iterative conditional pairwise estimation for the rating scale model*. Educational and Psychological Measurement, 82(5), 989-1019. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC9386884/>
- Erik-Jan van Kesteren, Tom Bergkamp (2023). *Bayesian analysis of Formula One race results: disentangling driver skill and constructor advantage*. Journal of Quantitative Analysis in Sports 19(4), 273-293. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/>
- Ethan Baron, Nathan Sandholtz, Devin Pleuler, Timothy C. Y. Chan (2024). *Miss It Like Messi: Extracting Value from Off-Target Shots in Soccer*. Journal of Quantitative Analysis in Sports 20(1): 37-50 (DOI 10.1515/jqas-2022-0107); arXiv:2308.01523. [peer-reviewed] <https://arxiv.org/abs/2308.01523>
- Federico Crippa (2025). *Complementarities in Sparse Two-Sided Interaction Models*. arXiv preprint 2510.22884 (econ.EM), submitted 27 Oct 2025, revised 6 Aug 2026. [working-paper] <https://arxiv.org/abs/2510.22884>
- Ferrando, P. J. (2002). *Theoretical and Empirical Comparisons between Two Models for Continuous Item Response*. Multivariate Behavioral Research, 37(4), 521-542. [peer-reviewed] <https://pubmed.ncbi.nlm.nih.gov/26816326/>
- Ferrando, P. J. (2004). *Kernel-smoothing estimation of item characteristic functions for continuous personality items: an empirical comparison with the linear and the continuous-response models*. Applied Psychological Measurement, 28(2), 95-109. [peer-reviewed] <https://doi.org/10.1177/0146621603260678>
- Ferrando, P. J. (2009). *Difficulty, Discrimination, and Information Indices in the Linear Factor Analysis Model for Continuous Item Responses*. Applied Psychological Measurement, 33(1), 9-24. [peer-reviewed] <https://doi.org/10.1177/0146621608314608>
- Ferrando, P. J., Navarro-Gonzalez, D., & Morales-Vives, F. (2024). *Linear and Nonlinear Indices of Score Accuracy and Item Effectiveness for Measures That Contain Locally Dependent Items*. Educational and Psychological Measurement, 85(1), 60-81. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC11562926/>
- Fischer, L., Rohm, T., Carstensen, C. H., & Gnambs, T. (2021). *Linking of Rasch-Scaled Tests: Consequences of Limited Item Pools and Model Misfit*. Frontiers in Psychology, 12, 633896. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC8289883/>
- Ford, L. R. Jr. (1957). *Solution of a Ranking Problem from Binary Comparisons*. The American Mathematical Monthly, 64(8, part 2), 28-33. [peer-reviewed] <https://doi.org/10.1080/00029890.1957.11989117>
- Hamilton, A. H., Kalenkova, A., & Roughan, M. (2024). *Elo Ratings in the Presence of Intransitivity*. arXiv:2412.14427 [math.PR], University of Adelaide. [working-paper] <https://arxiv.org/abs/2412.14427>
- Jesper de Groote (2021). *Overtaking in Formula 1 during the Pirelli era: A driver-level analysis*. Journal of Sports Analytics 7(2): 119-137 (DOI 10.3233/JSA-200466). [peer-reviewed] <https://content.iospress.com/articles/journal-of-sports-analytics/jsa200466>
- Jesse Davis, Pieter Robberechts (2024). *Biases in Expected Goals Models Confound Finishing Ability*. arXiv:2401.09940 [cs.LG]. [working-paper] <https://arxiv.org/abs/2401.09940>
- Jesse Davis, Pieter Robberechts (2023). *Expected Metrics as a Measure of Skill: Reflections on Finishing in Soccer*. Machine Learning and Data Mining for Sports Analytics (MLSA) workshop, ECML-PKDD. [workshop paper (author list confirmed; contents not read this session)] <https://people.cs.kuleuven.be/~pieter.robberechts/repo/davis-mlsa23-xmskill.pdf>
- John Fry, Tom Brighton, Silvio Fanzon (2024). *Faster identification of faster Formula 1 drivers via time-rank duality*. Economics Letters 237, 111671. [peer-reviewed (referee-identified gap; not independently read this session)] <https://www.sciencedirect.com/science/article/pii/S0165176524001113>
- John M. Abowd, Francis Kramarz, David N. Margolis (1999). *High Wage Workers and High Wage Firms*. Econometrica 67(2), 251-333. [peer-reviewed] <https://www.jstor.org/stable/2999586>
- Jonathan Pipping, Tianshu Feng, Paul Sabin (2025). *Beyond Expected Goals: A Possession-Aware View of Chance Creation in Soccer (xG+)*. Wharton Sports Analytics and Business Initiative, University of Pennsylvania. [institutional research post] <https://wsb.wharton.upenn.edu/beyond-expected-goals/>
- Julien M. Hendrickx, Alex Olshevsky, Venkatesh Saligrama (2019). *Graph Resistance and Learning from Pairwise Comparisons*. Proceedings of ICML 2019, PMLR v97, 2702-2711. [peer-reviewed] <https://arxiv.org/abs/1902.00141>
- Kandanaarachchi, S., & Smith-Miles, K. (2023). *Comprehensive Algorithm Portfolio Evaluation using Item Response Theory*. Journal of Machine Learning Research, 24(177), 1-52. [peer-reviewed] <https://www.jmlr.org/papers/v24/20-1318.html>
- Koen Jochmans, Martin Weidner (2019). *Fixed-Effect Regressions on Network Data*. Econometrica 87(5), 1543-1560, DOI 10.3982/ECTA14605. [peer-reviewed] <https://arxiv.org/abs/1608.01532>
- Laszlo Csato (2015). *A graph interpretation of the least squares ranking method*. Social Choice and Welfare 44(1), 51-69. [peer-reviewed] <https://link.springer.com/article/10.1007/s00355-014-0820-0>
- Lee J. Cronbach, Nageswari Rajaratnam, Goldine C. Gleser (1963). *Theory of generalizability: a liberalization of reliability theory*. British Journal of Statistical Psychology 16(2): 137-163 (DOI 10.1111/j.2044-8317.1963.tb00206.x). [peer-reviewed] <https://onlinelibrary.wiley.com/doi/10.1111/j.2044-8317.1963.tb00206.x>
- Li, Z. (2015). *A Power Formula for the Mantel-Haenszel Test for Differential Item Functioning*. Applied Psychological Measurement, 39(5), 373-388. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC5978601/>
- Linacre, J. M. (1989). *Many-Facet Rasch Measurement*. MESA Press, Chicago. ISBN 0-941938-02-6. [textbook] <https://www.rasch.org/facet.htm>
- Linacre, J. M., & Wright, B. D. (n.d.). *MESA Memo 61: Facets Model for Judging*. rasch.org research memorandum. [blog-technical] <https://www.rasch.org/memo61.htm>
- Liu, X., Cao, P., Lai, X., Wen, J., & Yang, Y. (2023). *Assessing Essential Unidimensionality of Scales and Structural Coefficient Bias*. Educational and Psychological Measurement, 83(1), 28-47. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC9806515/>
- Loic Iapteff, Sebastian Le Coz, Maxime Rioland, Titouan Houde, Christopher Carling, Frank Imbach (2025). *Toward interpretable expected goals modeling using Bayesian mixed models*. Frontiers in Sports and Active Living 7:1504362. [peer-reviewed] <https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2025.1504362/full>
- Marek Kwiatkowski (2017). *Quantifying Finishing Skill*. StatsBomb blog (archived). [blog-technical] <https://blogarchive.statsbomb.com/articles/soccer/quantifying-finishing-skill/>
- Marianne Bitler, Sean Corcoran, Thurston Domina, Emily Penner (2021). *Teacher Effects on Student Achievement and Height: A Cautionary Tale*. Journal of Research on Educational Effectiveness 14(4), 900-924 (NBER Working Paper 26480). [peer-reviewed] <https://www.nber.org/papers/w26480>
- Martyn J. Andrews, Leonard Gill, Thorsten Schank, Richard Upward (2008). *High Wage Workers and Low Wage Firms: Negative Assortative Matching or Limited Mobility Bias?*. Journal of the Royal Statistical Society Series A 171(3), 673-697, DOI 10.1111/j.1467-985X.2007.00533.x. [peer-reviewed] <https://academic.oup.com/jrsssa/article/171/3/673/7085102>
- Nam, J.-H., Choi, B.-A., & Cho, E.-H. (2022). *Exploring and Developing a Scale Using Item Response Theory for Sport Psychological Skills in Speed Skaters*. International Journal of Environmental Research and Public Health, 19:8035. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC9265463/>
- Nihar B. Shah, Sivaraman Balakrishnan, Joseph Bradley, Abhay Parekh, Kannan Ramchandran, Martin J. Wainwright (2016). *Estimation from Pairwise Comparisons: Sharp Minimax Bounds with Topology Dependence*. Journal of Machine Learning Research 17(58), 1-47. [peer-reviewed (referee-identified gap; not independently read this session)] <https://jmlr.org/papers/v17/15-189.html>
- Park, J. Y., Joo, S. H., Cornillie, F., van der Maas, H. L. J., & Van den Noortgate, W. (2019). *An explanatory item response theory method for alleviating the cold-start problem in adaptive learning environments*. Behavior Research Methods. [peer-reviewed] <https://doi.org/10.3758/s13428-018-1166-9>
- Patrick Kline (2024). *Firm Wage Effects*. Handbook of Labor Economics Vol. 5 (NBER Working Paper 33084). [working-paper] <https://www.nber.org/papers/w33084>
- Patrick Kline, Raffaele Saggio, Mikkel Solvsten (2020). *Leave-Out Estimation of Variance Components*. Econometrica 88(5), 1859-1898, DOI 10.3982/ECTA16410. [peer-reviewed] <https://www.nber.org/papers/w26244>
- Pelanek, R. (2016). *Applications of the Elo rating system in adaptive educational systems*. Computers & Education, 98, 169-179. [peer-reviewed] <https://doi.org/10.1016/j.compedu.2016.03.017>
- Peng, P., Qu, L., Wang, Q., Wang, S., & Yan, T. (2025). *Maximum likelihood estimation in the sparse Rasch model*. arXiv:2501.07770 [math.ST]. [working-paper] <https://arxiv.org/abs/2501.07770>
- R. A. Bailey, Peter J. Cameron (2009). *Combinatorics of optimal design*. Surveys in Combinatorics 2009, eds. Huczynska, Mitchell & Roney-Dougal, LMS Lecture Note Series 365, Cambridge University Press, 19-73. [peer-reviewed] <https://www.cambridge.org/core/books/surveys-in-combinatorics-2009/>
- Raj Chetty, John N. Friedman, Jonah E. Rockoff (2014). *Measuring the Impacts of Teachers I: Evaluating Bias in Teacher Value-Added Estimates*. American Economic Review 104(9), 2593-2632. [peer-reviewed (not independently verified by the referee)] <https://www.nber.org/papers/w19423>
- Rajen D. Shah, Jonas Peters (2020). *The hardness of conditional independence testing and the generalised covariance measure*. Annals of Statistics 48(3): 1514-1538; arXiv:1804.07203. [peer-reviewed] <https://arxiv.org/abs/1804.07203>
- Rijmen, F., Tuerlinckx, F., De Boeck, P., & Kuppens, P. (2003). *A nonlinear mixed model framework for item response theory*. Psychological Methods, 8(2), 185-205. [peer-reviewed] <https://doi.org/10.1037/1082-989X.8.2.185>
- Robert Bajons, Lucas Kook (2025). *Rethinking player evaluation in sports: Goals above expectation and beyond*. arXiv:2509.20083 [stat.AP] (v1 Sep 2025, v2 May 2026). [working-paper] <https://arxiv.org/abs/2509.20083>
- Ryan S. Brill, Ronald Yurko, Abraham J. Wyner (2026). *Exploring the difficulty of estimating win probability: a simulation study*. Journal of Quantitative Analysis in Sports 22(1): 105-115 (DOI 10.1515/jqas-2024-0130); arXiv:2406.16171. [peer-reviewed] <https://arxiv.org/abs/2406.16171>
- Sahin, A., & Anil, D. (2017). *The Effects of Test Length and Sample Size on Item Parameters in Item Response Theory*. Educational Sciences: Theory & Practice, 17(1), 321-335. [peer-reviewed] <https://doi.org/10.12738/estp.2017.1.0270>
- Sameer K. Deshpande, Katherine Evans (2020). *Expected hypothetical completion probability*. Journal of Quantitative Analysis in Sports 16(2): 85-94; arXiv:1910.12337. [peer-reviewed] <https://arxiv.org/abs/1910.12337>
- Samejima, F. (1973). *Homogeneous case of the continuous response model*. Psychometrika, 38(2), 203-219. [peer-reviewed] <https://doi.org/10.1007/BF02291114>
- San Martin, E., Gonzalez, J., & Tuerlinckx, F. (2015). *On the unidentifiability of the fixed-effects 3PL model*. Psychometrika, 80(2), 450-467. [peer-reviewed] <https://pubmed.ncbi.nlm.nih.gov/24482314/>
- Schroeders, U., & Gnambs, T. (2025). *Sample-Size Planning in Item-Response Theory: A Tutorial*. Advances in Methods and Practices in Psychological Science. [peer-reviewed] <https://journals.sagepub.com/doi/10.1177/25152459251314798>
- Shane T. Jensen, Kenneth E. Shirley, Abraham J. Wyner (2009). *Bayesball: A Bayesian hierarchical model for evaluating fielding in major league baseball*. Annals of Applied Statistics 3(2): 491-520; arXiv:0802.4317. [peer-reviewed] <https://arxiv.org/abs/0802.4317>
- Shankar Ghimire, Justin A. Ehrlich, Shane D. Sanders (2020). *Measuring individual worker output in a complementary team setting: Does regularized adjusted plus minus isolate individual NBA player contributions?*. PLOS ONE 15(8), DOI 10.1371/journal.pone.0237920. [peer-reviewed] <https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0237920>
- Stephane Bonhomme, Elena Manresa, Thibaut Lamadon (2026). *A Users' Guide to Uncovering Worker and Firm Effects: The ABC of AKM*. arXiv preprint 2603.17034 (v1 17 Mar 2026, v2 9 Apr 2026). [working-paper] <https://arxiv.org/abs/2603.17034>
- Stephane Bonhomme, Thibaut Lamadon, Elena Manresa (2022). *Discretizing Unobserved Heterogeneity*. Econometrica 90(2), 625-643, DOI 10.3982/ECTA15238. [peer-reviewed] <https://arxiv.org/abs/2102.02124>
- Timothy B. Armstrong, Michal Kolesar, Mikkel Plagborg-Moller (2022). *Robust Empirical Bayes Confidence Intervals*. Econometrica 90(6), 2567-2602, DOI 10.3982/ECTA18597. [peer-reviewed] <https://arxiv.org/abs/2004.03448>
- Turner, H., & Firth, D. (2012). *Bradley-Terry Models in R: The BradleyTerry2 Package*. Journal of Statistical Software, 48(9), 1-21. [peer-reviewed] <https://doi.org/10.18637/jss.v048.i09>
- Tutz, G. (2024). *A Latent Trait Approach to the Measurement of Physical Fitness*. Measurement: Interdisciplinary Research and Perspectives, 23(4), 418-431. [peer-reviewed] <https://doi.org/10.1080/15366367.2024.2365082>
- Tutz, G., & Jordan, P. (2024). *Latent Trait Item Response Models for Continuous Responses*. Journal of Educational and Behavioral Statistics (2024), 499-532; preprint arXiv:2204.03841. [peer-reviewed] <https://arxiv.org/abs/2204.03841>
- Tutz, G., & Schauberger, G. (2015). *A Penalty Approach to Differential Item Functioning in Rasch Models*. Psychometrika, 80, 21-43. [peer-reviewed] <https://doi.org/10.1007/s11336-013-9377-6>
- Unattributed (JP3I editorial) (2023). *Ensuring Parameter Estimation Accuracy in 3PL IRT Modeling: The Role of Test Length and Sample Size*. JP3I (Jurnal Pengukuran Psikologi dan Pendidikan Indonesia). [low-tier-regional] <https://journal.uinjkt.ac.id/>
- Ursula Hebert-Johnson, Michael P. Kim, Omer Reingold, Guy N. Rothblum (2018). *Multicalibration: Calibration for the (Computationally-Identifiable) Masses*. Proceedings of the 35th International Conference on Machine Learning, PMLR 80: 1939-1948. [peer-reviewed] <https://arxiv.org/abs/1711.08513>
- Vahid Moghani (2026). *LeaveOutKSS: Leave-Out Variance Component Estimation for Two-Way Fixed Effects Models, v0.1.0*. CRAN (published 21 April 2026). [software (existence confirmed by the referee)] <https://cran.r-project.org/web/packages/LeaveOutKSS/index.html>
- van der Linden, W. J. (2006). *A Lognormal Model for Response Times on Test Items*. Journal of Educational and Behavioral Statistics, 31(2), 181-204. [peer-reviewed] <https://doi.org/10.3102/10769986031002181>
- Victor Esteban Jarosiewicz, David Gaddis Ross (2023). *Revisiting managerial 'style': The replicability and falsifiability of manager fixed effects for firm policies*. Strategic Management Journal 44(3), 858-886, DOI 10.1002/smj.3439. [peer-reviewed] <https://sms.onlinelibrary.wiley.com/doi/abs/10.1002/smj.3439>
- Virgil Carter, Robert Machol (1971). *Technical Note - Operations Research on Football*. Operations Research 19(2): 541-544. [peer-reviewed — METADATA NOT INDEPENDENTLY VERIFIED THIS SESSION] <https://pubsonline.informs.org/doi/10.1287/opre.19.2.541>
- Wu, H. (2016). *A Note on the Identifiability of Fixed-Effect 3PL Models*. Psychometrika, 81(4), 1093-1097. [peer-reviewed] <https://doi.org/10.1007/s11336-016-9519-8>
- Wu, W., Junker, B. W., & Niezink, N. M. D. (2022). *Asymptotic comparison of identifying constraints for Bradley-Terry models*. arXiv:2205.04341 [math.ST, stat.ME]. [working-paper] <https://arxiv.org/abs/2205.04341>
- Zopluoglu, C. (2022). *EstCRM: Calibrating Parameters for Samejima's Continuous IRT Model (R package v1.6), package and function documentation*. CRAN / rdrr.io. [blog-technical] <https://rdrr.io/cran/EstCRM/man/simCRM.html>
- Zopluoglu, C., & Lockwood, J. R. (2024). *A Comparative Study of Item Response Theory Models for Mixed Discrete-Continuous Responses*. Journal of Intelligence, 12(3), article 26. [peer-reviewed] <https://pmc.ncbi.nlm.nih.gov/articles/PMC10970766/>
