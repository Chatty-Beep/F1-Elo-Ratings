> **HANDOFF GATE — read before running anything. Not part of the pre-registration.**
>
> **`scripts/123_headline_reproduction.py` MUST NOT be run until `run_axis_elo.sh` has
> rebuilt `data/processed/speed_elo.csv` from `scripts/94_build_speed_elo.py`.**
>
> As of 2026-09-23 `speed_elo.csv` holds 2026 rounds 1-7 only (mtime Jul 30), while
> `weekend_driver_table.csv` holds rounds 1-14. Script 123 left-merges Elo onto the
> teammate-pair table; R8-14 rows would get NaN `n_a` / `n_b`; the warm-up filter
> `(P.n_a > 0) & (P.n_b > 0)` is False for NaN, so **all ~77 new rows would be dropped
> silently** and the script would return a clean, convincing null that looks like "the
> extension changed nothing". `scripts/94` is in `run_axis_elo.sh`, **not** in
> `run_full_pipeline.sh`, which tops out at 74 — so a full-pipeline run alone does not
> satisfy this gate.
>
> §6a's re-run of `scripts/129` is not affected by this specific trap (129 reads only
> `weekend_driver_table.csv`), but it should still wait for a clean completed rebuild.
>
> Status 2026-09-23: work **stood down by user instruction**; step 4 deferred, not
> cancelled. Predictions registered in `research/REBUILD_ORDER.md` are frozen as
> written and are not to be revised on resumption.

---

# Pre-registration — confirmatory cycle-closure test on the 2026 R8-14 extension

**Author:** the author. **Written:** 2026-09-23.
**Status at time of writing:** the evaluation outcomes have NOT been inspected. See §5.
**Requested by:** the project lead.

---

## VERDICT, STATED FIRST

**The confirmatory test is NOT VIABLE, and the reason is structural, not a matter of
power tuning.** The 2026 R8-14 extension supplies **exactly one (1) new additivity
degree of freedom** against the 22 the exploratory test already used — and that single
df lies **entirely inside the Red Bull ladder**, the one part of the graph the original
analysis deliberately set aside as diagnostic-only.

I proposed this test. I was wrong, and I was wrong by a milder version of the same
category error I had flagged in the project framing one message earlier: I wrote
that R8-14 are "fresh pair-seasons". They are overwhelmingly **fresh events on
pair-seasons that already existed**. Additivity df comes from *cycles*, cycles come from
*drivers changing teams*, and rounds added inside a season produce almost none.

This document is therefore a pre-registered negative. §§1-4 are written in full anyway,
because (a) the project lead asked for a specification that cannot be adjusted after the
fact, and (b) §6 registers a **non-confirmatory robustness re-run that IS worth doing**,
and that fallback needs its decision rule frozen just as much — otherwise it will be
reported as confirmation later.

---

## 0. The structural finding, with the numbers

I independently re-derived the graph topology of `scripts/129_cycle_closure_test.py`
`load_edges()` (pair-season edge = unordered driver pair x season; a team-event
contributes an edge only if exactly two drivers have a non-null, non-zero
`quali_delta_sec`). Replicating the pre-extension state by truncating 2026 at R7:

| state | K (pair-seasons) | P (distinct pairs) | V (drivers) | C (components) | T68 = K-V+C | Q_het = K-P | T22 = P-V+C |
|---|---|---|---|---|---|---|---|
| through 2026 **R7** (as tested) | 111 | 65 | 44 | 1 | **68** | **46** | **22** |
| through 2026 **R14** (extended) | 113 | 66 | 44 | 1 | **70** | **47** | **23** |

The first row reproduces 129's published 68 / 46 / 22 **exactly**, which is the evidence
that my replication of the specification is faithful. The extension therefore delivers:

- **+2 total df** (T68: 68 -> 70)
- **+1 additivity / closure df** (T22: 22 -> 23)
- **+1 season-invariance df** (Q_het: 46 -> 47)
- **+0 drivers**; the graph stays one component

The two new pair-season edges are **(LAW, VER, 2026)** and **(LIN, TSU, 2026)**. Only
`LIN|TSU` is a new *distinct pair*, so only it contributes closure df; `LAW|VER` already
existed in an earlier season and contributes invariance df. Thirteen existing 2026 edges
gained events (e.g. `NOR|PIA` n 7 -> 14, `HAM|LEC` n 7 -> 14).

**Why no restriction to fresh outcomes can recover more.** The closure df of the
**2026-only subgraph is exactly 0** (K=13, V=23, C=10 -> 13-23+10 = 0), and identically 0
for the R8-14-only subgraph. This is not an accident of this season: a single-season
teammate graph is a near-perfect matching, so it contains no cycles at all. Every cycle in
this design routes through **at least one edge from an earlier season** — i.e. through
outcomes that were already seen when the specification was written. There is no statistic
restricted to genuinely fresh outcomes that carries more than the 1 new closure df, and
even that one borrows already-seen edges to close its cycle.

**And that single df is a ladder df.** All four multi-driver-team edges in 2026
(`HAD|VER`, `LAW|VER`, `LAW|LIN`, `LIN|TSU`) are Red Bull Racing / Racing Bulls. The new
cycle is therefore entirely inside the promotion ladder — the subgraph whose 6 of 22 df
129 reports as confounded with promotion selection, and whose between-ladder contrasts it
labels **diagnostic only**. Confirming an additivity rejection on a ladder-only df would
confirm the weakest part of the original result, not its core.

---

## 1. The frozen specification

Taken verbatim from `scripts/129_cycle_closure_test.py` as it stands on 2026-09-23.
**Nothing in this section may be adjusted after the evaluation data are seen. No
re-tuning, no alternative weighting, no threshold selection, no post-hoc df choice.** If
any element below proves impossible to execute as written, the test is abandoned and
reported as abandoned — it is not repaired.

**Unit.** Pair-season edge `e` = unordered driver pair `{a,b}` (alphabetical) within one
season. `g_e` = mean over the `n_e` shared events of `quali_time_a - quali_time_b`
(seconds, positive = `a` slower). Team-events with other than exactly two non-null,
non-zero `quali_delta_sec` rows are excluded.

**Model (H0).** `g_e = theta_a - theta_b + eps_e`, `Var(eps_e) = 1/w_e`, with
`w_e = n_e / (phi_e * s~_e^2)`. Design rows are antisymmetric with no intercept, so
`p(a>b)+p(b>a)=1` holds by construction.

**Variance moderation.** Empirical-Bayes scaled-inverse-chi2 prior `(d0, s0^2)` by the
Smyth (2004) estimator; per-edge variance is the posterior **MEAN**,
`(d0*s0^2 + (n-1)*s^2)/(d0 + n - 3)`, so `n = 1` edges receive the pooled prior mean.
Posterior mode is **not** permitted as a substitute.

**Serial inflation.** `phi_e` from the pooled within-edge lag-1 autocorrelation of
standardised deviations, against a within-edge permutation null (`min_n = 3`,
`n_perm = 2000`).

**Statistics.** Quadratic forms in `g`, with overlapping-cycle dependence handled exactly
by projection onto the cycle space (any full-rank basis with its full covariance yields
the identical value):
`T68 = K - V + C` total lack-of-fit (**PRIMARY**); `Q_het = K - P` season-invariance;
`T22 = P - V + C` **additivity**; `T68 = T22 + Q_het` exactly.
`T22_RE` recomputed with weights `1/(1/w_e + tau^2)`, `tau^2` by DerSimonian-Laird from
`Q_het`. Post-extension these df become 70 / 47 / 23 mechanically; that is a consequence
of the frozen construction, not a choice.

**Null distribution.** Studentised within-edge bootstrap imposing H0, preserving every
`n_e`, the graph and the per-edge variance; `sqrt(n/(n-1))` small-sample correction;
moving blocks of length 4 in date order for `n >= 8`; pooled standardised draws for
shorter edges. `B_NULL = 50_000`. `SEED = 20260911` unchanged.

**Sensitivity.** The research brief's homoskedastic weighting `n / sigma_E^2`, which has
no free choices, is reported alongside as in the original.

---

## 2. The evaluation set

Defined so that no discretion remains later.

**Included:** the pair-season edges of the extended graph that did not exist in the
through-2026-R7 graph — i.e. exactly `(LAW, VER, 2026)` and `(LIN, TSU, 2026)` — together
with the single closure df they induce (`LIN|TSU`) and the single invariance df
(`LAW|VER`). Formally: the evaluation statistic is the increment
`T70 - T68` recomputed on the same extended weights, decomposed into its
`T23 - T22` additivity part and `Q47 - Q46` invariance part.

**Excluded:** every df present in the through-R7 graph. The additional events accruing to
the 13 pre-existing 2026 edges are **not** fresh for confirmatory purposes — those edges
were in the exploratory run, and re-weighting them with more events sharpens an
already-seen quantity rather than supplying an independent draw.

**Row eligibility** is whatever §1's loader produces, with no manual inclusion or
exclusion of any driver, team or round.

---

## 3. Pre-declared decision rule

Registered in advance, and — given §0 — pre-emptively superseded by §4.

- **CONFIRMS** — the incremental additivity statistic rejects at `alpha = 0.05` under the
  frozen bootstrap null, AND the estimated `tau` from the extended fit lies within the
  exploratory 95% CI `[0, 0.14]` s, AND the sign of the incremental closure residual
  agrees with the exploratory fit.
- **FAILS TO CONFIRM** — the incremental statistic does not reject, AND the pre-declared
  power in §4 is `>= 0.80`. *(This branch is unreachable; see §4. It is written to make
  the unreachability explicit rather than to leave a gap.)*
- **INCONCLUSIVE** — anything else, which per §4 is the certain outcome.

**Binding reporting rule.** The power figure from §4 is printed beside the result in every
venue it appears, without exception, per the project's standing rule and
`RESEARCH_BRIEF.md` failure-mode 4. A p-value from this test **may not** be quoted
without it.

---

## 4. Power analysis, computed before running

**The df-count argument, which needs no modelling assumptions and is the one to rely on.**
`scripts/129` already reports the power of the **full** 22-df additivity statistic, on the
full graph, against an iid driver x team-season interaction:

| interaction sd | 0.05 s | 0.07 s | 0.10 s |
|---|---|---|---|
| T22 (22 df) | 12% | 21% | 44% |
| T68 (68 df) | 28% | 59% | 94% |

The estimated interaction scale is `tau = 0.099 s` (95% CI 0 to 0.14). **At the estimated
tau, the complete 22-df additivity test is already only ~44% powered.** The confirmatory
increment has **1 df** — roughly one twenty-second of that information, and on two edges
of `n = 3` events each, the shortest in the 2026 graph. No aggregation, weighting or
resample count changes this; it is a property of how much independent closure information
the new rounds contain.

**A supporting approximation.** Modelling the closure statistic under the random-effects
alternative as `(1 + tau^2/v_bar) * chi2_k` with `v_bar = phi * sigma_E^2 / n_e`,
`sigma_E = 0.62`, `phi = 1.10`, `alpha = 0.05`:

| scenario | df | n/edge | tau | power |
|---|---|---|---|---|
| **increment: new closure df only** | **1** | **3** | **0.099** | **5.8%** |
| increment, optimistic tau | 1 | 3 | 0.140 | 6.6% |
| increment: closure + invariance | 2 | 3 | 0.099 | 6.1% |
| fresh-prediction variant (§6b), 13 edges | 13 | 7 | 0.099 | 11.6% |
| fresh-prediction variant, optimistic tau | 13 | 7 | 0.140 | 20.5% |

This approximation is **conservative and known to understate**: it returns ~56% for T68 at
tau = 0.099 where 129's own simulation engine reports 94%, because a driver x team-season
interaction enters several edges coherently rather than independently. Even granting the
same ~1.7x understatement, the increment lands near **10%**, not 80%. The df argument
above is the load-bearing one; this table is order-of-magnitude support.

**Declared power of the confirmatory test: ~6%, and under no defensible assumption above
~15%.** A test powered at 6% cannot confirm anything: a non-rejection is uninformative by
construction, and a rejection at that power is far more likely to be a fluke than a
signal. **Recorded in advance so it cannot be presented as a surprise afterwards.**

---

## 5. Non-inspection statement

At the time of writing I have **not** inspected the evaluation set's outcomes, and no
closure or additivity statistic has been computed on the extended data by me or, so far as
the project lead has stated, by anyone.

To build §0 and §4 I read `data/processed/weekend_driver_table.csv` for
`season`, `round`, `team`, `driver` and — only as the non-null / non-zero **eligibility
mask** that §1's loader applies — `quali_delta_sec`. **No gap value, and no function of
the gap values, was computed, printed or observed.** Everything in §0 is a count: edges,
pairs, drivers, components, events per edge, team labels. That is design information, not
outcome information, and inspecting it is what a power analysis requires. I record the
distinction explicitly so a later reader can check it rather than take my word.

`scripts/129_cycle_closure_test.py` was read in full. Its published results
(T68 = 118.7, T22 = 53.7, p = 0.0001 / 0.0002, tau = 0.099) were already
recorded before this task and are not evaluation-set outcomes.

I have not run `scripts/129`, have written nothing to `data/processed/`, and have not
edited `REPORT.md`, `RATINGS_FINAL.md` or `RESULTS.md`.

---

## 6. What to do instead — also pre-registered, so it cannot be spun later

### 6a. Re-run `scripts/129` unchanged, labelled ROBUSTNESS, never CONFIRMATORY

Worth doing, and cheap. The 13 pre-existing 2026 edges roughly double their event counts,
halving their measurement variance; `T68` goes to 70 df and `T22` to 23. This cannot
confirm the rejection — the edges were already seen — but it is a real and informative
sensitivity check, and it is pre-registered here with its interpretation fixed:

- If `T22` still rejects at similar magnitude and `tau` stays near 0.099 with a CI of
  similar or narrower width: the rejection is **not** an artifact of thin, noisy 2026
  edges. Report as **robustness passed**, explicitly not as confirmation.
- If `tau` falls materially and `T22` weakens toward non-rejection as the 2026 edges
  sharpen: that is evidence the original rejection drew disproportionately on
  measurement noise in short edges. **This outcome must be reported with the same
  prominence as the original rejection.** It is the single most valuable thing the
  extension can produce for this question.
- The **exploratory** label stays either way. A re-run on overlapping data does not
  upgrade it.

### 6b. The fresh-prediction variant, and why I am registering it as NOT worth running

Freeze `theta_hat` from the through-R7 fit, predict each 2026 edge's R8-14-only mean gap,
and test over-dispersion of the standardised residuals: 13 df of genuinely fresh outcomes.
I am recording this so nobody proposes it later as a new idea. It should not be run, for
two reasons. Its power is ~12% (§4). And it does not isolate additivity: for 11 of the 13
edges the `theta` contrast is dominated by that same edge's own R1-7 mean, so the test is
mostly "does the first-half teammate gap predict the second-half teammate gap" — a
within-season stability check that conflates additivity failure with ordinary car
development and driver form. Only 2 edges carry any closure content at all.

### 6c. The confirmatory test needs new cycles, and new cycles need a new season

`84`'s original statement stands and this pre-registration does not weaken it. A
confirmatory cycle-closure test needs **new cycles**, and new cycles need **drivers
changing teams** — which is a between-season event in this sport. More rounds of 2026
never will supply them.

**But "2027" is not the answer either.** §8, written after this section and on the
project lead's instruction to pre-register 2027, measures how much closure df a season
actually delivers and finds that one season is nowhere near enough. §8 supersedes the
implication here that the 2027 grid resolves this. The sentence is left in place, struck
through by this note, rather than quietly rewritten.

---

## 7. Approval

This memo makes no claim about additivity. It fixes a specification, declares a power, and
records that the declared power makes the confirmatory test uninformative. It changes no
published document.

**Recommendation to the project lead:** do not run the confirmatory test; authorise §6a as
robustness only, with its interpretation as frozen above; and read §8 before committing
the project to a 2027 confirmatory test, because the answer there is not the one either of
us expected.

---

## 8. The 2027 pre-registration — and why it is not a 2027 pre-registration

Added 2026-09-23 on the project lead's instruction to "commission the 2027
pre-registration now, against the frozen spec, while the reasoning is fresh". I did the
power arithmetic first, as §4 requires. It does not support a single-season test.

### 8a. How much closure df a season actually delivers

Measured, not assumed. Appending each season in turn to the graph and recording the
increment in the additivity df `T22 = P - V + C` (structure only; no outcomes):

| season | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|
| **new closure df** | 1 | 2 | 3 | 2 | 4 | 1 | 7 | 3 |
| new "Stratum A" pairs* | 0 | 0 | 2 | 2 | 4 | 0 | 6 | 2 |

\* new distinct pairs whose two drivers were already connected through **strictly prior**
seasons — the only edges that carry genuine out-of-sample closure content.

**Mean 2.9 closure df per season** (range 1-7). A full 2027 season is therefore worth
about **3 closure df**, against the 22 the exploratory test already used.

### 8b. Power at that rate

Calibrating the §4 approximation against `scripts/129`'s **own** simulation engine — which
reports 94% at 68 df and 44% at 22 df for interaction sd 0.10 — brackets the effective
scale at `r = 0.52` to `0.73`. The two calibrations disagree, so both are carried:

| new closure df | ~seasons | power (T68-calibrated) | power (T22-calibrated) |
|---|---|---|---|
| 1 | 0.3 | 13.7% | 11.2% |
| **3 (one season, ~2027)** | **1.0** | **21.2%** | **16.1%** |
| 6 | 2.1 | 29.8% | 21.8% |
| 12 | 4.1 | 43.6% | 31.1% |
| 22 | 7.6 | 61.1% | 44.0% |
| 45 | 15.5 | 84.2% | 65.9% |
| 60 | 20.7 | 91.6% | 75.7% |

**80% power needs 39 to 68 new closure df — 13 to 23 further seasons of racing.**
A 2027-only confirmatory test would be declared, in advance, at **16-21% power**. That is
three times the 2026 increment and still not a test: it is the same failure this memo was
written to prevent, merely postponed by six months.

### 8c. The other lever is closed by construction

Power rises with events per edge as well as with df, since `r = tau^2 * n / (phi *
sigma_E^2)`. That lever does not exist here:

| closure df | events/edge needed for 80% | seasons of racing |
|---|---|---|
| 3 | 292 | 12.2 |
| 6 | 134 | 5.6 |
| 12 | 73 | 3.0 |
| 22 | 47 | 1.9 |

A pair-season edge cannot hold more than one season of events — that is what "pair-season"
means. Even 22 df would need ~47 events inside a single season against a ~24-race calendar.
Adding sprint sessions or a second outcome axis might buy a factor under 2 in effective
`n`; the table needs a factor of 3 to 20. **The lever is closed.**

### 8d. What is therefore registered for 2027

Not an annual test. Registering one and looking each March would add multiplicity to a
procedure that is underpowered to begin with — the worst combination available.

**Registered instead: a single test at a pre-declared accumulation gate.**

- **The statistic and every nuisance choice** are §1, unchanged, with one tightening the
  confirmatory version requires: `d0`, `s0^2`, `phi` and `sigma_E` are **frozen at their
  through-2026 values** and not re-estimated on the evaluation seasons. `scripts/129`
  estimates nuisances on the full sample and flags that as "the one place later data
  touches an earlier forecast"; for a confirmatory test that is not acceptable.
- **Evaluation set:** all Stratum-A edges accumulated from 2027 onward — new distinct
  pairs whose endpoints were connected through strictly prior seasons. Stratum B
  (recurring pairs) is reported separately as season-invariance and is **not** the
  additivity test.
- **The gate:** the test is run **once**, in the first off-season in which the accumulated
  Stratum-A closure df reaches **39**. Evaluated on announced lineups, which are design
  information and public before each season starts, so the gate can be checked without
  touching an outcome. At the historical rate that is **around 2040**.
- **Decision rule:** as §3, with the power figure from §8b recomputed at the realized df
  and printed beside the result.
- **If the gate is never reached**, the additivity rejection stays exploratory
  permanently, and that is reported as the finding rather than as a pending item.

### 8e. The honest conclusion, which the project should publish

**The exploratory label on the additivity rejection is, for practical purposes,
permanent.** No confirmatory cycle-closure test is reachable on any planning horizon. That
is a real result about the limits of this design, and it belongs in the published record
next to the rejection itself — not carried indefinitely as "awaiting confirmation", which
implies a confirmation that is coming. It is the same shape as the project's existing
finding that a validated cross-team rating is structurally unreachable: the honest move
there was to state the limit rather than weaken the bar, and it is the honest move here.

Note also what this does **not** say. The additivity rejection itself is not weakened.
`84`'s provenance audit established that every real-data construction rejects, that the
one post-hoc change moved the statistic *against* rejection (T68 131.2 -> 118.7), and that
the brief's own free-choice-free homoskedastic weighting rejects at T22 = 50.3 on 22 df.
The result is well-evidenced. What §8 establishes is that it cannot be *upgraded* by
waiting.

### 8f. If confirmation genuinely matters, change the test, not the calendar

Offered as a direction for scoping, **not** as a recommendation to build — it needs its
own design review by whoever owns that lane.

The closure test discards almost everything in the data: it compresses each pair-season to
a single mean `g_e` and then uses only the cycle space, 22 df out of 113 edges built from
~1,676 event-level observations. The substantive question — is there a driver x
team-season interaction — can instead be posed as a **variance component estimated at row
level**, which is where the df are. `scripts/124` already established that row-level
leave-out estimation is applicable on this design (observation leverage max 0.53, n/p =
11), which is the technical objection that would otherwise kill it. Whether an interaction
variance component is identifiable there, and against what null, is exactly the question a
design review should answer before anyone writes code.

**What should not happen is a 2027 run of this test at 16-21% power.** That is the
specific outcome this memo exists to prevent.

### 8f CLOSED — reviewed and rejected on identifiability (independent review, 2026-09-23)

The design review returned **DO NOT BUILD**, and on stronger grounds than the ones I
raised:

> DO NOT BUILD the proposed row-level interaction test. It relocates the driver-season
> confound; it does not resolve it. Repeated observations can identify persistent
> departures from a restricted mean model, but cannot attribute those departures to
> driver x team-season compatibility when driver-season effects are also allowed.

> There is no identified structural interaction target, no applicable inherited KSS
> guarantee, and no demonstrated new information source. A descriptive persistent-deviation
> model would be a different task, and script 129 already addresses much of it. I do not
> recommend commissioning a duplicate under the name of confirmation.

**Attribution, stated precisely so the writeup does not blur it.** the independent review rejected the
proposal on **identification** — the driver-season / driver x car-season confound is
relocated rather than resolved. That is a different and stronger argument than my
effective-df concern (that ~1,676 rows are ~113 pair-seasons observed repeatedly, so
repeated observation buys precision rather than crossover information). My df point was
**not** adjudicated by this review; it is neither confirmed nor refuted by it, and it
should not be reported as having been independently validated.

**Consequence.** §8f is closed, and with it the last identified route to upgrading the
additivity rejection. §8e's conclusion is therefore terminal, not provisional: the
exploratory label is permanent, the accumulation gate of §8d is the only registered path,
and the one proposed alternative estimator has been reviewed and rejected on
identifiability rather than on power. Nothing in this section weakens the rejection
itself.
