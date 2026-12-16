# Pre-registration — 2026 R8-R14 rebuild read-out

**Written:** 2026-09-23, before inspecting any completed rebuild output.  
**Status:** expectations frozen. The pipeline has not been run for this document. The 2026 artifacts currently on disk are mid-rebuild/stale and were used only to recover the pre-extension definitions and baselines.  
**Scope:** read-out only. This document neither promotes a model nor changes a published claim.

## 0. How these bands are to be used

The bands below are **engineering/audit bands, not confidence intervals**. “Clean-consistent” means that a result in the band can be explained without special pleading. “Red flag” means: stop interpretation, first assume stale coverage, a missed cap, row mismatch, changed specification, or a broken merge, and audit those possibilities before telling a sporting story. A red-flag value is not mathematically impossible under genuine outcomes.

Hard invariants outrank every numerical expectation:

1. The rebuilt historical R1-R7 rows must reproduce their old row identities, targets, and causal predictions except for an explicitly logged source-data repair.
2. New R8-R14 rows must have the intended feature-family coverage. A family that is all zero because missing values passed through `safe_diff(..., default=0.0)` is corruption even if row counts and aggregate scores look plausible.
3. Every pairwise probability output must satisfy `p(a>b) + p(b>a) = 1`; no intercept or asymmetric feature path may appear.
4. All comparisons must be on identical eligible rows. Coverage changes are reported before scores.
5. The headline rebuild must include the post-94 `speed_elo.csv`; otherwise the new rows can be silently removed by the warm-up filter.

There are two different persistence benchmarks and they must not be mixed:

- **2026-specific, identical-row persistence:** `35/72 = 48.61%` before extension. This is the benchmark for §1.
- **Held-out 2024-26 persistence:** `341/518 = 65.83%` before extension. This is the benchmark for §4. The roughly 65% all/held-out persistence rate is **not** the 2026 benchmark.

## 1. 2026 teammate-qualifying accuracy

**Frozen baseline:** teammate Elo `39/72 = 54.17%`; 2026-specific persistence `35/72 = 48.61%`.

### Expected direction and magnitude

My point expectation is **approximately flat to slightly higher for Elo**, around **54-56%**, with persistence around **48-51%** and an Elo-minus-persistence gap around **+4 to +7 percentage points**. The slight upward tilt is mechanistic, not a strong empirical claim: later rounds give Elo more current-regime observations on the same pairings, while persistence also receives more current-season history. Driver substitutions and within-season form can erase either benefit, so the honest directional hypothesis is “no large movement,” not “recovery.”

At roughly 140-150 eligible 2026 pair-events, ordinary outcome noise alone remains several percentage points. Doubling rows does not make the season decisive, especially because rows share weekends, teams, and drivers.

### Clean-consistent band

- Eligible `n`: **140-150** (centre roughly 145-147; report the exact raw and post-filter counts).
- Elo accuracy: **48-61%**.
- 2026-specific persistence: **42-57%**.
- Elo minus 2026-specific persistence: **-4 to +12 pp**.

This band is explicitly against the **2026-specific 48.61% persistence baseline**, not the approximately 65% all-season baseline. A result inside the band may still be substantively disappointing; “clean” is not “good.”

### Red flag band

- `n < 138` or `n > 152`;
- Elo below **42%** or above **67%**;
- 2026 persistence below **36%** or above **63%**; or
- an absolute Elo-persistence gap above **18 pp**.

The count failure is a hard pipeline red flag. The score thresholds are approximately “too extreme to narrate first”: audit coverage, zero-filled feature blocks, duplicated/reversed pairs, stale Elo coverage, target construction, and Madrid R14 before calling them regime change.

### Genuine information versus extension artifact

Report R1-R7 and R8-R14 separately. Genuine new information has all of the following shape: R1-R7 still gives `39/72` for Elo and `35/72` for persistence on the original matched rows; new feature distributions are non-degenerate; the new-block result is carried by realised R8-R14 outcomes rather than missing/defaulted inputs; and pairwise symmetry holds. A pooled move caused by R1-R7 predictions changing, new probabilities piling up at exactly 0.5, whole feature families becoming zero, or new rows disappearing at the `speed_elo_n_pre` merge is an extension artifact.

## 2. The 2026 KSS era-table cell (driver share of variance)

**Frozen baseline:** KSS driver share approximately **3.98%**, with the existing centred interval approximately **[1.58%, 7.38%]**, on 151 retained driver rows. It is the most extreme low cell alongside 2018 and helps pull the row-weighted pooled share toward 18%.

### Expected direction and magnitude

There is **no scientifically defensible directional prediction for the point estimate**. My centre is “roughly unchanged,” about **3-6%**, and I expect the interval/bootstrapped standard error to narrow by roughly `sqrt(2)` if the added weekends provide near-independent information.

Mechanism matters. R8-R14 mostly repeat the **same driver in the same team-season**. That improves measurement of those driver-car cells; it does not create the driver mobility needed to separate general driver ability from car effects. The point share can nevertheless move because:

- repeated teammate gaps alter the globally fitted driver effects;
- the 2026 cross-car dispersion can widen or compress, changing the denominator; and
- KSS's finite-sample noise subtraction changes as leverage and replication change.

Therefore “more rounds raised the driver share” must never be translated into “we learned more about transferable driver ability” without a mobility argument.

### Clean-consistent band

- 2026 retained rows: approximately **290-305**.
- KSS driver share: **0-10%**.
- Bootstrap standard deviation of the share: approximately **0.7-1.4 pp** (old value about 1.44 pp).
- If the point stays near 4%, a centred 95% interval roughly **2-7%** is the natural precision expectation; this interval is illustrative, not a required output.

### Red flag band

- The retained 2026 row count remains near 151, or does not roughly double;
- the KSS share is below **-10%** or above **20%**;
- bootstrap uncertainty is materially wider than before (share SD above **2 pp**) despite doubled event coverage; or
- several 2018-25 era cells move by more than about **5 pp** with no logged design/sample change.

KSS corrections can in principle produce negative variance components, so an outcome-only value cannot prove corruption. These are audit triggers. A large positive shift could be real car-field compression, and a negative shift could be a noisy leave-out correction; the component decomposition decides which.

### Genuine information versus extension artifact

Always print `var_driver_kss` and `var_car_kss`, not only their ratio. A higher share caused by lower 2026 car variance is not stronger driver identification. Separate:

1. a **frozen-coefficient/composition calculation** using the pre-extension fit on the extended 2026 row mix;
2. the **full refit** on R1-R14; and
3. the R8-R14 teammate-gap stability relative to R1-R7.

A move present only in (1) is row/composition weighting. A move from (1) to (2) is the effect of refitting global effects with more same-cell observations. Only stable new teammate-gap information in (3), with sensible leverage and unchanged old-season design, is genuine within-season information—and even then it is precision on driver-in-car cells, not new evidence about transferable ability.

## 3. Frozen regime-aware qualifying shrinkage (`scripts/74` / audit `126`)

**Frozen baseline:** `s_min = 0.6`, `K = 24`; 2026 average-ensemble log-loss approximately `0.728 -> 0.694`, delta approximately **-0.0337**. Shrinkage preserves every directional pick.

### Expected direction and magnitude

The combined 2026 improvement should **shrink toward zero**, with a point expectation for `LL_regime - LL_avg` around **-0.015 to -0.030**. R1-R7 used factors from 0.600 to 0.700; by R14 the factor reaches about 0.817. Later probabilities are therefore moved less toward 0.5. In addition, the base model may adapt as current-regime history accumulates, reducing the overconfidence that shrinkage was designed to correct.

This is a probability-score expectation only. Accuracy must remain exactly equal to the underlying average ensemble because positive shrink factors preserve the 0.5 decision boundary.

### Clean-consistent band

- Parameters exactly `s_min = 0.6`, `K = 24`.
- 2026 log-loss delta `LL_regime - LL_avg`: **-0.040 to +0.005**.
- Accuracy delta: **exactly 0** on identical non-tied rows.
- Shrink factor range over 2026: **0.600 to about 0.817**.

A small positive log-loss delta is allowed in the clean band: later correct/confident forecasts can make shrinkage mildly harmful without invalidating the frozen rule.

### Red flag band and the freeze test

Numerically, a delta below **-0.060** or above **+0.020** triggers an audit, but the log-loss delta by itself cannot establish that the freeze was violated.

The freeze is violated, or the row mapping is wrong, if **any** of these occur:

- printed/applied parameters differ from `(0.6, 24)`;
- any row fails `p_adj = 0.5 + (p - 0.5) * [0.6 + 0.4*min(1, tenure/24)]`;
- any non-tied directional pick changes;
- the historical R1-R7 probabilities/delta do not reproduce; or
- the tuning sample includes 2026.

No favourable aggregate delta can excuse one of those failures.

### Genuine information versus extension artifact

Report log-loss for R1-R7 and R8-R14 separately, plus the distribution of shrink factors. Genuine movement is a different score on the new outcomes under the exact frozen transform, while the old block reproduces. A change driven by re-estimated `(s_min, K)`, altered era tenure, stale `avg_quali_best_preds.csv`, R14's wrong Catalunya profile, changed row coverage, or sign changes is an extension artifact. Because R14 is one event, also show the delta with and without R14 if it is unusually influential.

## 4. Headline teammate Elo versus persistence (`scripts/123`)

**Frozen baseline, held-out 2024-26:** `n=518`; Elo `70.27%`; persistence `65.83%`; gap `+4.44 pp`; two-sided team-season cluster test `14/19`, `p=0.0636`.

### Expected direction and magnitude

The held-out pooled accuracies should both **fall by about 2 pp** because roughly 75 eligible new rows come from the weak 2026 regime, while the Elo-persistence gap should remain near **+4 to +5 pp**. Point expectation:

- held-out `n` about **593**;
- Elo about **68.2%**;
- held-out persistence about **63.7%**;
- gap about **+4.5 pp**.

This section uses the **held-out 2024-26 persistence benchmark of 65.83% pre-extension**, not the 2026-specific 48.61%. The pooled level decline is expected composition, not evidence by itself that 2024 or 2025 performance deteriorated.

### Clean-consistent band

- Held-out `n`: **590-598**; all-season `n`: roughly **1715-1725**.
- Held-out Elo: **66.5-70.0%**.
- Held-out persistence: **62.0-66.0%**.
- Elo minus persistence: **+2 to +7 pp**.
- Two-sided cluster p-value: ordinarily **0.019-0.167** if the discordant-cluster denominator remains 19 and at most one cluster changes sign; allow roughly **0.01-0.25** when ties entering/leaving the discordant set are included.

The centre for the two-sided cluster p-value is still **0.0636**. R8-R14 add no new team-season clusters. With 19 discordant clusters, one sign flip gives `15/19, p=0.0192` or `13/19, p=0.1671`. Thus crossing 0.05 is ordinary discrete variation, **not newly acquired cluster-level power**.

### Red flag band

- Held-out `n < 588` or `n > 602`, or all-season `n` does not rise by roughly the same post-filter increment;
- any 2024 or 2025 row-level score changes;
- the discordant-cluster denominator jumps far outside roughly **17-21** without a named tie/sign accounting;
- two-sided cluster `p < 0.004` or `p > 0.36` (roughly two or more net sign flips at a denominator near 19); or
- the cluster test treats newly added rounds from the same team-season as new clusters.

The p-value thresholds are “surprising enough to audit,” not logical impossibility. In particular, `p<0.05` is not itself a corruption flag: one cluster flip can produce it. It is a flag against the narrative that 77 more rows supplied 77 independent units of evidence.

### Genuine information versus extension artifact

Print the 2024, 2025, 2026 accuracies and each discordant team-season's old/new Elo-minus-persistence mean. A genuine p-value move must be traceable to named 2026 clusters whose additional outcomes flip or strengthen a sign, while 2024-25 are unchanged. A move caused by a larger cluster denominator, duplicated rows, different eligibility between models, missing R8-R14 Elo rows, or silently zero-filled features is an artifact. Report McNemar and driver-dyadic uncertainty separately; neither may be substituted for the cluster p-value. The dyadic interval is expected to narrow only slightly and still contain zero because no new drivers were added.

## 5. Cycle closure (`scripts/129`) — robustness only

**Frozen baseline:** `T68=118.703` on 68 df (`p_boot=0.00014`); `T22=53.745` on 22 df (`p_boot=0.00024`); `tau=0.0989 s`, 95% interval approximately `[0, 0.140] s`. The extension is structurally fixed at `T68 df 68 -> 70`, `Q_het df 46 -> 47`, `T22 df 22 -> 23`. It adds two pair-season edges, `(LAW, VER, 2026)` and `(LIN, TSU, 2026)`, but only `LIN|TSU` adds a distinct-pair closure df. That one closure df is inside the Red Bull ladder.

This re-run is **EXPLORATORY ROBUSTNESS, NEVER CONFIRMATION**, regardless of its p-value. The 13 existing 2026 edges mostly gain repeated events; those are not 13 new closure degrees of freedom.

### Expected direction and magnitude

There is no strong directional prediction for `tau`; the point expectation is near **0.10 s** with a similar or narrower interval. If the original signal is not thin-edge noise, increased weights on the same edges should leave `T22` at a similarly extreme standardised magnitude. A raw `T22` around **50-60** on 23 df and bootstrap p still below **0.005** is the centre. `T68` should remain roughly **110-135** on 70 df.

### Clean-consistent band

- Topology exactly `T68/Q_het/T22 df = 70/47/23`, 113 pair-seasons, 66 distinct pairs, 44 drivers, one component.
- `tau`: **0.075-0.125 s**.
- `T22`: **45-70** on 23 df, with `p_boot < 0.01`.
- `T68`: **105-140** on 70 df.

Passing this band means only “the exploratory rejection is robust to sharpening the overlapping 2026 edges.” It does not upgrade provenance or confirmation status.

### “Weakening” — frozen numerical definition

The result will be reported with the **same prominence as the original rejection** if **any one** of the following occurs:

1. `tau <= 0.075 s` (at least about a 24% fall from 0.0989 s);
2. `T22 <= 43.0` (at least about a 20% raw-statistic fall despite df increasing 22 -> 23); or
3. `T22 p_boot >= 0.01` (at least roughly a forty-fold weakening from 0.00024).

A **major reversal** is `tau <= 0.060 s` or `T22 p_boot >= 0.05`. For orientation, the chi-square 5% critical value at 23 df is about 35.2, but the frozen bootstrap critical value—not the chi-square approximation—is authoritative.

These are separate triggers: a stable `T22` does not hide a materially lower `tau`, and a stable `tau` does not hide a materially weaker `T22`. `T68` may not be used to override weakening in the additivity-specific `T22`.

### Red flags and genuine information versus extension artifact

There is **no defensible outcome-only corruption band** for `T22` or `tau`: only one new closure df exists, it is selection-confounded, and genuine new gap means can move the weighted statistic. The hard corruption red flags are structural:

- df not exactly `70/47/23`;
- graph counts not exactly `113/66/44/1` (pair-seasons/pairs/drivers/components);
- the two named new edges or the 13 expanded 2026 edges are absent;
- the output retains the old `68/46/22` df or is byte-for-byte the old result; or
- the R1-R7 snapshot no longer reproduces the old statistic under the old specification.

To distinguish information from mechanics, report three views:

1. the exact R1-R7 snapshot under the old graph/weights (must reproduce baseline);
2. a **common-edge reweighting view** that keeps old edge means while applying the extended counts/variance machinery; and
3. the full R1-R14 result, decomposed into ladder-internal, non-ladder, and between-ladder components.

The difference between (1) and (2) is mechanical precision/reweighting. The difference between (2) and (3) is information in the new gap outcomes plus the two new edges. A change confined to the ladder is real information about that ladder but remains selection-confounded and cannot be generalized as confirmation of global non-additivity. Feature-extractor caps and the Madrid track profile should not affect script 129, which uses qualifying gaps; if they do, the data path is not the frozen one.

## 6. Locked read-out order

When the rebuild finishes, report in this order so favourable scores cannot distract from corruption:

1. row counts, coverage, historical-row hashes/identity checks, missingness and zero-family diagnostics;
2. pairwise symmetry and matched-row checks;
3. frozen-parameter and graph-topology invariants;
4. R1-R7 versus R8-R14 block results;
5. the five point estimates with uncertainty and the bands above;
6. every weakening trigger, even if another metric improves.

No single favourable number can clear a failed invariant.
