# Independent R8–R14 read-out — 2026-12-05

**S1 disposition: the standalone teammate Speed Elo versus persistence comparison is verified on the released R14 snapshot. The rebuild as a whole does not clear the hard invariants.** The selected qualifying ensemble uses unreviewed practice in fitting and race information unavailable at the qualifying forecast cutoff. Madrid cluster missingness is turned into a numeric zero. A separate stage 07 pairwise model fails the required swap check. No archival pre-R14 prediction snapshot exists to clear historical key and prediction identity. These are acceptance findings regardless of numeric bands.

## Coverage and hard invariants

Inputs were the author's released `data/processed/_pre_season_snapshot`, dated pre-run summary/event references where available, and raw inputs for independent refits. No output from the L3 verifier was used in the checks.

1. **Historical reproduction — unresolved and nonexact for regime loss.** The R7 prefix of the released Speed Elo cohort reproduces the frozen 2026 count and both hit counts: 72, 39 Elo and 35 persistence. The R7-prefix held-out count is 518. The 2024/2025 rows below are independently scored on the released files. The prefix/full comparison slices a single snapshot, so it cannot establish separate historical row identity. The historical regime event counts reproduce, but every dated R1–R7 event loss differs slightly. The largest changes are 2.26e-5 for average and 1.18e-5 for regime. Frozen aggregate delta −0.033592400 versus rebuilt −0.033590872. A cause was not isolated. No frozen per-row forecast or Speed Elo snapshot was saved (`research/CLOSING_POINT.md`, L3 status, and `PREREG_rebuild_readout.md:11–17,121–129`).
2. **Feature coverage — manual rebuild present, Madrid fallback fails.** The weekend table and Speed Elo each have 296 unique 2026 driver-event keys and cover all 14 rounds. Across R8–R14 the lagged sector, degradation and racecraft columns have values on all 150 weekend rows, and temperature/humidity are populated. For each observed sector-gap column the missing counts from R8 through R14 are 2, 0, 4, 1, 4, 2, 2. Lagged soft compound counts are 6, 6, 6, 16, 11, 11, 8. These are measuredness findings, and bounded source miss counts were noted in the pre-flight. Both Madrid cluster histories are missing on 18/18 rows. The selected ortho and GBM map those histories to zero (`scripts/33_pairwise_orthogonal_signals.py:42–43,103–104`, `scripts/35_pairwise_gbm.py:38,96`). D1 separately works: stage 10 logs 18/18 qualifying and 16/16 race directions absent from its conditioned member at Madrid (`data/interim/run_logs/10_blend_pairwise_models.log:1–2,10–11`).
3. **Probability symmetry — verified for the selected avg/regime outputs, fails for stage 07.** The released 2026 directed output sweep checked 241 files. Of these, 238 two-orientation files had complete reversed keys and complementary probabilities within 1e-6. Three are one-orientation outputs: the regime diagnostic is an explicit canonical projection (`74:96–102,179–194`); the two stage 07 canonical outputs use a centered scaler, an intercept and sigmoid calibration (`07:141–149`). My read-only R13 refits reproduce the written probabilities within 5.56e-17. Reversing all model features gives maximum absolute complement errors of 0.010997 for qualifying and 0.011777 for race, with all 11 and 10 R13 pairs respectively outside tolerance. Stage 07 also has no Madrid output after its feature drop (`07:162–165`). The shipped-file sweep silently excludes groups without both rows (`scripts/test_pairwise_symmetry.py:61–67`).
4. **Matched rows — verified for the headline and selected avg/regime comparison.** The headline compares the same 1,720 eligible pair-events and uses a common 593 held-out subset. The canonical qualifying average/regime comparison covers 148 2026 pairs, or 296 directions, with identical keys and targets. All six selected base members supply those keys and targets. The reconstructed clipped mean matches every saved forecast to 1.11e-16. Candidate selection still took place on full-history outcomes and candidate-specific inner joins (`42:71–129`). The actual selected average is `prior_ortho_margin_elo_field_gbm`, and its orthogonal winner is `ortho_plus_practice_l1_strong` (`data/interim/run_logs/42_simple_average.log:12`, `data/interim/run_logs/33_pairwise_orthogonal_signals.log:19304`). SHA-256 and a keyed comparison against the same L1/C=.1 stage-33 specification without practice show 292 of 296 directional 2026 probabilities differ by more than 1e-4, maximum 0.0128164, including one changed canonical pick. Historical training retains observed practice despite no 2026 practice values. The winner uses same-race sector spreads (`33:128–134,154–157,213,230`). These outputs cannot close the required causal and no-practice checks.
5. **Post-94 artifact — verified independently.** Zero unmatched 2026 driver-event keys, zero missing or invalid Elo snapshots in the eligible-pair construction, and zero predictor ties. Of 1,751 raw pair-events, 1,720 are eligible. For 2026 the count is 148 raw → 147 eligible. R1–R7 contributes 73 raw → 72, from one R1 warm-up. R8–R14 contributes 75 → 75, including 9 R14 pairs. Both predictions are finite on the shared cohort. This rules out the R8–R14 stale-Speed-Elo drop for this snapshot.

## §§1 and 4 — teammate Speed Elo versus persistence

| Slice | Eligible pairs | Elo correct | Persistence correct | Gap |
|---|---:|---:|---:|---:|
| All | 1,720 | 1,176 (68.37%) | 1,119 (65.06%) | +3.31 pp |
| Held-out 2024–26 | 593 | 417 (70.32%) | 393 (66.27%) | +4.05 pp |
| 2024 | 222 | 165 (74.32%) | 146 (65.77%) | +8.56 pp |
| 2025 | 224 | 160 (71.43%) | 160 (71.43%) | 0.00 pp |
| 2026 | 147 | 92 (62.59%) | 87 (59.18%) | +3.40 pp |
| 2026 R1–R7 | 72 | 39 (54.17%) | 35 (48.61%) | +5.56 pp |
| 2026 R8–R14 | 75 | 53 (70.67%) | 52 (69.33%) | +1.33 pp |

All sample sizes and the two preregistered gaps fit their clean bands. All four pooled accuracy levels in §§1 and 4 exceed their respective clean-band maxima and do not hit a registered numerical red flag. Report them as watch results. Both predictors scored higher on the newly added matched outcomes. Held-out McNemar p=0.02785 (67:43), team-season two-sided p=0.04139 (15 wins, 5 losses), and independently seeded paired driver-dyadic interval [−0.54, +9.13] pp. The 2026 McNemar p is 0.48685 and its paired driver-dyadic interval is [−2.50, +10.31] pp. Entering discordant clusters are Audi (negative) and Cadillac/Ferrari (positive). Mercedes and Racing Bulls become tied, explaining 14/19 → 15/20 on the same team-season universe. No extra independent team-season cluster was created by adding rounds.

The following means are old-prefix versus full within the released snapshot. The historical 2024/25 values are held fixed in this comparison by construction. Each value is signed correct-count difference divided by matched team-season rows.

| Season | Team | R7-prefix net / n | R14 net / n | Mean old | Mean new |
| 2024 | Aston Martin | +4/24 | +4/24 | +0.1667 | +0.1667 |
| 2024 | Ferrari | +1/22 | +1/22 | +0.0455 | +0.0455 |
| 2024 | Haas F1 Team | +4/23 | +4/23 | +0.1739 | +0.1739 |
| 2024 | Kick Sauber | +1/20 | +1/20 | +0.0500 | +0.0500 |
| 2024 | McLaren | +4/24 | +4/24 | +0.1667 | +0.1667 |
| 2024 | Mercedes | -1/22 | -1/22 | -0.0455 | -0.0455 |
| 2024 | RB | +5/24 | +5/24 | +0.2083 | +0.2083 |
| 2024 | Williams | +1/19 | +1/19 | +0.0526 | +0.0526 |
| 2025 | Alpine | +2/24 | +2/24 | +0.0833 | +0.0833 |
| 2025 | Aston Martin | +2/22 | +2/22 | +0.0909 | +0.0909 |
| 2025 | Haas F1 Team | -3/22 | -3/22 | -0.1364 | -0.1364 |
| 2025 | Kick Sauber | -2/21 | -2/21 | -0.0952 | -0.0952 |
| 2025 | McLaren | -2/24 | -2/24 | -0.0833 | -0.0833 |
| 2025 | Racing Bulls | +1/22 | +1/22 | +0.0455 | +0.0455 |
| 2025 | Williams | +2/22 | +2/22 | +0.0909 | +0.0909 |
| 2026 | Audi | +0/6 | -1/13 | +0.0000 | -0.0769 |
| 2026 | Cadillac | +0/7 | +1/14 | +0.0000 | +0.0714 |
| 2026 | Ferrari | +0/7 | +1/14 | +0.0000 | +0.0714 |
| 2026 | Haas F1 Team | +2/7 | +2/13 | +0.2857 | +0.1538 |
| 2026 | McLaren | +2/7 | +2/14 | +0.2857 | +0.1429 |
| 2026 | Mercedes | +1/7 | +0/14 | +0.1429 | +0.0000 |
| 2026 | Racing Bulls | -1/6 | +0/13 | -0.1667 | +0.0000 |

## §2 — KSS driver-share cell

Independent raw-data refit and 1,000-draw bootstrap both reproduce the R14 estimates. 303 retained rows, driver variance 5.77976e-6, car variance 1.91117e-4, share 2.93543%, bootstrap SD 0.91073 pp, centered 95% interval [1.32345%, 4.88638%]. All numeric bands pass. The independent R7 fit gives 151 rows and 3.9830%. Applying the frozen coefficients and leave-out correction to the 303-row mix gives 4.1175%. Composition alone raises the share by 0.1345 pp, and refitting then lowers it by 1.1821 pp. All cells already have old coefficient coverage. Maximum 2026 leverage falls from 0.1875 to 0.1509. Earlier season row counts are identical and the largest share shift is 2025 at −1.973 pp. Eight of 11 common teammate gaps keep their signs, with weak stability across blocks (raw KSS gap correlation 0.089). This concerns within-season driver-in-car precision.

## §3 — frozen qualifying shrinkage

The applied parameters are (0.6, 24), factors are 0.600–0.816667, maximum rowwise transform error is 5.55e-17 and no non-tied pick changes. Selected avg and regime reverse-pair errors are at most 3.33e-16 and 4.44e-16 respectively.

| Slice | Canonical pairs | Avg log-loss | Regime log-loss | Delta | Accuracy, both |
|---|---:|---:|---:|---:|---:|
| 2024 | 225 | 0.551230 | 0.551230 | 0 | 73.78% |
| 2025 | 227 | 0.547764 | 0.547764 | 0 | 71.81% |
| 2026 | 148 | 0.667651 | 0.654471 | −0.013179 | 61.49% |
| 2026 R1–R7 | 73 | 0.727471 | 0.693880 | −0.033591 | 53.42% |
| 2026 R8–R14 | 75 | 0.609426 | 0.616114 | +0.006688 | 69.33% |

Excluding Madrid gives delta −0.012471 on 139 pairs. The combined loss delta falls inside the numerical clean band. The accepted frozen comparison remains blocked by the actual qualifying model and historical-reference issues above. This cohort differs from the Speed Elo headline warm-up cohort.

## §5 — cycle closure, exploratory only

Independent event-gap construction and weighted fits reproduce all saved edge means, counts and weights and the exact R7 bootstrap replay. R14 has 113 pair-seasons, 66 distinct pairs, 44 drivers and one connected component. Degrees of freedom are 70/47/23. Both named additions (LAW–VER and LIN–TSU) have three observations. The frozen prose refers to “13 expanded” 2026 edges (`PREREG_rebuild_readout.md:178,211`), but exactly 11 existing 2026 edges grew, and two additions give 13 total. This distinction agrees with the frozen global topology and exact R7 statistic replay.

R14 T68=137.0711, T22=59.7175, T22 bootstrap p=0.000060, tau=0.11758 s, tau 95% interval [0, 0.16579] s. These fit the numeric clean bands, with no weakening or reversal trigger. T22 moves from 53.7452 at R7 to 56.7269 under common-edge reweighting and 59.7175 on the full fit. The first +2.9817 is mechanical. The remaining +2.9907 combines new outcomes and edges. Ladder-internal T22=25.4617 on 7 df, non-ladder T22=33.6221 on 12 df, between-ladder Wald=0.6337 on 4 df. The R7 replay authenticates the reported statistics from the truncated released input. It does not establish archival row-level identity.

## D3

The separate diagnostic is in `research/REVIEW_independent_headline_concentration.md`. The top two pair-seasons carry 9/24, or 37.5%, of held-out net discordance. The remaining gap is +2.72 pp, with descriptive two-sided McNemar p=0.1548. No shared rating or claim file was edited.
