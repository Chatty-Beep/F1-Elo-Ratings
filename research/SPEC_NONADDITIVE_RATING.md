# Non-additive teammate rating: pre-committed implementation specification

## Decision and scope

`129_cycle_closure_test.py` rejects static additive, season-invariant gap
ratings on the car-exact pair-season graph.  That is a reason not to build the
proposed Laplacian as a production cross-team rating.  It does **not** identify
which non-additive alternative predicts better.  The next experiment therefore
compares a small, nested family using strictly pre-event information; lower
in-sample closure residuals are diagnostic only.

The prediction target is teammate qualifying H2H probability.  Every training
row is car-exact.  The global-rating claim has an additional prospective
cross-team target, described below.  Raw full-field/race PL signals are excluded
because their apparent transfer advantage is plausibly car-confounded.

## Data contract

Build one date-ordered event table from `weekend_driver_table.csv`, retaining
only two-driver team events with nonzero `quali_delta_sec`.  Orient each row
alphabetically: `g = quali_delta_sec(driver_a)`, so a lower value means A is
faster.  A record at event *t* may use events strictly before *t* only.

Retain the existing `124` moderated within-edge variance and serial inflation
as **weights**, not as mean-model features.  Keep an explicit `pair`, `season`,
and event/track identifier.  Reject malformed directional targets (including
the known 2019 Japanese-GP Red Bull two-zero target) rather than silently
scoring them.

## Fixed candidate family

All candidates estimate a gap mean, then convert it to H2H probability using a
Gaussian residual scale fit on the same training prefix.  Calibration may be
isotonic only if fitted inside that prefix.

| Candidate | Mean model | What it diagnoses |
|---|---|---|
| M0 | shipped causal speed Elo | incumbent benchmark |
| M1 | static additive driver gap `theta_a - theta_b` | estimator-form difference from Elo |
| M2 | M1 plus zero-mean driver-season deviations, ridge-shrunk toward zero | temporal driver-form drift / `Q_het` |
| M3 | M2 plus a zero-mean pair residual, ridge-shrunk and set to zero for a never-seen pair | recurrent-pair idiosyncrasy; not cross-team transfer |

The sole initial tuning grid is: global penalty `{0.01, 0.1, 1}`,
driver-season penalty `{1, 10, 100}`, and pair penalty `{1, 10, 100}`.  Choose
one tuple by expanding 2018--2022 folds only, lock it, and score 2023--2026.
No track interaction, team effect, full-field feature, or post-event calibration
is allowed in this experiment.  A driver-by-track model is a separate, later
experiment with a fresh split; adding it after seeing these results would be
specification search.

## Evaluation

Primary table: 2023, 2024--26, and pooled 2023--26 causal teammate H2H rows.
Report accuracy, log loss, and Brier score against persistence and M0.  Accuracy
alone is insufficient.  For each M1--M3 minus M0 difference report exact paired
McNemar for accuracy, event-block bootstrap, and paired driver-dyadic bootstrap
for all three metrics.  Use two-sided tests; direction is never chosen after
results are visible.

Separately report: (a) pair-season weighted residual loss and closure statistic
on each training prefix, and (b) the share of M2/M3 improvement attributable to
previously seen versus first-seen pairs.  This prevents M3's recurrence signal
from being described as transferable driver skill.

Cross-team rows are first meetings between drivers on different teams, scored
only when both ratings are identifiable in the **pre-event** graph.  If the
drivers lie in different components, emit `non_estimable`, abstain, and exclude
the row from conditional accuracy while reporting abstention rate and counting
it as no evidence of transfer.  Never replace an abstention with 0.5 or with a
silent fallback.

## Promotion bar

A candidate may become a *supplemental teammate-H2H challenger* only if its
locked 2024--26 log loss is lower than M0 and its paired driver-dyadic 95% CI
for the loss difference excludes zero in the improving direction, with no
material accuracy or calibration regression.

It may become the project's **primary global driver rating** only after both:

1. it clears that teammate-H2H bar; and
2. it has at least 64 prospective, identifiable first-meeting cross-team rows
   (more if driver dependence reduces effective sample size), with a predeclared
   paired comparison that excludes no improvement over M0 and no car-derived
   feature in the model.

Current data cannot meet condition 2.  M3 can never meet it by itself because
its pair residual is zero on the required new pairs.  Until then, labels must
say “within-team predictive challenger,” not global rating replacement.

## Required artifacts and checks

Implement as a new script, retaining M0 outputs untouched.  Save one row per
causal prediction with model/version, training cutoff, probability, residual
scale, pair-history flag, graph component IDs, and `estimable` boolean; save a
separate summary table and a fixed manifest of selected penalties.  Tests must
cover orientation symmetry, no event leakage, a zero pair residual on unseen
pairs, component abstention, and exact reuse of the locked penalties.  Do not
wire it into serving or public ratings until the promotion bar is met.
