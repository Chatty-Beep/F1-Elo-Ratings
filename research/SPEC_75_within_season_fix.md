# Spec — script 75 within-season normalisation fix

Author: the author, 2026-09-11. Contained
change; no rewrite; no re-tuning. Estimated size: ~40 lines across 3 scripts + docs.

## The defect (verified in `scripts/124_kss_leave_out_decomposition.py`)

In `scripts/75_driver_car_decomposition.py` every row of season *s* carries exactly
one `car_perf[team,s]` column, one `event[e in s]` column and one
`driver_season_dev[d,s]` column, so within each season those three column groups
sum to the same vector. The season-level mean of the gap is therefore NOT
identified between car, event and dev — the design has (#seasons − 1) = 8 hidden
rank deficiencies beyond the usual level normalisations. `Ridge` resolves it by
penalty weight: with `LAM = {car: 0.02 (~10 cols/season), event: 0.05 (~20),
dev: 8.0 (~22)}` the min-penalty allocation puts 1/(0.2) : 1/(1.0) : 1/(176) =
**83% : 17% : 0.1%** of each season's field-compression level into the CAR
effects. Measured on the saved outputs: the car-effect season means run from
+0.26% (2018) to −0.44% (2025); 10.4% of `car_perf` row variance is this
between-season drift; driver-effect season means are flat (−0.22 to −0.30%).

## What is and is not affected — do not over-fix

- **Unaffected:** `driver_skill_ratings.csv` (driver contrasts are identified;
  drift lands in car/event/dev, not drivers); the WITHIN-season car ordering; all
  fitted values, residuals, and the bootstrap CIs. The unidentified direction is in
  the null space of X, so any allocation gives identical fitted values.
  Consequence: **post-hoc within-season centring of the car effects is exactly
  equivalent to imposing the constraint in the design.** No refit, no new lambdas.
- **Affected:** (1) cross-season car LEVELS in `car_perf_ratings.csv` (not
  identified with event FE — must never be published or compared);
  (2) the variance split (already retired; 124 supersedes it);
  (3) `scripts/77_racepace_car_anchor.py:84-119`, which pools car ratings across
  seasons for `corrcoef` and `triangulated` — the drift contaminates both;
  (4) `scripts/82_bayesian_decomposition.py` inherits the same design: its car
  posterior means carry the drift and its car posterior SD includes prior variance
  along the unidentified direction.
- **NOT explained by this defect:** "Mercedes over-credited 2023-26". A per-season
  constant cannot reorder cars within a season. That issue is the stable-lineup
  driver/car mobility non-identification (what 82 was built to quantify) — a
  different mechanism. Do not claim otherwise in the changelog.

## Changes

### 1. `scripts/75_driver_car_decomposition.py`
a. Add a helper after `Design.fit`:
```python
def centre_within_season(car: pd.Series, df: pd.DataFrame) -> pd.Series:
    """Car effects are identified only up to a per-season constant (car, event and
    driver-season-dev columns are collinear within each season). Remove the
    ROW-WEIGHTED season mean so cross-season levels are never reported."""
    rows = df["team_season"].map(car)
    season_mean = rows.groupby(df["season"]).transform("mean")
    per_car = (rows - season_mean).groupby(df["team_season"]).first()
    return per_car.reindex(car.index)
```
b. In `main()` immediately after `drv, car = design.fit(df)`: `car = centre_within_season(car, df)`.
   Do the same for the two split-half fits only if their car effects are used
   (they are not — leave them).
c. Variance block (lines ~191-199): replace with a within-season plug-in that
   also reports covariance, and label it:
```python
df["drv_eff"] = df["driver"].map(drv); df["car_eff"] = df["team_season"].map(car)
a = df["drv_eff"] - df.groupby("season")["drv_eff"].transform("mean")
c = df["car_eff"]   # already within-season centred
vd, vc, cov = a.var(ddof=0), c.var(ddof=0), float((a * c).mean())
print("  PLUG-IN within-season split (noise-biased; see scripts/124 for the KSS-corrected, per-era version):")
print(f"  driver {vd/(vd+vc)*100:.0f}% / car {vc/(vd+vc)*100:.0f}%  (cov {cov:+.2e}; incl-cov driver share {vd/(vd+vc+2*cov)*100:.0f}%)")
```
d. `driver_car_decomp_summary.csv`: keep `driver_var_share`/`car_var_share` (now
   within-season) and add `cov_driver_car`, `driver_var_share_incl_cov`,
   `basis = "within_season_plugin"`.
e. `car_perf_ratings.csv`: add column `basis = "within_season"`; docstring note
   that cross-season levels are not identified.
f. Docstring: add an "Identification" bullet stating the collinearity and the
   normalisation. Keep the existing text otherwise.

### 2. `scripts/77_racepace_car_anchor.py`
Apply the same within-season centring to BOTH the quali car ratings it loads (or
rely on the new file) and its own race-pace car ratings before `corrcoef`,
`triangulated`, `disagree` (lines 112-119). Report the correlation as
within-season. Expect the correlation to change; record old vs new in CHANGELOG.

### 3. `scripts/82_bayesian_decomposition.py`
Centre the car posterior MEANS within season before saving. Add one printed line:
the posterior SD of the per-season mean of car effects (the unidentified
direction) so the reader sees it is prior-driven. Do not change the driver side.

### 4. Docs
CHANGELOG entry (mechanism above, with the "does not explain Mercedes" caveat).
RESULTS.md §Phase 6: replace any cross-season car statement; point the split to 124.

## Regression checks (must all pass; put the numbers in the report)
1. `driver_skill_ratings.csv` identical to before to 1e-12 (skill_rating, ci_lo, ci_hi).
2. Within each season, the ordering of `car_perf_ratings.csv` identical to before.
3. Car-effect season means after the fix = 0 to 1e-12.
4. Printed plug-in split ≈ driver 22% / car 78% (124 reports 22.1/77.9 on this basis).
5. `pytest tests/ -q` still green (267 pass / 7 skip as of today).
6. Do NOT run `run_full_pipeline.sh`; run scripts 75, 77, 82 individually under conda.
