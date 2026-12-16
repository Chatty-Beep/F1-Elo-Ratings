# F1 Quant Signal

**Car-adjusted Formula 1 driver ratings, and an honest account of which parts of them are real.**

The deliverable is a driver/car rating system for 2018-2026: a car-exact teammate speed Elo with uncertainty
intervals, a driver-vs-car decomposition, and per-axis skill profiles. Most of the work went into proving which
results survive out-of-sample tests. That meant pre-registered read-outs, an automated verifier, and documenting
every negative result and every bug found along the way.

> **Status: closed 2026-12-05** on 2026 data through R22. One scheduled refresh adds R23 (Abu Dhabi,
> 2026-12-06) by following [docs/RUNBOOK_season_refresh.md](docs/RUNBOOK_season_refresh.md). Live numbers are always
> in [RATINGS_FINAL.md](RATINGS_FINAL.md), which `scripts/117` generates from the data and never from hard-coded text.

---

## The validated result

Predicting the **teammate qualifying head-to-head**, compared with the free baseline "same order as last time"
(persistence), not with 50%:

| | all seasons (n=1800) | held-out 2024-26 (n=673) |
|---|---|---|
| persistence (baseline) | 65.0% | 66.0% |
| **teammate Elo** | **68.1%** | **69.4%** |
| gap | +3.1pp | +3.4pp |
| McNemar (two-sided) | p=0.0012 | p=0.047 |
| team-season cluster test (two-sided) | p=0.015 | p=0.053 |
| driver-level bootstrap 95% CI | [-0.7, +6.3]pp | [-1.6, +8.4]pp |

**Read this honestly.** The edge is real but modest and fragile:
- The most conservative test (driver-level bootstrap) includes zero.
- By season: 2024 +8.6pp, 2025 +0.0pp, 2026 +1.8pp (new regulations).
- Removing the single largest pair-season (RIC|TSU 2024) takes held-out McNemar from p=0.047 to 0.114. No
  one or two pairs dominate (the top two carry 39% of the net edge), but the effect is thin everywhere.

## What is NOT claimed, and why

- **Cross-team ordering is not validated.** On first-ever meetings the prediction was at chance (52.2%, n=23). Only
  20 of 65 first pairings are identifiable at prediction time. This is a structural limit of 2018-2026 data, not a
  modelling gap, and two challenger estimators lost to the Elo.
- **A single scalar rating is a summary, not a structural truth.** A cycle-closure test rejects additivity
  (exploratory; confirming it needs many more seasons).
- **The driver-vs-car variance split depends on the era** (driver share 4% to 60%). Do not quote a single "80/20".
- **No betting or ROI claims.** Earlier Kelly/ROI backtests were withdrawn (see below).

## Bugs found and fixed (the part most worth reading)

The verifier and an independent second reviewer caught these, all of them silent: the pipeline ran green with
each one in place.

| Bug | Effect | Fix |
|---|---|---|
| **Model selection on the full sample** | "Best" ensemble variants were picked by log-loss over all seasons, including the ones reported as out-of-sample. Picks flipped with each data update (historical predictions moved up to 0.14; one flip was a 4-decimal rounding tie). | Selection frozen on seasons <= 2024 with deterministic ties (`src/selection.py`). Earlier ensemble OOS and Diebold-Mariano claims are relabelled "selected in-sample". |
| **Look-ahead in the quali ensemble** | Sector "demand" was measured from the same event's race, which happens after qualifying. | Demand is now strictly pre-event (expanding mean over earlier editions of that circuit). |
| **Unreviewed practice features** | The selected quali model used practice data that was never reviewed. | Excluded from selection pending review. |
| **Missing shown as zero** | Unprofiled circuits (2026 Madrid, Sepang) and missing history became a confident 0 in several places; `0` gates also standardise to a non-zero contribution. | NaN, with abstentions printed by event (`scripts/09`, `33/35/36`). |
| **Silent event drop** | 2026 Qatar had no official quali times, and stage 03 dropped all 22 rows without a message. | Loud drop report; quali time falls back to the fastest valid lap (matched official times exactly on 7/8 test sessions). |
| **Symmetry violation** | Stage 07 used an intercept and sigmoid calibration, so p(a>b)+p(b>a) was off by up to 0.011. | `fit_intercept=False`, no calibration; the symmetry checker now fails one-sided files instead of skipping them. |
| **Destructive and stale steps** | Round caps, a whole-season weather crash on an unraced round, a refactor that broke racecraft extraction, and hard-coded headline text. | Fixed; see `research/CLOSING_POINT.md`. |

**Withdrawn:** all betting, Kelly and ROI results (the earlier "+28.5% / +32.0% ROI, CI above zero"), because they
were built on in-sample-selected models. After the fixes, the ensemble's regime-aware 2026 quali
shrinkage (re-tuned on 2022-25 only, s_min 0.6 -> 0.5) still improves the 2026 point estimate (log-loss 0.664 ->
0.651), with no new interval computed. Its earlier published numbers predate the leak fix and are superseded.

---

## Reproduce

```bash
bash scripts/run_full_pipeline.sh    # features + pairwise models (walk-forward)
bash scripts/run_axis_elo.sh         # speed Elo + per-axis skill; required for the headline
bash scripts/run_audits.sh           # headline reproduction, regime, KSS, cycle closure
python scripts/130_headline_concentration.py
bash scripts/run_ratings.sh          # driver/car decomposition + RATINGS_FINAL.md
python research/bin/verify_rebuild_all.py --last-round 22
pytest tests/
```

The conda env `f1-quant` must be on PATH (see the runbook). Adding new rounds needs FastF1 >= 3.9 and an F1 TV
login; follow [docs/RUNBOOK_season_refresh.md](docs/RUNBOOK_season_refresh.md) exactly. It lists the silent-corruption
traps and how the verifier detects each one. Take a `data/processed/_pre_season_snapshot` before every rebuild so the
verifier can check row identity.

## Where to look

- [RATINGS_FINAL.md](RATINGS_FINAL.md): current ratings with intervals, the headline, the concentration check and caveats.
- [REPORT.md](REPORT.md): the research report (identifiability, ceilings, corrected claims).
- [RESULTS.md](RESULTS.md): historical log; read its correction notice first.
- [docs/RUNBOOK_season_refresh.md](docs/RUNBOOK_season_refresh.md): the once-per-season refresh.
- `research/`: pre-registrations, independent reviews (`REVIEW_independent_*.md`) and the closing record.

## Data

[FastF1](https://docs.fastf1.dev/), backed by the official F1 timing feed (2018+); results metadata from Jolpica/Ergast.

## License

MIT. See [LICENSE](LICENSE).
