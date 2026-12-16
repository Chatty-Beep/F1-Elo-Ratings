# Runbook: once-per-season refresh (checklist)

Source of truth for the why: `research/REBUILD_ORDER.md` and
`research/PREREG_rebuild_readout.md`. This file is the order only. Do not
reorder steps; every reorder found so far produced a silent, plausible-looking error.

## 0. Environment (every shell, every script)

- Bare `python` is the Windows Store stub and does nothing. Use the conda env
  `f1-quant` by absolute path, with its dirs first on PATH (the runner `.sh` files
  already export this; a hand-run script does not):

  ```bash
  E=/c/Users/Admin/miniconda3/envs/f1-quant
  export PATH="$E:$E/Scripts:$E/Library/bin:$PATH" PYTHONUTF8=1 KMP_DUPLICATE_LIB_OK=TRUE
  $E/python.exe scripts/NN_name.py
  ```
- `KMP_DUPLICATE_LIB_OK=TRUE` is required for anything touching torch (GPU scripts).
- Write ad-hoc scripts to files; stdin heredocs into python silently fail in the Bash tool.
- Nothing else may write to `data/` while a rebuild runs.

## 1. Freeze the "before" state (do this FIRST, it cannot be recreated later)

- [ ] Copy these from `data/processed/` to `data/processed/_pre_season_snapshot/`
      (the verifier auto-discovers that directory name, or pass `--baseline-dir`):
      `weekend_driver_table.csv speed_elo.csv avg_quali_best_preds.csv
      avg_race_best_preds.csv regime_quali_best_preds.csv cycle_closure_summary.json
      kss_per_season.csv`.
- [ ] Write the expected numbers (n, bands) into a new pre-registration file BEFORE
      looking at any rebuilt output, as `PREREG_rebuild_readout.md` did for R14.
      The verifier's bands are frozen for last-round 14; for a new horizon its band
      items print INFO until you add new bands.
- Without the snapshot the verifier prints NO-BASELINE for historical row identity and
  falls back to frozen counts. That is a weaker check, not a pass.

## 2. Downloads (network; the only step that touches the network)

- [ ] Extend the round list for the new season in `scripts/download_data.py`
      (`SEASONS_EVENTS`), then run it. It is idempotent and resumes after FastF1 rate limits.
- [ ] Raise the round caps in the extractors (38, 44, 49, 51, 91, 102, 110) and in
      `scripts/23_download_race_results.py`. **Never run 23**: it is a full overwrite
      and truncates race results to its own cap.
- [ ] Confirm `data/raw/results/{quali,race_pace,race_results}_<season>.csv` cover every round.

## 3. Manual extractors, BEFORE stage 1 (Trap 3)

No runner script calls these, but `scripts/03` (stage 1) hard-depends on their output.

- [ ] Delete or rename the stale `<season>` output CSV of each of 38, 44, 49, 51 and 110
      (they skip rounds/seasons already present, so a stale file is read as if complete).
- [ ] Run `38`, `44`, `49`, `51`, `110` (pure reads of the FastF1 cache, no network).
- [ ] Confirm each wrote a CSV covering R1 to the last round:
      `sector_pace`, `compound_pace`, `deg_slope`, `racecraft`, `weather` `_<season>.csv`.
- [ ] Also remove stale `racecraft_laps_<season>.csv` and `telemetry_skill_<season>.csv`
      (91 and 102 skip existing seasons; they run automatically in step 5).
- **Do NOT run `52` (practice pace) without user review.** It feeds `03` live and would
  inject practice features into the dataset for the first time, unreviewed. Standing rule:
  no model conditions on practice features until the user has looked.

## 4. Stage 1 to 74

- [ ] `bash scripts/run_full_pipeline.sh` (tops out at script 74, which also builds the
      regime file). Watch for `[FAIL]`; a green exit is not evidence (see traps).

## 5. Axis Elo (Trap 2)

- [ ] `bash scripts/run_axis_elo.sh`. This is the ONLY place `scripts/94` builds
      `speed_elo.csv`. Skipping it makes `scripts/123` silently drop every new row
      (the LEFT merge + `n_pre > 0` filter is False for NaN).

## 6. Re-run the regime artifact, then the audits

- [ ] `scripts/74_regime_aware_quali.py` again if anything upstream of
      `avg_quali_best_preds.csv` was re-run after the first 74 (126 reads it and will
      silently audit a stale file).
- [ ] `scripts/126_regime_probability_audit.py` (also run inside `run_audits.sh`).
- [ ] `bash scripts/run_audits.sh` (123 headline, 121, 125, 126; without `--quick` also
      124 KSS ~7 min and 129 cycle closure ~4 min).

## 7. Verify (one command)

```bash
$E/python.exe research/bin/verify_rebuild_all.py --last-round <N> [--baseline-dir DIR]
```

- [ ] Read output top to bottom (corruption diagnostics first, scores last). Exit code 1 = at
      least one RED-FLAG. Audit every RED-FLAG (stale coverage, missed cap, row mismatch,
      changed spec, broken merge) before telling any sporting story.
- [ ] NO-BASELINE and INFO lines are not passes. WATCH means "outside the clean band, audit".
- [ ] Re-update the expected-by-data constants with a stated reason, never loosen them:
      `tests/test_cycle_closure.py` (pair count; roster changes move it) and the
      `pytest -q tests` suite.
- [ ] Published claim files (`RATINGS_FINAL.md` etc.) are edited only by the author.

## The three traps and how to detect each

| Trap | What happens | Detect |
|---|---|---|
| 1. Zero-filled feature families | An extractor capped at an old round leaves NaN for new rounds; the left merge keeps them; `safe_diff(..., default=0.0)` in `scripts/33:36-43` turns NaN into 0.0 so `dropna` never fires. Row counts and aggregate scores look fine. | Verifier section 1: per-family non-null / non-zero share on new rows vs the previous block, and exact-0.0 share of every pairwise feature. A family alive before and dead now is corruption. |
| 2. `speed_elo.csv` not rebuilt | `scripts/94` lives only in `run_axis_elo.sh`; stale file holds old rounds; 123 drops all new rows silently, so "n barely moved" gets read as a finding. | Verifier invariant 5: `speed_elo` max round, per-driver-row coverage of new rounds, new-block eligible vs raw count (expect ~97%). |
| 3. Extractors no runner calls | 38/44/49/51 stale CSV is read as complete; 110 missing makes `add_weather_flags` fail safe to dry for the whole season. | Verifier extractor-coverage items (R1 to last round present in each file) and weather non-null / wet-flag distribution. |

## Practice

`scripts/52` (practice pace) and `109`: never run without user review. The verifier flags
practice features appearing on new rows only as a RED-FLAG.
