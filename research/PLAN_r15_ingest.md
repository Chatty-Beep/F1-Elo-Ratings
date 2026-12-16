# Plan: 2026 R15 -> final round ingest (lane L2, written 2026-12-05)

Nothing in this plan has been executed against data/ or any script. Only the FastF1
cache was touched, and the prefetch FAILED (blocker, section 0).

## 0. BLOCKERS (read first)

### B1. FastF1 cannot fetch ANY uncached session from this machine (hard blocker for the prefetch)
- `livetiming.formula1.com/static/...` now returns HTTP 401 for every session, including
  2025 R1 and 2026 R1 (curl-verified). Installed fastf1 is 3.8.1: it logs "Failed to load
  session info / timing / weather data" and `session.laps` raises `DataNotLoadedError`.
- fastf1 3.10.0 (tested in an isolated `--target` dir in the scratchpad, env untouched)
  is the version that signs in to a Formula 1 account: "No F1 account credentials
  available. Set the environment variables F1_USERNAME and F1_PASSWORD." With no
  credentials it fails identically.
- Needs the USER: an F1 account (credentials set as `F1_USERNAME` / `F1_PASSWORD` by the
  user; no automated process should type or handle them) plus a decision on the fastf1 3.8.1 ->
  3.10.0 upgrade. Do NOT upgrade the shared `f1-quant` env while L1 runs, and before
  upgrading verify on a copy of the cache that 3.10.0 still reads the existing 2026 R1-14
  pickles (FastF1 cache pickles carry a version tag; a mismatch would silently refetch
  and, with 401s, fail for sessions that are already cached).
- Jolpica/Ergast (api.jolpi.ca) is reachable and has results + qualifying for R13-R20
  (22 rows each; R21-23 hit HTTP 429 during my probe). It has NO laps, so it cannot feed
  race_pace, sector, compound, deg, racecraft, telemetry or weather. It is not a
  substitute for ingest; at most a cross-check for row counts and finishing order.
- Prefetch result: R15-R23, Q and R, all 18 sessions FAILED (no data returned by the
  source). No CSV was written. The attempts left empty session folders under
  `data/raw/cache/2026/` for R15-R23 (e.g. `2026-09-26_Azerbaijan_Grand_Prix/2026-09-26_Race`);
  harmless, FastF1 refills them. (`2026-05-03_Miami_Grand_Prix/2026-05-02_Sprint` was
  already empty before.)

### B2. The season is NOT finished: R23 (Abu Dhabi) is 2026-12-06, tomorrow
- Completed rounds: R15-R22. R23 cannot be ingested until after the race (FastF1 data
  typically appears within hours, sometimes a day; Jolpica already had R21-22).
- Plan: set every cap to **23** now, ingest R15-R22, then re-run the same downloads
  after R23. All round-capped extractors are idempotent per round (38/44/49/51 skip rounds
  present; download_data.py skips rounds present in all three CSVs). The ones that skip a
  whole season on file existence (91, 102, 110) must be re-run with their 2026 file moved
  aside again. If R23 is not available when L1 wants to start, cap = 22 is also valid;
  keep the caps and the expected counts in section 5 in step.

## 1. True 2026 calendar (FastF1 get_event_schedule + Jolpica cross-check)

23 rounds. **Final round = 23, Abu Dhabi GP (2026-12-06).** Round 14 is the Madrid
"Spanish Grand Prix". No cancelled rounds inside R15-23 (the schedule has no Bahrain/Saudi
spring rounds; Bahrain was moved, see R16).

| R | FastF1 EventName | Location | Date | Format | Circuit status |
|---|---|---|---|---|---|
| 15 | Azerbaijan Grand Prix | Baku | 09-26 | conventional | known (TRACK_FEATURES, alias Baku) |
| 16 | **Bahrain Grand Prix** | **Kuala Lumpur (Sepang)** | 10-04 | conventional | **NEW CIRCUIT + NAME COLLISION, see below** |
| 17 | Singapore Grand Prix | Marina Bay | 10-11 | **sprint_qualifying** | known |
| 18 | United States Grand Prix | Austin | 10-25 | conventional | known (COTA) |
| 19 | Mexico City Grand Prix | Mexico City | 11-01 | conventional | known |
| 20 | São Paulo Grand Prix | São Paulo | 11-08 | conventional | known (both "São Paulo" and "Sao Paulo" keys exist) |
| 21 | Las Vegas Grand Prix | Las Vegas | 11-21 (local; Jolpica 11-22) | conventional | known |
| 22 | Qatar Grand Prix | Lusail | 11-29 | conventional | known |
| 23 | Abu Dhabi Grand Prix | Yas Marina | 12-06 | conventional | known; NOT YET RUN |

(Jolpica names R16 "Bahrain Grand Prix in Malaysia", circuitId `sepang`, and R20
"Brazilian Grand Prix"; the pipeline keys on the FastF1 EventName. Re-read
`session.event['EventName']` for R16 and R20 once data is reachable; if either differs
from the table, the track-key handling below must follow the actual string.)

Sprint weekends in 2026: R2, R4, R5, R9, R12 (already ingested) and **R17 Singapore** (the
only one in R15+). The pipeline ingests only "Q" and "R" sessions, so sprint weekends need
no extra handling beyond what R2/4/5/9/12 already went through (they have 22 rows each
in quali/race_results).

### New circuit: R16 Sepang, and the "Bahrain Grand Prix" trap (same class as Madrid)
Only ONE circuit in R15-23 is new: Sepang. It is dangerous because its event name is
"Bahrain Grand Prix", and that key already exists:
- `src/config.py:11` `TRACK_FEATURES["Bahrain Grand Prix"]` (Sakhir profile, 0.75/0.65/0.35/0.70/0.80).
- `src/features/track_archetypes.py:136` `CIRCUIT_ALIASES["Bahrain Grand Prix"] = "Bahrain"`.
- `resolve_track_key(2026, "Bahrain Grand Prix")` currently returns the unchanged name, the
  key exists, so `track_demands` returns Sakhir's profile and **no KeyError fires**.
  `scripts/03_build_processed_dataset.py` (lines ~175-200) only reports/raises for
  `track_profile_known == 0`, so Sepang silently inherits Sakhir. Identical failure mode to
  the pre-fix Madrid/Catalunya bug.
Required edits (these touch src/ files the runner imports; do them only after L1 stops):
1. `src/config.py:299-301` add to `SEASON_EVENT_TRACK_OVERRIDES`:
   `(2026, "Bahrain Grand Prix"): "Sepang Grand Prix",`
2. `src/config.py:313-315` add `"Sepang Grand Prix"` to `UNPROFILED_TRACKS`
   (Sepang has never been profiled here; no measured data exists to derive one. Declare
   ignorance, do not invent five numbers).
3. `src/features/track_archetypes.py:121` area: add `"Sepang Grand Prix": "Sepang",` to
   `CIRCUIT_ALIASES` (identity fallback would also give a distinct key, but be explicit
   so the alias table is the single readable record).
4. Tests: extend `tests/test_track_identity.py` (the four-group same-circuit invariant and
   `resolve_track_key(2026,...) in UNPROFILED_TRACKS` pattern at lines ~34-47) with a
   Sepang case, and assert `resolve_track_key(2026,"Bahrain Grand Prix") !=
   resolve_track_key(2025,"Bahrain Grand Prix")`.
Consequences to expect (D1, already implemented): stage-09 `bucket*_active` = NaN for R16,
`report_track_profile_drops` (scripts/09:147-158) prints the dropped pair rows by event.
Expect ~11 raw pair-rows dropped for 2026 R16 in script 09 and the same for any consumer
that filters on `track_profile_known`. The R14 Madrid rows (~11-18) are already dropped the
same way. This is by design; the rebuild readout must list both. Any ensemble that averages
over script 09 must report R16 (and R14) as a missing member.
All other circuits in R15-23 are in TRACK_FEATURES AND CIRCUIT_ALIASES (checked:
Azerbaijan->Baku, Singapore, United States->COTA, Mexico City, São Paulo->Interlagos,
Las Vegas, Qatar->Losail, Abu Dhabi->Yas Marina). `track_demands` raises KeyError for any
unregistered name, so a misspelt EventName for R20 would stop stage 03 loudly, not
silently.
`scripts/55_predict_next_race.py` borrows measured columns via `resolve_track_key`
(lines ~116-125); there is no "next race" after R23, so the D2 backlog item is moot for
2026.

## 2. Prefetch status (task 2)
Attempted: R15-R23, sessions Q and R, `load(laps, telemetry, weather, messages)`, fastf1
3.8.1 against `data/raw/cache`. Result per round: **all FAIL** (R15 Q/R ... R23 Q/R) because
of B1 (401 from live timing; no credentials). Zero sessions cached. Script:
a scratch `prefetch.py` script
(loops range(15, 24), prints laps/results/weather row counts per session; rerun it as is
once B1 is resolved, from the repo root, with fastf1 able to authenticate). Note it loads
telemetry=True because script 102 and 111 need car/position data cached; the extra
download is large, expect tens of minutes per round and watch the 500-calls/hour limit
(scripts 91/download_data sleep 65 min on rate limit; the prefetch does not).

## 3. Round caps to change from 14 to 23 (task 3)
Convention: `range(1, 15)` -> `range(1, 24)`; dict-int `2026: 14` -> `2026: 23`.

Must change (10):
| # | File:line | Current | Behaviour on rerun | Runner-owned? |
|---|---|---|---|---|
| 1 | scripts/download_data.py:41 | `2026: list(range(1, 15))` | appends missing rounds only (dedup by season,round,driver) | no |
| 2 | scripts/23_download_race_results.py:21 | `2026: list(range(1, 15))` | **DESTRUCTIVE, see below** | no |
| 3 | scripts/38_extract_sector_pace.py:30 | `range(1, 15)` | per-round append, skips rounds present | no (manual) |
| 4 | scripts/44_extract_compound_pace.py:28 | same | per-round append | no (manual) |
| 5 | scripts/49_extract_deg_skill.py:31 | same | per-round append | no (manual) |
| 6 | scripts/51_extract_racecraft.py:28 | same | per-round append | no (manual) |
| 7 | scripts/110_extract_weather.py:65 | `2026: 14` | **skips whole season if weather_2026.csv exists** | no (manual) |
| 8 | scripts/91_extract_racecraft_laps.py:28 | `2026: list(range(1, 15))` | **skips whole season if racecraft_laps_2026.csv exists** | YES: first stage of run_axis_elo.sh (edit only after L1 is done) |
| 9 | scripts/102_extract_telemetry_skill.py:64 | `2026: 14` | **skips whole season if telemetry_skill_2026.csv exists** | YES: run_axis_elo.sh (edit only after L1 is done) |
| 10 | src/features/track_archetypes.py:817 | `2026: 14` (default `seasons` of the track-status extractor) | n/a, only used by 112 (unwired) | src/ imported by runner: edit only after L1 is done |

Do NOT run, but edit for consistency (3), all inert or unreviewed:
- scripts/52_extract_practice_pace.py:35 (must NOT be run, practice features need user review)
- scripts/109_extract_practice_telemetry.py:37 (same; only consumer is 112)
- scripts/111_extract_position_detail.py:64 (zero consumers; skips seasons on file existence)

Total: **10 required cap edits + 3 optional/inert = 13**, plus the 4 Sepang edits in
section 1 and the follow-ups below.
Not caps (checked, leave alone): scripts/01_download_season.py (2019-2024 only),
scripts/download_data.py other seasons, `src/features/add_*_features.py` SEASONS lists
(season lists, no round cap), scripts/53 (`--seasons`), scripts/61 (`--round` CLI arg),
scripts/cross_team_transfer_model_audit.py (`--as-of` CLI arg). No round cap found in
scripts 03-60 or the ratings code (rounds come from the data). Greps for `max_round`,
`SEASONS_ROUNDS`, `SEASONS_EVENTS`, `EVENTS_BY_SEASON`, `range(1, 15)` and `: 14` over
scripts/ and src/ list exactly the rows above.

### scripts/23_download_race_results.py is STILL destructive
Verified in the current file: loops ALL nine seasons (2018-2026), rebuilds each season's
list from scratch from the cache, then `df.to_csv(results_dir/f"race_results_{season}.csv")`
unconditionally (full overwrite, no merge). Any round that fails to load (cache miss, the
401 above) is silently dropped from that season's file, and the whole historical archive is
rewritten from the cache. Even with the cap fixed it would replace race_results_2018-2026
with whatever the cache yields today.
Safe way: do NOT run 23. `scripts/download_data.py` already produces `race_results_<season>.csv`
in append-with-dedup mode alongside quali and race_pace (it calls `extract_race_results`),
so it supersedes 23 for this ingest. If 23 is ever needed, first copy
`data/raw/results/race_results_*.csv` aside, restrict its SEASONS to `[2026]`, and diff the
result against the copy (rows R1-14 must be identical). Still edit its cap (#2) so a later
accidental run cannot truncate to R14.

### Follow-up edits found while grepping (not caps; belong to rebuild/verify lanes)
- tests/test_cycle_closure.py:27-40: pinned topology (N_PAIRS 66, NEW_DISTINCT_PAIRS
  {"LIN|TSU"}, N_DRIVERS 44) is a data pin; update with a stated reason if R15-23 adds a
  teammate pairing or driver.
- scripts/74_regime_aware_quali.py:145 and scripts/73_oos_2026_decomposition.py:106 print
  stale "R4-7" labels for `round >= 4`.
- scripts/55_predict_next_race.py `--round` default is ignored after R23 (no next race).

## 4. Execution order (task 4)
All with the f1-quant env (Git Bash: set E, PATH, PYTHONUTF8=1, KMP_DUPLICATE_LIB_OK=TRUE;
run from repo root). Pre-condition for everything: B1 resolved and L1 has finished.

0. **Cache**: run the prefetch (section 2), confirm 18 sessions OK (R15-R22 = 16, R23 after
   the race). Load check: each session has laps > 0 and 22 result rows.
1. **Edit the 13 caps + Sepang track key edits + tests** (sections 1 and 3). Run
   `pytest tests/test_track_identity.py tests/test_d1_missing_track_profile.py`.
2. **Back up first**: copy `data/raw/results/*_2026.csv` to a dated backup dir outside
   `data/raw/results` (the extractors append; a bad run can corrupt them).
3. **Downloads** (append, idempotent): `python scripts/download_data.py` -> quali_2026,
   race_pace_2026, race_results_2026. Not script 23. Not script 01. Check the log for
   "RATE LIMIT" and for failed rounds; fix before continuing. Check counts (section 5).
4. **Manual extractors**, pure reads off the cache, any order but all five BEFORE stage 1:
   - `python scripts/38_extract_sector_pace.py`   (append per round; skips present rounds)
   - `python scripts/44_extract_compound_pace.py` (append per round)
   - `python scripts/49_extract_deg_skill.py`     (append per round)
   - `python scripts/51_extract_racecraft.py`     (append per round)
   - `python scripts/110_extract_weather.py`      (SKIPS the season if weather_2026.csv
     exists; first rename `data/raw/results/weather_2026.csv` to
     `weather_2026.csv.pre_r22.bak`, then run; it re-extracts all of R1-23 in one pass,
     so confirm R1-14 rows match the backup exactly)
   - **Do NOT run `scripts/52_extract_practice_pace.py`** (and not 109/111): practice
     features feed `03` via `add_practice_features` and need user review first.
   Each of 38/44/49/51 must end with a 2026 file covering rounds 1-22 (23 later). Confirm
   before stage 1 (trap 1).
5. **`run_full_pipeline.sh`** (L1). Stage 03 will print the UNPROFILED CIRCUITS block with
   Madrid R14 and Sepang R16; both expected.
6. **Before `run_axis_elo.sh`**: move aside `racecraft_laps_2026.csv` and
   `telemetry_skill_2026.csv` (as `.pre_r22.bak`; the current `.pre_r14.bak` copies already
   exist for the R1-7 versions and only the R1-14 outputs need protecting; check whether
   those 2026 files currently exist, as listed they do not, only `.pre_r14.bak` does, which
   means 91/102 will rebuild 2026 from R1 with the new caps automatically). Then
   `run_axis_elo.sh` from script 94 as per REBUILD_ORDER (trap 2: speed_elo.csv is only
   built there).
7. `scripts/74`, then `scripts/123`, `scripts/126`, `run_audits.sh` per REBUILD_ORDER.
8. After the R23 race: rerun steps 0, 3, 4 (110 again with its file moved aside; 91/102
   again with their 2026 CSVs moved aside), then 5-7 once more.

Skip-on-existence summary:
- Skip a WHOLE season if the file exists (move aside first): 110 (`weather_2026.csv`),
  91 (`racecraft_laps_2026.csv`), 102 (`telemetry_skill_2026.csv`), 111 (inert).
- Append/skip per round (cap edit is sufficient): download_data.py, 38, 44, 49, 51.
- Overwrite everything (do not run): 23. Never run: 52, 109.

## 5. Expected row counts after ingest (task 5)
Roster: 22 drivers per round (23 distinct drivers over the season; R1-14 files show 22 per
round for quali and race_results). Data currently on disk, 2026:

| File | rounds 1-14 now | + R15-22 (8 rounds) | + R23 |
|---|---|---|---|
| quali_2026.csv | 308 (22 x 14) | **484** (22 x 22) | **506** |
| race_results_2026.csv | 308 | **484** | **506** |
| race_pace_2026.csv | 285 (17-22/round) | ~285 + ~8 x 21 = ~450-460 | ~470-480 |
| sector_pace_2026.csv | 285 | ~450-460 | ~470-480 |
| compound_pace_2026.csv | 288 | ~455-465 | ~475-485 |
| deg_slope_2026.csv | 288 | ~455-465 | ~475-485 |
| racecraft_2026.csv | 297 | ~465-475 | ~490 |
| weather_2026.csv | 14 (1 row/round) | **22** | **23** |
| racecraft_laps_2026.csv (after 91) | not present | ~21 x ... duels, >0 for every round | |
| telemetry_skill_2026.csv (after 102) | not present | ~20-22 per round, 22 rounds | |
Rules: quali and race_results are the strict ones, exactly 22 x rounds (if a round has 20
or 21, a driver silently dropped; Jolpica showed 20 quali rows for R14 while FastF1 gave 22,
so cross-check against FastF1, not Jolpica). The pace/sector/compound/deg files legitimately
vary by 17-22 per round (DNFs, no clean laps); require every round to be present and each
round >= 17, and per-round count within +-3 of the same round in race_pace.

Downstream (estimates, from the pre-committed R14 expectations; not hard invariants):
- Raw teammate pair-events: 11 pairs/round, so ~88 new for R15-22 (~99 with R23). Held-out
  sample ~593 (R14 baseline) -> ~680 (R22) / ~690 (R23); all-seasons ~1720 -> ~1805 / ~1815.
- script 09 drops the R16 Sepang rows (~11) by design (and Madrid R14 ~11-18); everything
  else must keep all 11 pair-rows per round. Any other round showing fewer than ~11 pairs
  in the processed pair table is a silent drop to investigate (trap 1/2 pattern).
- speed_elo.csv (script 94) must reach 2026 round 22 (23), else script 123 drops all new
  rows (trap 2).
- weekend_driver_table: per round 22 driver-rows, 2026 total 484 (506) before filters.

## 6. Commands for the executor (once B1 is cleared)
```
E=/c/Users/Admin/miniconda3/envs/f1-quant
export PATH="$E:$E/Scripts:$E/Library/bin:$PATH" PYTHONUTF8=1 KMP_DUPLICATE_LIB_OK=TRUE
cd /c/chaitanya/F1-Quant-signal
$E/python.exe prefetch.py
$E/python.exe scripts/download_data.py
for s in 38_extract_sector_pace 44_extract_compound_pace 49_extract_deg_skill 51_extract_racecraft; do $E/python.exe scripts/$s.py; done
mv data/raw/results/weather_2026.csv data/raw/results/weather_2026.csv.pre_r22.bak
$E/python.exe scripts/110_extract_weather.py
```
