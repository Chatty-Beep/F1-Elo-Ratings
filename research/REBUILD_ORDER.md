# Rebuild order after the 2026 R7 -> R14 extension (2026-09-23)

**Do not deviate.** Two separate silent-corruption traps were found before any
result was produced; both look like success if the order is wrong.

## Trap 1 — feature families silently zeroed
Six extractors were capped at round 7. Their features merge LEFT, so R8-14 get
NaN — and then `safe_diff(a, b, default=0.0)` in
`scripts/33_pairwise_orthogonal_signals.py:36-43` turns NaN into **0.0**, so the
`dropna` at `33:250-251` never fires. Result: new rows enter every model with
whole feature families set to zero. No row-count change, no warning, no test
failure. **The first pipeline run was killed mid-flight for exactly this.**

## Trap 2 — `speed_elo.csv` is not built by the main pipeline
`scripts/94_build_speed_elo.py` lives in `run_axis_elo.sh`, NOT
`run_full_pipeline.sh` (which tops out at 74). `speed_elo.csv` still holds 2026
R1-7 only. `scripts/123` LEFT-merges elo onto the pair table, and its filter
`(P.n_a > 0) & (P.n_b > 0)` is False for NaN — so **all ~77 new rows would be
dropped silently** and "n barely moved" would be read as a finding.

## Trap 3 — the pipeline does not invoke the extractors it depends on (2026-09-23)

**Step 3 as originally written was wrong, and fixing Trap 1 does not fix this.**
An audit checked all round-capped extractors against all four runner scripts
(`run_full_pipeline.sh`, `run_axis_elo.sh`, `run_audits.sh`, `run_ratings.sh`).

`scripts/38` (sector_pace), `44` (compound_pace), `49` (deg_slope),
`51` (racecraft) and `110` (weather) are **called by no runner script at all**.
They are standalone/manual. But `scripts/03_build_processed_dataset.py` — stage 1
of `run_full_pipeline.sh` — hard-depends on their outputs via
`add_sector_features` / `add_compound_features` / `add_deg_features` /
`add_racecraft_skill` / `add_weather_flags`.

Two distinct failures follow, both silent:

- **38/44/49/51**: their 2026 CSVs are NOT renamed and still hold real R1-7 data.
  Running the pipeline would read that stale R1-7-only file for a 14-round season
  — **Trap 1 reproduced one level above where it was first found**, with the round-cap
  fix in place and doing nothing, because nothing runs the capped script.
- **110 (weather)**: `weather_2026.csv` is currently renamed to `.pre_r14.bak`,
  i.e. absent, and `add_weather_flags()` **fails safe to dry**. Stage 1 would
  silently zero **all of 2026's weather, the whole season, not just R8-14** — no
  error, no warning, on the very first stage.

**Corrected requirement: scripts 38, 44, 49, 51 and 110 must be run manually
BEFORE stage 1 of `run_full_pipeline.sh`.** All five are pure reads off
confirmed-cached Race-session data — zero network risk.

Also established by the same sweep, and worth keeping so it is not re-derived:

- `91` (racecraft_laps) and `102` (telemetry_skill) are **safe** — both are the
  literal first stage of `run_axis_elo.sh`, so step 4 reaches them automatically.
- `52` (practice_pace) / `109` (telemetry_practice): `practice_pace_2026.csv` has
  **never existed** — a pre-existing gap, not caused by the R8-14 ingest. 52's
  output feeds live into `03` via `add_practice_features`, so running it now would
  introduce practice features into 2026's processed dataset **for the first time
  ever, unreviewed**. Deliberately NOT run. Standing rule: no model conditions on
  practice features without the user looking first.
- `111` (position_detail) is **fully inert** — zero consumers anywhere in the
  codebase, so its `.bak` state does not matter.
- `112` (track_archetypes) is unwired from every runner script and is the only
  consumer of `109`, so `109` being stale affects nothing currently running.

## The order

1. **Fix the extractor ceilings and season-skips** — six round caps, plus
   delete the 2026 output CSVs for the extractors that skip on file existence.
   Also fix the destructive cap in `scripts/23_download_race_results.py:21`
   (full overwrite, would truncate race results back to R7). **Do not run 23.**
2. **Fix the Madrid circuit conflation** — 2026 R14 "Spanish Grand Prix"
   is Madrid but carries the Catalunya profile, and the missing-track guard does
   not fire because the key exists.
2b. **Run `scripts/38`, `44`, `49`, `51`, `110` MANUALLY** (Trap 3) — no
   runner script invokes them, and `scripts/03` hard-depends on all five. Skipping
   this reproduces Trap 1 for sector/compound/deg/racecraft and silently zeroes
   ALL of 2026 weather. Confirm each writes a 2026 CSV covering R1-14 before
   step 3. Do NOT run `52` (practice) — unreviewed, see Trap 3.
3. **`run_full_pipeline.sh`** — full rebuild, only after 2b has written real
   R1-14 extractor outputs to disk.
4. **`run_axis_elo.sh` from script 94** — rebuilds `speed_elo.csv` with R8-14.
   Skipping this is Trap 2.
5. **`scripts/74`** must be re-run before `scripts/126` reads a stale artifact.
6. **Then, and only then**: `scripts/123` (headline), `scripts/126` (regime),
   `run_audits.sh`.

## Expected, pre-committed before running

2026 is 11 teams / 23 drivers / 296 driver-rows over 14 rounds: ~77 new raw
pair-events, ~75 post-filter. Held-out **518 -> ~593 (+14%, not +90)**;
all-seasons **1645 -> ~1720**.

- Held-out Elo **70.27 -> ~68.2%**, persistence **65.83 -> ~63.7%**. Both FALL
  ~2pp because the added rows are the worst regime. **The gap stays ~+4.4pp.**
- All-seasons Elo ~67.6%, persistence ~64.2%, gap ~+3.4pp unchanged.
- McNemar held-out improves modestly to ~p=0.010-0.020.

**The two failing conservative tests cannot be rescued, structurally:**
- The **cluster test's unit is team-season**. R8-14 adds NO new team-seasons —
  2026's 11 clusters already exist from R1-7. The denominator stays ~19 held-out.
  Two-sided p moves only if a cluster FLIPS SIGN, not through power.
- The **dyadic bootstrap resamples drivers**. No new drivers. Extra rows per
  driver shave within-driver noise only; driver-level variance dominates.
  Expect the CI to narrow slightly and **still contain zero**.

**If either clears 95%, be suspicious rather than pleased** — check whether a
cluster flipped rather than concluding that power arrived.

Report the **2024 / 2025 / 2026 per-season split** alongside the pooled held-out
number. Without it, a pooled level drop will be misread as the rating degrading
when it is composition: the warm-up filter is symmetric across both predictors,
so it does not bias the contrast, but it does tilt the sample toward 2026, the
worst regime.

## Also known, to be handled after the rebuild

- `scripts/74:145` prints the label "2026 R4-7" for the mask `round >= 4`, which
  is now R4-**14**. Same pattern at `scripts/73_oos_2026_decomposition.py:106`.
- Script 74's shrink `s(tenure) = 0.6 + 0.4*min(1, tenure/24)` spanned
  **s in [0.600, 0.700]** over 7 events; over 14 it spans **[0.600, 0.817]**.
  The back half of the season is shrunk materially less. The frozen parameters
  remain valid (they re-tune on era 1 = 2022-2025 only), but **the published
  2026 effect size is not transferable and will likely shrink.**
- `tests/test_cycle_closure.py:46,67` WILL fail: TSU joined Racing Bulls and LAW
  moved to Red Bull, so the pair count moves off 65. Expected, not a regression.
- `scripts/55_predict_next_race.py:117-119` defaults to round 8, now a PAST race.
  The real next event is R15.

---

# STAND-DOWN 2026-09-23 — open decisions, pre-declared before the rebuild

Work was halted by the user with nothing in flight. All review work was idle; **no pipeline stage was executed at any point** and nothing under
`data/` was written. `speed_elo.csv` is NOT rebuilt (still 2026 R1-7). The five
`.pre_r14.bak` files are still renamed with **zero** canonical replacements.

The items below are **decisions and proposals recorded before any rebuilt number
exists**, specifically so none of them can read as post-hoc later. None is work in
flight. Nothing here has been implemented.

## D1 — stage 09 `bucket*_active` on an unprofiled circuit: adopt **NaN**, and make the drop LOUD

`safe_bucket()` was shipped returning **0**; that was endorsed without knowing a
reviewer had argued the opposite. The author then revised the view toward the
reviewer, and the argument that settles it is:

> `bucket1_active` is not a feature — it gates `delta_ctx1_strength * bucket1_active`.
> Feeding 0 puts Madrid into the well-populated *"known not high-speed"* class, and
> the row becomes **indistinguishable from a real non-high-speed event**. "Neutral
> value" does not survive `StandardScaler`: a raw 0 standardises to a definite
> non-zero contribution.

**Ruling: NaN.** The decisive asymmetry is auditability — a dropped row can be
counted and confirmed; a 0-gate is invisible. That is the same principle that
governs every other call this round.

**But neither pure option is correct, and the ruling is not complete without the
second half.** The honest cost of NaN is real: `dropna(subset=FEATURES)` at
`09:138-139` excises the ~18 Madrid pair-rows, so script 09 yields no prediction
for that event and **any ensemble averaging over it silently loses a member** —
which is itself a silent degradation, just relocated. So:

1. `safe_bucket()` returns `np.nan`.
2. Stage 09 must **print the count of rows dropped for missing track profile, by
   event**, so the abstention is visible in the run log rather than inferred.
3. Any downstream ensemble must **report** a missing member for an event rather
   than quietly averaging over the survivors. An abstention that is invisible to
   the consumer is the bug we are removing, one level down.

Do not implement (1) alone. (1) without (3) trades an invisible wrong value for an
invisible missing member.

## D2 — `scripts/55`: the mirror half of the substring bug (pre-existing, NOT fixed)

The track_key fix corrected the dangerous direction (Madrid inheriting
Catalunya's profile). The **mirror** direction survives and is still live:

`"Barcelona"` matched only the single 2026 R7 event, so the real Catalunya race
borrows from **1 prior edition instead of 9**. `resolve_track_key(2026,"Barcelona
Grand Prix")` and `resolve_track_key(2024,"Spanish Grand Prix")` return *different*
keys, so they do not pool. The fix's own verification printed
`prior runnings of this circuit in the data: 1` and it was read past.

- **Demands are correct** either way — both keys carry Catalunya's profile, so the
  race card's aero/deg numbers are right.
- What is degraded is borrowing of **measured** columns (`event_sector*_demand`,
  wet/dry), drawn from 1 edition instead of 9.
- Correct fix: borrow by true circuit via `circuit_key()` (which maps both names to
  `"Catalunya"`), not by TRACK_FEATURES key. ~3 lines.
- **Pre-existing**: the old substring version had the identical defect. The
  change neither caused nor worsened it.

## D3 — concentration diagnostic on the HEADLINE (proposal, pre-declared)

An audit showed Elo's held-out edge over the additive challengers is carried by two
pair-seasons (HAM|RUS 2024, RIC|TSU 2024; 27:11 of a 48:35 discordance). It
proposes running the same leave-out on **Elo vs persistence** — the actual
headline — on the rebuilt held-out sample.

Its stated grounds: the held-out advantage (+4.44pp) is *larger* than the
all-seasons one (+3.40pp) and the held-out window is 2024-26, exactly where those
pair-seasons sit; and the significance pattern already has the signature of a
concentrated effect — the **team-season** cluster test nearly passes (one-sided
0.0318) while the **driver-dyadic** bootstrap fails in both samples. Dyadic
resampling drops those drivers wholesale; team-season clustering does not. The
project has been treating that as a choice between clustering philosophies; it may
instead be a measurable fact about where the effect lives.

Pre-committed reading, either way:

- If the top two pair-seasons carry a majority of net discordance, the headline
  becomes "+4.4pp held-out, **of which the majority comes from N pair-seasons**",
  and that qualification travels with the number everywhere, as the power figure
  does for §8.
- If they do not, the headline is **more** robust than the dyadic CI suggests, and
  the dyadic failure is genuine driver-level variance rather than concentration.
- **Diagnostic, not a promotion or demotion.** It changes the description, not the
  shipped model.

The pre-registration also confirms **nothing in its own document leans on the challengers losing** —
§6a is stated in T22 and tau, §6b argues from the theta contrast, §6c and §8 are
topology and power. No amendment needed.

## Standing caution on how that result is written up

"Elo trails M1/M2 on the other 478 rows" is **21:24 at p=0.77 — a tie, not a
reversal**, and must not be stated as the challengers being better outside those
pairs. 2026 at 4:8 is 12 discordant rows in a reset season and supports nothing in
either direction. The defensible claim is the narrow one: **the concentration is
established; "structurally worse" is not.**

## Also settled

- The author declines the reviewer's "partly vacuous invariant" objection, correctly: the
  objection targets a same-season collision check it did not ship. Its test decides
  sameness via `CIRCUIT_ALIASES` and passes on all four legitimate groups. The
  auditors were reading the repo mid-edit — stale snapshot, not disagreement.
- Release gate for `scripts/123` is now a boxed HANDOFF GATE at the top of
  `PREREG_cycle_closure_confirmatory.md`, above the title, marked as not part of
  the pre-registration. Its load-bearing clause: **`scripts/94` is in
  `run_axis_elo.sh`, NOT `run_full_pipeline.sh`** — a full-pipeline run alone does
  not satisfy the gate.
