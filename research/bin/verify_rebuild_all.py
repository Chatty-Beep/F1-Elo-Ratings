#!/usr/bin/env python
"""One-command verifier for a 2026 season-extension rebuild (reads existing artifacts ONLY).

Checks every hard invariant (1-5) and every numerical band of
`research/PREREG_rebuild_readout.md`, in the PREREG section-6 locked read-out
order (corruption diagnostics first, favourable scores last), and prints one status
per item:

  PASS         inside the clean-consistent band / invariant holds
  WATCH        outside the clean band but inside the red band (audit before narrating)
  RED-FLAG     invariant violated or inside the red band: STOP, audit before any story
  NO-BASELINE  a needed "before" snapshot is not on disk; the check could not be done
               as specified (a frozen-number proxy is used where one exists, and says so)
  INFO         informational / band not pre-registered for this --last-round

Exit code: 1 if any RED-FLAG, else 0. NO-BASELINE never counts as a pass.

The numeric bands and counts are pre-registered for --last-round 14 (R8-R14 rebuild).
For any other --last-round the structural invariants still run in full, but the
count/score bands are printed as INFO (they were never pre-registered for that horizon).

"Before" snapshots: pass --baseline-dir DIR (a copy of the pre-rebuild data/processed
files made BEFORE the rebuild). Without it the verifier auto-looks for
data/processed/_pre_r14_snapshot and data/processed/_pre_season_snapshot. If none holds
an artifact, that artifact's row-identity check prints NO-BASELINE and falls back to the
frozen counts recorded in the PREREG and project records.

Never run this while a rebuild is mid-flight: derived artifacts are then stale by design.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats

PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "results"

FIRST_NEW = 8                     # first rebuilt 2026 round (R1-R7 = historical block)
BAND_ROUND = 14                   # horizon the PREREG bands were frozen for

# ---- frozen baselines (PREREG + project records, all pre-extension) ------------------------
F_ALL_N, F_ALL_ELO, F_ALL_PERS = 1645, 1123, 1067       # all seasons, pre-extension
F_HO_N, F_HO_ELO, F_HO_PERS = 518, 364, 341             # held-out 2024-26, pre-extension
F_26_N, F_26_ELO, F_26_PERS = 72, 39, 35                # 2026 R1-R7 identical rows
F_PRE26_N, F_PRE26_ELO, F_PRE26_PERS = (F_ALL_N - F_26_N, F_ALL_ELO - F_26_ELO,
                                        F_ALL_PERS - F_26_PERS)       # 1573/1084/1032
F_2425_N, F_2425_ELO, F_2425_PERS = (F_HO_N - F_26_N, F_HO_ELO - F_26_ELO,
                                     F_HO_PERS - F_26_PERS)           # 446/325/306
F_ACC_2024, F_ACC_2025 = 74.32, 71.43                   # per-season Elo accuracy, %
F_REGIME = dict(avg_ll=0.728, regime_ll=0.694, delta=-0.0337)          # 2026 R1-R7, approx
F_REGIME_TOL = 0.002
F_CC_OLD = dict(T68=118.70332117954248, T22=53.745231974680465, tau=0.0989)
F_KSS_ROWS_OLD = 151

RESULTS = []                      # (section, id, status, message)
_SEC = ["?"]


def section(title):
    _SEC[0] = title
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def emit(item, status, msg):
    RESULTS.append((_SEC[0], item, status, msg))
    print(f"  [{status:11s}] {item}: {msg}")


def band(item, value, clean, red, unit="", applicable=True, fmt="{:.4f}"):
    """clean=(lo,hi) pass band; red=(lo,hi) allowed outer band (outside -> RED-FLAG)."""
    v = fmt.format(value)
    txt = f"{v}{unit}  clean[{clean[0]}, {clean[1]}]  red-outside[{red[0]}, {red[1]}]"
    if not applicable:
        emit(item, "INFO", f"{v}{unit}  (band is pre-registered for last-round {BAND_ROUND} only)")
    elif clean[0] <= value <= clean[1]:
        emit(item, "PASS", txt)
    elif red[0] <= value <= red[1]:
        emit(item, "WATCH", txt)
    else:
        emit(item, "RED-FLAG", txt)


def guarded(fn):
    """A check that crashes is a RED-FLAG, never a silent skip."""
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            emit(fn.__name__, "RED-FLAG", f"check could not run: {type(e).__name__}: {e}")
    wrap.__name__ = fn.__name__
    return wrap


def load_script(num_prefix, alias):
    path = next((ROOT / "scripts").glob(f"{num_prefix}_*.py"))
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(name):
    f = PROC / name
    if not f.exists():
        raise FileNotFoundError(f"{f} missing")
    return pd.read_csv(f)


# ------------------------------------------------------------------ baseline discovery
def find_baseline(arg):
    cands = [Path(arg)] if arg else [PROC / "_pre_r14_snapshot", PROC / "_pre_season_snapshot"]
    for c in cands:
        if c.is_dir():
            return c
    return None


NEEDED_SNAPSHOT = ["weekend_driver_table.csv", "speed_elo.csv", "avg_quali_best_preds.csv",
                   "avg_race_best_preds.csv", "regime_quali_best_preds.csv",
                   "cycle_closure_summary.json", "kss_per_season.csv"]


# ============================================================================= sections
@guarded
def s1_identity_and_coverage(a, base):
    section("1. ROW COUNTS, COVERAGE, HISTORICAL IDENTITY, ZERO-FAMILY DIAGNOSTICS (invariants 1, 2, 5)")
    new_rounds = list(range(FIRST_NEW, a.last_round + 1))
    wdt = read("weekend_driver_table.csv")
    w26 = wdt[wdt.season == 2026]
    have = sorted(w26["round"].unique())
    miss = [r for r in range(1, a.last_round + 1) if r not in have]
    emit("wdt 2026 rounds", "RED-FLAG" if miss else "PASS",
         f"have {have[0]}-{have[-1]}, rows={len(w26)}" + (f", MISSING rounds {miss}" if miss else ""))
    over = [r for r in have if r > a.last_round]
    if over:
        emit("wdt rounds beyond --last-round", "INFO", f"{over} present (ignored for new-row blocks)")

    # ---- invariant 1: historical row identity
    print("\n  -- invariant 1: historical R1-R7 / pre-2026 row identity")
    if base is None:
        emit("snapshot", "NO-BASELINE",
             "no pre-rebuild snapshot dir found (looked for data/processed/_pre_r14_snapshot, "
             "_pre_season_snapshot, or --baseline-dir). Row-level identity/hash checks CANNOT be "
             "done; only the frozen-count proxy in section 2/4 is available. Note: "
             "data/processed/_pre_extension_snapshot (Apr 2026) holds only "
             f"{sorted(p.name for p in (PROC / '_pre_extension_snapshot').glob('*')) if (PROC / '_pre_extension_snapshot').is_dir() else 'nothing'}"
             " and is NOT a pre-R14 snapshot.")
        for n in NEEDED_SNAPSHOT:
            emit(f"snapshot:{n}", "NO-BASELINE", "no 'before' copy on disk")
    else:
        emit("snapshot", "INFO", f"using {base}")
        _identity_vs_snapshot(base, a)

    # ---- invariant 2: per-family coverage on new rows
    print("\n  -- invariant 2: per-family feature coverage on new rows "
          f"(2026 R{FIRST_NEW}-R{a.last_round}) vs 2026 R1-R7")
    new = w26[w26["round"].isin(new_rounds)]
    ref = w26[w26["round"] < FIRST_NEW]
    fam = {
        "racecraft_form": ["rolling_positions_gained_mean", "rolling_dnf_rate"],
        "volatility": ["quali_delta_volatility", "race_pace_delta_volatility",
                       "quali_delta_momentum", "race_pace_delta_momentum"],
        "style": ["style_asymmetry"],
        "cluster": ["cluster_quali_delta_mean", "cluster_race_pace_delta_mean"],
        "sectors(38)": ["rolling_sector1_delta_mean", "rolling_sector2_delta_mean",
                        "rolling_sector3_delta_mean"],
        "compounds(44)": ["rolling_compound_SOFT_delta_mean", "rolling_compound_MEDIUM_delta_mean",
                          "rolling_compound_HARD_delta_mean", "rolling_compound_asymmetry"],
        "pl_skill": ["pl_skill_pre"],
        "axis_skill": ["rolling_sector1_skill", "rolling_sector2_skill", "rolling_sector3_skill",
                       "event_sector1_demand", "event_sector2_demand", "event_sector3_demand"],
        "deg(49)": ["rolling_deg_skill"],
        "racecraft_skill(51)": ["rolling_defense_quality", "rolling_attack_quality",
                                "rolling_racecraft_net"],
        "weather(110)": ["is_wet_event", "is_dry_event", "race_wet_prior_winrate",
                         "race_dry_prior_winrate"],
    }
    for f, cols in fam.items():
        cols = [c for c in cols if c in wdt.columns]
        if not cols:
            emit(f"family {f}", "RED-FLAG", "columns absent from weekend_driver_table")
            continue
        stats_ = []
        bad = []
        for c in cols:
            nn_new, nn_ref = new[c].notna().mean(), ref[c].notna().mean()
            nz_new = (new[c].dropna() != 0).mean() if new[c].notna().any() else 0.0
            nz_ref = (ref[c].dropna() != 0).mean() if ref[c].notna().any() else 0.0
            stats_.append(f"{c}: nonnull {nn_new:.2f}/{nn_ref:.2f} nonzero|nn {nz_new:.2f}/{nz_ref:.2f}")
            if nn_ref > 0.2 and nn_new < 0.5 * nn_ref:
                bad.append(f"{c} nonnull collapsed {nn_ref:.2f}->{nn_new:.2f}")
            if nz_ref > 0.05 and nz_new == 0.0:
                bad.append(f"{c} ALL-ZERO on new rows (ref nonzero {nz_ref:.2f})")
        fam_dead = all((new[c].notna().sum() == 0) or ((new[c].dropna() == 0).all()) for c in cols)
        ref_alive = any(ref[c].notna().any() and (ref[c].dropna() != 0).any() for c in cols)
        if fam_dead and ref_alive:
            bad.append("WHOLE FAMILY dead on new rows (null or all-zero) but alive on R1-R7")
        emit(f"family {f}", "RED-FLAG" if bad else "PASS",
             ("; ".join(bad) if bad else "alive") + "   [" + " | ".join(stats_) + "]  (new/ref)")
    # practice: documented absent (script 52 never run) -> must stay absent
    pcols = [c for c in ["fp2_long_delta_sec", "fp3_short_delta_sec", "rolling_fp2_long_delta",
                         "rolling_fp3_short_delta"] if c in wdt.columns]
    p_new = sum(new[c].notna().sum() for c in pcols)
    p_ref = sum(ref[c].notna().sum() for c in pcols)
    if p_new == 0 and p_ref == 0:
        emit("family practice(52)", "INFO", "absent in both blocks, as documented "
             "(script 52 is never run without user review)")
    elif p_ref == 0 and p_new > 0:
        emit("family practice(52)", "RED-FLAG", "practice features appeared on new rows only: "
             "unreviewed script 52 output entered the dataset")
    else:
        emit("family practice(52)", "INFO", f"nonnull cells new={p_new} ref={p_ref}; confirm user reviewed")

    # pair-level exact-zero share: the safe_diff(default=0.0) trap, measured on the REAL model input
    print("\n  -- trap 1 at model-input level: exact-0.0 share of every pairwise feature (script 33)")
    m33 = load_script("33", "s33_verify")
    for task in ("quali", "race"):
        pdf = m33.build_pairwise(wdt, task)
        pdf = pdf[pdf.season == 2026]
        pn, pr = pdf[pdf["round"].isin(new_rounds)], pdf[pdf["round"] < FIRST_NEW]
        flagged, ok = [], 0
        for c in [c for c in pdf.columns if c.startswith("f_")]:
            zn, zr = (pn[c] == 0).mean(), (pr[c] == 0).mean()
            if c in ("f_fp2_long", "f_fp3_short", "f_fp2_long_form", "f_fp3_short_form"):
                continue            # practice: documented absent
            if zn >= 0.95 and zr < 0.5:
                flagged.append(f"{c} zero {zr:.2f}->{zn:.2f}")
            else:
                ok += 1
        emit(f"pair features [{task}]", "RED-FLAG" if flagged else "PASS",
             f"{ok} features ok" + (f"; ZERO-FILLED on new rows: {flagged}" if flagged else ""))

    # extractor outputs covering R1..last
    print("\n  -- trap 3: manual-extractor outputs cover R1-R%d" % a.last_round)
    for fn, who in [("sector_pace_2026.csv", "38"), ("compound_pace_2026.csv", "44"),
                    ("deg_slope_2026.csv", "49"), ("racecraft_2026.csv", "51"),
                    ("weather_2026.csv", "110"), ("racecraft_laps_2026.csv", "91"),
                    ("telemetry_skill_2026.csv", "102")]:
        f = RAW / fn
        if not f.exists():
            emit(f"extractor {who} {fn}", "RED-FLAG", "file ABSENT (a .bak does not count)")
            continue
        d = pd.read_csv(f, usecols=lambda c: c in ("round", "season"))
        rs = sorted(int(x) for x in d["round"].unique()) if "round" in d.columns else []
        need = set(range(1, a.last_round + 1))
        emit(f"extractor {who} {fn}", "RED-FLAG" if not need <= set(rs) else "PASS",
             f"rounds {rs[0] if rs else None}-{rs[-1] if rs else None}" + (f", missing {sorted(need - set(rs))}" if not need <= set(rs) else ""))
    for n in ("speed_elo.csv", "cycle_closure_summary.json", "kss_per_season.csv",
              "avg_quali_best_preds.csv", "regime_quali_best_preds.csv"):
        f = PROC / n
        if f.exists() and f.stat().st_mtime < (PROC / "weekend_driver_table.csv").stat().st_mtime:
            emit(f"stale? {n}", "RED-FLAG", "older than weekend_driver_table.csv: derived artifact not rebuilt")

    # ---- invariant 5: speed_elo includes the new rounds
    print("\n  -- invariant 5: speed_elo.csv includes 2026 R%d-R%d" % (FIRST_NEW, a.last_round))
    se = read("speed_elo.csv")
    s26 = se[se.season == 2026]
    srs = sorted(int(x) for x in s26["round"].unique())
    miss_r = [r for r in new_rounds if r not in srs]
    emit("speed_elo rounds", "RED-FLAG" if miss_r else "PASS",
         f"2026 rounds {srs[0] if srs else None}-{srs[-1] if srs else None}" + (f"; MISSING {miss_r} (Trap 2: script 94 not run)" if miss_r else ""))
    key = ["season", "round", "driver"]
    m = new[key].merge(s26[key + ["speed_elo_n_pre"]], on=key, how="left", indicator=True)
    nomatch = int((m["_merge"] == "left_only").sum())
    emit("speed_elo covers every new wdt driver-row", "RED-FLAG" if nomatch else "PASS",
         f"{len(new) - nomatch}/{len(new)} new driver-rows have a speed_elo row")


def _identity_vs_snapshot(base, a):
    for n in NEEDED_SNAPSHOT:
        if not (base / n).exists():
            emit(f"snapshot:{n}", "NO-BASELINE", f"not in {base}")
    def hist(df, rcol="round"):
        return (df.season < 2026) | ((df.season == 2026) & (df[rcol] < FIRST_NEW))
    pairs = [("weekend_driver_table.csv", ["season", "round", "driver"],
              ["quali_h2h_win", "quali_delta_sec", "racepace_h2h_win", "race_pace_delta_sec"]),
             ("speed_elo.csv", ["season", "round", "driver"], ["speed_elo_pre", "speed_elo_n_pre"]),
             ("avg_quali_best_preds.csv", ["season", "round", "team", "driver_a", "driver_b"], ["y", "pred_prob"]),
             ("avg_race_best_preds.csv", ["season", "round", "team", "driver_a", "driver_b"], ["y", "pred_prob"]),
             ("regime_quali_best_preds.csv", ["season", "round", "team", "driver_a", "driver_b"], ["y", "pred_prob"])]
    for n, key, val in pairs:
        if not (base / n).exists():
            continue
        old = pd.read_csv(base / n)
        cur = read(n)
        old, cur = old[hist(old)], cur[hist(cur)]
        mm = old.merge(cur, on=key, how="outer", suffixes=("_o", "_n"), indicator=True)
        lost, gained = int((mm._merge == "left_only").sum()), int((mm._merge == "right_only").sum())
        both = mm[mm._merge == "both"]
        diffs = {}
        for v in val:
            if v + "_o" in both:
                x, y = both[v + "_o"].astype(float), both[v + "_n"].astype(float)
                bad = ~((x == y) | (x.isna() & y.isna()) | ((x - y).abs() < 1e-9))
                diffs[v] = int(bad.sum())
        ok = lost == 0 and gained == 0 and all(d == 0 for d in diffs.values())
        emit(f"identity {n}", "PASS" if ok else "RED-FLAG",
             f"historical rows old={len(old)} new={len(cur)} lost={lost} gained={gained} value-diffs={diffs}"
             + ("" if ok else "  (acceptable only with an explicitly logged source-data repair)"))


@guarded
def s2_symmetry_and_matched_rows(a):
    section("2. PAIRWISE SYMMETRY (invariant 3) AND IDENTICAL-ROW COMPARISONS (invariant 4)")
    new_rounds = set(range(FIRST_NEW, a.last_round + 1))
    files = sorted(PROC.glob("*_best_preds.csv")) + [PROC / "regime_quali_best_preds.csv"]
    seen = set()
    for f in files:
        if f in seen or not f.exists():
            continue
        seen.add(f)
        d = pd.read_csv(f)
        need = {"season", "round", "team", "driver_a", "driver_b", "pred_prob"}
        if not need <= set(d.columns):
            continue
        d = d.dropna(subset=["pred_prob"])
        d["lo"] = d[["driver_a", "driver_b"]].min(axis=1)
        d["hi"] = d[["driver_a", "driver_b"]].max(axis=1)
        k = ["season", "round", "team", "lo", "hi"]
        g = d.groupby(k)["pred_prob"].agg(["size", "sum"]).reset_index()
        bad = g[(g["size"] != 2) | ((g["sum"] - 1).abs() > 1e-9)]
        bad_new = bad[(bad.season == 2026) & bad["round"].isin(new_rounds)]
        r26 = d[d.season == 2026]
        mx = int(r26["round"].max()) if len(r26) else 0
        no26 = len(r26) == 0
        stale = (mx < a.last_round) and not no26
        new = g[(g.season == 2026) & g["round"].isin(new_rounds)]
        pn = d[(d.season == 2026) & d["round"].isin(new_rounds)].pred_prob
        pr = d[(d.season == 2026) & (d["round"] < FIRST_NEW)].pred_prob
        half_n = float(((pn - 0.5).abs() < 1e-9).mean()) if len(pn) else 0.0
        half_r = float(((pr - 0.5).abs() < 1e-9).mean()) if len(pr) else 0.0
        pile = half_n > 0.10 and half_n > 3 * half_r
        status = "RED-FLAG" if (len(bad) or stale or pile) else "PASS"
        why = []
        if len(bad):
            why.append(f"{len(bad)} pairs violate p+p'=1 ({len(bad_new)} in new rounds)")
        if stale:
            why.append(f"STALE: max 2026 round {mx} < {a.last_round}")
        if pile:
            why.append(f"p==0.5 pile-up on new rows {half_n:.2f} vs ref {half_r:.2f}")
        if no26 and status == "PASS":
            status = "INFO"
            why.append("file has no 2026 rows at all (legacy artifact outside the rebuild chain?)")
        emit(f"symmetry {f.name}", status,
             f"{len(g)} pairs, new-round pairs={len(new)}, max2026round={mx}" + ("; " + "; ".join(why) if why else ""))

    # identical-row comparisons: COVERAGE BEFORE SCORES
    print("\n  -- identical-row comparison: coverage first")
    m123 = load_script("123", "s123_verify")
    P, n_raw = m123.build_teammate_pairs()
    wdt = read("weekend_driver_table.csv")
    raw = _raw_pairs(wdt)
    se = read("speed_elo.csv")
    P2 = raw.merge(se[["season", "round", "driver", "speed_elo_n_pre"]].rename(
        columns={"driver": "driver_a", "speed_elo_n_pre": "n_a"}), on=["season", "round", "driver_a"], how="left")
    P2 = P2.merge(se[["season", "round", "driver", "speed_elo_n_pre"]].rename(
        columns={"driver": "driver_b", "speed_elo_n_pre": "n_b"}), on=["season", "round", "driver_b"], how="left")
    P2["blk"] = np.where(P2.season < 2026, P2.season.astype(str),
                         np.where(P2["round"] < FIRST_NEW, "2026 R1-7", f"2026 R{FIRST_NEW}-{a.last_round}"))
    P["blk"] = np.where(P.season < 2026, P.season.astype(str),
                        np.where(P["round"] < FIRST_NEW, "2026 R1-7", f"2026 R{FIRST_NEW}-{a.last_round}"))
    rows = []
    for b in ["2024", "2025", "2026 R1-7", f"2026 R{FIRST_NEW}-{a.last_round}"]:
        r = P2[P2.blk == b]
        rows.append((b, len(r), int(r[["n_a", "n_b"]].isna().any(axis=1).sum()),
                     int(((r.n_a == 0) | (r.n_b == 0)).sum()), int((P.blk == b).sum())))
    print("  block               raw  elo-missing(NaN)  cold-start(n=0)  eligible")
    for b, n, nan_, cs, el in rows:
        print(f"  {b:18s} {n:5d} {nan_:16d} {cs:16d} {el:9d}")
    nb = f"2026 R{FIRST_NEW}-{a.last_round}"
    rn = next(r for r in rows if r[0] == nb)
    emit("new-block eligibility (Trap 2 detector)", "RED-FLAG" if (rn[1] == 0 or rn[4] < 0.9 * rn[1] or rn[2] > 0) else "PASS",
         f"raw={rn[1]} eligible={rn[4]} elo-missing={rn[2]} cold-start={rn[3]} "
         "(PREREG expects ~97% eligible; NaN speed_elo means rows silently dropped)")
    emit("raw 123 pair count", "INFO", f"n_raw (script 123)={n_raw}; this verifier's raw rebuild={len(raw)}")

    # avg vs regime identical cohort
    a_ = read("avg_quali_best_preds.csv")
    r_ = read("regime_quali_best_preds.csv")
    k = ["season", "round", "event_name", "team", "driver_a", "driver_b"]
    sa, sr = a_[k].drop_duplicates(), r_[k].drop_duplicates()
    mm = sa.merge(sr, on=k, how="outer", indicator=True)
    emit("avg vs regime identical rows", "PASS" if (mm._merge == "both").all() else "RED-FLAG",
         f"avg={len(sa)} regime={len(sr)} mismatched={int((mm._merge != 'both').sum())}")
    return P


@guarded
def s3_frozen_params_and_topology(a):
    section("3. FROZEN-PARAMETER AND GRAPH-TOPOLOGY INVARIANTS (scripts 74/126 and 129)")
    m74 = load_script("74", "s74_verify")
    avg_full = read("avg_quali_best_preds.csv")
    reg_full = read("regime_quali_best_preds.csv")
    wt = m74.add_era_tenure(avg_full)
    # re-derive the tuned parameters from era B (2022-2025) only
    df = wt[wt["driver_a"] < wt["driver_b"]].dropna(subset=["pred_prob", "y"]).copy()
    df["p"] = np.clip(df["pred_prob"].values, 1e-9, 1 - 1e-9)
    tune = df[df["era"] == 1]
    tune_seasons = sorted(int(x) for x in tune.season.unique())
    best = None
    for s_min in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        for K in [4, 6, 8, 10, 14, 18, 24]:
            sc = m74.ll(tune.y.astype(int).values,
                        m74.apply_shrink(tune.p.values, tune.era_tenure.values, tune.era.values, s_min, K))
            if best is None or sc < best[0]:
                best = (sc, s_min, K)
    emit("tuning sample excludes 2026", "PASS" if 2026 not in tune_seasons else "RED-FLAG",
         f"tuned on seasons {tune_seasons}")
    emit("re-tuned params == frozen (0.6, 24)", "PASS" if (best[1], best[2]) == (0.6, 24) else "RED-FLAG",
         f"(s_min, K) = ({best[1]}, {best[2]})")
    # row-by-row transform
    exp = m74.apply_shrink(np.clip(wt.pred_prob.values, 1e-9, 1 - 1e-9), wt.era_tenure.values, wt.era.values, 0.6, 24)
    chk = wt[["season", "round", "event_name", "team", "driver_a", "driver_b", "y"]].assign(exp=exp)
    obs = reg_full[["season", "round", "event_name", "team", "driver_a", "driver_b", "y", "pred_prob"]]
    j = obs.merge(chk, on=["season", "round", "event_name", "team", "driver_a", "driver_b", "y"],
                  how="outer", indicator=True)
    both = j[j._merge == "both"]
    err = float((both.pred_prob - both.exp).abs().max())
    emit("regime file == frozen transform of avg", "PASS" if (len(both) == len(j) and err < 1e-9) else "RED-FLAG",
         f"rows joined {len(both)}/{len(j)}, max|p_adj - p_expected| = {err:.2e}")
    # picks unchanged
    jj = avg_full.merge(reg_full, on=["season", "round", "event_name", "team", "driver_a", "driver_b"],
                        suffixes=("_a", "_r"))
    nt = (jj.pred_prob_a - 0.5).abs() > 1e-12
    flips = int((((jj.pred_prob_a >= 0.5) != (jj.pred_prob_r >= 0.5)) & nt).sum())
    emit("non-tied directional picks unchanged", "PASS" if flips == 0 else "RED-FLAG",
         f"{flips} flips over {int(nt.sum())} non-tied rows")
    # shrink-factor range
    d26 = wt[wt.season == 2026]
    s = m74.shrink_factor(d26.era_tenure.values, d26.era.values, 0.6, 24)
    exp_max = 0.6 + 0.4 * min(1.0, (a.last_round - 1) / 24)
    emit("shrink factor range 2026", "PASS" if (abs(s.min() - 0.6) < 1e-9 and abs(s.max() - exp_max) < 0.01) else "RED-FLAG",
         f"[{s.min():.3f}, {s.max():.3f}] expected [0.600, ~{exp_max:.3f}]")

    # regime LL deltas on canonical rows
    c = jj[jj.driver_a < jj.driver_b].dropna(subset=["pred_prob_a", "y_a"]).copy()
    c26 = c[c.season == 2026]
    def ll_(y, p):
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    def blk(m, lab):
        x = c26[m]
        if not len(x):
            return None
        la, lr = ll_(x.y_a.values, x.pred_prob_a.values), ll_(x.y_a.values, x.pred_prob_r.values)
        return la.mean(), lr.mean(), (lr - la).mean(), len(x)
    r17 = blk(c26["round"] < FIRST_NEW, "R1-7")
    rnew = blk(c26["round"] >= FIRST_NEW, "new")
    rall = blk(c26["round"] > 0, "all")
    rno = blk(c26["round"] < a.last_round, "no last")
    tup = lambda t: None if t is None else tuple(round(float(x), 4) for x in t)
    print(f"  2026 quali LL (avg, regime, delta, n):  R1-7 {tup(r17)}\n"
          f"                                       R{FIRST_NEW}-{a.last_round} {tup(rnew)}\n"
          f"                                       all {tup(rall)}\n"
          f"                                       without R{a.last_round} {tup(rno)}")
    if r17:
        ok = (abs(r17[0] - F_REGIME["avg_ll"]) < F_REGIME_TOL and abs(r17[1] - F_REGIME["regime_ll"]) < F_REGIME_TOL
              and abs(r17[2] - F_REGIME["delta"]) < 0.001)
        emit("R1-R7 regime block reproduces (frozen approx 0.728 -> 0.694, d -0.0337)",
             "PASS" if ok else "RED-FLAG", f"avg {r17[0]:.4f} regime {r17[1]:.4f} delta {r17[2]:+.4f} "
             f"(tolerances +-{F_REGIME_TOL} / +-0.001; note n includes the one tie row)")
    return rall


@guarded
def s3b_cycle_topology(a):
    cc = json.loads((PROC / "cycle_closure_summary.json").read_text())
    df = cc["df"]; dat = cc["data"]
    ap = a.last_round == BAND_ROUND
    got = (df["T68"], df["Q_het"], df["T22"])
    old = got == (68, 46, 22)
    emit("cycle df", "RED-FLAG" if old else ("PASS" if (got == (70, 47, 23) or not ap) else "RED-FLAG"),
         f"T68/Q_het/T22 = {got}" + ("  STILL OLD 68/46/22: stale summary" if old else
                                    "" if ap else "  (expected 70/47/23 only for last-round 14)"))
    gc = (dat["pair_seasons"], dat["pairs"], dat["drivers"])
    emit("cycle graph counts", "PASS" if (gc == (113, 66, 44) or not ap) and not (gc == (111, 65, 44)) else "RED-FLAG",
         f"pair-seasons/pairs/drivers = {gc} (expected 113/66/44 at R14)")
    if abs(cc["statistics"]["T68"]["stat"] - F_CC_OLD["T68"]) < 1e-6:
        emit("cycle result is not the old one", "RED-FLAG", "T68 byte-identical to the pre-extension value")
    else:
        emit("cycle result is not the old one", "PASS", f"T68={cc['statistics']['T68']['stat']:.3f} differs from 118.703")
    E = read("cycle_closure_edges.csv")
    # one component via union-find
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for x, y in zip(E.a, E.b):
        par[f(x)] = f(y)
    ncomp = len({f(x) for x in set(E.a) | set(E.b)})
    emit("cycle one component", "PASS" if ncomp == 1 else "RED-FLAG", f"components={ncomp}")
    e26 = E[E.season == 2026]
    names = set(e26.pair)
    need = {"LAW|VER", "LIN|TSU"}
    emit("named new 2026 edges present", "PASS" if need <= names or not ap else "RED-FLAG",
         f"missing {sorted(need - names)}; 2026 edges={len(e26)} (R1-R7 had 13; +2 new expected at R14)")
    # edge counts consistent with wdt (the 13 expanded edges carry the new events)
    w = read("weekend_driver_table.csv")
    w = w[(w.season == 2026) & (w["round"] <= a.last_round)].dropna(subset=["quali_delta_sec"])
    nev = 0
    for _, g in w.groupby(["round", "team"]):
        if len(g) == 2 and g.quali_delta_sec.iloc[0] != 0:
            nev += 1
    emit("2026 edge event total == wdt teammate events", "PASS" if int(e26.n.sum()) == nev else "RED-FLAG",
         f"edges sum n={int(e26.n.sum())} vs wdt events={nev}")
    emit("cycle R1-R7 snapshot reproduces old statistic", "NO-BASELINE",
         "needs a re-run of script 129 on R1-R7 data (not allowed: verifier is read-only); "
         "reproduce with the as-of data cut by the owner of script 129 if required")
    return cc


@guarded
def s4_blocks(a, P):
    section("4. R1-R7 vs R8-R%d BLOCK RESULTS (identical rows; PREREG 1 and 4)" % a.last_round)
    if P is None:
        emit("blocks", "RED-FLAG", "pair table unavailable (section 2 failed)")
        return None
    m123 = load_script("123", "s123_verify2")
    S = m123.score(P)
    ap = a.last_round == BAND_ROUND
    def acc(x):
        return len(x), 100 * x.elo_correct.mean(), 100 * x.pers_correct.mean(), int(x.elo_correct.sum()), int(x.pers_correct.sum())
    pre = S[S.season < 2026]
    p2425 = S[(S.season >= 2024) & (S.season < 2026)]
    r17 = S[(S.season == 2026) & (S["round"] < FIRST_NEW)]
    rnew = S[(S.season == 2026) & (S["round"] >= FIRST_NEW)]
    a26 = S[S.season == 2026]
    ho = S[S.season >= 2024]
    print("  block            n   Elo%   pers%   (Elo k, pers k)")
    for lab, x in [("pre-2026", pre), ("2024+2025", p2425), ("2026 R1-7", r17),
                   (f"2026 R{FIRST_NEW}-{a.last_round}", rnew), ("2026 all", a26), ("held-out 24-26", ho), ("all seasons", S)]:
        n, e, p, ek, pk = acc(x)
        print(f"  {lab:14s} {n:5d} {e:6.2f} {p:6.2f}   ({ek}, {pk})")
    # identity via frozen counts (proxy for invariant 1; NO row-level baseline)
    def eq(item, got, want):
        emit(item, "PASS" if got == want else "RED-FLAG", f"got {got} want {want}  (frozen-count PROXY, not a row hash)")
    eq("pre-2026 rows/Elo/pers reproduce", (len(pre), int(pre.elo_correct.sum()), int(pre.pers_correct.sum())),
       (F_PRE26_N, F_PRE26_ELO, F_PRE26_PERS))
    eq("2024+2025 rows/Elo/pers reproduce", (len(p2425), int(p2425.elo_correct.sum()), int(p2425.pers_correct.sum())),
       (F_2425_N, F_2425_ELO, F_2425_PERS))
    eq("2026 R1-7 rows/Elo/pers reproduce", (len(r17), int(r17.elo_correct.sum()), int(r17.pers_correct.sum())),
       (F_26_N, F_26_ELO, F_26_PERS))
    for yr, want in ((2024, F_ACC_2024), (2025, F_ACC_2025)):
        x = S[S.season == yr]
        got = round(100 * x.elo_correct.mean(), 2)
        emit(f"{yr} Elo accuracy reproduces", "PASS" if abs(got - want) < 0.006 else "RED-FLAG",
             f"{got:.2f}% vs frozen {want}%")
    emit("no 2024/2025 row changed (n)", "PASS" if len(p2425) == F_2425_N and (len(ho) - len(a26)) == F_2425_N else "RED-FLAG",
         f"all-season increment {len(S) - F_ALL_N} == held-out increment {len(ho) - F_HO_N}"
         if (len(S) - F_ALL_N) == (len(ho) - F_HO_N) else
         f"INCREMENT MISMATCH all {len(S) - F_ALL_N} vs held-out {len(ho) - F_HO_N}")
    return dict(S=S, ho=ho, a26=a26, r17=r17, rnew=rnew, ap=ap, m123=m123)


@guarded
def s5_estimates(a, ctx, regime_all, cc):
    section("5. POINT ESTIMATES WITH UNCERTAINTY AND THE FROZEN BANDS")
    if ctx is None:
        emit("estimates", "RED-FLAG", "block table unavailable")
        return
    ap, S, ho, a26, r17, rnew = ctx["ap"], ctx["S"], ctx["ho"], ctx["a26"], ctx["r17"], ctx["rnew"]
    # --- PREREG 1: 2026 teammate quali
    print("\n  -- PREREG 1: 2026 teammate quali (benchmark = 2026-specific persistence 48.61%)")
    n26 = len(a26); e26 = 100 * a26.elo_correct.mean(); p26 = 100 * a26.pers_correct.mean()
    band("2026 eligible n", n26, (140, 150), (138, 152), applicable=ap, fmt="{:.0f}")
    band("2026 Elo accuracy %", e26, (48, 61), (42, 67), "%", ap, "{:.2f}")
    band("2026 persistence %", p26, (42, 57), (36, 63), "%", ap, "{:.2f}")
    band("2026 Elo - persistence pp", e26 - p26, (-4, 12), (-18, 18), "pp", ap, "{:+.2f}")
    # --- PREREG 4: headline
    print("\n  -- PREREG 4: headline teammate Elo vs persistence (benchmark = held-out 65.83% pre-extension)")
    m123 = ctx["m123"]
    nh = len(ho); eh = 100 * ho.elo_correct.mean(); ph = 100 * ho.pers_correct.mean()
    band("held-out n", nh, (590, 598), (588, 602), "", ap, "{:.0f}")
    band("all-season n", len(S), (1715, 1725), (1710, 1730), "", ap, "{:.0f}")
    band("held-out Elo %", eh, (66.5, 70.0), (64, 72), "%", ap, "{:.2f}")
    band("held-out persistence %", ph, (62.0, 66.0), (60, 68), "%", ap, "{:.2f}")
    band("held-out Elo - persistence pp", eh - ph, (2, 7), (0, 9), "pp", ap, "{:+.2f}")
    e_only = int((ho.elo_correct & ~ho.pers_correct).sum()); p_only = int((~ho.elo_correct & ho.pers_correct).sum())
    mcn = stats.binomtest(e_only, e_only + p_only, 0.5).pvalue
    cl = ho.groupby("cluster").agg(elo=("elo_correct", "mean"), pers=("pers_correct", "mean"))
    clx = cl[cl.elo != cl.pers]
    wins, tot = int((clx.elo > clx.pers).sum()), len(clx)
    p2 = stats.binomtest(wins, tot, 0.5).pvalue
    emit("McNemar held-out (two-sided exact)", "INFO", f"elo-only={e_only} pers-only={p_only} p={mcn:.4f}  "
         "(PREREG: ~0.010-0.020 expected; reported separately, never substituted for the cluster p)")
    emit("cluster denominator (discordant team-seasons)", "PASS" if (17 <= tot <= 21 or not ap) else "RED-FLAG",
         f"{wins}/{tot}" + ("" if ap else "  (band for last-round 14 only)"))
    if ap:
        if p2 < 0.004 or p2 > 0.36:
            emit("cluster p two-sided (held-out)", "RED-FLAG", f"{p2:.4f} outside [0.004, 0.36]")
        elif 0.019 <= p2 <= 0.167:
            emit("cluster p two-sided (held-out)", "PASS", f"{p2:.4f} in [0.019, 0.167] (baseline 0.0636)")
        elif 0.01 <= p2 <= 0.25:
            emit("cluster p two-sided (held-out)", "WATCH", f"{p2:.4f} in tolerated tie band [0.01, 0.25]")
        else:
            emit("cluster p two-sided (held-out)", "WATCH", f"{p2:.4f}")
        if p2 < 0.05:
            emit("cluster p < 0.05 narrative guard", "INFO", "crossing 0.05 is a one-cluster flip, NOT new power; "
                 "name the flipped team-season before saying anything")
    else:
        emit("cluster p two-sided (held-out)", "INFO", f"{p2:.4f}")
    new_cl = set(rnew.cluster) - set(r17.cluster) - set(S[(S.season < 2026)].cluster)
    emit("new rounds add no new team-season clusters", "PASS" if not new_cl else "RED-FLAG",
         f"clusters first appearing only in R{FIRST_NEW}+: {sorted(new_cl) or 'none'}")
    # per-cluster old/new for 2026 clusters
    print("\n  2026 team-season clusters  (Elo-minus-persistence mean: R1-7 -> all)")
    for c_, g in a26.groupby("cluster"):
        o = g[g["round"] < FIRST_NEW]
        d_all = g.elo_correct.mean() - g.pers_correct.mean()
        d_old = (o.elo_correct.mean() - o.pers_correct.mean()) if len(o) else float("nan")
        print(f"    {c_:28s} n={len(g):3d}  {d_old:+.2f} -> {d_all:+.2f}")
    # dyadic
    mean, lo, hi, ndrv, pdy = m123.dyadic_bootstrap_diff(
        ho.elo_correct.values, ho.pers_correct.values, ho.driver_a.values, ho.driver_b.values, n_boot=a.dyadic_boot)
    emit("driver-dyadic bootstrap (held-out)", "INFO",
         f"{a.dyadic_boot:,} resamples, {ndrv} drivers: mean {100*mean:+.2f}pp CI [{100*lo:+.2f}, {100*hi:+.2f}] "
         f"P(diff<=0)={pdy:.4f}  (PREREG: expected to narrow slightly and still contain zero)")
    if lo > 0:
        emit("dyadic CI vs zero", "WATCH", "CI excludes zero: be suspicious, check whether a cluster flipped")

    # --- PREREG 3 regime
    print("\n  -- PREREG 3: frozen regime shrinkage, 2026 (regime minus avg; negative is better)")
    if regime_all:
        d = regime_all[2]
        band("2026 log-loss delta", d, (-0.040, 0.005), (-0.060, 0.020), "", ap, "{:+.4f}")
        emit("2026 regime n (canonical pairs)", "INFO", f"{regime_all[3]}")

    # --- PREREG 2 KSS
    print("\n  -- PREREG 2: KSS driver share, 2026 cell (reads data/processed/kss_per_season.csv)")
    k = read("kss_per_season.csv")
    k26 = k[k.season == 2026]
    if k26.empty:
        emit("KSS 2026 row", "RED-FLAG", "no 2026 row in kss_per_season.csv")
    else:
        r = k26.iloc[0]
        share, sd = 100 * r.share_driver_kss, 100 * r.share_driver_kss_boot_sd
        emit("KSS components (always print both)", "INFO",
             f"var_driver_kss={r.var_driver_kss:.3e} var_car_kss={r.var_car_kss:.3e} share={share:.2f}% "
             f"CI [{100*r.share_driver_kss_clo:.2f}, {100*r.share_driver_kss_chi:.2f}]")
        emit("KSS rows not stale (old=151)", "RED-FLAG" if int(r.n_rows) <= 200 else "PASS",
             f"2026 retained rows={int(r.n_rows)}")
        band("KSS 2026 retained rows", float(r.n_rows), (290, 305), (250, 320), "", ap, "{:.0f}")
        band("KSS driver share %", share, (0, 10), (-10, 20), "%", ap, "{:.2f}")
        band("KSS bootstrap SD pp", sd, (0.7, 1.4), (0.0, 2.0), "pp", ap, "{:.2f}")
    base = getattr(a, "_base", None)
    if base is None or not (base / "kss_per_season.csv").exists():
        emit("KSS 2018-25 era cells unmoved (>5pp = flag)", "NO-BASELINE",
             "kss_per_season.csv has no 'before' copy on disk (pass --baseline-dir)")
    else:
        o = pd.read_csv(base / "kss_per_season.csv").set_index("season").share_driver_kss
        n_ = k.set_index("season").share_driver_kss
        mv = {int(s): round(100 * (n_[s] - o[s]), 2) for s in o.index if s < 2026 and s in n_.index and abs(n_[s] - o[s]) > 0.05}
        emit("KSS 2018-25 era cells (snapshot)", "RED-FLAG" if mv else "PASS", f"cells moved >5pp: {mv or 'none'}")

    # --- PREREG 5 cycle closure
    print("\n  -- PREREG 5: cycle closure (EXPLORATORY ROBUSTNESS, NEVER CONFIRMATION)")
    if cc:
        t68 = cc["statistics"]["T68"]["stat"]; t22 = cc["statistics"]["T22"]["stat"]
        p22 = cc["statistics"]["T22"]["p_boot"]; tau = cc["tau_DL_s"]
        band("tau (s)", tau, (0.075, 0.125), (0.0, 1.0), "", ap, "{:.4f}")
        band("T22", t22, (45, 70), (0, 1e9), "", ap, "{:.2f}")
        band("T22 p_boot", p22, (0, 0.01), (0, 1), "", ap, "{:.5f}")
        band("T68", t68, (105, 140), (0, 1e9), "", ap, "{:.2f}")

    # --- section 6: weakening triggers, always printed
    section("6. WEAKENING TRIGGERS (frozen numerical definition; printed even if everything else improved)")
    if cc:
        trig = {"tau <= 0.075": tau <= 0.075, "T22 <= 43.0": t22 <= 43.0, "T22 p_boot >= 0.01": p22 >= 0.01}
        major = {"tau <= 0.060": tau <= 0.060, "T22 p_boot >= 0.05": p22 >= 0.05}
        for t_, v in trig.items():
            emit(f"weakening: {t_}", "RED-FLAG" if v else "PASS",
                 "TRIGGERED: report with the same prominence as the original rejection" if v else "not triggered")
        for t_, v in major.items():
            emit(f"MAJOR reversal: {t_}", "RED-FLAG" if v else "PASS", "TRIGGERED" if v else "not triggered")
        emit("cycle-closure label", "INFO", "EXPLORATORY ROBUSTNESS regardless of p; label is permanent")


def _raw_pairs(w):
    rows = []
    for (s, r, ev, team), g in w.groupby(["season", "round", "event_name", "team"]):
        g = g.dropna(subset=["quali_h2h_win", "quali_delta_sec"]).sort_values("driver")
        if len(g) != 2 or g.iloc[0]["quali_delta_sec"] == 0:
            continue
        rows.append({"season": s, "round": r, "team": team, "driver_a": g.iloc[0]["driver"],
                     "driver_b": g.iloc[1]["driver"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--last-round", type=int, default=14,
                    help="last 2026 round that must be present (default 14; bands pre-registered for 14 only)")
    ap.add_argument("--baseline-dir", default=None,
                    help="directory holding pre-rebuild copies of data/processed artifacts")
    ap.add_argument("--dyadic-boot", type=int, default=20000,
                    help="driver-dyadic bootstrap resamples (script 123 uses 100000)")
    a = ap.parse_args()
    base = find_baseline(a.baseline_dir)
    a._base = base
    print(f"verify_rebuild_all  last-round={a.last_round}  root={ROOT}")
    s1_identity_and_coverage(a, base)
    P = s2_symmetry_and_matched_rows(a)
    s3_out = s3_frozen_params_and_topology(a)
    section("3b. GRAPH TOPOLOGY (script 129)")
    cc = s3b_cycle_topology(a)
    ctx = s4_blocks(a, P)
    regime_all = None
    if s3_out is not None:
        regime_all = (0, 0, s3_out[2], s3_out[3])
    s5_estimates(a, ctx, regime_all, cc)
    section("SUMMARY")
    from collections import Counter
    c = Counter(s for _, _, s, _ in RESULTS)
    print("  " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
    for sec, item, st, msg in RESULTS:
        if st == "RED-FLAG":
            print(f"  RED-FLAG  {item}: {msg[:200]}")
    for sec, item, st, msg in RESULTS:
        if st == "NO-BASELINE":
            print(f"  NO-BASELINE  {item}")
    print("\n  OVERALL:", "RED-FLAG (audit before narrating)" if c.get("RED-FLAG") else
          "no red flags (NO-BASELINE items above are NOT passes)")
    sys.exit(1 if c.get("RED-FLAG") else 0)


if __name__ == "__main__":
    main()
