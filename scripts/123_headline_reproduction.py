"""
Script 123 — Reproduce the project's headline result on demand.

THE GAP THIS FILLS. The headline claim in REPORT.md / RATINGS_FINAL.md / CHANGELOG.md
("car-exact teammate speed Elo beats the free persistence baseline") is not
computed by any other script in the pipeline. 117_final_ratings.py prints the
table as hard-coded text; 108_rigorous_validation.py and 121_predictability_ceiling.py
answer adjacent but different questions. Anyone who wanted to re-verify the
headline had to reconstruct it by hand. This script is that reconstruction,
saved so `python scripts/123_headline_reproduction.py` regenerates it.

TWO PREDICTORS, evaluated on identical rows, predicting the teammate qualifying
head-to-head (quali_h2h_win):

  - PERSISTENCE (free baseline): sign of each driver's own pre-event
    `rolling_quali_delta_mean` (already computed in weekend_driver_table.csv).
    Whichever of the two teammates has the more negative (faster) rolling mean
    is predicted to out-qualify the other this weekend.
  - TEAMMATE ELO: sign of the pre-event `speed_elo_pre` comparison (car-exact
    teammate channel only; see 94_build_speed_elo.py, field channel disabled).

ELIGIBILITY FILTER — READ THIS BEFORE "FIXING" THE ROW COUNT.
This script's eligibility filter is a PER-DRIVER WARM-UP filter: a row counts
only if BOTH drivers already have >=1 prior car-exact teammate comparison
(speed_elo_n_pre > 0) AND a defined rolling_quali_delta_mean — i.e. both
predictors must actually be defined, not still sitting on an uninformative
cold-start value. Applied to the 1676 raw teammate-pair-events (one team, one
event, two drivers, non-zero quali_delta_sec), this leaves n=1645 (n=518 on
the 2024-26 holdout).

scripts/121_predictability_ceiling.py reports a DIFFERENT count (n=1652,
K=97 pair-seasons) using a DIFFERENT, deliberately unrelated filter: it keeps
a specific two-driver PAIRING's events only if that pairing met >=6 times
within one season (MIN_EVENTS_PER_PAIR), for variance-decomposition power.
That is a pair-season recurrence filter; this script's is a per-driver
career-warmup filter. Both are correct for what they measure. They draw
overlapping but non-identical subsets of the same 1676-row universe (this
script drops 31 cold-start rows; 121 drops 24 short-pairing rows) — the
similar magnitude of the two drops is coincidence, not shared accounting.
Do not "reconcile" the two counts; they are not the same quantity.

Read-only. Prints the headline table; saves nothing (the numbers belong in
docs, not a new artifact file, until someone decides this should feed 117).
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from src.config import PROCESSED_DIR
from src.ratings.elo import add_event_index

N_BOOT_DYADIC = 100_000


def dyadic_bootstrap_diff(correct_a, correct_b, d_a, d_b, n_boot=N_BOOT_DYADIC, seed=0):
    """95% CI on mean(correct_a) - mean(correct_b) (e.g. Elo minus persistence),
    via the driver-dyadic (Aronow-Samii-Assenova) resample used by
    108_rigorous_validation.dyadic_bootstrap: resample DRIVERS with
    replacement, weight each pair-observation by count[driver_a]*count[driver_b].

    This is NOT just 108's dyadic_bootstrap called twice. That function
    returns only summary statistics for a single array, and two independent
    calls would draw unrelated resamples for the two predictors — invalid for
    a CI on their DIFFERENCE, which needs both predictors evaluated under the
    SAME per-replicate resample (a paired bootstrap). This reimplements the
    identical weighting scheme jointly over both arrays so the pairing holds.
    """
    correct_a = np.asarray(correct_a, float)
    correct_b = np.asarray(correct_b, float)
    drivers = np.unique(np.concatenate([d_a, d_b]))
    di = {d: i for i, d in enumerate(drivers)}
    ia = np.array([di[x] for x in d_a])
    ib = np.array([di[x] for x in d_b])
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(drivers), len(drivers)), minlength=len(drivers))
        wt = cnt[ia] * cnt[ib]
        s = wt.sum()
        diffs[k] = ((correct_a * wt).sum() - (correct_b * wt).sum()) / s if s > 0 else np.nan
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_le0 = float(np.mean(diffs <= 0))
    return float(diffs.mean()), float(lo), float(hi), len(drivers), p_le0


def build_teammate_pairs():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w = add_event_index(w)
    speed = pd.read_csv(PROCESSED_DIR / "speed_elo.csv")

    rows = []
    for (s, r, ev, team), g in w.groupby(["season", "round", "event_name", "team"]):
        g = g.dropna(subset=["quali_h2h_win", "quali_delta_sec"]).sort_values("driver")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        if a["quali_delta_sec"] == 0:
            continue
        rows.append({
            "event_idx": int(a["event_idx"]), "season": s, "round": r, "team": team,
            "driver_a": a["driver"], "driver_b": b["driver"],
            "h2h_a_win": float(a["quali_h2h_win"]),
        })
    P = pd.DataFrame(rows)
    n_raw = len(P)

    se = speed[["season", "round", "driver", "speed_elo_pre", "speed_elo_n_pre"]]
    P = P.merge(se.rename(columns={"driver": "driver_a", "speed_elo_pre": "elo_a", "speed_elo_n_pre": "n_a"}),
                on=["season", "round", "driver_a"], how="left")
    P = P.merge(se.rename(columns={"driver": "driver_b", "speed_elo_pre": "elo_b", "speed_elo_n_pre": "n_b"}),
                on=["season", "round", "driver_b"], how="left")

    roll = w[["season", "round", "driver", "rolling_quali_delta_mean"]]
    P = P.merge(roll.rename(columns={"driver": "driver_a", "rolling_quali_delta_mean": "roll_a"}),
                on=["season", "round", "driver_a"], how="left")
    P = P.merge(roll.rename(columns={"driver": "driver_b", "rolling_quali_delta_mean": "roll_b"}),
                on=["season", "round", "driver_b"], how="left")

    # PER-DRIVER WARM-UP FILTER (see module docstring). NOT the same filter as
    # 121's pair-season recurrence filter — do not merge the two concepts.
    P = P[(P.n_a > 0) & (P.n_b > 0)].dropna(subset=["roll_a", "roll_b"]).copy()
    P["cluster"] = P.team + "|" + P.season.astype(str)

    # No observed tie has ever needed a tiebreak rule (persistence predicts by
    # roll_a < roll_b; Elo by elo_a > elo_b). If new data ever produces one,
    # fail loudly rather than silently resolving it via float comparison —
    # inventing a tiebreak rule now, with zero rows to validate it against,
    # would be exactly the kind of unvalidated judgement call this project's
    # guardrail warns against.
    assert not (P.roll_a == P.roll_b).any(), (
        "persistence tie encountered (roll_a == roll_b) — no tiebreak rule is "
        "implemented; decide one deliberately rather than falling through to "
        "whatever '<' does on equal floats")
    assert not (P.elo_a == P.elo_b).any(), (
        "Elo tie encountered post-warm-up (elo_a == elo_b) — no tiebreak rule "
        "is implemented; decide one deliberately")
    return P, n_raw


def score(P):
    P = P.copy()
    P["elo_correct"] = (P.elo_a > P.elo_b).astype(float) == P.h2h_a_win
    P["pers_correct"] = (P.roll_a < P.roll_b).astype(float) == P.h2h_a_win
    return P


def report(P, label):
    n = len(P)
    elo_acc = P.elo_correct.mean()
    pers_acc = P.pers_correct.mean()

    e_only = int(((P.elo_correct) & (~P.pers_correct)).sum())
    p_only = int(((~P.elo_correct) & (P.pers_correct)).sum())
    mcnemar_p = stats.binomtest(e_only, e_only + p_only, 0.5).pvalue  # two-sided, exact

    cl = P.groupby("cluster").agg(elo=("elo_correct", "mean"), pers=("pers_correct", "mean"))
    cl = cl[cl.elo != cl.pers]
    wins, tot = int((cl.elo > cl.pers).sum()), len(cl)
    # Both sidedness conventions are printed, unlabelled preference given to
    # neither. The published number uses ONE-SIDED (alternative='greater' —
    # matching scripts/108_rigorous_validation.py's convention, directional
    # hypothesis "Elo beats persistence"). The TWO-SIDED value is also printed
    # so a reader can see whether the result depends on that choice — an
    # asymmetry (McNemar two-sided, this test one-sided) exists in the
    # published numbers with no documented justification; do not editorialise
    # about it here, just show both.
    cluster_p_one_sided = stats.binomtest(wins, tot, 0.5, alternative="greater").pvalue
    cluster_p_two_sided = stats.binomtest(wins, tot, 0.5, alternative="two-sided").pvalue

    dy_mean, dy_lo, dy_hi, dy_ndrv, dy_p = dyadic_bootstrap_diff(
        P.elo_correct.values, P.pers_correct.values, P.driver_a.values, P.driver_b.values)

    print(f"\n{label}  (n={n})")
    print(f"  persistence accuracy : {pers_acc*100:.2f}%")
    print(f"  teammate Elo accuracy: {elo_acc*100:.2f}%   (Elo - persistence = {(elo_acc-pers_acc)*100:+.1f}pp)")
    print(f"  McNemar on discordant pairs (elo-only={e_only}, pers-only={p_only}), "
          f"two-sided exact p = {mcnemar_p:.4f}")
    print(f"  team-season cluster test: Elo wins {wins}/{tot} clusters — "
          f"one-sided exact p = {cluster_p_one_sided:.4f}, two-sided exact p = {cluster_p_two_sided:.4f}")
    print(f"  driver-dyadic bootstrap ({N_BOOT_DYADIC:,} resamples, {dy_ndrv} drivers) on "
          f"Elo-minus-persistence: mean {dy_mean*100:+.2f}pp, 95% CI [{dy_lo*100:+.2f}, {dy_hi*100:+.2f}]pp, "
          f"P(diff<=0) = {dy_p:.4f}")
    return {
        "label": label, "n": n, "persistence_acc": pers_acc, "elo_acc": elo_acc,
        "mcnemar_p_two_sided": mcnemar_p, "cluster_wins": wins, "cluster_total": tot,
        "cluster_p_one_sided": cluster_p_one_sided, "cluster_p_two_sided": cluster_p_two_sided,
        "dyadic_diff_mean": dy_mean, "dyadic_diff_ci_lo": dy_lo, "dyadic_diff_ci_hi": dy_hi,
        "dyadic_p_diff_le_0": dy_p,
    }


def main():
    P, n_raw = build_teammate_pairs()
    P = score(P)
    print("=" * 78)
    print("HEADLINE REPRODUCTION: car-exact teammate speed Elo vs free persistence")
    print("=" * 78)
    print(f"{n_raw} raw teammate-pair-events -> {len(P)} after the per-driver "
          f"warm-up filter (see module docstring)")

    report(P, "ALL SEASONS")
    report(P[P.season >= 2024], "HELD-OUT 2024-26")

    print("\nExpected (from REPORT.md / CHANGELOG.md): n=1645/518, persistence "
          "64.9%/65.8%, Elo 68.3%/70.3%, McNemar p=0.0006/0.021 (two-sided), "
          "cluster 39/59 (p=0.009) / 14/19 (p=0.032) (both ONE-SIDED).")


if __name__ == "__main__":
    main()
