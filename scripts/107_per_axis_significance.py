"""
Script 107 — Per-axis significance: does each rating predict its OWN future?

Script 105 asked "do the axes improve the production race forecaster?" and the
answer was no — race pace already encodes finishing order. But that is a test
of incremental forecasting value, not of whether the ratings are meaningful.

The proper test for a RATING system is self-prediction: a defense rating should
predict who wins future defensive duels; a tyre rating should predict who
manages tyres better next time. Each axis is scored against the outcome it
claims to measure, on HELD-OUT seasons (2025-26), using only the leakage-safe
pre-event snapshot.

  SPEED      elo delta  -> teammate qualifying winner
  TELEMETRY  elo delta  -> teammate telemetry-composite winner
  TIRE       elo delta  -> teammate tyre-deg winner (lower slope)
  DEFENSE/   defense[defender] vs attack[chaser] -> was the duel held?
  ATTACK        (the coupled duel outcome, per duel-pair)

Baseline is chance (50%); significance by exact binomial test. This is not a
re-tuning of the gate — it is a different, and for a rating system more
appropriate, question.

Saves data/processed/per_axis_significance.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from src.config import PROCESSED_DIR, RAW_DIR

HOLDOUT_MIN_SEASON = 2025


def report(label, correct, n, extra=""):
    if n < 30:
        print(f"  {label:34s} n={n} — too few, skipped")
        return None
    acc = correct / n
    p = stats.binomtest(correct, n, 0.5, alternative="greater").pvalue
    lo, hi = stats.binomtest(correct, n, 0.5).proportion_ci(0.95)
    star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "   "))
    print(f"  {label:34s} {acc*100:5.1f}%  [{lo*100:.1f},{hi*100:.1f}]  n={n:5d}  p={p:.2e} {star} {extra}")
    return {"axis": label, "accuracy": acc, "n": n, "p_value": p,
            "ci_lo": lo, "ci_hi": hi, "significant_05": bool(p < 0.05)}


def teammate_axis(elo_file, elo_col, w, outcome_col, higher_wins, label):
    """Pre-event elo delta predicts the teammate winner on this axis's outcome."""
    e = pd.read_csv(PROCESSED_DIR / elo_file)[["season", "round", "driver", elo_col]]
    d = w.merge(e, on=["season", "round", "driver"], how="inner")
    d = d[d.season >= HOLDOUT_MIN_SEASON].dropna(subset=[outcome_col, elo_col])
    c = n = 0
    for (s, r, t), g in d.groupby(["season", "round", "team"]):
        if len(g) != 2:
            continue
        g = g.sort_values("driver")
        a, b = g.iloc[0], g.iloc[1]
        if a[outcome_col] == b[outcome_col]:
            continue
        pred_a = a[elo_col] > b[elo_col]
        act_a = (a[outcome_col] > b[outcome_col]) if higher_wins else (a[outcome_col] < b[outcome_col])
        n += 1
        c += int(pred_a == act_a)
    return report(label, c, n)


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    print("=" * 78)
    print("PER-AXIS SIGNIFICANCE — does each rating predict its OWN future outcome?")
    print(f"held-out seasons >= {HOLDOUT_MIN_SEASON}; pre-event ratings only; chance = 50%")
    print("=" * 78)
    out = []

    # SPEED -> teammate quali winner  (quali_delta_sec: lower = faster)
    r = teammate_axis("speed_elo.csv", "speed_elo_pre", w, "quali_delta_sec",
                      higher_wins=False, label="SPEED -> quali H2H")
    if r: out.append(r)

    # TIRE -> teammate deg winner (deg_slope_event: lower = better)
    r = teammate_axis("tire_elo.csv", "tire_elo_pre", w, "deg_slope_event",
                      higher_wins=False, label="TIRE -> tyre-deg H2H")
    if r: out.append(r)

    # TELEMETRY -> teammate telemetry-composite winner
    comp = PROCESSED_DIR / "telemetry_composite.csv"
    if comp.exists():
        wc = w.merge(pd.read_csv(comp), on=["season", "round", "event_name", "driver"], how="left")
        r = teammate_axis("telemetry_elo.csv", "telemetry_elo_pre", wc, "telemetry_score",
                          higher_wins=True, label="TELEMETRY -> technique H2H")
        if r: out.append(r)
        # and the harder cross-domain test: does telemetry Elo predict QUALI?
        r = teammate_axis("telemetry_elo.csv", "telemetry_elo_pre", wc, "quali_delta_sec",
                          higher_wins=False, label="TELEMETRY -> quali H2H (cross)")
        if r: out.append(r)

    # DEFENSE/ATTACK -> per-duel hold outcome on held-out seasons
    duel_f = [RAW_DIR / "results" / f"racecraft_laps_{s}.csv" for s in (2025, 2026)]
    duels = pd.concat([pd.read_csv(f) for f in duel_f if f.exists()], ignore_index=True)
    elo = pd.read_csv(PROCESSED_DIR / "racecraft_duel_elo.csv")
    dfd = elo.rename(columns={"driver": "defender", "defense_elo_pre": "d_def"})[
        ["season", "round", "defender", "d_def"]]
    chs = elo.rename(columns={"driver": "chaser", "attack_elo_pre": "c_atk"})[
        ["season", "round", "chaser", "c_atk"]]
    g = (duels.groupby(["season", "round", "defender", "chaser"])
         .agg(n_held=("held", "sum"), n_tot=("held", "size")).reset_index())
    g = g.merge(dfd, on=["season", "round", "defender"], how="left") \
         .merge(chs, on=["season", "round", "chaser"], how="left").dropna(subset=["d_def", "c_atk"])
    g = g[g.n_tot >= 2]
    g["hold_rate"] = g.n_held / g.n_tot
    g = g[g.hold_rate != 0.5]
    act = (g.hold_rate > 0.5).astype(int)
    # NB: duels are hugely class-imbalanced (~93% end in a hold), so accuracy
    # against a 50% null is meaningless here — a degenerate "always held"
    # predictor scores >90%. The honest measure is DISCRIMINATION (AUC) and
    # accuracy against the majority-class baseline.
    from sklearn.metrics import roc_auc_score
    base = max(act.mean(), 1 - act.mean())
    pred = (g.d_def > g.c_atk).astype(int)
    acc = float((pred == act).mean())
    auc = float(roc_auc_score(act, (g.d_def - g.c_atk)))
    p = stats.binomtest(int((pred == act).sum()), len(g), base, alternative="greater").pvalue
    print(f"  {'DEFENSE vs ATTACK -> duel held':34s} AUC={auc:.3f}  acc={acc*100:.1f}% "
          f"vs majority {base*100:.1f}%  n={len(g)}  p={p:.3f} "
          f"{'*' if p < 0.05 else '(no discrimination)'}")
    out.append({"axis": "DEFENSE vs ATTACK -> duel held (AUC)", "accuracy": auc,
                "n": len(g), "p_value": p, "ci_lo": np.nan, "ci_hi": np.nan,
                "significant_05": bool(p < 0.05)})

    if out:
        pd.DataFrame(out).to_csv(PROCESSED_DIR / "per_axis_significance.csv", index=False)
        sig = [o["axis"] for o in out if o["significant_05"]]
        print(f"\n  Significant at p<0.05: {len(sig)}/{len(out)} axes")
        for s in sig:
            print(f"    ✓ {s}")
        print("\nSaved: per_axis_significance.csv")


if __name__ == "__main__":
    main()
