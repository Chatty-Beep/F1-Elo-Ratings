"""
Script 74 — Regime-aware quali shrinkage (regulation-reset uncertainty).

Motivation (RESULTS §4.5.1): the teammate-H2H quali model degrades at the
start of a new technical-regulation era because its priors were learned on
the *previous* generation of cars. This is visible at BOTH regime
boundaries in the data:

  - 2022 (first ground-effect year): quali ll 0.650 — the worst year of
    the 2022-2025 era (asymptote ~0.55).
  - 2026 (first new-formula year):   quali ll 0.728 — worse than the
    0.693 random baseline.

If early-in-era priors are *worse than random*, then shrinking the
prediction toward 0.5 should reduce log-loss. We make this generalisable
and leakage-free by TUNING the shrinkage on the 2022 boundary (in-sample)
and APPLYING the frozen parameters to 2026 (true holdout) — params learned
on one regime boundary transferred to another.

Shrinkage (post-hoc on the existing avg model, no retraining):
    p_adj = 0.5 + (p - 0.5) * s(tenure)
    s(tenure) = s_min + (1 - s_min) * min(1, tenure / K)
where `tenure` = number of events elapsed since the era began (0 at the
era's first event). Only applied to eras that FOLLOW a prior era (2022,
2026) — era A (2018, the dataset's cold-start) is left unadjusted.

Saves data/processed/regime_aware_quali_preds.csv and prints a report.
Race is intentionally excluded: the diagnostic shows no consistent race
regime effect (2022 was not its era's worst year; 2025 was worse).
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score, brier_score_loss

from src.config import PROCESSED_DIR

EPS = 1e-9
# Major technical-regulation resets within the data window (FastF1 starts 2018).
ERA_STARTS = [2018, 2022, 2026]


def era_of(season):
    e = 0
    for i, s in enumerate(ERA_STARTS):
        if season >= s:
            e = i
    return e


def add_era_tenure(df):
    """Tenure = #events since the current era's first event (0-based, global)."""
    events = (df[["season", "round", "event_name"]].drop_duplicates()
              .sort_values(["season", "round"]).reset_index(drop=True))
    events["event_idx"] = np.arange(len(events))
    events["era"] = events["season"].apply(era_of)
    era_start_idx = events.groupby("era")["event_idx"].transform("min")
    events["era_tenure"] = events["event_idx"] - era_start_idx
    return df.merge(events[["season", "round", "event_name", "era", "era_tenure"]],
                    on=["season", "round", "event_name"], how="left")


def shrink_factor(tenure, era, s_min, K):
    """s in [s_min, 1]. Era 0 (cold-start, no prior era) is never shrunk."""
    base = s_min + (1.0 - s_min) * np.minimum(1.0, tenure / K)
    return np.where(era == 0, 1.0, base)


def apply_shrink(p, tenure, era, s_min, K):
    s = shrink_factor(tenure, era, s_min, K)
    return 0.5 + (p - 0.5) * s


def ll(y, p):
    return float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))


def acc(y, p):
    return float(accuracy_score(y, (p >= 0.5).astype(int)))


def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            e += (m.sum() / len(p)) * abs(p[m].mean() - y[m].mean())
    return float(e)


def main():
    full = pd.read_csv(PROCESSED_DIR / "avg_quali_best_preds.csv")
    full = add_era_tenure(full)
    # Deduped view (driver_a<driver_b) for diagnostics / tuning / metrics.
    df = full[full["driver_a"] < full["driver_b"]].dropna(subset=["pred_prob", "y"]).copy()
    df["y"] = df["y"].astype(int)
    df["p"] = np.clip(df["pred_prob"].values, EPS, 1 - EPS)

    # ---- Diagnostic: log-loss by era-tenure bin at each post-reset boundary ----
    print("=" * 64)
    print("Diagnostic — quali log-loss by era-tenure (events since reset)")
    print("=" * 64)
    for season_lbl, era_idx in [("2022 (era B start)", 1), ("2026 (era C start)", 2)]:
        sub = df[df["era"] == era_idx]
        print(f"\n{season_lbl}:  (random baseline = 0.6931)")
        for lo, hi, lbl in [(0, 5, "tenure 0-4 (first ~5 events)"),
                            (5, 12, "tenure 5-11"),
                            (12, 9999, "tenure 12+")]:
            s = sub[(sub["era_tenure"] >= lo) & (sub["era_tenure"] < hi)]
            if len(s):
                print(f"  {lbl:30s} n={len(s):4d}  ll={ll(s.y.values, s.p.values):.4f}  "
                      f"acc={acc(s.y.values, s.p.values):.3f}")

    # ---- Tune (s_min, K) on the 2022 boundary ONLY (in-sample) ----
    tune = df[df["era"] == 1]  # 2022-2025; the shrink mostly affects early-2022
    yt, pt, ten_t, era_t = tune.y.values, tune.p.values, tune.era_tenure.values, tune.era.values
    best = None
    for s_min in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        for K in [4, 6, 8, 10, 14, 18, 24]:
            padj = apply_shrink(pt, ten_t, era_t, s_min, K)
            score = ll(yt, padj)
            if best is None or score < best[0]:
                best = (score, s_min, K)
    _, s_min, K = best
    base_2022 = ll(yt, pt)
    print(f"\nTuned on 2022-era (era B): s_min={s_min}, K={K}  "
          f"-> era-B ll {base_2022:.4f} -> {best[0]:.4f}")

    # ---- Apply frozen params everywhere; evaluate per slice ----
    df["p_adj"] = apply_shrink(df["p"].values, df["era_tenure"].values,
                               df["era"].values, s_min, K)

    print("\n" + "=" * 64)
    print(f"Frozen shrinkage (s_min={s_min}, K={K}) — baseline vs regime-aware")
    print("=" * 64)
    max_r26 = int(df.loc[df["season"] == 2026, "round"].max())
    slices = [
        ("2022 only (TUNE boundary)", df["season"] == 2022),
        ("2026 only (OOS boundary)",  df["season"] == 2026),
        ("2026 R1-3",                 (df["season"] == 2026) & (df["round"] <= 3)),
        (f"2026 R4-{max_r26}",        (df["season"] == 2026) & (df["round"] >= 4)),
        ("2025 (guard: should ~=)",   df["season"] == 2025),
        ("ALL in-sample",             df["season"] < 2026),
        ("ALL rows",                  df["season"] > 0),
    ]
    print(f"{'slice':28s} {'n':>5}  {'ll_base':>8} {'ll_adj':>8} {'Δll':>8}  "
          f"{'acc':>6} {'ece_b':>6} {'ece_a':>6}")
    rows = []
    for lbl, mask in slices:
        s = df[mask]
        if not len(s):
            continue
        y = s.y.values; pb = s.p.values; pa = s.p_adj.values
        llb, lla = ll(y, pb), ll(y, pa)
        r = dict(slice=lbl, n=len(s), ll_base=llb, ll_adj=lla, dll=lla - llb,
                 acc=acc(y, pb), ece_base=ece(y, pb), ece_adj=ece(y, pa))
        rows.append(r)
        print(f"{lbl:28s} {len(s):>5}  {llb:>8.4f} {lla:>8.4f} {lla-llb:>+8.4f}  "
              f"{r['acc']:>6.3f} {r['ece_base']:>6.3f} {r['ece_adj']:>6.3f}")

    # ---- Oracle upper bound: best s_min,K fit to 2026 itself (overfit ref) ----
    o = df[df["season"] == 2026]
    yo, po, to, eo = o.y.values, o.p.values, o.era_tenure.values, o.era.values
    ob = None
    for s_min2 in np.linspace(0, 1, 21):
        for K2 in [2, 4, 6, 8, 10, 14, 20, 30]:
            sc = ll(yo, apply_shrink(po, to, eo, s_min2, K2))
            if ob is None or sc < ob[0]:
                ob = (sc, s_min2, K2)
    print(f"\n[oracle, overfit-to-2026 ref only] best 2026 ll={ob[0]:.4f} "
          f"(s_min={ob[1]:.2f},K={ob[2]}) vs baseline {ll(yo, po):.4f} "
          f"vs frozen {ll(yo, apply_shrink(po, to, eo, s_min, K)):.4f}")

    out = df[["season", "round", "event_name", "team", "driver_a", "driver_b",
              "y", "pred_prob", "era", "era_tenure", "p_adj"]].copy()
    out.to_csv(PROCESSED_DIR / "regime_aware_quali_preds.csv", index=False)
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / "regime_aware_quali_summary.csv", index=False)
    # Persist the parameters actually used (tuned on era B = 2022-2025 only, never 2026) so the
    # audit (scripts/126) checks the serving file against THESE, not a stale hard-coded pair.
    import json
    (PROCESSED_DIR / "regime_shrink_params.json").write_text(json.dumps(
        {"s_min": float(s_min), "K": int(K), "tuned_on": "era 1 (2022-2025)",
         "note": "(0.6, 24) was the value tuned against the pre-2026-12-05 leaky ensemble"}, indent=2))

    # Full-schema tracked model file: BOTH pair directions, pred_prob = p_adj.
    # The shrinkage is symmetric (s depends only on the event), so this passes
    # the pairwise-symmetry test, and the OOS evaluator (script 53) picks it up
    # as model "quali_regime" alongside quali_avg.
    fp = full.dropna(subset=["pred_prob"]).copy()
    fp_adj = apply_shrink(np.clip(fp["pred_prob"].values, EPS, 1 - EPS),
                          fp["era_tenure"].values, fp["era"].values, s_min, K)
    track = fp[["season", "round", "event_name", "team", "driver_a", "driver_b", "y"]].copy()
    track["pred_prob"] = fp_adj
    track["pred_label"] = (fp_adj >= 0.5).astype(int)
    track.to_csv(PROCESSED_DIR / "regime_quali_best_preds.csv", index=False)
    print(f"\nSaved: regime_aware_quali_preds.csv, regime_aware_quali_summary.csv, "
          f"regime_quali_best_preds.csv")


if __name__ == "__main__":
    main()
