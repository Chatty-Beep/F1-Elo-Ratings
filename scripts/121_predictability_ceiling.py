"""
Script 121 — How much of the teammate qualifying H2H is predictable AT ALL?

Four independent approaches (telemetry, speed-Elo, the multi-axis system, and a
GPU Plackett-Luce model with interactions) have each failed to beat a free
"persistence" baseline at ~64-65%. Before concluding the models are bad, ask
the prior question: what is the CEILING?

MODEL. For a teammate pair p at event e:

    quali_delta[p,e] = true_gap[p] + noise[p,e],    noise ~ N(0, sigma^2)

`true_gap[p]` is the stable skill/setup difference between the two drivers;
`noise` is everything event-specific (track, conditions, traffic, session
disruption, luck). An ORACLE that knew `true_gap[p]` exactly still only picks
the winner correctly when the noise does not flip the sign:

    P(correct | pair p) = Phi( |true_gap[p]| / sigma )
    CEILING = E_p[ Phi(|true_gap| / sigma) ]  weighted by each pair's events

So the ceiling is set by how large the true gaps are RELATIVE to event noise —
a property of the sport, not of any model.

ESTIMATION. Within-pair variance decomposition on `quali_delta_sec`:
  sigma^2      = mean within-pair variance across events (event noise)
  var(true_gap)= var of pair means, de-biased by sigma^2/n_p (the sampling
                 variance of a pair mean), i.e. a standard random-effects /
                 ANOVA estimator.
Reliability (ICC) = var(true) / (var(true) + sigma^2) is reported alongside,
plus a SPLIT-HALF empirical check that does not rely on the normal assumption:
correlate each pair's mean gap in odd vs even events.

We also compute the ceiling for a "shrinkage oracle" that only knows each
pair's gap as well as n_p events allow — the realistic best case, which is
what persistence is actually approximating.

Read-only. Saves data/processed/predictability_ceiling.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from src.config import PROCESSED_DIR

MIN_EVENTS_PER_PAIR = 6


def main():
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    rows = []
    for (s, r, t), g in w.groupby(["season", "round", "team"]):
        g = g.dropna(subset=["quali_delta_sec"]).sort_values("driver")
        if len(g) != 2:
            continue
        a = g.iloc[0]
        if a["quali_delta_sec"] == 0:
            continue
        rows.append({"season": s, "round": r, "team": t,
                     "pair": f"{g.iloc[0].driver}|{g.iloc[1].driver}|{s}",
                     "delta": float(a["quali_delta_sec"])})
    P = pd.DataFrame(rows)
    cnt = P.groupby("pair")["delta"].size()
    P = P[P["pair"].isin(cnt[cnt >= MIN_EVENTS_PER_PAIR].index)]
    print(f"{len(P)} teammate-event observations over {P['pair'].nunique()} "
          f"pair-seasons (>= {MIN_EVENTS_PER_PAIR} events each)\n")

    # ---- variance decomposition ----
    grp = P.groupby("pair")["delta"]
    n_p = grp.size()
    mean_p = grp.mean()
    var_within = grp.var(ddof=1)
    sigma2 = float((var_within * (n_p - 1)).sum() / (n_p - 1).sum())   # pooled
    sigma = np.sqrt(sigma2)
    var_means = float(mean_p.var(ddof=1))
    var_true = max(var_means - sigma2 * float((1.0 / n_p).mean()), 1e-9)
    icc = var_true / (var_true + sigma2)

    print("VARIANCE DECOMPOSITION of the teammate qualifying gap")
    print(f"  event noise      sigma = {sigma:.3f} s   (within-pair, per event)")
    print(f"  stable skill gap sd    = {np.sqrt(var_true):.3f} s   (between pairs)")
    print(f"  reliability (ICC)      = {icc:.3f}  -> {icc*100:.0f}% of the variance in a "
          f"single weekend's gap is stable skill")

    # ---- the ceiling ----
    # oracle knows true_gap exactly
    true_gap_hat = mean_p                      # unbiased for true_gap
    w_p = n_p / n_p.sum()
    p_oracle = float((stats.norm.cdf(np.abs(true_gap_hat) / sigma) * w_p).sum())

    # shrinkage oracle: knows the gap only as well as n_p events allow.
    # its estimate has sd sqrt(sigma^2/n_p); the decision is on the estimate,
    # so P(correct) = E[Phi(|g| / sqrt(sigma^2 + sigma^2/n_p))]
    p_realistic = float((stats.norm.cdf(np.abs(true_gap_hat) /
                                        np.sqrt(sigma2 + sigma2 / n_p)) * w_p).sum())

    print("\nPREDICTABILITY CEILING (teammate quali H2H)")
    print(f"  perfect oracle (knows true gap exactly)   : {p_oracle*100:.1f}%")
    print(f"  realistic oracle (gap estimated from n_p) : {p_realistic*100:.1f}%")
    print(f"  observed persistence baseline             : ~64-65%")
    print(f"  best model achieved                       : ~64-65%")

    # ---- split-half empirical check (no normality assumption) ----
    P = P.sort_values(["pair", "season", "round"]).copy()
    P["k"] = P.groupby("pair").cumcount()
    odd = P[P.k % 2 == 1].groupby("pair")["delta"].mean()
    even = P[P.k % 2 == 0].groupby("pair")["delta"].mean()
    both = odd.index.intersection(even.index)
    r_sh = float(np.corrcoef(odd[both], even[both])[0, 1])
    # Spearman-Brown corrected to full length
    r_full = 2 * r_sh / (1 + r_sh)
    print("\nSPLIT-HALF CHECK (assumption-free)")
    print(f"  odd vs even events, pair mean gap: r = {r_sh:.3f} "
          f"(Spearman-Brown full-length {r_full:.3f}, n={len(both)} pairs)")

    # ---- empirical oracles: in-sample (biased) vs leave-one-out (honest) ----
    P["pair_mean"] = P["pair"].map(mean_p)
    emp = float((np.sign(P["pair_mean"]) == np.sign(P["delta"])).mean())
    # LOO: predict each event from its pair's mean EXCLUDING that event.
    # The in-sample figure is optimistically biased because the target event is
    # part of the mean judging it (for a 6-event pair, 1/6 of it) — it partly
    # predicts itself. LOO removes exactly that.
    s_p = P.groupby("pair")["delta"].transform("sum")
    n_pe = P.groupby("pair")["delta"].transform("size")
    loo_mean = (s_p - P["delta"]) / (n_pe - 1)
    loo = float((np.sign(loo_mean) == np.sign(P["delta"])).mean())
    print(f"\n  EMPIRICAL ORACLES (sign of the pair's own mean gap)")
    print(f"    in-sample (biased, event predicts itself) : {emp*100:.1f}%")
    print(f"    leave-one-out (honest)                    : {loo*100:.1f}%")

    head_par = p_realistic * 100 - 64.5
    head_loo = loo * 100 - 64.5
    captured = (64.5 - 50) / (p_oracle * 100 - 50) * 100
    print("\nINTERPRETATION")
    print(f"  Ceiling estimates that a causal predictor could actually reach:")
    print(f"    parametric realistic oracle : {p_realistic*100:.1f}%  (headroom {head_par:+.1f}pp)")
    print(f"    empirical leave-one-out     : {loo*100:.1f}%  (headroom {head_loo:+.1f}pp)")
    print(f"  Persistence already captures {captured:.0f}% of the total achievable")
    print(f"  edge over a coin flip (50% -> {p_oracle*100:.1f}% perfect-oracle ceiling).")
    if max(head_par, head_loo) < 4:
        print("  => The task is close to SATURATED. Event noise (sigma=%.2fs) swamps the"
              % sigma)
        print("     stable skill gap (sd=%.2fs); ICC is only %.2f. The repeated failure of"
              % (np.sqrt(var_true), icc))
        print("     sophisticated models to beat persistence is a property of the PROBLEM,")
        print("     not evidence that the models are poorly built.")
    else:
        print("  => Some headroom remains; worth hunting for where it lives.")

    pd.DataFrame([{
        "sigma_event_noise_s": sigma, "sd_true_gap_s": np.sqrt(var_true),
        "icc": icc, "ceiling_perfect_oracle": p_oracle,
        "ceiling_realistic_oracle": p_realistic,
        "split_half_r": r_sh, "spearman_brown_r": r_full,
        "empirical_insample_oracle": emp, "persistence_baseline": 0.645,
        "n_obs": len(P), "n_pairs": int(P["pair"].nunique()),
    }]).to_csv(PROCESSED_DIR / "predictability_ceiling.csv", index=False)
    print("\nSaved: predictability_ceiling.csv")


if __name__ == "__main__":
    main()
