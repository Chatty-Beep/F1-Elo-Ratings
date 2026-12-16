"""
Script 130 -- D3 concentration diagnostic on the HEADLINE (Elo vs persistence).

READ-ONLY. Rows are built by importing scripts/123_headline_reproduction.py's own
build_teammate_pairs()/score(), so they are identical to the headline's. Writes only
data/processed/headline_concentration_pair_seasons.csv,
data/processed/headline_concentration_leaveout.csv,
data/processed/headline_concentration.json
(the pre-existing headline_concentration.csv from an earlier run is NOT touched).

Pre-committed reading (REBUILD_ORDER.md D3): if the top two pair-seasons carry a
MAJORITY of net discordance, the headline carries the qualification
"+X pp held-out, of which the majority comes from N pair-seasons"; otherwise
"more robust than the dyadic CI suggests".
"""
import sys, json, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from src.config import PROCESSED_DIR

# Expected from data/interim/audit_logs/123_headline_reproduction.log (R1-22 rebuild)
EXPECT = dict(n=673, elo_only=73, pers_only=50, elo_acc=69.39, pers_acc=65.97)
TOPKS = (1, 2, 3, 5)


def _load_123():
    spec = importlib.util.spec_from_file_location("s123", ROOT / "scripts" / "123_headline_reproduction.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def mcnemar_two_sided(e_only, p_only):
    if e_only + p_only == 0:
        return 1.0
    return float(stats.binomtest(int(e_only), int(e_only + p_only), 0.5).pvalue)


def pair_season_table(P):
    """P needs: season, driver_a, driver_b, elo_correct, pers_correct (bool).
    Returns one row per (unordered pair, season), ranked by net discordance desc."""
    P = P.copy()
    lo = np.where(P.driver_a < P.driver_b, P.driver_a, P.driver_b)
    hi = np.where(P.driver_a < P.driver_b, P.driver_b, P.driver_a)
    P["pair"] = [f"{a}|{b}" for a, b in zip(lo, hi)]
    P["ps"] = P.pair + " " + P.season.astype(str)
    e = P.elo_correct.astype(bool) & ~P.pers_correct.astype(bool)
    q = ~P.elo_correct.astype(bool) & P.pers_correct.astype(bool)
    P["_e"], P["_p"] = e.astype(int), q.astype(int)
    T = P.groupby(["ps", "pair", "season"]).agg(
        rows=("_e", "size"), elo_only=("_e", "sum"), pers_only=("_p", "sum")).reset_index()
    T["net"] = T.elo_only - T.pers_only
    T = T.sort_values(["net", "rows", "ps"], ascending=[False, False, True]).reset_index(drop=True)
    T["rank"] = np.arange(1, len(T) + 1)
    return P, T


def leave_out(P, T, k):
    drop = set(T.ps.head(k))
    R = P[~P.ps.isin(drop)]
    n = len(R)
    ea, pa = R.elo_correct.astype(bool).mean(), R.pers_correct.astype(bool).mean()
    e = int((R._e).sum()); q = int((R._p).sum())
    return dict(k=k, removed=";".join(T.ps.head(k)), n=n, elo_only=e, pers_only=q,
                elo_acc_pct=ea * 100, pers_acc_pct=pa * 100, gap_pp=(ea - pa) * 100,
                mcnemar_p_two_sided=mcnemar_two_sided(e, q))


def analyse(P):
    P, T = pair_season_table(P)
    tot_net = int(T.net.sum())
    out = []
    for k in (0,) + TOPKS:
        r = leave_out(P, T, k) if k else dict(
            k=0, removed="", n=len(P), elo_only=int(P._e.sum()), pers_only=int(P._p.sum()),
            elo_acc_pct=P.elo_correct.astype(bool).mean() * 100,
            pers_acc_pct=P.pers_correct.astype(bool).mean() * 100, gap_pp=None,
            mcnemar_p_two_sided=None)
        if k == 0:
            r["gap_pp"] = r["elo_acc_pct"] - r["pers_acc_pct"]
            r["mcnemar_p_two_sided"] = mcnemar_two_sided(r["elo_only"], r["pers_only"])
        r["top_net"] = int(T.net.head(k).sum()) if k else 0
        r["share_of_net_pct"] = (r["top_net"] / tot_net * 100) if tot_net else float("nan")
        out.append(r)
    return P, T, pd.DataFrame(out), tot_net


def main():
    m = _load_123()
    P, n_raw = m.build_teammate_pairs()
    P = m.score(P)
    H = P[P.season >= 2024].copy()
    H["elo_correct"] = H.elo_correct.astype(bool)
    H["pers_correct"] = H.pers_correct.astype(bool)

    e = int((H.elo_correct & ~H.pers_correct).sum()); q = int((~H.elo_correct & H.pers_correct).sum())
    got = dict(n=len(H), elo_only=e, pers_only=q,
               elo_acc=round(H.elo_correct.mean() * 100, 2), pers_acc=round(H.pers_correct.mean() * 100, 2))
    if got != EXPECT:
        raise SystemExit(f"FAIL LOUDLY: held-out rows differ from 123's output. got={got} expected={EXPECT}")
    print("Reproduction check vs 123 passed:", got)

    H, T, L, tot_net = analyse(H)
    print(f"\nTotal net discordance = {tot_net} (elo_only {e} - pers_only {q}); {len(T)} pair-seasons")
    print("\nTop pair-seasons by net discordance:")
    print(T.head(10)[["rank", "ps", "rows", "elo_only", "pers_only", "net"]].to_string(index=False))
    print("\nLeave-out of top-k pair-seasons (k=0 is full held-out):")
    print(L[["k", "removed", "share_of_net_pct", "n", "elo_acc_pct", "pers_acc_pct", "gap_pp",
             "mcnemar_p_two_sided"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    named = {"HAM|RUS 2024", "RIC|TSU 2024"}
    top2 = set(T.ps.head(2))
    ranks = {n: int(T.loc[T.ps == n, "rank"].iloc[0]) if (T.ps == n).any() else None for n in named}
    top2_share = L.loc[L.k == 2, "share_of_net_pct"].iloc[0]
    majority = bool(top2_share > 50)
    print(f"\nPre-declared pair-seasons ranks: {ranks}; both still top-2: {top2 == named}")
    print(f"Top-2 share of net discordance: {top2_share:.1f}% -> majority={majority}")
    gap = L.loc[L.k == 0, "gap_pp"].iloc[0]
    if majority:
        reading = f"+{gap:.1f} pp held-out, of which the majority comes from 2 pair-seasons"
    else:
        reading = "more robust than the dyadic CI suggests"
    print("READING:", reading)

    T.to_csv(PROCESSED_DIR / "headline_concentration_pair_seasons.csv", index=False)
    L.to_csv(PROCESSED_DIR / "headline_concentration_leaveout.csv", index=False)
    with open(PROCESSED_DIR / "headline_concentration.json", "w") as f:
        json.dump(dict(reproduction_check=got, total_net=tot_net, n_pair_seasons=len(T),
                       top2=list(T.ps.head(2)), predeclared_ranks=ranks,
                       predeclared_still_top2=top2 == named, top2_share_pct=float(top2_share),
                       majority=majority, reading=reading,
                       leaveout=L.to_dict(orient="records")), f, indent=2, default=float)


if __name__ == "__main__":
    main()
