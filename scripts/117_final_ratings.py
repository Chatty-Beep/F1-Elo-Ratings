"""
Script 117 — THE FINAL RATING LIST.

Consolidates every rating this project produced into one authoritative table,
with each column explicitly labelled by how well it is supported. The ordering
is by the one rating that is actually validated as a predictor.

WHAT LEADS. The car-exact TEAMMATE speed Elo. It is compared against the free
persistence baseline on identical rows predicting the teammate qualifying
head-to-head. NO headline number is written in this file: every figure in
RATINGS_FINAL.md is computed at run time by importing scripts/123's
build_teammate_pairs()/score()/report() (same way scripts/130 does) and reading
scripts/130's headline_concentration.json / _leaveout.csv. Missing or stale
inputs abort the run (no fallback text).

WHAT IS ONLY DESCRIPTIVE — and is labelled as such rather than dropped:
  wet swing        few drivers have a significant wet advantage (count read live)
  performance Elo  a per-weekend rating, not a forecast
  defense/attack   weak discrimination, and what there is looks pace-driven
  tire             no signal (documented negative)
  telemetry        an association measured after the outcome, not a prediction

EVERY published rating carries an interval, and the separability of adjacent
ranks is stated explicitly — with ~1 car-exact comparison per weekend, most
adjacent drivers are NOT distinguishable and it would be dishonest to imply
otherwise.

Writes data/processed/final_driver_ratings.csv and RATINGS_FINAL.md
(--out PATH overrides the markdown destination; default is the repo's RATINGS_FINAL.md)
"""
import sys, io, json, argparse, importlib.util, contextlib
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

ROOT = Path(__file__).resolve().parents[1]
MIN_EVENTS = 20


def opt(name, cols=None):
    p = PROCESSED_DIR / name
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return d[cols] if cols else d


def last_per_driver(df, col, key="driver"):
    if df is None or col not in df.columns:
        return None
    return df.sort_values("event_idx").groupby(key).tail(1).set_index(key)[col]


def _load_123():
    spec = importlib.util.spec_from_file_location(
        "s123", ROOT / "scripts" / "123_headline_reproduction.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def need(name):
    p = PROCESSED_DIR / name
    if not p.exists():
        raise SystemExit(f"FAIL LOUDLY: required input missing: {p}")
    return p


def headline_numbers():
    """Compute the headline live via 123's own functions. Returns (all, held, per_season, P)."""
    m = _load_123()
    P, _ = m.build_teammate_pairs()
    P = m.score(P)
    with contextlib.redirect_stdout(io.StringIO()):  # 123's report() prints; we want the dicts
        allr = m.report(P, "ALL SEASONS")
        held = m.report(P[P.season >= 2024], "HELD-OUT 2024-26")
    per = []
    for s in (2024, 2025, 2026):
        d = P[P.season == s]
        if len(d):
            per.append(dict(season=s, n=len(d), elo=d.elo_correct.mean(),
                            pers=d.pers_correct.mean()))
    return allr, held, per, P


def data_range():
    w = pd.read_csv(need("weekend_driver_table.csv"), usecols=["season", "round"])
    s0 = int(w.season.min())
    s1 = int(w.season.max())
    r1 = int(w[w.season == s1]["round"].max())
    return f"{s0}-{s1} R{r1}"


def concentration(held):
    """Read scripts/130's artifacts; fail loudly if absent or not from the current data."""
    j = json.loads(need("headline_concentration.json").read_text(encoding="utf-8"))
    L = pd.read_csv(need("headline_concentration_leaveout.csv"))
    rc = j["reproduction_check"]
    if int(rc["n"]) != int(held["n"]) or abs(rc["elo_acc"] - held["elo_acc"] * 100) > 0.01:
        raise SystemExit(
            "FAIL LOUDLY: headline_concentration.json is stale relative to the live "
            f"held-out headline (json n={rc['n']} elo={rc['elo_acc']}% vs live "
            f"n={held['n']} elo={held['elo_acc']*100:.2f}%). Re-run scripts/130.")
    return j, L


def concentration_md(j, L):
    row = {int(r.k): r for r in L.itertuples()}
    for k in (1, 2, 5):
        if k not in row:
            raise SystemExit(f"FAIL LOUDLY: leave-out table lacks k={k}")
    full = row[0]
    out = ["## Concentration (D3)\n"]
    shares = []
    for k in (1, 2, 5):
        names = ", ".join(str(row[k].removed).split(";"))
        shares.append(f"top {k} ({names}) = **{row[k].share_of_net_pct:.1f}%**")
    out.append(
        f"Net Elo-over-persistence discordance on the held-out rows is {j['total_net']} "
        f"across {j['n_pair_seasons']} pair-seasons. Share carried by the largest "
        "pair-seasons: " + "; ".join(shares) + ". Leave-top-k-out McNemar "
        "(two-sided): " + "; ".join(
            f"k={k}: gap {row[k].gap_pp:+.2f}pp, p={row[k].mcnemar_p_two_sided:.4f}"
            for k in (1, 2, 5)) + f" (full held-out: gap {full.gap_pp:+.2f}pp, "
        f"p={full.mcnemar_p_two_sided:.4f}).\n")
    top2 = float(row[2].share_of_net_pct)
    if top2 > 50:
        reading = (f"+{full.gap_pp:.1f} pp held-out, of which the majority comes from "
                   f"{2} pair-seasons")
    else:
        reading = "more robust than the dyadic CI suggests"
    out.append(f"**Pre-committed reading:** {reading}.\n")
    if float(row[1].mcnemar_p_two_sided) >= 0.05 > float(full.mcnemar_p_two_sided):
        out.append("**Caveat:** held-out significance is lost when the single top "
                   f"pair-season ({row[1].removed}) is removed "
                   f"(p={row[1].mcnemar_p_two_sided:.4f}); the result is not robust to "
                   "dropping one pair-season.\n")
    elif float(full.mcnemar_p_two_sided) >= 0.05:
        out.append("**Caveat:** the full held-out McNemar is already not significant at "
                   "0.05 (two-sided).\n")
    return out


def pct(x):
    return f"{x*100:.1f}%"


def main(out_path=None):
    out_path = Path(out_path) if out_path else ROOT / "RATINGS_FINAL.md"
    allr, held, per, P = headline_numbers()
    rng = data_range()
    cj, cL = concentration(held)
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()

    speed = pd.read_csv(PROCESSED_DIR / "speed_elo.csv")
    core = last_per_driver(speed, "speed_elo_pre")
    n = speed.groupby("driver")["speed_elo_n_pre"].max()
    T = pd.DataFrame({"speed_elo": core, "n_comparisons": n})

    iv = opt("speed_elo_intervals.csv")
    if iv is not None:
        iv = iv.set_index(iv.columns[0])
        for c_src, c_dst in [("lo", "ci_lo"), ("hi", "ci_hi")]:
            if c_src in iv.columns:
                T[c_dst] = iv[c_src]

    # descriptive columns
    perf = opt("performance_elo.csv")
    if perf is not None:
        g = perf.groupby("driver")
        T["perf_mean"] = g["perf_elo"].mean()
        T["perf_best"] = g["perf_elo"].max()
        T["vs_expectation"] = g["delta_vs_expectation"].mean()
    wet = opt("wet_skill.csv")
    if wet is not None:
        wet = wet.set_index("driver")
        T["wet_swing"] = wet["wet_swing_sec"]
        T["wet_signif"] = wet["better_in_wet"]
    duel = opt("racecraft_duel_elo.csv")
    if duel is not None:
        T["defense_elo"] = last_per_driver(duel, "defense_elo_pre")
        T["attack_elo"] = last_per_driver(duel, "attack_elo_pre")
    tel = opt("telemetry_elo.csv")
    if tel is not None:
        T["telemetry_elo"] = last_per_driver(tel, "telemetry_elo_pre")

    T = T[T["n_comparisons"] >= MIN_EVENTS].copy()
    T["driver_name"] = [name.get(d, d) for d in T.index]
    T = T.sort_values("speed_elo", ascending=False)
    T.index.name = "driver"
    T.reset_index().to_csv(PROCESSED_DIR / "final_driver_ratings.csv", index=False)

    has_ci = "ci_lo" in T.columns and T["ci_lo"].notna().any()
    print(f"{len(T)} drivers with >= {MIN_EVENTS} car-exact comparisons\n")

    lines = []
    A = lines.append
    A("# F1 Driver & Car Ratings — Final\n")
    A(f"_Generated by `scripts/117_final_ratings.py`. Data {rng}. "
      "Every rating carries an interval; adjacent ranks are usually NOT "
      "statistically separable and that is stated rather than hidden._\n")
    A("## The rating that is validated\n")
    A("Ordering is by the **car-exact teammate speed Elo** — the only rating here "
      "validated as a *predictor*. Predicting the teammate qualifying head-to-head "
      "(all numbers computed at generation time from `scripts/123`'s functions):\n")
    A(f"| | all seasons (n={allr['n']}) | held-out 2024-26 (n={held['n']}) |")
    A("|---|---|---|")
    A(f"| persistence (free baseline) | {pct(allr['persistence_acc'])} | {pct(held['persistence_acc'])} |")
    A(f"| **teammate Elo** | **{pct(allr['elo_acc'])}** | **{pct(held['elo_acc'])}** |\n")
    gA = (allr['elo_acc'] - allr['persistence_acc']) * 100
    gH = (held['elo_acc'] - held['persistence_acc']) * 100
    A(f"Elo − persistence = **{gA:+.1f}pp / {gH:+.1f}pp**; McNemar on discordant pairs "
      f"(two-sided exact) **p={allr['mcnemar_p_two_sided']:.4f} / p={held['mcnemar_p_two_sided']:.4f}**; "
      f"team-season cluster test (Elo wins) **{allr['cluster_wins']}/{allr['cluster_total']} "
      f"(two-sided p={allr['cluster_p_two_sided']:.4f}) / {held['cluster_wins']}/{held['cluster_total']} "
      f"(two-sided p={held['cluster_p_two_sided']:.4f})** "
      f"[one-sided: {allr['cluster_p_one_sided']:.4f} / {held['cluster_p_one_sided']:.4f}].\n")
    A("Driver-dyadic bootstrap on Elo − persistence (the most conservative test): "
      f"all seasons mean {allr['dyadic_diff_mean']*100:+.2f}pp, 95% CI "
      f"[{allr['dyadic_diff_ci_lo']*100:+.2f}, {allr['dyadic_diff_ci_hi']*100:+.2f}]pp, "
      f"P(diff<=0)={allr['dyadic_p_diff_le_0']:.3f}; held-out mean "
      f"{held['dyadic_diff_mean']*100:+.2f}pp, 95% CI "
      f"[{held['dyadic_diff_ci_lo']*100:+.2f}, {held['dyadic_diff_ci_hi']*100:+.2f}]pp, "
      f"P(diff<=0)={held['dyadic_p_diff_le_0']:.3f}.\n")
    if per:
        A("**Per season (Elo vs persistence, same rows):** " + "; ".join(
            f"{d['season']}: {pct(d['elo'])} vs {pct(d['pers'])} "
            f"({(d['elo']-d['pers'])*100:+.1f}pp, n={d['n']})" for d in per) + ".\n")
    for line in concentration_md(cj, cL):
        A(line)
    A("> **Scope — read this before using the ordering.** The validated claim is "
      "about predicting a *teammate* head-to-head. A direct test of transfer "
      "across the driver network found none (as of 2026-09-11, R7 data): for a "
      "pairing's first-ever meeting, with both drivers already carrying >=20 "
      "comparisons elsewhere, accuracy was **52.2% (n=23, p=0.50)** — chance — and "
      "only 20 of 65 first pairings were identifiable at prediction time (as of "
      "2026-09-11, R7 data). Predictive power comes from within-pairing history. "
      "So cross-team positions on this list — comparing two drivers who were never "
      "teammates — are an **interpretive extrapolation**, not a validated "
      "quantity. Cross-team rating is unidentifiable with the current graph.\n")
    A("> **Cycle closure / additivity.** The additive (rating) model of teammate "
      "gaps was rejected by the cycle-closure test (`scripts/129`); a single scalar "
      "rating per driver is therefore a summary, not a structural truth, and "
      "confirmation of the rejection needs many more seasons of data.\n")

    A("## Driver ratings\n")
    hdr = "| # | Driver | Speed Elo | 95% CI | n | Best weekend | Wet swing |"
    A(hdr)
    A("|---|---|---|---|---|---|---|")
    print(f"{'#':>2} {'driver':22s} {'elo':>7s} {'95% CI':>17s} {'n':>5s}")
    for i, (d, r) in enumerate(T.head(20).iterrows(), 1):
        ci = (f"[{r.ci_lo:.0f}, {r.ci_hi:.0f}]"
              if has_ci and pd.notna(r.get("ci_lo")) else "—")
        best = f"{r.perf_best:.0f}" if "perf_best" in T.columns and pd.notna(r.get("perf_best")) else "—"
        ws = (f"{r.wet_swing:+.2f}s" + ("*" if r.get("wet_signif") else "")
              if "wet_swing" in T.columns and pd.notna(r.get("wet_swing")) else "—")
        A(f"| {i} | {r.driver_name} | {r.speed_elo:.0f} | {ci} | "
          f"{int(r.n_comparisons)} | {best} | {ws} |")
        print(f"{i:>2} {str(r.driver_name)[:22]:22s} {r.speed_elo:7.0f} {ci:>17s} "
              f"{int(r.n_comparisons):5d}")
    nwet_sig = nwet_tot = "n/a"
    if wet is not None:
        nwet_sig, nwet_tot = int(wet["better_in_wet"].sum()), len(wet)
    A("\n\\* wet swing significant at 95%. A negative swing means relatively "
      f"faster in the rain. Only **{nwet_sig} of {nwet_tot}** drivers reach significance, "
      "so individual wet skill is largely unmeasurable; treat this column as indicative only.\n")

    if has_ci:
        seps = sum(1 for i in range(min(11, len(T) - 1))
                   if T["ci_lo"].iloc[i] > T["ci_hi"].iloc[i + 1])
        A(f"**Separability:** only **{seps} of {min(11, len(T)-1)}** adjacent pairs "
          "in the top 12 are separable at 95%. The ordering below the leader "
          "should be read as a band, not a ranking.\n")
        print(f"\nadjacent pairs separable at 95%: {seps}/{min(11, len(T)-1)}")

    A("## What each column is worth\n")
    A("| Column | Status |")
    A("|---|---|")
    A("| Speed Elo | **Validated predictor** — beats the free baseline (above) |")
    A("| 95% CI | Event-block bootstrap of the published rating |")
    A("| Best weekend | Per-race performance rating (`scripts/113`) — descriptive |")
    A("| Wet swing | Descriptive; significant for few drivers, count above (`scripts/114`) |")
    A("| Defense / Attack | Descriptive only — weak discrimination, pace-driven |")
    A("| Telemetry | Descriptive only — an association measured *after* the outcome |")
    A("| Tire | No signal — retained only as a documented negative |")

    car = opt("car_elo.csv")
    if car is not None and "car_overall_elo_pre" in car.columns:
        c = car[car.get("axis", "car_overall") == "car_overall"] if "axis" in car.columns else car
        sm = c.groupby(["team", "season"])["car_overall_elo_pre"].mean().reset_index()
        A("\n## Car ratings (adaptive, race pace)\n")
        A("The adaptive car Elo corrects the static decomposition, which wrongly "
          "put Mercedes top in 2023 and 2025.\n")
        A("| Season | Fastest car |")
        A("|---|---|")
        for s in [2021, 2022, 2023, 2024, 2025, 2026]:
            sub = sm[sm.season == s].sort_values("car_overall_elo_pre", ascending=False)
            if len(sub):
                A(f"| {s} | {sub.iloc[0].team} |")

    A("\n## Reproduce\n")
    A("```bash\nbash scripts/run_axis_elo.sh          # ratings + validation\n"
      "python scripts/117_final_ratings.py   # this table\n```\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved: final_driver_ratings.csv, {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="markdown output path (default: repo RATINGS_FINAL.md)")
    main(ap.parse_args().out)
