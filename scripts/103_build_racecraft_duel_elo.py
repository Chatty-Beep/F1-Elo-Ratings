"""
Script 103 — Coupled DEFENSE vs ATTACK Elo from per-lap duels.

Supersedes the first-cut defense (96) and attack (95) axes, which ranked
drivers by RAW defending/overtaking volume and therefore suffered opportunity
bias: a slow-car driver under constant pressure accumulates a big
defense_quality simply by being attacked a lot.

This uses the per-lap duel table (script 91) — every lap where the car behind
was genuinely faster — and models each duel as a true head-to-head contest
between two DIFFERENT skills:

    P(defender holds) = σ( defense_elo[defender] − attack_elo[chaser] )

    held  ⇒ defender's DEFENSE rating rises, chaser's ATTACK rating falls
    passed ⇒ chaser's ATTACK rating rises, defender's DEFENSE rating falls

This is the fix for opportunity bias: being attacked often no longer inflates
your rating — only holding on *more than expected against that specific rival*
does. And an overtake is now rated by WHO you passed (passing a strong defender
is worth more than passing a weak one) and by HOW MUCH faster you were
(margin), so "rates overtakes" is properly earned rather than counted.

Margin: the pace deficit (how much faster the chaser was that lap). Holding a
car 1.5s/lap quicker moves the needle far more than holding one 0.05s quicker.
Car weighting: duels where the chaser's CAR is structurally faster (car_perf
gap) count for more on the defensive side — the Alonso-holds-a-Mercedes case.

Saves data/processed/{defense,attack}_duel_elo.csv.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR
from src.ratings.elo import add_event_index, expected_score, apply_offseason_mean_reversion
from src.ratings.axis_elo import margin_multiplier

K = 12.0
TAU = 0.35          # seconds of lap-time deficit
INITIAL = 1500.0
REVERSION = 0.90
CAR_W = 0.6         # extra weight per unit of structural car advantage held off


def load_duels() -> pd.DataFrame:
    frames = []
    for season in range(2018, 2027):
        p = RAW_DIR / "results" / f"racecraft_laps_{season}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    d = pd.concat(frames, ignore_index=True)
    return add_event_index(d)


def main():
    d = load_duels()
    print(f"Loaded {len(d)} duel-laps over {d['event_idx'].nunique()} races")

    # Car strength per driver-event, LEAKAGE-FREE.
    #
    # Previously read car_perf_ratings.csv, which script 75 fits on ALL seasons
    # including the holdout — a leak inside a walk-forward rating (flagged by
    # the 2026-06-26 audit). We instead build each team's strength from its own
    # PRIOR events: expanding mean of the team's race-pace gap, shifted one
    # event. Sign convention kept as before (higher = faster car).
    w = pd.read_csv(PROCESSED_DIR / "weekend_driver_table.csv")
    w["rp_sec"] = pd.to_timedelta(w["race_pace"], errors="coerce").dt.total_seconds()
    w = add_event_index(w).sort_values("event_idx")
    w["best_rp"] = w.groupby("event_idx")["rp_sec"].transform("min")
    w["rp_gap"] = (w["rp_sec"] - w["best_rp"]) / w["best_rp"]
    te = w.dropna(subset=["rp_gap"]).groupby(["team", "event_idx"], as_index=False)["rp_gap"].mean()
    te = te.sort_values("event_idx")
    te["car_prior"] = (te.groupby("team")["rp_gap"]
                         .transform(lambda s: s.shift(1).expanding().mean()))
    w = w.merge(te[["team", "event_idx", "car_prior"]], on=["team", "event_idx"], how="left")
    # negate so higher = faster car, matching the previous convention
    carmap = (-w.set_index(["season", "round", "driver"])["car_prior"]).to_dict()

    def car_of(season, rnd, drv):
        v = carmap.get((season, rnd, drv), np.nan)
        return 0.0 if pd.isna(v) else float(v)

    # aggregate duels to (event, defender, chaser): how many held vs conceded
    g = (d.groupby(["event_idx", "season", "round", "event_name", "defender", "chaser"])
           .agg(n_held=("held", "sum"), n_tot=("held", "size"),
                mean_deficit=("deficit_sec", "mean"))
           .reset_index())
    g["n_passed"] = g["n_tot"] - g["n_held"]
    print(f"Aggregated to {len(g)} defender-chaser duels")

    # --- car-strength OFFSET, fit from the data (not guessed) ---
    # A driver in a faster car holds position more easily, so raw duel outcomes
    # are car-contaminated. We put the car INSIDE the expectation rather than
    # weighting after the fact: fit P(held) ~ sigma(a + b*car_gap) over all
    # duels, then carry b*car_gap as an offset in the Elo expectation. Holding
    # when your car is slower then beats expectation (and gains rating);
    # holding with a car advantage is already expected and gains little.
    from sklearn.linear_model import LogisticRegression
    g["car_gap"] = [car_of(r.season, getattr(r, "round"), r.defender)
                    - car_of(r.season, getattr(r, "round"), r.chaser)
                    for r in g.itertuples()]
    _lr = LogisticRegression(max_iter=1000).fit(
        g[["car_gap"]].values, (g["n_held"] / g["n_tot"] >= 0.5).astype(int).values)
    BETA_PTS = float(_lr.coef_[0][0]) * 400.0 / np.log(10)   # logit -> Elo points
    print(f"Fitted car-gap effect: {_lr.coef_[0][0]:.1f} logit per unit "
          f"({BETA_PTS:.0f} Elo pts) — used as expectation offset")

    defense: dict[str, float] = {}
    attack: dict[str, float] = {}
    n_def: dict[str, int] = {}
    n_atk: dict[str, int] = {}
    snaps = []
    current_season = None

    for event_idx, ev in g.groupby("event_idx", sort=True):
        season = int(ev.iloc[0]["season"])
        if current_season is None:
            current_season = season
        elif season != current_season:
            defense = apply_offseason_mean_reversion(defense, INITIAL, REVERSION)
            attack = apply_offseason_mean_reversion(attack, INITIAL, REVERSION)
            current_season = season

        meta = ev.iloc[0]
        drivers = pd.unique(pd.concat([ev["defender"], ev["chaser"]]))
        pre_d = {x: float(defense.get(x, INITIAL)) for x in drivers}
        pre_a = {x: float(attack.get(x, INITIAL)) for x in drivers}
        for x in drivers:
            snaps.append({"season": meta["season"], "round": meta["round"],
                          "event_name": meta["event_name"], "event_idx": event_idx,
                          "driver": x, "defense_elo_pre": pre_d[x],
                          "attack_elo_pre": pre_a[x],
                          "defense_n_pre": int(n_def.get(x, 0)),
                          "attack_n_pre": int(n_atk.get(x, 0))})

        dd: dict[str, float] = {}
        da: dict[str, float] = {}
        for r in ev.itertuples():
            dfd, chs = r.defender, r.chaser
            # car strength enters the EXPECTATION: holding with a faster car is
            # expected (small gain); holding with a slower car beats expectation
            # (large gain) — this is the Alonso-holds-a-Mercedes case.
            p_hold = expected_score(pre_d[dfd] + BETA_PTS * r.car_gap, pre_a[chs])
            s_hold = r.n_held / r.n_tot            # observed hold rate
            m = margin_multiplier(float(r.mean_deficit), TAU)
            step = K * m * np.sqrt(r.n_tot)
            dd[dfd] = dd.get(dfd, 0.0) + step * (s_hold - p_hold)
            da[chs] = da.get(chs, 0.0) + step * ((1 - s_hold) - (1 - p_hold))
            n_def[dfd] = n_def.get(dfd, 0) + int(r.n_tot)
            n_atk[chs] = n_atk.get(chs, 0) + int(r.n_tot)

        for x, v in dd.items():
            defense[x] = pre_d[x] + v
        for x, v in da.items():
            attack[x] = pre_a[x] + v

    snap = pd.DataFrame(snaps)
    snap.to_csv(PROCESSED_DIR / "racecraft_duel_elo.csv", index=False)

    name = w.drop_duplicates("driver").set_index("driver")["driver_name"].to_dict()
    fin_d = pd.Series(defense).sort_values(ascending=False)
    fin_a = pd.Series(attack).sort_values(ascending=False)
    nd, na = pd.Series(n_def), pd.Series(n_atk)

    print("\n" + "=" * 66)
    print("DEFENSE Elo (holding faster cars, vs that rival's attack rating)")
    print("=" * 66)
    for drv, v in fin_d[nd.reindex(fin_d.index).fillna(0) >= 150].head(12).items():
        print(f"  {drv:4s} {str(name.get(drv,''))[:22]:22s} {v:7.1f}  (duels {int(nd.get(drv,0))})")

    print("\n" + "=" * 66)
    print("ATTACK Elo (getting past defenders, vs that rival's defense rating)")
    print("=" * 66)
    for drv, v in fin_a[na.reindex(fin_a.index).fillna(0) >= 150].head(12).items():
        print(f"  {drv:4s} {str(name.get(drv,''))[:22]:22s} {v:7.1f}  (duels {int(na.get(drv,0))})")

    # flagship re-check on the properly-normalised metric
    print("\n" + "=" * 66)
    print("FLAGSHIP — 2021 Hungary (Alonso holds Hamilton for Ocon)")
    print("=" * 66)
    hu = d[(d.season == 2021) & (d.event_name.str.contains("Hungar", case=False))]
    alo = hu[hu.defender == "ALO"]
    print(f"  ALO defended {len(alo)} duel-laps, held {int(alo.held.sum())}, "
          f"vs HAM specifically: {int((alo.chaser=='HAM').sum())} laps "
          f"({int(alo[(alo.chaser=='HAM')].held.sum())} held)")
    ei = hu["event_idx"].iloc[0] if len(hu) else None
    if ei is not None:
        for drv in ["ALO", "OCO"]:
            s = snap[(snap.driver == drv) & (snap.season == 2021)].sort_values("event_idx")
            pre = s[s.event_idx == ei]["defense_elo_pre"]
            post = s[s.event_idx > ei]["defense_elo_pre"]
            if len(pre) and len(post):
                print(f"  {drv}: DEFENSE-Elo {pre.iloc[0]:.1f} -> {post.iloc[0]:.1f} "
                      f"({post.iloc[0]-pre.iloc[0]:+.1f})")
    print(f"\nSaved: racecraft_duel_elo.csv ({len(snap)} driver-events)")


if __name__ == "__main__":
    main()
