"""
Adaptive multi-dimensional Elo engine.

A generalization of the project's existing online-Elo loop (src/ratings/elo.py,
margin_elo.py, field_elo.py) to arbitrary rating *pools* (one per skill axis or
car axis). It is deliberately data-agnostic: each per-axis builder script
constructs a table of pairwise COMPARISONS for its axis, and this engine turns
them into leakage-safe, event-by-event ratings.

A comparison's outcome `s_a` is a per-event SKILL metric (defensive hold rate,
car-adjusted pace residual, overtakes-vs-expectation, …), never a finishing
position — that is what lets the system reward demonstrated skill over results.

Leakage rule (identical to the rest of the project): every entity's rating is
snapshotted BEFORE the event; updates are applied AFTER. Offseason mean
reversion happens at the first event of each new season.

UNCERTAINTY (added 2026-07-30). A point Elo implies a precision it does not
have: with ~1 car-exact comparison per weekend and K=24, adjacent drivers in a
published ordering are routinely indistinguishable. Two complementary measures
are provided:

  1. `rd_pre` — a Glicko-style rating deviation carried alongside `elo_pre`,
     snapshotted pre-event like the rating itself. It SHRINKS with accumulated
     comparisons (Fisher information of the Bradley-Terry likelihood) and GROWS
     with elapsed time, with an extra kick across the off-season. This is the
     per-event, online uncertainty: it is large for rookies and after long
     absences, and it is what downstream per-event consumers need.
     Crucially the information is accumulated per EVENT, not per comparison:
     all of a driver's comparisons in one weekend come from ONE performance
     (one lap time, one stint), so counting each pairwise row as independent
     evidence is precisely the clustering error the 2026-06 audit flagged.
  2. `bootstrap_axis_elo()` — a season-stratified event-block (cluster)
     bootstrap that re-runs the whole rating loop on resampled weekends and
     returns a percentile CI on each entity's FINAL published rating. This is
     the sampling distribution of the estimator actually published, and it is
     the right object for "are these two drivers separable?".
Both are reported: (1) is cheap and time-varying, (2) is the honest interval
for a published ranking. They are cross-checked against each other in
scripts/94.
"""
import math

import numpy as np
import pandas as pd

from src.ratings.elo import expected_score, apply_offseason_mean_reversion


def margin_multiplier(delta: float, tau: float, cap: float = 2.0) -> float:
    """log1p margin scaling (matches src/ratings/margin_elo.py).

    A bigger performance gap moves Elo more. delta is the absolute gap in the
    axis's natural units; tau is the unit scale. Returns 1.0 for non-positive
    or non-finite deltas (a plain win)."""
    if not np.isfinite(delta) or delta <= 0:
        return 1.0
    return float(min(np.log1p(delta / tau), cap))


def _g_damp(rd: float, q: float) -> float:
    """Glicko's opponent-uncertainty damping g(RD): a comparison against an
    entity whose own rating is uncertain carries less information."""
    return 1.0 / math.sqrt(1.0 + 3.0 * (q * rd) ** 2 / math.pi ** 2)


def compute_axis_elo(
    comparisons: pd.DataFrame,
    *,
    initial: float = 1500.0,
    scale: float = 400.0,
    offseason_reversion: float = 0.90,
    rd_initial: float = 350.0,
    rd_min: float = 20.0,
    rd_max: float = 350.0,
    rd_drift_event: float = 8.0,
    rd_drift_offseason: float = 40.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run one rating pool over a chronological set of pairwise comparisons.

    `comparisons` columns (required):
      event_idx, season, round, event_name, entity_a, entity_b,
      s_a        outcome in [0,1] (1 = a fully out-performed b on this axis)
      k          per-comparison learning rate (e.g. 24 teammate, 4 field)
      margin     multiplier on the update (default 1.0)
      weight     extra scalar, e.g. car_adj * wet (default 1.0)
    Rows with NaN s_a are snapshotted but never update the ratings.

    Uncertainty parameters (Glicko-style rating deviation, in Elo points):
      rd_initial        RD of an entity with no comparisons yet
      rd_min/rd_max     clamps
      rd_drift_event    process noise sqrt-added per ELAPSED event (true skill
                        drifts; without it RD -> 0 and the model would claim
                        certainty it cannot have)
      rd_drift_offseason  extra process noise at each season boundary, applied
                        together with the mean reversion (new car, new rules —
                        the 2022 and 2026 regulation resets are exactly this)

    Returns (snapshots, comparisons_out):
      snapshots     one row per (entity, event_idx): elo_pre, n_pre, rd_pre
      comparisons_out  input rows + prob_a, delta_pre, rd_a_pre, rd_b_pre
                       (all pre-event)
    """
    req = {"event_idx", "season", "round", "event_name",
           "entity_a", "entity_b", "s_a", "k"}
    missing = req - set(comparisons.columns)
    if missing:
        raise ValueError(f"comparisons missing columns: {missing}")
    df = comparisons.copy()
    if "margin" not in df:
        df["margin"] = 1.0
    if "weight" not in df:
        df["weight"] = 1.0
    df = df.sort_values(["event_idx", "entity_a", "entity_b"]).reset_index(drop=True)

    ratings: dict[str, float] = {}
    n_seen: dict[str, int] = {}
    rd: dict[str, float] = {}          # Glicko-style rating deviation
    last_pos: dict[str, int] = {}      # ordinal of the entity's last appearance
    current_season = None
    q = math.log(10.0) / scale

    snap_rows = []
    comp_prob = np.full(len(df), np.nan)
    comp_delta = np.full(len(df), np.nan)
    comp_rd_a = np.full(len(df), np.nan)
    comp_rd_b = np.full(len(df), np.nan)

    for ordinal, (event_idx, g) in enumerate(df.groupby("event_idx", sort=True)):
        season = int(g.iloc[0]["season"])
        if current_season is None:
            current_season = season
        elif season != current_season:
            ratings = apply_offseason_mean_reversion(
                ratings, initial_rating=initial, reversion=offseason_reversion)
            # a new season is a discontinuity (new car, sometimes new rules):
            # every rating becomes less certain, whether or not the entity raced
            for e in rd:
                rd[e] = min(math.hypot(rd[e], rd_drift_offseason), rd_max)
            current_season = season

        meta = g.iloc[0]
        entities = pd.unique(pd.concat([g["entity_a"], g["entity_b"]]))
        # pre-event ratings frozen for the whole event (leakage-safe + order-free)
        pre = {e: float(ratings.get(e, initial)) for e in entities}

        # RD drifts up with ELAPSED events since the entity was last seen, so a
        # driver returning after a year is correctly treated as uncertain.
        pre_rd: dict[str, float] = {}
        for e in entities:
            r = rd.get(e)
            if r is None:
                pre_rd[e] = min(rd_initial, rd_max)
            else:
                elapsed = max(1, ordinal - last_pos.get(e, ordinal - 1))
                r = math.sqrt(r * r + elapsed * rd_drift_event ** 2)
                pre_rd[e] = min(r, rd_max)
            rd[e] = pre_rd[e]

        for e in entities:
            snap_rows.append({
                "season": meta["season"], "round": meta["round"],
                "event_name": meta["event_name"], "event_idx": event_idx,
                "entity": e,
                "elo_pre": pre[e],
                "n_pre": int(n_seen.get(e, 0)),
                "rd_pre": pre_rd[e],
            })

        # all comparison probs use frozen pre-event ratings; updates batched
        deltas: dict[str, float] = {}
        info_sum: dict[str, float] = {}   # Fisher information from this event
        info_cnt: dict[str, int] = {}
        for pos, (_, row) in enumerate(g.iterrows()):
            a, b = row["entity_a"], row["entity_b"]
            p_a = expected_score(pre[a], pre[b], scale=scale)
            comp_prob[g.index[pos]] = p_a
            comp_delta[g.index[pos]] = pre[a] - pre[b]
            comp_rd_a[g.index[pos]] = pre_rd[a]
            comp_rd_b[g.index[pos]] = pre_rd[b]
            if pd.isna(row["s_a"]):
                continue
            s_a = float(row["s_a"])
            step = float(row["k"]) * float(row["margin"]) * float(row["weight"])
            deltas[a] = deltas.get(a, 0.0) + step * (s_a - p_a)
            deltas[b] = deltas.get(b, 0.0) + step * ((1.0 - s_a) - (1.0 - p_a))
            n_seen[a] = int(n_seen.get(a, 0)) + 1
            n_seen[b] = int(n_seen.get(b, 0)) + 1

            # Fisher information of this comparison for the Bradley-Terry
            # likelihood, damped by the OPPONENT's own uncertainty (Glicko g()).
            # Beating a driver whose rating is itself a guess teaches you little.
            ga, gb = _g_damp(pre_rd[a], q), _g_damp(pre_rd[b], q)
            pa_d = 1.0 / (1.0 + 10.0 ** (-gb * (pre[a] - pre[b]) / scale))
            pb_d = 1.0 / (1.0 + 10.0 ** (-ga * (pre[b] - pre[a]) / scale))
            info_sum[a] = info_sum.get(a, 0.0) + (q * gb) ** 2 * pa_d * (1.0 - pa_d)
            info_sum[b] = info_sum.get(b, 0.0) + (q * ga) ** 2 * pb_d * (1.0 - pb_d)
            info_cnt[a] = info_cnt.get(a, 0) + 1
            info_cnt[b] = info_cnt.get(b, 0) + 1

        for e, d in deltas.items():
            ratings[e] = pre[e] + d

        # CLUSTER CORRECTION: an entity's whole weekend is ONE performance, so
        # its many pairwise rows are one observation's worth of evidence, not
        # `info_cnt` observations. We therefore add the MEAN per-comparison
        # information, never the sum. Without this a full round-robin field
        # channel (190 rows/event) would drive RD to the floor in a season and
        # reproduce the independence error the audit flagged.
        for e, tot in info_sum.items():
            info = tot / max(1, info_cnt[e])
            new_rd = 1.0 / math.sqrt(1.0 / (rd[e] ** 2) + info)
            rd[e] = min(max(new_rd, rd_min), rd_max)
        for e in entities:
            last_pos[e] = ordinal

    df["prob_a"] = comp_prob
    df["delta_pre"] = comp_delta
    df["rd_a_pre"] = comp_rd_a
    df["rd_b_pre"] = comp_rd_b
    snaps = pd.DataFrame(snap_rows)
    return snaps, df


def final_ratings(snaps: pd.DataFrame, entity_col: str = "entity",
                  elo_col: str = "elo_pre") -> pd.Series:
    """The published rating: each entity's LAST pre-event snapshot.

    Matches what scripts 94-104 print/save, so uncertainty computed on this
    quantity is uncertainty about the number that actually gets published."""
    last = snaps.sort_values("event_idx").groupby(entity_col).tail(1)
    return last.set_index(entity_col)[elo_col]


def bootstrap_axis_elo(
    comparisons: pd.DataFrame,
    *,
    n_boot: int = 300,
    seed: int = 0,
    alpha: float = 0.05,
    stratify_by_season: bool = True,
    return_draws: bool = False,
    **elo_kwargs,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Season-stratified EVENT-BLOCK bootstrap of the final axis ratings.

    The resampling unit is a whole EVENT (all of its comparison rows move
    together), which is the correct cluster: within one weekend a driver's rows
    all derive from one performance and are strongly dependent. Resampling
    individual comparison rows would assume the independence the 2026-06 audit
    showed we do not have, and would produce intervals that are far too tight.

    Events are resampled WITH replacement within each season (so season sizes,
    the number of off-season boundaries and the regulation-era structure are all
    preserved) and then replayed in chronological order, with `event_idx`
    renumbered so duplicated weekends become consecutive events.

    Returns one row per entity: elo (full-sample point estimate), boot_mean,
    boot_sd, lo/hi (percentile CI at `alpha`), n_rep (valid replicates).
    With `return_draws=True` also returns the raw replicate x entity matrix,
    which `separability()` needs for the (more powerful) paired test.
    """
    base_snaps, _ = compute_axis_elo(comparisons, **elo_kwargs)
    point = final_ratings(base_snaps)

    cmp_r = comparisons.reset_index(drop=True)
    ev = (cmp_r[["event_idx", "season"]].drop_duplicates()
          .sort_values("event_idx").reset_index(drop=True))
    # row positions per event, so a replicate is one .take() instead of a concat
    blocks = {int(e): np.asarray(g.index, dtype=np.int64)
              for e, g in cmp_r.groupby("event_idx", sort=True)}
    if stratify_by_season:
        strata = [np.asarray(g["event_idx"], dtype=int)
                  for _, g in ev.groupby("season", sort=True)]
    else:
        strata = [np.asarray(ev["event_idx"], dtype=int)]

    rng = np.random.default_rng(seed)
    draw_rows: list[dict[str, float]] = []
    for _ in range(n_boot):
        picked = np.concatenate([rng.choice(s, size=len(s), replace=True)
                                 for s in strata])
        picked.sort(kind="stable")     # keep chronology; duplicates adjacent
        pos = [blocks[int(e)] for e in picked]
        sizes = np.fromiter((len(p) for p in pos), dtype=np.int64, count=len(pos))
        rep = cmp_r.take(np.concatenate(pos)).reset_index(drop=True)
        rep["event_idx"] = np.repeat(np.arange(1, len(picked) + 1), sizes)
        snaps_b, _ = compute_axis_elo(rep, **elo_kwargs)
        fin = final_ratings(snaps_b)
        draw_rows.append({e: float(v) for e, v in fin.items() if e in point.index})

    draws = pd.DataFrame(draw_rows, columns=list(point.index)).astype(float)
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    summary = pd.DataFrame({
        "elo": point,
        "boot_mean": draws.mean(),
        "boot_sd": draws.std(ddof=1),
        "lo": draws.quantile(lo_q / 100.0),
        "hi": draws.quantile(hi_q / 100.0),
        "n_rep": draws.notna().sum().astype(int),
    })
    summary.index.name = "entity"
    return (summary, draws) if return_draws else summary


def separability(boot: pd.DataFrame, entities: list[str],
                 draws: pd.DataFrame | None = None,
                 alpha: float = 0.05) -> pd.DataFrame:
    """Adjacent-pair separability for a published ordering.

    Two tests, both reported:
      `separable`         PAIRED bootstrap on the DIFFERENCE x - y: separable
                          iff the percentile CI of the difference excludes 0.
                          This is the correct test -- the two ratings are
                          estimated from the same resampled weekends and are
                          therefore correlated, and pairing removes that shared
                          variance. Requires `draws`.
      `separable_ci_gap`  the marginal CIs do not overlap. STRICTLY MORE
                          CONSERVATIVE than the paired test (non-overlap
                          implies a significant difference, but overlap does
                          not imply non-significance), so it is reported as the
                          lower bound and used as the fallback when `draws` is
                          not supplied.
    """
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    rows = []
    for x, y in zip(entities[:-1], entities[1:]):
        bx, by = boot.loc[x], boot.loc[y]
        rec = {"higher": x, "lower": y,
               "gap": float(bx["elo"] - by["elo"]),
               "separable_ci_gap": bool(bx["lo"] > by["hi"])}
        if draws is not None and x in draws and y in draws:
            d = (draws[x] - draws[y]).dropna()
            d_lo, d_hi = float(d.quantile(lo_q)), float(d.quantile(hi_q))
            rec["diff_lo"], rec["diff_hi"] = d_lo, d_hi
            # two-sided bootstrap p-value for H0: no difference
            rec["p"] = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
            rec["separable"] = bool(d_lo > 0 or d_hi < 0)
        else:
            rec["diff_lo"] = rec["diff_hi"] = rec["p"] = np.nan
            rec["separable"] = rec["separable_ci_gap"]
        rows.append(rec)
    return pd.DataFrame(rows)


def teammate_comparisons(pairs: pd.DataFrame, *, s_col: str, margin_col: str | None,
                         tau: float, k: float) -> pd.DataFrame:
    """Build car-exact teammate comparisons (one per team per event).

    `pairs` columns: event_idx, season, round, event_name, driver_a, driver_b,
    plus s_col (driver_a's win/skill outcome in [0,1]) and optionally margin_col
    (absolute gap in the axis's units)."""
    out = pairs.rename(columns={"driver_a": "entity_a", "driver_b": "entity_b"}).copy()
    out["s_a"] = out[s_col].astype(float)
    if margin_col is not None:
        out["margin"] = out[margin_col].abs().apply(lambda d: margin_multiplier(d, tau))
    else:
        out["margin"] = 1.0
    out["k"] = k
    out["weight"] = 1.0
    keep = ["event_idx", "season", "round", "event_name",
            "entity_a", "entity_b", "s_a", "margin", "k", "weight"]
    return out[keep]


def field_comparisons(event_table: pd.DataFrame, *, metric_col: str, lower_is_better: bool,
                      tau: float, k: float, weight_col: str | None = None) -> pd.DataFrame:
    """All within-event cross-entity pairs ranked by a (car-adjusted) metric.

    `event_table` columns: event_idx, season, round, event_name, entity, metric_col,
    optional weight_col (per-entity scalar, averaged across the pair). The 'winner'
    is whoever has the better metric — NOT the better finishing position."""
    rows = []
    sgn = 1.0 if lower_is_better else -1.0
    for event_idx, g in event_table.dropna(subset=[metric_col]).groupby("event_idx", sort=True):
        recs = g.to_dict("records")
        n = len(recs)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = recs[i], recs[j]
                ma, mb = a[metric_col], b[metric_col]
                s_a = 0.5 if ma == mb else (1.0 if sgn * ma < sgn * mb else 0.0)
                w = 1.0
                if weight_col is not None:
                    w = 0.5 * (float(a.get(weight_col, 1.0)) + float(b.get(weight_col, 1.0)))
                rows.append({
                    "event_idx": event_idx, "season": a["season"], "round": a["round"],
                    "event_name": a["event_name"],
                    "entity_a": a["entity"], "entity_b": b["entity"],
                    "s_a": s_a, "margin": margin_multiplier(abs(ma - mb), tau),
                    "k": k, "weight": w,
                })
    return pd.DataFrame(rows)
