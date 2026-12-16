"""
Script 58 — Streamlit dashboard for F1 Quant Signal.

A single-file dashboard that surfaces the prediction artefacts produced
by the rest of the pipeline. Designed to run locally without external
services:

    pip install streamlit
    streamlit run scripts/58_streamlit_app.py

Tabs:
  1. Next race prediction — grid table with conformal intervals + odds
  2. Historical accuracy — per-season grid hit rate, Spearman ρ
  3. Calibration — reliability curves for race / quali pairwise
  4. Betting backtest — equity curve + per-season ROI from Kelly sim
  5. Methodology — links to RESULTS.md and PLAN_*.md
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import numpy as np
import pandas as pd

try:
    import streamlit as st
    import altair as alt
except ImportError:
    print("Streamlit/altair not installed. Install with: pip install streamlit altair")
    sys.exit(1)

from src.config import PROCESSED_DIR

st.set_page_config(
    page_title="F1 Quant Signal",
    page_icon="🏎",
    layout="wide",
)


# ─── Data loaders ────────────────────────────────────────────────────────────

@st.cache_data
def load_next_race():
    p = PROCESSED_DIR / "next_race_predictions.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_grid_metrics():
    p = PROCESSED_DIR / "grid_event_metrics.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_grid_summary():
    p = PROCESSED_DIR / "grid_summary.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_oos_summary():
    p = PROCESSED_DIR / "oos_2025_summary.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_oos_per_season():
    p = PROCESSED_DIR / "oos_per_season_summary.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_kelly_summary():
    p = PROCESSED_DIR / "kelly_summary.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_kelly_equity():
    p = PROCESSED_DIR / "kelly_equity_curve.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_kelly_ci():
    p = PROCESSED_DIR / "kelly_bootstrap_ci.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_bootstrap():
    p = PROCESSED_DIR / "bootstrap_ci.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_calibration():
    p = PROCESSED_DIR / "calibration_metrics.csv"
    return pd.read_csv(p) if p.exists() else None


# ─── Header ──────────────────────────────────────────────────────────────────

st.title("🏎  F1 Quant Signal")
st.caption(
    "Walk-forward validated probabilistic forecasting for Formula 1 — "
    "pairwise teammate H2H + full grid finishing-order, with calibrated "
    "uncertainty and a backtested betting edge."
)

tabs = st.tabs([
    "Next race",
    "Historical accuracy",
    "Calibration",
    "Betting backtest",
    "Methodology",
])


# ─── Tab 1: Next race ───────────────────────────────────────────────────────

with tabs[0]:
    nxt = load_next_race()
    if nxt is None or nxt.empty:
        st.warning("No `next_race_predictions.csv`. Run "
                   "`python scripts/55_predict_next_race.py` first.")
    else:
        season = int(nxt["season"].iloc[0])
        rnd = int(nxt["round"].iloc[0])
        ev = nxt["event_name"].iloc[0]
        st.header(f"{ev} — {season} R{rnd}")
        st.caption(
            "Predicted grid, win probabilities, and 80% conformal "
            "prediction intervals on finish position."
        )

        cols = st.columns(3)
        cols[0].metric("Predicted winner",
                       f"{nxt.iloc[0]['driver']}",
                       f"{nxt.iloc[0]['win_prob']:.1%}")
        cols[1].metric("Field size", f"{len(nxt)}")
        if "lo_80" in nxt.columns:
            cols[2].metric("Avg 80% interval width",
                           f"{(nxt['hi_80'] - nxt['lo_80'] + 1).mean():.1f} pos")

        show = nxt.copy()
        if "lo_80" in show.columns:
            show["80% interval"] = show.apply(
                lambda r: f"[{int(r['lo_80'])}–{int(r['hi_80'])}]", axis=1)
        cols_show = ["pred_rank", "driver", "team", "win_prob", "fair_odds",
                     "podium_prob"]
        if "80% interval" in show.columns:
            cols_show.insert(1, "80% interval")
        st.dataframe(
            show[cols_show].set_index("pred_rank"),
            use_container_width=True,
            column_config={
                "win_prob": st.column_config.ProgressColumn(
                    "Win prob", format="%.3f", min_value=0, max_value=0.4),
                "podium_prob": st.column_config.ProgressColumn(
                    "Podium prob", format="%.3f", min_value=0, max_value=1),
                "fair_odds": st.column_config.NumberColumn(
                    "Fair decimal odds", format="%.2f"),
            },
        )


# ─── Tab 2: Historical accuracy ─────────────────────────────────────────────

with tabs[1]:
    metrics = load_grid_metrics()
    summary = load_grid_summary()
    if metrics is None:
        st.warning("Run `bash scripts/run_full_pipeline.sh` first.")
    else:
        st.header("Full-grid finishing-position model")
        if summary is not None and not summary.empty:
            s = summary.iloc[0]
            cols = st.columns(4)
            cols[0].metric("Winner hit rate", f"{s['winner_hit_rate']:.1%}",
                           "vs 5% random")
            cols[1].metric("Podium overlap", f"{s['mean_podium_overlap']:.2f}/3",
                           "vs 0.45 random")
            cols[2].metric("Spearman ρ", f"{s['mean_spearman_rho']:.3f}")
            cols[3].metric("Mean abs rank err",
                           f"{s['mean_abs_rank_err']:.2f} pos")

        season_agg = metrics.groupby("season").agg(
            n_events=("round", "count"),
            winner_hit=("winner_hit", "mean"),
            podium=("podium_overlap", "mean"),
            rho=("spearman_rho", "mean"),
            mae=("mean_abs_rank_err", "mean"),
        ).reset_index()
        st.subheader("Per-season breakdown")
        st.dataframe(
            season_agg,
            use_container_width=True,
            column_config={
                "winner_hit": st.column_config.ProgressColumn(
                    "Winner hit", format="%.1%%", min_value=0, max_value=1),
                "podium": st.column_config.NumberColumn(
                    "Podium overlap (of 3)", format="%.2f"),
                "rho": st.column_config.NumberColumn("Spearman ρ", format="%.3f"),
                "mae": st.column_config.NumberColumn("Mean rank err", format="%.2f"),
            },
        )

        chart = alt.Chart(metrics).mark_line(point=True).encode(
            x=alt.X("round:Q", title="Round"),
            y=alt.Y("spearman_rho:Q", title="Per-event Spearman ρ"),
            color="season:N",
            tooltip=["season", "round", "event_name", "spearman_rho",
                     "winner_hit", "podium_overlap"],
        ).properties(height=350)
        st.altair_chart(chart, use_container_width=True)

        oos_ps = load_oos_per_season()
        if oos_ps is not None:
            st.subheader("Out-of-sample (per-season)")
            st.dataframe(oos_ps, use_container_width=True)


# ─── Tab 3: Calibration ────────────────────────────────────────────────────

with tabs[2]:
    bs = load_bootstrap()
    cal = load_calibration()
    if bs is None:
        st.warning("Run pipeline first.")
    else:
        st.header("Pairwise model rankings — bootstrap 95% CI on log-loss")

        for task in ["race", "quali"]:
            st.subheader(task.upper())
            sub = bs[bs["task"] == task].sort_values("ll_point").head(10).copy()
            sub["bar_lo"] = sub["ll_ci_low"]
            sub["bar_hi"] = sub["ll_ci_high"]
            err = alt.Chart(sub).mark_errorbar().encode(
                x=alt.X("bar_lo:Q", title="log-loss"),
                x2="bar_hi:Q",
                y=alt.Y("model:N", sort=alt.SortField("ll_point")),
            )
            pt = alt.Chart(sub).mark_point(filled=True, size=120, color="steelblue").encode(
                x=alt.X("ll_point:Q"),
                y=alt.Y("model:N", sort=alt.SortField("ll_point")),
                tooltip=["model", "ll_point", "ll_ci_low", "ll_ci_high"],
            )
            st.altair_chart((err + pt).properties(height=350), use_container_width=True)

        if cal is not None:
            st.subheader("Calibration metrics (ECE / MCE)")
            st.dataframe(cal, use_container_width=True)


# ─── Tab 4: Betting backtest ────────────────────────────────────────────────

with tabs[3]:
    summary = load_kelly_summary()
    equity = load_kelly_equity()
    ci = load_kelly_ci()
    if summary is None:
        st.warning("Run `python scripts/54_kelly_simulator.py` first.")
    else:
        st.header("Kelly betting simulator")
        st.caption(
            "Market proxy = h2h_elo predictions (classical Elo as a "
            "simulated bookmaker baseline). Edge measures the structural "
            "value of SOTA's extra features over Elo, **not** alpha vs a "
            "real book."
        )

        flat = summary[summary["scheme"] == "flat_1u"].copy()
        for task in ["race", "quali"]:
            st.subheader(task.upper())
            ts = flat[flat["task"] == task]
            cols = st.columns(4)
            row5 = ts[ts["margin"] == 0.05]
            if not row5.empty:
                r5 = row5.iloc[0]
                cols[0].metric("ROI @ 5% margin", f"{r5['roi_pct']:+.2f}%")
                cols[1].metric("Sharpe", f"{r5['sharpe']:.2f}")
                cols[2].metric("n bets", f"{int(r5['n_bets'])}")
                cols[3].metric("Win rate", f"{r5['win_rate']:.1%}")

            ts2 = ts[["margin", "roi_pct", "roi_ci_low", "roi_ci_high",
                      "win_rate", "n_bets", "sharpe"]]
            st.dataframe(ts2, use_container_width=True)

        if equity is not None:
            st.subheader("Equity curve at 5% margin (flat 1u stakes)")
            eq = equity[equity["margin"] == 0.05].copy()
            eq["seq"] = eq.groupby("task").cumcount()
            chart = alt.Chart(eq[eq["bet_side"] != "none"]).mark_line().encode(
                x=alt.X("seq:Q", title="Bet number"),
                y=alt.Y("cum_profit:Q", title="Cumulative profit (units)"),
                color="task:N",
            ).properties(height=300)
            st.altair_chart(chart, use_container_width=True)


# ─── Tab 5: Methodology ────────────────────────────────────────────────────

with tabs[4]:
    st.header("Methodology and code")
    st.markdown(
        """
- **Walk-forward training**: at every event, model is trained only on
  prior events (`event_idx < eid`).
- **Pairwise symmetry** `p(a>b) + p(b>a) = 1` is exact by construction
  (antisymmetric features only, `fit_intercept=False`).
- **Statistical significance**: Diebold-Mariano with HLN correction,
  Benjamini-Hochberg FDR.
- **Conformal coverage**: split conformal regression on rank-error,
  with Mondrian binning for conditional coverage.

Read more:
- [README.md](README.md) — landing page
- [RESULTS.md](RESULTS.md) — full numbers, statistical tests, caveats
- [PLAN_SHIP_IN_4_WEEKS.md](PLAN_SHIP_IN_4_WEEKS.md) — current roadmap
"""
    )
