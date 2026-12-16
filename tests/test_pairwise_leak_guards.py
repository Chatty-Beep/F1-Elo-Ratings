"""Leak guards for the pairwise ensemble layer (scripts 33/35/36)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.add_per_axis_skill import add_pre_event_demand
from src.pairwise_guards import (PRACTICE_FEATURES, exclude_practice_variants,
                                 nan_str, report_nan_drops)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_practice_variants_never_reach_selection():
    m33 = _load("33_pairwise_orthogonal_signals")
    kept, excluded = exclude_practice_variants(m33.MODEL_VARIANTS, verbose=False)
    assert "ortho_plus_practice_l1_strong" in excluded
    assert set(excluded) == {n for n, v in m33.MODEL_VARIANTS.items()
                             if PRACTICE_FEATURES & set(v[0])}
    assert len(excluded) == 5
    for name, (feats, *_rest) in kept.items():
        assert not (PRACTICE_FEATURES & set(feats)), name
    # the variant code is retained, just not fitted
    assert "ortho_plus_practice_l1_strong" in m33.MODEL_VARIANTS


def test_pre_event_demand_uses_only_strictly_earlier_events():
    rows = []
    # circuit "Silverstone": 2022 R1 (d=1), 2023 R1 (d=3), 2024 R1 (d=5); other circuit once
    for (s, r, name, d) in [(2022, 1, "British Grand Prix", 1.0),
                            (2023, 1, "British Grand Prix", 3.0),
                            (2024, 1, "British Grand Prix", 5.0),
                            (2024, 2, "Italian Grand Prix", 9.0)]:
        for drv in ("AAA", "BBB"):
            rows.append({"season": s, "round": r, "event_name": name, "driver": drv,
                         "event_sector1_demand": d, "event_sector2_demand": d,
                         "event_sector3_demand": d})
    out = add_pre_event_demand(pd.DataFrame(rows))
    g = out.drop_duplicates(["season", "event_name"]).set_index(["season", "event_name"])
    col = "pre_event_sector1_demand"
    assert np.isnan(g.loc[(2022, "British Grand Prix"), col])      # first edition: NaN not 0
    assert g.loc[(2023, "British Grand Prix"), col] == 1.0          # only 2022
    assert g.loc[(2024, "British Grand Prix"), col] == 2.0          # mean(1,3), excludes own 5
    assert np.isnan(g.loc[(2024, "Italian Grand Prix"), col])       # new circuit

    # perturbing the event's OWN demand must not change its pre-event value
    pert = pd.DataFrame(rows)
    pert.loc[(pert.season == 2024) & (pert.event_name == "British Grand Prix"),
             "event_sector1_demand"] = 999.0
    g2 = add_pre_event_demand(pert).drop_duplicates(["season", "event_name"]) \
        .set_index(["season", "event_name"])
    assert g2.loc[(2024, "British Grand Prix"), col] == 2.0


def test_missing_cluster_history_is_nan_not_zero():
    assert np.isnan(nan_str(np.nan)) and np.isnan(nan_str(None))
    assert nan_str(0.5) == -0.5
    for mod in ("33_pairwise_orthogonal_signals", "35_pairwise_gbm", "36_pairwise_interactions"):
        m = _load(mod)
        wdt = pd.DataFrame({
            "season": [2026] * 2, "round": [1] * 2, "event_name": ["X Grand Prix"] * 2,
            "team": ["T"] * 2, "driver": ["AAA", "BBB"],
            "quali_delta_sec": [0.1, -0.1], "quali_h2h_win": [0, 1],
            "cluster_quali_delta_mean": [np.nan, np.nan],
            "event_sector1_demand": [np.nan] * 2, "event_sector2_demand": [np.nan] * 2,
            "event_sector3_demand": [np.nan] * 2,
        })
        pdf = m.build_pairwise(wdt, "quali") if mod[:2] != "35" else \
            m.build_pairwise(wdt, "quali", None, None)
        assert pdf["f_cluster"].isna().all(), mod
        if mod.startswith("33"):
            assert pdf[["f_s1_x_demand", "f_s2_x_demand", "f_s3_x_demand"]].isna().all().all()
        if mod.startswith("35"):
            assert pdf["f_cluster_elo"].isna().all()


def test_report_nan_drops_prints_per_event(capsys):
    df = pd.DataFrame({"season": [2026, 2026], "round": [14, 14],
                       "event_name": ["Madrid Grand Prix"] * 2, "f_cluster": [np.nan, 1.0]})
    assert report_nan_drops(df, ["f_cluster"], "t") == 1
    assert "2026 R14 Madrid Grand Prix: 1 rows" in capsys.readouterr().out
