import importlib.util
from pathlib import Path
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "s130", Path(__file__).resolve().parents[1] / "scripts" / "130_headline_concentration.py")
s130 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s130)


def _rows(a, b, season, n_elo_only, n_pers_only, n_both):
    out = []
    for kind, n in (("e", n_elo_only), ("p", n_pers_only), ("b", n_both)):
        for _ in range(n):
            out.append(dict(driver_a=a, driver_b=b, season=season,
                            elo_correct=kind in "eb", pers_correct=kind in "pb"))
    return out


def test_grouping_and_leaveout():
    rows = (_rows("AAA", "BBB", 2024, 6, 0, 2)      # net +6
            + _rows("CCC", "DDD", 2024, 3, 1, 1)    # net +2 (order-swapped below)
            + _rows("BBB", "AAA", 2025, 1, 2, 3))   # net -1
    # unordered pair: swapped driver order must group together with itself
    rows += _rows("DDD", "CCC", 2024, 1, 0, 0)      # +1 -> CCC|DDD 2024 net +3
    P = pd.DataFrame(rows)
    P2, T, L, tot = s130.analyse(P)
    assert tot == 6 + 3 - 1
    assert list(T.ps[:2]) == ["AAA|BBB 2024", "CCC|DDD 2024"]
    assert T.net.tolist() == [6, 3, -1]
    r2 = L[L.k == 2].iloc[0]
    assert abs(r2.share_of_net_pct - 9 / 8 * 100) < 1e-9
    assert r2.n == 6 and r2.elo_only == 1 and r2.pers_only == 2
    assert 0 <= r2.mcnemar_p_two_sided <= 1
    assert L[L.k == 0].iloc[0].n == len(P)
