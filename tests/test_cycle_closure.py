"""
Identity tests for scripts/129_cycle_closure_test.py (cycle-closure transitivity test).

These check the algebra on the real pair-season graph without any resampling, so they
run in well under a second:
  * Foster's identity: sum of residual leverages (1 - h) equals the closure df
  * the exact nesting T68 = T22 + Q_het
  * basis invariance: the statistic is identical for any full-rank cycle basis with its
    full covariance, i.e. overlapping cycles are handled without enumeration
  * the recursive-residual (walk-forward) identity: standardised innovations over
    pair-seasons in season order sum to T68
  * orientation symmetry: flipping every pair's sign convention leaves T unchanged
    (the antisymmetric / no-intercept requirement, p(a>b)+p(b>a)=1)
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import null_space

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "129_cycle_closure_test.py"
DATA = ROOT / "data" / "processed" / "weekend_driver_table.csv"

# Expected distinct-pair topology of the 2018-2026 R1-R22 graph (pinned, with a reason).
# History: 65 distinct teammate pairs through 2026 R7. By 2026 R14 the roster changed:
# TSU moved to Racing Bulls (new pairing LIN|TSU) and LAW moved to Red Bull (LAW|VER 2026
# is a new pair-SEASON but an old distinct pair, so it adds no distinct pair). Net effect:
# 65 -> 66 distinct pairs, 44 drivers, closure df T22 22 -> 23, per
# research/PREREG_rebuild_readout.md section 5.
# 2026 R15-R22 added two mid-season Haas substitutes for OCO (BEA's teammate throughout):
#   HIR (Ryo Hirakawa) drove R19 alongside BEA; CAM (Rafael Camara) drove R20 and R22
#   alongside BEA (OCO is absent R19-R22; Haas has no rows in R14 or R21).
# That adds two new drivers and two new distinct pairs (BEA|HIR, BEA|CAM), each a pendant
# edge to the existing graph: 66 -> 68 pairs, 44 -> 46 drivers. Because each new driver
# adds one node and one edge, T22 df is unchanged at 23 (= 68 - 45); the pair-season count
# is 115, so T68 df = 115 - 45 = 70 and Q_het df = 47 (matches 129_cycle_closure_test.log:
# 70/47/23). This is expected data growth, NOT a regression. If a later round adds another
# new teammate pairing, update these constants and the reason together; do not loosen the
# assertions.
N_DRIVERS = 46
N_PAIRS_PRE_ROSTER_CHANGE = 65
NEW_DISTINCT_PAIRS_R14 = {"LIN|TSU"}
NEW_DISTINCT_PAIRS_R22 = {"BEA|HIR", "BEA|CAM"}
NEW_DISTINCT_PAIRS = NEW_DISTINCT_PAIRS_R14 | NEW_DISTINCT_PAIRS_R22
N_PAIRS_R14 = N_PAIRS_PRE_ROSTER_CHANGE + len(NEW_DISTINCT_PAIRS_R14)   # 66
N_PAIRS = N_PAIRS_R14 + len(NEW_DISTINCT_PAIRS_R22)                       # 68
DF_T22 = N_PAIRS - (N_DRIVERS - 1)                                        # 23

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="weekend_driver_table.csv not built")


@pytest.fixture(scope="module")
def cc():
    spec = importlib.util.spec_from_file_location("s124", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    E, ev = mod.load_edges(DATA)
    drivers = sorted(set(E["a"]) | set(E["b"]))
    m6 = E["n"] >= 6
    sig2 = float(np.sum((E.loc[m6, "n"] - 1) * E.loc[m6, "s2"]) / np.sum(E.loc[m6, "n"] - 1))
    w = E["n"].to_numpy() / sig2
    D = mod.Design(E["a"].to_numpy(), E["b"].to_numpy(), w, drivers)
    return mod, E, drivers, w, D


def test_graph_shape(cc):
    mod, E, drivers, w, D = cc
    assert len(drivers) == N_DRIVERS
    pairs = set(E["pair"])
    # The roster-change pairs must be present, and removing them must give back the
    # old 65-pair topology exactly (so no OTHER pair appeared or vanished unexplained);
    # removing only the R15-R22 Haas substitute pairs must give back the 66-pair R14 graph.
    assert NEW_DISTINCT_PAIRS <= pairs
    assert len(pairs - NEW_DISTINCT_PAIRS) == N_PAIRS_PRE_ROSTER_CHANGE
    assert len(pairs - NEW_DISTINCT_PAIRS_R22) == N_PAIRS_R14
    assert E["pair"].nunique() == N_PAIRS
    assert D.n_comp == 1
    assert D.df == len(E) - (N_DRIVERS - 1)


def test_foster_identity(cc):
    mod, E, drivers, w, D = cc
    assert abs(np.sum(1 - D.h) - D.df) < 1e-8
    assert np.all(D.h > -1e-12) and np.all(D.h < 1 + 1e-12)


def test_nesting_T68_equals_T22_plus_Qhet(cc):
    mod, E, drivers, w, D = cc
    g = E["g"].to_numpy()
    T68 = D.fit(g)[2]
    uniq, inv, Wp, P = mod.pair_aggregation(E, w)
    Q = float(np.sum(w * (g - P @ g) ** 2))
    pa = np.array([p.split("|")[0] for p in uniq]); pb = np.array([p.split("|")[1] for p in uniq])
    gpair = np.bincount(inv, weights=w * g) / Wp
    T22 = mod.Design(pa, pb, Wp, drivers).fit(gpair)[2]
    assert abs(T68 - (T22 + Q)) < 1e-8 * max(1.0, T68)
    # T22 df = distinct pairs - (drivers - 1); 23 after the roster changes (see top).
    assert len(uniq) == N_PAIRS
    assert len(uniq) - (len(drivers) - 1) == DF_T22


def test_basis_invariance(cc):
    mod, E, drivers, w, D = cc
    g = E["g"].to_numpy()
    T68 = D.fit(g)[2]
    B = null_space(D.A.T).T                       # one cycle basis (rows span the cycle space)
    rng = np.random.default_rng(0)
    for _ in range(3):
        M = rng.standard_normal((B.shape[0], B.shape[0]))
        Bm = M @ B                                # another full-rank basis
        r = Bm @ g
        Sr = Bm @ np.diag(1 / w) @ Bm.T
        T = float(r @ np.linalg.solve(Sr, r))
        assert abs(T - T68) < 1e-6 * max(1.0, T68)


def test_recursive_residual_identity(cc):
    mod, E, drivers, w, D = cc
    g = E["g"].to_numpy()
    T68 = D.fit(g)[2]
    C, meta = mod.recursive_coefficients(E, w)
    v = C @ g
    assert C.shape[0] == D.df
    assert (meta["kind"] == "tree").sum() == N_DRIVERS - 1   # spanning-tree edges = drivers - 1 (was hard-coded 43)
    assert abs(np.sum(v ** 2) - T68) < 1e-6 * max(1.0, T68)


def test_orientation_symmetry(cc):
    mod, E, drivers, w, D = cc
    g = E["g"].to_numpy()
    T68 = D.fit(g)[2]
    Df = mod.Design(E["b"].to_numpy(), E["a"].to_numpy(), w, drivers)
    assert abs(Df.fit(-g)[2] - T68) < 1e-9
    theta = D.fit(g)[0]; theta_f = Df.fit(-g)[0]
    assert np.allclose(theta, theta_f, atol=1e-10)
    assert abs(theta.sum()) < 1e-8                # sum-to-zero gauge
