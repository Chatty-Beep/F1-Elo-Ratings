"""Expanding car-exact least squares, with explicit component identifiability.

For an alphabetical teammate pair, gap = quali_time_a - quali_time_b.
Each observation adds b b' to L and b*gap to rhs, where b[a]=+1, b[b]=-1.
theta = L^+ rhs is zero-centred separately in every connected component.
Only within-component contrasts have a meaning. Lower theta is faster.

R_ab = (e_a-e_b)' L^+ (e_a-e_b) and Var(gap_hat_ab) = sigma^2 R_ab
are exact conditional design formulas for independent, equal-variance errors
and stable additive driver effects. They are NOT robust to drift, interactions,
heteroskedasticity or serial dependence. The probability transform additionally
assumes Gaussian noise and a flat within-component prior. No KSS correction is
claimed here: this module does not estimate driver/car variance shares.

Reference sigma/tau reproduce the historical brief's model calculation ONLY.
Online probabilities use the pooled within-pair-season variance from strictly
prior observations; reference parameters never influence theta, picks or those
probabilities. No full-sample graph or future roster is used during prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


REFERENCE_SIGMA = 0.6204273964277669
REFERENCE_TAU = 0.3281884997108774
EVENT_KEYS = ["season", "round", "event_name"]
PAIR_KEYS = EVENT_KEYS + ["team", "driver_a", "driver_b"]


def teammate_events(weekends: pd.DataFrame) -> pd.DataFrame:
    """One non-tied observed gap per actual same-event, same-team pair.

    Eligibility matches scripts 121/123 before their different warm-up filters.
    Missing/unobserved results are not fabricated. This is retrospective outcome
    assembly, not a live start-list API; prediction state itself never sees y.
    """
    required = EVENT_KEYS + ["team", "driver", "quali_delta_sec"]
    missing = set(required) - set(weekends)
    if missing:
        raise ValueError(f"Missing weekend columns: {sorted(missing)}")
    if weekends.duplicated(EVENT_KEYS + ["driver"]).any():
        raise ValueError("Duplicate driver within event")
    rows = []
    for key, group in weekends.groupby(EVENT_KEYS + ["team"], sort=True):
        group = group.dropna(subset=["quali_delta_sec"]).sort_values("driver")
        if len(group) != 2:
            continue
        a, b = group.iloc[0], group.iloc[1]
        gap = float(a.quali_delta_sec)
        other = float(b.quali_delta_sec)
        if not np.isfinite([gap, other]).all():
            raise ValueError(f"Non-finite qualifying gap at {key}")
        if not np.isclose(gap, -other, rtol=0, atol=1e-8):
            raise ValueError(f"Non-reciprocal teammate gaps at {key}")
        if gap == 0:
            continue
        rows.append(dict(zip(EVENT_KEYS + ["team"], key),
                         driver_a=a.driver, driver_b=b.driver,
                         gap=gap, y=int(gap < 0)))
    return pd.DataFrame(rows, columns=PAIR_KEYS + ["gap", "y"])


@dataclass
class GraphSnapshot:
    drivers: tuple[str, ...]
    theta: np.ndarray
    inverse: np.ndarray
    component: np.ndarray
    n_components: int
    noise_sigma: float
    noise_df: int
    reference_sigma: float
    reference_tau: float
    n_observations: int

    def contrast(self, a: str, b: str) -> dict:
        """A missing cross-component contrast stays missing, never gauge-filled."""
        if a == b:
            raise ValueError("A matchup needs two distinct drivers")
        index = {d: i for i, d in enumerate(self.drivers)}
        ia, ib = index.get(a), index.get(b)
        known = ia is not None and ib is not None
        connected = bool(known and self.component[ia] == self.component[ib])
        base = dict(estimable=connected,
                    component_a=int(self.component[ia]) if ia is not None else None,
                    component_b=int(self.component[ib]) if ib is not None else None,
                    n_components=self.n_components, n_observations_pre=self.n_observations,
                    noise_sigma_pre=self.noise_sigma, noise_df_pre=self.noise_df,
                    gap_hat=np.nan, resistance=np.inf, se_reference=np.inf,
                    se_online=np.nan, ci95_low_reference=np.nan,
                    ci95_high_reference=np.nan, pred_label=np.nan, pred_prob=np.nan,
                    model_expected_accuracy=np.nan, reference_design_accuracy=0.5)
        if not connected:
            return dict(base, status="disconnected" if known else "unseen_driver")
        gap = float(self.theta[ia] - self.theta[ib])
        resistance = float(self.inverse[ia, ia] + self.inverse[ib, ib]
                           - 2 * self.inverse[ia, ib])
        if resistance < -1e-9:
            raise ArithmeticError("Negative effective resistance")
        resistance = max(0., resistance)
        ref_se = self.reference_sigma * np.sqrt(resistance)
        base.update(gap_hat=gap, resistance=resistance, se_reference=ref_se,
                    ci95_low_reference=gap - 1.959963984540054 * ref_se,
                    ci95_high_reference=gap + 1.959963984540054 * ref_se,
                    pred_label=float(gap < 0) if gap != 0 else np.nan)
        tau2 = self.reference_tau ** 2
        base["reference_design_accuracy"] = float(0.5 + np.arcsin(
            tau2 / np.sqrt((tau2 + ref_se ** 2)
                           * (tau2 + self.reference_sigma ** 2))) / np.pi)
        if np.isfinite(self.noise_sigma) and self.noise_sigma > 0:
            base["se_online"] = float(self.noise_sigma * np.sqrt(resistance))
            # Predicting a new observed gap adds event noise to contrast uncertainty.
            p = float(ndtr(-gap / (self.noise_sigma * np.sqrt(1 + resistance))))
            base["pred_prob"] = p
            base["model_expected_accuracy"] = max(p, 1 - p)
            return dict(base, status="estimable_tie" if gap == 0 else "estimable")
        return dict(base, status="estimable_noise_unavailable")

    def contrasts(self) -> pd.DataFrame:
        return pd.DataFrame([dict(driver_a=a, driver_b=b, **self.contrast(a, b))
                             for a, b in combinations(self.drivers, 2)])


class TeammateLaplacian:
    """Sufficient statistics only; caller takes one snapshot per complete event."""

    def __init__(self, reference_sigma=REFERENCE_SIGMA, reference_tau=REFERENCE_TAU,
                 min_noise_df=2):
        if not np.isfinite([reference_sigma, reference_tau]).all() or min(
                reference_sigma, reference_tau) <= 0:
            raise ValueError("Reference sigma and tau must be finite and positive")
        if min_noise_df < 1:
            raise ValueError("min_noise_df must be positive")
        self.reference_sigma = float(reference_sigma)
        self.reference_tau = float(reference_tau)
        self.min_noise_df = min_noise_df
        self.drivers: list[str] = []
        self.L = np.zeros((0, 0))
        self.rhs = np.zeros(0)
        self.driver_n: dict[str, int] = {}
        self.pair_n: dict[tuple[str, str], int] = {}
        self.noise_groups: dict[tuple, tuple[int, float, float]] = {}
        self.n_observations = 0

    def register(self, drivers):
        new = sorted(set(drivers) - set(self.drivers))
        if not new:
            return
        self.drivers.extend(new)
        self.L = np.pad(self.L, ((0, len(new)), (0, len(new))))
        self.rhs = np.pad(self.rhs, (0, len(new)))
        self.driver_n.update({d: 0 for d in new})

    def snapshot(self) -> GraphSnapshot:
        if not self.drivers:
            return GraphSnapshot((), np.zeros(0), np.zeros((0, 0)), np.zeros(0, int),
                                 0, np.nan, 0, self.reference_sigma,
                                 self.reference_tau, 0)
        nc, component = connected_components(csr_matrix(self.L != 0), directed=False)
        # Component-wise inversion avoids assigning meaning to cross-component gauges.
        inverse = np.zeros_like(self.L)
        for label in range(nc):
            ids = np.flatnonzero(component == label)
            if len(ids) == 1:
                continue
            block = self.L[np.ix_(ids, ids)]
            J = np.ones_like(block) / len(ids)
            inverse[np.ix_(ids, ids)] = np.linalg.solve(block + J, np.eye(len(ids))) - J
        inverse = (inverse + inverse.T) / 2
        theta = inverse @ self.rhs
        df = sum(n - 1 for n, _, _ in self.noise_groups.values())
        sse = sum(m2 for _, _, m2 in self.noise_groups.values())
        sigma = np.sqrt(sse / df) if df >= self.min_noise_df and sse > 0 else np.nan
        return GraphSnapshot(tuple(self.drivers), theta, inverse, component, nc,
                             float(sigma), df, self.reference_sigma,
                             self.reference_tau, self.n_observations)

    def update(self, a: str, b: str, gap: float, season: int):
        if a == b or not np.isfinite(gap):
            raise ValueError("Invalid teammate observation")
        self.register([a, b])
        if a > b:
            a, b, gap = b, a, -gap
        ia, ib = self.drivers.index(a), self.drivers.index(b)
        self.L[ia, ia] += 1
        self.L[ib, ib] += 1
        self.L[ia, ib] -= 1
        self.L[ib, ia] -= 1
        self.rhs[ia] += gap
        self.rhs[ib] -= gap
        self.n_observations += 1
        self.driver_n[a] += 1
        self.driver_n[b] += 1
        self.pair_n[a, b] = self.pair_n.get((a, b), 0) + 1
        key = a, b, season
        n, mean, m2 = self.noise_groups.get(key, (0, 0., 0.))
        delta = gap - mean
        mean += delta / (n + 1)
        self.noise_groups[key] = n + 1, mean, m2 + delta * (gap - mean)


def walk_forward(events: pd.DataFrame, **kwargs):
    """Return forecasts, pre-event driver snapshots, and final retrospective state.

    Register the known current entrants, predict ALL rows, then update ALL rows.
    Updating a row before its forecast leaks its own qualifying result; updating
    before other rows of the event also leaks same-event results through the graph.
    """
    state = TeammateLaplacian(**kwargs)
    rows, snapshots = [], []
    if events.duplicated(PAIR_KEYS).any():
        raise ValueError("Duplicate teammate pair-event")
    for event_key, group in events.groupby(EVENT_KEYS, sort=True):
        group = group.sort_values(["team", "driver_a", "driver_b"])
        participants = list(group.driver_a) + list(group.driver_b)
        if len(participants) != len(set(participants)):
            raise ValueError("A driver appears in multiple teams within one event")
        state.register(participants)
        snap = state.snapshot()
        event_info = dict(zip(EVENT_KEYS, event_key))
        for i, driver in enumerate(snap.drivers):
            snapshots.append(dict(event_info, driver=driver, theta_pre=float(snap.theta[i]),
                                  component_pre=int(snap.component[i]),
                                  comparisons_pre=state.driver_n[driver],
                                  component_size=int(np.sum(snap.component == snap.component[i]))))
        for record in group.to_dict("records"):
            a, b = record["driver_a"], record["driver_b"]
            pair = tuple(sorted((a, b)))
            n_pair = state.pair_n.get(pair, 0)
            rows.append(dict(record, **snap.contrast(a, b), pair_meetings_pre=n_pair,
                             driver_a_comparisons_pre=state.driver_n[a],
                             driver_b_comparisons_pre=state.driver_n[b],
                             transfer_20=(n_pair == 0 and state.driver_n[a] >= 20
                                          and state.driver_n[b] >= 20)))
        for record in group.to_dict("records"):
            state.update(record["driver_a"], record["driver_b"], record["gap"],
                         record["season"])
    return pd.DataFrame(rows), pd.DataFrame(snapshots), state.snapshot()
