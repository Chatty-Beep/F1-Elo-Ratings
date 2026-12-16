"""
Plackett-Luce skill rating, walk-forward updates.

Each driver d has scalar skill s_d.  Probability of observing finishing
order (d_1, d_2, ..., d_n) is

    P(order) = prod_k  exp(s_{d_k}) / sum_{j>=k} exp(s_{d_j})

i.e. at each step the next finisher is sampled proportional to exp(skill)
from the remaining drivers.

Per-event update rule (gradient ascent on log P):

    dL/ds_d = num_appearances_in_numerator(d) - sum_{k <= rank(d)} softmax_share(d, k)

where softmax_share(d, k) = exp(s_d) / sum_{j >= k} exp(s_{d_j}).

For each driver d that finished:
  - num_appearances_in_numerator = 1
  - they contribute to denominators at every step until (and including) their
    own finishing step, so the negative term is sum over those steps of
    their softmax share.

Skills are kept on a centered scale (subtract field mean each event) to
prevent drift.  An L2 regularisation pulls skills toward 0.
"""
from __future__ import annotations

import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def pl_log_likelihood(skills: np.ndarray, ordering: list[int]) -> float:
    """ordering is the list of indices into `skills`, in finishing order."""
    skills = skills.copy()
    n = len(ordering)
    ll = 0.0
    remaining = list(ordering)
    for k in range(n):
        d = remaining[0]
        x = skills[remaining]
        x = x - x.max()
        ll += x[0] - np.log(np.exp(x).sum())
        remaining = remaining[1:]
        if len(remaining) == 0:
            break
    return ll


def pl_gradient(skills: np.ndarray, ordering: list[int]) -> np.ndarray:
    """Returns gradient of log-likelihood w.r.t. each skill in `skills`.
    Drivers not in `ordering` get gradient 0 (they did not race / DNF)."""
    grad = np.zeros_like(skills, dtype=float)
    remaining = list(ordering)
    for k in range(len(ordering)):
        if len(remaining) == 0:
            break
        sub = skills[remaining]
        sm = _softmax(sub)
        # the driver at rank k gets +1 from being in the numerator
        winner = remaining[0]
        grad[winner] += 1.0
        # everyone in `remaining` contributes to the denominator at this step
        for j, d in enumerate(remaining):
            grad[d] -= sm[j]
        remaining = remaining[1:]
    return grad


def pl_update(
    skills: np.ndarray,
    event_drivers: list[int],
    event_finish_order: list[int],
    lr: float = 0.05,
    l2: float = 0.005,
) -> np.ndarray:
    """Apply one walk-forward update from one event.

    `event_finish_order` is a list of integer driver indices in the order
    they finished (winner first).  Drivers in `event_drivers` who DNF and
    are not in `event_finish_order` are skipped (no skill change).

    Returns a new skill vector (does not modify in place).
    """
    skills = skills.copy()
    grad = pl_gradient(skills, event_finish_order)
    skills = skills + lr * grad - l2 * skills
    # re-center so skills don't drift
    racing = list(set(event_drivers))
    if racing:
        skills[racing] -= skills[racing].mean()
    return skills


def pl_predict_prob_a_beats_b(skills: np.ndarray, a: int, b: int) -> float:
    """For a head-to-head pair given current skills."""
    return float(_softmax(skills[[a, b]])[0])
