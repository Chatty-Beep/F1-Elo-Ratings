"""Out-of-sample-safe selection of the "best" variant / combo.

Selection score = unrounded log-loss on rows with season <= cutoff only.
Ties (exact float equality) break by: fewer members/features, then
alphabetical name. Never by dict/insertion order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.config import SELECTION_CUTOFF_SEASON


def selection_score(pred_df: pd.DataFrame, cutoff: int = SELECTION_CUTOFF_SEASON,
                    target_col: str | None = None, prob_col: str = "pred_prob") -> float:
    """Full-precision log-loss on season <= cutoff rows (nan if none)."""
    if target_col is None:
        target_col = "target" if "target" in pred_df.columns else "y"
    sub = pred_df[pred_df["season"] <= cutoff]
    if len(sub) == 0:
        return float("nan")
    return float(log_loss(sub[target_col].astype(int).values, sub[prob_col].values,
                          labels=[0, 1]))


def select_best(candidates: dict, complexity: dict | None = None,
                cutoff: int = SELECTION_CUTOFF_SEASON, label: str = "",
                verbose: bool = True):
    """candidates: {name: pred_df}. complexity: {name: n_members_or_features}.

    Returns (best_name, scores) where scores = {name: float}. best_name is
    None if no candidate has rows at/below the cutoff.
    """
    complexity = complexity or {}
    scores = {n: selection_score(df, cutoff) for n, df in candidates.items()}
    valid = [n for n, s in scores.items() if not np.isnan(s)]
    best = None
    if valid:
        best = min(valid, key=lambda n: (scores[n], complexity.get(n, 0), n))
    if verbose:
        print(f"\n  [selection{' ' + label if label else ''}] cutoff season <= {cutoff} "
              f"(ties: fewer members, then alphabetical)")
        for n in sorted(scores, key=lambda n: (np.isnan(scores[n]), scores[n], n)):
            print(f"    {n:55s} sel_log_loss={scores[n]:.10f}")
        print(f"  [selection{' ' + label if label else ''}] chosen: {best}")
    return best, scores
