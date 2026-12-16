"""Guards shared by the pairwise ensemble layer (scripts 33 / 35 / 36).

* ``exclude_practice_variants`` - practice-pace features have not been reviewed
  by the user (standing rule), so variants that use them never reach selection.
* ``nan_str`` / ``nan_float`` - missing-stays-missing counterparts of
  ``safe_str`` / ``float(x or 0.0)``; used ONLY for cluster-history and demand
  features, where a 0 is indistinguishable from "neutral measured value".
* ``report_nan_drops`` - loud per-event report of the rows the walk-forward
  ``dropna`` will discard (same style as scripts/09 report_track_profile_drops).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRACTICE_FEATURES = frozenset({
    "f_fp2_long", "f_fp3_short", "f_fp2_long_form", "f_fp3_short_form",
})


def exclude_practice_variants(variants: dict, practice_features=PRACTICE_FEATURES,
                              verbose: bool = True):
    """Split ``variants`` ({name: (feature_list, ...)}) into (kept, excluded).

    A variant is excluded if ANY of its features is a practice feature.  The
    variant definitions are kept by the caller; they just are not fitted.
    """
    pf = set(practice_features)
    kept, excluded = {}, []
    for name, spec in variants.items():
        if pf.intersection(spec[0]):
            excluded.append(name)
        else:
            kept[name] = spec
    if verbose and excluded:
        print(f"  practice variants excluded pending user review "
              f"({len(excluded)}): {', '.join(excluded)}")
    return kept, excluded


def nan_float(x) -> float:
    """float(x), NaN (never 0.0) when missing."""
    return float(x) if pd.notna(x) else np.nan


def nan_str(x) -> float:
    """-float(x), NaN (never 0.0) when missing."""
    return -float(x) if pd.notna(x) else np.nan


def report_nan_drops(pair_df: pd.DataFrame, cols: list[str], label: str) -> int:
    """Print rows the walk-forward ``dropna`` will drop for NaN in ``cols``."""
    cols = [c for c in cols if c in pair_df.columns]
    miss = pair_df[cols].isna().any(axis=1)
    n = int(miss.sum())
    if n == 0:
        print(f"[{label}] 0 rows dropped for missing {','.join(cols)}")
        return 0
    print(f"[{label}] {n} rows dropped for missing {','.join(cols)} "
          f"(of {len(pair_df)}), by event:")
    by_event = (pair_df[miss].groupby(["season", "round", "event_name"])
                .size().rename("rows").reset_index())
    for r in by_event.itertuples(index=False):
        print(f"[{label}]   {r.season} R{r.round} {r.event_name}: {r.rows} rows")
    return n
