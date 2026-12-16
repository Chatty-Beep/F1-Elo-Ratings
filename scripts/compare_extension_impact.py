"""
Compare model metrics before (2023-2024 only) and after (2019-2024) the
data extension. Reads the pre-extension snapshot and current metrics CSVs
and prints/saves a side-by-side summary.

Outputs:
  data/processed/extension_impact.csv
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import PROCESSED_DIR

SNAPSHOT_DIR = PROCESSED_DIR / "_pre_extension_snapshot"


def load_pair(name: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    old_path = SNAPSHOT_DIR / name
    new_path = PROCESSED_DIR / name
    old = pd.read_csv(old_path) if old_path.exists() else None
    new = pd.read_csv(new_path) if new_path.exists() else None
    return old, new


def cmp_eval_audit():
    old, new = load_pair("eval_audit.csv")
    if old is None or new is None:
        print("eval_audit.csv: missing snapshot or current")
        return pd.DataFrame()

    key_cols = [c for c in ["task", "model"] if c in old.columns and c in new.columns]
    merged = old.merge(new, on=key_cols, suffixes=("_old", "_new"))
    cols = ["task", "model"]
    for m in ["accuracy", "log_loss", "brier"]:
        if f"{m}_old" in merged.columns and f"{m}_new" in merged.columns:
            merged[f"{m}_delta"] = merged[f"{m}_new"] - merged[f"{m}_old"]
            cols += [f"{m}_old", f"{m}_new", f"{m}_delta"]
    return merged[cols]


def cmp_calibration():
    old, new = load_pair("calibration_metrics.csv")
    if old is None or new is None:
        return pd.DataFrame()

    key_cols = [c for c in ["task", "model"] if c in old.columns and c in new.columns]
    merged = old.merge(new, on=key_cols, suffixes=("_old", "_new"))
    cols = ["task", "model"]
    for m in ["ece", "mce", "brier", "reliability", "resolution"]:
        if f"{m}_old" in merged.columns and f"{m}_new" in merged.columns:
            merged[f"{m}_delta"] = merged[f"{m}_new"] - merged[f"{m}_old"]
            cols += [f"{m}_old", f"{m}_new", f"{m}_delta"]
    return merged[cols]


def cmp_conditional():
    old, new = load_pair("conditional_performance.csv")
    if old is None or new is None:
        return pd.DataFrame()

    keys = ["task", "model", "slice_type", "slice"]
    keys = [k for k in keys if k in old.columns and k in new.columns]
    merged = old.merge(new, on=keys, suffixes=("_old", "_new"))
    cols = list(keys)
    for m in ["log_loss", "brier", "accuracy", "n"]:
        if f"{m}_old" in merged.columns and f"{m}_new" in merged.columns:
            merged[f"{m}_delta"] = merged[f"{m}_new"] - merged[f"{m}_old"]
            cols += [f"{m}_old", f"{m}_new", f"{m}_delta"]
    return merged[cols]


def main():
    print("=" * 70)
    print("Extension impact summary (pre- vs post-seasons-2019-2022 addition)")
    print("=" * 70)

    print("\n--- Evaluation audit (headline metrics) ---")
    ev = cmp_eval_audit()
    if not ev.empty:
        print(ev.to_string(index=False))

    print("\n--- Calibration metrics ---")
    cal = cmp_calibration()
    if not cal.empty:
        print(cal.to_string(index=False))

    print("\n--- Conditional performance ---")
    cond = cmp_conditional()
    if not cond.empty:
        print(cond.to_string(index=False))

    # save a consolidated CSV
    out = PROCESSED_DIR / "extension_impact.csv"
    frames = []
    if not ev.empty:
        ev2 = ev.copy()
        ev2["source"] = "eval_audit"
        frames.append(ev2)
    if not cal.empty:
        cal2 = cal.copy()
        cal2["source"] = "calibration"
        frames.append(cal2)
    if not cond.empty:
        cond2 = cond.copy()
        cond2["source"] = "conditional"
        frames.append(cond2)

    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
