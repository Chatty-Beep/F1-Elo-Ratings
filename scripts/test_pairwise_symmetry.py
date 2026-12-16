"""
Unit test: every pairwise prediction file must satisfy
    p(a>b) + p(b>a) = 1
for each (season, round, team) pair within an event.

Run from the repo root:
    python scripts/test_pairwise_symmetry.py

Exit code is non-zero if any file violates the invariant beyond TOLERANCE.
See memory/feedback_pairwise_symmetry.md for why this matters.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import PROCESSED_DIR

TOLERANCE = 1e-6

PROB_COL_CANDIDATES = [
    "pred_prob",
    "calib_prob",
    "stack_prob",
]

# Files that are documented canonical (one-orientation) projections and are
# therefore exempt from the both-orientations requirement. Anything else with
# one-orientation groups FAILS (previously skipped silently; fixed 2026-12-05).
ONE_ORIENTATION_ALLOWLIST = {
    # scripts/74:96-102,179-194: regime diagnostic stored as a canonical
    # (alphabetical driver_a < driver_b) projection, not both directions.
    "regime_aware_quali_preds.csv",
}

REQUIRED_COLS = {"season", "round", "team", "driver_a", "driver_b"}


def find_prob_column(df: pd.DataFrame) -> str | None:
    for c in PROB_COL_CANDIDATES:
        if c in df.columns:
            return c
    return None


def check_file(path: Path) -> tuple[bool, float, int, str]:
    """Returns (is_symmetric, max_abs_dev, n_groups_checked, message).
    One-orientation groups are counted and make the file FAIL unless allowlisted."""
    df = pd.read_csv(path)

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        return True, 0.0, 0, f"skipped (missing cols: {sorted(missing)})"

    prob_col = find_prob_column(df)
    if prob_col is None:
        return True, 0.0, 0, "skipped (no prob column)"

    group_keys = ["season", "round", "team"]
    if "event_name" in df.columns:
        group_keys.append("event_name")

    grp = (
        df.groupby(group_keys, dropna=False)[prob_col]
        .sum()
        .reset_index()
    )

    # Only groups with exactly 2 rows form a proper pair sum.
    sizes = df.groupby(group_keys, dropna=False).size().rename("n")
    grp = grp.merge(sizes.reset_index(), on=group_keys)
    pair_groups = grp[grp["n"] == 2].copy()

    n_one = int((sizes.values == 1).sum())
    n_other = int(((sizes.values != 1) & (sizes.values != 2)).sum())
    allow = path.name in ONE_ORIENTATION_ALLOWLIST
    if len(pair_groups) == 0:
        if n_one and not allow:
            return False, float("inf"), 1, f"FAIL: {n_one} one-orientation groups, 0 pairs (not allowlisted)"
        return True, 0.0, 0, f"skipped (no two-driver team groups found; one-orientation groups={n_one})"

    pair_groups["abs_dev"] = (pair_groups[prob_col] - 1.0).abs()
    max_dev = float(pair_groups["abs_dev"].max())
    ok = max_dev <= TOLERANCE
    msg = (f"col={prob_col}  groups={len(pair_groups)}  max|sum-1|={max_dev:.2e}  "
           f"one_orientation_groups={n_one}  other_size_groups={n_other}")
    if n_one or n_other:
        if allow:
            msg += "  (allowlisted canonical projection)"
        else:
            ok = False
            msg += "  <-- FAIL: non-allowlisted one-orientation/odd-size groups"
    return ok, max_dev, len(pair_groups), msg


def main() -> int:
    pred_files = sorted(PROCESSED_DIR.glob("*_preds.csv"))
    # Also include calibrated pairwise prior preds (they use calib_prob).
    if not pred_files:
        print("No *_preds.csv files found.")
        return 1

    fails = []
    skips = 0
    passes = 0

    print(f"Checking {len(pred_files)} prediction files...\n")
    for p in pred_files:
        ok, dev, n, msg = check_file(p)
        tag = "PASS" if (ok and n > 0) else ("SKIP" if n == 0 else "FAIL")
        print(f"  [{tag}] {p.name}  --  {msg}")
        if n == 0:
            skips += 1
        elif ok:
            passes += 1
        else:
            fails.append((p.name, dev))

    print(f"\nResults: {passes} pass, {len(fails)} fail, {skips} skip")

    if fails:
        print("\nFAILURES:")
        for name, dev in fails:
            print(f"  {name}: max|sum-1| = {dev:.6f}")
        return 1

    print("\nAll pairwise prediction files satisfy p(a>b) + p(b>a) = 1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
