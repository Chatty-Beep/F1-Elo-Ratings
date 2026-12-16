"""
Script 46 — Forecast lookup CLI.

Two modes:
  1. Pairwise H2H ('quali' or 'race') — per-team teammate-vs-teammate probs
     from the SOTA avg ensemble.
  2. Grid ('grid') — full-grid finish prediction from script 47, showing
     predicted finishing order with winner pick, podium pick, and actual
     outcome if known.

Usage:
    python scripts/46_forecast.py race  2024 24
    python scripts/46_forecast.py quali 2023 22
    python scripts/46_forecast.py quali 2026 3 --model regime   # opt-in regime-aware quali
    python scripts/46_forecast.py grid  2024 24
    python scripts/46_forecast.py grid  2024            # list recent races

Every quali/race printout names the model AND the prediction file it was read
from. Opt-in models listed in GATED_MODELS never fall back to another model:
if their file is missing or does not cover the requested event the CLI exits
non-zero with an explicit message.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["quali", "race", "grid"])
    p.add_argument("season", type=int)
    p.add_argument("round", type=int, nargs="?", default=None,
                   help="round number (omit to list recent rounds)")
    p.add_argument("--last", type=int, default=10,
                   help="when round omitted, show this many most-recent rounds")
    p.add_argument("--model", default="avg",
                   choices=["avg", "multistack", "orthogonal", "tuned_prior", "calib_prior", "regime"],
                   help="(quali/race only) which pairwise model to use (default: avg = SOTA). "
                        "'regime' = regime-aware quali shrinkage from script 74: quali only, "
                        "opt-in, never falls back (exits non-zero if the event is not covered).")
    return p.parse_args()


MODEL_FILES = {
    "quali": {
        "avg":         "avg_quali_best_preds.csv",
        "multistack":  "multistack_quali_best_preds.csv",
        "orthogonal":  "orthogonal_quali_best_preds.csv",
        "calib_prior": "calibrated_pairwise_quali_prior_preds.csv",
        "regime":      "regime_quali_best_preds.csv",
    },
    "race": {
        "avg":         "avg_race_best_preds.csv",
        "multistack":  "multistack_race_best_preds.csv",
        "orthogonal":  "orthogonal_race_best_preds.csv",
        "tuned_prior": "strict_race_prior_tuned_best_preds.csv",
    },
}

# Opt-in models that must never silently degrade to another model: if the file
# is missing or does not cover the requested season/round, exit non-zero with
# an explicit message instead of the default "No predictions ..." + exit 0.
# Value = the script that produces the file (for the error message).
# 'regime' is validated on ONE prior regime boundary (tuned 2022, frozen 2026),
# so it is served by name only and is never the default.
GATED_MODELS = {
    "regime": "scripts/74_regime_aware_quali.py",
}

# One-line description printed under the header so the served model is unambiguous.
MODEL_NOTES = {
    "regime": "avg model shrunk toward 0.5 early in a regulation era (script 74); "
              "opt-in, tuned on 2022 only, frozen for 2026",
}


def load(task: str, model: str) -> tuple[pd.DataFrame, Path]:
    """Return (predictions, source path). Never substitutes another model's file."""
    fname = MODEL_FILES[task].get(model)
    if fname is None:
        raise SystemExit(f"No model '{model}' for task '{task}'. "
                         f"Available for {task}: {', '.join(MODEL_FILES[task])}.")
    path = PROCESSED_DIR / fname
    if not path.exists():
        if model in GATED_MODELS:
            raise SystemExit(f"{path} missing. Model '{model}' is opt-in with no fallback; "
                             f"produce it with {GATED_MODELS[model]} (needs the avg model first).")
        raise SystemExit(f"{path} missing. Run the pipeline first.")
    df = pd.read_csv(path)
    # normalise prob/target column names
    prob_col = next((c for c in ["pred_prob", "calib_prob", "stack_prob"] if c in df.columns), None)
    targ_col = next((c for c in ["y", "target"] if c in df.columns), None)
    if prob_col != "pred_prob":
        df = df.rename(columns={prob_col: "pred_prob"})
    if targ_col is not None and targ_col != "y":
        df = df.rename(columns={targ_col: "y"})
    return df, path


def describe_source(path: Path) -> str:
    written = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"{path.name} (written {written})"


def require_coverage(df: pd.DataFrame, task: str, model: str, path: Path,
                     season: int, rnd: int | None):
    """Availability gate for GATED_MODELS: exit non-zero instead of falling back.

    Distinguishes a stale file (the default model covers the event, so the gated
    file just needs regenerating) from an event nobody has predictions for.
    """
    mask = df["season"] == season
    if rnd is not None:
        mask &= df["round"] == rnd
    if mask.any():
        return
    where = f"{season} round {rnd}" if rnd is not None else f"season {season}"
    lines = [f"Model '{model}' ({path.name}) has no {task} predictions for {where}."]
    default_path = PROCESSED_DIR / MODEL_FILES[task]["avg"]
    if default_path.exists():
        base = pd.read_csv(default_path, usecols=["season", "round"])
        bmask = base["season"] == season
        if rnd is not None:
            bmask &= base["round"] == rnd
        if bmask.any():
            lines.append(f"The default model ({default_path.name}) does cover it, so "
                         f"{path.name} is stale: rerun {GATED_MODELS[model]}.")
        else:
            lines.append(f"The default model ({default_path.name}) does not cover it either.")
    lines.append(f"No fallback is applied for '{model}'; pass another --model explicitly if you want one.")
    raise SystemExit("\n".join(lines))


def list_recent(df: pd.DataFrame, n: int, model: str, source: str):
    rounds = (df[["season", "round", "event_name"]]
              .drop_duplicates()
              .sort_values(["season", "round"])
              .tail(n))
    print(f"\nMost recent {len(rounds)} rounds with predictions  [model={model}, source: {source}]:")
    print(rounds.to_string(index=False))


def show_round(df: pd.DataFrame, season: int, rnd: int, task: str, model: str, source: str):
    sub = df[(df["season"] == season) & (df["round"] == rnd)].copy()
    if sub.empty:
        print(f"No predictions for {task} {season} round {rnd}.")
        return

    # canonical pairs (driver_a < driver_b alphabetical)
    sub = sub[sub["driver_a"] < sub["driver_b"]].copy()
    sub = sub.sort_values("team").reset_index(drop=True)

    event = sub["event_name"].iloc[0]
    print(f"\n{'=' * 70}")
    print(f" {task.upper()}  {season} R{rnd}  {event}   model={model}")
    print(f" source: {source}")
    if model in MODEL_NOTES:
        print(f" note:   {MODEL_NOTES[model]}")
    print(f"{'=' * 70}")
    print(f"{'team':<22} {'A':<5} {'B':<5} {'P(A>B)':>8}  {'pick':>5}  {'truth':>6}  {'hit':>4}")
    print("-" * 70)

    has_truth = "y" in sub.columns and sub["y"].notna().any()
    hits, total = 0, 0
    for _, r in sub.iterrows():
        p = float(r["pred_prob"])
        pick = r["driver_a"] if p >= 0.5 else r["driver_b"]
        truth_col = "?"
        hit = "?"
        if has_truth and pd.notna(r.get("y")):
            true_a_won = int(r["y"]) == 1
            truth_col = r["driver_a"] if true_a_won else r["driver_b"]
            hit = "Y" if (pick == truth_col) else "N"
            if pick == truth_col:
                hits += 1
            total += 1
        print(f"{r['team']:<22} {r['driver_a']:<5} {r['driver_b']:<5} {p:>8.3f}  {pick:>5}  {truth_col:>6}  {hit:>4}")

    if has_truth and total > 0:
        print("-" * 70)
        print(f"  Hit rate this event: {hits}/{total} = {hits/total:.1%}")

    print(f"\n  N team-pairs: {len(sub)}")


def show_grid(season: int, rnd: int):
    path = PROCESSED_DIR / "grid_predictions.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing. Run scripts/47_grid_prediction.py first.")
    df = pd.read_csv(path)
    sub = df[(df["season"] == season) & (df["round"] == rnd)].copy()
    if sub.empty:
        print(f"No grid predictions for {season} round {rnd}.")
        return

    sub = sub.sort_values("pred_rank").reset_index(drop=True)
    event = sub["event_name"].iloc[0]
    has_truth = sub["finish_position"].notna().any()

    print(f"\n{'=' * 68}")
    print(f" GRID  {season} R{rnd}  {event}")
    print(f"{'=' * 68}")
    print(f"{'pred':>4}  {'driver':<6} {'team':<22} {'truth':>5}  {'err':>4}")
    print("-" * 68)

    winner_hit = False
    podium_hit = 0
    for _, r in sub.iterrows():
        pred_rank = int(r["pred_rank"])
        actual = int(r["finish_position"]) if pd.notna(r.get("finish_position")) else None
        err = (actual - pred_rank) if actual is not None else None
        truth_str = str(actual) if actual is not None else "?"
        err_str = f"{err:+d}" if err is not None else " ?"
        print(f"{pred_rank:>4}  {r['driver']:<6} {r['team']:<22} {truth_str:>5}  {err_str:>4}")
        if actual is not None:
            if pred_rank == 1 and actual == 1:
                winner_hit = True
            if pred_rank <= 3 and actual <= 3:
                podium_hit += 1

    if has_truth:
        print("-" * 68)
        print(f"  Winner pick {'CORRECT' if winner_hit else 'MISS'}, "
              f"podium overlap {podium_hit}/3")


def main():
    args = parse_args()

    if args.task == "grid":
        if args.round is None:
            print("Use 'race' or 'quali' to list recent rounds.")
            return
        show_grid(args.season, args.round)
        return

    df, path = load(args.task, args.model)
    source = describe_source(path)
    if args.model in GATED_MODELS:
        require_coverage(df, args.task, args.model, path, args.season, args.round)
    if args.round is None:
        sub = df[df["season"] == args.season]
        list_recent(sub if not sub.empty else df, args.last, args.model, source)
        return
    show_round(df, args.season, args.round, args.task, args.model, source)


if __name__ == "__main__":
    main()
