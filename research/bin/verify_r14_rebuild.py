"""Post-rebuild verification after extending 2026 from R7 to R14.

Answers, in order:
 1. SILENT-DROP TEST: did rounds 8-14 actually reach the downstream artifacts?
    A pipeline can exit 0 while quietly ignoring new rounds; a green run is not
    evidence. This checks presence, not exit codes.
 2. Did the 2026 numbers that were stuck at n=72 move?
 3. Did identifiable cross-team first meetings move off 20 (bar is 64)?
"""
import pandas as pd
from pathlib import Path

P = Path("data/processed")
NEW = list(range(8, 15))


def section(t):
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


section("1. SILENT-DROP TEST — are rounds 8-14 in the downstream artifacts?")
targets = [
    "weekend_driver_table.csv",
    "avg_quali_best_preds.csv",
    "regime_quali_best_preds.csv",
    "avg_race_best_preds.csv",
]
for name in targets:
    f = P / name
    if not f.exists():
        print(f"  {name:38s} MISSING")
        continue
    d = pd.read_csv(f)
    if "season" not in d.columns or "round" not in d.columns:
        print(f"  {name:38s} (no season/round columns)")
        continue
    r26 = sorted(d.loc[d.season == 2026, "round"].unique())
    missing = [r for r in NEW if r not in r26]
    flag = "OK " if not missing else "*** DROPPED " + str(missing)
    print(f"  {name:38s} 2026 rounds {min(r26) if r26 else '-'}-{max(r26) if r26 else '-'}"
          f"  n2026={int((d.season == 2026).sum()):5d}  {flag}")

section("2. 2026 teammate-quali: Elo vs the free persistence baseline")
try:
    wdt = pd.read_csv(P / "weekend_driver_table.csv")
    d = wdt[wdt.season == 2026]
    print(f"  2026 driver-event rows: {len(d)}  (was 154 at R7)")
    print(f"  2026 events:            {d['round'].nunique()}  (was 7)")
    print("\n  Full teammate-pair scoring is in scripts/123_headline_reproduction.py.")
    print("  Run it next; the 2026 slice is what changed.")
except Exception as e:
    print("  could not read:", e)

section("3. Cross-team first meetings — the hard blocker (bar = 64)")
print("  Previous: 65 first pairings total, only 20 identifiable at prediction time.")
print("  Seven new rounds add new team pairings. The audit script's (23, 12, 9)")
print("  triple is now frozen behind an --as-of cut (2026-09-23 fix), so it no")
print("  longer crashes on new data. Recount with:")
print("    scripts/cross_team_transfer_model_audit.py")
print("  (no args -> reports the current n / speed-Elo-hit / disconnected triple")
print("   against the full rebuilt data, does not assert)")
print("    scripts/cross_team_transfer_model_audit.py --as-of 2026:7")
print("  (reproduces the original frozen checkpoint exactly; still asserts 23/12/9)")
print("  A move off 20 identifiable first meetings is the single most")
print("  consequential number in this rebuild.")
