# D3 headline concentration diagnostic

`scripts/130_headline_concentration.py` reuses the headline pair builder and scoring rules in script 123. It ranks unordered held-out 2024–26 pair-seasons by signed net discordance, defined as Elo-only correct minus persistence-only correct. It retains identical rows for the two predictors and leaves their fitted ratings and predictions unchanged. Tied ranks are ordered by season and then by driver codes.

The console shows match coverage by season, the full baseline, and cumulative leave-outs for the top one, two and N pair-seasons. The default N is five. `data/processed/headline_concentration.csv` contains all cumulative cutoffs including the baseline, with both discordant counts, the accuracy gap, and exact two-sided McNemar p. The share denominator is the full held-out net advantage. Offsetting negative contributions can produce shares over 100%; a nonpositive full advantage leaves the share undefined. Selection uses these same outcomes, so the leave-out p-values are descriptive. The top-two rule recorded in the rebuild order is a strict majority.

Synthetic CLI and independent retained-row checks passed, including tied ranks, zero net advantage, shares over 100%, empty retained cohorts and exact McNemar. The live processed inputs were withheld while the rebuild was in flight. It was confirmed that no dated pre-R14 weekend/Speed Elo snapshot was saved, so the development test used synthetic data.

With the rebuild's completion notice and S1's fresh row-coverage check, run from the repo root in the canonical environment:

```text
python -B scripts/130_headline_concentration.py --top-n 5
```

For a frozen-input replay without writing the CSV, add `--input-dir <snapshot> --print-only`.

## R14 snapshot results — 2026-12-05

I ran 130 against `data/processed/_pre_season_snapshot` after the rebuild and audits were released. The independent headline reconstruction verified 593 identical eligible rows: 222 from 2024, 224 from 2025 and 147 from 2026. There were 67 Elo-only and 43 persistence-only correct predictions, for net +24.

| Cumulative removal | Net removed | Share of +24 | Retained rows | Elo minus persistence | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| None | 0 | 0.00% | 593 | +4.05 pp | 0.02785 |
| Top 1 | 5 | 20.83% | 575 | +3.30 pp | 0.07562 |
| Top 2 | 9 | 37.50% | 551 | +2.72 pp | 0.15482 |
| Top 5 | 19 | 79.17% | 484 | +1.03 pp | 0.64879 |

The first five groups are 2024 RIC–TSU (+5), 2024 ALO–STR (+4), 2024 HUL–MAG (+4), 2024 NOR–PIA (+4) and 2025 ALB–SAI (+2). ALO–STR, HUL–MAG and NOR–PIA tie for the second-largest group net. The lexical cutoff picks ALO–STR, and every second-place choice gives the same 9/24 share. The two largest pair-seasons do not account for a strict majority. The remaining advantage stays positive after the displayed leave-outs. The post-selection p-values describe sensitivity to removal on this sample.

I independently removed the ranked groups via keyed row masks and verified the retained counts, net removed, accuracy gap and exact p-value for all 39 cutoffs. The only data output was `data/processed/headline_concentration.csv`.
