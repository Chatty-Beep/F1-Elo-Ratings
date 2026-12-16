# Recommendation: 2026 qualifying serving

Use `quali --model regime` when the task is to quote or size a 2026 teammate-qualifying probability. Do **not** use the project’s 2026 speed-Elo result as evidence for a directional betting edge.

The regime transform is a frozen, availability-gated probability recalibration of the existing `avg` qualifying probabilities. On the seven completed 2026 weekends (73 canonical teammate pairs), it lowers log loss from 0.727474 to 0.693882 (paired delta -0.033592) and Brier score from 0.264284 to 0.250368 (delta -0.013915). The whole-weekend bootstrap interval for log-loss delta is [-0.050875, -0.015942], so the observed improvement is consistent across the evaluated event blocks.

This is a probability recommendation, not a new pick recommendation. The shrinkage preserves the 0.5 decision boundary for every row, so accuracy is exactly unchanged by construction: 0.534247 for both models. Its driver-dyadic log-loss interval is [-0.100111, +0.017802] and includes zero; the present seven-event, 22-driver holdout does not establish portability across drivers. Treat `regime` as the best currently measured probability calibration, monitor it as more events arrive, and keep its named option and loud availability failure.

For a 2026 directional bet, do not claim support from speed Elo: its 72 eligible teammate calls are 54.17% accurate, not distinguishable from chance at this sample size. Regime may improve the probability used for price comparison or stake sizing, but it makes the same directional call and has not demonstrated a betting edge.

Evidence: `data/interim/regime_probability_audit_summary.csv`, rebuilt after the qualifying-tie repair by `scripts/126_regime_probability_audit.py`.
