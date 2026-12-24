# Does the measure move when the model changes?

Same sandbox passages, same extracted positions, same comparison pairs; only the judge model changes. Rubric arm: the production two-stage 7-point rubric (no context window), show-period mean over political passages. Pairwise arm: fixed-ruler design refitted per judge, positions in DW-NOMINATE units through the P1 ruler senators.

## Per judge

| judge | rubric: political | moderate | mean P2 (sd) | mean P1 (sd) | senators rho | D / R mean | pairwise: ties | order-consistent | mean P2 (sd) | mean P1 (sd) | median SE | senators rho P1 / P2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen_Qwen3-14B | 0.86 | 0.50 | 0.31 (0.62) | 0.11 (0.75) | 0.87 | -1.10 / 0.93 | 0.01 | 0.64 | 0.41 (0.41) | 0.13 (0.51) | 0.16 | 0.71 / 0.71 |
| Qwen_Qwen3-32B | 0.95 | 0.43 | 0.33 (0.75) | 0.16 (0.90) | 0.88 | -1.13 / 1.05 | 0.07 | 0.55 | 0.13 (0.55) | -0.03 (0.53) | 0.20 | 0.70 / 0.70 |
| gpt-4.1-mini-2025-04-14 | 0.92 | 0.57 | 0.22 (0.80) | -0.01 (0.89) | 0.88 | -1.25 / 1.04 | 0.08 | 0.69 | 0.22 (0.41) | 0.04 (0.45) | 0.13 | 0.78 / 0.77 |
| gpt-4o-mini-2024-07-18 | 0.95 | 0.37 | 0.28 (1.05) | -0.06 (1.19) | 0.85 | -1.38 / 1.35 | 0.00 | 0.77 | 0.09 (0.40) | -0.11 (0.45) | 0.13 | 0.79 / 0.78 |
| gpt-5.4-mini-2026-03-17 | 0.98 | 0.48 | -0.10 (0.99) | -0.19 (1.06) | 0.86 | -1.54 / 0.94 | 0.04 | 0.73 | 0.14 (0.41) | -0.01 (0.48) | 0.12 | 0.80 / 0.80 |

## Cross-judge agreement, rubric show means, P2 (Spearman over shows)

| | Qwen_Qwen3-14B | Qwen_Qwen3-32B | gpt-4.1-mini-2025-04-14 | gpt-4o-mini-2024-07-18 | gpt-5.4-mini-2026-03-17 |
|---|---|---|---|---|---|
| Qwen_Qwen3-14B | 1.00 | 0.88 | 0.84 | 0.84 | 0.81 |
| Qwen_Qwen3-32B | 0.88 | 1.00 | 0.88 | 0.89 | 0.88 |
| gpt-4.1-mini-2025-04-14 | 0.84 | 0.88 | 1.00 | 0.91 | 0.93 |
| gpt-4o-mini-2024-07-18 | 0.84 | 0.89 | 0.91 | 1.00 | 0.92 |
| gpt-5.4-mini-2026-03-17 | 0.81 | 0.88 | 0.93 | 0.92 | 1.00 |

Mean difference from gpt-5.4-mini-2026-03-17, P2, shows only (scale points; a level shift between judges is what an absolute scale cannot rule out):

- Qwen_Qwen3-14B: mean +0.408, sd of differences 0.561, mean |diff| 0.534, n 204
- Qwen_Qwen3-32B: mean +0.430, sd of differences 0.444, mean |diff| 0.489, n 204
- gpt-4.1-mini-2025-04-14: mean +0.312, sd of differences 0.345, mean |diff| 0.361, n 204
- gpt-4o-mini-2024-07-18: mean +0.380, sd of differences 0.356, mean |diff| 0.432, n 204

## Cross-judge agreement, anchored positions, P2 (Spearman over shows)

| | Qwen_Qwen3-14B | Qwen_Qwen3-32B | gpt-4.1-mini-2025-04-14 | gpt-4o-mini-2024-07-18 | gpt-5.4-mini-2026-03-17 |
|---|---|---|---|---|---|
| Qwen_Qwen3-14B | 1.00 | 0.82 | 0.83 | 0.81 | 0.77 |
| Qwen_Qwen3-32B | 0.82 | 1.00 | 0.84 | 0.80 | 0.79 |
| gpt-4.1-mini-2025-04-14 | 0.83 | 0.84 | 1.00 | 0.91 | 0.93 |
| gpt-4o-mini-2024-07-18 | 0.81 | 0.80 | 0.91 | 1.00 | 0.92 |
| gpt-5.4-mini-2026-03-17 | 0.77 | 0.79 | 0.93 | 0.92 | 1.00 |

Mean difference from gpt-5.4-mini-2026-03-17, P2, shows only (NOMINATE units; a level shift between judges is what an absolute scale cannot rule out):

- Qwen_Qwen3-14B: mean +0.264, sd of differences 0.261, mean |diff| 0.297, n 204
- Qwen_Qwen3-32B: mean -0.011, sd of differences 0.318, mean |diff| 0.248, n 204
- gpt-4.1-mini-2025-04-14: mean +0.082, sd of differences 0.153, mean |diff| 0.140, n 204
- gpt-4o-mini-2024-07-18: mean -0.054, sd of differences 0.159, mean |diff| 0.135, n 204

## The 2019-21 to 2024-26 shift under each judge (shows in both periods)

| judge | rubric mean change (sd) | n | anchored mean change in NOMINATE units (sd) | right / left | n |
|---|---|---|---|---|---|
| Qwen_Qwen3-14B | +0.141 (0.48) | 99 | +0.220 (0.38) | 70 / 29 | 99 |
| Qwen_Qwen3-32B | +0.101 (0.46) | 99 | +0.085 (0.42) | 54 / 45 | 99 |
| gpt-4.1-mini-2025-04-14 | +0.153 (0.38) | 99 | +0.151 (0.31) | 67 / 32 | 99 |
| gpt-4o-mini-2024-07-18 | +0.282 (0.53) | 99 | +0.162 (0.33) | 72 / 27 | 99 |
| gpt-5.4-mini-2026-03-17 | +0.064 (0.37) | 99 | +0.104 (0.32) | 61 / 38 | 99 |

## Full pipeline: positions extracted by the judge itself

Above, the extracted positions came from gpt-5.4-mini for every judge, so only the verdict step varied. Here each judge also redoes the extraction step (the production breakdown prompt) on every passage and anchor, and then judges the same planned pairs from its own extraction; pairs where its extraction found no position on one side are dropped, as in production.

| judge | pairs judged | ties | order-consistent | mean P2 (sd) | mean P1 (sd) | median SE | senators rho P1 / P2 | rho with fixed-extraction positions, P2 | shift P1->P2 (sd) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen_Qwen3-14B | 5,696 | 0.01 | 0.69 | -0.01 (2.68) | -0.30 (2.94) | 0.88 | 0.59 / 0.55 | 0.45 | +0.164 (3.45) |
| Qwen_Qwen3-32B | 5,032 | 0.09 | 0.50 | 0.03 (0.91) | 0.19 (0.64) | 0.61 | 0.59 / 0.58 | 0.52 | -0.312 (0.91) |
| gpt-4.1-mini-2025-04-14 | 9,176 | 0.07 | 0.69 | 0.21 (1.05) | -0.06 (1.42) | 0.29 | 0.79 / 0.79 | 0.64 | +0.209 (1.33) |
| gpt-4o-mini-2024-07-18 | 20,228 | 0.00 | 0.75 | 0.03 (0.40) | -0.14 (0.45) | 0.15 | 0.75 / 0.74 | 0.85 | +0.151 (0.39) |
| gpt-5.4-mini-2026-03-17 | 20,834 | 0.04 | 0.74 | 0.17 (0.45) | 0.03 (0.47) | 0.14 | 0.78 / 0.78 | 0.92 | +0.124 (0.33) |

Cross-judge agreement with each judge's own extraction, P2 (Spearman over shows):

| | Qwen_Qwen3-14B | Qwen_Qwen3-32B | gpt-4.1-mini-2025-04-14 | gpt-4o-mini-2024-07-18 | gpt-5.4-mini-2026-03-17 |
|---|---|---|---|---|---|
| Qwen_Qwen3-14B | 1.00 | 0.41 | 0.44 | 0.40 | 0.30 |
| Qwen_Qwen3-32B | 0.41 | 1.00 | 0.56 | 0.52 | 0.54 |
| gpt-4.1-mini-2025-04-14 | 0.44 | 0.56 | 1.00 | 0.64 | 0.65 |
| gpt-4o-mini-2024-07-18 | 0.40 | 0.52 | 0.64 | 1.00 | 0.81 |
| gpt-5.4-mini-2026-03-17 | 0.30 | 0.54 | 0.65 | 0.81 | 1.00 |

Mean difference from gpt-5.4-mini-2026-03-17, P2 (NOMINATE units), each judge's own extraction:

- Qwen_Qwen3-14B: mean -0.193, sd of differences 2.645, mean |diff| 1.039, n 200
- Qwen_Qwen3-32B: mean -0.155, sd of differences 0.790, mean |diff| 0.516, n 198
- gpt-4.1-mini-2025-04-14: mean +0.025, sd of differences 0.940, mean |diff| 0.398, n 203
- gpt-4o-mini-2024-07-18: mean -0.145, sd of differences 0.253, mean |diff| 0.235, n 204

## Figure

figures/drift_experiment.png: per judge, the distribution of show scores in 2024-26 under the rubric (left) and under the anchored scale (middle), and the estimated 2019-21 to 2024-26 shift under each (right).
figures/drift_experiment_own.png: the same with each judge's own extraction (left), and the shift under the rubric, the anchored scale with fixed extraction and the anchored scale with the judge's own extraction (right).
