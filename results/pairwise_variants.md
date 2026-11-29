# Pairwise scale: robustness to judge model and prompt wording

Same matchups as the pilot (P2, 8,160 comparisons = 4,080 show-show matchups × both orderings, 204 shows), same extracted positions (except `raw`, which judges the passages themselves). Only the judge changes. Bradley-Terry fit per variant; ties count half. Agreement with the pilot is computed on matchups that both judges decided consistently across the two orderings.

| variant | judge | prompt | order-consistent | ties | agree w/ pilot (matchups) | Spearman θ vs pilot | mean abs Δz | reliability | vs side | vs DIME | wrong side |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | gpt-5.4-mini-2026-03-17 | base | 0.72 | 0.05 | 1.00 (n 2921) | 1.00 | 0.00 | 0.89 | 0.76 | 0.48 | 32/204 |
| nano | gpt-5.4-nano-2026-03-17 | base | 0.09 | 0.74 | 0.89 (n 305) | 0.54 | 0.70 | 0.69 | 0.42 | 0.30 | 69/204 |
| gpt54 | gpt-5.4-2026-03-05 | base | 0.48 | 0.42 | 0.99 (n 1764) | 0.93 | 0.29 | 0.93 | 0.78 | 0.48 | 25/204 |
| left | gpt-5.4-mini-2026-03-17 | left | 0.73 | 0.07 | 0.91 (n 2283) | 0.89 | 0.39 | 0.90 | 0.78 | 0.48 | 33/204 |
| terse | gpt-5.4-mini-2026-03-17 | terse | 0.80 | 0.01 | 0.96 (n 2525) | 0.93 | 0.27 | 0.89 | 0.77 | 0.47 | 31/204 |
| raw | gpt-5.4-mini-2026-03-17 | raw | 0.67 | 0.09 | 0.87 (n 2112) | 0.86 | 0.40 | 0.91 | 0.80 | 0.54 | 27/204 |

Variants: `base` = the pilot itself (verdicts copied from comparisons.jsonl, no new calls); `nano` = smaller OpenAI model, pilot prompt; `gpt54` = larger OpenAI model, pilot prompt; `left` = pilot model; asks who is further LEFT, answers recoded; `terse` = pilot model; short prompt, no 'based only on these stated positions' framing, no period anchoring; `raw` = pilot model; judges the raw passages, no extraction step.

**Matchup-level agreement between judges** (share of matchups decided the same way, among matchups both decided consistently):

| | base | nano | gpt54 | left | terse | raw |
|---|---|---|---|---|---|---|
| base | 1.00 | 0.89 | 0.99 | 0.91 | 0.96 | 0.87 |
| nano | 0.89 | 1.00 | 0.89 | 0.80 | 0.88 | 0.84 |
| gpt54 | 0.99 | 0.89 | 1.00 | 0.95 | 0.98 | 0.91 |
| left | 0.91 | 0.80 | 0.95 | 1.00 | 0.88 | 0.81 |
| terse | 0.96 | 0.88 | 0.98 | 0.88 | 1.00 | 0.85 |
| raw | 0.87 | 0.84 | 0.91 | 0.81 | 0.85 | 1.00 |

**Spearman correlation of show positions (θ) between judges:**

| | base | nano | gpt54 | left | terse | raw |
|---|---|---|---|---|---|---|
| base | 1.00 | 0.54 | 0.93 | 0.89 | 0.93 | 0.86 |
| nano | 0.54 | 1.00 | 0.54 | 0.50 | 0.55 | 0.46 |
| gpt54 | 0.93 | 0.54 | 1.00 | 0.88 | 0.94 | 0.86 |
| left | 0.89 | 0.50 | 0.88 | 1.00 | 0.88 | 0.79 |
| terse | 0.93 | 0.55 | 0.94 | 0.88 | 1.00 | 0.84 |
| raw | 0.86 | 0.46 | 0.86 | 0.79 | 0.84 | 1.00 |

Shows whose z moves most under any variant (max |Δz| vs pilot): Maiden Mother Matriarch with Louise Perry (2.31), The Tony Kinnett Cast (2.18), The PoliticsGirl Podcast (2.14), Antiwar News With Dave DeCamp (2.14), X22 Report (2.04), Face the Nation with Margaret Brennan (2.03), On the Media (2.03), The Skepticrat (1.96).
