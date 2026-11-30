# Human check of the pairwise judge

200 pairs ({'show-show': 160, 'show-senator': 40}); coders see the extracted 'issue: stance' lines the LLM judged (raw passage available on click). LLM verdict = `A`/`B` when both orderings agreed, `undecided` otherwise (inconsistent or Tie). 'Decided' agreement drops pairs where either side said Tie/undecided.

| comparison | n | exact (3-way) | kappa | n decided | decided agreement |
|---|---|---|---|---|---|
| dy vs dy_retest | 199 | 0.58 | 0.36 | 123 | 0.85 |
| LLM vs dy | 199 | 0.51 | 0.28 | 129 | 0.78 |
| LLM vs dy_retest | 200 | 0.46 | 0.27 | 110 | 0.84 |

**By kind and by fitted distance between the two shows (decided agreement with the LLM):**

| coder | show-show close | show-show middle | show-show far | show-senator | human Tie rate | LLM undecided rate |
|---|---|---|---|---|---|---|
| dy | 0.73 (n 26) | 0.71 (n 38) | 0.87 (n 46) | 0.79 (n 19) | 0.15 | 0.26 |
| dy_retest | 0.87 (n 23) | 0.72 (n 32) | 0.90 (n 40) | 0.87 (n 15) | 0.29 | 0.27 |

dy: human Tie rate when LLM undecided 0.21 vs when LLM decided 0.12; median seconds per pair 0.

dy_retest: human Tie rate when LLM undecided 0.42 vs when LLM decided 0.25; median seconds per pair 10.

Pairs all three decided (n 100): humans agree with each other 0.88; LLM agrees with dy 0.82, with dy_retest 0.84; where the two humans agree (n 88), LLM matches them 0.88.

**dy: pairs decided opposite to the LLM (28):** h007 (The Bob Cesca Show | Politics Podcast, News & Commentary vs ChinaTalk); h008 (Candace vs Brian Tyler Cohen); h011 (Runaway Country with Alex Wagner vs ChinaTalk); h013 (John Solomon Reports vs The Benny Show); h022 (Liberty Lockdown vs The New Yorker Radio Hour); h025 (Straight White American Jesus vs #SistersInLaw); h032 (Pod Force One vs Fox Across America w/ Jimmy Failla); h047 (Breaking Points with Krystal and Saagar vs Sen. MANCHIN, Joe, III (D-WV)); h048 (The Hugh Hewitt Show: Highly Concentrated vs Pod Save the World); h059 (Timcast News vs Breaking Points with Krystal and Saagar); h077 (The Political Scene | The New Yorker vs Talking Feds); h079 (Fox Across America w/ Jimmy Failla vs #SistersInLaw); h095 (What's The Plan? with Leah Greenberg and Ezra Levin vs Sen. ROSEN, Jacklyn Sheryl (D-NV)); h099 (The Political Orphanage vs Liberty Lockdown); h103 (The Skepticrat vs The President’s Inbox); h112 (The PoliticsGirl Podcast vs The Mona Charen Show); h118 (The Damage Report with John Iadarola vs Radio Atlantic); h122 (GZERO World with Ian Bremmer vs Radio Atlantic); h131 (The Benny Show vs MOATS with George Galloway); h144 (Human Events Daily with Jack Posobiec vs Impolitic with John Heilemann); h154 (Mark Kaye Saves The Republic vs The Fox News Rundown); h174 (UNGOVERNED vs Lectures in History); h176 (Politics Chat vs Sen. HEINRICH, Martin (D-NM)); h178 (Political Gabfest vs Glenn Diesen - Greater Eurasia Podcast); h179 (Mark Kaye Saves The Republic vs Sen. WYDEN, Ronald Lee (D-OR)); h183 (The Hugh Hewitt Show: Highly Concentrated vs The Arena); h186 (Ruthless Podcast vs The Fox News Rundown); h190 (Unf*cking The Republic vs Politically Georgia)

**dy_retest: pairs decided opposite to the LLM (18):** h007 (The Bob Cesca Show | Politics Podcast, News & Commentary vs ChinaTalk); h013 (John Solomon Reports vs The Benny Show); h026 (Washington Today vs Sidebar with Katie Phang); h045 (Slate News vs Seattle Nice); h048 (The Hugh Hewitt Show: Highly Concentrated vs Pod Save the World); h059 (Timcast News vs Breaking Points with Krystal and Saagar); h077 (The Political Scene | The New Yorker vs Talking Feds); h096 (TRUE ANON TRUTH FEED vs Sen. JOHNSON, Ron (R-WI)); h108 (John Solomon Reports vs It's A Numbers Game with Ryan Girdusky); h112 (The PoliticsGirl Podcast vs The Mona Charen Show); h116 (Sen. RUBIO, Marco (R-FL) vs Week In Review); h122 (GZERO World with Ian Bremmer vs Radio Atlantic); h125 (Renegade Talk Radio vs The Hugh Hewitt Show: Highly Concentrated); h131 (The Benny Show vs MOATS with George Galloway); h135 (On the Media vs The Beat with Ari Melber); h174 (UNGOVERNED vs Lectures in History); h183 (The Hugh Hewitt Show: Highly Concentrated vs The Arena); h190 (Unf*cking The Republic vs Politically Georgia)

## Addendum (30 Nov 2026): one coder, two passes

Coder `dy` judged 199 pairs on 29 Nov; `dy_retest` is the same coder the same day, pairs in a different order with A/B swapped on screen (answers stored in the original frame). A same-day retest overstates human consistency (some pairs are remembered), so the human-human numbers below are an upper bound on what a second coder would give.

Correction: the first scoring (committed earlier that day) expressed the LLM verdict relative to whichever row of a pair was written first, which flipped the stored verdict on 16 of 200 pairs; the key file is rebuilt from chunk ids and the displayed pairs are unchanged. Figures here are the corrected ones.

- Decided agreement: coder with herself 0.85 (n 123); LLM with pass 1 0.78 (n 129), with pass 2 0.84 (n 110).
- On the 100 pairs all three decided: coder with herself 0.88; LLM with pass 1 0.82, pass 2 0.84; on the 88 pairs where the coder was consistent, the LLM matches her 0.88. The judge agrees with a consistent human as often as the human agrees with herself.
- Agreement rises with the fitted distance between the shows: 0.73–0.87 (close), 0.71–0.72 (middle), 0.87–0.90 (far); podcast-vs-senator 0.79–0.87.
- Abstention differs: coder Tie rate 0.15 (pass 1) and 0.29 (pass 2); LLM undecided (Tie or inconsistent across orderings) 0.26. The coder tied more where the LLM was undecided (0.21/0.42 vs 0.12/0.25). Three-way kappa is 0.27–0.28 for LLM-human and 0.36 for human-human; the low values come from the Tie rows, not from opposite calls.
- Variant judges against the coder on the P2 podcast pairs she decided (both passes): gpt-5.4 0.91/0.88 (n 45/42, ties the rest), terse prompt 0.82/0.82, pilot 0.81/0.82, raw passages 0.78/0.78, LEFT-asking prompt 0.75/0.75.
- Stable disagreements (coder consistent, LLM opposite in both orderings), 11 of 88: h007, h013, h048, h059, h077, h112, h122, h131, h174, h183, h190. Reading them: both lists on the same side with thin or unrelated content (Iran hawkishness vs Christian revival; AM-radio bill vs restraint on missile parades; two conservative shows on the ICC vs California), i.e. pairs where "further right" is not well defined. No other judge variant reverses them; gpt-5.4 mostly declines to decide them.
- Still open: an independent second coder for a true human-human baseline; the one skipped pair (h146).
