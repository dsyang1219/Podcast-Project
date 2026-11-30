# Human check of the pairwise judge

200 pairs ({'show-show': 160, 'show-senator': 40}); coders see the extracted 'issue: stance' lines the LLM judged (raw passage available on click). LLM verdict = `A`/`B` when both orderings agreed, `undecided` otherwise (inconsistent or Tie). 'Decided' agreement drops pairs where either side said Tie/undecided.

| comparison | n | exact (3-way) | kappa | n decided | decided agreement |
|---|---|---|---|---|---|
| LLM vs dy | 199 | 0.48 | 0.24 | 129 | 0.74 |

**By kind and by fitted distance between the two shows (decided agreement with the LLM):**

| coder | show-show close | show-show middle | show-show far | show-senator | human Tie rate | LLM undecided rate |
|---|---|---|---|---|---|---|
| dy | 0.73 (n 26) | 0.76 (n 38) | 0.80 (n 46) | 0.58 (n 19) | 0.15 | 0.26 |

dy: human Tie rate when LLM undecided 0.21 vs when LLM decided 0.12; median seconds per pair 0.

**dy: pairs decided opposite to the LLM (33):** h007 (The Bob Cesca Show | Politics Podcast, News & Commentary vs ChinaTalk); h008 (Candace vs Brian Tyler Cohen); h011 (Runaway Country with Alex Wagner vs ChinaTalk); h013 (John Solomon Reports vs The Benny Show); h022 (Liberty Lockdown vs The New Yorker Radio Hour); h025 (Straight White American Jesus vs #SistersInLaw); h032 (Pod Force One vs Fox Across America w/ Jimmy Failla); h033 (Head in the Office vs The New Yorker Radio Hour); h047 (Breaking Points with Krystal and Saagar vs Sen. MANCHIN, Joe, III (D-WV)); h048 (The Hugh Hewitt Show: Highly Concentrated vs Pod Save the World); h059 (Timcast News vs Breaking Points with Krystal and Saagar); h066 (Sen. MURRAY, Patty (D-WA) vs Human Events Daily with Jack Posobiec); h077 (The Political Scene | The New Yorker vs Talking Feds); h079 (Fox Across America w/ Jimmy Failla vs #SistersInLaw); h089 (The Tony Kinnett Cast vs Talkin‘ Politics & Religion Without Killin‘ Each Other); h095 (What's The Plan? with Leah Greenberg and Ezra Levin vs Sen. ROSEN, Jacklyn Sheryl (D-NV)); h099 (The Political Orphanage vs Liberty Lockdown); h112 (The PoliticsGirl Podcast vs The Mona Charen Show); h113 (Making the Argument with Nick Freitas vs ChinaTalk); h118 (The Damage Report with John Iadarola vs Radio Atlantic); h120 (The Bob Cesca Show | Politics Podcast, News & Commentary vs Ruthless Podcast); h122 (GZERO World with Ian Bremmer vs Radio Atlantic); h134 (Sen. HYDE-SMITH, Cindy (R-MS) vs Best of the Left - Leftist Perspectives on Progressive Politics, News, Culture, Economics and Democracy); h144 (Human Events Daily with Jack Posobiec vs Impolitic with John Heilemann); h150 (Sen. WYDEN, Ronald Lee (D-OR) vs The Kyle Seraphin Show); h154 (Mark Kaye Saves The Republic vs The Fox News Rundown); h161 (Sen. THUNE, John (R-SD) vs Bad Faith); h174 (UNGOVERNED vs Lectures in History); h176 (Politics Chat vs Sen. HEINRICH, Martin (D-NM)); h178 (Political Gabfest vs Glenn Diesen - Greater Eurasia Podcast); h179 (Mark Kaye Saves The Republic vs Sen. WYDEN, Ronald Lee (D-OR)); h183 (The Hugh Hewitt Show: Highly Concentrated vs The Arena); h184 (Amarica's Constitution vs Fox Across America w/ Jimmy Failla)

## Addendum (29 Nov 2026, first coder, 199 of 200 pairs)

- Decided agreement with the pilot judge (gpt-5.4-mini) 0.74 on 129 pairs both decided; 3-way exact 0.48 because the LLM is undecided (inconsistent across orderings or Tie) on 26% of pairs while the coder said Tie on 15%. The LLM's own test-retest on identical pairs is 0.81 and its order consistency 0.73, so it agrees with the coder about as often as with itself.
- Agreement rises with the fitted distance between the shows: 0.73 (close tercile), 0.76 (middle), 0.80 (far). Podcast-vs-senator pairs are lower, 0.58 on 19 decided pairs: Senate floor positions are often local or procedural and hard to place against podcast speech.
- Agreement does not depend on how many positions were extracted (0.71–0.76 across 1 to 6+ lines) and is similar for same-side pairs (0.75, two liberal or two conservative shows) and opposite-side pairs (0.80).
- On the P2 podcast pairs the coder decided (85), the variant judges agree with the coder: gpt-5.4 0.91 (n 45; it ties the rest), terse prompt 0.85 (n 72), pilot prompt 0.81 (n 67), raw passages 0.76 (n 55), LEFT-asking prompt 0.73 (n 63). The larger model is closest to the human where it commits.
- The 33 opposite decisions (list above; position lists in the key file) are mostly pairs where both lists sit on the same side with thin or orthogonal content (e.g. pro-vaccine vs pro-LGBTQ-rights; libertarian strategy vs UFO transparency), i.e. pairs where "further right" is poorly defined rather than pairs where one judge is plainly wrong.
- Open: a second coder (or a self-retest of ~40 pairs) is needed for the human-human baseline that puts 0.74 in context. The coder saw the extracted position lists with the passage one click away; the first two paragraph-only trial answers are set aside in trial_dy_rawview.csv.
