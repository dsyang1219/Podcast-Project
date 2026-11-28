# Pairwise position scaling with Senate anchors: sandbox run

Model `gpt-5.4-mini-2026-03-17`; 23,640 comparisons ({'show-show': 12120, 'show-anchor': 7272, 'anchor-anchor': 4248}); periods {'P1': (2019, 2021), 'P2': (2024, 2026)}; 30 passages and 20 show matchups + 12 anchor matchups per show per period; 12 anchor-anchor matchups per senator; both orderings. Anchors: Senate floor-speech passages (Congressional Record via govinfo) from {'P1': 91, 'P2': 86} senators (P1/P2), with DW-NOMINATE first-dimension scores (Voteview). The latent scale of each period is mapped onto NOMINATE units through the anchors, which bridges the periods.

- Test-retest: 12,120 show-show comparisons were re-run on identical passage pairs (new prompt header, fresh calls); the verdict agrees with the pilot's in 81.0%.

- Order consistency (verdict unchanged when A/B are swapped): 73.7% of 11,820 matchups; tie rate 4.3%.

**Monotonicity against the 7-point labels of the two passages** (P(A judged further right) by the gap in 7-point codes, A minus B; a working scale rises left to right):

| gap | P(A right) | n |
|---|---|---|
| -4 | 0.15 | 820 |
| -3 | 0.28 | 1567 |
| -2 | 0.36 | 1055 |
| -1 | 0.43 | 1050 |
| +0 | 0.56 | 2695 |
| +1 | 0.69 | 1041 |
| +2 | 0.75 | 1044 |
| +3 | 0.82 | 1551 |
| +4 | 0.92 | 826 |

## Period P1: anchors (91 senators: 39 D, 50 R, 2 I)

- Anchor θ vs DW-NOMINATE dim 1: Spearman 0.78, Pearson 0.79; party means θ (show-SD units) D -0.78, R +1.15; senators inside the other party's range: 32.
- Split-half recovery of NOMINATE (map fitted on half the senators, applied to the other half, 200 splits): Spearman 0.77 (sd 0.04), RMSE 0.36 NOMINATE units (anchor NOMINATE SD 0.45).
- Map: θ = -0.12 + 1.85 × NOMINATE; one show-SD of θ = 0.45 NOMINATE units. Shows placed on the NOMINATE scale: median -0.07, IQR -0.29 to +0.31; 6 shows left of the most liberal senator (-0.56), 3 right of the most conservative (+0.94).

Anchors most left / most right (θ in show-SD units, NOMINATE in brackets):
Sen. DUCKWORTH, Tammy (D-IL) (-2.51 [-0.35]), Sen. MURRAY, Patty (D-WA) (-1.94 [-0.36]), Sen. HIRONO, Mazie (D-HI) (-1.82 [-0.51]), Sen. CASEY, Robert (Bob), Jr. (D-PA) (-1.73 [-0.31])

Sen. TUBERVILLE, Thomas Hawley (Tommy) (R-AL) (+3.88 [+0.94]), Sen. PERDUE, David Alfred, Jr. (R-GA) (+3.51 [+0.56]), Sen. LOEFFLER, Kelly (R-GA) (+2.54 [+0.56]), Sen. CRAMER, Kevin (R-ND) (+2.52 [+0.40])

## Period P1 (2019–2021): 99 shows

- Bootstrap SE of θ: median 0.22 (θ SD 0.84); reliability (1 − median SE²/var) ≈ 0.93.
- vs current direction score `side` (n=99): Spearman 0.79, Pearson 0.81.
- |position| vs one-sidedness `inten` (n=99): Spearman 0.42 (should be well below 1 if position ≠ emphasis).
- vs hosts' DIME CFscore (n=58): Spearman 0.53.
- Known groups: mean z for L shows -0.45 (n=72), R shows +1.21 (n=27); shows on the wrong side of 0: 16.
- Brookings matched shows (n=17): mean z by Brookings label {'Moderate': -0.25, 'More Conservative': 0.81, 'More Liberal': -0.53}.

Most left / most right (z):
Rev Left Radio (-2.35), The Dig (-2.25), Deadline: White House (-1.82), Impolitic with John Heilemann (-1.39), The Intercept Briefing (-1.28)

Renegade Talk Radio (+3.01), The Arena (+2.36), Timothy Gordon Rules for Retrogrades Podcast (+2.30), Brian Kilmeade Show (+1.84), The Breitbart News Daily Podcast (+1.82)

## Period P2: anchors (86 senators: 42 D, 42 R, 2 I)

- Anchor θ vs DW-NOMINATE dim 1: Spearman 0.79, Pearson 0.80; party means θ (show-SD units) D -0.67, R +1.79; senators inside the other party's range: 37.
- Split-half recovery of NOMINATE (map fitted on half the senators, applied to the other half, 200 splits): Spearman 0.77 (sd 0.04), RMSE 0.36 NOMINATE units (anchor NOMINATE SD 0.48).
- Map: θ = +0.11 + 1.95 × NOMINATE; one show-SD of θ = 0.38 NOMINATE units. Shows placed on the NOMINATE scale: median -0.14, IQR -0.38 to +0.12; 8 shows left of the most liberal senator (-0.74), 0 right of the most conservative (+0.94).

Anchors most left / most right (θ in show-SD units, NOMINATE in brackets):
Sen. HIRONO, Mazie (D-HI) (-2.33 [-0.51]), Sen. SANDERS, Bernard (I-VT) (-2.22 [-0.55]), Sen. CARDIN, Benjamin Louis (D-MD) (-2.10 [-0.32]), Sen. HICKENLOOPER, John Wright (D-CO) (-1.85 [-0.30])

Sen. HYDE-SMITH, Cindy (R-MS) (+5.67 [+0.45]), Sen. YOUNG, Todd (R-IN) (+4.62 [+0.44]), Sen. LUMMIS, Cynthia M. (R-WY) (+3.84 [+0.68]), Sen. DAINES, Steve (R-MT) (+3.24 [+0.59])

## Period P2 (2024–2026): 204 shows

- Bootstrap SE of θ: median 0.22 (θ SD 0.74); reliability (1 − median SE²/var) ≈ 0.91.
- vs current direction score `side` (n=194): Spearman 0.79, Pearson 0.82.
- |position| vs one-sidedness `inten` (n=194): Spearman 0.41 (should be well below 1 if position ≠ emphasis).
- vs hosts' DIME CFscore (n=120): Spearman 0.47.
- Known groups: mean z for L shows -0.56 (n=125), R shows +1.01 (n=69); shows on the wrong side of 0: 27.
- Brookings matched shows (n=28): mean z by Brookings label {'Moderate': -0.76, 'More Conservative': 0.83, 'More Liberal': -0.53, 'Unknown': -1.96}.

Most left / most right (z):
Rev Left Radio (-2.09), The Dig (-2.01), THE WEEKEND SHOW (-1.96), The PoliticsGirl Podcast (-1.95), MOATS with George Galloway (-1.93)

Life, Liberty & Levin Podcast (+2.73), The 47 Morning Update with Ben Ferguson (+2.72), John Solomon Reports (+2.26), The Arena (+2.05), 10 Minute Drill (+1.96)

## Across periods

- Shows in both periods: 99; Spearman of within-period z, P1 vs P2: 0.68.
- Bridged through the anchors (NOMINATE units): Pearson 0.73; mean change P2 − P1 -0.156 (sd 0.31); 30 shows moved right, 69 left; mean |change| 0.27 vs median bootstrap SE in NOMINATE units 0.11.
- Largest moves: right NBC Nightly News with Tom Llamas (+0.78), Deadline: White House (+0.67), The 47 Morning Update with Ben Ferguson (+0.47); left Renegade Talk Radio (-1.21), MOATS with George Galloway (-0.84), The PoliticsGirl Podcast (-0.77).

API cost so far: $0.00 (this fit run only counts fit-time usage; see logs for scoring cost).
