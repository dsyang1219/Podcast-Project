# Pairwise position scaling with a fixed Senate ruler: sandbox run

Model `gpt-5.4-mini-2026-03-17`; 23,760 comparisons in the fits ({'show-show': 12120, 'show-anchor': 7272, 'anchor-anchor': 4368}; ruler-ruler verdicts enter both periods). The 91 senators' 2019–2021 floor-speech passages are the single reference set: each period's shows are compared with the same ruler passages under one period-neutral prompt, so a shift between periods is a shift of the shows against a constant reference. Show-show verdicts are those of the anchored run. The ruler's DW-NOMINATE scores map each period's scale onto NOMINATE units.

- Order consistency (verdict unchanged when A/B are swapped): 66.6% of 10,788 matchups; tie rate 4.4%.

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

## Period P1: ruler (91 senators: 39 D, 50 R, 2 I)

- Anchor θ vs DW-NOMINATE dim 1: Spearman 0.79, Pearson 0.80; party means θ (show-SD units) D -0.67, R +1.17; senators inside the other party's range: 46.
- Split-half recovery of NOMINATE (map fitted on half the senators, applied to the other half, 200 splits): Spearman 0.78 (sd 0.04), RMSE 0.35 NOMINATE units (anchor NOMINATE SD 0.45).
- Map: θ = -0.09 + 1.75 × NOMINATE; one show-SD of θ = 0.48 NOMINATE units. Shows placed on the NOMINATE scale: median -0.10, IQR -0.36 to +0.27; 9 shows left of the most liberal senator (-0.56), 3 right of the most conservative (+0.94).

Anchors most left / most right (θ in show-SD units, NOMINATE in brackets):
Sen. DUCKWORTH, Tammy (D-IL) (-2.30 [-0.35]), Sen. MURRAY, Patty (D-WA) (-2.22 [-0.36]), Sen. BOOKER, Cory Anthony (D-NJ) (-1.45 [-0.56]), Sen. CASEY, Robert (Bob), Jr. (D-PA) (-1.41 [-0.31])

Sen. TUBERVILLE, Thomas Hawley (Tommy) (R-AL) (+3.94 [+0.94]), Sen. MCCONNELL, Addison Mitchell (Mitch) (R-KY) (+2.58 [+0.40]), Sen. LOEFFLER, Kelly (R-GA) (+2.56 [+0.56]), Sen. PERDUE, David Alfred, Jr. (R-GA) (+2.50 [+0.56])

## Period P1 (2019–2021): 99 shows

- Bootstrap SE of θ: median 0.22 (θ SD 0.83); reliability (1 − median SE²/var) ≈ 0.93.
- vs current direction score `side` (n=99): Spearman 0.77, Pearson 0.80.
- |position| vs one-sidedness `inten` (n=99): Spearman 0.40 (should be well below 1 if position ≠ emphasis).
- vs hosts' DIME CFscore (n=58): Spearman 0.55.
- Known groups: mean z for L shows -0.46 (n=72), R shows +1.22 (n=27); shows on the wrong side of 0: 16.
- Brookings matched shows (n=17): mean z by Brookings label {'Moderate': -0.37, 'More Conservative': 0.81, 'More Liberal': -0.5}.

Most left / most right (z):
The Dig (-2.27), Rev Left Radio (-2.08), Deadline: White House (-1.85), Impolitic with John Heilemann (-1.54), Runaway Country with Alex Wagner (-1.45)

Renegade Talk Radio (+3.00), The Arena (+2.39), Timothy Gordon Rules for Retrogrades Podcast (+2.32), The Breitbart News Daily Podcast (+1.93), Brian Kilmeade Show (+1.79)

## Period P2: ruler (91 senators: 39 D, 50 R, 2 I)

- Anchor θ vs DW-NOMINATE dim 1: Spearman 0.79, Pearson 0.79; party means θ (show-SD units) D -1.18, R +0.83; senators inside the other party's range: 48.
- Split-half recovery of NOMINATE (map fitted on half the senators, applied to the other half, 200 splits): Spearman 0.78 (sd 0.04), RMSE 0.36 NOMINATE units (anchor NOMINATE SD 0.45).
- Map: θ = -0.27 + 1.72 × NOMINATE; one show-SD of θ = 0.43 NOMINATE units. Shows placed on the NOMINATE scale: median +0.15, IQR -0.12 to +0.45; 9 shows left of the most liberal senator (-0.56), 12 right of the most conservative (+0.94).

Anchors most left / most right (θ in show-SD units, NOMINATE in brackets):
Sen. MURRAY, Patty (D-WA) (-3.01 [-0.36]), Sen. DUCKWORTH, Tammy (D-IL) (-2.81 [-0.35]), Sen. CASEY, Robert (Bob), Jr. (D-PA) (-2.62 [-0.31]), Sen. MARKEY, Edward John (D-MA) (-2.26 [-0.52])

Sen. MCCONNELL, Addison Mitchell (Mitch) (R-KY) (+3.00 [+0.40]), Sen. TUBERVILLE, Thomas Hawley (Tommy) (R-AL) (+2.79 [+0.94]), Sen. SCOTT, Richard Lynn (Rick) (R-FL) (+2.46 [+0.74]), Sen. LOEFFLER, Kelly (R-GA) (+2.46 [+0.56])

## Period P2 (2024–2026): 204 shows

- Bootstrap SE of θ: median 0.22 (θ SD 0.75); reliability (1 − median SE²/var) ≈ 0.92.
- vs current direction score `side` (n=194): Spearman 0.79, Pearson 0.81.
- |position| vs one-sidedness `inten` (n=194): Spearman 0.41 (should be well below 1 if position ≠ emphasis).
- vs hosts' DIME CFscore (n=120): Spearman 0.48.
- Known groups: mean z for L shows -0.54 (n=125), R shows +0.98 (n=69); shows on the wrong side of 0: 34.
- Brookings matched shows (n=28): mean z by Brookings label {'Moderate': -0.89, 'More Conservative': 0.85, 'More Liberal': -0.5, 'Unknown': -1.62}.

Most left / most right (z):
Rev Left Radio (-2.15), The PoliticsGirl Podcast (-2.15), The Dig (-2.07), What's The Plan? with Leah Greenberg and Ezra Levin (-2.02), Bad Faith (-1.96)

Life, Liberty & Levin Podcast (+3.12), The 47 Morning Update with Ben Ferguson (+2.43), X22 Report (+2.18), The Fox News Rundown (+2.02), Ruthless Podcast (+2.01)

## Across periods

- Shows in both periods: 99; Spearman of within-period z, P1 vs P2: 0.69.
- Ruler stability: the same 91 senators' passages fitted inside each period give positions with Spearman 0.97 (P1 fit vs P2 fit); their mean z (show-SD units) +0.35 in P1 vs -0.07 in P2, i.e. the show distribution sits closer to / right of the ruler in P2.
- Bridged through the anchors (NOMINATE units): Pearson 0.73; mean change P2 − P1 +0.149 (sd 0.33); 65 shows moved right, 34 left; mean |change| 0.29 vs median bootstrap SE in NOMINATE units 0.12.
- Largest moves: right NBC Nightly News with Tom Llamas (+1.21), The 47 Morning Update with Ben Ferguson (+0.83), Deadline: White House (+0.82); left Renegade Talk Radio (-0.76), The PoliticsGirl Podcast (-0.56), MOATS with George Galloway (-0.45).

API cost so far: $0.00 (this fit run only counts fit-time usage; see logs for scoring cost).
