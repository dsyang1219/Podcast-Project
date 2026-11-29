# Pairwise position scaling with a fixed Senate ruler: sandbox run

Variant `host`: show passages are host-only speech from the sandbox speaker layer (identified host voice, segment purity ≥ 0.8); 45 windows drawn per show per period, no politics pre-filter (passages without a stated position drop out at the breakdown step); rotating-presenter feeds and guest-hosted episodes excluded. Anchors, their breakdowns and the ruler-ruler verdicts are shared with the main run.

Model `gpt-5.4-mini-2026-03-17`; 26,780 comparisons in the fits ({'show-show': 11320, 'anchor-anchor': 8668, 'show-anchor': 6792}; ruler-ruler verdicts enter both periods). The 91 senators' 2019–2021 floor-speech passages are the single reference set: each period's shows are compared with the same ruler passages under one period-neutral prompt, so a shift between periods is a shift of the shows against a constant reference. Show-show verdicts are those of the anchored run. The ruler's DW-NOMINATE scores map each period's scale onto NOMINATE units.

- Order consistency (verdict unchanged when A/B are swapped): 60.4% of 11,223 matchups; tie rate 5.0%.

**Monotonicity against the 7-point labels of the two passages** (P(A judged further right) by the gap in 7-point codes, A minus B; a working scale rises left to right):

| gap | P(A right) | n |
|---|---|---|

## Period P1: ruler (91 senators: 39 D, 50 R, 2 I)

- Anchor θ vs DW-NOMINATE dim 1: Spearman 0.80, Pearson 0.81; party means θ (show-SD units) D -0.77, R +1.39; senators inside the other party's range: 58.
- Split-half recovery of NOMINATE (map fitted on half the senators, applied to the other half, 200 splits): Spearman 0.79 (sd 0.04), RMSE 0.33 NOMINATE units (anchor NOMINATE SD 0.45).
- Map: θ = -0.10 + 1.93 × NOMINATE; one show-SD of θ = 0.40 NOMINATE units. Shows placed on the NOMINATE scale: median -0.10, IQR -0.27 to +0.28; 10 shows left of the most liberal senator (-0.56), 0 right of the most conservative (+0.94).

Anchors most left / most right (θ in show-SD units, NOMINATE in brackets):
Sen. MURRAY, Patty (D-WA) (-2.61 [-0.36]), Sen. MARKEY, Edward John (D-MA) (-2.29 [-0.52]), Sen. HIRONO, Mazie (D-HI) (-2.23 [-0.51]), Sen. DUCKWORTH, Tammy (D-IL) (-1.91 [-0.35])

Sen. TUBERVILLE, Thomas Hawley (Tommy) (R-AL) (+4.58 [+0.94]), Sen. PERDUE, David Alfred, Jr. (R-GA) (+3.55 [+0.56]), Sen. LOEFFLER, Kelly (R-GA) (+3.19 [+0.56]), Sen. MCCONNELL, Addison Mitchell (Mitch) (R-KY) (+2.58 [+0.40])

## Period P1 (2019–2021): 88 shows

- Bootstrap SE of θ: median 0.22 (θ SD 0.77); reliability (1 − median SE²/var) ≈ 0.92.
- vs current direction score `side` (n=87): Spearman 0.83, Pearson 0.81.
- |position| vs one-sidedness `inten` (n=87): Spearman 0.48 (should be well below 1 if position ≠ emphasis).
- vs hosts' DIME CFscore (n=54): Spearman 0.55.
- Known groups: mean z for L shows -0.47 (n=62), R shows +1.09 (n=25); shows on the wrong side of 0: 16.
- Brookings matched shows (n=17): mean z by Brookings label {'Moderate': -0.38, 'More Conservative': 1.27, 'More Liberal': -0.38}.

Most left / most right (z):
Rev Left Radio (-2.44), Runaway Country with Alex Wagner (-2.42), Straight White American Jesus (-2.12), Unf*cking The Republic (-1.92), NBC Nightly News with Tom Llamas (-1.77)

The Great America Show (+2.33), 1556687660 (+1.85), Louder with Crowder (+1.80), Verdict with Ted Cruz (+1.77), The Ben Ferguson Podcast (+1.60)

## Period P2: ruler (91 senators: 39 D, 50 R, 2 I)

- Anchor θ vs DW-NOMINATE dim 1: Spearman 0.81, Pearson 0.81; party means θ (show-SD units) D -1.12, R +1.09; senators inside the other party's range: 57.
- Split-half recovery of NOMINATE (map fitted on half the senators, applied to the other half, 200 splits): Spearman 0.80 (sd 0.04), RMSE 0.33 NOMINATE units (anchor NOMINATE SD 0.45).
- Map: θ = -0.20 + 1.87 × NOMINATE; one show-SD of θ = 0.39 NOMINATE units. Shows placed on the NOMINATE scale: median +0.07, IQR -0.16 to +0.34; 6 shows left of the most liberal senator (-0.56), 4 right of the most conservative (+0.94).

Anchors most left / most right (θ in show-SD units, NOMINATE in brackets):
Sen. MURRAY, Patty (D-WA) (-3.18 [-0.36]), Sen. MARKEY, Edward John (D-MA) (-2.71 [-0.52]), Sen. DUCKWORTH, Tammy (D-IL) (-2.52 [-0.35]), Sen. DURBIN, Richard Joseph (D-IL) (-2.14 [-0.34])

Sen. TUBERVILLE, Thomas Hawley (Tommy) (R-AL) (+4.03 [+0.94]), Sen. PERDUE, David Alfred, Jr. (R-GA) (+3.08 [+0.56]), Sen. LOEFFLER, Kelly (R-GA) (+3.08 [+0.56]), Sen. ERNST, Joni (R-IA) (+2.61 [+0.54])

## Period P2 (2024–2026): 195 shows

- Bootstrap SE of θ: median 0.22 (θ SD 0.73); reliability (1 − median SE²/var) ≈ 0.91.
- vs current direction score `side` (n=174): Spearman 0.82, Pearson 0.81.
- |position| vs one-sidedness `inten` (n=174): Spearman 0.48 (should be well below 1 if position ≠ emphasis).
- vs hosts' DIME CFscore (n=109): Spearman 0.57.
- Known groups: mean z for L shows -0.51 (n=111), R shows +0.96 (n=63); shows on the wrong side of 0: 28.
- Brookings matched shows (n=28): mean z by Brookings label {'Moderate': -0.04, 'More Conservative': 0.89, 'More Liberal': -0.36, 'Unknown': -1.63}.

Most left / most right (z):
The Intercept Briefing (-3.81), Rev Left Radio (-2.89), NBC Nightly News with Tom Llamas (-2.54), Bad Faith (-2.02), The Joy Reid Show (-1.76)

The Great America Show (+2.52), Bannon`s War Room (+2.51), Fox Across America w/ Jimmy Failla (+2.35), Life, Liberty & Levin Podcast (+2.20), The Wright Report (+2.01)

## Across periods

- Shows in both periods: 85; Spearman of within-period z, P1 vs P2: 0.77.
- Ruler stability: the same 91 senators' passages fitted inside each period give positions with Spearman 0.98 (P1 fit vs P2 fit); their mean z (show-SD units) +0.43 in P1 vs +0.11 in P2, i.e. the show distribution sits closer to / right of the ruler in P2.
- Bridged through the anchors (NOMINATE units): Pearson 0.74; mean change P2 − P1 +0.117 (sd 0.29); 57 shows moved right, 28 left; mean |change| 0.22 vs median bootstrap SE in NOMINATE units 0.10.
- Largest moves: right Straight White American Jesus (+1.01), Runaway Country with Alex Wagner (+0.97), Fox Across America w/ Jimmy Failla (+0.90); left The Intercept Briefing (-1.09), 1556687660 (-0.41), Useful Idiots with Katie Halper and Aaron Maté (-0.40).

API cost so far: $0.00 (this fit run only counts fit-time usage; see logs for scoring cost).
