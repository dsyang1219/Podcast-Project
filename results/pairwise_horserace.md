# Horse race: pairwise position vs the Much-rubric direction score

Contenders: `much_prod` = Much rubric, production (all passages); `much_same` = Much rubric, same passages as pairwise; `pw` = pairwise, whole-show (NOMINATE units); `pw_host` = pairwise, host-only.
Criteria: hosts' DIME CFscore; Brookings partisan-leaning label (matched rows only); Kettering listeners (Y1+Y2 pooled maximal match, 1,284 listeners / 64 shows): party id on a 5-point scale (D -2 to R +2) and Republican-minus-Democratic favourability. Correlations are over the shows that have every contender in the row block, so each block compares like with like. Listener-level models are OLS with show-clustered SEs and standardised predictors; the joint model enters the pairwise position and a Much score together.

## Period P2

**DIME CFscore**

| contender | n shows | Spearman | Pearson |
|---|---|---|---|
| Much rubric, production (all passages) | 112 | 0.54 | 0.68 |
| Much rubric, same passages as pairwise | 112 | 0.53 | 0.66 |
| pairwise, whole-show (NOMINATE units) | 112 | 0.46 | 0.51 |
| pairwise, whole-show (NOMINATE units) (host-only show set) | 103 | 0.47 | 0.51 |
| pairwise, host-only (host-only show set) | 103 | 0.58 | 0.58 |

**Brookings label**

| contender | n shows | Spearman | Pearson |
|---|---|---|---|
| Much rubric, production (all passages) | 26 | 0.70 | 0.80 |
| Much rubric, same passages as pairwise | 26 | 0.65 | 0.78 |
| pairwise, whole-show (NOMINATE units) | 26 | 0.65 | 0.68 |
| pairwise, whole-show (NOMINATE units) (host-only show set) | 25 | 0.62 | 0.66 |
| pairwise, host-only (host-only show set) | 25 | 0.72 | 0.76 |

**listener party id (5-point)**

| model | listeners | shows | b (per SD) | t | b Much | t Much | R2 |
|---|---|---|---|---|---|---|---|
| Much rubric, production (all passages) | 508 | 53 | 1.02 | 17.7 |  |  | 0.461 |
| Much rubric, same passages as pairwise | 508 | 53 | 0.98 | 9.8 |  |  | 0.430 |
| pairwise, whole-show (NOMINATE units) | 508 | 53 | 0.78 | 3.6 |  |  | 0.274 |
| joint: pw + much_prod | 508 | 53 | 0.02 | 0.4 | 1.00 | 13.1 | 0.461 |
| joint: pw + much_same | 508 | 53 | -0.36 | -1.6 | 1.29 | 6.4 | 0.443 |

Show-level (shows with >= 3 listeners, mean outcome): Much rubric, production (all passages) Spearman 0.75 / Pearson 0.86 (n 25); Much rubric, same passages as pairwise Spearman 0.79 / Pearson 0.84 (n 25); pairwise, whole-show (NOMINATE units) Spearman 0.72 / Pearson 0.74 (n 25)

Host-only show set: Much rubric, production (all passages) b 1.03 t 17.8 R2 0.468; Much rubric, same passages as pairwise b 1.00 t 9.8 R2 0.440; pairwise, whole-show (NOMINATE units) b 0.79 t 3.6 R2 0.279; pairwise, host-only b 0.48 t 1.4 R2 0.100 (n 498 listeners / 50 shows); joint pw_host + much_prod: b -0.04 t -0.7 vs Much b 1.05 t 13.7.

**listener R-minus-D favourability**

| model | listeners | shows | b (per SD) | t | b Much | t Much | R2 |
|---|---|---|---|---|---|---|---|
| Much rubric, production (all passages) | 507 | 53 | 3.97 | 19.5 |  |  | 0.528 |
| Much rubric, same passages as pairwise | 507 | 53 | 3.82 | 11.0 |  |  | 0.489 |
| pairwise, whole-show (NOMINATE units) | 507 | 53 | 3.02 | 3.5 |  |  | 0.305 |
| joint: pw + much_prod | 507 | 53 | -0.02 | -0.1 | 3.99 | 15.3 | 0.528 |
| joint: pw + much_same | 507 | 53 | -1.55 | -1.8 | 5.19 | 6.5 | 0.507 |

Show-level (shows with >= 3 listeners, mean outcome): Much rubric, production (all passages) Spearman 0.79 / Pearson 0.89 (n 25); Much rubric, same passages as pairwise Spearman 0.81 / Pearson 0.87 (n 25); pairwise, whole-show (NOMINATE units) Spearman 0.66 / Pearson 0.76 (n 25)

Host-only show set: Much rubric, production (all passages) b 4.02 t 20.3 R2 0.537; Much rubric, same passages as pairwise b 3.89 t 11.3 R2 0.503; pairwise, whole-show (NOMINATE units) b 3.05 t 3.4 R2 0.309; pairwise, host-only b 2.08 t 1.6 R2 0.144 (n 497 listeners / 50 shows); joint pw_host + much_prod: b 0.12 t 0.7 vs Much b 3.96 t 17.1.

Between contenders (n 194): pw vs much_prod Spearman 0.79, pw vs much_same 0.82, much_prod vs much_same 0.97.

## Period P1

**DIME CFscore**

| contender | n shows | Spearman | Pearson |
|---|---|---|---|
| Much rubric, production (all passages) | 58 | 0.62 | 0.75 |
| Much rubric, same passages as pairwise | 58 | 0.57 | 0.70 |
| pairwise, whole-show (NOMINATE units) | 58 | 0.55 | 0.65 |
| pairwise, whole-show (NOMINATE units) (host-only show set) | 53 | 0.55 | 0.66 |
| pairwise, host-only (host-only show set) | 53 | 0.54 | 0.57 |

**Brookings label**

| contender | n shows | Spearman | Pearson |
|---|---|---|---|
| Much rubric, production (all passages) | 17 | 0.68 | 0.84 |
| Much rubric, same passages as pairwise | 17 | 0.63 | 0.78 |
| pairwise, whole-show (NOMINATE units) | 17 | 0.66 | 0.80 |
| pairwise, whole-show (NOMINATE units) (host-only show set) | 16 | 0.61 | 0.80 |
| pairwise, host-only (host-only show set) | 16 | 0.61 | 0.78 |

**listener party id (5-point)**

| model | listeners | shows | b (per SD) | t | b Much | t Much | R2 |
|---|---|---|---|---|---|---|---|
| Much rubric, production (all passages) | 410 | 27 | 1.00 | 17.3 |  |  | 0.464 |
| Much rubric, same passages as pairwise | 410 | 27 | 0.92 | 13.6 |  |  | 0.394 |
| pairwise, whole-show (NOMINATE units) | 410 | 27 | 0.78 | 2.9 |  |  | 0.279 |
| joint: pw + much_prod | 410 | 27 | 0.01 | 0.2 | 0.99 | 10.2 | 0.464 |
| joint: pw + much_same | 410 | 27 | 0.04 | 0.1 | 0.89 | 3.6 | 0.394 |

Show-level (shows with >= 3 listeners, mean outcome): Much rubric, production (all passages) Spearman 0.81 / Pearson 0.92 (n 14); Much rubric, same passages as pairwise Spearman 0.71 / Pearson 0.88 (n 14); pairwise, whole-show (NOMINATE units) Spearman 0.71 / Pearson 0.77 (n 14)

Host-only show set: Much rubric, production (all passages) b 1.00 t 17.2 R2 0.467; Much rubric, same passages as pairwise b 0.93 t 13.7 R2 0.399; pairwise, whole-show (NOMINATE units) b 0.78 t 2.9 R2 0.282; pairwise, host-only b 0.66 t 2.0 R2 0.204 (n 407 listeners / 25 shows); joint pw_host + much_prod: b -0.03 t -0.5 vs Much b 1.02 t 13.6.

**listener R-minus-D favourability**

| model | listeners | shows | b (per SD) | t | b Much | t Much | R2 |
|---|---|---|---|---|---|---|---|
| Much rubric, production (all passages) | 409 | 27 | 3.99 | 22.7 |  |  | 0.546 |
| Much rubric, same passages as pairwise | 409 | 27 | 3.80 | 18.1 |  |  | 0.495 |
| pairwise, whole-show (NOMINATE units) | 409 | 27 | 3.10 | 3.1 |  |  | 0.329 |
| joint: pw + much_prod | 409 | 27 | 0.08 | 0.2 | 3.93 | 11.0 | 0.546 |
| joint: pw + much_same | 409 | 27 | -0.16 | -0.1 | 3.93 | 4.9 | 0.495 |

Show-level (shows with >= 3 listeners, mean outcome): Much rubric, production (all passages) Spearman 0.88 / Pearson 0.95 (n 14); Much rubric, same passages as pairwise Spearman 0.85 / Pearson 0.92 (n 14); pairwise, whole-show (NOMINATE units) Spearman 0.72 / Pearson 0.82 (n 14)

Host-only show set: Much rubric, production (all passages) b 3.99 t 22.5 R2 0.547; Much rubric, same passages as pairwise b 3.81 t 18.3 R2 0.499; pairwise, whole-show (NOMINATE units) b 3.11 t 3.0 R2 0.331; pairwise, host-only b 2.74 t 2.1 R2 0.257 (n 406 listeners / 25 shows); joint pw_host + much_prod: b 0.09 t 0.4 vs Much b 3.94 t 15.1.

Between contenders (n 99): pw vs much_prod Spearman 0.77, pw vs much_same 0.78, much_prod vs much_same 0.96.

## Pooled (each measure averaged over the periods a show has)

**DIME CFscore**

| contender | n shows | Spearman | Pearson |
|---|---|---|---|
| Much rubric, production (all passages) | 112 | 0.54 | 0.68 |
| Much rubric, same passages as pairwise | 112 | 0.53 | 0.66 |
| pairwise, whole-show (NOMINATE units) | 112 | 0.48 | 0.54 |
| pairwise, whole-show (NOMINATE units) (host-only show set) | 104 | 0.48 | 0.53 |
| pairwise, host-only (host-only show set) | 104 | 0.54 | 0.57 |

**Brookings label**

| contender | n shows | Spearman | Pearson |
|---|---|---|---|
| Much rubric, production (all passages) | 26 | 0.70 | 0.80 |
| Much rubric, same passages as pairwise | 26 | 0.62 | 0.77 |
| pairwise, whole-show (NOMINATE units) | 26 | 0.64 | 0.70 |
| pairwise, whole-show (NOMINATE units) (host-only show set) | 25 | 0.61 | 0.69 |
| pairwise, host-only (host-only show set) | 25 | 0.76 | 0.80 |

**listener party id (5-point)**

| model | listeners | shows | b (per SD) | t | b Much | t Much | R2 |
|---|---|---|---|---|---|---|---|
| Much rubric, production (all passages) | 508 | 53 | 1.02 | 17.7 |  |  | 0.461 |
| Much rubric, same passages as pairwise | 508 | 53 | 0.99 | 14.9 |  |  | 0.442 |
| pairwise, whole-show (NOMINATE units) | 508 | 53 | 0.94 | 9.2 |  |  | 0.392 |
| joint: pw + much_prod | 508 | 53 | 0.06 | 0.4 | 0.96 | 5.9 | 0.461 |
| joint: pw + much_same | 508 | 53 | 0.22 | 1.0 | 0.80 | 4.0 | 0.446 |

Show-level (shows with >= 3 listeners, mean outcome): Much rubric, production (all passages) Spearman 0.75 / Pearson 0.86 (n 25); Much rubric, same passages as pairwise Spearman 0.72 / Pearson 0.84 (n 25); pairwise, whole-show (NOMINATE units) Spearman 0.71 / Pearson 0.78 (n 25)

Host-only show set: Much rubric, production (all passages) b 1.03 t 17.8 R2 0.468; Much rubric, same passages as pairwise b 1.01 t 14.4 R2 0.452; pairwise, whole-show (NOMINATE units) b 0.95 t 9.3 R2 0.401; pairwise, host-only b 0.60 t 1.8 R2 0.158 (n 498 listeners / 50 shows); joint pw_host + much_prod: b -0.02 t -0.3 vs Much b 1.04 t 12.3.

**listener R-minus-D favourability**

| model | listeners | shows | b (per SD) | t | b Much | t Much | R2 |
|---|---|---|---|---|---|---|---|
| Much rubric, production (all passages) | 507 | 53 | 3.97 | 19.5 |  |  | 0.528 |
| Much rubric, same passages as pairwise | 507 | 53 | 3.93 | 21.0 |  |  | 0.518 |
| pairwise, whole-show (NOMINATE units) | 507 | 53 | 3.65 | 9.7 |  |  | 0.447 |
| joint: pw + much_prod | 507 | 53 | 0.16 | 0.3 | 3.82 | 6.2 | 0.528 |
| joint: pw + much_same | 507 | 53 | 0.58 | 0.8 | 3.42 | 5.0 | 0.520 |

Show-level (shows with >= 3 listeners, mean outcome): Much rubric, production (all passages) Spearman 0.79 / Pearson 0.89 (n 25); Much rubric, same passages as pairwise Spearman 0.80 / Pearson 0.88 (n 25); pairwise, whole-show (NOMINATE units) Spearman 0.69 / Pearson 0.81 (n 25)

Host-only show set: Much rubric, production (all passages) b 4.02 t 20.3 R2 0.537; Much rubric, same passages as pairwise b 4.00 t 21.2 R2 0.532; pairwise, whole-show (NOMINATE units) b 3.70 t 9.8 R2 0.455; pairwise, host-only b 2.49 t 1.9 R2 0.205 (n 497 listeners / 50 shows); joint pw_host + much_prod: b 0.15 t 0.7 vs Much b 3.93 t 14.8.

Between contenders (n 194): pw vs much_prod Spearman 0.80, pw vs much_same 0.82, much_prod vs much_same 0.98.


## Diagnosis (30 Nov 2026)

- The Much rubric wins on every criterion, decisively on listener partisanship (listener-level R2 .46 vs .27 in both periods; in the joint model the pairwise position adds nothing, t 0.4 / 0.2). Show-level correlations are closer (0.75 vs 0.72 with mean listener party id in P2) and the two measures correlate 0.77-0.82 with each other.
- Most of the listener-level gap is one show. NBC Nightly News carries 72 of the 508 listeners (14%); its audience leans Democratic (mean party id -0.69); the rubric scores it near neutral (-0.27) because most of its passages are labelled 'moderate'; whole-show pairwise places it at z +0.84 in 2024-26 and -1.36 in 2019-21, i.e. wherever the administration it is quoting sits. Dropping NBC: P2 R2 .57 (Much) vs .45 (pairwise); P1 .61 vs .57. Timcast News and Breaking Points are the next contributors.
- Weighting the position by the share of a show's passages that state any position (what the rubric's mean over 'moderate' labels does implicitly), or by that times the show's political share, does not close the gap (P2 R2 .28-.29 all shows, .40 without NBC; P1 .42 / .55).
- The host-only position is slightly better than the rubric on DIME (0.58 vs 0.54) and Brookings (0.72 vs 0.70) on its own show set, but weak on listener partisanship (R2 .10 in P2, .20 in P1).
- Reading: for sorting audiences by party, the rubric's property of scoring neutral-toned content as 'moderate' is a feature. A passage-based position measure assigns the voiced content a position regardless of whether the programme endorses it, which misplaces newscasts and mixed shows (Breaking Points). The pairwise scale's advantages are the defined reference, standard errors and comparability over time, not predictive validity against audience partisanship. For the paper's audience analyses the existing direction score stands; the pairwise scale is a complement (units, time), not a replacement, and the two should be reported together with their 0.8 correlation.
