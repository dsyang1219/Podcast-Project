# Within-issue pairwise design: sandbox run

Every matchup pairs two passages with the same CAP major topic (primary code from the LLM; 8,136 usable passages coded). Same prompts, ruler and matchup counts as the fixed-ruler run; 23,760 comparisons in the fits (ruler-ruler verdicts enter both periods).

- Domain coverage of usable passages: 19 16%, 20c 12%, 2 9%, 20a 9%, 12 8%, 3 6%, 9 5%, 16 5%, 1 4%, 17 4%.
- Order consistency 69.0% (cross-domain ruler run: 66.6% on the same design, 72.7% show-show pilot); tie rate 8.8% (ruler run 4.4%).

## Period P1: 99 shows, 91 senators, 8,520 comparisons

- Bootstrap SE median 0.21 (theta SD 0.75); reliability ~ 0.92.
- vs side Spearman 0.81 (n 99); vs DIME 0.56 (n 58); |z| vs inten 0.50.
- Senators vs NOMINATE: Spearman 0.80, within-party D 0.39 / R 0.31 (cross-domain ruler run: 0.79 overall, within-party 0.17-0.39).
- Agreement with the cross-domain ruler positions: Spearman 0.84 (n 99).
- Domain-offset model: common position theta_s correlates 0.98 with the pooled fit; median SD of a show's domain offsets 0.40 vs theta SD 0.80.

Most left / right (z): Rev Left Radio (-2.70), The Dig (-2.16), The New Yorker Radio Hour (-1.48), The Coffee Klatch with Robert Reich (-1.44) | The Breitbart News Daily Podcast (+2.55), The Great America Show (+2.30), The Arena (+2.29), Timothy Gordon Rules for Retrogrades Podcast (+2.28)

Order consistency by domain (largest domains): 2 0.70 (n 500.0), 3 0.62 (n 424.0), 20c 0.58 (n 417.0), 12 0.77 (n 399.0), 20a 0.64 (n 378.0), 19 0.74 (n 375.0), 16 0.60 (n 230.0), 17 0.61 (n 223.0).

## Period P2: 204 shows, 91 senators, 15,240 comparisons

- Bootstrap SE median 0.21 (theta SD 0.68); reliability ~ 0.90.
- vs side Spearman 0.80 (n 194); vs DIME 0.59 (n 120); |z| vs inten 0.43.
- Senators vs NOMINATE: Spearman 0.81, within-party D 0.57 / R 0.28 (cross-domain ruler run: 0.79 overall, within-party 0.17-0.39).
- Agreement with the cross-domain ruler positions: Spearman 0.85 (n 204).
- Domain-offset model: common position theta_s correlates 0.97 with the pooled fit; median SD of a show's domain offsets 0.44 vs theta SD 0.74.

Most left / right (z): The Intercept Briefing (-2.81), Rev Left Radio (-2.24), The Moment with Jorge Ramos and Paola Ramos (-2.02), Jacobin Radio (-1.78) | Life, Liberty & Levin Podcast (+3.04), The 47 Morning Update with Ben Ferguson (+2.80), The Arena (+2.34), The Tony Kinnett Cast (+2.25)

Order consistency by domain (largest domains): 19 0.73 (n 1440.0), 20c 0.57 (n 902.0), 2 0.71 (n 755.0), 20a 0.62 (n 693.0), 12 0.72 (n 624.0), 9 0.83 (n 459.0), 16 0.67 (n 392.0), 1 0.78 (n 343.0).

## Across periods

- Shows in both periods 99; Spearman of z 0.72; bridged change mean +0.152 NOMINATE units (sd 0.34), 67 right / 32 left (cross-domain ruler run: +0.149, 65/34).


## Reading (1 Dec 2026)

- Pairing within topic improves every validity number at the same cost (~$3.60 incl. coding): direction score 0.81/0.80 (cross-domain 0.77/0.79), DIME 0.56/0.59 (0.55/0.48), senators within party D 0.39/0.57 and R 0.31/0.28 (0.17-0.39), order consistency 69.0% (66.6%). The judge finds same-topic pairs better defined.
- Ties double (8.8% vs 4.4%): within a topic, two passages are more often on the same side with no clear ordering, and the judge says so instead of guessing. That is the behaviour we want; the Davidson model handles it.
- Consistency differs sharply by topic. Immigration (0.83), macroeconomics (0.78), law and crime (0.72-0.77), international affairs (0.73-0.74) and civil rights (0.70) order cleanly. Government operations (0.57-0.58), elections and campaigns (0.62-0.64) and health (0.62) do not: positions about procedure, candidates and investigations are not left-right positions, and they are 21% of usable passages. A paper can drop or down-weight those domains.
- Shows are not one point: the SD of a show's topic offsets is 0.40-0.44 against a position SD of 0.74-0.80, so about a third of the variance in where a show sits is topic-specific. The common position still correlates 0.97-0.98 with the pooled fit, so the pooled scale is a fair summary, but topic-level positions are available for shows with enough passages.
- The cross-period shift replicates, +0.152 NOMINATE units (67 right / 32 left), so it is not an artefact of pairing across topics.
- Agreement with the cross-domain positions is 0.84/0.85: the two designs rank shows similarly but not identically; the within-issue ranks are the better-validated ones.
