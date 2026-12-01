# Measurement models for the pairwise verdicts: Davidson ties + order effect, and a hierarchical passage model

Fitted on the fixed-ruler assembly (whole-show show-show verdicts of the anchored run plus ruler comparisons; same data as results/pairwise_ruler.md). The pilot/ruler fits use Hunter's MM for Bradley-Terry with ties as half wins and both orderings to cancel position bias. Here: (1) Davidson's tie model with an Agresti order-effect term, fitted by maximum likelihood with observed-information SEs; (2) a passage-level model with show means and shrunken passage offsets, which yields a within-show dispersion.

## Period P1: 99 shows, 91 senators, 8,520 comparisons

- Davidson + order effect: first-listed advantage g = +0.351 (P(A wins | equal positions) = 0.59); tie propensity nu = 0.114 (observed tie rate 0.045); log-likelihood -5,914.
- Agreement with the MM half-win fit: shows Spearman 1.000, Pearson 1.000; senators Spearman 1.000. Hierarchical passage model vs MM: shows Spearman 0.999; order effect in that model g = +0.331; passage-offset variance 0.05.
- Observed-information SE of Davidson positions: median 0.23 (position SD 0.91); reliability ~ 0.93.
- Validity, MM / Davidson / hierarchical: vs side Spearman 0.77 / 0.77 / 0.77 (n 99); vs DIME 0.55 / 0.55 / 0.55 (n 58); senators vs NOMINATE 0.79 / 0.79 / 0.79 (n 91).
- Within-show dispersion (SD of shrunken passage offsets): median 0.06, IQR 0.06-0.08; Spearman with one-sidedness `inten` +0.03, with |position| -0.14 (n 99).

Most and least dispersed shows: Politically Georgia (0.17), Know Your Enemy (0.14), Mea Culpa (0.13), Tangle (0.13) | The PoliticsGirl Podcast (0.04), Renegade Talk Radio (0.04), Deadline: White House (0.04), Rev Left Radio (0.04)

Shows that move most between MM and Davidson (|dz|): Renegade Talk Radio (0.00), Timothy Gordon Rules for Retrogrades Podcast (0.00), The Arena (0.00), John Solomon Reports (0.00), Advisory Opinions (0.00).

## Period P2: 204 shows, 91 senators, 15,240 comparisons

- Davidson + order effect: first-listed advantage g = +0.303 (P(A wins | equal positions) = 0.58); tie propensity nu = 0.107 (observed tie rate 0.044); log-likelihood -10,849.
- Agreement with the MM half-win fit: shows Spearman 1.000, Pearson 1.000; senators Spearman 1.000. Hierarchical passage model vs MM: shows Spearman 1.000; order effect in that model g = +0.288; passage-offset variance 0.05.
- Observed-information SE of Davidson positions: median 0.23 (position SD 0.80); reliability ~ 0.92.
- Validity, MM / Davidson / hierarchical: vs side Spearman 0.79 / 0.79 / 0.79 (n 194); vs DIME 0.48 / 0.48 / 0.48 (n 120); senators vs NOMINATE 0.79 / 0.79 / 0.80 (n 91).
- Within-show dispersion (SD of shrunken passage offsets): median 0.08, IQR 0.07-0.09; Spearman with one-sidedness `inten` -0.07, with |position| -0.24 (n 194).

Most and least dispersed shows: Next Up with Mark Halperin (0.15), The Beat with Ari Melber (0.14), No Gods No Mayors (0.13), Countdown with Keith Olbermann (0.13) | Life, Liberty & Levin Podcast (0.04), KQED's Forum (0.05), The 47 Morning Update with Ben Ferguson (0.05), ChinaTalk (0.05)

Shows that move most between MM and Davidson (|dz|): Life, Liberty & Levin Podcast (0.01), The 47 Morning Update with Ben Ferguson (0.00), The Great America Show (0.00), Unf*cking The Republic (0.00), Timothy Gordon Rules for Retrogrades Podcast (0.00).

## Reading

- If g is clearly positive and nu matches the observed tie rate, the half-win MM fit was relying on the both-orderings design to cancel a real position bias; the Davidson fit models it instead. Agreement between the two sets of positions tells us whether anything substantive changes.
- The hierarchical model's dispersion is a candidate operationalisation of one-sidedness from the same measure, but with the pilot design each passage enters only 2-4 comparisons, so the passage offsets shrink to the floor and the dispersion is not estimable. Estimating it needs a design that compares passages of the same show against the ruler repeatedly.
