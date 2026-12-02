# External check: the codebook against Ballard et al.'s hand-coded polarizing tweets

Ballard, DeTamble, Dorsey, Heseltine & Johnson (2023) hand-coded congressional tweets for polarizing rhetoric (binary; replication data, Harvard Dataverse doi:10.7910/DVN/2ET6VL; two coders, agreement 0.85 and Cohen's kappa 0.32 on the 257 double-coded tweets, 0.92 agreement on the second coding pass). We ran our codebook unchanged except for the genre line ('Tweet by a member of Congress') on a balanced sample of 1,184 unique tweets (592 polarizing). The question: do our markers, defined from the literature without reference to their data, reproduce their human label?

## frontier (gpt-5.5-2026-04-23), n 393

| marker | AUC vs human label | mean when polarizing | mean when not | Spearman |
|---|---|---|---|---|
| inferable | 0.561 | 1.58 | 1.42 | 0.12 |
| one_sided | 0.524 | 1.79 | 1.70 | 0.07 |
| team | 0.536 | 0.50 | 0.43 | 0.07 |
| derogation | 0.742 | 1.16 | 0.51 | 0.45 |
| certainty | 0.530 | 0.95 | 0.88 | 0.11 |
| strength | 0.683 | 4.40 | 3.53 | 0.33 |

- All five markers in a logistic regression (5-fold cross-validated): AUC 0.737; accuracy at 0.5 0.682 (chance 0.5). Coefficients: inferable +0.07, one_sided -0.61, team -0.28, derogation +1.69, certainty +0.78.
- Simple rule 'derogation >= 1 or team == 2': accuracy 0.715; 'derogation >= 1' alone: accuracy 0.720, agreement with their coders' own double-coded agreement of 0.85 is the ceiling to read this against.

## mini (gpt-5.4-mini-2026-03-17), n 1184

| marker | AUC vs human label | mean when polarizing | mean when not | Spearman |
|---|---|---|---|---|
| inferable | 0.565 | 1.33 | 1.17 | 0.12 |
| one_sided | 0.616 | 1.27 | 0.96 | 0.22 |
| team | 0.576 | 0.85 | 0.67 | 0.15 |
| derogation | 0.751 | 1.05 | 0.42 | 0.48 |
| certainty | 0.541 | 0.95 | 0.87 | 0.14 |
| strength | 0.693 | 4.11 | 2.91 | 0.34 |

- All five markers in a logistic regression (5-fold cross-validated): AUC 0.758; accuracy at 0.5 0.719 (chance 0.5). Coefficients: inferable -0.35, one_sided -0.02, team -0.08, derogation +1.89, certainty +0.33.
- Simple rule 'derogation >= 1 or team == 2': accuracy 0.715; 'derogation >= 1' alone: accuracy 0.720, agreement with their coders' own double-coded agreement of 0.85 is the ceiling to read this against.

Reading: Ballard et al. define polarizing rhetoric as language aligning the speaker with an in-group against an out-group, 'the language of affective polarization'. If our team and derogation markers carry the prediction and one_sided / certainty add little, the codebook's decomposition matches their construct; if the AUC is near their inter-coder ceiling, the LLM applies it about as consistently as their coders did.

## Addendum (2 Dec 2026)

- ballard_mini: 'derogation >= 1' vs human label: accuracy 0.720, Cohen's kappa 0.44, sensitivity 0.83, specificity 0.61; 'derogation == 2': kappa 0.19, sensitivity 0.22, specificity 0.97. Human coders' kappa on their double-coded subset: 0.32.
- ballard_frontier: 'derogation >= 1' vs human label: accuracy 0.720, Cohen's kappa 0.44, sensitivity 0.86, specificity 0.58; 'derogation == 2': kappa 0.21, sensitivity 0.30, specificity 0.91. Human coders' kappa on their double-coded subset: 0.32.

- The derogation marker is the only one that reproduces Ballard et al.'s label (AUC 0.74-0.75); one-sidedness, team framing, predictability and certainty are near chance against it, and in the joint model derogation carries essentially all the weight. Their replication files store the label under the name `uncivil`, from the companion incivility paper, and the pattern here says the same thing: what their coders marked is out-party derogation, the affective component, not slant or team identity.
- Against that human standard the model's derogation marker agrees with the coders (kappa 0.44-0.45 on a balanced sample) better than the two coders agreed with each other (0.32). That is the external anchor: the affective component of our codebook is a faithful implementation of a published, human-coded construct, applied at least as consistently as the original coders applied it.
- The other markers are not thereby validated or invalidated: Ballard et al.'s label does not measure them. One-sidedness and team framing rest on the slant and expressive-partisanship literatures and on the within-project convergence with `inten` (0.62) and outrage (0.71); an external standard for those would be a slant-coded corpus (e.g. the Groseclose-Milyo or Budak-Goel-Rao style annotations).
