# Partisan strength: a frontier-model benchmark and cheaper scalers

Sample: 1,000 political passages from the sandbox, stratified by show side (L/R/other) x period (2019-21 / 2024-26 / other) x |7-point label|; 176 shows. Benchmark: `gpt-5.5-2026-04-23` under the codebook in Appendix A (five markers rated separately; strength = one_sided + team + derogation + certainty, 0-7; `inferable` is the Gentzkow-Shapiro-Taddy notion of partisanship as predictability, reported separately). Scalers are scored against the benchmark passage by passage. Agreement statistics: Spearman, exact agreement, quadratic weighted kappa (Cohen 1968), mean absolute error.

## Benchmark distribution

- strength (0-7): mean 2.48, sd 2.02; distribution 0: 280, 1: 88, 2: 126, 3: 158, 4: 154, 5: 120, 6: 66, 7: 8.
- component means: inferable 1.14 (max 2), one_sided 1.24 (max 2), team 0.35 (max 2), derogation 0.62 (max 2), certainty 0.27 (max 1).
- component inter-correlations (Spearman): inferable-one_sided 0.70, inferable-team 0.57, inferable-derogation 0.54, inferable-certainty 0.27, one_sided-team 0.49, one_sided-derogation 0.62, one_sided-certainty 0.32, team-derogation 0.46, team-certainty 0.27, derogation-certainty 0.30.

- Benchmark strength by |7-point label| of the existing rubric: |0| 0.84, |1| 2.24, |2| 2.70, |3| 4.19; Spearman with |label| 0.58. By show side: L 2.28, R 2.58, other 2.80.

## Scalers against the benchmark

| scaler | n | strength: Spearman | exact | weighted kappa | MAE | inferable: wkappa | one_sided: wkappa | team: wkappa | derogation: wkappa | certainty: wkappa | approx cost / 1k passages |
|---|---|---|---|---|---|---|---|---|---|---|---|
| embed (text-embedding-3-small + ridge (5-fold CV)) | 1000 | 0.61 |  | 0.50 | 1.33 | 0.37 | 0.31 | 0.46 | 0.47 | 0.27 | $0.00 |
| frontier2 (gpt-5.4-2026-03-05) | 300 | 0.83 | 0.40 | 0.82 | 0.83 | 0.66 | 0.68 | 0.68 | 0.77 | 0.47 | $2.78 |
| mini (gpt-5.4-mini-2026-03-17) | 1000 | 0.78 | 0.37 | 0.78 | 0.95 | 0.59 | 0.52 | 0.60 | 0.74 | 0.34 | $0.29 |
| nano (gpt-5.4-nano-2026-03-17) | 1000 | 0.71 | 0.32 | 0.69 | 1.26 | 0.39 | 0.52 | 0.41 | 0.66 | 0.23 | $0.06 |

Benchmark cost: approx $16.84 for 1000 passages (1,405,606 input tokens). Prices other than gpt-5.4-mini are approximate list prices.

## Show level

**frontier labels, 99 shows with >= 4 sampled passages (mean strength per show):**

- strength vs one-sidedness `inten` +0.62 (n 89); vs outrage +0.71 (n 89); vs |direction score| +0.61 (n 89); vs |pairwise position| +0.25 (n 99); vs address (MFTE) +0.32 (n 89).
- components vs one-sidedness: inferable +0.60 (n 89), one_sided +0.62 (n 89), team +0.60 (n 89), derogation +0.41 (n 89), certainty +0.51 (n 89); components vs outrage: inferable +0.52 (n 89), one_sided +0.65 (n 89), team +0.58 (n 89), derogation +0.59 (n 89), certainty +0.51 (n 89).
- Most / least partisan shows: The Great America Show (5.17), 1587492577 (4.68), The Benny Show (4.50), Human Events Daily with Jack Posobiec (4.50), The Breakdown (4.50) | The Daily Punch (0.00), The Wright Report (0.00), Politically Georgia (0.25), Russian Roulette (0.29), Amarica's Constitution (0.50).

**mini labels, 99 shows with >= 4 sampled passages (mean strength per show):**

- strength vs one-sidedness `inten` +0.63 (n 89); vs outrage +0.75 (n 89); vs |direction score| +0.58 (n 89); vs |pairwise position| +0.25 (n 99); vs address (MFTE) +0.35 (n 89).
- components vs one-sidedness: inferable +0.54 (n 89), one_sided +0.62 (n 89), team +0.63 (n 89), derogation +0.49 (n 89), certainty +0.45 (n 89); components vs outrage: inferable +0.54 (n 89), one_sided +0.69 (n 89), team +0.65 (n 89), derogation +0.67 (n 89), certainty +0.57 (n 89).
- Most / least partisan shows: The Great America Show (5.17), The Victor Davis Hanson Show (4.50), The Benny Show (4.50), The Breakdown (4.50), 1587492577 (4.42) | NBC Nightly News with Tom Llamas (0.40), Russian Roulette (0.43), Lectures in History (0.50), 474763182 (0.56), The Nation Podcasts (0.57).

Inter-model reliability of the benchmark (`gpt-5.4-2026-03-05` on 300 of the same passages): strength Spearman 0.83, weighted kappa 0.82; components: inferable 0.66, one_sided 0.68, team 0.68, derogation 0.77, certainty 0.47.

## How the codebook maps onto the literature

- **Partisanship as predictability** (marker A). Gentzkow, Shapiro & Taddy (2019) define the partisanship of speech as the ease with which an observer could infer a speaker's party from a single utterance; Peterson & Spirling (2018) use classifier accuracy the same way. Marker A asks the judge for that inference directly, per passage, which is the human-readable analogue of their classifier.
- **One-sidedness / slant** (marker B). Media-slant measures (Groseclose & Milyo 2005; Gentzkow & Shapiro 2010) and the partisan-media literature (Levendusky 2013) treat the exclusive presentation of one side's frames as the defining property of partisan media; the integrative-complexity tradition (Suedfeld, Tetlock & Streufert 1992) scores whether a speaker differentiates and integrates alternative perspectives. Marker B scores the presence or absence of the other side's arguments.
- **In-group / out-group framing** (marker C). Ballard et al. (2023) define polarizing rhetoric as language that aligns the speaker with an in-group against an out-group rather than merely addressing divisive issues, and call it 'the language of affective polarization'; expressive partisanship (Huddy, Mason & Aaroe 2015; Mason 2018) treats party as a social identity. Marker C scores team framing and loyalty cues.
- **Out-party animosity** (marker D). Affective polarization (Iyengar, Sood & Lelkes 2012; Iyengar et al. 2019) and negative partisanship (Abramowitz & Webster 2016) are defined by dislike and distrust of the other party rather than disagreement; Pew Research Center's (2017) content analysis coded 'indignation' toward political targets with the instruction to exclude disagreement without emotional rhetoric. Marker D scores characterisation of the other side as bad rather than wrong.
- **Certainty** (marker E). The integrative-complexity tradition scores undifferentiated, absolute statements at the bottom of its scale; marker E records that as a binary.
- **Benchmark-then-scale workflow.** A stratified sample is labelled by a strong model under a written codebook and used as the benchmark against which cheaper models are scored (Tornberg 2024; Ziems et al. 2024; Gilardi, Alizadeh & Kubli 2023; Heseltine & Clemm von Hohenberg 2024). Party cues can bias LLM annotators (Kronert et al. 2025), which is why the codebook instructs the judge to rate the passage alone and why strength is defined independently of side.
- **What the project already measures.** One-sidedness `inten` and the Sobieraj & Berry (2011) outrage score are compared with the new markers at show level below; the pairwise position (results/pairwise_issue.md) supplies direction, which strength deliberately excludes.

## Appendix A. Codebook given to every model, verbatim

```
You are a research assistant coding political speech with a fixed codebook drawn from published political-science measures. Return only valid JSON.

Codebook. PARTISAN STRENGTH is the degree to which the speaker talks as a committed member of one political side (party, movement or ideological camp), REGARDLESS of which side and REGARDLESS of how extreme or moderate the policy positions are. A speaker can be strongly partisan about a moderate position or mildly partisan about an extreme one. Rate five markers from the passage alone; do not use anything you know about the speaker or the show.

A. inferable (0-2). Partisanship as predictability (Gentzkow, Shapiro & Taddy 2019; Peterson & Spirling 2018): from this passage alone, how confidently could an observer tell which side the speaker is on (Democratic/liberal vs Republican/conservative)?
   0 = could not tell; 1 = a reasonable guess; 2 = confidently.

B. one_sided (0-2). Slant / one-sidedness (Gentzkow & Shapiro 2010; Levendusky 2013; integrative complexity, Suedfeld, Tetlock & Streufert 1992): are only one side's positions and frames presented as valid?
   0 = balanced, nonpartisan, or no side taken; or the other side's arguments are engaged on their merits
   1 = leans to one side but states or acknowledges the other side's view fairly at least once
   2 = entirely one-sided; the other side's arguments are absent, caricatured or dismissed without engagement

C. team (0-2). In-group/out-group framing (Ballard et al. 2023; Huddy, Mason & Aaroe 2015; Mason 2018): does the speaker align with an in-group against an out-group and treat politics as a contest between sides?
   0 = no team framing
   1 = some team framing: a party or side referred to as "we"/"our side" or the other as "they"/"them", or clear loyalty cues
   2 = pervasive team framing: politics is us against them, winning and losing for the side, loyalty is explicit

D. derogation (0-2). Out-party animosity / affective polarization (Iyengar, Sood & Lelkes 2012; Abramowitz & Webster 2016; Pew Research Center 2017 "indignation"): is the other side characterised as bad rather than wrong?
   0 = the other side is criticised on substance only, or not at all
   1 = some derogation: the other side is called dishonest, hypocritical, incompetent, or similar; or indignation and anger directed at it
   2 = strong derogation: the other side is corrupt, evil, dangerous, un-American, an enemy, acting in bad faith, or dehumanised

E. certainty (0-1). Absence of integrative complexity (Suedfeld, Tetlock & Streufert 1992): 1 if the speaker expresses no hedging, uncertainty or trade-offs and states political judgements as absolutes; 0 otherwise.

{genre} ({date}):

{text}

Return JSON with integer fields inferable, one_sided, team, derogation, certainty.
```

## References

- Abramowitz, A. I., & Webster, S. (2016). The rise of negative partisanship and the nationalization of U.S. elections in the 21st century. *Electoral Studies*, 41, 12-22. [derogation marker: negative partisanship]
- Campbell, A., Converse, P. E., Miller, W. E., & Stokes, D. E. (1960). *The American Voter*. University of Chicago Press. [partisan strength as strength of identification]
- Cohen, J. (1968). Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4), 213-220. [agreement statistic]
- Ballard, A. O., DeTamble, R., Dorsey, S., Heseltine, M., & Johnson, M. (2023). Dynamics of polarizing rhetoric in congressional tweets. *Legislative Studies Quarterly*, 48(1), 105-144. https://doi.org/10.1111/lsq.12374 [team and derogation markers: polarizing rhetoric as in-group vs out-group language]
- Gentzkow, M., & Shapiro, J. M. (2010). What drives media slant? Evidence from U.S. daily newspapers. *Econometrica*, 78(1), 35-71. [one-sidedness marker: slant]
- Gentzkow, M., Shapiro, J. M., & Taddy, M. (2019). Measuring group differences in high-dimensional choices: Method and application to congressional speech. *Econometrica*, 87(4), 1307-1340. [inferable marker: partisanship as predictability of party from speech]
- Kronert, E., et al. (2025). LLMs as annotators: the effect of party cues on labelling decisions by large language models. *Humanities and Social Sciences Communications*. https://www.nature.com/articles/s41599-025-05834-4 [party-cue bias in LLM annotation]
- Peterson, A., & Spirling, A. (2018). Classification accuracy as a substantive quantity of interest: Measuring polarization in Westminster systems. *Political Analysis*, 26(1), 120-128. [inferable marker: classifier accuracy as polarization]
- Pew Research Center (2017). Partisan antipathy: Methodology (content analysis codebook: indignation, opposition to political targets, bipartisanship). https://www.pewresearch.org/politics/2017/02/23/methodology-83/ [derogation marker: indignation coding]
- Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd-workers for text-annotation tasks. *Proceedings of the National Academy of Sciences*, 120(30), e2305016120. [LLM annotation]
- Groseclose, T., & Milyo, J. (2005). A measure of media bias. *Quarterly Journal of Economics*, 120(4), 1191-1237. [one-sidedness marker]
- Heseltine, M., & Clemm von Hohenberg, B. (2024). Large language models as a substitute for human experts in annotating political text. *Research & Politics*, 11(1). [LLM annotation of political text]
- Huddy, L., Mason, L., & Aaroe, L. (2015). Expressive partisanship: Campaign involvement, political emotion, and partisan identity. *American Political Science Review*, 109(1), 1-17. [team marker: expressive partisanship]
- Iyengar, S., Sood, G., & Lelkes, Y. (2012). Affect, not ideology: A social identity perspective on polarization. *Public Opinion Quarterly*, 76(3), 405-431. [derogation marker: affective polarization]
- Iyengar, S., Lelkes, Y., Levendusky, M., Malhotra, N., & Westwood, S. J. (2019). The origins and consequences of affective polarization in the United States. *Annual Review of Political Science*, 22, 129-146. [derogation marker]
- Levendusky, M. (2013). *How Partisan Media Polarize America*. University of Chicago Press. [one-sided partisan media]
- Mason, L. (2018). *Uncivil Agreement: How Politics Became Our Identity*. University of Chicago Press. [team marker: partisan identity]
- Sobieraj, S., & Berry, J. M. (2011). From incivility to outrage: Political discourse in blogs, talk radio, and cable news. *Political Communication*, 28(1), 19-41. [the project's outrage measure, compared here]
- Suedfeld, P., Tetlock, P. E., & Streufert, S. (1992). Conceptual/integrative complexity. In C. P. Smith (Ed.), *Motivation and Personality: Handbook of Thematic Content Analysis* (pp. 393-400). Cambridge University Press. [one-sidedness and certainty markers: integrative complexity]
- Tornberg, P. (2024). Best practices for text annotation with large language models. *Sociologica*, 18(2), 67-85. [benchmark-then-scale workflow]
- Ziems, C., Held, W., Shaikh, O., Chen, J., Zhang, Z., & Yang, D. (2024). Can large language models transform computational social science? *Computational Linguistics*, 50(1), 237-291. [LLM annotation; cheaper models validated against stronger ones]
