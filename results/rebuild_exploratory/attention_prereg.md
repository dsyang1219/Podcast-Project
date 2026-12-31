# Address x political attention on election distrust: prediction, pre-registration draft, and designs

Written 31 December 2026, after the exploratory moderation scan (moderation.md, attention_test.md) and BEFORE the
Pew W165 check below was run. Draft for discussion; nothing here changes the frozen paper or the Year 2 pre-registration.

## 1. What the exploratory data showed (Kettering Years 1 + 2, pooled maximal match, 1,160 listeners / 60 shows)

Election distrust on address, one-sidedness, political attention (Q19, continuous, z-scored), address x attention and
one-sidedness x attention, with education, party, age, share of right-leaning shows and year; CR2 / wild p, cluster = show.

| measure | address x attention | Holm p (CR2 / wild) | address at attention +1 SD | address at -1 SD | one-sidedness at +1 SD | at -1 SD |
|---|---|---|---|---|---|---|
| all speech, full corpus | +0.092 | .040 / .037 | +0.14 (p .04) | -0.06 (n.s.) | +0.20 (p .08) | +0.23 (p .03) |
| host only | +0.117 | .013 / .016 | +0.19 (p .003) | -0.07 (n.s.) | +0.13 (n.s.) | +0.23 (p .05) |
| listener-directed | +0.120 | .013 / .023 | +0.21 (p .002) | -0.04 (n.s.) | +0.11 (n.s.) | +0.21 (p .09) |

It is not an artefact of the tercile cut: the continuous interaction holds on all three measures after Holm correction;
it holds with the ceiling group (attention = 5, 60% of listeners) dropped (full-corpus p .02/.015; host .08/.01;
listener-directed .07/.08); same sign in both survey years (significant in Year 2, p .09 to .21 in Year 1); zero
interaction of one-sidedness with attention; no interaction on cynicism.

What this survey cannot do: it has no listening-frequency item (the Year 1 and Year 2 codebooks carry free-time hours,
social-media hours and the three named sources, nothing on how often the respondent listens), so "more exposure" and
"different processing" cannot be separated here. And it is a cross-section, so selection (distrustful attentive people
choose commanding hosts) and influence (commanding hosts move attentive listeners) are indistinguishable.

## 2. Pew W165 (March 2025): prediction written before looking

Pew's December 2022 podcast wave (W118) has no political-attention item and no election item, so it cannot host this
test. W165 (March 2025, n 9,482) can host a weaker version: it names the sources each respondent regularly uses (ten of
them scored in our corpus), asks how closely they follow the news (FOLNEWS: all or most of the time ... hardly ever), and
asks how much they trust information from national news organizations. There is no election-trust item, so the outcome
is distrust of national news organizations, the nearest institutional-distrust item available.

Pre-specified test (one): distrust of national news organizations on the mean address of the respondent's regularly used
scored sources (all-speech, full corpus; host-only cannot be run, only three sources have a fixed host), one-sidedness
likewise, FOLNEWS (reversed, z-scored), address x FOLNEWS and one-sidedness x FOLNEWS, with party, age, gender,
education and the number of scored sources used; cluster = the respondent's combination of scored sources; CR2 and wild p.

Prediction: address x FOLNEWS > 0 (address predicts distrust among those who follow the news closely and not among
those who do not); one-sidedness x FOLNEWS <= 0 (one-sidedness predicts distrust mainly among the inattentive). Secondary,
reported whatever happens: simple slopes at FOLNEWS -1 SD and +1 SD; the same model without the Politico proxy; the same
model on generalised social trust (SOCTRUST4) as a placebo outcome where no interaction is expected.

Reading rule: if the interaction is positive and p < .05 on both CR2 and wild, the Kettering pattern has an out-of-sample
echo on a different outcome. If it is null, the Kettering result stays a single-survey finding pending the next wave.

## 3. Pre-registration for the next Kettering-Gallup wave (draft)

H1. Among listeners matched to a scored show, the association between the show's listener-directed address (host-only
    MFTE rate x judged listener share; secondary: host-only address) and the election-distrust composite increases with
    the listener's political attention (Q19).
Test. Election distrust (z, composite of Q33E reversed and Q32C as in the paper) on address (z across listeners),
    one-sidedness (z), attention (z), address x attention, one-sidedness x attention, education, party dummies, age and
    the listener's share of right-leaning shows; CR2 and wild-bootstrap p with show clusters; the pre-registered quantity
    is the address x attention coefficient, one-sided (positive), alpha .05 on both p-values. One primary measure
    (listener-directed) and one secondary (host-only), Holm-corrected across the two.
Secondary. Simple slopes at attention -1 SD and +1 SD; the same model with the attention ceiling group dropped; the same
    model on the 4-item cynicism composite (no interaction expected).
Frame. The maximal consistent match (the Year 2 matching rules), listeners of shows that carry the host-only measure.
Power. In the pooled data the interaction is +0.12 SD per SD x SD with a CR2 standard error of about 0.04 over 1,160
    listeners / 60 shows; a single wave of about 650 listeners / 46 shows (the Year 2 size) gives roughly 60% power at
    one-sided .05 for an effect of that size and about 80% for 1.3x it. State this in the pre-registration.
Not to be done. No further moderators, no other outcomes, no alternative measures; anything else is reported as
    exploratory.

## 4. Separating selection from influence

Experiment (the only design that licenses "causes"). Record the same 6 to 8 minute segment twice with the same host,
identical content and side, once in a commanding register (second-person address, imperatives: "listen", "look", "you
need to understand") and once in an informing register (third-person, declarative). Manipulation check with the MFTE
rates. Randomise listeners to one version (ideally two topics x two registers, within side), measure the election-trust
items afterwards, and test register x pre-measured political attention. Pre-register the interaction; power for a 0.15 SD
simple effect among the attentive at 80% needs about 350 per cell, so roughly 1,400 participants for a 2 x 2.

Panel. Two waves on the same respondents. Those who name a commanding show in wave 2 but not wave 1: did their
election distrust rise between waves (influence), or was it already higher in wave 1 than that of listeners who did not
switch (selection)? The Kettering-Gallup panel component, if there is one, would do; otherwise a two-wave recontact of
the matched listeners.

Dose. Any new wave should carry a listening-frequency item for the named show (days per week or hours per week), so
that address x frequency can be tested against address x attention in the same model.

## 2a. Pew W165 result (run after section 2 was written; pew_w165_attention.md)

7,611 respondents regularly use at least one of the ten scored sources (295 source combinations). The pre-specified
interaction fails: address x follows-news = -0.001 (CR2 p .95, wild .96); without the Politico proxy +0.015 (p .48).
The second half of the prediction is contradicted rather than confirmed: one-sidedness x follows-news = +0.09
(p < .001), i.e. on this outcome one-sidedness predicts distrust of national news organizations MORE among people who
follow the news closely (+0.30 at +1 SD against +0.12 at -1 SD). Address has a positive main effect at both levels of
attention (without Politico: +0.12 at -1 SD, +0.15 at +1 SD, both p < .02) and no interaction. The placebo outcome
(generalised social trust) shows no interaction for either term.

Reading. The Kettering attention pattern does not transfer to this outcome and exposure. The differences are real:
distrust of national news organizations is a partisan-media attitude rather than an election-integrity attitude, the
exposure here is the mean over television, newspaper and website sources rather than a podcast host, and there is no
host-only measure. But the test was written down first and it came back null, so the attention interaction stays a
single-survey finding until the next Kettering-Gallup wave. Section 3 stands as the pre-registration draft.
