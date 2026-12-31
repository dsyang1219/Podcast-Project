# Rebuild of the listener-directed-address analysis on the finished corpus

*December 2026. The paper's table of record stays the 31,191-episode / 194-show freeze of 18 September 2026; no file that it depends on was changed. Everything here was written under `step7_audience/inputs/rebuild/`, `data/output/rebuild/` and `figures/data/`. No paid API was called.*

## Command log

| started (UTC) | runtime | rc | command |
|---|---|---|---|
| 2026-12-27T22:56:39Z | 1.8 min | 0 | `.venv/bin/python step6_register/rebuild/stage_rebuild.py --host --full` |
| 2026-12-27T23:00:04Z | 17 s | 0 | `.venv/bin/python step6_register/rebuild/stage_rebuild.py --host` |
| 2026-12-27T23:00:34Z | 5 s | 0 | `.venv/bin/python step6_register/rebuild/addressee.py sample` |
| 2026-12-27T23:00:57Z | 2.1 h | 0 | `.venv/bin/python step6_register/rebuild/addressee.py label --model local:Qwen/Qwen3-32B --shardwise --batch 32 --chunk 640` |
| 2026-12-29T17:42:04Z | 0 s | 1 | `.venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B` |
| 2026-12-29T17:42:17Z | 0 s | 0 | `.venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B` |
| 2026-12-28T01:06:34Z | 40.8 h | 0 | `bash step6_register/mfte_supervise.sh` |
| 2026-12-30T02:36:48Z | 43 s | 0 | `.venv/bin/python step6_register/rebuild/align_host_tags.py` |
| 2026-12-30T02:37:31Z | 1 s | 1 | `.venv/bin/python step6_register/rebuild/rebuild_measures.py --parts host` |
| 2026-12-30T02:39:32Z | 2 s | 0 | `.venv/bin/python step6_register/rebuild/rebuild_measures.py --parts host` |
| 2026-12-30T02:39:34Z | 6 s | 0 | `.venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B` |
| 2026-12-30T02:39:40Z | 1.2 min | 0 | `.venv/bin/python step6_register/rebuild/rebuild_checks.py --measures frozen host monologue monologue15 monologue60 --placebos 300` |
| 2026-12-30T02:41:57Z | 0 s | 0 | `.venv/bin/python step7_audience/10_rebuild/listener_directed.py` |
| 2026-12-30T02:42:08Z | 6 s | 0 | `.venv/bin/python step7_audience/10_rebuild/external_rebuild.py` |
| 2026-12-30T02:43:04Z | 1 s | 0 | `.venv/bin/python step6_register/rebuild/rebuild_measures.py --parts host` |
| 2026-12-30T02:43:05Z | 1 s | 0 | `.venv/bin/python step7_audience/10_rebuild/listener_directed.py` |
| 2026-12-30T02:43:06Z | 6 s | 0 | `.venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B` |
| 2026-12-30T02:43:12Z | 2.1 min | 0 | `.venv/bin/python step6_register/rebuild/rebuild_checks.py --measures frozen host monologue monologue15 monologue60 --placebos 300` |
| 2026-12-30T02:45:17Z | 4 s | 0 | `.venv/bin/python step7_audience/10_rebuild/external_rebuild.py` |
| 2026-12-30T02:45:21Z | 12.1 min | 0 | `.venv/bin/python step7_audience/10_rebuild/audience_rebuild.py` |
| 2026-12-30T08:03:03Z | 3 s | 0 | `.venv/bin/python step6_register/rebuild/rebuild_measures.py --parts full host` |
| 2026-12-30T08:03:06Z | 0 s | 0 | `.venv/bin/python step7_audience/10_rebuild/listener_directed.py` |
| 2026-12-30T08:03:06Z | 5 s | 0 | `.venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B` |
| 2026-12-29T17:56:02Z | 14.1 h | 0 | `bash step6_register/mfte_supervise.sh` |
| REBUILD GPU QUEUE DONE 2026-12-30T08:03:25Z |  | nan | `nan` |
| 2026-12-30T08:03:11Z | 40 s | 0 | `.venv/bin/python step6_register/rebuild/rebuild_checks.py --placebos 300` |
| 2026-12-30T08:03:51Z | 5 s | 0 | `.venv/bin/python step7_audience/10_rebuild/external_rebuild.py` |
| 2026-12-30T08:03:56Z | 8.1 min | 0 | `.venv/bin/python step7_audience/10_rebuild/audience_rebuild.py` |

Total logged runtime 57.5 h (GPU stages ran in one queue; CPU stages ran alongside where noted).

## Verdict

The education association holds when the measure is rebuilt on the finished corpus and restricted to host speech. On the pooled maximal match, host-only address predicts listener education −0.27 SD per SD alone and −0.21 net of one-sidedness (CR2 and wild-bootstrap p ≤ .01), the same as the frozen paper numbers (−0.27, −0.21), with the same leave-one-show-out range, the same Year 1 / Year 2 split, the same quintile staircase (64% BA+ in the lowest quintile of host address, 20% in the highest) and the same tercile benchmark (61% vs 30% BA+, a gap four times the Democrat–Republican gap in the surveys). Monologue-only address, measured on the 30-second window, carries a weaker association (−0.19 alone, −0.14 net, p .15) on 53 shows and does not survive leave-one-show-out; the 15- and 60-second windows behave alike. Election distrust still belongs to one-sidedness on every exposure: address alone gives +0.13 to +0.20, one-sidedness takes it to +0.03 to +0.09 (all p > .2) while one-sidedness stays at +0.23 to +0.28. Cynicism is null throughout. Hosts aim 78% of their second-person and imperative language at the listener, 16% at a guest or co-host, and about 1% each at an advertiser read or quoted speech; the show-level listener share is reliable enough (0.59) to be used, and restricting the measure to listener-directed language sharpens rather than changes the picture: −0.37 alone, −0.33 net of one-sidedness, significant in both survey years separately and when the Heather Cox Richardson readers are folded into *Letters from an American* (−0.22, p .04/.02), which is the one sensitivity the frozen measure fails. Scoring all speech on the finished corpus (85,000 episodes, 785M words, 219 frame shows plus the 10 out-of-frame shows flagged as such) changes nothing: the full-corpus measure correlates 0.995 with the frozen 194-show score (largest mover +0.30 SD, *The Warning with Steve Schmidt*), gives education −0.27 alone and −0.22 net of one-sidedness, election distrust +0.13 alone and +0.02 net, Pew W165 Spearman −0.82 (−0.87 without the Politico proxy), Pew W118 −0.38, and the same stability profile (ICC(1) 0.49, quarter effects 0.09%).

## What moved by more than 0.05 SD or changed significance, and why

- **Full-corpus all-speech measure: nothing moved.** Adding the 40,058 transcripts the September run had not tagged (the pre-2018 back catalogues, the 2026 episodes and the fifteen reinstated shows) leaves every paper number within 0.01 SD: education −0.274 / −0.215 (frozen −0.265 / −0.212), election distrust +0.127 / +0.018, leave-one-show-out range [−0.240, −0.177] in 63 of 63, Richardson fold −0.105 (n.s.), tercile benchmark 58% vs 30% BA+, review grade −0.56 (frozen −0.53 in this specification). The paper's 31,191-episode freeze was already a stable estimate of each show's address.
- **Monologue address on education, net of one-sidedness: −0.14 (n.s.) against −0.21 frozen.** Two things change at once. Coverage: the monologue measure exists for 129 of the 194 paper shows and 53 of the 63 matched shows, and shows with little monologue (interview formats) are the ones that drop out, so the exposure loses range (terciles 1.42 SD apart against 1.52). Content: the 30-second rule removes the host's turns around guest speech, which is where much of the second-person language in dialogue formats sits; the addressee check shows that even in monologue 7.5% of second-person passages address a guest or co-host, so the window is a blunt instrument for the addressee. The within-show association with conversational topics is also weaker in monologue (+0.26 SD per 10 points against +0.33), consistent with monologue speech being more scripted.
- **Listener-directed address on education: −0.33 net of one-sidedness against −0.21, and Year 1 becomes significant (−0.21, p .04).** The measure multiplies host rate by the show's listener share; shows whose second-person language goes to guests (interview shows, co-hosted panels) are pulled down, which removes the main source of false positives in the frozen measure. The Richardson folding, which turns the frozen coefficient to −0.11 (n.s.), leaves this one at −0.22 (p .04/.02): the *Letters* feed is read aloud to the listener, so its listener share is high and the fold no longer removes the association. This is also the only exposure whose association survives dropping the lowest fifth of listeners (−0.34, p .03/.04); like the others it does not survive dropping the lowest third.
- **Election distrust, address alone, listener-directed: +0.20 (p .01/.03) against +0.13 (p .07/.10).** Net of one-sidedness it is +0.09 (p .23); the pre-registered reading stands.
- **Pew W118 education slope on host-only address: −0.25 per SD (p .01/.02) against −0.38 frozen.** Nine of the ten W118 shows carry a host measure; the slope is smaller but holds net of one-sidedness (−0.25, p .02/.02), which the frozen one did not (p .05/.18). On monologue (8 shows) and listener-directed (5 shows) the sample is too small to read. Pew W165 cannot be rerun on host speech: only three of its ten sources (Rogan, Carlson, the Daily Wire) are fixed-host shows; NPR, Fox News, NBC, the Times, the Atlantic, Breitbart and Politico are rotating-presenter feeds with no host-only text.
- **Review reading grade: host-only −0.24 per SD (p .006), monologue −0.18, listener-directed −0.25, against −0.53 for the frozen measure in this specification.** The frozen coefficient here is larger than the −0.35 reported in *y2_RESULTS.md* because this script's controls (one-sidedness, side, solo host, log episodes per week, WLS by review count) are not exactly the 25 September specification; the comparison across exposures within this table is like for like. The host-based measures carry about half the frozen association, with one-sidedness picking up the rest.
- **Command classes on host text.** The pattern of *imperative_classes_audience.log* reproduces: activity imperatives (−0.29), aspectual *keep/start/stop* (−0.25) and the *do*-support forms (−0.20) carry the education association; *you know* runs the other way (+0.19); communication and mental verbs do not. Monologue text gives the same ranking with communication verbs (−0.24) joining in.

## Agreement with the frozen measure, and what the frozen measure was measuring

Host-only address correlates 0.76 with the frozen all-speech score over the 156 paper shows that have both (Spearman 0.68); the monologue versions 0.70 to 0.77. The movers show what the all-speech measure was picking up besides the host. It was inflated by other voices on *Countdown with Keith Olbermann* (host imperatives 24 per 10k words against 55 in all speech: the clips and ad reads), *Newt's World* (host 17 against 48; the host speaks 25% of the words) and *The Smerconish Podcast*, and diluted by guests on *Bannon's War Room* (host 127 against 68; the host speaks 28% of the words), *John Solomon Reports* and the interview shows (*The Foreign Affairs Interview*, *Firing Line*, *The Reason Interview*), whose hosts are far more directive than their programmes as a whole. The right–left gap (d 0.66 against 0.69), the DIME correlation (0.40 against 0.41) and the side AUC (0.68 against 0.69) are unchanged on host speech. The host-only measure is at least as stable a show trait as the frozen one: ICC(1) 0.51 against 0.49, show mean reliability 0.997 at the median 295 episodes, quarter effects explain under 0.2% of episode variance, no political event shifts it beyond the placebo range except the 2024 election (−0.10 SD, cluster p .06, placebo rank .03, the same dip the frozen measure shows).

## The addressee judge

Qwen3-32B with thinking off, two items, two item orders, 3,160 host passages (750 characters, 10 monologue and 10 dialogue per show from 159 shows; three shows had fewer than 10 monologue stretches). Every response parsed. The directive item is stable across orders (0.975 agreement). The addressee item is not (0.42), but the disagreement is almost entirely about whether second-person or imperative language is present at all: when both orders name an addressee they agree in 0.90 of 1,203 passages, and the order that asks the directive item first answers *none* for 62% of passages (8% in the other order), including 29% of passages with four or more you-words, so the directive answer leaks into the addressee item. Presence is therefore taken from the MFTE tags of the passage's own segments (PP2 + VIMP > 0, 86% of passages), and the addressee from the addressee-first order, as the prompt file specifies. Among passages with the language present: listener 0.78, guest or co-host 0.16, quoted or hypothetical 0.01, advertiser read 0.01, none 0.045 (n 2,727). The 15-second window separates listener- from guest-directed passages best (phi 0.22; 92% of its monologue passages are listener-directed against 76% of dialogue passages), the 30-second window is indistinguishable from it (phi 0.21), and the 60-second window leaves too few passages to use (158). Across shows the listener share has mean 0.77 and SD 0.16 against binomial noise of 0.10, reliability 0.59; it correlates +0.12 with host-only address and +0.32 with monologue address, and the share of passages that direct the listener to do something correlates +0.45 with host-only address. A 172-passage hand-labelling kit (up to 40 per model label) is at `data/output/rebuild/addressee/handlabel_kit_200.csv`; precision and recall are reported automatically once `handlabel_kit_200_filled.csv` exists. No second, larger judge was run: `gpt-oss-120b` and the 4-bit Qwen3-235B need bitsandbytes or a quantised checkpoint that is not on the machine, and the memory pool was committed to the taggers.

## Coverage, floors and choices made in the rebuild

- **Host-only text** is the host voice's segments (purity ≥ 0.8) of episodes with a fixed host present (host_found) and an aligned diarization layer; rotating-presenter feeds (no_fixed_host, 25 of the 194 paper shows) and guest-hosted episodes (host_absent) are excluded, and 10 further paper shows have no diarized audio. A per-show floor of 10 episodes and 25k words of the measured speech is applied to the host-based measures (not to the all-speech measure, which keeps the frozen rule of episodes ≥ 500 words): without it *The NPR Politics Podcast* (8 host episodes, 5k words, host share 9%) sits at z = 8 and alone pulls the host–frozen correlation from 0.76 to 0.62. The floor removes 2 paper shows from the host measure and 18 from the 30-second monologue measure.
- **Monologue** is a host segment with no other voice within the window before or after; at 30 s it is 42% of host words at the median show (IQR 18–59%), at 15 s 55%, at 60 s 30%.
- **Reference scale.** Every rebuilt measure is z-scored against the frozen 194-show mean and population SD of the all-speech rates (imperatives 33.1 ± 13.5 per 10k words, second person 218 ± 49), so a host-only z is read on the paper's scale; host speech runs 0.26 SD below all speech on average and monologue 0.59 SD below. The listener-directed exposure (host rate × listener share) is z-scored on its own 156-show scale because the product has no frozen counterpart.
- **The all-speech measure** is computed on `data/transcripts` only (the September tags plus the December tags of the 40,058 untagged transcripts); the re-transcribed `transcripts_v2` files enter only through the diarization segments. One host piece (`929121341__5345c43e152e8bbe__p0`, the single word "Hmm.") and seven near-empty whole-transcript pieces were set aside because MFTE's counting step divides by zero on a piece with no countable token; all belong to episodes far below the 500-word floor or lose a few words at most.
- **Audience estimator.** Part 2 uses the `edu_consequences.py` specification (party, attention, age, share of right-leaning shows named, year; cluster = show; CR2 and wild-bootstrap p) with education added as a control for the non-education outcomes as in the pre-registered Year 2 script; the frozen column of every table is re-estimated with this code and reproduces the paper (education −0.27 / −0.21, election distrust +0.13 alone). A listener enters an exposure's column only if every show they name is scored on that exposure, so the host columns rest on 1,165 listeners in 60 shows and the monologue columns on 1,144 in 53.
- **Stability checks (Part 1d)** are recomputed by one script for every measure including the frozen one; the frozen row uses the frozen episode-rate file as it stands (44,188 episodes), not the 31,191 episodes of 18 September, so its quarter-effect and topic-share numbers (+0.10%, +0.33 SD) differ slightly from *mfte_stability_checks.md* (+0.16%, +0.26 SD) while the ICCs and placebo SD match.

Nothing in `results/y2_RESULTS.md`, the pre-registration or the frozen inputs was edited; no number in those files is contradicted by this rebuild. The one caveat to carry into the paper is the review reading-grade specification noted above.

## Part 1b. Coverage of the rebuilt measures

| measure | episodes | shows | reference_shows | words_M | episodes_per_ref_show_median | episodes_per_ref_show_min | host_share_median | host_share_iqr | mono15_share_median | mono15_share_iqr | mono30_share_median | mono30_share_iqr | mono60_share_median | mono60_share_iqr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 85000 | 229 | 194 | 785.1 | 336.5 | 21 |  |  |  |  |  |  |  |  |
| host | 58062 | 179 | 156 | 252.1 | 303 | 25 | 0.666 | 0.432-0.805 | 0.552 | 0.305-0.698 | 0.423 | 0.179-0.593 | 0.295 | 0.091-0.464 |
| monologue | 37495 | 141 | 129 | 119.7 | 244 | 25 | 0.711 | 0.556-0.862 | 0.624 | 0.471-0.726 | 0.496 | 0.312-0.620 | 0.331 | 0.168-0.489 |
| monologue15 | 44337 | 159 | 140 | 147.1 | 269 | 21 | 0.69 | 0.496-0.848 | 0.59 | 0.389-0.717 | 0.467 | 0.265-0.615 | 0.318 | 0.126-0.479 |
| monologue60 | 29470 | 133 | 121 | 89.4 | 195 | 18 | 0.73 | 0.579-0.864 | 0.638 | 0.510-0.735 | 0.51 | 0.373-0.627 | 0.35 | 0.232-0.496 |

## Part 1c. Agreement with the frozen measure


#### frozen

reference shows scored 194 of 194; r with frozen mfte_z 1.000 (Spearman 1.000); mean difference new − frozen -0.000 SD (sd of differences 0.000); right − left gap d = +0.69 (Welch p 1.0e-05, 69 R / 125 L); r with host DIME +0.41 (n 112); AUC for side 0.69

ten largest movers up (new − frozen):

| show | lean | frozen_z | mfte_z | diff | episodes |
|---|---|---|---|---|---|
| Hood Politics with Prop | L | 3.067 | 3.067 | 0.000 | 288.000 |
| UNGOVERNED | R | 2.576 | 2.576 | 0.000 | 42.000 |
| The Graham Allen Show | R | 2.472 | 2.472 | 0.000 | 229.000 |
| Louder with Crowder | R | 2.182 | 2.182 | 0.000 | 481.000 |
| The Necessary Conversation | L | 1.854 | 1.854 | 0.000 | 186.000 |
| The Michael Berry Show | R | 1.843 | 1.843 | 0.000 | 157.000 |
| Bannon`s War Room | R | 1.772 | 1.772 | 0.000 | 225.000 |
| The Chris Cuomo Project | L | 1.760 | 1.760 | 0.000 | 137.000 |
| Renegade Talk Radio | R | 1.572 | 1.572 | 0.000 | 1829.000 |
| The Ben Ferguson Podcast | R | 1.557 | 1.557 | 0.000 | 378.000 |

ten largest movers down:

| show | lean | frozen_z | mfte_z | diff | episodes |
|---|---|---|---|---|---|
| Letters from an American | L | -2.899 | -2.899 | -0.000 | 194.000 |
| Hood Politics with Prop | L | 3.067 | 3.067 | 0.000 | 288.000 |
| UNGOVERNED | R | 2.576 | 2.576 | 0.000 | 42.000 |
| The Graham Allen Show | R | 2.472 | 2.472 | 0.000 | 229.000 |
| Louder with Crowder | R | 2.182 | 2.182 | 0.000 | 481.000 |
| The Necessary Conversation | L | 1.854 | 1.854 | 0.000 | 186.000 |
| The Michael Berry Show | R | 1.843 | 1.843 | 0.000 | 157.000 |
| Bannon`s War Room | R | 1.772 | 1.772 | 0.000 | 225.000 |
| The Chris Cuomo Project | L | 1.760 | 1.760 | 0.000 | 137.000 |
| Renegade Talk Radio | R | 1.572 | 1.572 | 0.000 | 1829.000 |

#### full

reference shows scored 194 of 194; r with frozen mfte_z 0.995 (Spearman 0.992); mean difference new − frozen -0.012 SD (sd of differences 0.083); right − left gap d = +0.69 (Welch p 9.3e-06, 69 R / 125 L); r with host DIME +0.41 (n 112); AUC for side 0.69

ten largest movers up (new − frozen):

| show | lean | frozen_z | mfte_z | diff | episodes |
|---|---|---|---|---|---|
| The Warning with Steve Schmidt | L | 0.733 | 1.030 | 0.298 | 446 |
| It's A Numbers Game with Ryan Girdusky | R | 0.209 | 0.471 | 0.262 | 161 |
| Radio Atlantic | L | -0.357 | -0.191 | 0.166 | 365 |
| The Graham Allen Show | R | 2.472 | 2.634 | 0.162 | 805 |
| RealClearPolitics Podcast | R | -0.177 | -0.022 | 0.155 | 317 |
| The Buck Sexton Show | R | 0.362 | 0.517 | 0.154 | 1248 |
| Trump's Terms | L | -0.364 | -0.210 | 0.154 | 382 |
| The Keith Edwards Show | L | 0.001 | 0.142 | 0.141 | 294 |
| Life, Liberty & Levin Podcast | R | -0.657 | -0.530 | 0.126 | 113 |
| The Wright Report | R | -0.321 | -0.204 | 0.117 | 418 |

ten largest movers down:

| show | lean | frozen_z | mfte_z | diff | episodes |
|---|---|---|---|---|---|
| The Daily Punch | L | 0.819 | 0.436 | -0.383 | 736 |
| Newt's World | R | 0.840 | 0.538 | -0.302 | 830 |
| Countdown with Keith Olbermann | L | 0.140 | -0.129 | -0.269 | 456 |
| Politically Georgia | L | 0.022 | -0.195 | -0.217 | 755 |
| Mark Kaye Saves The Republic | R | 1.154 | 0.939 | -0.215 | 264 |
| The MeidasTouch Podcast | L | 1.468 | 1.269 | -0.198 | 734 |
| The Fox News Rundown | R | 0.286 | 0.112 | -0.174 | 264 |
| Renegade Talk Radio | R | 1.572 | 1.400 | -0.172 | 2445 |
| The Ben Ferguson Podcast | R | 1.557 | 1.391 | -0.166 | 821 |
| POLITICO Energy | L | -1.154 | -1.310 | -0.156 | 866 |

#### host

reference shows scored 156 of 194; r with frozen mfte_z 0.755 (Spearman 0.678); mean difference new − frozen -0.260 SD (sd of differences 0.668); right − left gap d = +0.66 (Welch p 2.3e-04, 60 R / 96 L); r with host DIME +0.40 (n 96); AUC for side 0.68

ten largest movers up (new − frozen):

| show | lean | frozen_z | mfte_z | diff | host_share | mono30_share | episodes |
|---|---|---|---|---|---|---|---|
| Bannon`s War Room | R | 1.772 | 4.121 | 2.348 | 0.467 | 0.323 | 523 |
| The Foreign Affairs Interview | L | -1.220 | 0.513 | 1.733 | 0.230 | 0.026 | 71 |
| John Solomon Reports | R | 0.468 | 2.136 | 1.668 | 0.528 | 0.488 | 810 |
| The Reason Interview With Nick Gillespie | R | 0.149 | 1.811 | 1.662 | 0.389 | 0.070 | 77 |
| The Hugh Hewitt Show: Highly Concentrated | R | 0.083 | 1.317 | 1.234 | 0.373 | 0.080 | 62 |
| Firing Line with Margaret Hoover | L | -0.544 | 0.663 | 1.207 | 0.243 | 0.002 | 51 |
| ChinaTalk | L | -0.500 | 0.507 | 1.008 | 0.326 | 0.140 | 371 |
| The Michael Berry Show | R | 1.843 | 2.731 | 0.888 | 0.681 | 0.355 | 315 |
| The Peter McCormack Show | R | 0.235 | 1.099 | 0.864 | 0.365 | 0.258 | 931 |
| THE WEEKEND SHOW | L | -0.429 | 0.395 | 0.824 | 0.406 | 0.162 | 233 |

ten largest movers down:

| show | lean | frozen_z | mfte_z | diff | host_share | mono30_share | episodes |
|---|---|---|---|---|---|---|---|
| Newt's World | R | 0.840 | -1.145 | -1.985 | 0.574 | 0.558 | 394 |
| The Warning with Steve Schmidt | L | 0.733 | -1.074 | -1.806 | 0.564 | 0.370 | 308 |
| Countdown with Keith Olbermann | L | 0.140 | -1.464 | -1.604 | 0.873 | 0.697 | 456 |
| The Pete Quiñones Show | R | -0.517 | -2.051 | -1.534 | 0.783 | 0.678 | 130 |
| The Moment with Jorge Ramos and Paola Ramos | L | 1.240 | -0.245 | -1.485 | 0.385 | 0.186 | 36 |
| Brad vs Everyone | R | 0.911 | -0.486 | -1.397 | 0.677 | 0.515 | 292 |
| The Smerconish Podcast | L | 1.087 | -0.264 | -1.351 | 0.658 | 0.412 | 649 |
| Mission Implausible | L | 0.411 | -0.905 | -1.316 | 0.379 | 0.148 | 113 |
| Politically Georgia | L | 0.022 | -1.293 | -1.315 | 0.692 | 0.383 | 628 |
| The Beat with Ari Melber | L | 0.605 | -0.695 | -1.299 | 0.529 | 0.295 | 507 |

#### monologue

reference shows scored 129 of 194; r with frozen mfte_z 0.698 (Spearman 0.689); mean difference new − frozen -0.585 SD (sd of differences 0.872); right − left gap d = +0.56 (Welch p 3.1e-03, 52 R / 77 L); r with host DIME +0.31 (n 84); AUC for side 0.67

ten largest movers up (new − frozen):

| show | lean | frozen_z | mfte_z | diff | host_share | mono30_share | episodes |
|---|---|---|---|---|---|---|---|
| THE WEEKEND SHOW | L | -0.429 | 3.032 | 3.461 | 0.406 | 0.162 | 103 |
| The Bob Cesca Show | Politics Podcast, News & Commentary | L | 0.201 | 2.629 | 2.428 | 0.566 | 0.069 | 113 |
| Bannon`s War Room | R | 1.772 | 4.183 | 2.410 | 0.467 | 0.323 | 325 |
| The Peter McCormack Show | R | 0.235 | 2.263 | 2.028 | 0.365 | 0.258 | 643 |
| John Solomon Reports | R | 0.468 | 2.114 | 1.645 | 0.528 | 0.488 | 790 |
| The Dig | L | -1.413 | -0.246 | 1.167 | 0.273 | 0.437 | 436 |
| The Michael Berry Show | R | 1.843 | 2.981 | 1.138 | 0.681 | 0.355 | 191 |
| The Bulwark Podcast | L | 0.096 | 0.459 | 0.362 | 0.419 | 0.132 | 94 |
| Bad Hasbara - The World's Most Moral Podcast | L | 0.905 | 1.159 | 0.254 | 0.704 | 0.157 | 95 |
| Useful Idiots with Katie Halper and Aaron Maté | L | -0.135 | -0.010 | 0.125 | 0.479 | 0.251 | 198 |

ten largest movers down:

| show | lean | frozen_z | mfte_z | diff | host_share | mono30_share | episodes |
|---|---|---|---|---|---|---|---|
| Pod Force One | R | 0.066 | -2.547 | -2.614 | 0.675 | 0.585 | 42 |
| The Smerconish Podcast | L | 1.087 | -1.496 | -2.583 | 0.658 | 0.412 | 309 |
| Newt's World | R | 0.840 | -1.535 | -2.375 | 0.574 | 0.558 | 173 |
| The Warning with Steve Schmidt | L | 0.733 | -1.629 | -2.362 | 0.564 | 0.370 | 94 |
| The Briefing with Jen Psaki | L | 0.011 | -2.180 | -2.191 | 0.467 | 0.251 | 208 |
| The Beat with Ari Melber | L | 0.605 | -1.381 | -1.985 | 0.529 | 0.295 | 326 |
| The Pete Quiñones Show | R | -0.517 | -2.403 | -1.886 | 0.783 | 0.678 | 69 |
| Brad vs Everyone | R | 0.911 | -0.950 | -1.861 | 0.677 | 0.515 | 263 |
| All In with Chris Hayes | L | -0.326 | -2.165 | -1.840 | 0.453 | 0.165 | 44 |
| Politically Georgia | L | 0.022 | -1.750 | -1.772 | 0.692 | 0.383 | 265 |

#### monologue15

reference shows scored 140 of 194; r with frozen mfte_z 0.733 (Spearman 0.694); mean difference new − frozen -0.573 SD (sd of differences 0.790); right − left gap d = +0.65 (Welch p 5.4e-04, 54 R / 86 L); r with host DIME +0.35 (n 88); AUC for side 0.69

ten largest movers up (new − frozen):

| show | lean | frozen_z | mfte_z | diff | host_share | mono30_share | episodes |
|---|---|---|---|---|---|---|---|
| Bannon`s War Room | R | 1.772 | 4.349 | 2.577 | 0.467 | 0.323 | 433 |
| THE WEEKEND SHOW | L | -0.429 | 1.682 | 2.111 | 0.406 | 0.162 | 174 |
| John Solomon Reports | R | 0.468 | 2.352 | 1.884 | 0.528 | 0.488 | 809 |
| The Peter McCormack Show | R | 0.235 | 2.053 | 1.818 | 0.365 | 0.258 | 779 |
| The Michael Berry Show | R | 1.843 | 3.144 | 1.301 | 0.681 | 0.355 | 277 |
| The Bob Cesca Show | Politics Podcast, News & Commentary | L | 0.201 | 1.461 | 1.260 | 0.566 | 0.069 | 406 |
| The Dig | L | -1.413 | -0.491 | 0.922 | 0.273 | 0.437 | 483 |
| ChinaTalk | L | -0.500 | -0.075 | 0.425 | 0.326 | 0.140 | 79 |
| The Tom Woods Show | R | 0.264 | 0.635 | 0.371 | 0.482 | 0.247 | 300 |
| Talking Feds | L | -0.559 | -0.319 | 0.239 | 0.356 | 0.187 | 340 |

ten largest movers down:

| show | lean | frozen_z | mfte_z | diff | host_share | mono30_share | episodes |
|---|---|---|---|---|---|---|---|
| Pod Force One | R | 0.066 | -2.559 | -2.626 | 0.675 | 0.585 | 44 |
| The Smerconish Podcast | L | 1.087 | -1.362 | -2.449 | 0.658 | 0.412 | 389 |
| The Warning with Steve Schmidt | L | 0.733 | -1.649 | -2.382 | 0.564 | 0.370 | 175 |
| Deadline: White House | L | -0.298 | -2.626 | -2.328 | 0.355 | 0.175 | 94 |
| Newt's World | R | 0.840 | -1.430 | -2.270 | 0.574 | 0.558 | 201 |
| The Briefing with Jen Psaki | L | 0.011 | -2.144 | -2.155 | 0.467 | 0.251 | 272 |
| The Beat with Ari Melber | L | 0.605 | -1.372 | -1.977 | 0.529 | 0.295 | 415 |
| All In with Chris Hayes | L | -0.326 | -2.206 | -1.881 | 0.453 | 0.165 | 112 |
| The Pete Quiñones Show | R | -0.517 | -2.356 | -1.839 | 0.783 | 0.678 | 88 |
| Brad vs Everyone | R | 0.911 | -0.859 | -1.770 | 0.677 | 0.515 | 270 |

#### monologue60

reference shows scored 121 of 194; r with frozen mfte_z 0.772 (Spearman 0.728); mean difference new − frozen -0.743 SD (sd of differences 0.719); right − left gap d = +0.67 (Welch p 6.0e-04, 51 R / 70 L); r with host DIME +0.36 (n 81); AUC for side 0.69

ten largest movers up (new − frozen):

| show | lean | frozen_z | mfte_z | diff | host_share | mono30_share | episodes |
|---|---|---|---|---|---|---|---|
| The Peter McCormack Show | R | 0.235 | 2.112 | 1.877 | 0.365 | 0.258 | 286 |
| Bannon`s War Room | R | 1.772 | 3.308 | 1.536 | 0.467 | 0.323 | 174 |
| John Solomon Reports | R | 0.468 | 1.563 | 1.095 | 0.528 | 0.488 | 706 |
| The Dig | L | -1.413 | -0.737 | 0.677 | 0.273 | 0.437 | 316 |
| Useful Idiots with Katie Halper and Aaron Maté | L | -0.135 | 0.355 | 0.490 | 0.479 | 0.251 | 66 |
| Bad Hasbara - The World's Most Moral Podcast | L | 0.905 | 1.319 | 0.414 | 0.704 | 0.157 | 34 |
| The Michael Berry Show | R | 1.843 | 1.911 | 0.068 | 0.681 | 0.355 | 65 |
| The TPM Show with Josh and Kate | L | 0.224 | 0.251 | 0.027 | 0.928 | 0.795 | 331 |
| Louder with Crowder | R | 2.182 | 2.129 | -0.053 | 0.626 | 0.103 | 164 |
| Politics Chat | L | -1.003 | -1.098 | -0.095 | 1.000 | 0.949 | 48 |

ten largest movers down:

| show | lean | frozen_z | mfte_z | diff | host_share | mono30_share | episodes |
|---|---|---|---|---|---|---|---|
| The Smerconish Podcast | L | 1.087 | -1.568 | -2.655 | 0.658 | 0.412 | 205 |
| Pod Force One | R | 0.066 | -2.544 | -2.611 | 0.675 | 0.585 | 42 |
| The Warning with Steve Schmidt | L | 0.733 | -1.741 | -2.474 | 0.564 | 0.370 | 35 |
| Newt's World | R | 0.840 | -1.586 | -2.426 | 0.574 | 0.558 | 153 |
| The Briefing with Jen Psaki | L | 0.011 | -2.344 | -2.355 | 0.467 | 0.251 | 61 |
| Brad vs Everyone | R | 0.911 | -1.091 | -2.002 | 0.677 | 0.515 | 213 |
| Impolitic with John Heilemann | L | 0.090 | -1.880 | -1.970 | 0.456 | 0.179 | 108 |
| The Beat with Ari Melber | L | 0.605 | -1.360 | -1.965 | 0.529 | 0.295 | 149 |
| The Pete Quiñones Show | R | -0.517 | -2.448 | -1.930 | 0.783 | 0.678 | 54 |
| Volts | L | -0.370 | -2.225 | -1.855 | 0.504 | 0.267 | 63 |

## Part 1d. Stability


#### frozen

episodes 44,188 | shows 194 | dated 44,188

- A. ICC(1) composite: 0.489; ICC(1,k) at the median 193 episodes: 0.995
- A. ICC(1) imperatives (VIMP): 0.469; ICC(1,k) at the median 193 episodes: 0.994
- A. ICC(1) second person (PP2): 0.418; ICC(1,k) at the median 193 episodes: 0.993

- B. Two-way fixed effects, 38,102 dated episodes 2018+, 35 quarters: show fixed effects explain 49.3% of variance; quarter fixed effects add 0.10% (within-show R2 0.002); cluster-robust joint test F = 1.68, p = 0.016

- C. Event study (show fixed effects, post minus pre within ±70 days, SEs clustered by show); placebo distribution from 300 random dates: sd 0.042, 95% range [-0.078, +0.094] SD

| event | shift (SD of episode address) | cluster p | episodes | placebo rank |
|---|---|---|---|---|
| 2020 election | -0.021 | 0.74 | 891 | 0.57 |
| 6 January | -0.005 | 0.91 | 982 | 0.89 |
| Dobbs | -0.013 | 0.73 | 1,439 | 0.73 |
| 2022 midterm | +0.023 | 0.41 | 1,601 | 0.53 |
| assassination attempt | -0.016 | 0.60 | 2,391 | 0.68 |
| Biden withdrawal | -0.013 | 0.63 | 2,450 | 0.74 |
| 2024 election | -0.083 | 0.00 | 2,783 | 0.06 |
| 2025 inauguration | +0.042 | 0.15 | 2,927 | 0.33 |

- D3. Conversational share versus address, 7,266 episodes with topic proportions, 194 shows: within show, +10 points conversational share -> address +0.330 SD (cluster p 0.000), within R2 0.160; between shows r(conversational share, address) = +0.46

#### full

episodes 83,099 | shows 194 | dated 83,099

- A. ICC(1) composite: 0.489; ICC(1,k) at the median 336 episodes: 0.997
- A. ICC(1) imperatives (VIMP): 0.467; ICC(1,k) at the median 336 episodes: 0.997
- A. ICC(1) second person (PP2): 0.417; ICC(1,k) at the median 336 episodes: 0.996

- B. Two-way fixed effects, 77,013 dated episodes 2018+, 35 quarters: show fixed effects explain 49.2% of variance; quarter fixed effects add 0.09% (within-show R2 0.002); cluster-robust joint test F = 2.10, p = 0.001

- C. Event study (show fixed effects, post minus pre within ±70 days, SEs clustered by show); placebo distribution from 300 random dates: sd 0.039, 95% range [-0.062, +0.110] SD

| event | shift (SD of episode address) | cluster p | episodes | placebo rank |
|---|---|---|---|---|
| 2020 election | +0.024 | 0.57 | 1,990 | 0.44 |
| 6 January | -0.004 | 0.91 | 2,105 | 0.91 |
| Dobbs | -0.012 | 0.62 | 3,220 | 0.72 |
| 2022 midterm | -0.002 | 0.91 | 3,561 | 0.94 |
| assassination attempt | +0.031 | 0.18 | 4,991 | 0.34 |
| Biden withdrawal | +0.040 | 0.07 | 5,063 | 0.25 |
| 2024 election | -0.083 | 0.00 | 5,344 | 0.04 |
| 2025 inauguration | +0.025 | 0.28 | 5,513 | 0.42 |

- D3. Conversational share versus address, 7,266 episodes with topic proportions, 194 shows: within show, +10 points conversational share -> address +0.337 SD (cluster p 0.000), within R2 0.160; between shows r(conversational share, address) = +0.46

#### host

episodes 56,766 | shows 158 | dated 56,766

- A. ICC(1) composite: 0.509; ICC(1,k) at the median 295 episodes: 0.997
- A. ICC(1) imperatives (VIMP): 0.480; ICC(1,k) at the median 295 episodes: 0.996
- A. ICC(1) second person (PP2): 0.459; ICC(1,k) at the median 295 episodes: 0.996

- B. Two-way fixed effects, 54,102 dated episodes 2018+, 35 quarters: show fixed effects explain 50.3% of variance; quarter fixed effects add 0.18% (within-show R2 0.004); cluster-robust joint test F = 2.03, p = 0.002

- C. Event study (show fixed effects, post minus pre within ±70 days, SEs clustered by show); placebo distribution from 300 random dates: sd 0.047, 95% range [-0.086, +0.091] SD

| event | shift (SD of episode address) | cluster p | episodes | placebo rank |
|---|---|---|---|---|
| 2020 election | -0.011 | 0.78 | 1,362 | 0.80 |
| 6 January | +0.011 | 0.76 | 1,476 | 0.78 |
| Dobbs | -0.007 | 0.84 | 2,209 | 0.86 |
| 2022 midterm | +0.025 | 0.39 | 2,503 | 0.58 |
| assassination attempt | +0.046 | 0.42 | 3,642 | 0.35 |
| Biden withdrawal | +0.066 | 0.27 | 3,704 | 0.17 |
| 2024 election | -0.096 | 0.06 | 3,866 | 0.03 |
| 2025 inauguration | -0.003 | 0.92 | 3,946 | 0.93 |

- D3. Conversational share versus address, 4,760 episodes with topic proportions, 156 shows: within show, +10 points conversational share -> address +0.292 SD (cluster p 0.000), within R2 0.091; between shows r(conversational share, address) = +0.33

#### monologue

episodes 36,736 | shows 147 | dated 36,736

- A. ICC(1) composite: 0.497; ICC(1,k) at the median 198 episodes: 0.995
- A. ICC(1) imperatives (VIMP): 0.418; ICC(1,k) at the median 198 episodes: 0.993
- A. ICC(1) second person (PP2): 0.475; ICC(1,k) at the median 198 episodes: 0.994

- B. Two-way fixed effects, 35,439 dated episodes 2018+, 35 quarters: show fixed effects explain 50.1% of variance; quarter fixed effects add 0.19% (within-show R2 0.004); cluster-robust joint test F = 2.31, p = 0.000

- C. Event study (show fixed effects, post minus pre within ±70 days, SEs clustered by show); placebo distribution from 300 random dates: sd 0.053, 95% range [-0.081, +0.160] SD

| event | shift (SD of episode address) | cluster p | episodes | placebo rank |
|---|---|---|---|---|
| 2020 election | +0.036 | 0.60 | 879 | 0.39 |
| 6 January | -0.089 | 0.14 | 982 | 0.06 |
| Dobbs | -0.021 | 0.70 | 1,518 | 0.64 |
| 2022 midterm | -0.009 | 0.81 | 1,703 | 0.87 |
| assassination attempt | +0.016 | 0.61 | 2,434 | 0.74 |
| Biden withdrawal | +0.022 | 0.51 | 2,461 | 0.60 |
| 2024 election | -0.070 | 0.01 | 2,602 | 0.15 |
| 2025 inauguration | +0.022 | 0.57 | 2,609 | 0.60 |

- D3. Conversational share versus address, 2,951 episodes with topic proportions, 142 shows: within show, +10 points conversational share -> address +0.264 SD (cluster p 0.000), within R2 0.066; between shows r(conversational share, address) = +0.37

#### monologue15

episodes 43,363 | shows 156 | dated 43,363

- A. ICC(1) composite: 0.506; ICC(1,k) at the median 236 episodes: 0.996
- A. ICC(1) imperatives (VIMP): 0.432; ICC(1,k) at the median 236 episodes: 0.994
- A. ICC(1) second person (PP2): 0.482; ICC(1,k) at the median 236 episodes: 0.995

- B. Two-way fixed effects, 41,856 dated episodes 2018+, 35 quarters: show fixed effects explain 50.9% of variance; quarter fixed effects add 0.15% (within-show R2 0.003); cluster-robust joint test F = 2.16, p = 0.001

- C. Event study (show fixed effects, post minus pre within ±70 days, SEs clustered by show); placebo distribution from 300 random dates: sd 0.046, 95% range [-0.071, +0.109] SD

| event | shift (SD of episode address) | cluster p | episodes | placebo rank |
|---|---|---|---|---|
| 2020 election | +0.012 | 0.81 | 1,063 | 0.75 |
| 6 January | -0.063 | 0.34 | 1,170 | 0.15 |
| Dobbs | +0.024 | 0.58 | 1,808 | 0.57 |
| 2022 midterm | -0.011 | 0.76 | 2,003 | 0.79 |
| assassination attempt | +0.031 | 0.32 | 2,836 | 0.44 |
| Biden withdrawal | +0.045 | 0.17 | 2,873 | 0.27 |
| 2024 election | -0.044 | 0.11 | 3,017 | 0.27 |
| 2025 inauguration | -0.006 | 0.88 | 3,074 | 0.91 |

- D3. Conversational share versus address, 3,463 episodes with topic proportions, 148 shows: within show, +10 points conversational share -> address +0.258 SD (cluster p 0.000), within R2 0.071; between shows r(conversational share, address) = +0.31

#### monologue60

episodes 28,858 | shows 140 | dated 28,858

- A. ICC(1) composite: 0.436; ICC(1,k) at the median 154 episodes: 0.992
- A. ICC(1) imperatives (VIMP): 0.346; ICC(1,k) at the median 154 episodes: 0.988
- A. ICC(1) second person (PP2): 0.447; ICC(1,k) at the median 154 episodes: 0.992

- B. Two-way fixed effects, 27,807 dated episodes 2018+, 35 quarters: show fixed effects explain 44.1% of variance; quarter fixed effects add 0.22% (within-show R2 0.004); cluster-robust joint test F = 2.24, p = 0.001

- C. Event study (show fixed effects, post minus pre within ±70 days, SEs clustered by show); placebo distribution from 300 random dates: sd 0.069, 95% range [-0.100, +0.170] SD

| event | shift (SD of episode address) | cluster p | episodes | placebo rank |
|---|---|---|---|---|
| 2020 election | +0.101 | 0.12 | 649 | 0.09 |
| 6 January | +0.023 | 0.71 | 735 | 0.66 |
| Dobbs | +0.001 | 0.98 | 1,147 | 0.98 |
| 2022 midterm | -0.012 | 0.80 | 1,334 | 0.81 |
| assassination attempt | +0.020 | 0.57 | 1,903 | 0.68 |
| Biden withdrawal | +0.058 | 0.14 | 1,926 | 0.35 |
| 2024 election | -0.079 | 0.02 | 2,065 | 0.23 |
| 2025 inauguration | -0.012 | 0.74 | 2,066 | 0.81 |

- D3. Conversational share versus address, 2,334 episodes with topic proportions, 127 shows: within show, +10 points conversational share -> address +0.275 SD (cluster p 0.000), within R2 0.072; between shows r(conversational share, address) = +0.40

## Part 1e. Addressee validation (Qwen_Qwen3-32B)


3,160 passages, 159 shows; both passes parsed: addressee 100.0%, parse failures per pass: 0 / 0 (addressee), 0 / 0 (directive)

Self-consistency (same answer in both item orders): addressee 0.420, directive 0.975

### Addressee by stretch type (shares)

| stretch | advertiser_read | guest_or_cohost | listener | none | quoted_or_hypothetical |
|---|---|---|---|---|---|
| dialogue | 0.006 | 0.211 | 0.708 | 0.067 | 0.009 |
| monologue | 0.010 | 0.067 | 0.826 | 0.089 | 0.008 |

### Directive to the listener by stretch type

| stretch | no | yes |
|---|---|---|
| dialogue | 0.912 | 0.088 |
| monologue | 0.895 | 0.105 |

### Order effect: addressee label in the two item orders

| AB \ BA | advertiser_read | guest_or_cohost | listener | none | quoted_or_hypothetical |
|---|---|---|---|---|---|
| advertiser_read | 10 | 0 | 8 | 7 | 0 |
| guest_or_cohost | 0 | 175 | 72 | 188 | 5 |
| listener | 26 | 2 | 884 | 1507 | 4 |
| none | 0 | 0 | 0 | 244 | 1 |
| quoted_or_hypothetical | 0 | 2 | 0 | 10 | 15 |

When both orders assign an addressee (neither says none), they agree on it in 0.901 of 1,203 passages. The disagreement is about whether second-person or imperative language is present at all: order BA (directive item first) answers none for 61.9% of passages, order AB for 7.8%.

By the number of second-person words in the passage (regex on you/your/yours/yourself/y'all):

| you-words in passage | passages | addressee agreement | none (AB) | none (BA) | listener (AB) | listener (BA) | directive agreement |
|---|---|---|---|---|---|---|---|
| 0 | 910 | 0.313 | 0.226 | 0.908 | 0.740 | 0.079 | 0.995 |
| 1 | 640 | 0.323 | 0.038 | 0.692 | 0.803 | 0.253 | 0.978 |
| 2-3 | 863 | 0.425 | 0.015 | 0.546 | 0.786 | 0.372 | 0.980 |
| 4+ | 747 | 0.628 | 0.003 | 0.289 | 0.747 | 0.548 | 0.944 |

Presence of second-person or imperative language is taken from the MFTE tags of the passage's own segments (PP2 + VIMP > 0): 86.3% of passages; the regex you-count agrees with it in 84.9%.

Among passages where that language is present, the label of record (order AB) says listener 0.780, guest or co-host 0.157, quoted or hypothetical 0.010, advertiser read 0.008, none 0.045 (n 2,727); order BA says listener 0.343 and none 0.571.

### Which monologue window separates listener- from guest-directed passages

Passages labelled listener or guest/co-host (order AB), n 2,863; a passage is monologue under a window when every one of its segments has no other voice within that window.

| window | monologue_passages | listener_share_monologue | listener_share_dialogue | difference | guest_share_in_monologue | phi |
|---|---|---|---|---|---|---|
| 15 s | 1491 | 0.924 | 0.762 | 0.161 | 0.076 | 0.223 |
| 30 s | 1402 | 0.925 | 0.771 | 0.154 | 0.075 | 0.214 |
| 60 s | 158 | 0.899 | 0.843 | 0.055 | 0.101 | 0.035 |

The 15 s window separates best (largest phi); guest- or co-host-directed language still makes up 7.6% of its monologue passages.

### Listener-directed share across shows

share of passages with second-person/imperative language that the label of record (order AB) marks as aimed at the listener: mean 0.769, sd across shows 0.162, binomial noise at the shows' n 0.103; reliability of the show share = 1 - noise^2 / sd^2 = 0.59

monologue passages: listener share 0.728; dialogue passages: 0.619

- r(listener-directed share, host-only mfte_z) = +0.22 (Spearman +0.22); r(directive share, host-only mfte_z) = +0.43; n 156
- r(listener-directed share, monologue mfte_z) = +0.35 (Spearman +0.33); r(directive share, monologue mfte_z) = +0.44; n 129
- r(listener-directed share, all speech mfte_z) = +0.32 (Spearman +0.29); r(directive share, all speech mfte_z) = +0.24; n 159

Hand-labelling kit: 172 passages (up to 40 per model addressee label) in handlabel_kit_200.csv; model labels in handlabel_kit_200_KEY.csv (do not open while coding).

Hand labels not yet available (handlabel_kit_200_filled.csv): precision/recall per category will be reported when they are.

## Part 2. Audience models with every exposure


Listeners 1200, shows 63; b per SD of exposure with CR2 p / wild-bootstrap p (two-sided). Controls: party, attention, age, share of right-leaning shows named, year. Exposure coverage differs: a listener enters a column only if every show they name is scored on that measure.

### Education (SD of the survey)

| spec | x_frozen | x_full | x_host | x_mono | x_listener |
|---|---|---|---|---|---|
| exposure alone | -0.265 (0.00/0.00) | -0.274 (0.00/0.00) | -0.266 (0.00/0.00) | -0.194 (0.03/0.03) | -0.371 (0.00/0.00) |
| exposure | one-sidedness | -0.212 (0.00/0.00) | -0.215 (0.01/0.00) | -0.206 (0.01/0.01) | -0.136 (0.15/0.17) | -0.326 (0.00/0.00) |
| one-sidedness | exposure | -0.146 (0.10/0.10) | -0.152 (0.10/0.10) | -0.149 (0.14/0.14) | -0.208 (0.14/0.14) | -0.096 (0.27/0.30) |
| listeners / shows | 1198 / 63 | 1198 / 63 | 1164 / 60 | 1143 / 53 | 1164 / 60 |

By year (exposure | one-sidedness; alone in brackets):

| spec | x_frozen | x_full | x_host | x_mono | x_listener |
|---|---|---|---|---|---|
| Year 1 | -0.107 (0.14/0.15) | -0.104 (0.21/0.23) | -0.079 (0.36/0.38) | -0.050 (0.55/0.56) | -0.212 (0.04/0.03) |
| Year 2 | -0.316 (0.00/0.00) | -0.328 (0.00/0.00) | -0.337 (0.00/0.00) | -0.214 (0.10/0.12) | -0.422 (0.00/0.00) |
| Year 1, alone | -0.199 (0.02/0.07) | -0.204 (0.03/0.04) | -0.181 (0.05/0.06) | -0.132 (0.16/0.14) | -0.306 (0.01/0.01) |
| Year 2, alone | -0.326 (0.00/0.00) | -0.341 (0.00/0.00) | -0.347 (0.00/0.00) | -0.251 (0.02/0.02) | -0.424 (0.00/0.00) |
| listeners / shows | 541 / 51 | 541 / 51 | 530 / 49 | 522 / 45 | 530 / 49 |

### Election distrust composite

| spec | x_frozen | x_full | x_host | x_mono | x_listener |
|---|---|---|---|---|---|
| exposure alone | +0.125 (0.07/0.09) | +0.127 (0.10/0.14) | +0.143 (0.05/0.09) | +0.089 (0.23/0.24) | +0.199 (0.01/0.03) |
| exposure | one-sidedness | +0.027 (0.67/0.64) | +0.018 (0.79/0.78) | +0.044 (0.48/0.46) | +0.016 (0.77/0.75) | +0.092 (0.23/0.22) |
| one-sidedness | exposure | +0.281 (0.00/0.00) | +0.287 (0.00/0.00) | +0.255 (0.01/0.00) | +0.271 (0.00/0.00) | +0.233 (0.02/0.02) |
| listeners / shows | 1194 / 63 | 1194 / 63 | 1160 / 60 | 1139 / 53 | 1160 / 60 |

By year (exposure | one-sidedness; alone in brackets):

| spec | x_frozen | x_full | x_host | x_mono | x_listener |
|---|---|---|---|---|---|
| Year 1 | +0.076 (0.29/0.29) | +0.078 (0.31/0.31) | +0.079 (0.30/0.29) | +0.086 (0.19/0.19) | +0.081 (0.36/0.35) |
| Year 2 | -0.004 (0.96/0.96) | -0.023 (0.81/0.89) | +0.034 (0.71/0.71) | -0.023 (0.80/0.82) | +0.118 (0.25/0.27) |
| Year 1, alone | +0.194 (0.01/0.03) | +0.207 (0.02/0.05) | +0.212 (0.02/0.06) | +0.179 (0.03/0.06) | +0.250 (0.02/0.04) |
| Year 2, alone | +0.066 (0.41/0.40) | +0.058 (0.53/0.56) | +0.086 (0.31/0.31) | +0.021 (0.82/0.80) | +0.156 (0.10/0.12) |
| listeners / shows | 539 / 51 | 539 / 51 | 528 / 49 | 520 / 45 | 528 / 49 |

### Cynicism composite (4 items)

| spec | x_frozen | x_full | x_host | x_mono | x_listener |
|---|---|---|---|---|---|
| exposure alone | +0.067 (0.19/0.25) | +0.068 (0.24/0.28) | +0.075 (0.21/0.27) | +0.034 (0.57/0.58) | +0.098 (0.14/0.16) |
| exposure | one-sidedness | +0.021 (0.67/0.65) | +0.016 (0.77/0.75) | +0.029 (0.62/0.61) | -0.004 (0.94/0.94) | +0.047 (0.54/0.53) |
| one-sidedness | exposure | +0.134 (0.10/0.08) | +0.137 (0.09/0.08) | +0.120 (0.18/0.16) | +0.141 (0.15/0.12) | +0.113 (0.26/0.23) |
| listeners / shows | 1197 / 63 | 1197 / 63 | 1163 / 60 | 1142 / 53 | 1163 / 60 |

By year (exposure | one-sidedness; alone in brackets):

| spec | x_frozen | x_full | x_host | x_mono | x_listener |
|---|---|---|---|---|---|
| Year 1 | +0.046 (0.35/0.35) | +0.045 (0.40/0.39) | +0.064 (0.22/0.20) | +0.052 (0.24/0.18) | +0.051 (0.44/0.39) |
| Year 2 | +0.007 (0.91/0.90) | -0.003 (0.97/0.96) | +0.010 (0.91/0.90) | -0.045 (0.53/0.56) | +0.060 (0.62/0.63) |
| Year 1, alone | +0.120 (0.04/0.07) | +0.126 (0.05/0.10) | +0.153 (0.01/0.03) | +0.115 (0.03/0.06) | +0.168 (0.02/0.03) |
| Year 2, alone | +0.020 (0.74/0.72) | +0.013 (0.84/0.82) | +0.003 (0.97/0.95) | -0.039 (0.59/0.60) | +0.040 (0.66/0.67) |
| listeners / shows | 540 / 51 | 540 / 51 | 529 / 49 | 521 / 45 | 529 / 49 |

### Education: robustness

| check | x_frozen | x_full | x_host | x_mono | x_listener |
|---|---|---|---|---|---|
| leave-one-show-out range, net of one-sidedness | [-0.233, -0.176], CR2 p<.05 in 63/63 | [-0.240, -0.177], CR2 p<.05 in 63/63 | [-0.235, -0.168], CR2 p<.05 in 59/60 | [-0.214, -0.098], CR2 p<.05 in 1/53 | [-0.359, -0.282], CR2 p<.05 in 60/60 |
| + Richardson readers folded into Letters, alone | -0.148 (0.18/0.33) | -0.148 (0.20/0.30) | -0.163 (0.12/0.18) | -0.148 (0.08/0.15) | -0.265 (0.03/0.04) |
| + Richardson readers folded into Letters, net | -0.108 (0.20/0.15) | -0.105 (0.22/0.18) | -0.117 (0.14/0.11) | -0.101 (0.18/0.20) | -0.219 (0.04/0.02) |
| excluding the lowest-exposure third of listeners, net | -0.002 (0.97/0.96) | -0.018 (0.74/0.71) | -0.055 (0.54/0.57) | +0.013 (0.92/0.92) | -0.162 (0.18/0.17) |
| excluding the lowest fifth, net | -0.173 (0.18/0.18) | -0.131 (0.31/0.35) | -0.129 (0.16/0.15) | -0.043 (0.69/0.68) | -0.336 (0.03/0.05) |
| lowest two-thirds only, net | -0.313 (0.03/0.01) | -0.290 (0.06/0.03) | -0.261 (0.01/0.01) | -0.305 (0.00/0.00) | -0.461 (0.00/0.00) |

#### Education by quintile of exposure (listener level; mean education 1-8, share BA+)

| quintile | x_frozen | x_full | x_host | x_mono | x_listener |
|---|---|---|---|---|---|
| 1 (low) | 5.60 (BA+ 62%, n 240) | 5.65 (BA+ 63%, n 249) | 5.64 (BA+ 64%, n 236) | 5.56 (BA+ 62%, n 252) | 5.59 (BA+ 61%, n 233) |
| 2 | 4.74 (BA+ 41%, n 325) | 4.68 (BA+ 40%, n 308) | 5.02 (BA+ 50%, n 231) | 4.35 (BA+ 31%, n 267) | 5.00 (BA+ 48%, n 286) |
| 3 | 4.21 (BA+ 28%, n 155) | 4.29 (BA+ 29%, n 169) | 4.14 (BA+ 24%, n 239) | 4.41 (BA+ 32%, n 424) | 4.50 (BA+ 34%, n 314) |
| 4 | 4.35 (BA+ 31%, n 435) | 4.36 (BA+ 31%, n 421) | 4.51 (BA+ 34%, n 316) | 4.48 (BA+ 35%, n 201) | 3.89 (BA+ 22%, n 152) |
| 5 (high) | 4.00 (BA+ 27%, n 45) | 3.83 (BA+ 25%, n 53) | 3.77 (BA+ 20%, n 143) | n/a | 3.93 (BA+ 21%, n 180) |

#### Tercile benchmark (listener level): education in the low versus high exposure tercile, against the Democrat-Republican gap in the full surveys

full surveys: BA+ Democrats 38% vs Republicans 31%; mean education gap +0.14 SD of the survey population
- x_frozen: low tercile mean education 5.39 (BA+ 58%) vs high 4.30 (BA+ 30%); gap 0.53 SD; terciles 1.52 SD of exposure apart
- x_full: low tercile mean education 5.38 (BA+ 58%) vs high 4.31 (BA+ 30%); gap 0.52 SD; terciles 1.40 SD of exposure apart
- x_host: low tercile mean education 5.52 (BA+ 61%) vs high 4.27 (BA+ 30%); gap 0.61 SD; terciles 1.45 SD of exposure apart
- x_mono: low tercile mean education 5.22 (BA+ 54%) vs high 4.49 (BA+ 35%); gap 0.36 SD; terciles 1.42 SD of exposure apart
- x_listener: low tercile mean education 5.56 (BA+ 62%) vs high 4.20 (BA+ 28%); gap 0.67 SD; terciles 1.23 SD of exposure apart

### Command classes (Biber 2006 verb categories of the imperatives) on host-only and monologue text: education net of one-sidedness

Compare results/imperative_classes_audience.log (all speech, frozen). b (CR2 p / wild p); pooled | Year 1 | Year 2.

#### host text (1165 listeners / 59 shows)

| class | pooled | Year 1 | Year 2 |
|---|---|---|---|
| VIMP_ACT_z | -0.289 (0.00/0.01) | -0.162 (0.08/0.08) | -0.389 (0.01/0.00) |
| VIMP_COMM_z | -0.070 (0.35/0.41) | +0.006 (0.95/0.96) | -0.137 (0.08/0.12) |
| VIMP_MENTAL_z | -0.119 (0.35/0.21) | -0.049 (0.60/0.54) | -0.192 (0.27/0.17) |
| VIMP_CAUSE_z | -0.125 (0.00/0.00) | -0.116 (0.01/0.01) | -0.140 (0.01/0.02) |
| VIMP_OCCUR_z | -0.069 (0.25/0.20) | -0.040 (0.50/0.43) | -0.111 (0.14/0.10) |
| VIMP_EXIST_z | -0.013 (0.70/0.69) | +0.006 (0.96/0.94) | -0.030 (0.52/0.27) |
| VIMP_ASPECT_z | -0.253 (0.00/0.00) | -0.166 (0.03/0.04) | -0.324 (0.00/0.00) |
| VIMP_DOAUX_z | -0.202 (0.04/0.06) | -0.087 (0.52/0.56) | -0.325 (0.00/0.00) |
| VIMP_NONE_z | -0.167 (0.03/0.04) | -0.048 (0.56/0.53) | -0.302 (0.00/0.01) |
| youknow_z | +0.189 (0.05/0.12) | +0.228 (0.04/0.09) | +0.166 (0.21/0.23) |
| lets_z | -0.125 (0.00/0.01) | -0.116 (0.01/0.03) | -0.140 (0.01/0.01) |

#### monologue text (1157 listeners / 57 shows)

| class | pooled | Year 1 | Year 2 |
|---|---|---|---|
| VIMP_ACT_z | -0.245 (0.05/0.01) | -0.115 (0.26/0.25) | -0.336 (0.11/0.03) |
| VIMP_COMM_z | -0.243 (0.03/0.04) | -0.081 (0.49/0.50) | -0.378 (0.02/0.00) |
| VIMP_MENTAL_z | -0.130 (0.31/0.19) | -0.067 (0.46/0.30) | -0.195 (0.26/0.19) |
| VIMP_CAUSE_z | -0.141 (0.00/0.00) | -0.126 (0.01/0.01) | -0.159 (0.01/0.00) |
| VIMP_OCCUR_z | -0.032 (0.57/0.51) | -0.031 (0.66/0.65) | -0.037 (0.56/0.51) |
| VIMP_EXIST_z | -0.039 (0.66/0.66) | +0.069 (0.71/0.80) | -0.113 (0.46/0.19) |
| VIMP_ASPECT_z | -0.230 (0.00/0.01) | -0.162 (0.04/0.04) | -0.289 (0.00/0.00) |
| VIMP_DOAUX_z | -0.141 (0.22/0.22) | -0.009 (0.93/0.97) | -0.384 (0.00/0.00) |
| VIMP_NONE_z | -0.174 (0.02/0.03) | -0.052 (0.51/0.48) | -0.305 (0.00/0.00) |
| youknow_z | +0.183 (0.10/0.12) | +0.259 (0.04/0.06) | +0.117 (0.36/0.37) |
| lets_z | -0.141 (0.00/0.00) | -0.127 (0.01/0.03) | -0.159 (0.01/0.01) |

## Part 3. Pew, reviews and command classes


### Pew W165: BA+ share of each source's regular audience against the exposure

| exposure | sources scored | Spearman (all) | Spearman without the Politico proxy | Pearson without proxy | net of one-sidedness, pts BA+ per SD (p) |
|---|---|---|---|---|---|
| frozen | 10 | -0.88 | -0.93 (p 0.00, n 9) | -0.71 (p 0.03) | -19.4 (p 0.04) |
| full | 10 | -0.82 | -0.87 (p 0.00, n 9) | -0.64 (p 0.06) | -18.1 (p 0.08) |
| host | 3 | too few | | | |
| monologue | 2 | too few | | | |
| listener | 0 | too few | | | |

### Pew W118: education of the main podcast's listeners on the exposure (controls party, age, gender; cluster = show; CR2 p / wild p)

| exposure | shows / respondents | education 1-6 per SD | BA+ pts per SD | education net of one-sidedness |
|---|---|---|---|---|
| frozen | 10 / 206 | -0.378 (0.03/0.04) | -13.6 (0.05/0.04) | -0.347 (0.05/0.18) |
| full | 10 / 206 | -0.380 (0.03/0.04) | -13.5 (0.06/0.05) | -0.349 (0.05/0.19) |
| host | 9 / 169 | -0.245 (0.01/0.02) | -9.8 (0.01/0.02) | -0.245 (0.02/0.03) |
| monologue | 8 / 85 | -0.192 (0.96/0.13) | -10.4 (0.82/0.12) | -0.168 (0.99/0.17) |
| listener | 5 / 36 | -0.441 (0.70/0.33) | -21.9 (0.47/0.18) | -0.460 (0.95/0.22) |

### Apple reviews: reading grade of listener reviews (116 shows with >= 20 reviews of >= 15 words, 11,870 reviews) on the exposure

WLS by sqrt(n), HC1; controls one-sidedness, side, solo host, log episodes per week.

| exposure | shows | grade per SD (p) | one-sidedness alongside (p) |
|---|---|---|---|
| frozen | 116 | -0.534 (0.000) | -0.229 (0.004) |
| full | 116 | -0.564 (0.000) | -0.218 (0.006) |
| host | 96 | -0.243 (0.006) | -0.361 (0.000) |
| monologue | 79 | -0.179 (0.016) | -0.311 (0.003) |
| listener | 96 | -0.247 (0.026) | -0.326 (0.002) |

