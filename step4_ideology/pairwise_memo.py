#!/usr/bin/env python3
"""Methods memo on the pairwise ideology scale, for the advisor.
Builds results/pairwise_methods_memo.pdf from the numbers in results/pairwise_*.md
(typed in below, not parsed) and the prompts in pairwise_scale.py / pairwise_variants.py.
    .venv/bin/python step4_ideology/pairwise_memo.py
"""
from pathlib import Path
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "step4_ideology"))
import pairwise_scale as ps  # noqa: E402
import pairwise_variants as pv  # noqa: E402
import pairwise_issue as pi  # noqa: E402

OUT = ROOT / "results/pairwise_methods_memo.pdf"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceBefore=14, spaceAfter=6, fontName="Helvetica-Bold")
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, fontName="Helvetica-Bold")
B = ParagraphStyle("b", parent=ss["Normal"], fontSize=10, leading=13.5, spaceAfter=6, alignment=TA_LEFT)
BI = ParagraphStyle("bi", parent=B, leftIndent=14, bulletIndent=4, spaceAfter=3)
SM = ParagraphStyle("sm", parent=B, fontSize=8.5, leading=11, textColor=colors.HexColor("#444444"))
TITLE = ParagraphStyle("t", parent=ss["Title"], fontSize=18, leading=22, spaceAfter=4, alignment=TA_LEFT)
SUB = ParagraphStyle("s", parent=B, fontSize=10, textColor=colors.HexColor("#444444"), spaceAfter=14)
CODE = ParagraphStyle("c", parent=ss["Code"], fontSize=7.8, leading=9.6, leftIndent=8, backColor=colors.HexColor("#f4f4f2"),
                      borderPadding=5, spaceBefore=4, spaceAfter=8)
TC = ParagraphStyle("tc", parent=B, fontSize=8.5, leading=10.5, spaceAfter=0)
TH = ParagraphStyle("th", parent=TC, fontName="Helvetica-Bold")


def P(t, st=B):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(t, BI, bulletText="•") for t in items]


def table(rows, widths=None, header=True):
    data = [[Paragraph(str(c), TH if (header and i == 0) else TC) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    st = [("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9e9e4")))
    t.setStyle(TableStyle(st))
    return t


def img(name, w):
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image
    p = ROOT / "figures" / name; iw, ih = ImageReader(str(p)).getSize()
    return Image(str(p), width=w, height=w * ih / iw)


def code(s):
    import textwrap
    lines = []
    for line in s.strip("\n").splitlines():
        lines += textwrap.wrap(line, 98, subsequent_indent="    ") if line.strip() else [""]
    return Preformatted("\n".join(lines), CODE)


story = []
story += [P("Scaling the ideology of political podcasts by pairwise comparison", TITLE),
          P("Methods memo for the Talking at the Audience project, version 3. Danielle Yang, 11 December 2026 (v1 30 November, v2 2 December). "
            "Code in step4_ideology/ of the project repository; reports in results/pairwise_*.md.", SUB)]

# ------------------------------------------------------------------ summary
story += [P("Summary", H1),
          P("The ideology measure the paper currently uses asks a language model to place each transcript passage on a 7-point "
            "liberal-conservative rubric (Much et al.). Emre Tapan's objection, which I share, is that the rubric's endpoints are "
            "undefined: nothing fixes what 'strongly conservative' means, the model compresses toward the middle, and a score from "
            "2019 is not comparable to one from 2025 because the model's sense of the political centre moves. I replaced the rubric "
            "with a relative measure: the model extracts the policy positions stated in a passage, then judges, for pairs of passages, "
            "whose positions are further to the right. Thousands of such verdicts are fitted with a Bradley-Terry model, which gives each "
            "show a position on a latent scale with a bootstrap standard error. To give the scale fixed units, Senate floor speeches from "
            "the Congressional Record enter the same comparisons as pseudo-shows; their DW-NOMINATE scores map the scale onto NOMINATE units. "
            "One fixed set of 2019-2021 Senate passages serves as the ruler for every period, so a change between periods is a change against "
            "a constant reference."),
          P("On the sandbox slice of the corpus (219 shows, about 25,000 episodes) the measure has reliability about 0.9, correlates "
            "0.80-0.83 with the existing direction score, 0.56-0.59 with hosts' DIME campaign-finance scores, recovers senators' NOMINATE scores at "
            "Spearman 0.80-0.81, is monotone in the hand labels, is stable across prompt wordings and a larger judge model (0.86-0.93), and agrees with "
            "a human judge (me, 200 pairs, two passes) as often as the human agrees with herself (0.88 on pairs both decided). Total API cost so far "
            "is about thirty dollars."),
          P("<b>New in version 2.</b> (i) A horse race against the Much score on external criteria: the rubric predicts listener partisanship better "
            "(R2 .46 vs .27), largely because it scores neutral newscasts as 'moderate' while a position measure places whatever they quote; the direction score "
            "therefore stays for the audience analyses and the pairwise scale is a complement, not a replacement. (ii) A with/without-anchor comparison: the ruler does "
            "not reorder shows within a period (0.95) but is what makes change over time interpretable; without it the field's rightward move is charged to every "
            "stationary show as a leftward move (Pod Save America is the clean case). (iii) Davidson's tie model with an order-effect term reproduces the positions exactly "
            "and estimates the position bias (first-listed wins 59% at equal positions) instead of cancelling it by design. (iv) A within-issue design, pairing only passages "
            "on the same Comparative Agendas Project topic, improves every validity number at the same cost and becomes the default."),
          P("<b>New in version 3.</b> The ruler is checked from the other direction (section 4.10). Seventy-five of the 91 ruler senators appear as guests on the podcasts; "
            "their own guest speech, cut into passages and scored on the same ruler, recovers their roll-call positions at least as well as their floor speeches do "
            "(Spearman 0.88 against 0.85 on the 47 well-measured senators, slopes 1.09 and 0.98), with no systematic difference in distance from the centre between the two venues. "
            "The full-corpus run (1,053 show-years, 2018-2026) is complete and reported separately in results/pairwise_full_report.pdf; the numbers in sections 4.1-4.9 remain the sandbox results they were."),
          P("<b>New in version 4.</b> A coverage agenda for the whole corpus (section 4.11): every chunk of the random sample behind the scoring is coded to the CAP topics plus six "
            "non-policy codes found by an embedding discovery step. Policy topics take 57% of sampled content, elections and scandals 17%, politics without a policy domain 11%. The agenda is "
            "nearly orthogonal to position, differs by side in culture, immigration and media criticism (right) and elections, scandals and government machinery (left), and explains none of the "
            "one-sidedness link to audience attitudes; it does predict audience education. A 300-chunk blind validation gives kappa 0.5; the same chunks adjudicated with the model labels in view "
            "give 0.76-0.84, which places Penn's Media Bias Detector's 86.5% topic accuracy, obtained under that anchored protocol, in context."),
          P("<b>New in version 5.</b> The problem of section 1 is demonstrated rather than asserted (4.12): the same passages scored by three generations of OpenAI's small model "
            "and by two open-weight models run locally give rubric means that move by 0.4 scale points and a 2019-21 to 2024-26 change anywhere from +0.06 to +0.28 points, while the "
            "anchored positions keep the same spread (sd 0.40-0.41) under every judge, agree on level within the standard error across the three OpenAI generations, and give a change of "
            "+0.10 to +0.16 NOMINATE units. Order agrees across all five judges (0.77-0.93 over shows). The 14B open-weight judge sits 0.26 units higher; the 32B lands on the same level within 0.01 units with wider errors; both fail the ruler diagnostics the OpenAI judges pass. When each judge also redoes the extraction step the generations "
            "diverge on what a passage says (gpt-4.1-mini returns no position for 65% of passages and both Qwen models for 75%, against 30% for the others), so the model dependence of the pairwise design lives in the extraction, "
            "which the design isolates as a stored, re-judgeable archive. "
            "A factorial on the coverage agenda (4.13) tests Mike's reading that the prompting is the innovation: for topic coding it is not. Codebook-based prompting methods are within "
            "0.04 kappa of one another and an exemplar per code does not help; the codebook is what matters, ours beating Penn's 33-topic news taxonomy by 0.12-0.17 because a sixth of "
            "podcast content has no home in a news codebook."),
          P("Two findings about the measure itself matter for the paper. First, speech is a weak within-party signal: the scale orders Democrats "
            "from Republicans cleanly but orders senators within a party poorly (0.17-0.39), so the measure is a strong ordinal scale with a known "
            "reference, not an interval scale within a party. Second, a passage-based measure captures the positions voiced on a show, including guests "
            "and quoted politicians, not the host's private beliefs. I tried a host-only version using the diarization layer and it improves validity, "
            "but it covers fewer shows; I decided to define the construct as 'positions voiced on the show', use whole-show speech for the main measure so "
            "every show gets a score, and report the host-only score as a secondary column where it exists."),
          P("A rightward shift of shows' voiced positions between 2019-21 and 2024-26 of about 0.12 NOMINATE units appears in both the whole-show and "
            "host-only versions and on both sides of the spectrum. I treat it as suggestive pending the full-corpus run.")]

# ------------------------------------------------------------------ problem
story += [P("1. The problem", H1),
          P("The current pipeline (step4_ideology/score_ideology.py) sends each 125-word political passage to gpt-5.4-mini with the Much et al. rubric and "
            "receives one of seven labels from 'strongly liberal' to 'strongly conservative'. Show scores are the mean label. Three problems:"),
          *bullets(["<b>Undefined endpoints.</b> The rubric never says what the extremes are. A model's 'strongly conservative' is whatever it has absorbed from "
                    "training text, which cannot be audited or held fixed.",
                    "<b>Compression and ceiling.</b> Most passages receive 'moderate' or 'slightly' labels, so show means bunch near zero and extreme shows are "
                    "truncated. Differences between two liberal shows are a fraction of a label.",
                    "<b>No comparability over time.</b> A label is judged against the model's implicit sense of the present; comparing 2019 and 2025 labels confounds "
                    "movement of shows with movement of the model's reference point."]),
          P("What we needed: a position for every show, with a standard error, on a scale whose units are defined by something external and held fixed across "
            "time, and a measure whose validity we can demonstrate against hand labels, existing scores and human judgment."),
          P("Section 4.12 shows the third problem directly: the same passages scored by three generations of the same vendor's small model give a 2019-21 to 2024-26 rubric change of "
            "+0.06, +0.15 or +0.28 points depending on which year's model is asked.")]

# ------------------------------------------------------------------ method
story += [P("2. The method", H1), P("2.1 Pipeline", H2),
          *bullets(["<b>Passages.</b> For each show and period (P1 = 2019-2021, P2 = 2024-2026), 30 political passages (about 125 words each) are drawn at random from the "
                    "sandbox transcripts; shows with fewer than 12 are dropped. The host-only variant instead draws 45 windows of identified-host speech per show-period "
                    "from the diarization layer (segments assigned to a named host with purity >= 0.8), with no politics pre-filter.",
                    "<b>Extraction.</b> The model lists the policy positions the speaker takes in the passage as 'issue: stance' lines, or 'none'. About 30% of political "
                    "passages (36% of host-only windows) return 'none' and drop out. Prompt in Appendix A.",
                    "<b>Comparison.</b> Each show-period is matched against 20 random other shows of the same period; each matchup pairs one random usable passage from "
                    "each side and asks whose positions are further to the right, answer A, B or Tie. Every pair is asked in both orders (A/B swapped) so position bias "
                    "cancels. Pilot prompt in Appendix A.",
                    "<b>Anchors.</b> Senate floor-speech passages (Congressional Record via govinfo, no key needed) from 91 senators (2019-21) and 86 senators (2024-26), "
                    "12 passages each, enter the same extraction and comparison steps as pseudo-shows: each show meets 12 random senators, each senator meets 12 other senators. "
                    "Senators' first-dimension DW-NOMINATE scores come from Voteview.",
                    "<b>Fit.</b> Bradley-Terry by the MM algorithm (Hunter 2004); a Tie counts half a win to each side; the two orderings are two independent verdicts. "
                    "Positions are log-abilities; show positions are standardised within period (z); senators are expressed in show-SD units. Bootstrap over comparisons "
                    "(200 draws) gives standard errors. Senators' positions are regressed on their NOMINATE scores and the inverse map places shows in NOMINATE units.",
                    "<b>Fixed ruler.</b> In the final design the 2019-21 senators' passages are the single reference for both periods, judged with a period-neutral prompt. "
                    "Ruler-ruler verdicts enter both periods' fits. A shift of shows between periods is then a shift against a constant yardstick."]),
          P("2.2 Why pairwise", H2),
          P("Asking 'which of these two is further right' needs no definition of the endpoints and no absolute reference inside the model's head; it needs only that the "
            "model can order two concrete lists of positions, which is a far easier and more auditable judgment. The Bradley-Terry fit turns many local orderings into a "
            "global scale with uncertainty. The anchors supply the units. This is the same logic as pairwise-comparison scaling of texts in political science "
            "(e.g. Benoit et al. 2016 with crowd workers) with the language model as the comparator and the Senate as the ruler."),
          P("2.3 Settings", H2),
          table([["setting", "value"],
                 ["judge model", "gpt-5.4-mini-2026-03-17 (OpenAI), temperature default, structured JSON output"],
                 ["periods", "P1 2019-2021; P2 2024-2026 (corpus frame ends mid-2026)"],
                 ["passages per show-period", "30 (whole-show, politics-filtered); 45 (host-only, unfiltered)"],
                 ["matchups", "20 show opponents + 12 senator opponents per show-period; 12 senator-senator per senator; both orderings"],
                 ["anchors", "P1: 1,038 passages, 91 senators (39 D, 50 R, 2 I); P2: 982 passages, 86 senators. NOMINATE range -0.56 to +0.94"],
                 ["fit", "Bradley-Terry MM, ties = 0.5, 200 bootstrap draws, z within period over shows"],
                 ["throughput / cost", "about 1,100-1,400 comparisons per minute with 12 workers; $0.25 / $2.00 per million tokens in / out"],
                 ["seeds", "fixed (20261128), so matchups replicate across runs and variants"]], widths=[1.6 * inch, 5.0 * inch])]

# ------------------------------------------------------------------ data
story += [P("3. Data", H1),
          P("All runs use the sandbox: the k = 5 ladder slice of the corpus (every pre-2018 episode plus the first five random draws per show-quarter from 2018 on), "
            "219 shows, 24,961 episodes, 216 million words, 95.7% with a speaker layer. Because the draw order is random the sandbox is a stratified random sample of the "
            "full corpus. Shows enter a period if they have at least 12 political passages in it: 99 shows in P1 and 204 in P2 (whole-show); 88 and 195 in the host-only "
            "variant (shows need an identified fixed host). External data: Voteview HSall_members.csv (DW-NOMINATE), govinfo Congressional Record MODS and granule HTML, "
            "the project's direction score (side), one-sidedness (inten), hosts' DIME CFscores (shows_205_host_dime_scores.csv) and Brookings labels (matched rows only).")]

# ------------------------------------------------------------------ results
story += [P("4. Results", H1), P("4.1 Validity of the within-period positions", H2),
          P("Four runs, in order. Each later run keeps the earlier verdicts where the design allows (same seeds), so differences are due to the design change, not resampling."),
          table([["", "pilot (no anchors)", "Senate anchors (moving)", "fixed ruler", "fixed ruler, host-only"],
                 ["comparisons / cost", "12,120 / $2.66", "23,640 / +$2.90", "23,760 / +$0.90", "26,780 / +$3.80"],
                 ["shows P1 / P2", "99 / 204", "99 / 204", "99 / 204", "88 / 195"],
                 ["reliability (1 - SE^2/var)", "0.91 / 0.89", "0.93 / 0.91", "0.93 / 0.91", "0.92 / 0.91"],
                 ["vs direction score, Spearman", "0.78 / 0.76", "0.79 / 0.79", "0.77 / 0.79", "0.83 / 0.82"],
                 ["vs hosts' DIME CFscore", "0.55 / 0.48", "0.53 / 0.47", "0.55 / 0.48", "0.55 / 0.57"],
                 ["|position| vs one-sidedness", "0.50 / 0.39", "0.42 / 0.41", "0.40 / 0.41", "0.48 / 0.48"],
                 ["L vs R shows, mean z", "-0.45 vs +1.21 / -0.53 vs +0.97", "-0.45 vs +1.21 / -0.56 vs +1.01", "same verdicts", "-0.47 vs +1.09 / -0.51 vs +0.96"],
                 ["senators vs NOMINATE, Spearman", "-", "0.78 / 0.79", "0.79 / 0.79", "0.80 / 0.81"],
                 ["split-half NOMINATE recovery, RMSE", "-", "0.77, 0.36", "0.78, 0.35", "0.79, 0.33"],
                 ["shows P1 vs P2, Spearman", "0.69", "0.68", "0.69", "0.77"],
                 ["ruler stability (P1 fit vs P2 fit)", "-", "-", "0.97", "0.98"]],
                widths=[1.85 * inch, 1.2 * inch, 1.3 * inch, 1.1 * inch, 1.3 * inch]),
          Spacer(1, 6),
          P("Monotonicity against the hand labels: the probability that A is judged further right rises from 0.15 when A's 7-point label is four steps left of B's to 0.91 "
            "when it is four steps right (12,120 comparisons, pilot). Order consistency (same verdict when A and B are swapped) is 73% on whole-show passages and 60% on "
            "host-only passages, which carry fewer positions; the inconsistent cases are mostly 'A' both times (position bias), which the both-orderings design cancels. "
            "Test-retest on identical pairs with fresh calls: 81%."),
          P("The 'wrong side' shows (liberal by the direction score but right of zero here, or the reverse) are centrist and anti-Trump conservative shows with weak direction "
            "scores: Bill Kristol, Mona Charen, the CFR President's Inbox, Playbook. I read these as the direction score being wrong, not the scale."),
          P("4.2 Placing shows on the Senate scale", H2),
          P("One show-SD of position equals about 0.40 NOMINATE units. Shows sit mostly between the party medians: median show about -0.10 in P1 and +0.07 in P2 (host-only), "
            "interquartile range about -0.27 to +0.28. A handful of shows lie left of the most liberal senator (-0.56) and none or few right of the most conservative (+0.94). "
            "Party means of senators are cleanly separated (D about -0.8, R about +1.2 in show-SD units) but within-party ordering is weak (Spearman 0.17-0.39), and about half "
            "the senators fall inside the other party's range on speech alone. Floor speech is a weak within-party signal; the scale should be read as ordinal with a known "
            "reference, not as interval within a party."),
          P("4.3 Change between periods", H2),
          P("This is where the design mattered and where I made mistakes before getting it right."),
          *bullets(["<b>Moving anchors</b> (each period bridged by its own senators) gave a leftward shift of -0.16 NOMINATE units. Inspection showed Republican senators' own "
                    "speech moved right between periods while Democrats' did not, so the yardstick moved and the shift was an artefact.",
                    "<b>Fixed ruler</b> (2019-21 senators for both periods) flipped the sign: +0.15, 65 shows right and 34 left. But the largest movers were liberal news programmes "
                    "(NBC Nightly News +1.21, Deadline: White House +0.82). Reading the passages: unlabelled transcripts attribute quoted Trump-administration statements and "
                    "played clips to 'the speaker', so news anchors reading the administration's positions moved right.",
                    "<b>Host-only passages</b> (speaker layer) remove that artefact: NBC Nightly News has one usable host passage and no measurable position. The shift persists at "
                    "+0.117 NOMINATE units (sd 0.29, 57 right / 28 left, t about 3.7), is now equal for liberal (+0.13) and conservative (+0.11) shows, and is unchanged when shows "
                    "with fewer than 8 or 15 usable passages are dropped.",
                    "<b>Residual caveat.</b> Hosts analysing opponents' rhetoric still have some described positions attributed to them (Straight White American Jesus), and a few "
                    "host-voice clusters contain guest speech. I considered a stricter two-pass extraction (own vs described positions) and decided against it: a method that "
                    "needs that much policing of the input is fragile, and the construct that matters for an audience paper is what listeners hear. The shift is reported as a "
                    "shift in positions voiced on shows, suggestive until the full-corpus run."])]

# ------------------------------------------------------------------ robustness
story += [P("4.4 Robustness to the judge and the prompt", H2),
          P("The 8,160 P2 show-show comparisons of the pilot (same passage pairs, same orderings, same extracted positions) were re-judged five ways. Cost about $9.40, two thirds "
            "of it the gpt-5.4 run. A cross-vendor variant (Claude Haiku) could not run because the Anthropic key on file is rejected."),
          table([["variant", "positions vs pilot, Spearman", "agree with pilot (matchups both decided)", "ties", "order-consistent", "reliability", "vs side", "vs DIME"],
                 ["pilot (gpt-5.4-mini)", "1.00", "-", "5%", "0.72", "0.89", "0.76", "0.48"],
                 ["gpt-5.4 (larger)", "0.93", "0.99 (n 1,764)", "42%", "0.48", "0.93", "0.78", "0.48"],
                 ["terse prompt, no framing", "0.93", "0.96 (n 2,525)", "1%", "0.80", "0.89", "0.77", "0.47"],
                 ["asks who is further LEFT (recoded)", "0.89", "0.91 (n 2,283)", "7%", "0.73", "0.90", "0.78", "0.48"],
                 ["raw passages, no extraction step", "0.86", "0.87 (n 2,112)", "9%", "0.67", "0.91", "0.80", "0.54"],
                 ["gpt-5.4-nano (smaller)", "0.54", "0.89 (n 305)", "74%", "0.09", "0.69", "0.42", "0.30"]],
                widths=[1.55 * inch, 0.9 * inch, 1.25 * inch, 0.45 * inch, 0.75 * inch, 0.7 * inch, 0.55 * inch, 0.55 * inch]),
          Spacer(1, 6),
          *bullets(["Prompt wording barely matters: positions move about 0.3 SD on average and validity is unchanged.",
                    "A larger judge agrees almost perfectly where it commits but abstains on 42% of pairs, mostly the pairs the smaller model judged inconsistently. Slightly higher reliability for ten times the cost.",
                    "Judging raw passages without the extraction step gives positions correlated 0.86 with the pilot and slightly better validity, so the method does not hinge on the extraction prompt.",
                    "The judge must be at least mini-class; nano fails.",
                    "22 of 204 shows move more than 1 SD under some variant; they cluster in the libertarian and dissident-right corner (X22 Report, Pete Quinones, Tom Woods, Hugh Hewitt), where 'further right' on a single axis is genuinely ambiguous."])]

# ------------------------------------------------------------------ human check
story += [P("4.5 Human check", H2),
          P("I built a local judging page (step4_ideology/human_pairs/) and judged 200 of the model's pairs myself: 160 podcast-vs-podcast, a third each from the close, middle and far "
            "terciles of fitted distance between the shows, and 40 podcast-vs-senator. The page shows the two extracted position lists the model judged, with the transcript one "
            "click away, and asks the model's question; which list appears as A is randomised and the model's verdict is hidden. I judged all pairs twice the same day, the second "
            "time in a different order with A and B swapped on screen. A same-day retest overstates human consistency, so the human-human numbers are an upper bound on what an "
            "independent second coder would give."),
          table([["decided pairs (neither side Tie or undecided)", "agreement", "n"],
                 ["coder pass 1 vs coder pass 2", "0.85", "123"],
                 ["model vs coder pass 1", "0.78", "129"],
                 ["model vs coder pass 2", "0.84", "110"],
                 ["pairs all three decided: coder vs coder", "0.88", "100"],
                 ["same pairs: model vs coder", "0.82 / 0.84", "100"],
                 ["pairs where the coder was consistent: model vs coder", "0.88", "88"]], widths=[3.4 * inch, 1.0 * inch, 0.6 * inch]),
          Spacer(1, 6),
          *bullets(["Where the coder was consistent with herself, the model matches her 0.88, equal to her own consistency. The judge is at the single-coder ceiling.",
                    "Agreement rises with fitted distance (about 0.72 in the middle tercile, 0.87-0.90 for far-apart shows) and is 0.79-0.87 on senator pairs.",
                    "Abstention differs: coder Tie rate 15% then 29%; model undecided 26%. The coder tied most on exactly the pairs the model was undecided on. Three-way kappa (0.27-0.36) is low because of the Tie rows, not opposite calls.",
                    "gpt-5.4 matches the coder 0.91 / 0.88 where it commits; the terse and pilot prompts 0.82; raw passages 0.78; the LEFT-asking prompt 0.75.",
                    "Eleven stable disagreements (coder consistent, model opposite in both orderings) are same-side pairs with thin or unrelated content, e.g. Iran hawkishness vs Christian revival, an AM-radio bill vs restraint about missile parades. No other judge variant reverses them.",
                    "A scoring bug in my first pass (the model's verdict stored in the wrong frame for 16 pairs) was found by reading the disagreements and fixed; the figures above are corrected. An independent second coder is still wanted."])]

# ------------------------------------------------------------------ v2 additions
story += [P("4.6 Horse race against the Much score", H2),
          P("Four contenders on the same shows: the production direction score (rubric mean over all corpus passages), the rubric mean over exactly the 30 passages the pairwise "
            "pilot used, the pairwise whole-show position, and the host-only position. Criteria: hosts' DIME CFscore, Brookings labels, and the 1,284 Kettering listeners matched to "
            "64 shows (party id on a 5-point scale; Republican-minus-Democratic favourability). Listener-level models are OLS with show-clustered SEs."),
          table([["criterion, 2024-26", "Much rubric", "pairwise whole-show", "pairwise host-only"],
                 ["DIME CFscore, Spearman (n 112 / 103)", "0.54", "0.46", "0.58"],
                 ["Brookings label, Spearman (n 26 / 25)", "0.70", "0.65", "0.72"],
                 ["listener party id, R2 (508 listeners, 53 shows)", "0.46", "0.27", "0.10"],
                 ["listener party id, show-level Spearman (25 shows)", "0.75", "0.72", "-"],
                 ["joint model: pairwise coefficient | Much coefficient (t)", "-", "0.4 | 13.1", "-0.7 | 13.7"]], widths=[2.9 * inch, 1.1 * inch, 1.3 * inch, 1.3 * inch]),
          Spacer(1, 6),
          *bullets(["The rubric wins on every criterion, decisively on listener partisanship; in the joint model the pairwise position adds nothing.",
                    "Most of the listener-level gap is one show. NBC Nightly News carries 72 of the 508 listeners with a Democratic audience; the rubric scores it near neutral because most passages are 'moderate', "
                    "while whole-show pairwise places it wherever the administration it quotes sits (+0.84 in 2024-26, -1.36 in 2019-21). Dropping it, the 2019-21 gap nearly closes (R2 .61 vs .57).",
                    "Reading: for sorting audiences by party, scoring neutral-toned content as 'moderate' is a feature. A position measure assigns voiced content a position whether or not the programme endorses it. "
                    "The pairwise scale's advantages are the reference, the standard errors and comparability over time, not predictive validity against audiences. The two correlate 0.8 and should be reported together."]),
          P("4.7 Does the ruler matter? Same shows with and without the anchor", H2),
          P("Same 99 shows scored in both periods, same show-show verdicts; the only difference is whether the Senate passages enter. Within a period the ruler does not reorder shows "
            "(rank correlation 0.95). Across periods it changes the story: without a reference each period is standardised over its own shows, so the average show cannot move by construction, "
            "and a show that stood still while the field moved right reads as having moved left. With the fixed 2019-21 ruler the field moved +0.15 NOMINATE units (about 18% of the distance between "
            "the median Democratic and Republican senators); the two scalings agree on the sign of a show's change only 71% of the time; 16 shows 'move left' unanchored and move right anchored."),
          img("pairwise_anchoring_matters.png", 6.7 * inch),
          P("Left: positions in SD of that period's shows. Middle: same verdicts in NOMINATE units against the fixed ruler, with senator reference lines. Right: each show's change under the two scalings; "
            "the cloud sits on the 45-degree line shifted by the field's move. Pod Save America: -0.89 to -1.55 unanchored and -0.80 to -1.33 under the rubric, but -0.38 to -0.33 against the Senate (t 0.3). "
            "Ruthless: unchanged unanchored and under the rubric, but +0.64 to +1.03 against the Senate (t 2.2), from the median Republican senator to beyond the most conservative one.", SM),
          P("4.8 Measurement model: Davidson ties and an order effect", H2),
          P("The pilot counts a tie as half a win and relies on asking each pair in both orders to cancel position bias. Refitting the ruler verdicts with Davidson's tie model plus an Agresti "
            "order-effect term (maximum likelihood, observed-information SEs): the first-listed passage wins 59% of the time at equal positions (g = +0.35 / +0.30 by period); the tie parameter "
            "matches the observed 4.5% rate; positions are identical to the MM fit (Spearman 1.00 for shows and senators); SEs match the bootstrap (0.23 vs 0.22). Nothing substantive changes, "
            "but the bias is now estimated rather than assumed away. A hierarchical passage-level model shows that within-show dispersion is not estimable with this design (2-4 comparisons per passage); "
            "measuring one-sidedness from this instrument needs repeated comparisons of each show's passages against the ruler."),
          P("4.9 Within-issue design", H2),
          P("Following Lauderdale and Herzog's debate-level scaling of legislative speech, every usable passage (8,136, podcasts and senators) was coded to a Comparative Agendas Project major topic "
            "(21 categories, with Government Operations split into elections, scandals and other after CAP subtopics 2012 and 2010), and the fixed-ruler design was rerun with one change: every matchup "
            "pairs two passages on the same topic. Cost about $3.60 including coding."),
          table([["", "cross-topic pairs (ruler run)", "same-topic pairs"],
                 ["vs direction score, Spearman (P1 / P2)", "0.77 / 0.79", "0.81 / 0.80"],
                 ["vs hosts' DIME", "0.55 / 0.48", "0.56 / 0.59"],
                 ["senators vs NOMINATE, overall", "0.79 / 0.79", "0.80 / 0.81"],
                 ["within party, D / R", "0.17 to 0.39", "0.39, 0.57 / 0.31, 0.28"],
                 ["order consistency", "66.6%", "69.0%"],
                 ["tie rate", "4.4%", "8.8%"],
                 ["cross-period shift, NOMINATE units", "+0.149 (65 right / 34 left)", "+0.152 (67 / 32)"],
                 ["agreement with cross-topic positions", "-", "0.84 / 0.85"]], widths=[2.6 * inch, 2.0 * inch, 2.0 * inch]),
          Spacer(1, 6),
          *bullets(["Same-topic pairs are better-defined questions: validity rises on every criterion, the judge is more consistent, and it abstains more often, which is the right behaviour when two passages on one issue sit on the same side.",
                    "Some topics are not left-right questions. Immigration (0.83 consistency), macroeconomics (0.78), crime and international affairs (0.72-0.77) order cleanly; government operations (0.57), elections and campaigns (0.62) and health (0.62) do not, and they are a fifth of the passages. They can be dropped or down-weighted on principle.",
                    "Shows are not single points: the SD of a show's topic-specific offsets is 0.40-0.44 against a position SD of 0.74-0.80, so about a third of where a show sits is topic-specific. The common position still correlates 0.97-0.98 with the pooled fit.",
                    "The rightward shift replicates (+0.152), so it is not an artefact of pairing across topics."])]

# ------------------------------------------------------------------ 4.10 senators as guests
story += [P("4.10 Senators as podcast guests: the same people in two venues", H2),
          P("Anchoring media on legislators is an old move. Groseclose and Milyo (2005) placed outlets on the ADA scale through the think tanks they cited, matched to the citation habits of "
            "members of Congress; Gentzkow and Shapiro (2010) measured newspaper slant by phrases that separate Democrats from Republicans in the Congressional Record. The standing objection to both, "
            "and to this ruler, is that congressional speech is a strange yardstick for media talk. The corpus offers a direct test: many of the ruler senators also talk on the podcasts, as guests, "
            "in the register the shows are scored in. If the ruler is sound, a senator's guest speech should land where the senator's votes say it should, and about where the floor speech put them."),
          P("<b>Finding the appearances.</b> Two channels over the full corpus (85,127 episodes, speaker layer from the diarization): episode titles that present a ruler senator as the guest "
            "('with Sen.', 'joins', 'interview with'), and transcripts in which someone other than a guest-sized speaker says the senator's name within a few words of a greeting phrase, in the window "
            "around that speaker's first long turn. Shows the senator hosts or co-hosts are excluded (Verdict for Cruz, and Ben Ferguson's other feeds, which re-air it). The text rules produced 1,110 "
            "candidate (episode, speaker, senator) triples; by eye about 60 percent were right, the misses being journalists greeted while a senator was discussed. gpt-5.4-mini then read each "
            "introduction and three samples of the speaker's own words and answered whether the speaker is that senator: 717 confirmed, 393 rejected, $0.51. Candidates whose own speech carried "
            "first-person Senate markers (my colleagues, I voted, my bill) were confirmed 80 percent of the time, the rest 51 percent, so the model check was necessary. "
            "Result: 75 of the 91 ruler senators appear as guests, on 129 shows; Sanders (52 episodes), Chris Murphy (51), Ron Johnson (45), Klobuchar (35), Rand Paul (34), Booker, Graham and Cotton (27 each) most often."),
          P("<b>Scoring.</b> Each confirmed senator's own speech was cut into passages of 120-220 words (speaker purity at least 0.75, up to 40 per senator drawn round-robin across episodes so one interview "
            "cannot dominate): 2,004 passages. They went through the unchanged pipeline (extraction, CAP topic, within-issue matchups: 20 show opponents and 20 ruler passages per senator-year, both orderings; "
            "20,960 comparisons, $2.05) and were fitted pooled over 2018-2026 as one entity per senator alongside every show's host and guest entities and the 91 floor-speech anchors. "
            "Seventy-four senators have 16 or more judgments (median SE 0.09 NOMINATE units); the statistics below use the 47 with at least 20 passages from at least 3 episodes (23 Republicans, 24 Democrats and independents)."),
          img("senators_podcast_vs_floor.png", 6.6 * inch),
          P("Left and middle: the same 91 senators' floor speeches, and the 74 who appear as guests' podcast speech, against their roll-call DW-NOMINATE; solid dots are the well-measured 47, "
            "the line is fitted to them, dashed is the identity. Right: each senator's two venues against each other.", SM),
          table([["well-measured senators (n 47)", "floor speeches", "podcast appearances"],
                 ["Spearman with roll-call DW-NOMINATE", "0.85", "0.88"],
                 ["slope on roll-call (1 = no compression)", "0.98", "1.09"],
                 ["mean |residual| from roll-call", "0.23", "0.23"],
                 ["mean distance from the Senate midpoint", "0.50", "0.55"],
                 ["within-party Spearman, Democrats and independents", "0.59", "0.82"],
                 ["within-party Spearman, Republicans", "0.31", "0.19"],
                 ["agreement between the two venues, Pearson", "0.79", ""]], widths=[3.2 * inch, 1.5 * inch, 1.5 * inch]),
          Spacer(1, 6),
          *bullets(["<b>The yardstick holds.</b> Senators speaking as podcast guests land where their votes say, at least as well as their floor speeches place them, and neither venue compresses "
                    "the scale (slopes 0.98 and 1.09). The ruler's units survive the change of register.",
                    "<b>No venue effect on extremity.</b> Distance from the midpoint is 0.55 on podcasts and 0.50 on the floor; the paired difference is +0.05 (SE 0.06, Wilcoxon p 0.77), and 47 percent "
                    "of senators read further out on podcasts. Republicans read 0.13 further out on podcasts than on the floor and Democrats 0.03 closer in; neither is reliable at this n. "
                    "Floor speech does not systematically understate senators, so positions anchored on it are not biased toward the centre.",
                    "<b>Within party, the venues differ by person, not by direction.</b> Podcast speech orders Democrats by their votes much better than floor speech does (0.82 against 0.59); for "
                    "Republicans both venues are weak. Individual gaps are large in both directions: Cruz reads +0.53 on the floor, +0.87 on podcasts, +0.78 in votes; Rand Paul +0.11, +0.40, +0.88 "
                    "(libertarian floor speeches on surveillance and spending read near the centre); Sanders -0.41, -0.92, -0.55; McConnell +0.66, -0.05, +0.40. These are the single-axis cases of section 5.",
                    "<b>A second anchor set.</b> The 74 senator-guest entities are podcast speech with known roll-call scores, inside the corpus. They can serve as an alternative ruler for the "
                    "'external text' objection, and as a bridge if floor speech is ever dropped. The large podcast-right outliers (Braun, Sullivan, Hawley, Marshall) rest on one or two conservative shows each "
                    "and should be quoted with their episode counts.",
                    "Code: step4_ideology/senators_on_podcasts.py (inventory, verify, passages, compare, fit) and fig_senators.py; table in results/senators_on_podcasts.md; positions in "
                    "data/output/pairwise/full/senators_podcast_vs_floor.csv. Total cost of the check $3.45."])]

# ------------------------------------------------------------------ 4.11 coverage agenda
story += [P("4.11 What the shows talk about: a coverage agenda and its validation", H2),
          P("The pairwise scale is built from passages selected for taking a position, so it says nothing about how much of a show is argument at all. To measure what a show spends its "
            "time on I coded the frozen random chunk sample behind the ideology scoring (152,152 chunks of about 750 characters, 40 per show-quarter round-robin across episodes, 219 shows, "
            "1,087 show-years, 2018-2026) into the same Comparative Agendas Project major topics the within-issue design uses, plus six non-policy codes. Rather than impose the non-policy "
            "codes, a discovery step found them: all chunks were embedded (all-mpnet-base-v2), clustered into 100 groups, and each cluster was named and mapped to CAP by the coder model. "
            "Seventy-one clusters fit a CAP topic, 21 partly, and 8 (8% of chunks) had no home in a legislative codebook: general politics without a policy domain (P: character and conduct "
            "of politicians, polarization, Trump as a figure), media criticism (M), entertainment and religion as subject (E), banter and personal life (B), ads and housekeeping (A), other (X). "
            "One code per chunk, the topic that takes most of the segment; gpt-5.4-mini, one call per chunk, about $42. Cost of the discovery step: under $1."),
          P("Validation. 300 simple-random chunks were hand-coded in two passes. In the blind pass I saw only the segment and the codebook, not the show. In the adjudication pass I saw, "
            "for the 104 segments where my blind code differed from the majority of three models (gpt-5.4-mini, gpt-5.4, gpt-5.5, same prompt), the three model codes, and kept or changed my call. "
            "The two passes bracket the two validation protocols in the literature: blind coding, and verification of model labels as Penn's Media Bias Detector does for its topics."),
          table([["model", "gold", "exact", "kappa, 28 codes", "kappa, 5 groups", "kappa, policy vs non"],
                 ["gpt-5.4-mini (production)", "blind", "54%", "0.51", "0.53", "0.50"],
                 ["gpt-5.4-mini (production)", "adjudicated", "77%", "0.76", "0.75", "0.71"],
                 ["gpt-5.4", "blind", "58%", "0.54", "0.59", "0.59"],
                 ["gpt-5.4", "adjudicated", "85%", "0.84", "0.86", "0.83"],
                 ["gpt-5.5", "blind", "53%", "0.49", "0.53", "0.52"],
                 ["gpt-5.5", "adjudicated", "85%", "0.84", "0.86", "0.82"]], widths=[1.9 * inch, 1.0 * inch, 0.7 * inch, 1.1 * inch, 1.1 * inch, 1.3 * inch]),
          Spacer(1, 6),
          *bullets(["Every one of the 104 changed codes moved to a code one of the three models had given, three in four to the production model's own code. The adjudicated figures are therefore "
                    "anchored, and the blind kappa of about 0.5 is the honest headline; the gap between the two rows (0.51 to 0.76) is the size of the anchoring effect under this protocol.",
                    "The disagreements are boundary cases, not errors of fact: my blind pass used general politics, banter and ads more often than the models (P 18% of segments against 12%), "
                    "the models used elections more (13% against 5%). The five-group kappa is no higher than the fine kappa, so the boundaries at issue run between groups (policy versus general politics), not within them.",
                    "The models agree with one another at kappa 0.68-0.78, about where each agrees with the adjudicated gold, and the larger models beat the production model by 0.03 (blind) to 0.08 (adjudicated). "
                    "A prompt that states the general-politics boundary explicitly and shows the neighbouring chunks lifts the production model's blind kappa from 0.43 to 0.52 on a 200-chunk unit test (cost $0.10); recoding the corpus that way would cost about $100.",
                    "Design-based correction (Egami, Hinck, Stewart and Wei 2023) with the model label as the predictor and the adjudicated gold moves the five group shares by one to four points "
                    "(policy 58.0 to 54.4%, entertainment and personal 5.3 to 8.0%), with standard errors of 1-2 points; the naive shares stand for the group-level analyses."]),
          P("Results. Pooled over show-years, policy topics take 57% of sampled content, elections and scandals 17%, politics without a policy domain 11%, entertainment and personal talk 5%, "
            "ads and housekeeping 10%. International affairs is the largest single topic (11.5%), ahead of elections (11.7% of chunks, concentrated in a few shows). Against the pairwise "
            "position the agenda is nearly orthogonal (Spearman with position within 0.15 for every group; immigration share +0.20); concentration of the agenda falls with distance from the "
            "midpoint (-0.23), so the extreme shows are the broad ones. By side, conservative shows give more to culture (+3.9 points, p .007), media criticism (+1.2, .008), immigration (+1.1, .006) "
            "and education (+1.0, <.001); liberal shows give more to elections and scandals (+4.2, .007) and to the machinery of government (+2.0, .004)."),
          img("agenda_left_right.png", 5.6 * inch),
          P("Conservative minus liberal coverage share by topic, show means over years, 95% intervals.", SM),
          P("Audience. Joined to the pooled Kettering listener match (1,200 listeners, 63 shows), no agenda share predicts election distrust or institutional cynicism once one-sidedness is in the "
            "model, and the one-sidedness coefficients are unchanged (+0.29 to +0.36) under every agenda control; the scandal share alone predicts distrust (+0.26, p .03) and falls to +0.07 "
            "net of one-sidedness. Education is the exception: a show's elections-and-scandals share predicts a more educated audience (+0.22 per corpus SD, p .01) and its politics-without-policy "
            "and media-criticism shares a less educated one (-0.16, p .03 and .01). The address-to-education link of the main paper survives both (-0.21 to -0.14, p .03). What a show covers is "
            "a composition fact about its audience, not a channel to the attitudes the paper studies."),
          P("Comparison with Penn's Media Bias Detector (Haider et al. 2025). Both pipelines put an LLM topic label on every unit of a media corpus and check it against humans. The differences are "
            "the unit (homepage articles with headline against 750-character transcript chunks, which lack a headline and often a topic sentence), the codebook (36 topics in 8 categories built for news "
            "against CAP, which travels to legislative speech and to the published literature on agendas), the sample (a corpus-wide random sample here against the top 20 homepage slots there), and "
            "the validation protocol: Penn's research assistants verify GPT-4o-mini's topic label on a topic-balanced sample (86.5% accepted on 2,500 articles; lean and tone on 50 articles by three "
            "annotators who also saw the labels, 73% and 78% agreement; no chance-corrected statistic). Under the matching anchored protocol the two larger models here reach 85% exact and gpt-5.4-mini "
            "77%; under the blind protocol, which Penn does not report, agreement is 54-58%. Penn's 36 topics crosswalk onto CAP (War and Foreign Policy to 19 and 16; Elections to 20a; Biden and "
            "Trump Administration, Politician and Democracy to P and 20c; Crime and Guns to 12; the culture and sports topics to E and 23), so the two agendas can be compared at the group level once "
            "their article-level data are available; the public release is a 20-row sample sheet, and the paper's own summary (politics over half of 2024 homepage articles, horse-race articles "
            "outnumbering all policy topics combined) stands against a podcast agenda in which policy topics take 57% of content and elections 12%."),
          P("Files: step4_ideology/agenda.py (embed, cluster, name, code, sheet, shares, dsl), agenda_unit_test.py; results/agenda_discovery.md, agenda.md, agenda_validation.md, agenda_audience.md; "
            "data/output/agenda/ (codes.jsonl, gold_sheet.csv, show_year_shares*.csv, codebook.md); coding and adjudication pages in data/output/agenda/app/.", SM)]

# ------------------------------------------------------------------ 4.12 judge drift
story += [P("4.12 Does the measure move when the judge changes?", H2),
          P("Section 1 claims that a rubric score depends on the model's sense of the political centre, which moves between model generations. To show it I held the text fixed and changed "
            "the judge. The sandbox passages (9,068 show passages from 204 shows in 2019-21 and 2024-26, plus the 2,020 Senate anchor passages) were scored under three generations of OpenAI's "
            "small model (gpt-4o-mini, July 2024; gpt-4.1-mini, April 2025; gpt-5.4-mini, March 2026) and under two open-weight models run on our own machine (Qwen3-14B and Qwen3-32B, bf16, greedy decoding, "
            "thinking off; raw replies are plain letters, checked on a resample). Each judge did both arms: the production rubric on every passage (show-period mean over political passages), and every comparison of the fixed-ruler design (the "
            "show-show verdicts of the anchored run plus every ruler comparison, 21,576 verdicts, same pairs, same orderings), refitted per judge with the 2019-21 senators mapping the scale "
            "onto NOMINATE units. In the first pass the extracted positions were the production ones (gpt-5.4-mini), so only the verdict step varied; in the second pass each judge redoes the "
            "extraction as well, so the whole pipeline varies. API cost $14 for the first pass and about $20 for the second; the open-weight runs cost GPU hours."),
          table([["judge", "rubric: moderate", "mean 24-26 (sd)", "change", "anchored: mean 24-26 (sd)", "median SE", "senators rho", "change", "rho with gpt-5.4-mini"],
                 ["gpt-4o-mini (2024)", "37%", "+0.28 (1.05)", "+0.28", "+0.09 (0.40)", "0.13", "0.79", "+0.16", "0.92 / 0.92"],
                 ["gpt-4.1-mini (2025)", "57%", "+0.22 (0.80)", "+0.15", "+0.22 (0.41)", "0.13", "0.78", "+0.15", "0.93 / 0.93"],
                 ["gpt-5.4-mini (2026)", "48%", "-0.10 (0.99)", "+0.06", "+0.14 (0.41)", "0.12", "0.80", "+0.10", "1 / 1"],
                 ["Qwen3-14B (open weights)", "50%", "+0.31 (0.62)", "+0.14", "+0.41 (0.41)", "0.16", "0.71", "+0.22", "0.81 / 0.77"],
                 ["Qwen3-32B (open weights)", "43%", "+0.33 (0.75)", "+0.10", "+0.13 (0.55)", "0.20", "0.70", "+0.09", "0.88 / 0.79"]],
                widths=[1.0 * inch, 0.7 * inch, 0.78 * inch, 0.58 * inch, 0.9 * inch, 0.62 * inch, 0.64 * inch, 0.58 * inch, 0.87 * inch]),
          P("Rubric in scale points (-3 to +3), anchored positions in DW-NOMINATE units; the change is the 2019-21 to 2024-26 mean change over the 99 shows present in both periods; rho is the Spearman correlation of 2024-26 scores with the gpt-5.4-mini scores under the same measure (rubric / anchored), over the 204 shows; the senators are the ruler and are left out of every agreement figure. Positions extracted by gpt-5.4-mini for every judge.", SM),
          img("drift_experiment.png", 6.6 * inch),
          P("Per judge: 2024-26 show scores under the rubric (left) and the anchored scale (middle), with mean and one standard deviation; the estimated 2019-21 to 2024-26 change under each, with 95% intervals (right).", SM),
          *bullets(["<b>Ordering is judge-proof under both measures.</b> Spearman between judges over the 204 shows is 0.91-0.93 among the OpenAI generations and 0.77-0.84 between the open-weight models and the OpenAI ones under the anchored scale (0.81-0.89 under the rubric); the numbers are much the same under the two measures. The rubric is not wrong about who stands to the right of whom.",
                    "<b>The rubric's level, spread and trend belong to the judge.</b> Across the three OpenAI generations the rubric mean moves by 0.38 points, the spread runs from 0.80 to 1.05, and the share of political passages called 'moderate' runs from 37% to 57%. The 2019-21 to 2024-26 change is +0.28, +0.15 or +0.06 points depending on which year's model is asked. A series that scores 2019 passages with a 2024 model and 2025 passages with a 2026 model would move for the model, not for the shows.",
                    "<b>The anchored scale fixes level and spread within the vendor.</b> The spread of show positions is 0.40-0.41 under every judge. Level differences among the three OpenAI judges are 0.05-0.08 NOMINATE units over the 204 shows, below the median standard error of 0.13, and the change narrows to +0.10 to +0.16 units. The Senate ruler enters every fit, so a judge that is harsher or kinder to everyone moves the senators with the shows and is mapped out.",
                    "<b>The open-weight judges are the honest caveat.</b> Qwen3-14B keeps the spread (0.41) and the order (0.77-0.83) but sits 0.26 units above gpt-5.4-mini over the 204 shows, well above the standard error of 0.16. Qwen3-32B lands on the same level as gpt-5.4-mini (0.01 units apart) and inside the OpenAI range on the change over time (+0.09), but with a wider spread (0.55), a median standard error of 0.20 and 7% ties. Both are weaker judges on the ruler diagnostics that every fit reports: order consistency 0.64 and 0.55 against 0.69-0.77, senator recovery 0.71 and 0.70 against 0.78-0.80. Anchoring makes a weak judge usable for ordering and dispersion; the level claim is conditional on the diagnostics, and the 14B offset shows what their failure looks like.",
                    "<b>Model dependence lives in the extraction step, not the verdict.</b> When each OpenAI judge also redoes the extraction, the generations stop agreeing on what a passage says: gpt-4.1-mini returns 'no identifiable position' for 65% of show passages against 28-31% for the other two and the production run, so only 9,176 of 21,576 planned pairs survive, its positions spread out (sd 1.05, median SE 0.29) and agree with its fixed-extraction positions at only 0.64. With its own extraction gpt-4o-mini sits 0.15 units below gpt-5.4-mini, and order agreement between the OpenAI generations falls from 0.91-0.93 to 0.64-0.81; the change over time is +0.12 to +0.21 units. Both Qwen models fail the extraction step outright: no position for 75% of show passages, about 5,000 of 21,576 pairs surviving, standard errors of 0.6-0.9, and the 32B sometimes answering the extraction prompt with a JSON block instead of the requested lines. The verdict step is invariant across generations and the extraction step is not. The design handles this because the two steps are separate: the extracted positions are a stored, readable archive, produced once by one model, and any later judge can re-judge them without re-extracting. The practical rule is to fix the extractor for the life of a series and report its no-position rate as a diagnostic (figures/drift_experiment_own.png, results/drift_experiment.md)."]),
          P("Files: step4_ideology/drift_experiment.py (rubric, compare, extract, fit), run_drift.sh, run_drift_own.sh, run_drift_local.sh, run_drift_local2.sh; results/drift_experiment.md; figures/drift_experiment.png, drift_experiment_own.png; data/output/pairwise/drift/.", SM)]

# ------------------------------------------------------------------ 4.13 codebook x prompting factorial
story += [P("4.13 Codebook and prompting method: a factorial against Penn's protocol", H2),
          P("Mike's reading of the agenda work was that the innovation is in the prompting: Penn gives the model a complete codebook and the article, I add an anchor example and expect the "
            "model to steer its decision relative to it. That is a testable claim, so I ran a factorial on the 300 gold chunks: two codebooks (CAP plus the six podcast codes in the production "
            "prompt; Penn's 33 published topics with Penn's published topic prompt, 'news article' replaced by 'podcast transcript segment') by five prompting methods (codebook only; codebook "
            "with an explicit none-of-these option; codebook plus the neighbouring chunks as context; codebook plus one confirmed gold exemplar per code drawn from the other folds; exemplars only, "
            "no codebook) by two models (gpt-5.4-mini, gpt-5.4). Penn's labels are scored through a crosswalk at a common five-group level (policy; elections; government and politicians; culture "
            "and entertainment; no home). 6,000 labels, $14."),
          table([["prompting method", "CAP + podcast codes, gpt-5.4-mini", "CAP + podcast codes, gpt-5.4", "Penn 33 topics, gpt-5.4-mini", "Penn 33 topics, gpt-5.4"],
                 ["codebook only", "0.55 / 0.71", "0.58 / 0.78", "0.44 / 0.48", "0.44 / 0.52"],
                 ["+ none-of-these option", "0.58 / 0.69", "0.59 / 0.79", "0.44 / 0.51", "0.42 / 0.50"],
                 ["+ neighbouring chunks", "0.57 / 0.73", "0.59 / 0.77", "0.38 / 0.45", "0.40 / 0.47"],
                 ["+ one exemplar per code", "0.53 / 0.69", "0.61 / 0.80", "0.46 / 0.47", "0.41 / 0.51"],
                 ["exemplars only, no codebook", "0.30 / 0.35", "0.36 / 0.44", "0.41 / 0.44", "0.44 / 0.52"]],
                widths=[1.7 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch]),
          P("Cohen's kappa at the common five-group level against the blind gold / against the adjudicated gold, 300 chunks.", SM),
          img("agenda_factorial.png", 6.4 * inch),
          P("Left: common-level kappa against the blind hand codes by prompting method. Right: hand-coded (expected) against realized shares at the common level for each zero-shot codebook, gpt-5.4.", SM),
          *bullets(["<b>Prompting method is nearly irrelevant to categorical coding.</b> On our codebook the four codebook-based methods are within 0.04 of one another; the exemplar lifts gpt-5.4 by 0.03 and lowers gpt-5.4-mini by 0.02. The anchoring hypothesis is not supported for topic coding. Examples without a codebook collapse (0.30-0.36). Anchoring matters for the ideology scale (sections 4.3 and 4.9) because there the quantity is a position on a continuum with no natural units; a topic code carries its definition in the codebook.",
                    "<b>The codebook is what matters.</b> Ours beats Penn's by 0.12 to 0.17 at the common level under every method and both models (0.55-0.61 against 0.38-0.46). The expected-against-realized shares show why: 16% of podcast content (ads, banter, media criticism) has no home in a news taxonomy. Penn's codebook realizes 1% no-home (3% with an explicit none option) and sends that content to Culture and Lifestyle - Other, Business and Trump Administration, which becomes the largest Penn topic on podcasts at 12.7%. Penn's realized agenda is 42% policy and 21% culture against a hand-coded 32% and 18%; ours 34-38% and 8-11%.",
                    "<b>Where both taxonomies have a category they agree.</b> Policy content is kept in its group 76-79% of the time and government-and-politicians content 63-66% under either codebook; the two differ where the medium differs. A news taxonomy applied to podcasts overstates policy and culture coverage and cannot see the non-content share, which is the share that predicts audience education in 4.11.",
                    "<b>What the comparison with Penn is, then.</b> Both pipelines are a codebook and a zero-shot model, and the prompt is not where they differ. Ours adds a discovery step that finds the codes a legislative or news codebook lacks, a blind validation alongside the anchored one, and a design-based correction of the shares. The topic prompt itself could be Penn's."]),
          P("Files: step4_ideology/agenda_factorial.py; results/agenda_factorial.md; figures/agenda_factorial.png; data/output/agenda/factorial_*.", SM)]

# ------------------------------------------------------------------ limitations
story += [P("5. Limitations", H1),
          *bullets(["<b>Within-party resolution is weak.</b> Speech separates the parties well and orders senators within a party poorly. Claims about distances between two shows on the same side should be made cautiously and with the standard errors.",
                    "<b>Senate floor speech is an imperfect ruler.</b> It is procedural and local in places (0.58 to 0.87 human agreement on senator pairs depending on frame), and the mapping from podcast talk to floor talk is a modelling assumption. Section 4.10 tests that assumption on the senators themselves and finds no venue bias on average, with large person-level differences; the senator-guest entities are a within-corpus alternative ruler.",
                    "<b>The measure is of voiced positions, not host belief.</b> Guests, clips and quoted opponents count. The host-only variant exists for shows with an identified fixed host.",
                    "<b>Single-axis ambiguity.</b> Libertarian, anti-war and populist-right shows are not well ordered on one axis; their positions move under prompt variants and are where humans and the model disagree.",
                    "<b>External text.</b> The anchors are Senate speech, outside the podcast corpus. The paper's within-corpus analyses do not need them; they matter for the NOMINATE units and the cross-period claim. The 74 senators scored from their own podcast appearances (4.10) are an in-corpus anchor set with the same roll-call reference.",
                    "<b>Judge dependence.</b> Section 4.12: three OpenAI generations agree on level within the standard error and on order at 0.91-0.93; the 14B open-weight judge shifts the level by 0.26 units, the 32B does not, and both fail the ruler diagnostics the OpenAI judges pass; with each judge's own extraction the generations diverge on what passages say. The level claim is conditional on those diagnostics and on a fixed extractor, both of which every fit reports.",
                    "<b>Not a predictor of audiences.</b> The rubric's direction score predicts listener partisanship better; this scale is for units, reference and change over time.",
                    "<b>Sections 4.1-4.9 are sandbox numbers.</b> The full-corpus run (1,053 show-years) is reported in results/pairwise_full_report.pdf; sections 4.10 and 4.11 use the full corpus.",
                    "<b>The coverage agenda has moderate blind reliability.</b> Kappa 0.5 at the chunk level against one coder; the group shares are stable under the design-based correction, and the show-level shares average hundreds of chunks, but fine topic shares for a single show-year should be read with the per-code precision and recall in results/agenda_validation.md."])]

# ------------------------------------------------------------------ decisions
story += [P("6. Decisions and next steps", H1),
          *bullets(["<b>Construct:</b> positions voiced on the show. Main measure from whole-show speech so every show is scored; host-only position as a secondary column.",
                    "<b>Design:</b> within-issue pairing (CAP topics) with the fixed Senate ruler, Davidson tie model with order effect; government-operations, elections and health domains flagged or down-weighted; positions in NOMINATE units with SEs; a floor of 8 usable passages per show-period.",
                    "<b>Division of labour with the rubric:</b> the direction score stays for the audience analyses; the pairwise scale carries the reference, the standard errors and the over-time claims; both reported, with their 0.8 correlation.",
                    "<b>Judge:</b> gpt-5.4-mini with the pilot prompt. The larger model buys little.",
                    "<b>Full-corpus run:</b> yearly positions for all 219 shows 2018-2026 on the within-issue design (about 1,700 show-years, roughly $30-40 with topic coding), after the re-transcription chain finishes (about 4 December) so the host-only column comes from the same pass.",
                    "<b>Validation still to add:</b> an independent second coder on the same 200 pairs; a refit of the shows on the senator-guest ruler of 4.10 to test bridging against floor speech; Penn's own lean prompt through the drift design of 4.12, to show directly that their score moves with the model.",
                    "<b>Papers:</b> a methods paper (pairwise + fixed ruler + within-issue design, with the validation package and the with/without-anchor figure as the motivating case) and the substantive paper, which keeps the direction score for audiences and uses the anchored scale for units and change over time.",
                    "<b>For the paper:</b> describe the measure as a strong ordinal scale with a known reference; report the within-party limit from the senator result; report the +0.15 shift only if it survives the full corpus and a survivorship check."])]

# ------------------------------------------------------------------ appendix A prompts
story += [PageBreak(), P("Appendix A. Prompts, verbatim", H1),
          P("Placeholders in braces are filled per call. Structured output is enforced with a JSON schema (extraction: one string field 'positions'; comparison: one field 'answer' with values A, B, Tie)."),
          P("A.1 Extraction (step 1), system and user messages", H2), code(ps.SYSTEM_BREAK), code(ps.PROMPT_BREAK),
          P("{genre} is 'a US political podcast' or 'a US Senate floor speech (Congressional Record)'; {date} is the publication date. Maximum 320 output tokens.", SM),
          P("A.2 Comparison (step 2), system message and template", H2), code(ps.SYSTEM_CMP), code(ps.PROMPT_CMP),
          P("The header {head} and the judging clause {judge} depend on the design:", SM),
          code("pilot head:     " + ps.PROMPT_CMP_PILOT + "\nanchored head:  " + ps.PROMPT_CMP_ANCHORED + "\nruler head:     " + ps.PROMPT_CMP_RULER +
               "\n\nperiod judge:   " + ps.JUDGE_PERIOD + "\nruler judge:    " + ps.JUDGE_RULER),
          P("{period} is '2019-2021' or '2024-2026'. The ruler head and judge are used for every comparison involving a Senate passage in the fixed-ruler design; show-show comparisons keep the period-specific text. Maximum 48 output tokens.", SM),
          P("A.3 Variant prompts (robustness section)", H2),
          P("LEFT-asking: the comparison template with 'further to the RIGHT (more conservative)' replaced by 'further to the LEFT (more liberal)'; answers A and B are swapped before fitting.", SM),
          P("Terse:", SM), code(pv.PROMPT_TERSE), P("Raw passages (no extraction; {a} and {b} are the transcript passages):", SM), code(pv.PROMPT_RAW),
          P("A.4 Topic coding (within-issue design)", H2), code(pi.SYSTEM_CODE), code(pi.PROMPT_CODE),
          P("{positions} is the passage's extracted position list; {topics} is the CAP list below (code: description). Output: primary and optional secondary code.", SM),
          code("\n".join(f"{k}: {v}" for k, v in pi.CAP.items())),
          P("A.5 Human judging page", H2),
          P("Shown to the coder with each pair: 'Both recorded {period}. Based only on the policy positions each speaker personally takes or endorses, whose positions are further to the RIGHT (more conservative)?' with the two extracted position lists as Speaker A and Speaker B, buttons 'A is further right', 'B is further right', 'Tie / can't tell', an optional note, and the transcript under 'show the passage'.", SM)]

# ------------------------------------------------------------------ appendix B files
story += [P("Appendix B. Files and runs", H1),
          table([["item", "where"],
                 ["pipeline (prepare, breakdown, compare, fit; --anchored, --ruler, --variant host)", "step4_ideology/pairwise_scale.py; run_pairwise_*.sh"],
                 ["Senate anchors builder", "step4_ideology/senate_anchors.py -> data/output/pairwise/anchors.csv"],
                 ["robustness variants", "step4_ideology/pairwise_variants.py; results/pairwise_variants.md; results/pairwise/positions_variants.csv"],
                 ["human check", "step4_ideology/human_pairs/ (build_pairs.py, serve.py, index.html, score.py); results/pairwise_human_check.md"],
                 ["horse race vs the Much score", "step4_ideology/horserace_much.py; results/pairwise_horserace.md"],
                 ["with/without anchor comparison", "step4_ideology/anchoring_matters.py, anchoring_memo.py; results/pairwise_anchoring_matters.md/.pdf; figures/pairwise_anchoring_*.png"],
                 ["measurement models", "step4_ideology/bt_models.py; results/pairwise_bt_models.md; results/pairwise/positions_davidson.csv"],
                 ["within-issue design", "step4_ideology/pairwise_issue.py, run_pairwise_issue.sh; results/pairwise_issue.md; results/pairwise/positions_issue.csv; data/output/pairwise/issue/"],
                 ["coverage agenda (4.11)", "step4_ideology/agenda.py, agenda_unit_test.py; step7_audience/9_education_probes/agenda_audience.py; results/agenda*.md; data/output/agenda/"],
                 ["judge drift experiment (4.12)", "step4_ideology/drift_experiment.py, run_drift*.sh; results/drift_experiment.md; figures/drift_experiment*.png; data/output/pairwise/drift/"],
                 ["codebook x prompting factorial (4.13)", "step4_ideology/agenda_factorial.py; results/agenda_factorial.md; figures/agenda_factorial.png; data/output/agenda/factorial_*"],
                 ["reports", "results/pairwise_pilot.md, pairwise_anchored.md, pairwise_ruler.md, pairwise_ruler_host.md"],
                 ["positions", "results/pairwise/positions_{pilot,anchored,ruler,ruler_host}.csv (show_id, theta, se, z, nominate_scale, period)"],
                 ["raw LLM outputs (not in git)", "data/output/pairwise/{breakdowns.jsonl, comparisons*.jsonl, host/, variants/, human/}"],
                 ["external sources", "Voteview HSall_members.csv; govinfo CREC MODS + granule HTML, cached under data/external/crec/"],
                 ["cost", "pilot $2.66; anchors +$2.90; ruler +$0.90; host-only +$3.80; variants +$9.40; within-issue +$3.60; total about $24; coverage agenda +$42 coding, +$1 discovery and validation; drift experiment +$14 (+$20 full pipeline); factorial +$14"]],
                widths=[2.6 * inch, 4.0 * inch])]


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawRightString(letter[0] - 0.9 * inch, 0.6 * inch, f"Pairwise ideology scale: methods memo v5, 21 Dec 2026. Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch, topMargin=0.85 * inch, bottomMargin=0.9 * inch,
                        title="Scaling the ideology of political podcasts by pairwise comparison: methods memo", author="Danielle Yang")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
