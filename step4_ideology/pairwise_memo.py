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


def code(s):
    import textwrap
    lines = []
    for line in s.strip("\n").splitlines():
        lines += textwrap.wrap(line, 98, subsequent_indent="    ") if line.strip() else [""]
    return Preformatted("\n".join(lines), CODE)


story = []
story += [P("Scaling the ideology of political podcasts by pairwise comparison", TITLE),
          P("Methods memo for the Talking at the Audience project. Danielle Yang, 30 November 2026. "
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
            "0.78-0.83 with the existing direction score, 0.55 with hosts' DIME campaign-finance scores, recovers senators' NOMINATE scores at "
            "Spearman 0.80, is monotone in the hand labels, is stable across prompt wordings and a larger judge model (0.86-0.93), and agrees with "
            "a human judge (me, 200 pairs, two passes) as often as the human agrees with herself (0.88 on pairs both decided). Total API cost so far "
            "is about twenty dollars."),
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
            "time, and a measure whose validity we can demonstrate against hand labels, existing scores and human judgment.")]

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

# ------------------------------------------------------------------ limitations
story += [P("5. Limitations", H1),
          *bullets(["<b>Within-party resolution is weak.</b> Speech separates the parties well and orders senators within a party poorly. Claims about distances between two shows on the same side should be made cautiously and with the standard errors.",
                    "<b>Senate floor speech is an imperfect ruler.</b> It is procedural and local in places (0.58 to 0.87 human agreement on senator pairs depending on frame), and the mapping from podcast talk to floor talk is a modelling assumption. Alternatives (candidate debates, party platforms) would be worth a comparison.",
                    "<b>The measure is of voiced positions, not host belief.</b> Guests, clips and quoted opponents count. The host-only variant exists for shows with an identified fixed host.",
                    "<b>Single-axis ambiguity.</b> Libertarian, anti-war and populist-right shows are not well ordered on one axis; their positions move under prompt variants and are where humans and the model disagree.",
                    "<b>External text.</b> The anchors are Senate speech, outside the podcast corpus. The paper's within-corpus analyses do not need them; they matter for the NOMINATE units and the cross-period claim.",
                    "<b>One judge model, one vendor.</b> Robust across OpenAI models and prompts; not yet checked against another vendor.",
                    "<b>Sandbox only so far.</b> All numbers are from the k = 5 slice; the full-corpus run is next."])]

# ------------------------------------------------------------------ decisions
story += [P("6. Decisions and next steps", H1),
          *bullets(["<b>Construct:</b> positions voiced on the show. Main measure from whole-show speech so every show is scored; host-only position as a secondary column.",
                    "<b>Reference:</b> fixed Senate ruler (2019-21 passages), positions reported in NOMINATE units with bootstrap SEs; a floor of 8 usable passages per show-period flagged in the table.",
                    "<b>Judge:</b> gpt-5.4-mini with the pilot prompt. The larger model buys little.",
                    "<b>Full-corpus run:</b> two periods (about 440 show-periods, under $10) or yearly positions for all 219 shows 2018-2026 (about 1,700 show-years, about $30). Decision pending.",
                    "<b>Validation still to add:</b> an independent second coder on the same 200 pairs; a horse race against the Much score on external criteria (DIME, Brookings, listener party and ideology from the Kettering and Pew matches), which needs no new API calls.",
                    "<b>For the paper:</b> describe the measure as a strong ordinal scale with a known reference; report the within-party limit from the senator result; report the +0.12 shift only if it survives the full corpus."])]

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
          P("A.4 Human judging page", H2),
          P("Shown to the coder with each pair: 'Both recorded {period}. Based only on the policy positions each speaker personally takes or endorses, whose positions are further to the RIGHT (more conservative)?' with the two extracted position lists as Speaker A and Speaker B, buttons 'A is further right', 'B is further right', 'Tie / can't tell', an optional note, and the transcript under 'show the passage'.", SM)]

# ------------------------------------------------------------------ appendix B files
story += [P("Appendix B. Files and runs", H1),
          table([["item", "where"],
                 ["pipeline (prepare, breakdown, compare, fit; --anchored, --ruler, --variant host)", "step4_ideology/pairwise_scale.py; run_pairwise_*.sh"],
                 ["Senate anchors builder", "step4_ideology/senate_anchors.py -> data/output/pairwise/anchors.csv"],
                 ["robustness variants", "step4_ideology/pairwise_variants.py; results/pairwise_variants.md; results/pairwise/positions_variants.csv"],
                 ["human check", "step4_ideology/human_pairs/ (build_pairs.py, serve.py, index.html, score.py); results/pairwise_human_check.md"],
                 ["reports", "results/pairwise_pilot.md, pairwise_anchored.md, pairwise_ruler.md, pairwise_ruler_host.md"],
                 ["positions", "results/pairwise/positions_{pilot,anchored,ruler,ruler_host}.csv (show_id, theta, se, z, nominate_scale, period)"],
                 ["raw LLM outputs (not in git)", "data/output/pairwise/{breakdowns.jsonl, comparisons*.jsonl, host/, variants/, human/}"],
                 ["external sources", "Voteview HSall_members.csv; govinfo CREC MODS + granule HTML, cached under data/external/crec/"],
                 ["cost", "pilot $2.66; anchors +$2.90; ruler +$0.90; host-only +$3.80; variants +$9.40; total about $20"]],
                widths=[2.6 * inch, 4.0 * inch])]


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawRightString(letter[0] - 0.9 * inch, 0.6 * inch, f"Pairwise ideology scale: methods memo, 30 Nov 2026. Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch, topMargin=0.85 * inch, bottomMargin=0.9 * inch,
                        title="Scaling the ideology of political podcasts by pairwise comparison: methods memo", author="Danielle Yang")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
