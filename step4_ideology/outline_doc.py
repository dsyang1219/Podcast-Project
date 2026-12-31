"""Build the self-standing outline document (HTML) for the anchored pairwise scaling paper.

Writes results/anchored_scaling_outline.html (figures referenced from ../figures/paper/) and a copy with
flat image paths for publishing as an artifact. Numbers come from figures/paper/numbers.json where the
figure script computed them; the rest are quoted from results/pairwise_full.md, results/drift_experiment.md
and the methods memo.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = json.loads((ROOT / "figures/paper/numbers.json").read_text())
sys.path.insert(0, str(ROOT / "step4_ideology"))
import pairwise_scale as ps  # noqa: E402  (verbatim prompts)

J = [("gpt-4o-mini-2024-07-18", "gpt-4o-mini (July 2024)"), ("gpt-4.1-mini-2025-04-14", "gpt-4.1-mini (April 2025)"),
     ("gpt-5.4-mini-2026-03-17", "gpt-5.4-mini (March 2026)"), ("Qwen_Qwen3-14B", "Qwen3-14B (open weights)"), ("Qwen_Qwen3-32B", "Qwen3-32B (open weights)")]
# from results/drift_experiment.md (per-judge table) and the memo's table 4.12
DRIFT = {"gpt-4o-mini-2024-07-18": dict(mod=37, cons=0.77, se=0.13, sen=0.78),
         "gpt-4.1-mini-2025-04-14": dict(mod=57, cons=0.69, se=0.13, sen=0.77),
         "gpt-5.4-mini-2026-03-17": dict(mod=48, cons=0.73, se=0.12, sen=0.80),
         "Qwen_Qwen3-14B": dict(mod=50, cons=0.64, se=0.16, sen=0.71),
         "Qwen_Qwen3-32B": dict(mod=43, cons=0.55, se=0.20, sen=0.70)}


def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def tr(cells, head=False):
    t = "th" if head else "td"
    return "<tr>" + "".join(f"<{t}>{c}</{t}>" for c in cells) + "</tr>"


def table(rows, caption=None, cls=""):
    out = [f'<table class="{cls}">']
    if caption: out.append(f"<caption>{caption}</caption>")
    out.append("<thead>" + tr(rows[0], True) + "</thead><tbody>" + "".join(tr(r) for r in rows[1:]) + "</tbody></table>")
    return "".join(out)


def fig(src, num, title, caption):
    return f'<figure id="fig{num}"><img src="{{IMG}}{src}" alt="Figure {num}"><figcaption><b>Figure {num}. {title}</b> {caption}</figcaption></figure>'


f1 = N["fig1"]; f2 = N["fig2"]; f3 = N["fig3"]; f4 = N["fig4"]; f5 = {d["model"]: d for d in N["fig5"]}; f6 = N["fig6"]; VY = N["validity_by_year"]

# ------------------------------------------------------------------ tables
t_judges = [["judge", "rubric mean, 2024-26 (sd)", "share 'moderate'", "rubric change", "anchored mean (sd)", "anchored change", "order-consistent", "median SE", "senators vs NOMINATE", "rank agreement with gpt-5.4-mini, rubric / anchored"]]
for m, lab in J:
    rm, rs = f1["rubric"][m]; am, asd = f1["anchored"][m]; d = DRIFT[m]
    rr = f1["rho_rubric"][m][0]; ra = f1["rho_anchored"][m][0]
    agree = "reference" if m == "gpt-5.4-mini-2026-03-17" else f"{rr:.2f} / {ra:.2f}"
    t_judges.append([lab, f"{rm:+.2f} ({rs:.2f})", f"{d['mod']}%", f"{f1['shift']['mean'][m]:+.2f}", f"{am:+.2f} ({asd:.2f})", f"{f1['shift']['nominate_scale'][m]:+.2f}",
                     f"{d['cons']:.2f}", f"{d['se']:.2f}", f"{d['sen']:.2f}", agree])

t_design = [["", "pilot, no anchors", "Senate anchors, free to move", "fixed Senate ruler", "fixed ruler, host speech only"],
            ["comparisons / API cost", "12,120 / $2.66", "23,640 / +$2.90", "23,760 / +$0.90", "26,780 / +$3.80"],
            ["shows, 2019-21 / 2024-26", "99 / 204", "99 / 204", "99 / 204", "88 / 195"],
            ["reliability (1 &minus; SE&sup2;/var)", "0.91 / 0.89", "0.93 / 0.91", "0.93 / 0.91", "0.92 / 0.91"],
            ["Spearman with the rubric's direction score", "0.78 / 0.76", "0.79 / 0.79", "0.77 / 0.79", "0.83 / 0.82"],
            ["Spearman with hosts' DIME CFscores", "0.55 / 0.48", "0.53 / 0.47", "0.55 / 0.48", "0.55 / 0.57"],
            ["|position| vs one-sidedness", "0.50 / 0.39", "0.42 / 0.41", "0.40 / 0.41", "0.48 / 0.48"]]

t_year = [["year", "shows", "split-half reliability", "vs rubric direction score", "vs hosts' DIME", "senators vs DW-NOMINATE"]]
for r in VY:
    t_year.append([str(r["year"]), str(r["shows"]), f"{r['reliability']:.2f}", f"{r['side']:.2f}", f"{r['dime']:.2f}", f"{r['senators']:.2f}"])

t_sen = [["well-measured senators (n 47)", "floor speeches", "podcast appearances"],
         ["Spearman with roll-call DW-NOMINATE", f"{f3['A']['rho']:.2f}", f"{f3['B']['rho']:.2f}"],
         ["slope on roll-call (1 = no compression)", f"{f3['A']['slope']:.2f}", f"{f3['B']['slope']:.2f}"],
         ["mean |residual| from roll-call", "0.23", "0.23"],
         ["within-party Spearman, Democrats and independents", "0.59", "0.82"],
         ["within-party Spearman, Republicans", "0.31", "0.19"],
         ["agreement between the two venues, Pearson", "0.79", ""]]

t_human = [["decided pairs (neither side Tie or undecided)", "agreement", "n"],
           ["coder pass 1 vs coder pass 2", "0.85", "123"], ["model vs coder pass 1", "0.78", "129"], ["model vs coder pass 2", "0.84", "110"],
           ["pairs all three decided: coder vs coder", "0.88", "100"], ["same pairs: model vs coder", "0.82 / 0.84", "100"],
           ["pairs where the coder was consistent with herself: model vs coder", "0.88", "88"]]

t_change = [["years", "all continuing shows", "liberal shows", "conservative shows"],
            ["2018 to 2026", "+0.08 (n 41)", "+0.04 (n 34)", "+0.25 (n 7)"], ["2019 to 2021", "&minus;0.02 (n 52)", "&minus;0.07 (n 41)", "+0.19 (n 11)"],
            ["2021 to 2024", "+0.10 (n 93)", "+0.13 (n 67)", "+0.01 (n 26)"], ["2024 to 2026", "+0.01 (n 156)", "+0.01 (n 107)", "+0.03 (n 49)"],
            ["2019 to 2025", "+0.17 (n 54)", "+0.14 (n 42)", "+0.30 (n 12)"]]

t_extr = [["judge", "show passages returned with no position", "usable pairs", "Spearman with the same judge's fixed-extraction positions", "median SE (NOMINATE units)"]]
for m, lab in J:
    d = f5[m]; t_extr.append([lab, f"{d['none'] * 100:.0f}%", f"{d['pairs']:,}", f"{d['rho']:.2f}", f"{d['se']:.2f}"])

t_cost = [["step", "scale", "API cost"],
          ["sandbox pilot, no anchors", "12,120 verdicts", "$2.66"], ["Senate anchors, fixed ruler, host-only variant", "+38,000 verdicts", "+$7.60"],
          ["judge-prompt variants and the within-issue design", "", "+$13.00"], ["senators-as-guests check (identification + 20,960 verdicts)", "2,004 passages", "$3.45"],
          ["judge-drift experiment, three OpenAI judges, fixed extraction", "3 &times; (11,088 rubric + 21,576 pairwise) calls", "$14"],
          ["judge-drift experiment, own extraction", "3 &times; 11,088 extractions + up to 18,700 verdicts", "about $20"],
          ["two open-weight judges", "same calls, local GPU", "GPU hours only"],
          ["full corpus, 1,053 show-years, 80 passages each", "167,322 verdicts + 2,184 ruler verdicts", "about $40 at the pilot's rate per verdict (estimate)"]]

PROMPTS = {"Extraction, system": ps.SYSTEM_BREAK, "Extraction, user": ps.PROMPT_BREAK, "Comparison, system": ps.SYSTEM_CMP,
           "Comparison, user (fixed-ruler head shown)": ps.PROMPT_CMP.format(head=ps.PROMPT_CMP_RULER, a="{positions of speaker A}", b="{positions of speaker B}", judge="{judging instruction for the period}")}

# ------------------------------------------------------------------ references (verified in session unless marked)
REFS = [
    ("bt", "Bradley, R. A., and M. E. Terry. 1952. Rank analysis of incomplete block designs: I. The method of paired comparisons. <i>Biometrika</i> 39(3/4): 324&ndash;345.", "https://doi.org/10.2307/2334029"),
    ("thurstone", "Thurstone, L. L. 1927. A law of comparative judgment. <i>Psychological Review</i> 34(4): 273&ndash;286.", "https://doi.org/10.1037/h0070288"),
    ("davidson", "Davidson, R. R. 1970. On extending the Bradley-Terry model to accommodate ties in paired comparison experiments. <i>Journal of the American Statistical Association</i> 65(329): 317&ndash;328.", "https://doi.org/10.1080/01621459.1970.10481082"),
    ("db", "Davidson, R. R., and R. J. Beaver. 1977. On extending the Bradley-Terry model to incorporate within-pair order effects. <i>Biometrics</i> 33(4): 693&ndash;702.", "https://doi.org/10.2307/2529467"),
    ("hunter", "Hunter, D. R. 2004. MM algorithms for generalized Bradley-Terry models. <i>Annals of Statistics</i> 32(1): 384&ndash;406.", "https://doi.org/10.1214/aos/1079120141"),
    ("lbg", "Laver, M., K. Benoit, and J. Garry. 2003. Extracting policy positions from political texts using words as data. <i>American Political Science Review</i> 97(2): 311&ndash;331.", "https://doi.org/10.1017/S0003055403000698"),
    ("sp", "Slapin, J. B., and S.-O. Proksch. 2008. A scaling model for estimating time-series party positions from texts. <i>American Journal of Political Science</i> 52(3): 705&ndash;722.", "https://doi.org/10.1111/j.1540-5907.2008.00338.x"),
    ("benoit", "Benoit, K., D. Conway, B. E. Lauderdale, M. Laver, and S. Mikhaylov. 2016. Crowd-sourced text analysis: Reproducible and agile production of political data. <i>American Political Science Review</i> 110(2): 278&ndash;295.", "https://doi.org/10.1017/S0003055416000058"),
    ("cm", "Carlson, D., and J. M. Montgomery. 2017. A pairwise comparison framework for fast, flexible, and reliable human coding of political texts. <i>American Political Science Review</i> 111(4): 835&ndash;843.", "https://doi.org/10.1017/S0003055417000302"),
    ("am", "Aldrich, J. H., and R. D. McKelvey. 1977. A method of scaling with applications to the 1968 and 1972 presidential elections. <i>American Political Science Review</i> 71(1): 111&ndash;130.", "https://doi.org/10.2307/1956957"),
    ("king", "King, G., C. J. L. Murray, J. A. Salomon, and A. Tandon. 2004. Enhancing the validity and cross-cultural comparability of measurement in survey research. <i>American Political Science Review</i> 98(1): 191&ndash;207.", "https://doi.org/10.1017/S000305540400108X"),
    ("jessee", "Jessee, S. 2020. Estimating individuals' political perceptions while adjusting for differential item functioning. <i>Political Analysis</i> 29(1): 1&ndash;18.", "https://doi.org/10.1017/pan.2020.13"),
    ("lamp", "Wu, P. Y., J. A. Tucker, J. Nagler, and S. Messing. 2023. Large language models can be used to estimate the latent positions of politicians. arXiv:2303.12057.", "https://arxiv.org/abs/2303.12057"),
    ("cgcot", "Wu, P. Y., J. Nagler, J. A. Tucker, and S. Messing. 2024. Concept-guided chain-of-thought prompting for pairwise comparison scoring of texts with large language models. <i>2024 IEEE International Conference on Big Data</i>. arXiv:2310.12049.", "https://arxiv.org/abs/2310.12049"),
    ("lmg", "Le Mens, G., and A. Gallego. 2025. Positioning political texts with large language models by asking and averaging. <i>Political Analysis</i> 33: 274&ndash;282.", "https://doi.org/10.1017/pan.2024.29"),
    ("licht", "Licht, H., R. Sarkar, P. Y. Wu, P. Goel, N. Stoehr, E. Ash, and A. Hoyle. 2025. Measuring scalar constructs in social science with LLMs. <i>Proceedings of EMNLP 2025</i>. arXiv:2509.03116.", "https://arxiv.org/abs/2509.03116"),
    ("burnham", "Burnham, M. 2024. Semantic scaling: Bayesian ideal point estimates with large language models. arXiv:2405.02472.", "https://arxiv.org/abs/2405.02472"),
    ("gilardi", "Gilardi, F., M. Alizadeh, and M. Kubli. 2023. ChatGPT outperforms crowd workers for text-annotation tasks. <i>Proceedings of the National Academy of Sciences</i> 120(30): e2305016120.", "https://doi.org/10.1073/pnas.2305016120"),
    ("ziems", "Ziems, C., W. Held, O. Shaikh, J. Chen, Z. Zhang, and D. Yang. 2024. Can large language models transform computational social science? <i>Computational Linguistics</i> 50(1): 237&ndash;291.", "https://doi.org/10.1162/coli_a_00502"),
    ("tornberg", "T&ouml;rnberg, P. 2024. Best practices for text annotation with large language models. <i>Sociologica</i> 18(2): 67&ndash;85.", "https://doi.org/10.6092/issn.1971-8853/19461"),
    ("ornstein", "Ornstein, J. T., E. N. Blasingame, and J. S. Truscott. 2025. How to train your stochastic parrot: Large language models for political texts. <i>Political Science Research and Methods</i> 13(2): 264&ndash;281.", "https://doi.org/10.1017/psrm.2024.64"),
    ("heseltine", "Heseltine, M., and B. Clemm von Hohenberg. 2024. Large language models as a substitute for human experts in annotating political text. <i>Research &amp; Politics</i> 11(1).", "https://doi.org/10.1177/20531680241236239"),
    ("dsl", "Egami, N., M. Hinck, B. M. Stewart, and H. Wei. 2023. Using imperfect surrogates for downstream inference: Design-based supervised learning for social science applications of large language models. <i>Advances in Neural Information Processing Systems</i> 36. arXiv:2306.04746.", "https://arxiv.org/abs/2306.04746"),
    ("penn", "Haider, S., S. Tohidi, A. Wang, A. D&ouml;rr, D. M. Rothschild, C. Callison-Burch, and D. J. Watts. 2025. Media Bias Detector: Designing and implementing a tool for real-time selection and framing analysis of news coverage. arXiv:2509.25649.", "https://arxiv.org/abs/2509.25649"),
    ("voteview", "Lewis, J. B., K. Poole, H. Rosenthal, A. Boche, A. Rudkin, and L. Sonnet. 2026. Voteview: Congressional roll-call votes database.", "https://voteview.com/"),
    ("bonica", "Bonica, A. 2014. Mapping the ideological marketplace. <i>American Journal of Political Science</i> 58(2): 367&ndash;386.", "https://doi.org/10.1111/ajps.12062"),
    ("cap", "Jones, B. D., F. R. Baumgartner, S. M. Theriault, D. A. Epp, C. Khandekar, and A. Little. 2025. Policy Agendas Project master codebook. Comparative Agendas Project.", "https://www.comparativeagendas.net/"),
    ("much", "Much, R., and co-authors. 2026. [Seven-point ideology rubric for podcast passages, Appendix I, Tasks 5 and 6; Gemini 3 Flash Preview.] <b>Full reference to be supplied by the author; cited here from the project's local copy of the appendix.</b>", ""),
    ("measurement", "O'Hagan, S., and A. Schein. 2023. Measurement in the age of LLMs: An application to ideological scaling. arXiv:2312.09203.", "https://arxiv.org/abs/2312.09203"),
]
RK = {k: i + 1 for i, (k, _, _) in enumerate(REFS)}


def c(*keys): return "[" + ", ".join(f'<a href="#ref-{k}">{RK[k]}</a>' for k in keys) + "]"


# ------------------------------------------------------------------ document
CSS = """
body{font-family:Georgia,'Times New Roman',serif;color:#1c1c1c;max-width:880px;margin:0 auto;padding:28px 22px 60px;line-height:1.5;font-size:16px;background:#fff}
h1{font-size:28px;line-height:1.2;margin:0 0 6px}h2{font-size:21px;margin:40px 0 10px;border-bottom:1px solid #ddd;padding-bottom:4px}h3{font-size:17px;margin:24px 0 6px}
.byline{color:#555;margin-bottom:22px}.abstract{background:#f6f5f1;padding:14px 18px;border-left:3px solid #1f4e79;margin:18px 0 26px}
figure{margin:24px 0}figure img{width:100%;height:auto;border:1px solid #e3e3e3}figcaption{font-size:13.5px;color:#444;margin-top:6px;line-height:1.45}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:14px 0 18px;font-family:Helvetica,Arial,sans-serif}caption{text-align:left;font-weight:bold;padding:4px 0 6px;font-size:13.5px}
th,td{border-bottom:1px solid #ddd;padding:5px 7px;text-align:left;vertical-align:top}th{background:#f3f3f3;font-weight:600}td:first-child{white-space:normal}
ul,ol{padding-left:22px}li{margin:4px 0}.box{border:1px solid #ddd;padding:12px 16px;margin:16px 0;background:#fafafa}
pre{background:#f3f3f3;padding:10px 12px;font-size:12.5px;white-space:pre-wrap;border:1px solid #e0e0e0;font-family:Menlo,Consolas,monospace}
.refs li{font-size:14px;margin:6px 0}.refs a{word-break:break-all}a{color:#1f4e79}.small{font-size:13.5px;color:#555}.toc{columns:2;font-size:14px}
.key{background:#eef3f8;padding:12px 16px;border-radius:3px;margin:14px 0}
@media print{body{max-width:none;font-size:11.5pt}figure{break-inside:avoid}table{break-inside:avoid}}
"""

H = []
A = H.append
A(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>An anchored pairwise scale for the ideology of political podcasts</title><style>{CSS}</style></head><body>")
A("<h1>An anchored pairwise scale for the ideology of political podcasts</h1>")
A("<div class='byline'>Working outline with figures, tables and references &middot; Danielle Yang, California Institute of Technology &middot; draft of 25 December 2026 &middot; based on the Talking at the Audience corpus (with R. Michael Alvarez)</div>")
A("""<div class='abstract'><b>Summary.</b> Scores that a large language model assigns to political text on an absolute scale ("rate this passage from &minus;3 to +3") depend on which model does the rating.
Across three generations of one vendor's small models and two open-weight models, the same podcast passages get mean scores that differ by 0.4 scale points, spreads that differ by a third,
and an estimated five-year shift in the podcast field that ranges from +0.06 to +0.28 points. The models agree on <i>order</i> (rank correlation 0.9 within a vendor, 0.8 across vendors), so what drifts is the yardstick, not the eye.
I describe a measure that keeps only the ordinal judgment. The model extracts each speaker's stated positions, then answers which of two position lists sits further right. A Bradley-Terry model turns the
verdicts into positions, and a fixed ruler of 91 senators' 2019-21 floor speeches, mapped to DW-NOMINATE, gives the positions a unit that does not move when the judge or the period changes.
On the podcast corpus the anchored positions keep the same spread (sd 0.40-0.41) under every judge, agree on level within standard error across the three OpenAI generations, and give a period change of
+0.10 to +0.16 NOMINATE units. Senators who appear as podcast guests land where their roll-call votes put them (Spearman 0.88, slope 1.09), and the model matches a human judge as often as she matches herself (0.88).
Applied to 1,053 show-years from 2018 to 2026, the scale shows the field moving right by about 0.19 units, about half from continuing shows and half from entry. The residual model dependence is in the extraction step, not the verdicts, which fixes the protocol: extract once with a disclosed model, re-judge freely, and report the no-position rate.</div>""")

A("<div class='toc'><b>Contents</b><ol><li><a href='#s1'>The problem: judge drift</a></li><li><a href='#s2'>The method</a></li><li><a href='#s3'>Validation</a></li><li><a href='#s4'>Application: the field 2018-2026</a></li><li><a href='#s5'>Where model dependence lives</a></li><li><a href='#s6'>Cost and reproducibility</a></li><li><a href='#s7'>Limitations</a></li><li><a href='#s8'>What is left out, and next steps</a></li><li><a href='#refs'>References</a></li><li><a href='#appa'>Appendix A: prompts</a></li><li><a href='#appb'>Appendix B: data and files</a></li></ol></div>")

# ---- 1
A("<h2 id='s1'>1. The problem: judge drift</h2>")
A(f"""<p>Since 2023 the common way to put political text on an ideological scale with a large language model has been to ask the model for a number: a point on a seven-point or
eleven-point scale, or a probability of leaning left {c('gilardi', 'ziems', 'tornberg', 'ornstein', 'heseltine')}. Penn's Media Bias Detector scores every news article this way with a single model
{c('penn')}, and direct elicitation of legislators' positions is checked against roll calls the same way {c('lamp', 'lmg', 'measurement', 'burnham')}. The podcast literature does the same; the seven-point rubric I use as the comparison here comes from Much and co-authors {c('much')}. The advantages are real: one call per text, a
familiar unit, no design. The cost is that the unit is the model's. There is no external fact that fixes what "+2" means, so when the model changes, or is retrained, the unit can move with it.</p>
<p>I tested how much it moves. Same 9,068 sandbox passages from 204 shows in two periods (2019-21 and 2024-26), same extracted positions, same comparison pairs; only the judge changes.
Five judges: three generations of OpenAI's small model (gpt-4o-mini of July 2024, gpt-4.1-mini of April 2025, gpt-5.4-mini of March 2026) and two open-weight models run locally (Qwen3-14B and Qwen3-32B).
Each judge ran both the absolute rubric and the pairwise verdicts.</p>""")
A(fig("fig1_judges.png", 1, "Five judges, same passages.", "A: each dot is a show's mean seven-point label in 2024-26 under one judge; bars mark the mean and one standard deviation. B: the same shows' anchored positions in DW-NOMINATE units, with the median Democratic and Republican senators of the ruler for reference. C: the estimated change from 2019-21 to 2024-26 over the 99 shows present in both periods, with 95% intervals. Positions were extracted once by gpt-5.4-mini; only the judge varies."))
A(table(t_judges, "Table 1. The five judges on the sandbox. Rubric in scale points (&minus;3 to +3), anchored positions in DW-NOMINATE units; 'change' is the 2019-21 to 2024-26 mean change over the 99 shows in both periods; 'order-consistent' is the share of pairs judged the same way in both orderings; 'senators' is the Spearman correlation of the ruler senators' fitted positions with their roll-call DW-NOMINATE."))
A(f"""<div class='key'><b>Reading.</b> The rubric's level moves by 0.38 scale points between OpenAI generations (gpt-4o-mini +0.28 against gpt-5.4-mini &minus;0.10), its spread by a third (sd 0.80 to 1.05),
and its share of "moderate" labels from 37% to 57%. The estimated five-year change ranges from +0.06 to +0.28 points, a factor of four, and the open-weight judges fall in between. Order survives:
the rubric means rank the shows the same way under every judge (Spearman 0.92-0.93 within OpenAI, 0.81-0.89 for Qwen against OpenAI). The anchored positions keep sd 0.40-0.41 under four of the five judges,
their levels agree within 0.05-0.08 units across the OpenAI generations (median SE 0.13), and the change is +0.10 to +0.16. Qwen3-14B sits 0.26 units higher and Qwen3-32B has a wider spread; both
fail the ruler diagnostics the OpenAI judges pass (order-consistency 0.55-0.64, senators 0.70-0.71), which is the point of having diagnostics.</div>""")

# ---- 2
A("<h2 id='s2'>2. The method</h2>")
A(f"""<p>The design keeps the ordinal judgment, which the drift experiment shows models share, and discards the cardinal one, which they do not. It has four steps.</p>
<ol>
<li><b>Extraction.</b> For each passage of 120-220 words the model lists the policy positions the speaker personally takes, one per line as "issue: stance", or writes <i>none</i>. The prompt forbids rating and asks only for positions the speaker holds, not ones they describe or attack (Appendix A). This step is what makes the comparison a comparison of stated positions rather than of style or topic.</li>
<li><b>Pairwise verdicts.</b> For a pair of position lists the model answers which speaker is further to the right, or <i>Tie</i>. Every pair is asked in both orders. Pairs are drawn within the same Comparative Agendas Project topic {c('cap')}, so a passage about immigration is compared with another passage about immigration; this within-issue design beat cross-domain pairing on every validity criterion at the same cost. Pairwise elicitation is the design that human-coding work found most reliable {c('cm', 'benoit')} and that recent LLM work has adopted {c('cgcot', 'licht')}.</li>
<li><b>Scaling.</b> Verdicts become positions through the Bradley-Terry model {c('bt', 'thurstone')} fitted by Hunter's MM algorithm {c('hunter')}; ties count as half wins. Davidson's tie model with an order-effect term {c('davidson', 'db')} fitted by maximum likelihood reproduces the positions exactly and estimates the position bias instead of cancelling it: the first-listed speaker wins 59% of the time at equal positions, which is why both orderings are needed. Bootstrap standard errors resample comparisons.</li>
<li><b>The ruler.</b> 2,020 floor-speech passages from 91 senators of the 2019-21 Congress enter every fit as fixed anchors, and the fitted scale is mapped to the senators' roll-call DW-NOMINATE {c('voteview')} by a linear fit. The anchors do the job vignettes do in survey measurement {c('king', 'am', 'jessee')} and that reference texts do in Wordscores {c('lbg')}: they fix the unit and the origin from outside the data being scaled, so positions in different years, and under different judges, are on the same scale.</li>
</ol>
<p>The two figures below show why the ruler matters and what the resulting scale adds over the rubric.</p>""")
A(fig("fig2_ruler.png", 2, "The same verdicts, with and without the ruler.", f"Eight named shows (A, B) and all 99 shows scored in both periods (C). A: each period standardised over its own shows, so by construction the average show cannot move and a stationary show looks like it moved against the field. B: the 2019-21 Senate ruler enters both periods, so a show's change is measured against senators, not against other shows. C: the two scalings agree on the sign of a show's change only {f2['sign_agree'] * 100:.0f}% of the time; the mean change with the ruler is +{f2['mean_change_ruler']:.2f} units ({f2['right']} shows right, {f2['left']} left)."))
A(f"""<p>Without an external anchor, a scale of relative positions is identified only up to location and spread within each period. Wordfish {c('sp')} and unanchored LLM scores have the same limitation;
it is harmless for a cross-section and fatal for a time series. In panel A of Figure 2 Pod Save America appears to move left by 0.66 standard deviations between 2019-21 and 2024-26; with the ruler (B) it does not move at all (&minus;0.38 to &minus;0.33), and what looked like its leftward move was the field moving right around it. Within a period the two scalings rank shows almost identically (Spearman {f2['rank_corr_within'][0]:.2f} and {f2['rank_corr_within'][1]:.2f}); the disagreement is entirely about change.</p>""")
A(fig("fig6_side_not_distance.png", 3, "The rubric says which side; the ruler says how far.", f"Each dot is one of {f6['n']} shows in the full corpus, 2018-2026: its mean rubric direction score (share of political passages labelled conservative minus share labelled liberal) against its precision-weighted mean anchored position. Rank correlation {f6['rho']:.2f}. The shaded band marks {f6['band_n']} shows with the same rubric score; their anchored positions span {f6['band_span']:.2f} NOMINATE units, more than the {f6['caucus_gap']:.2f} units between the median Democratic and Republican senators. The grey region is the space between the two caucus medians."))
A("""<p>The rubric and the anchored scale agree on side and broadly on order. What the rubric cannot do is say how far apart two shows on the same side are in any unit a reader can interpret.
Eighteen shows that the rubric scores identically spread across a range wider than the gap between the parties' Senate medians. The rubric is a direction score; the ruler is a distance.</p>""")

# ---- 3
A("<h2 id='s3'>3. Validation</h2>")
A("<h3>3.1 Design runs on the sandbox</h3>")
A("<p>The design was built in four runs, each keeping the earlier verdicts where the seeds allow, so the differences are due to the design change rather than resampling. Table 2 reports reliability and three external checks: the rubric's own direction score, the DIME CFscores of hosts who made political donations " + c('bonica') + ", and the one-sidedness of the show's audience from the project's listener survey.</p>")
A(table(t_design, "Table 2. Validity of the within-period positions across the four sandbox designs (2019-21 / 2024-26)."))
A("<h3>3.2 External validity: senators in two venues</h3>")
A(f"""<p>The strongest check uses people whose positions are known from a different kind of behaviour. Seventy-five of the 91 ruler senators appear as guests on 129 of the shows. Their own words as guests
(2,004 passages, cut and scored by the unchanged pipeline) were fitted as one entity per senator alongside every show and the floor-speech anchors. If the scale measures what it claims, a senator talking
on a podcast should land where their votes put them, and where their floor speeches put them.</p>""")
A(fig("fig3_senators.png", 4, "Senators as podcast guests land where their votes put them.", f"A: the 91 ruler senators' floor-speech positions against roll-call DW-NOMINATE. B: the same scale applied to senators' speech as podcast guests. C: each senator's two venues against each other. Solid dots are the {f3['A']['n']} well-measured senators (at least 20 guest passages from at least 3 episodes); the line is fitted to them; the dotted line is the identity."))
A(table(t_sen, "Table 3. Senators in two venues, well-measured subset."))
A("""<p>Podcast speech recovers roll-call ideology at least as well as floor speech does (Spearman 0.88 against 0.85), and neither venue compresses the scale (slopes 1.09 and 0.98). Within-party order is recovered well for Democrats and poorly for Republicans in both venues, which matches what text scaling usually finds for the modern Republican caucus. The two venues agree with each other at Pearson 0.79.</p>""")
A("<h3>3.3 Stability across years</h3>")
A(fig("fig3b_validity_by_year.png", 5, "Reliability and validity of the yearly positions, 2018-2026.", "Full corpus, main fit. Split-half reliability; Spearman with the rubric's direction score; Spearman of the ruler senators' fitted positions with roll-call DW-NOMINATE (the ruler is refitted inside every year); Spearman with hosts' DIME scores."))
A(table(t_year, "Table 4. Yearly fits on the full corpus."))
A("<p>Reliability stays at 0.94-0.97 as the number of shows grows from 42 to 202. The ruler senators' positions, refitted inside adjacent years, correlate 0.94-0.96 with each other, so the unit holds from year to year. Single-show positions correlate 0.80-0.88 between adjacent years, with mean absolute changes of 0.14-0.19 units against 0.09 expected from the standard errors alone.</p>")
A("<h3>3.4 Human check</h3>")
A("<p>I judged 200 of the model's pairs myself, twice, with A and B swapped and the order shuffled on the second pass (160 podcast pairs across the close, middle and far terciles of fitted distance, 40 senator pairs). A same-day retest overstates human consistency, so the human-human numbers are an upper bound on what an independent second coder would give.</p>")
A(table(t_human, "Table 5. Agreement between the model's verdicts and a human judge on decided pairs."))
A("<p>Where the coder agreed with herself, the model agreed with her 0.88 of the time, equal to her own consistency: the judge is at the single-coder ceiling. Agreement rises with fitted distance (0.72 in the middle tercile, 0.87-0.90 for far-apart shows). The eleven stable disagreements are same-side pairs with thin or unrelated content. An independent second coder is still wanted (Section 8).</p>")

# ---- 4
A("<h2 id='s4'>4. Application: the field, 2018-2026</h2>")
A(f"""<p>With a unit that holds across years, the yearly positions can be read as a time series. The full corpus is 204 shows and {f4['n_show_years']:,} show-years with at least 12 political passages from at least three episodes in a year; up to 80 passages per show-year, 50 show and 30 ruler matchups each, both orderings, 167,322 verdicts.</p>""")
A(fig("fig4_series.png", 6, "The podcast field moved right.", f"A: mean anchored position of all scored shows by year (54 shows in 2019, 202 in 2026) and of the balanced panel of {f4['panel_n']} shows scored every year from 2019. B: the balanced panel by side ({f4['panel_L']} liberal, {f4['panel_R']} conservative shows, side from the rubric's direction score)."))
A(table(t_change, "Table 6. Change in NOMINATE units among shows present in both years (composition held fixed)."))
A(f"""<p>The field's mean moved from {f4['field']['2019']:+.2f} in 2019 to {f4['field']['2026']:+.2f} in 2026, a change of +{f4['field_change']:.2f} units, about a quarter of the distance between the parties' Senate medians. Roughly half is movement of continuing shows (the balanced panel moves +{f4['panel_change']:.2f}, and +{f4['panel_change_2025']:.2f} to its 2025 peak) and half is entry of new, more conservative shows. Both sides of the panel drift right by similar amounts; the conservative shows' 2025 spike is the one year-specific feature. The anchored scale makes all of these statements possible; an unanchored or absolute scale would give a different answer under each judge (Figure 1C).</p>""")

# ---- 5
A("<h2 id='s5'>5. Where model dependence lives</h2>")
A("<p>The drift experiment of Section 1 held the extraction fixed and varied the judge. The full-pipeline variant lets each judge redo the extraction as well, so the whole pipeline varies with the model.</p>")
A(fig("fig5_extraction.png", 7, "Model dependence lives in the extraction step.", "Each judge redoes the extraction on every passage and anchor, then judges the planned pairs from its own extraction; pairs with no position on either side are dropped. A: rank agreement of the resulting positions with the same judge's fixed-extraction positions, against the share of show passages the judge returned with no position. B: median standard error of the positions."))
A(table(t_extr, "Table 7. The full-pipeline variant."))
A("""<p>Given the same extracted positions, the OpenAI judges agree on order at 0.92-0.93 and on level within standard error. Given their own extractions they stop agreeing on what a passage says: gpt-4.1-mini returns no position for 65% of show passages against 28-31% for the other two generations, and its positions then agree with its fixed-extraction positions only 0.64. The two open-weight models return no position for three quarters of passages and their own-extraction fits are unusable (median SE 0.6-0.9 units). The verdict step is robust; the extraction step is where the model's reading of the text enters.</p>
<div class='key'><b>Protocol that follows.</b> (1) Extract once, with a disclosed model and prompt, and archive the extractions; they are the data. (2) Report the no-position rate per model and per period; a rise in it is the first sign of a changed model. (3) Judge pairs, in both orders, with any model that passes the ruler diagnostics (order-consistency above about 0.7, senators recovered against roll call above about 0.75); the verdicts can be re-judged by a later model without changing the scale. (4) Keep the ruler fixed across periods and refit it inside each; report its year-to-year stability. (5) Report positions in the ruler's unit with bootstrap standard errors.</div>""")

# ---- 6
A("<h2 id='s6'>6. Cost and reproducibility</h2>")
A("<p>All API calls used gpt-5.4-mini unless stated ($0.25 per million input tokens, $2.00 per million output tokens at the time of the runs) at about 1,100-1,400 comparisons per minute with 12 workers. The open-weight judges ran on one NVIDIA GB10 with a shard-wise loader; the 32B model loads in 61 GiB.</p>")
A(table(t_cost, "Table 8. Scale and cost of each step. The full-corpus figure is an estimate from the pilot's cost per verdict; the exact invoice line was not recorded."))

# ---- 7
A("<h2 id='s7'>7. Limitations</h2>")
A("""<ul>
<li><b>The ruler is a choice.</b> Senate floor speech of 2019-21 defines the unit. A different legislature, period or venue would give a different unit; what the design guarantees is that the unit is disclosed and fixed, not that it is the right one. The two-venue check (Figure 4) shows the senators' podcast speech lands on the same scale as their floor speech, which is the evidence that the ruler transfers to the genre.</li>
<li><b>Policy ideology, not partisanship.</b> The comparison asks about stated policy positions. Shows whose content is hostile to one party but carries few policy positions sit near the midpoint; anti-Trump institutional shows are the clear case. A separate partisan-strength measure handles that dimension and is outside this paper.</li>
<li><b>One human coder.</b> The human check is the author against herself on the same day. It bounds the model's agreement from above; an independent coder is needed to bound it from below.</li>
<li><b>Two vendors.</b> Five judges from two families are not a sample of all models. The open-weight judges show the diagnostics can reject a judge; they do not show every judge that passes them would agree.</li>
<li><b>Within-party resolution.</b> Republican senators are recovered poorly within party in both venues (Spearman 0.19-0.31). Distances among right-of-centre shows carry more error than distances across the midpoint.</li>
<li><b>Extraction is the model's reading.</b> Section 5 locates the model dependence rather than removing it. A different extraction model gives a different no-position rate and, for weak models, a different scale.</li>
</ul>""")

# ---- 8
A("<h2 id='s8'>8. What is left out, and next steps</h2>")
A("""<p>This outline is the methods paper. Three pieces of the project are deliberately not in it: the coverage-agenda measure and its codebook-by-prompting factorial against Penn's taxonomy, the partisan-strength codebook, and the audience analyses that use the rubric's direction score (the rubric predicts listener partisanship better than the pairwise scale, so the audience work keeps it). Each belongs in a separate paper.</p>
<p>Before submission:</p>
<ol>
<li><b>Second coder.</b> A packet of 200 pairs for an independent coder, blind to the model's verdicts, to replace the upper bound in Table 5 with an interval; a blind gold set of that size also allows design-based correction of any downstream estimate that uses the model's labels """ + c('dsl') + """.</li>
<li><b>Penn's lean prompt through the drift design.</b> Running the Media Bias Detector's own lean prompt under the five judges (about $10) would show the drift on the published instrument rather than on a rubric that resembles it.</li>
<li><b>Rubric series over the full corpus.</b> Figure 6 shows the anchored series only; the rubric's yearly series under the same model would make the comparison of the two measures' trends direct rather than inferred from the sandbox.</li>
<li><b>Writing.</b> Target: a methods paper of about 8,000 words for Political Analysis or Political Science Research and Methods, sections following this outline, with Figures 1, 2 and 3 in the main text and the rest in a supplement.</li>
</ol>""")

# ---- references
A("<h2 id='refs'>References</h2><ol class='refs'>")
for k, text, url in REFS:
    link = f' <a href="{url}">{url}</a>' if url else ""
    A(f"<li id='ref-{k}'>{text}{link}</li>")
A("</ol><p class='small'>All references except Much et al. were checked against the publisher or arXiv record during drafting; DOIs and arXiv numbers are given where they exist. The Davidson and Beaver (1977) page numbers and DOI were taken from memory and should be confirmed against the journal.</p>")

# ---- appendix A
A("<h2 id='appa'>Appendix A. Prompts, verbatim</h2><p>From the production script. Curly-brace fields are filled per passage or pair; the comparison prompt's first line and judging instruction change with the design (pilot, period-anchored, or fixed ruler), and the fixed-ruler form is shown.</p>")
for k, v in PROMPTS.items():
    A(f"<h3>{k}</h3><pre>{esc(v)}</pre>")
A("<p>Both calls request JSON and run at temperature 0. The extraction response is capped at 320 tokens; a passage is usable when the extraction is neither <i>none</i> nor shorter than a few words.</p>")

# ---- appendix B
A("<h2 id='appb'>Appendix B. Data and files</h2>")
A(table([["item", "location in the repository"],
         ["pipeline (extraction, comparison, fit, ruler)", "step4_ideology/pairwise_scale.py"],
         ["judge-drift experiment, including the open-weight loader", "step4_ideology/drift_experiment.py, results/drift_experiment.md"],
         ["full-corpus yearly fit", "results/pairwise_full.md, results/pairwise/positions_full.csv"],
         ["senators as guests", "data/output/pairwise/full/senators_podcast_vs_floor.csv"],
         ["human judging page and results", "step4_ideology/human_pairs/"],
         ["figures in this document", "step4_ideology/paper_figures.py, figures/paper/"],
         ["full methods memo (version 5, 20 pp.)", "results/pairwise_methods_memo.pdf"],
         ["illustrated full-corpus report", "results/pairwise_full_report.pdf"]], "Table 9. Where each result lives."))
A("<p class='small'>Transcripts and respondent-level survey data are not distributed with the repository. DW-NOMINATE scores are from Voteview; DIME scores from Bonica's Database on Ideology, Money in Politics, and Elections.</p>")
A("</body></html>")

html = "".join(H)
out_repo = ROOT / "results/anchored_scaling_outline.html"
out_repo.write_text(html.replace("{IMG}", "../figures/paper/"))
flat = sys.argv[1] if len(sys.argv) > 1 else None
if flat:
    Path(flat).write_text(html.replace("{IMG}", ""))
print("wrote", out_repo, "and", flat, len(html), "chars")
