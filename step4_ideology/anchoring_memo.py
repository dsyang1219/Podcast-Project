#!/usr/bin/env python3
"""Short PDF for the advisor: does the Senate ruler matter? Builds on anchoring_matters.py outputs.
    .venv/bin/python step4_ideology/anchoring_memo.py  -> results/pairwise_anchoring_matters.pdf
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "step4_ideology"))
from anchoring_matters import load, EXAMPLES  # noqa: E402

OUT = ROOT / "results/pairwise_anchoring_matters.pdf"
BLUE, RED, INK, MUTE, PALE, LINE = "#257de0", "#ec4647", "#191919", "#666666", "#f3f3ef", "#d9d9d4"

ss = getSampleStyleSheet()
T = ParagraphStyle("t", parent=ss["Title"], fontSize=17, leading=21, alignment=0, spaceAfter=2)
SUB = ParagraphStyle("sub", parent=ss["Normal"], fontSize=9.5, textColor=colors.HexColor(MUTE), spaceAfter=10)
H = ParagraphStyle("h", parent=ss["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
B = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.6, leading=13, spaceAfter=5)
SM = ParagraphStyle("sm", parent=B, fontSize=8.3, leading=10.5, textColor=colors.HexColor(MUTE))
CAP = ParagraphStyle("cap", parent=SM, alignment=1)
BIG = ParagraphStyle("big", parent=B, fontSize=20, leading=23, fontName="Helvetica-Bold", alignment=1, spaceAfter=0)
TILE = ParagraphStyle("tile", parent=SM, alignment=1, fontSize=8.3)
CALL = ParagraphStyle("call", parent=B, fontSize=10.5, leading=14.5, spaceAfter=0)
TC = ParagraphStyle("tc", parent=B, fontSize=8.5, leading=10.5, spaceAfter=0)
TH = ParagraphStyle("th", parent=TC, fontName="Helvetica-Bold")
POS = ParagraphStyle("pos", parent=SM, fontSize=7.8, leading=9.8, leftIndent=6, textColor=colors.HexColor(INK))


def P(t, s=B):
    return Paragraph(t, s)


def callout(text, color=PALE):
    t = Table([[Paragraph(text, CALL)]], colWidths=[6.7 * inch])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                           ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9), ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(BLUE))]))
    return t


def tiles(items):
    cells = [[Paragraph(v, BIG) for v, _ in items], [Paragraph(l, TILE) for _, l in items]]
    t = Table(cells, colWidths=[6.7 * inch / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PALE)), ("TOPPADDING", (0, 0), (-1, 0), 10), ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
                           ("LINEAFTER", (0, 0), (-2, -1), 0.6, colors.white)]))
    return t


def grid(rows, widths, header=True):
    data = [[Paragraph(str(c), TH if (header and i == 0) else TC) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(LINE)), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header: st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PALE)))
    t.setStyle(TableStyle(st)); return t


def img(name, w):
    p = ROOT / "figures" / name
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(p)).getSize()
    return Image(str(p), width=w, height=w * ih / iw)


def positions(show_id, period, k=2, seed=3):
    br = {}
    for l in open(ROOT / "data/output/pairwise/breakdowns.jsonl"):
        x = json.loads(l); br[x["chunk_id"]] = x["positions"]
    p = pd.read_csv(ROOT / "data/output/pairwise/passages.csv", dtype=str); p["pos"] = p.chunk_id.map(br)
    q = p[(p.show_id == show_id) & (p.period == period) & p.pos.notna() & (p.pos.str.lower() != "none")]
    rng = np.random.default_rng(seed); idx = rng.choice(len(q), min(4, len(q)), replace=False)[:k]
    out = []
    for i in idx:
        lines = [x.strip() for x in q.iloc[i].pos.replace(" | ", "\n").split("\n") if x.strip()][:2]
        out.append("; ".join(x[:95] for x in lines))
    return out


def case_card(d, ref, sid, title, verdict):
    r = d.loc[sid]
    rows = [["", "'19-21", "'24-26", "change"],
            ["without ruler (SD)", f"{r.z1:+.2f}", f"{r.z2:+.2f}", f"{r.dz:+.2f}"],
            ["with ruler (NOMINATE)", f"{r.n1:+.2f}", f"{r.n2:+.2f}", f"{r.dn:+.2f}, t {r.t:.1f}"],
            ["Much rubric (labels)", f"{r.m1:+.2f}", f"{r.m2:+.2f}", f"{r.dm:+.2f}"]]
    body = [P(f"<b>{title}</b>", B), grid(rows, [1.3 * inch, 0.5 * inch, 0.5 * inch, 0.8 * inch]), Spacer(1, 4), P(verdict, SM), Spacer(1, 3)]
    for per, lab in [("P1", "2019-21"), ("P2", "2024-26")]:
        body.append(P(f"<b>{lab}</b>, two of its extracted position lists:", SM))
        for s in positions(sid, per):
            body.append(Paragraph("• " + s, POS))
    t = Table([[body]], colWidths=[3.3 * inch])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(LINE)), ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def main():
    d, ref = load()
    dmed, rmed = ref[ref.party == "D"].nom.median(), ref[ref.party == "R"].nom.median()
    story = [P("Does the Senate ruler matter? The same shows, with and without the anchor", T),
             P("Pairwise ideology scale, sandbox. Danielle Yang, 30 November 2026. Companion to the methods memo; code step4_ideology/anchoring_matters.py.", SUB),
             callout("<b>Within a period, no.</b> The ruler does not reorder shows (rank correlation 0.95 with and without it). "
                     "<b>Across periods, yes.</b> Without a reference each period is standardised over its own shows, so the average show cannot move by construction, "
                     "and a show that stood still while the field moved right is read as having moved left. With the fixed 2019-21 Senate ruler, the field moved right by "
                     f"{d.dn.mean():.2f} NOMINATE units, about {d.dn.mean() / (rmed - dmed):.0%} of the distance between the median Democratic and Republican senator, and the moves of individual shows change sign."),
             Spacer(1, 8),
             tiles([("0.95", "rank correlation of positions<br/>with vs without the ruler, within a period"),
                    (f"+{d.dn.mean():.2f}", "mean move of the 99 shows in NOMINATE units;<br/>without the ruler the mean is 0 by construction"),
                    (f"{(np.sign(d.dn) == np.sign(d.dz)).mean():.0%}", "shows whose direction of change<br/>agrees between the two scalings"),
                    (f"{int(((d.dn > 0.1) & (d.dz < -0.1)).sum())}", "shows that 'moved left' without the ruler<br/>and moved right with it")]),
             Spacer(1, 10),
             Table([[img("pairwise_anchoring_without.png", 3.3 * inch), img("pairwise_anchoring_with.png", 3.3 * inch)],
                    [P("<b>Without the ruler.</b> Positions in SD of that period's shows. Four liberal shows appear to move left; Graham Allen appears to move left.", CAP),
                     P("<b>With the fixed Senate ruler.</b> Same verdicts, NOMINATE units. Pod Save America, Scott Horton, ChinaTalk and Graham Allen are flat; Ruthless and Great America cross the most conservative senator.", CAP)]],
                   colWidths=[3.35 * inch, 3.35 * inch], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
             P("Same eight shows in both panels; blue liberal, red conservative. Sandbox, 99 shows scored in both periods, 2019-21 Senate floor-speech passages as the single reference.", SM),
             PageBreak(),
             P("Two shows where the ruler changes the conclusion", H),
             Table([[case_card(d, ref, "1192761536", "Pod Save America (liberal)",
                               "Unanchored and the rubric both say it moved left by two thirds of a scale unit. Against the Senate it did not move: it sits just left of the median "
                               "Democratic senator in both periods. The field moved right around it."),
                     case_card(d, ref, "1535384390", "Ruthless (conservative)",
                               "Unanchored and the rubric both say it was unchanged. Against the Senate it moved from the median Republican senator to beyond the most conservative one, "
                               "0.40 units, t 2.2. Its 2024-26 lists are the Trump-era Republican agenda stated as the show's own positions; in 2019-21 they were COVID-era and media positions.")]],
                   colWidths=[3.4 * inch, 3.4 * inch], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
             Spacer(1, 8),
             P("What the unanchored scale does to every show", H),
             Table([[img("pairwise_anchoring_scatter.png", 2.6 * inch),
                     [P("Each point is one show's change from 2019-21 to 2024-26, measured the two ways. The dotted line is equality; the solid line is equality plus the field's move. "
                        "The cloud sits on the solid line: the unanchored change is the anchored change minus 0.15, plus noise.", B),
                      P("So the unanchored scale charges the field's move to every show. Shows that stood still (Pod Save America, ChinaTalk, Scott Horton) read as moving left; shows that moved with the field "
                        "(Ruthless, Intercept Briefing, Majority 54) read as unchanged; only shows that moved more than the field read as moving right.", B),
                      P("The rubric is no better here. The mean 7-point label over the same passages changes by 0.00 between periods and its show-level changes correlate only "
                        f"{pd.Series(d.dm).corr(d.dn, method='spearman'):.2f} with the anchored ones. It has no external reference either, so it cannot separate a show's movement from drift in the judge's sense of the centre.", B)]]],
                   colWidths=[2.7 * inch, 4.0 * inch], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
             PageBreak(),
             P("The eight shows in numbers", H),
             grid([["show", "lean", "without ruler, P1 -> P2 (SD)", "with ruler, P1 -> P2 (NOMINATE)", "t", "rubric labels P1 -> P2"]] +
                  [[r.show, r.lean, f"{r.z1:+.2f} -> {r.z2:+.2f} ({r.dz:+.2f})", f"{r.n1:+.2f} -> {r.n2:+.2f} ({r.dn:+.2f})", f"{r.t:+.1f}", f"{r.m1:+.2f} -> {r.m2:+.2f}"] for _, r in d.loc[EXAMPLES].iterrows()],
                  [2.0 * inch, 0.45 * inch, 1.45 * inch, 1.55 * inch, 0.4 * inch, 1.0 * inch]),
             P(f"Reference points on the ruler: median Democratic senator {dmed:+.2f}, median Republican {rmed:+.2f}, most liberal {ref.nom.min():+.2f}, most conservative {ref.nom.max():+.2f}. "
               "t is the anchored change over its bootstrap SE in NOMINATE units.", SM),
             P("What the ruler buys", H),
             callout("Without an external reference a position scale can only say where a show sits relative to the other shows at that moment. With the fixed Senate ruler it can say "
                     "where a show sits relative to elected officials, and whether the show or the field moved. That is the whole of the method's contribution: units, a reference, and comparability over time. "
                     "It does not change within-period rankings and, as the horse race showed, it does not predict audiences better than the rubric."),
             KeepTogether([P("Caveats", H),
             P("• The whole-show measure attributes quoted and guest speech to the show; the host-only variant (speaker layer) gives the same field shift, +0.12, with the news-show artefact removed.", B),
             P("• All 99 shows are on the 2026 chart: this is a panel of survivors, and movement among survivors is not movement of the ecosystem.", B),
             P("• Floor speech orders senators within a party poorly (0.17-0.39), so the scale is strongly ordinal with a known reference, not interval within a party.", B)]),
             P("Forking a methods paper", H),
             P("The method stands on its own: pairwise comparison of extracted positions, Bradley-Terry with a fixed external ruler, and a validation package already in hand (senator recovery 0.80; "
               "robustness across prompts and a larger judge 0.86-0.93; agreement with a human coder at her own ceiling, 0.88; this with/without comparison as the motivating figure). "
               "The substantive paper keeps the direction score for the audience analyses, where it predicts listener partisanship better, and uses the anchored scale for the units and the over-time claims.", B)]
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch, topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                            title="Does the Senate ruler matter?", author="Danielle Yang")
    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    main()
