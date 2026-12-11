#!/usr/bin/env python3
"""Illustrated report on the full-corpus pairwise ideology scale (results/pairwise_full.md).

Figures -> figures/full_*.png; report -> results/pairwise_full_report.pdf.
    .venv/bin/python step4_ideology/full_report.py
"""
import json
import sys
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data/output/pairwise/full"
FIG = ROOT / "figures"
OUT = ROOT / "results/pairwise_full_report.pdf"
BLUE, RED, ORANGE, AQUA, INK, MUTE, GRID, PALE, LINE, GRAY = "#257de0", "#ec4647", "#f47230", "#00b894", "#191919", "#666666", "#e3e3e3", "#f3f3ef", "#d9d9d4", "#9c9c9c"
YEARS = list(range(2018, 2027))
COST = {"pass1": 4.80 + 3.84 + 6.31, "pass2": 6.53 + 6.00 + 9.47}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def asc(s):
    s = str(s).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("`", "'").replace("–", "-").replace("—", "-")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def load():
    p = pd.read_csv(ROOT / "results/pairwise/positions_full.csv", dtype={"show_id": str})
    p["year"] = p.period.astype(int)
    sen = p[p.show_id.str.startswith("SEN:") & (p.variant == "main")].copy()
    m = p[~p.show_id.str.startswith("SEN:") & (p.variant == "main")].copy()
    nb = p[~p.show_id.str.startswith("SEN:") & (p.variant == "no_bad_domains")].copy()
    p30 = pd.read_csv(FULL / "positions_full_30.csv", dtype={"show_id": str}); p30["year"] = p30.period.astype(int)
    m30 = p30[~p30.show_id.str.startswith("SEN:") & (p30.variant == "main")].copy()
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    nm = pd.read_csv(FULL / "passages.csv", dtype=str, usecols=["show_id", "show_name"]).drop_duplicates("show_id").set_index("show_id").show_name.map(asc)
    for d in (m, nb, m30):
        d["show"] = d.show_id.map(nm); d["lean"] = d.show_id.map(so.lean).fillna("U"); d["rank"] = d.show_id.map(so.mean_rank); d["side"] = d.show_id.map(so.side)
    anc = pd.read_csv(ROOT / "data/output/pairwise/anchors.csv", dtype=str).drop_duplicates("show_id").set_index("show_id")
    sen["nominate"] = pd.to_numeric(sen.show_id.map(anc.nominate_dim1), errors="coerce"); sen["party"] = sen.show_id.map(anc.party)
    comp = pd.DataFrame([json.loads(l) for l in open(FULL / "comparisons.jsonl")])
    return m, nb, m30, sen, comp, so


def wide(m, col="nominate_scale"):
    return m.pivot(index="show_id", columns="year", values=col)


LC = {"L": BLUE, "R": RED, "U": GRAY}
LN = {"L": "liberal shows", "R": "conservative shows", "U": "not classified"}


def fig_coverage(m):
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    c = m.groupby(["year", "lean"]).size().unstack(fill_value=0).reindex(columns=["L", "U", "R"], fill_value=0)
    bottom = np.zeros(len(c))
    for k in ["L", "U", "R"]:
        ax.bar(c.index, c[k], bottom=bottom, color=LC[k], width=0.72, label=LN[k], edgecolor="white", linewidth=1.5); bottom += c[k].values
    for x, t in zip(c.index, bottom): ax.text(x, t + 3, f"{int(t)}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_ylabel("shows scored in the year"); ax.set_xticks(YEARS); ax.set_ylim(0, bottom.max() * 1.14); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, fontsize=8); ax.set_title("Coverage grows with the chart: shows with a yearly position", loc="left", fontsize=10, color=INK)
    fig.savefig(FIG / "full_coverage.png"); plt.close(fig)


def fig_validity(T):
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for col, lab, colr in [("rel", "split-half reliability", BLUE), ("side", "agreement with direction score (side)", ORANGE), ("nominate", "senators recovered vs DW-NOMINATE", AQUA)]:
        ax.plot(T.year, T[col], color=colr, lw=2, marker="o", ms=5, label=lab)
        ax.text(T.year.iloc[-1] + 0.15, T[col].iloc[-1], f"{T[col].iloc[-1]:.2f}", va="center", fontsize=8, color=INK)
    ax.set_ylim(0.5, 1.0); ax.set_xticks(YEARS); ax.set_xlim(2017.6, 2026.8); ax.set_ylabel("correlation / reliability"); ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=8); ax.set_title("The scale validates in every year", loc="left", fontsize=10, color=INK)
    fig.savefig(FIG / "full_validity.png"); plt.close(fig)


def fig_ruler(sen, year=2026):
    s = sen[sen.year == year].dropna(subset=["nominate"])
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    for party, colr in [("D", BLUE), ("R", RED)]:
        q = s[s.party == party]; ax.scatter(q.nominate, q.nominate_scale, s=22, color=colr, alpha=0.85, edgecolor="white", linewidth=0.6, label=f"{'Democratic' if party == 'D' else 'Republican'} senators")
    lo, hi = -0.8, 1.1; ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xlabel("DW-NOMINATE (roll-call votes)"); ax.set_ylabel(f"pairwise position, {year} fit")
    ax.legend(loc="upper left", fontsize=7.5); rho = spearmanr(s.nominate, s.nominate_scale).statistic
    ax.set_title(f"91 senators, speech vs votes: rho {rho:.2f}", loc="left", fontsize=9.5, color=INK)
    fig.savefig(FIG / "full_ruler.png"); plt.close(fig)


def fig_distribution(m, sen):
    dmed = sen[(sen.party == "D")].drop_duplicates("show_id").nominate.median(); rmed = sen[(sen.party == "R")].drop_duplicates("show_id").nominate.median()
    fig, ax = plt.subplots(figsize=(6.6, 3.4)); rng = np.random.default_rng(1)
    for y in YEARS:
        q = m[m.year == y]
        parts = ax.violinplot(q.nominate_scale, positions=[y], widths=0.8, showextrema=False)
        for b in parts["bodies"]: b.set_facecolor(PALE); b.set_edgecolor(LINE); b.set_alpha(1)
        for k in ["L", "U", "R"]:
            qq = q[q.lean == k]; ax.scatter(y + rng.uniform(-0.28, 0.28, len(qq)), qq.nominate_scale, s=7, color=LC[k], alpha=0.7, linewidth=0)
        ax.plot([y - 0.3, y + 0.3], [q.nominate_scale.median()] * 2, color=INK, lw=1.6)
    ax.axhline(dmed, color=BLUE, lw=1, ls="--"); ax.axhline(rmed, color=RED, lw=1, ls="--")
    ax.text(2026.65, dmed, "median\nDem. senator", color=BLUE, fontsize=7.5, va="center"); ax.text(2026.65, rmed, "median\nRep. senator", color=RED, fontsize=7.5, va="center")
    ax.set_xticks(YEARS); ax.set_xlim(2017.4, 2028.2); ax.set_ylabel("position (DW-NOMINATE units)"); ax.grid(axis="x", visible=False)
    ax.set_title("Where the shows sit each year (dots: shows, bar: median show)", loc="left", fontsize=10, color=INK)
    fig.savefig(FIG / "full_distribution.png"); plt.close(fig)
    return dmed, rmed


def fig_drift(m):
    W = wide(m); lean = m.drop_duplicates("show_id").set_index("show_id").lean.reindex(W.index)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    ax = axes[0]
    allm = [W[y].mean() for y in YEARS]; bal = W.dropna(subset=list(range(2019, 2027)))
    ax.plot(YEARS, allm, color=ORANGE, lw=2, marker="o", ms=4, label="all scored shows (entry changes the mix)")
    balm = {y: bal[y].mean() for y in range(2019, 2027)}; fm = dict(zip(YEARS, allm))
    ax.plot(range(2019, 2027), [balm[y] for y in range(2019, 2027)], color=BLUE, lw=2, marker="o", ms=4, label=f"balanced panel, same {len(bal)} shows every year")
    ax.annotate(f"{fm[2026] - fm[2019]:+.2f} since 2019", (2026, fm[2026]), xytext=(4, 6), textcoords="offset points", color=ORANGE, fontsize=7, ha="left")
    ax.annotate(f"{balm[2026] - balm[2019]:+.2f} since 2019", (2026, balm[2026]), xytext=(4, -9), textcoords="offset points", color=BLUE, fontsize=7, ha="left")
    ax.axhline(0, color=GRAY, lw=0.8); ax.set_title("Field mean: half entry, half movement", loc="left", fontsize=9, color=INK); ax.legend(fontsize=7, loc="upper left")
    ax.set_xlim(2017.6, 2027.8)
    bal.attrs.update(field_change=fm[2026] - fm[2019], panel_change=balm[2026] - balm[2019], panel_change_2025=balm[2025] - balm[2019],
                     nL=int((lean.reindex(bal.index) == "L").sum()), nR=int((lean.reindex(bal.index) == "R").sum()))
    ax.set_ylabel("mean position (NOMINATE units)"); ax.set_xticks(YEARS[::2]); ax.grid(axis="x", visible=False)
    ax = axes[1]
    for k, colr in [("L", BLUE), ("R", RED)]:
        q = W[lean == k]; ax.plot(YEARS, [q[y].mean() for y in YEARS], color=colr, lw=2, marker="o", ms=4, label=LN[k])
    ax.axhline(0, color=GRAY, lw=0.8); ax.set_title("By side, all scored shows", loc="left", fontsize=9, color=INK); ax.legend(fontsize=7, loc="center left")
    ax.set_xticks(YEARS[::2]); ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "full_drift.png"); plt.close(fig)
    return bal


def fig_continuing(m):
    W = wide(m); lean = m.drop_duplicates("show_id").set_index("show_id").lean.reindex(W.index)
    pairs = [(2018, 2026), (2019, 2021), (2021, 2024), (2024, 2026), (2019, 2025)]
    rows = []
    for y1, y2 in pairs:
        for k in ["all", "L", "R"]:
            q = W if k == "all" else W[lean == k]; d = q[[y1, y2]].dropna(); ch = d[y2] - d[y1]
            rows.append({"win": f"{y1}-{y2}", "k": k, "mean": ch.mean(), "se": ch.std(ddof=1) / np.sqrt(len(ch)) if len(ch) > 1 else np.nan, "n": len(ch)})
    R = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.6, 2.8)); x = np.arange(len(pairs)); wdt = 0.26
    for i, (k, colr, lab) in enumerate([("all", GRAY, "all continuing shows"), ("L", BLUE, "liberal"), ("R", RED, "conservative")]):
        q = R[R.k == k]; ax.bar(x + (i - 1) * wdt, q["mean"], width=wdt - 0.03, color=colr, label=lab, edgecolor="white")
        ax.errorbar(x + (i - 1) * wdt, q["mean"], yerr=1.96 * q.se, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    labs = [f"{a} to {b}\nn {int(R[(R.win == f'{a}-{b}') & (R.k == 'all')].n.iloc[0])} / {int(R[(R.win == f'{a}-{b}') & (R.k == 'L')].n.iloc[0])} / {int(R[(R.win == f'{a}-{b}') & (R.k == 'R')].n.iloc[0])}" for a, b in pairs]
    ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.5); ax.grid(axis="x", visible=False)
    ax.set_ylabel("mean change (NOMINATE units)"); ax.set_ylim(-0.12, 0.5); ax.legend(fontsize=7.5, loc="upper left", ncol=3)
    ax.set_title("Change among shows present in both years (composition held fixed; bars 95% CI)", loc="left", fontsize=9.5, color=INK)
    fig.savefig(FIG / "full_continuing.png"); plt.close(fig)
    return R


def fig_stability(m, m30):
    W, W30 = wide(m), wide(m30); S = wide(m, "se_nominate")
    rows = []
    for y1, y2 in zip(YEARS[:-1], YEARS[1:]):
        d = W[[y1, y2]].dropna(); d0 = W30[[y1, y2]].dropna(); se2 = np.sqrt(S.loc[d.index, y1] ** 2 + S.loc[d.index, y2] ** 2)
        rows.append({"y": f"{str(y1)[2:]}-{str(y2)[2:]}", "r80": spearmanr(d[y1], d[y2]).statistic, "r30": spearmanr(d0[y1], d0[y2]).statistic, "c80": (d[y2] - d[y1]).abs().mean(), "c30": (d0[y2] - d0[y1]).abs().mean(),
                     "exp": (se2 * np.sqrt(2 / np.pi)).mean(), "n": len(d)})
    R = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0)); x = np.arange(len(R)); fig.subplots_adjust(wspace=0.32)
    ax = axes[0]
    ax.bar(x - 0.19, R.r30, width=0.36, color=GRAY, label="30 passages per show-year", edgecolor="white"); ax.bar(x + 0.19, R.r80, width=0.36, color=BLUE, label="80 passages per show-year", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(R.y, fontsize=7); ax.set_ylim(0, 1.08); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylabel("Spearman, same show, adjacent years"); ax.grid(axis="x", visible=False)
    ax.axhline(0.95, color=INK, lw=0.8, ls=":"); ax.text(-0.4, 0.965, "within-year reliability (ceiling)", fontsize=6.5, ha="left", color=INK)
    ax.set_title("Same show, adjacent years", loc="left", fontsize=9, color=INK); ax.set_xlabel("years")
    ax = axes[1]
    ax.bar(x - 0.19, R.c30, width=0.36, color=GRAY, edgecolor="white", label="30 passages"); ax.bar(x + 0.19, R.c80, width=0.36, color=BLUE, edgecolor="white", label="80 passages")
    ax.plot(x, R.exp, color=INK, lw=1.2, ls="--", marker="_", ms=10, label="expected from standard errors alone")
    ax.set_xticks(x); ax.set_xticklabels(R.y, fontsize=7); ax.set_ylabel("mean |change| (NOMINATE units)"); ax.grid(axis="x", visible=False); ax.set_ylim(0, 0.36)
    ax.set_title("Typical swing of one show", loc="left", fontsize=9, color=INK); ax.set_xlabel("years")
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.16))
    fig.savefig(FIG / "full_stability.png"); plt.close(fig)
    return R


def fig_scatter_years(m, y1=2025, y2=2026):
    W = wide(m); lean = m.drop_duplicates("show_id").set_index("show_id").lean.reindex(W.index); d = W[[y1, y2]].dropna()
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    for k in ["U", "L", "R"]:
        q = d[lean.reindex(d.index) == k]; ax.scatter(q[y1], q[y2], s=14, color=LC[k], alpha=0.75, edgecolor="white", linewidth=0.5, label=LN[k])
    lo, hi = -1.2, 1.4; ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"position in {y1}"); ax.set_ylabel(f"position in {y2}"); ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"{len(d)} shows, {y1} vs {y2}: rho {spearmanr(d[y1], d[y2]).statistic:.2f}", loc="left", fontsize=9.5, color=INK)
    fig.savefig(FIG / "full_scatter_years.png"); plt.close(fig)


def fig_trajectories(m, dmed, rmed):
    W = wide(m); S = wide(m, "se_nominate"); names = m.drop_duplicates("show_id").set_index("show_id").show; lean = m.drop_duplicates("show_id").set_index("show_id").lean
    want = ["Pod Save America", "The Ben Shapiro Show", "The Bulwark Podcast", "Ruthless Podcast", "Breaking Points with Krystal and Saagar", "The NPR Politics Podcast",
            "Bannon's War Room", "The Rachel Maddow Show", "Chapo Trap House", "The Megyn Kelly Show", "Verdict with Ted Cruz", "The Intercept Briefing", "The Dan Bongino Show", "Pivot"]
    picked = []
    for w in want:
        hit = names[names.str.lower() == w.lower()]
        for sid in hit.index:
            if sid in W.index and W.loc[sid].notna().sum() >= 5 and sid not in picked: picked.append(sid); break
        if len(picked) == 9: break
    if len(picked) < 9:
        extra = W.notna().sum(axis=1).sort_values(ascending=False)
        for sid in extra.index:
            if sid not in picked: picked.append(sid)
            if len(picked) == 9: break
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 5.6), sharex=True, sharey=True)
    for ax, sid in zip(axes.ravel(), picked):
        r = W.loc[sid].dropna(); s = S.loc[sid].reindex(r.index); colr = LC[lean.get(sid, "U")]
        ax.axhspan(dmed, rmed, color=PALE, zorder=0); ax.axhline(0, color=GRAY, lw=0.6)
        ax.fill_between(r.index, r - 1.96 * s, r + 1.96 * s, color=colr, alpha=0.18, linewidth=0); ax.plot(r.index, r, color=colr, lw=1.8, marker="o", ms=3.5)
        ax.set_title(names[sid][:30] + ("..." if len(names[sid]) > 30 else ""), fontsize=8, loc="left", color=INK); ax.set_xticks([2018, 2022, 2026]); ax.grid(axis="x", visible=False); ax.set_ylim(-1.3, 1.5)
    for ax in axes[:, 0]: ax.set_ylabel("NOMINATE units", fontsize=7.5)
    fig.suptitle("Nine shows over time (band: 95% CI; shaded: between the median Democratic and Republican senator)", fontsize=9, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(FIG / "full_trajectories.png"); plt.close(fig)
    return [names[s] for s in picked]


def fig_ranking(m, dmed, rmed, year=2026, n=40):
    q = m[(m.year == year)].dropna(subset=["rank"]).sort_values("rank").head(n).sort_values("nominate_scale")
    fig, ax = plt.subplots(figsize=(6.8, 7.4))
    y = np.arange(len(q))
    ax.axvspan(dmed, rmed, color=PALE, zorder=0); ax.axvline(0, color=GRAY, lw=0.8)
    for k in ["L", "R", "U"]:
        qq = q[q.lean == k]; yy = y[(q.lean == k).values]
        ax.errorbar(qq.nominate_scale, yy, xerr=1.96 * qq.se_nominate, fmt="o", color=LC[k], ms=5, ecolor=LC[k], elinewidth=1, capsize=0, label=LN[k])
    ax.set_yticks(y); ax.set_yticklabels([s[:38] for s in q.show], fontsize=7); ax.grid(axis="y", visible=False); ax.set_ylim(-1, len(q))
    ax.text(dmed, len(q) - 0.2, "median Dem.\nsenator", color=BLUE, fontsize=7, ha="center", va="top"); ax.text(rmed, len(q) - 0.2, "median Rep.\nsenator", color=RED, fontsize=7, ha="center", va="top")
    ax.set_xlabel(f"position in {year} (DW-NOMINATE units; bars 95% CI)"); ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title(f"The {n} most-charted shows, {year}", loc="left", fontsize=10, color=INK)
    fig.savefig(FIG / "full_ranking.png"); plt.close(fig)
    return q


def fig_construct(m, nb, dmed, rmed, year=2026):
    want = ["Rev Left Radio", "The Intercept Briefing", "Bad Faith", "Chapo Trap House", "The Majority Report with Sam Seder", "Pod Save America", "No Lie with Brian Tyler Cohen",
            "The Rachel Maddow Show", "The MeidasTouch Podcast", "The Jim Acosta Show", "The Lincoln Project", "The Bulwark Podcast"]
    q = m[(m.year == year) & m.show.isin(want)].drop_duplicates("show").set_index("show").reindex([w for w in want if w in set(m.show)])
    q = q.dropna(subset=["nominate_scale"]); q2 = nb[(nb.year == year)].drop_duplicates("show").set_index("show").nominate_scale.reindex(q.index)
    fig, ax = plt.subplots(figsize=(6.6, 3.4)); y = np.arange(len(q))[::-1]
    ax.axvspan(dmed, rmed, color=PALE, zorder=0); ax.axvline(0, color=GRAY, lw=0.8)
    ax.errorbar(q.nominate_scale, y, xerr=1.96 * q.se_nominate, fmt="o", color=BLUE, ms=5.5, ecolor=BLUE, elinewidth=1, label="all topics")
    ax.scatter(q2, y, marker="D", s=18, color=ORANGE, zorder=3, label="ill-defined topics dropped")
    ax.set_yticks(y); ax.set_yticklabels(q.index, fontsize=7.5); ax.grid(axis="y", visible=False); ax.legend(fontsize=7.5, loc="lower left")
    ax.set_xlabel(f"position in {year} (DW-NOMINATE units)"); ax.set_title("Liberal shows: policy-left vs anti-Trump institutional", loc="left", fontsize=10, color=INK)
    fig.savefig(FIG / "full_construct.png"); plt.close(fig)
    return q


# ---------------------------------------------------------------- Part 2: partisan strength
PS = ROOT / "data/output/partisan_strength"
MARKERS = ["strength", "inferable", "one_sided", "team", "derogation", "certainty"]
MLAB = {"strength": "strength (sum, 0-7)", "inferable": "A. inferable (predictability)", "one_sided": "B. one-sided (slant)", "team": "C. team (in/out-group)", "derogation": "D. derogation (animosity)", "certainty": "E. certainty"}
# weighted kappa against the gpt-5.5 benchmark, from results/partisan_strength.md
WK = {"gpt-5.4 (300 passages)": [0.82, 0.66, 0.68, 0.68, 0.77, 0.47], "gpt-5.4-mini": [0.78, 0.59, 0.52, 0.60, 0.74, 0.34], "gpt-5.4-nano": [0.69, 0.39, 0.52, 0.41, 0.66, 0.23], "embeddings + ridge": [0.50, 0.37, 0.31, 0.46, 0.47, 0.27]}
WK_COST = {"gpt-5.4 (300 passages)": "$2.78", "gpt-5.4-mini": "$0.29", "gpt-5.4-nano": "$0.06", "embeddings + ridge": "$0.00"}
# AUC vs Ballard et al. human label, from results/partisan_strength_external.md
AUC = {"gpt-5.5 (n 393)": [0.683, 0.561, 0.524, 0.536, 0.742, 0.530], "gpt-5.4-mini (n 1,184)": [0.693, 0.565, 0.616, 0.576, 0.751, 0.541]}


def load_ps():
    sm = pd.read_csv(PS / "sample.csv", dtype={"collection_id": str})
    fr = pd.DataFrame([json.loads(l) for l in open(PS / "labels_frontier.jsonl")]).drop_duplicates("chunk_id").set_index("chunk_id")
    mi = pd.DataFrame([json.loads(l) for l in open(PS / "labels_mini.jsonl")]).drop_duplicates("chunk_id").set_index("chunk_id")
    return sm, fr, mi


def fig_ps_benchmark(sm, fr):
    d = sm.set_index("chunk_id").join(fr[["strength"]], how="inner")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
    ax = axes[0]; c = d.strength.value_counts().reindex(range(8), fill_value=0)
    ax.bar(c.index, c.values, color=BLUE, width=0.72, edgecolor="white"); ax.set_xticks(range(8)); ax.set_xlabel("partisan strength (0-7), gpt-5.5 benchmark"); ax.set_ylabel("passages"); ax.grid(axis="x", visible=False)
    ax.set_title(f"1,000 passages: mean {d.strength.mean():.2f}, sd {d.strength.std():.2f}", loc="left", fontsize=9, color=INK)
    ax = axes[1]; g = d.groupby("abs7").strength.agg(["mean", "sem", "size"])
    ax.bar(g.index, g["mean"], color=ORANGE, width=0.62, edgecolor="white"); ax.errorbar(g.index, g["mean"], yerr=1.96 * g["sem"], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    for x, r in g.iterrows(): ax.text(x, 0.12, f"n {int(r['size'])}", ha="center", fontsize=6.5, color="white")
    ax.set_xticks(range(4)); ax.set_xticklabels(["0\nneutral", "1", "2", "3\nextreme"]); ax.set_xlabel("|7-point ideology label| of the existing rubric"); ax.set_ylabel("mean strength"); ax.grid(axis="x", visible=False)
    ax.set_title(f"Related to extremity but not the same (rho {spearmanr(d.abs7, d.strength).statistic:.2f})", loc="left", fontsize=9, color=INK)
    fig.subplots_adjust(wspace=0.3); fig.savefig(FIG / "full_ps_benchmark.png"); plt.close(fig)
    return d


def fig_ps_scalers():
    fig, ax = plt.subplots(figsize=(6.6, 2.9)); y = np.arange(len(MARKERS))[::-1]
    cols = [BLUE, ORANGE, AQUA, "#f2a600"]
    for i, (k, v) in enumerate(WK.items()):
        ax.scatter(v, y, s=38, color=cols[i], zorder=3, edgecolor="white", linewidth=0.6, label=f"{k}, {WK_COST[k]} per 1k")
    for yy, mk in zip(y, MARKERS): ax.plot([min(WK[k][MARKERS.index(mk)] for k in WK), max(WK[k][MARKERS.index(mk)] for k in WK)], [yy, yy], color=LINE, lw=1.2, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels([MLAB[m] for m in MARKERS], fontsize=8); ax.set_xlim(0.15, 0.9); ax.set_xlabel("quadratic weighted kappa against the gpt-5.5 benchmark"); ax.grid(axis="y", visible=False)
    ax.set_title("Cheaper models against the benchmark (cost per 1,000 passages)", loc="left", fontsize=9.5, color=INK)
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.22))
    fig.savefig(FIG / "full_ps_scalers.png"); plt.close(fig)


def fig_ps_show(sm, mi, so):
    d = sm.set_index("chunk_id").join(mi[["strength"]], how="inner")
    g = d.groupby("collection_id").agg(strength=("strength", "mean"), n=("strength", "size"), show=("show_name", "first"), lean=("lean", "first")); g = g[g.n >= 4]
    g["inten"] = g.index.map(so.inten); g["outrage"] = g.index.map(so.outrage_z); g["lean"] = g.lean.where(g.lean.isin(["L", "R"]), "U")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    for ax, col, lab in [(axes[0], "inten", "one-sidedness (existing rubric, z)"), (axes[1], "outrage", "outrage (Sobieraj & Berry, z)")]:
        q = g.dropna(subset=[col])
        for k in ["U", "L", "R"]:
            qq = q[q.lean == k]; ax.scatter(qq[col], qq.strength, s=16, color=LC[k], alpha=0.8, edgecolor="white", linewidth=0.5, label=LN[k])
        ax.set_xlabel(lab); ax.set_title(f"{len(q)} shows: rho {spearmanr(q[col], q.strength).statistic:.2f}", loc="left", fontsize=9, color=INK); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean partisan strength (gpt-5.4-mini)"); axes[0].legend(fontsize=7, loc="upper left")
    fig.savefig(FIG / "full_ps_show.png"); plt.close(fig)
    return g


def fig_ps_ballard():
    fig, ax = plt.subplots(figsize=(6.6, 2.8)); x = np.arange(len(MARKERS)); w = 0.36
    for i, (k, v) in enumerate(AUC.items()):
        ax.bar(x + (i - 0.5) * w, v, width=w - 0.04, color=[BLUE, ORANGE][i], edgecolor="white", label=k)
        for xx, vv in zip(x + (i - 0.5) * w, v): ax.text(xx, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.axhline(0.5, color=INK, lw=0.8, ls=":"); ax.text(len(MARKERS) - 0.5, 0.505, "chance", fontsize=6.5, ha="right", va="bottom", color=INK)
    ax.set_xticks(x); ax.set_xticklabels([MLAB[m].replace(" (", "\n(") for m in MARKERS], fontsize=7); ax.set_ylim(0.4, 0.85); ax.set_ylabel("AUC vs human label"); ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, loc="upper left"); ax.set_title("Which markers reproduce Ballard et al.'s hand-coded 'polarizing' label", loc="left", fontsize=9.5, color=INK)
    fig.savefig(FIG / "full_ps_ballard.png"); plt.close(fig)


# ---------------------------------------------------------------- PDF
ss = getSampleStyleSheet()
T = ParagraphStyle("t", parent=ss["Title"], fontSize=17, leading=21, alignment=0, spaceAfter=2)
SUB = ParagraphStyle("sub", parent=ss["Normal"], fontSize=9.5, textColor=colors.HexColor(MUTE), spaceAfter=10)
H = ParagraphStyle("h", parent=ss["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
B = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.8, leading=13.5, spaceAfter=6)
SM = ParagraphStyle("sm", parent=B, fontSize=8.3, leading=10.5, textColor=colors.HexColor(MUTE))
CAP = ParagraphStyle("cap", parent=SM, alignment=0)
BIG = ParagraphStyle("big", parent=B, fontSize=19, leading=22, fontName="Helvetica-Bold", alignment=1, spaceAfter=0)
TILE = ParagraphStyle("tile", parent=SM, alignment=1, fontSize=8.3)
CALL = ParagraphStyle("call", parent=B, fontSize=10.5, leading=14.5, spaceAfter=0)
TC = ParagraphStyle("tc", parent=B, fontSize=8.5, leading=10.5, spaceAfter=0)
TH = ParagraphStyle("th", parent=TC, fontName="Helvetica-Bold")


def P(t, s=B): return Paragraph(asc(t), s)


def callout(text, color=PALE, bar=BLUE):
    t = Table([[Paragraph(asc(text), CALL)]], colWidths=[6.7 * inch])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                           ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9), ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(bar))]))
    return t


def tiles(items):
    cells = [[Paragraph(asc(v), BIG) for v, _ in items], [Paragraph(asc(l), TILE) for _, l in items]]
    t = Table(cells, colWidths=[6.7 * inch / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PALE)), ("TOPPADDING", (0, 0), (-1, 0), 10), ("BOTTOMPADDING", (0, 1), (-1, 1), 10), ("LINEAFTER", (0, 0), (-2, -1), 0.6, colors.white)]))
    return t


def steps(items):
    cells = [[Paragraph(asc(f"<b>{h}</b><br/>{t}"), TC) for h, t in items[:2]], [Paragraph(asc(f"<b>{h}</b><br/>{t}"), TC) for h, t in items[2:]]]
    t = Table(cells, colWidths=[3.35 * inch, 3.35 * inch])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PALE)), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("LINEAFTER", (0, 0), (0, -1), 0.8, colors.white), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.white)]))
    return t


def grid(rows, widths):
    data = [[Paragraph(asc(c), TH if i == 0 else TC) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(LINE)), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PALE))]))
    return t


def img(name, w):
    from reportlab.lib.utils import ImageReader
    p = FIG / name; iw, ih = ImageReader(str(p)).getSize()
    return Image(str(p), width=w, height=w * ih / iw)


def validity_table(m, sen, comp):
    so_side = m.drop_duplicates("show_id").set_index("show_id")
    rows = []
    for y in YEARS:
        q = m[m.year == y]; s = sen[sen.year == y].dropna(subset=["nominate"]); d = q.dropna(subset=["lean"]); d = d[d.lean != "U"]
        n_c = int(((comp.period == str(y)) | (comp.period == f"R{y}")).sum())
        rows.append({"year": y, "shows": len(q), "comparisons": n_c, "rel": 1 - q.se.median() ** 2 / q.theta.var(), "side": spearmanr(q.z, q.show_id.map(so_side.lean).map({"L": 0, "R": 1})).statistic if False else np.nan,
                     "nominate": spearmanr(s.theta, s.nominate).statistic, "med": q.nominate_scale.median(),
                     "meanL": q[q.lean == "L"].nominate_scale.mean(), "meanR": q[q.lean == "R"].nominate_scale.mean()})
    T = pd.DataFrame(rows)
    # side agreement from the fitted report values (the fit used the direction score's side variable); recompute from lean codes
    for i, y in enumerate(YEARS):
        q = m[m.year == y].dropna(subset=["side"]); T.loc[i, "side"] = spearmanr(q.z, q.side).statistic
    return T


def main():
    m, nb, m30, sen, comp, so = load()
    V = validity_table(m, sen, comp)
    fig_coverage(m); fig_validity(V); fig_ruler(sen); dmed, rmed = fig_distribution(m, sen); bal = fig_drift(m); CH = fig_continuing(m)
    ST = fig_stability(m, m30); fig_scatter_years(m); traj = fig_trajectories(m, dmed, rmed); top = fig_ranking(m, dmed, rmed); con = fig_construct(m, nb, dmed, rmed)
    W = wide(m); n_sy = len(m); n_shows = m.show_id.nunique(); n_comp = int((comp.period != "R").sum()); n_pass = len(pd.read_csv(FULL / "passages.csv", dtype=str, usecols=["chunk_id"]))
    d1926 = W[[2019, 2026]].dropna()
    gap = rmed - dmed
    ch_all = CH[(CH.win == "2019-2025") & (CH.k == "all")].iloc[0]; ch_L = CH[(CH.win == "2019-2025") & (CH.k == "L")].iloc[0]; ch_R = CH[(CH.win == "2019-2025") & (CH.k == "R")].iloc[0]
    field = [W[y].mean() for y in YEARS]
    meidas = con.nominate_scale.get("The MeidasTouch Podcast", np.nan); revleft = con.nominate_scale.get("Rev Left Radio", np.nan)

    sm, fr, mi = load_ps(); bench = fig_ps_benchmark(sm, fr); fig_ps_scalers(); gshow = fig_ps_show(sm, mi, so); fig_ps_ballard()
    story = [P("Where every political podcast stands, and how one-sided it is", T),
             P("Part 1: pairwise ideology scale on the full corpus, 2018-2026 (results/pairwise_full.md). Part 2: ideological one-sidedness, a literature-grounded partisan-strength codebook benchmarked and externally checked (results/partisan_strength.md, results/partisan_strength_external.md). Danielle Yang, 3 December 2026.", SUB),
             P("Part 1. Position: where each show stands", H),
             callout(f"<b>What this is.</b> Every show in the corpus now has a yearly ideological position on the same scale as the United States Senate. "
                     f"A language model read {n_pass:,} political passages, wrote down the positions each one voices, and judged which of two passages on the same topic sits further right. "
                     f"Those judgments are combined with floor speeches by 91 senators whose roll-call scores are known, so a show's position is expressed in DW-NOMINATE units: "
                     f"the median Democratic senator sits at {dmed:+.2f}, the median Republican at {rmed:+.2f}, {gap:.2f} units apart. "
                     "The scale recovers the senators' own scores, agrees with the existing direction score, and now gives stable positions for single shows across years."),
             Spacer(1, 8),
             tiles([(f"{n_shows}", "shows scored"), (f"{n_sy:,}", "show-years, 2018-2026"), (f"{n_comp:,}", "pairwise judgments"), (f"${COST['pass1'] + COST['pass2']:.0f}", "total API cost, both passes")]),
             Spacer(1, 10),
             P("How it works, in four steps", H),
             steps([("1. Sample", "For each show and year, up to 80 passages the ideology classifier marked as political (median 54 usable after extraction). Shows need at least 12 political passages and at least 3 episodes in a year; 1,053 show-years qualify (20 single- or two-episode years, mostly a feed's first or last year, are set aside: one interview is not a year of a show)."),
                    ("2. Extract and code", "The model rewrites each passage as a short list of 'issue: stance' lines, then assigns a Comparative Agendas Project topic (health, economy, immigration, and so on)."),
                    ("3. Compare", "Each show-year's passages are matched against 50 passages from other shows and 30 Senate floor-speech passages on the <i>same topic</i>, in both orders. The judge answers only 'A further right', 'B further right', or 'tie'."),
                    ("4. Scale", "A Bradley-Terry model turns the win-loss record into one position per show-year with a bootstrap standard error. The senators' fitted positions are regressed on their DW-NOMINATE scores, and that line maps every show onto NOMINATE units; the same 91 senators anchor every year.")]),
             Spacer(1, 6), KeepTogether([img("full_coverage.png", 4.9 * inch),
             P("Figure 1. Shows scored per year, by the direction score's side classification. Coverage follows the chart history: the corpus is built from shows that charted, so earlier years hold only shows that were already successful. 21 shows added after the audience sample have no side classification (grey).", CAP)]),
             P("Does it work? Three checks, every year", H),
             P("A good scale should be reliable (two halves of the data agree), should recover known positions (the senators), and should agree with the independent measure we already have (the direction score's liberal/conservative side). All three hold in all nine years, and the second pass with 80 passages improved each one."),
             KeepTogether([img("full_validity.png", 6.2 * inch),
             P("Figure 2. Per-year validity. Reliability is one minus the ratio of median squared standard error to the variance of positions. Side agreement is the rank correlation between position and the direction score's side. Senator recovery is the rank correlation between the senators' fitted speech positions and their DW-NOMINATE roll-call scores, inside that year's fit.", CAP)]),
             Table([[img("full_ruler.png", 3.2 * inch),
                     [P("<b>The ruler.</b> The 91 senators are the only thing tying different years to one scale, so their behaviour matters most. Fitted from speech alone, they line up with their roll-call scores at rho 0.80 in 2026 and 0.79 to 0.84 across years, and the same senators keep their order from one year's fit to the next at 0.94 to 0.96."),
                      P("Within party the correlations are lower (about .5 among Democrats, .2 to .4 among Republicans), as the sandbox found. Speech separates the parties cleanly but orders members within a caucus only roughly. For podcasts that is the relevant precision: the question is where a show sits relative to the two caucuses, not which of two moderate Republicans it most resembles."),
                      P(f"Dropping the four topics the sandbox found ill-defined on the axis (elections, scandals, other government operations, health) changes the per-year numbers by a few hundredths and nothing else; see the sensitivity table in results/pairwise_full.md.", SM)]]],
                   colWidths=[3.3 * inch, 3.4 * inch], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
             P("Figure 3. Senators in the 2026 fit: speech position against roll-call score. The dashed line is equality. Per-year numbers are in Table A1 at the end.", CAP),
             KeepTogether([P("What the field looks like", H), img("full_distribution.png", 6.2 * inch),
             P(f"Figure 4. Every show-year position, by year. Liberal shows cluster between the Senate midpoint and the median Democratic senator; conservative shows spread further, with a tail beyond the median Republican senator every year. The median show (black bar) moves from about {field[1]:+.2f} to {field[-1]:+.2f}.", CAP)]),
             KeepTogether([img("full_ranking.png", 6.4 * inch),
             P("Figure 5. The 40 most-charted shows in 2026, with 95% confidence intervals. Shaded band: between the median Democratic and median Republican senator. Most mainstream news shows sit inside the band; opinion shows on both sides sit outside it, conservatives further out.", CAP)]),
             P("How the field changed, and why survivorship matters here", H),
             P(f"The mean position of all scored shows drifts right, from {field[0]:+.2f} in 2018 to {field[-1]:+.2f} in 2026. That number mixes two things: shows changing what they say, and new shows entering the chart. The corpus lets us separate them."),
             KeepTogether([img("full_drift.png", 6.6 * inch),
             P(f"Figure 6. Left: the mean over all scored shows (orange) against the mean of the {len(bal)} shows scored in every year 2019-2026 (blue). The field rises {bal.attrs['field_change']:+.2f} from 2019 to 2026; the same {len(bal)} shows rise {bal.attrs['panel_change']:+.2f} ({bal.attrs['panel_change_2025']:+.2f} to their 2025 peak). About half of the field's rise is movement within continuing shows, the rest is entry. Right: liberal and conservative means over all scored shows.", CAP)]),
             KeepTogether([img("full_continuing.png", 6.4 * inch),
             P("Figure 7. Change between two years among shows present in both, so composition is held fixed. Conservative shows that stayed on the chart moved right in every window; liberal shows drifted slightly left to 2021, then right in 2021-2024. The grey bar is the count-weighted mean of the two sides; weighting by precision instead gives the same value to two decimals.", CAP)]),
             callout(f"<b>Reading.</b> Among shows present in both 2019 and 2025, the average move was {ch_all['mean']:+.2f} units (n {ch_all.n}): liberal shows {ch_L['mean']:+.2f} (n {ch_L.n}), conservative shows {ch_R['mean']:+.2f} (n {ch_R.n}), "
                     f"about {ch_R['mean'] / gap:.0%} of the distance between the two caucus medians. The all-shows figure is the count-weighted mean of the two sides, (({ch_L.n} x {ch_L['mean']:+.2f}) + ({ch_R.n} x {ch_R['mean']:+.2f})) / {ch_all.n}, which is why it sits nearer the liberal value. "
                     f"The balanced panel's mean rises {bal.attrs['panel_change']:+.2f} over 2019-2026 against the field's {bal.attrs['field_change']:+.2f}. So the field's rightward drift is about half <b>movement</b>, concentrated among conservative incumbents, and about half <b>entry</b>, new conservative shows arriving. "
                     "An earlier version of this report called the panel flat; it is not. The sample is shows that charted, so this describes what a listener could find on the charts, not all podcasts that exist. That is the right population for a question about the media environment, and the entry-versus-movement split is only possible because every show is on one fixed scale.", bar=ORANGE),
             P("Can we trust a single show's position? The fix", H),
             P("The first pass used 30 passages per show-year. Cross-sections were right (each year's ranking agrees .87 to .94 with the second pass), but a show's position jumped around from year to year: adjacent-year rank correlation .55 to .77 and a typical swing of a quarter of a unit, "
               "too much to say anything about one show over time. The bootstrap standard errors did not show this because they resample judgments, not passages: which 30 passages happened to be drawn mattered. The second pass raised the draw to 80 passages and 80 matchups per show-year, reusing everything from the first."),
             KeepTogether([img("full_stability.png", 6.6 * inch),
             P(f"Figure 8. Left: how well a show's position in one year predicts the next, before and after. The dotted line is the within-year reliability, the ceiling. Right: the typical swing, against what the standard errors alone would produce if nothing moved. The remaining gap ({ST.c80.mean():.2f} vs {ST.exp.mean():.2f}) is change in what shows actually say.", CAP)]),
             Table([[img("full_scatter_years.png", 3.2 * inch),
                     [P(f"<b>After the fix.</b> Adjacent-year rank correlations are {ST.r80.min():.2f} to {ST.r80.max():.2f}, close to the .95 reliability ceiling. Over seven years, 2019 to 2026, the {len(d1926)} shows present in both correlate {spearmanr(d1926[2019], d1926[2026]).statistic:.2f}."),
                      P("Shows do still move. About a quarter of adjacent-year changes exceed two standard errors, and the typical swing is above what sampling alone predicts. That residual is the signal a time-series analysis would use: shows changing their mix of issues and stances as the news changes."),
                      P("For show-level change over time, the yearly positions are now usable with ordinary caution about single-year blips. For a cross-sectional analysis, averaging a show's yearly positions is more precise still.", SM)]]],
                   colWidths=[3.3 * inch, 3.4 * inch], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
             P("Figure 9. Each show's 2025 position against its 2026 position. Dashed line: no change.", CAP),
             KeepTogether([img("full_trajectories.png", 5.6 * inch),
             P("Figure 10. Nine shows over time with 95% confidence bands. The shaded band marks the space between the median Democratic and Republican senator.", CAP)]),
             KeepTogether([P("What the scale measures, and what it does not", H),
             P("The construct is <i>positions voiced on the show</i>, placed on the policy axis the Senate defines. That choice has a visible consequence among liberal shows, shown in Figure 11."),
             img("full_construct.png", 5.4 * inch),
             P("Figure 11. Twelve liberal-side shows in 2026. Circles: the main fit. Diamonds: the fit with the ill-defined topics dropped, which barely moves them, so this is not a topic artifact. Shaded band: between the median Democratic and Republican senator.", CAP)]),
             P(f"Shows that argue left policy, such as Rev Left Radio ({revleft:+.2f}), the Intercept and Bad Faith, anchor the left end, past the median Democratic senator. Shows whose content is opposition to the Trump administration's conduct, "
               f"such as MeidasTouch ({meidas:+.2f}), the Jim Acosta Show, the Lincoln Project and the Bulwark, sit near the Senate midpoint. On a policy axis built from Senate speech, criticising a president's conduct is not 'left'; two of those four shows are run by former Republicans, and the scale is reading that correctly."),
             callout("<b>Implication.</b> This scale measures <b>policy ideology</b>, not partisanship or anti-Trump intensity. That is why the Much rubric, which scores partisan framing, predicts listener party identification better (horse race, 30 November), and why the two measures belong together: "
                     "the pairwise scale says where a show stands on the issues, the direction score and the partisan-strength codebook say how hard it takes a side. Audience analyses should keep the direction score; questions about positions, distances and drift use this scale.", bar=RED),
             P("Open items", H),
             P("<b>Host-only positions.</b> The present construct is whole-show speech. Once the re-transcription with speaker labels finishes (about 4 December), a host-only column can be added from the speaker layer; the sandbox put host-only speech about 0.12 units to the right of whole-show speech on conservative shows."),
             P("<b>Second ruler and second judge.</b> For a methods paper the fixed 2019-21 Senate ruler should be checked against a second reference (House speech, or a later Congress) and a second model vendor. The sandbox checks so far: gpt-5.4 agrees .93, a human coder agrees at the coder's own retest ceiling (.88)."),
             P("<b>Survivorship.</b> The balanced panel and the continuing-show comparisons above are the honest designs for change over time. The 2018-2019 rows rest on 40 to 55 shows that were already large; conclusions about those years are about the established field."),
             PageBreak(),
             P("Part 2. One-sidedness: how hard a show takes a side", H),
             callout("<b>What this is.</b> Position says where a show stands; it does not say how it talks. Two shows at the same point on the scale can differ in whether they present the other side at all, whether they talk about politics as us against them, and whether they treat opponents as wrong or as bad. "
                     "That second dimension is what the ideology literature calls partisan strength or one-sidedness. We wrote a five-marker codebook from published measures, had a frontier model label 1,000 passages as a benchmark, found a model fifty times cheaper that reproduces it, and checked the codebook against an independent hand-coded dataset.", bar=ORANGE),
             Spacer(1, 6),
             tiles([("1,000", "benchmark passages, gpt-5.5"), (".83", "benchmark reliability<br/>(second frontier model)"), (".78", "gpt-5.4-mini vs benchmark<br/>at 1/50th the cost"), (".44", "kappa with Ballard's coders<br/>(coders with each other: .32)")]),
             Spacer(1, 8),
             P("The codebook, and where each marker comes from", H),
             P("Strength is defined as talking as a committed member of one side, regardless of which side and regardless of how extreme the positions are. The judge rates five markers from the passage alone, with no information about the show. Strength is the sum of B to E (0-7); A is reported separately because the literature treats it as a different notion."),
             grid([["marker", "what the judge scores", "scale", "source in the literature"],
                   ["A. inferable", "how confidently an observer could tell the speaker's side from this passage alone", "0-2", "partisanship as predictability: Gentzkow, Shapiro & Taddy 2019; Peterson & Spirling 2018"],
                   ["B. one-sided", "whether only one side's positions and frames are presented as valid; the other side absent, caricatured, or engaged", "0-2", "media slant: Groseclose & Milyo 2005; Gentzkow & Shapiro 2010; Levendusky 2013; integrative complexity: Suedfeld, Tetlock & Streufert 1992"],
                   ["C. team", "in-group against out-group framing: 'we' and 'they', winning and losing for the side, loyalty cues", "0-2", "polarizing rhetoric: Ballard et al. 2023; expressive partisanship: Huddy, Mason & Aaroe 2015; Mason 2018"],
                   ["D. derogation", "the other side characterised as bad rather than wrong: dishonest, corrupt, dangerous, an enemy", "0-2", "affective polarization: Iyengar, Sood & Lelkes 2012; Iyengar et al. 2019; negative partisanship: Abramowitz & Webster 2016; Pew 2017 'indignation'"],
                   ["E. certainty", "no hedging, uncertainty or trade-offs; judgements stated as absolutes", "0-1", "integrative complexity: Suedfeld, Tetlock & Streufert 1992"]],
                  [0.85 * inch, 2.45 * inch, 0.45 * inch, 2.95 * inch]),
             P("Table 2. The five markers. The full prompt given to every model is Appendix A of results/partisan_strength.md. The benchmark-then-scale workflow follows Tornberg 2024, Ziems et al. 2024 and Gilardi, Alizadeh & Kubli 2023; the judge rates the passage alone because party cues bias LLM annotators (Kronert et al. 2025).", CAP),
             KeepTogether([P("The benchmark", H),
             P(f"A stratified sample of 1,000 sandbox passages (by side, period and the existing rubric's extremity; 176 shows) was labelled by gpt-5.5. Strength uses the whole range, and it is related to the existing rubric's extremity without being the same thing: passages the rubric calls neutral average {bench[bench.abs7 == 0].strength.mean():.1f}, extreme ones {bench[bench.abs7 == 3].strength.mean():.1f}, but there are strongly partisan passages at every level of extremity. A second frontier model (gpt-5.4) agrees with the benchmark at Spearman .83 and weighted kappa .82 on 300 passages, which sets the ceiling for the cheaper models."),
             img("full_ps_benchmark.png", 6.6 * inch),
             P("Figure 12. Left: the benchmark strength distribution. Right: mean strength by the existing 7-point rubric's distance from neutral, with 95% intervals.", CAP)]),
             KeepTogether([P("Which cheaper model to use at scale", H),
             img("full_ps_scalers.png", 6.4 * inch),
             P("Figure 13. Agreement of each cheaper scaler with the benchmark, by marker (quadratic weighted kappa, Cohen 1968). gpt-5.4-mini reaches .78 on strength at $0.29 per thousand passages against the benchmark's $16.84; derogation is the most reproducible marker, certainty the least. Embeddings with a ridge model are not adequate. Scoring the whole corpus with mini costs about $45.", CAP)]),
             KeepTogether([P("Does it agree with what the project already measures?", H),
             P("Averaged over the shows in the benchmark sample, strength lines up with the existing one-sidedness score from the direction rubric and with the Sobieraj & Berry outrage score, two measures built in entirely different ways. It is only weakly related to a show's absolute position on the pairwise scale (rho .25), which is the point: how hard a show takes a side is not the same as how far from the centre it stands."),
             img("full_ps_show.png", 6.6 * inch),
             P(f"Figure 14. Show-level mean strength (gpt-5.4-mini labels, shows with at least 4 sampled passages) against the existing one-sidedness score and the outrage score.", CAP)]),
             KeepTogether([P("External check: a published hand-coded dataset", H),
             P("Ballard, DeTamble, Dorsey, Heseltine & Johnson (2023, Legislative Studies Quarterly) hand-coded congressional tweets for polarizing rhetoric, which they define as language aligning the speaker with an in-group against an out-group. We ran our codebook unchanged, except for the genre line, on a balanced sample of 1,184 of their tweets and asked which markers reproduce their human label."),
             img("full_ps_ballard.png", 5.4 * inch),
             P("Figure 15. Area under the ROC curve of each marker against the human label, two models. Dotted line: chance.", CAP)]),
             P("Only derogation reproduces their label (AUC .74-.75; in a joint model it carries essentially all the weight). Turned into a yes/no rule, 'derogation of 1 or more' agrees with their coders at Cohen's kappa .44, better than their two coders agreed with each other (.32). "
               "Their replication files store the label under the name 'uncivil', and the result says the same thing: what their coders marked is out-party animosity, the affective component, not slant or team identity. So the affective marker is a faithful implementation of a published, human-coded construct, applied at least as consistently as the original coders applied it. The other markers are neither confirmed nor refuted by this test, because their label does not measure them; a slant-coded corpus would be the matching external check for one-sidedness."),
             P("How the two parts fit together", H),
             callout("Part 1 gives each show a position with a known reference: where it stands. Part 2 gives each passage, and so each show, a strength with a literature-defined meaning: how hard it takes a side, independent of which side. "
                     "The horse race showed the position scale loses to the direction rubric at predicting listener party, and Figure 11 showed why: anti-Trump institutional shows sit at the policy centre. Strength is the dimension that distinguishes them from NPR. "
                     "The natural next step is to score the full corpus with gpt-5.4-mini (about $45) and test whether strength, position, or their interaction predicts audience outcomes (education, trust, election distrust) in the listener data, where one-sidedness has so far been the strongest show-level predictor.", bar=BLUE),
             P("Open items for Part 2", H),
             P("<b>Full-corpus scoring</b> with gpt-5.4-mini, then show-year strength alongside the show-year positions. <b>A human check</b> on a few hundred benchmark passages, as was done for the pairwise judgments. <b>A slant-coded external corpus</b> for the one-sided marker. <b>Topic conditioning</b>: strength on health versus elections may differ in ways the pooled score hides."),
             KeepTogether([P("Appendix. Main fit by year (Part 1)", H),
             grid([["year", "shows", "judgments", "reliability", "vs side", "senators", "median show", "mean liberal", "mean conservative"]] +
                  [[f"{r.year}", f"{r.shows}", f"{r.comparisons:,}", f"{r.rel:.2f}", f"{r.side:.2f}", f"{r.nominate:.2f}", f"{r.med:+.2f}", f"{r.meanL:+.2f}", f"{r.meanR:+.2f}"] for r in V.itertuples()],
                  [0.5 * inch, 0.55 * inch, 0.8 * inch, 0.75 * inch, 0.6 * inch, 0.7 * inch, 0.85 * inch, 0.85 * inch, 1.1 * inch]),
             P("Table A1. Main fit by year. Positions in DW-NOMINATE units; 'vs side' and 'senators' are rank correlations; judgments include the show-ruler matchups. The sensitivity fit without the ill-defined topics is in results/pairwise_full.md.", CAP)]),
             P("Files and costs", H),
             grid([["item", "where", "cost / size"],
                   ["positions, every show-year, both variants, senators", "results/pairwise/positions_full.csv", f"{len(m):,} show-years x 2 variants"],
                   ["first pass (30 passages), kept for comparison", "data/output/pairwise/full/positions_full_30.csv", f"${COST['pass1']:.2f}"],
                   ["second pass (80 passages): extraction, topic coding, judgments", "data/output/pairwise/full/{breakdowns,domains,comparisons}.jsonl", f"${COST['pass2']:.2f}, 1.5 h at 32 workers"],
                   ["numbers behind every figure", "results/pairwise_full.md", ""],
                   ["driver and report", "step4_ideology/pairwise_full.py, run_pairwise_full.sh, full_report.py", ""],
                   ["partisan strength: sample, benchmark and scaler labels", "data/output/partisan_strength/{sample.csv, labels_*.jsonl}", "benchmark $16.84; scalers under $3"],
                   ["partisan strength: codebook, results, references", "results/partisan_strength.md; step4_ideology/partisan_strength.py", ""],
                   ["external check on Ballard et al. (2023) tweets", "results/partisan_strength_external.md; replication data under data/external (not in git)", "about $9"]],
                  [2.6 * inch, 2.7 * inch, 1.4 * inch]),
             ]
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch, topMargin=0.8 * inch, bottomMargin=0.8 * inch, title="Pairwise ideology scale: full corpus", author="Danielle Yang")
    doc.build(story)
    print("wrote", OUT, "| trajectories:", traj)


if __name__ == "__main__":
    main()
