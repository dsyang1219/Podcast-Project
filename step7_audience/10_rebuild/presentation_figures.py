"""Presentation figures for the full-corpus address results.

Each figure carries its takeaway as the title, uses plain units (percent,
show counts) rather than regression coefficients, and is sized for a 16:9
slide. Numbers come from the rebuild outputs (see results/rebuild_full_corpus.md).

Run: .venv/bin/python step7_audience/10_rebuild/presentation_figures.py
Writes figures/presentation/fig*.png and .svg
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "presentation"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, AXIS = "#15181d", "#5b6472", "#e6e8ec", "#c3c7ce"
RED, BLUE = "#ec4647", "#257de0"          # lean (diverging pair)
ALL, HOST, LIST = "#257de0", "#f47230", "#00b894"   # measures (slots 1-3)
NEUTRAL = "#9aa1ab"
ACCENT = "#1f4f7a"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 20,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "svg.fonttype": "none",
})

NOTES = {}

def new(title, subtitle, h=9):
    fig = plt.figure(figsize=(16, h))
    fig.text(0.04, 0.95, title, fontsize=30, fontweight="bold", color=INK, va="top", ha="left", wrap=True)
    fig.text(0.04, 0.865, subtitle, fontsize=19, color=INK2, va="top", ha="left", wrap=True)
    return fig

def save(fig, name, note, source):
    fig.text(0.04, 0.025, source, fontsize=13, color=INK2, ha="left", va="bottom")
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=150 if ext == "png" else None, bbox_inches=None)
    plt.close(fig)
    NOTES[name] = note

def bar_labels(ax, bars, fmt, dx=0, dy=0, **kw):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2 + dx, b.get_height() + dy, fmt(b.get_height()),
                ha="center", va="bottom", color=INK, fontsize=kw.get("size", 20), fontweight=kw.get("weight", "bold"))

# ---------------------------------------------------------------- fig 1
def fig1_lean():
    d = pd.read_csv(ROOT / "figures/data/address_ranking_194_rebuild.csv")
    fig = new("Right-leaning shows talk at their audience more",
              "Each dot is one of the 194 shows, placed by how much its speech is aimed at the listener. Lines mark group averages.")
    ax = fig.add_axes([0.08, 0.2, 0.88, 0.58])
    rng = np.random.default_rng(3)
    for lean, y0, c, lab in (("R", 1, RED, "Right-leaning (69)"), ("L", 0, BLUE, "Left-leaning (125)")):
        s = d[d.lean == lean].full_z.values
        ax.scatter(s, y0 + rng.uniform(-0.28, 0.28, len(s)), s=140, color=c, alpha=0.75, edgecolor="white", linewidth=1.2, zorder=3)
        ax.plot([s.mean()] * 2, [y0 - 0.42, y0 + 0.42], color=c, lw=5, zorder=4)
        ax.text(0.01, 0.78 if lean == "R" else 0.28, lab, transform=ax.transAxes, ha="left", va="center", fontsize=20, color=c, fontweight="bold")
    for name, lean, dy, xt in (("Hood Politics with Prop", "L", 0.55, 2.75), ("The Graham Allen Show", "R", 0.55, 2.6), ("Letters from an American", "L", 0.55, -2.6), ("Bannon's War Room", "R", -0.55, 0.9)):
        r = d[d.show.str.replace("`", "'") == name].iloc[0]
        y0 = 1 if lean == "R" else 0
        ax.annotate(name, (r.full_z, y0 + (0.3 if dy > 0 else -0.3)), (xt, y0 + dy), ha="center", va="center", fontsize=15, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=1))
    ax.set_ylim(-0.9, 1.9); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(-3.6, 3.6); ax.set_xticks([])
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.annotate("", xy=(3.3, -0.75), xytext=(0.6, -0.75), arrowprops=dict(arrowstyle="->", color=INK2, lw=2))
    ax.text(1.95, -0.62, "talks at the audience more", ha="center", fontsize=17, color=INK2)
    ax.annotate("", xy=(-3.3, -0.75), xytext=(-0.6, -0.75), arrowprops=dict(arrowstyle="->", color=INK2, lw=2))
    ax.text(-1.95, -0.62, "less", ha="center", fontsize=17, color=INK2)
    save(fig, "fig1_lean", "The gap between the two groups is about two thirds of a standard deviation (Cohen's d 0.69). The style leans right but is not a proxy for ideology: the single most audience-directed show is on the left.",
         "All speech, 85,000 episodes, 2018 to 2026. Score standardised on the 194 reference shows.")

# ---------------------------------------------------------------- fig 2
def fig2_education():
    q = [63, 40, 29, 31, 25]   # BA+ share by quintile, all speech
    n = [249, 308, 169, 421, 53]
    fig = new("More talking at listeners, fewer listeners with degrees",
              "Share of surveyed listeners with a bachelor's degree, by fifths of how much their show talks at them.")
    ax = fig.add_axes([0.08, 0.2, 0.6, 0.58])
    x = np.arange(5)
    cols = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#1b64be"]
    bars = ax.bar(x, q, color=cols, width=0.68)
    bar_labels(ax, bars, lambda v: f"{v:.0f}%", dy=1)
    ax.set_xticks(x); ax.set_xticklabels(["least\naddress", "", "", "", "most\naddress"], fontsize=18, color=INK)
    ax.set_ylim(0, 75); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    # party gap comparison
    ax2 = fig.add_axes([0.74, 0.2, 0.22, 0.58])
    pb = ax2.bar([0, 1], [38, 31], color=[BLUE, RED], width=0.68)
    bar_labels(ax2, pb, lambda v: f"{v:.0f}%", dy=1)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["Democrats", "Republicans"], fontsize=16, color=INK)
    ax2.set_ylim(0, 75); ax2.set_yticks([]); ax2.spines["left"].set_visible(False)
    fig.text(0.74, 0.815, "For comparison: the party gap\nin the same surveys", fontsize=16, color=INK2, va="top")
    save(fig, "fig2_education", "From 63% with a degree among listeners of the least audience-directed shows to 25% among the most. The whole-survey party gap is 7 points; this is 38. The slope is −0.27 SD of education per SD of address, and −0.22 once the show's one-sidedness is controlled (p < .01, 1,198 listeners of 63 shows).",
         "Two survey years, 1,198 listeners matched to 63 shows. Fifths hold 53 to 421 listeners because listeners cluster on a few large shows.")

# ---------------------------------------------------------------- fig 3
def fig3_three_ways():
    meas = ["Everything said\non the show", "Only the host's\nown words", "Only the host's words\naimed at the listener"]
    low = [58, 61, 62]; high = [30, 30, 28]
    cols = [ALL, HOST, LIST]
    fig = new("It holds whichever way you count",
              "Share of listeners with a degree among the third of listeners whose shows talk at them least, versus the third whose shows talk at them most.")
    ax = fig.add_axes([0.08, 0.2, 0.88, 0.58])
    x = np.arange(3); w = 0.34
    b1 = ax.bar(x - w / 2, low, w, color=[c for c in cols], alpha=0.35, label="least address")
    b2 = ax.bar(x + w / 2, high, w, color=cols, label="most address")
    bar_labels(ax, b1, lambda v: f"{v:.0f}%", dy=1); bar_labels(ax, b2, lambda v: f"{v:.0f}%", dy=1)
    for i in range(3):
        ax.text(i - w / 2, -6, "least", ha="center", fontsize=15, color=INK2); ax.text(i + w / 2, -6, "most", ha="center", fontsize=15, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(meas, fontsize=18, color=INK); ax.tick_params(axis="x", pad=28)
    ax.set_ylim(0, 75); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.text(1.0, 70, "Narrowing the measure to the host, and then to what the host says to you, makes the gap wider, not narrower.", ha="center", fontsize=16, color=INK2)
    save(fig, "fig3_three_ways", "Everything said: 58% vs 30%. Host only: 61% vs 30%. Host speech aimed at the listener: 62% vs 28%. If the result were an artefact of ad reads, clips or guests it would shrink as those are removed. It grows. The three measures are nested, so this is robustness rather than three independent findings.",
         "Low vs high tercile of exposure, listener level. Host-only measure on 156 shows with a diarized fixed host; listener-directed share from a local Qwen3-32B judge.")

# ---------------------------------------------------------------- fig 4
def fig4_attitudes():
    labels = ["Everything said", "Host only", "Aimed at listener"]
    addr = [0.018, 0.044, 0.092]; osd = [0.287, 0.255, 0.233]
    fig = new("Attitudes follow one-sidedness, not talking at the audience",
              "How much a listener's election distrust rises with each feature of the show, when both are in the same model. Taller bar = stronger link.")
    ax = fig.add_axes([0.08, 0.2, 0.88, 0.58])
    x = np.arange(3); w = 0.34
    b1 = ax.bar(x - w / 2, addr, w, color=NEUTRAL, label="talking at the audience")
    b2 = ax.bar(x + w / 2, osd, w, color=ACCENT, label="one-sidedness of the show")
    bar_labels(ax, b1, lambda v: f"{v:+.2f}", dy=0.005, size=17, weight="normal")
    bar_labels(ax, b2, lambda v: f"{v:+.2f}", dy=0.005)
    for i, v in enumerate(addr):
        ax.text(i - w / 2, v + 0.045, "not distinguishable\nfrom zero", ha="center", fontsize=13, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=18, color=INK)
    ax.set_ylim(0, 0.36); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=17, loc="upper right")
    save(fig, "fig4_attitudes", "Election-distrust composite in survey SD per SD of each feature, with party, attention, age, side, year and education controlled. One-sidedness: +0.23 to +0.29, p < .02 on every measure. Address: +0.02 to +0.09, never significant. Cynicism is null for both. Address predicts who listens; one-sidedness predicts what they believe.",
         "Election distrust composite, 1,160 to 1,194 listeners. Address alone has a small positive slope that disappears once one-sidedness enters.")

# ---------------------------------------------------------------- fig 5
def fig5_addressee():
    parts = [("the listener", 78.0, LIST), ("a guest or co-host", 15.7, HOST), ("nobody / quoted / an ad", 6.3, NEUTRAL)]
    fig = new("When the host says \u201cyou\u201d, it is you",
              "Who the host is addressing in 2,727 passages that contain a second-person pronoun or a command, as read by a language model.", h=7)
    ax = fig.add_axes([0.04, 0.3, 0.92, 0.3])
    left = 0
    for lab, v, c in parts:
        ax.barh(0, v, left=left, color=c, height=0.8)
        if v > 10:
            ax.text(left + v / 2, 0, f"{lab}\n{v:.0f}%", ha="center", va="center", color="white", fontsize=22, fontweight="bold")
        else:
            ax.text(100, -0.62, f"{lab} {v:.0f}%", ha="right", va="top", color=INK2, fontsize=15)
        left += v
    ax.set_xlim(0, 100); ax.axis("off")
    save(fig, "fig5_addressee", "78% listener, 16% guest or co-host, 4.5% nobody in particular, 1% quoted or hypothetical, under 1% ad reads. In monologue stretches the listener share is 83%, in dialogue 71%. Judge: local Qwen3-32B, two item orders; presence of the language is taken from the MFTE tags because the judge's addressee answer is order-sensitive. A 172-passage hand check is pending.",
         "Ten monologue and ten dialogue passages per show, 159 shows. Label of record is the addressee-first item order.")

# ---------------------------------------------------------------- fig 6
def fig6_commands():
    cl = [("\u201cYou know\u201d", 0.189, False), ("Existence (be, stay)", -0.013, False), ("Occurrence (happen)", -0.069, False), ("Communication (tell, say)", -0.070, False),
          ("Mental (think, remember)", -0.119, False), ("Causative (let, make, help)", -0.125, True), ("\u201cLet's\u201d", -0.125, True), ("Unclassified", -0.167, True),
          ("Do-support (don't, do)", -0.202, True), ("Aspectual (keep, start, stop)", -0.253, True), ("Activity (go, get, look, listen)", -0.289, True)]
    fig = new("Commands to act carry the gap, not commands to think",
              "Link between each type of imperative in the host's speech and listener education. Longer bar to the left = more strongly tied to a less-educated audience.")
    ax = fig.add_axes([0.3, 0.17, 0.64, 0.63])
    y = np.arange(len(cl))
    for i, (lab, v, sig) in enumerate(cl):
        ax.barh(i, v, color=ACCENT if sig else "#c9cdd3", height=0.68)
        ax.text(v - 0.006 if v < 0 else v + 0.006, i, f"{v:+.2f}", va="center", ha="right" if v < 0 else "left", fontsize=15, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([c[0] for c in cl], fontsize=17, color=INK)
    ax.axvline(0, color=AXIS, lw=1.5); ax.set_xlim(-0.36, 0.26); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(-0.18, len(cl) - 0.3, "\u2190 audience less educated", ha="center", fontsize=16, color=INK2)
    ax.text(0.13, len(cl) - 0.3, "more educated \u2192", ha="center", fontsize=16, color=INK2)
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=ACCENT, label="clear link (p < .05)"), mp.Patch(color="#c9cdd3", label="unclear")], frameon=False, fontsize=15, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    save(fig, "fig6_commands", "Biber's verb classes of the imperatives in host-only text, education net of one-sidedness, 1,165 listeners / 59 shows. Activity (−0.29), aspectual (−0.25) and do-support (−0.20) carry it; mental and communication verbs do not; 'you know' runs the other way (+0.19).",
         "Host-only text. Slopes are SD of listener education per SD of the class rate, net of one-sidedness.")

# ---------------------------------------------------------------- fig 7
def fig7_events():
    ev = [("2020 election", 0.024), ("6 January", -0.004), ("Dobbs", -0.012), ("2022 midterm", -0.002), ("Assassination attempt", 0.031), ("Biden withdrawal", 0.040), ("2024 election", -0.083), ("2025 inauguration", 0.025)]
    band = (-0.062, 0.110)
    fig = new("The news barely moves it: address is a trait of the show",
              "Change in how much shows talk at the audience in the ten weeks after each event, compared with the ten weeks before. Grey band: what random dates produce.")
    ax = fig.add_axes([0.28, 0.17, 0.66, 0.63])
    ax.axvspan(*band, color=GRID, zorder=0)
    ax.text(band[1] + 0.004, len(ev) - 0.6, "range from\n300 random dates", fontsize=14, color=INK2, va="top")
    for i, (lab, v) in enumerate(ev):
        out = v < band[0] or v > band[1]
        ax.plot([0, v], [i, i], color=ACCENT if out else AXIS, lw=3, zorder=2)
        ax.scatter([v], [i], s=220, color=ACCENT if out else "white", edgecolor=ACCENT if out else NEUTRAL, linewidth=2.5, zorder=3)
        lab_v = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
        ax.text(v - 0.008 if v < 0 else v + 0.008, i, lab_v, va="center", ha="right" if v < 0 else "left", fontsize=15, color=INK)
    ax.set_yticks(range(len(ev))); ax.set_yticklabels([e[0] for e in ev], fontsize=17, color=INK); ax.invert_yaxis()
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.16, 0.16); ax.set_xticks([-0.1, 0, 0.1]); ax.set_xticklabels(["talks at audience less", "no change", "more"], fontsize=15)
    ax.axvline(0, color=AXIS, lw=1.5)
    save(fig, "fig7_events", "Show fixed effects, ±70 days, SE clustered by show; placebo band from 300 random dates. Only the 2024 election leaves the band, a dip of 0.08 SD. A single episode carries about half the show's signal (ICC 0.49); calendar quarters explain 0.09% of episode variance.",
         "Episode-level address in SD, 83,099 dated episodes of the 194 reference shows.")

if __name__ == "__main__":
    for f in (fig1_lean, fig2_education, fig3_three_ways, fig4_attitudes, fig5_addressee, fig6_commands, fig7_events):
        f()
    (OUT / "notes.json").write_text(json.dumps(NOTES, indent=1))
    print("wrote", sorted(p.name for p in OUT.iterdir()))
