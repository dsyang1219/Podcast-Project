#!/usr/bin/env python
"""Slope chart for the 'problem' slide: six shows the rubric scores the same,
spread out on the Senate ruler. Portrait. Output: figures/rubric_vs_ruler_simple.png"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, MUTE, GRID, GRAY, PALE = "#257de0", "#191919", "#666666", "#e3e3e3", "#9c9c9c", "#f3f3ef"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
MED_D, MED_R = -0.34, 0.49
SHOWS = {"Rev Left Radio": "Rev Left Radio", "Bad Faith": "Bad Faith", "The MeidasTouch Podcast": "MeidasTouch", "The Jim Acosta Show": "Jim Acosta Show", "Countdown with Keith Olbermann": "Keith Olbermann"}

p = pd.read_csv(ROOT / "results/pairwise/positions_full.csv", dtype={"show_id": str})
m = p[~p.show_id.str.startswith("SEN:") & (p.variant == "main")]
so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
nm = pd.read_csv(ROOT / "data/output/pairwise/full/passages.csv", dtype=str, usecols=["show_id", "show_name"]).drop_duplicates("show_id").set_index("show_id").show_name
g = m.groupby("show_id").apply(lambda d: np.average(d.nominate_scale, weights=1 / d.se_nominate ** 2)).rename("pos").to_frame()
g["side"] = so.side.reindex(g.index); g["show"] = nm.reindex(g.index)
g = g[g.show.isin(SHOWS)].set_index("show").reindex(SHOWS).copy(); g["label"] = list(SHOWS.values())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 10), dpi=200, sharey=False, gridspec_kw={"wspace": 0.9})
for ax in (a1, a2):
    for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRAY); ax.set_xticks([]); ax.set_xlim(0, 1); ax.tick_params(axis="y", colors=MUTE, length=0)

# left: rubric
a1.set_ylim(-1.1, 1.1); a1.set_yticks([-1, -0.5, 0, 0.5, 1]); a1.set_yticklabels(["−1", "−0.5", "0", "+0.5", "+1"])
a1.text(0.08, 1.03, "all passages\nconservative", fontsize=9.5, color=MUTE, va="bottom"); a1.text(0.08, -1.03, "all passages\nliberal", fontsize=9.5, color=MUTE, va="top")
a1.axhline(0, color=GRID, lw=1)
a1.scatter([0.15] * len(g), g.side, s=90, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
a1.set_title("Rubric score", fontsize=14, color=INK, pad=14, loc="left")
a1.text(0.06, -0.74, "five shows,\nall scored\n−0.55 to −0.60", va="top", fontsize=11, color=INK)

# right: ruler
a2.set_ylim(-1.1, 1.1); a2.set_yticks([-1, -0.5, 0, 0.5, 1])
a2.axhspan(MED_D, MED_R, color=PALE, zorder=0)
for y, lab in ((MED_D, "median\nDemocratic senator"), (MED_R, "median\nRepublican senator")):
    a2.axhline(y, color=GRAY, lw=1, ls=(0, (4, 3))); a2.text(1.0, y, lab, fontsize=9.5, color=MUTE, va="center", ha="left", transform=a2.get_yaxis_transform())
a2.axhline(0, color=GRID, lw=1)
a2.scatter([0.15] * len(g), g.pos, s=90, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
# labels, spread so they never collide
ys = g.pos.values.copy(); order = np.argsort(ys); gap = 0.11
for i in range(1, len(order)):
    lo, hi = order[i - 1], order[i]
    if ys[hi] - ys[lo] < gap: ys[hi] = ys[lo] + gap
for (lab, y0), y in zip(zip(g.label, g.pos), ys):
    a2.annotate(lab, (0.15, y0), (0.32, y), fontsize=11, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6, shrinkA=0, shrinkB=4))
a2.set_title("Senate ruler (NOMINATE units)", fontsize=14, color=INK, pad=14, loc="left")

# connecting lines across the gap
for s, pz in zip(g.side, g.pos):
    con = matplotlib.patches.ConnectionPatch(xyA=(0.15, s), coordsA=a1.transData, xyB=(0.15, pz), coordsB=a2.transData, color=BLUE, alpha=0.35, lw=1.2)
    fig.add_artist(con)

fig.suptitle("Same rubric score, very different positions", x=0.08, ha="left", fontsize=16, color=INK, y=0.975)
fig.text(0.08, 0.935, "The rubric counts how often a show takes a side. The ruler says how far its positions sit.", fontsize=11, color=MUTE)
fig.subplots_adjust(top=0.86, bottom=0.05, left=0.14, right=0.78)
out = ROOT / "figures/rubric_vs_ruler_simple.png"; fig.savefig(out, facecolor="white"); print(out)
