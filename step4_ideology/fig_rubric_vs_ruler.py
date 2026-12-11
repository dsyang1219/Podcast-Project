#!/usr/bin/env python
"""Figure for the 'problem' slide: the Much-rubric direction score against the
pairwise position. Same rubric score, very different positions on the ruler.

Each show is one point: x = production direction score (mean over all corpus
passages, -1 all-liberal to +1 all-conservative), y = pairwise position in
DW-NOMINATE units (inverse-variance mean over the show's years). Output:
figures/rubric_vs_ruler.png
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, RED, INK, MUTE, GRID, GRAY, PALE = "#257de0", "#ec4647", "#191919", "#666666", "#e3e3e3", "#9c9c9c", "#f3f3ef"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False})
MED_D, MED_R = -0.34, 0.49

p = pd.read_csv(ROOT / "results/pairwise/positions_full.csv", dtype={"show_id": str})
m = p[~p.show_id.str.startswith("SEN:") & (p.variant == "main")]
so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
nm = pd.read_csv(ROOT / "data/output/pairwise/full/passages.csv", dtype=str, usecols=["show_id", "show_name"]).drop_duplicates("show_id").set_index("show_id").show_name
g = m.groupby("show_id").apply(lambda d: np.average(d.nominate_scale, weights=1 / d.se_nominate ** 2)).rename("pos").to_frame()
g["side"] = so.side.reindex(g.index); g["lean"] = so.lean.reindex(g.index); g["show"] = nm.reindex(g.index)
g = g.dropna(subset=["side"])

fig, ax = plt.subplots(figsize=(14, 7.6), dpi=150)
ax.axhspan(MED_D, MED_R, color=PALE, zorder=0)
for y, lab in ((MED_D, "median Democratic senator"), (MED_R, "median Republican senator")):
    ax.axhline(y, color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.99, y + 0.02, lab, color=MUTE, fontsize=10, ha="right", va="bottom", transform=ax.get_yaxis_transform())
ax.axhline(0, color=GRID, lw=0.8, zorder=1)

# the band: shows the rubric scores almost identically
lo, hi = -0.62, -0.55
band = g[(g.side >= lo) & (g.side <= hi)]
ax.axvspan(lo, hi, color=BLUE, alpha=0.08, zorder=0)
for k, c, lab in (("L", BLUE, "Liberal shows"), ("R", RED, "Conservative shows")):
    q = g[g.lean == k]
    ax.scatter(q.side, q.pos, s=34, color=c, alpha=0.75, edgecolor="white", linewidth=0.6, label=lab, zorder=3)

ann = {"Rev Left Radio": (-0.66, -0.98, "right"), "Bad Faith": (-0.66, -0.66, "right"), "Best of the Left": (-0.66, -0.52, "right"),
       "The MeidasTouch Podcast": (-0.99, -0.30, "left"), "The Jim Acosta Show": (-0.99, -0.06, "left"),
       "Countdown with Keith Olbermann": (-0.99, 0.10, "left")}
for name, (tx, ty, ha) in ann.items():
    r = band[band.show == name]
    if r.empty: continue
    r = r.iloc[0]
    ax.annotate(name.replace(" Podcast", ""), (r.side, r.pos), (tx, ty), fontsize=10, color=INK, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7, shrinkA=0, shrinkB=3), zorder=4)
ax.text((lo + hi) / 2, -1.12, "Same rubric score,\n−0.55 to −0.62", ha="center", va="top", fontsize=10.5, color=BLUE, fontweight="bold")
ax.annotate("", (hi + 0.015, -0.95), (hi + 0.015, -0.05), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1))
ax.text(hi + 0.04, -0.84, f"{len(band)} shows span 0.90 NOMINATE units,\nmore than the gap between\nthe two caucus medians (0.83)", fontsize=10.5, color=INK, va="center")

# the rubric's most liberal show is not the ruler's
r = g.loc[g.side.idxmin()]
ax.annotate("Rubric’s most liberal show\n(Hope For America) sits near\nthe Senate midpoint", (r.side, r.pos), (-0.995, 0.30), fontsize=10, color=INK, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7, shrinkB=3))

ax.set_xlim(-1, 1); ax.set_ylim(-1.3, 1.3)
ax.set_xlabel("Direction score from the rubric (share conservative − share liberal, among political passages)")
ax.set_ylabel("Pairwise position (DW-NOMINATE units, Senate ruler)")
ax.set_title("The rubric says which side. It cannot say how far.", loc="left", fontsize=15, color=INK, pad=30)
ax.text(0, 1.015, f"{len(g)} shows, 2018–2026. Rank correlation .89: the two agree on side and order, "
        "but shows with the same rubric score sit a full caucus apart on the ruler.", transform=ax.transAxes, fontsize=10.5, color=MUTE, va="bottom")
ax.legend(loc="lower right", frameon=False, fontsize=10.5)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout()
out = ROOT / "figures/rubric_vs_ruler.png"; fig.savefig(out, facecolor="white"); print(out, len(band), band.pos.min(), band.pos.max())
