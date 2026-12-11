#!/usr/bin/env python
"""Two problem-slide figures.
figures/problem_transcript.png   a real transcript excerpt before and after the speaker layer (Pod Save America, 2019)
figures/problem_strength.png     shows at the Senate midpoint that differ in partisan strength"""
from pathlib import Path
import json, textwrap, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, RED, ORANGE, AQUA, INK, MUTE, GRID, GRAY, PALE = "#257de0", "#ec4647", "#f47230", "#00b894", "#191919", "#666666", "#e3e3e3", "#9c9c9c", "#f3f3ef"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

# ---------------------------------------------------------------- transcript
d = json.load(open(ROOT / "data/diarization/1192761536/ac52b89559400ce2.json"))
roles = pd.read_csv(ROOT / "data/output/diarization/episode_speakers.csv", dtype=str)
roles = roles[roles.episode_id == "ac52b89559400ce2"].set_index("speaker").role
segs = [s for s in d["segments"] if 3100 <= s["start"] <= 3220]
def clip(t, n=230):
    t = t.strip(); return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " …"
RC = {"host": BLUE, "guest": ORANGE, "regular": AQUA}
RL = {"host": "HOST", "guest": "GUEST", "regular": "REGULAR (promo voice)"}

def mmss(t): return f"{int(t)//60:02d}:{int(t)%60:02d}"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 8.2), dpi=160, gridspec_kw={"wspace": 0.08})
for ax, title in ((a1, "Before: Whisper segments"), (a2, "After: the same segments with the speaker layer")):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0, 1.0, title, fontsize=15, color=INK, fontweight="bold", va="top")
    ax.add_patch(plt.Rectangle((0, 0), 1, 0.93, color=PALE, zorder=0))
y = 0.9
for s in segs:
    txt = textwrap.fill(clip(s["text"]), 66)
    lines = txt.count("\n") + 1
    h = 0.036 * lines + 0.04
    a1.text(0.02, y, mmss(s["start"]), fontsize=9.5, color=MUTE, va="top", family="DejaVu Sans Mono")
    a1.text(0.13, y, txt, fontsize=9.5, color=INK, va="top")
    r = roles.get(s["speaker"], "guest"); c = RC[r]
    a2.add_patch(plt.Rectangle((0.015, y - h + 0.022), 0.012, h - 0.018, color=c, zorder=2))
    a2.text(0.04, y, mmss(s["start"]), fontsize=9.5, color=MUTE, va="top", family="DejaVu Sans Mono")
    a2.text(0.15, y, RL[r], fontsize=9.5, color=c, va="top", fontweight="bold")
    a2.text(0.15, y - 0.036, txt, fontsize=9.5, color=INK, va="top")
    a2.text(0.98, y, f"purity {s['purity']:.2f}", fontsize=8.5, color=MUTE, va="top", ha="right")
    y -= h + 0.03
fig.text(0.5, 0.03, "Pod Save America, 14 November 2019, minutes 51 to 54. Roles come from voice clustering across the show’s episodes: the host voice recurs in 97% of them, the promo voice in 19%, the guest in none. Purity is the share of the segment the labelled voice covers.", ha="center", fontsize=10, color=MUTE, wrap=True)
fig.subplots_adjust(left=0.03, right=0.99, top=0.95, bottom=0.08)
fig.savefig(ROOT / "figures/problem_transcript.png", facecolor="white"); print("transcript", len(segs))

# ---------------------------------------------------------------- strength
sm = pd.read_csv(ROOT / "data/output/partisan_strength/sample.csv", dtype={"collection_id": str})
lab = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/output/partisan_strength/labels_mini.jsonl")])
dd = sm.merge(lab[["chunk_id", "strength"]], on="chunk_id")
g = dd.groupby(["collection_id", "show_name"]).strength.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= 5]
p = pd.read_csv(ROOT / "results/pairwise/positions_full.csv", dtype={"show_id": str}); m = p[~p.show_id.str.startswith("SEN:") & (p.variant == "main")]
pos = m.groupby("show_id").apply(lambda x: np.average(x.nominate_scale, weights=1 / x.se_nominate ** 2))
g["pos"] = g.collection_id.map(pos); g = g.dropna()
PICK = {"NBC Nightly News with Tom Llamas": "NBC Nightly News", "Face the Nation with Margaret Brennan": "Face the Nation", "Tangle": "Tangle",
        "System Update with Glenn Greenwald": "Glenn Greenwald", "Brian Tyler Cohen": "Brian Tyler Cohen", "SGT Report’s The Propaganda Antidote": "SGT Report"}
q = g[g.show_name.isin(PICK)].copy(); q["label"] = q.show_name.map(PICK)
MED_D, MED_R = -0.34, 0.49
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 10), dpi=200, gridspec_kw={"wspace": 0.9})
for ax in (a1, a2):
    for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRAY); ax.set_xticks([]); ax.set_xlim(0, 1); ax.tick_params(axis="y", colors=MUTE, length=0)
a1.set_ylim(-1.1, 1.1); a1.set_yticks([-1, -0.5, 0, 0.5, 1]); a1.axhspan(MED_D, MED_R, color=PALE, zorder=0)
for yv, lab_ in ((MED_D, "median\nDemocratic senator"), (MED_R, "median\nRepublican senator")):
    a1.axhline(yv, color=GRAY, lw=1, ls=(0, (4, 3))); a1.text(0.3, yv, lab_, fontsize=9, color=MUTE, va="center")
a1.axhline(0, color=GRID, lw=1)
a1.scatter([0.15] * len(q), q.pos, s=90, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
a1.set_title("Position on the ruler", fontsize=14, color=INK, pad=14, loc="left")
a1.text(0.06, -0.74, "six shows,\nall within 0.15\nof the Senate midpoint", va="top", fontsize=11, color=INK)
a2.set_ylim(0, 7); a2.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
a2.scatter([0.15] * len(q), q["mean"], s=90, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
ys = q["mean"].values.copy(); order = np.argsort(ys); gap = 0.42
for i in range(1, len(order)):
    lo, hi = order[i - 1], order[i]
    if ys[hi] - ys[lo] < gap: ys[hi] = ys[lo] + gap
for (lab_, y0), yv in zip(zip(q.label, q["mean"]), ys):
    a2.annotate(lab_, (0.15, y0), (0.32, yv), fontsize=11, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6, shrinkA=0, shrinkB=4))
a2.set_title("Partisan strength (0 to 7)", fontsize=14, color=INK, pad=14, loc="left")
a2.text(0.3, 6.95, "every passage one-sided,\nus-vs-them, derogatory", fontsize=9.5, color=MUTE, va="top"); a2.text(0.3, 0.05, "no partisan markers", fontsize=9.5, color=MUTE, va="bottom")
for pz, st in zip(q.pos, q["mean"]):
    con = matplotlib.patches.ConnectionPatch(xyA=(0.15, pz), coordsA=a1.transData, xyB=(0.15, st), coordsB=a2.transData, color=BLUE, alpha=0.35, lw=1.2); fig.add_artist(con)
fig.suptitle("Same position, very different intensity", x=0.08, ha="left", fontsize=16, color=INK, y=0.975)
fig.text(0.08, 0.935, "The ruler says where a show stands. It cannot say how hard the show takes a side.", fontsize=11, color=MUTE)
fig.subplots_adjust(top=0.86, bottom=0.05, left=0.14, right=0.78)
fig.savefig(ROOT / "figures/problem_strength.png", facecolor="white"); print(q[["label", "pos", "mean", "size"]].to_string())
