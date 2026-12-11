#!/usr/bin/env python3
"""Senators who appear as podcast guests: podcast speech vs floor speech vs roll-call, same ruler.
Reads data/output/pairwise/full/senators_podcast_vs_floor.csv; writes figures/senators_podcast_vs_floor.png and appends
a well-measured-subset paragraph to results/senators_on_podcasts.md."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_report import BLUE, FIG, FULL, GRAY, INK, MUTE, RED  # noqa: E402

MIN_P, MIN_E = 20, 3


def main():
    P = pd.read_csv(FULL / "senators_podcast_vs_floor.csv")
    P["col"] = np.where(P.party == "R", RED, BLUE)
    W = P[(P.n_passages >= MIN_P) & (P.n_episodes >= MIN_E)].copy()
    lines = ["", f"### Well-measured subset: at least {MIN_P} passages from at least {MIN_E} episodes (n {len(W)}: {int((W.party == 'R').sum())} R, {int((W.party != 'R').sum())} D/I)", ""]
    for lab, x in [("podcast", "nominate_scale"), ("floor speech", "floor")]:
        b, a = np.polyfit(W.roll, W[x], 1)
        lines.append(f"- {lab} vs roll-call: Pearson {pearsonr(W[x], W.roll).statistic:.2f}, Spearman {spearmanr(W[x], W.roll).statistic:.2f}, slope {b:.2f} (a slope below 1 means the venue compresses differences between senators), mean |residual| {np.abs(W[x] - W.roll).mean():.2f}.")
    d = W.nominate_scale.abs() - W.floor.abs()
    lines.append(f"- podcast vs floor speech: Pearson {pearsonr(W.nominate_scale, W.floor).statistic:.2f}; mean |podcast| {W.nominate_scale.abs().mean():.2f} vs mean |floor| {W.floor.abs().mean():.2f}; "
                 f"paired difference in distance from the midpoint {d.mean():+.2f} (SE {d.std() / np.sqrt(len(d)):.2f}, Wilcoxon p {wilcoxon(d).pvalue:.3f}); {(d > 0).mean():.0%} read further out on podcasts.")
    for pty, nm in [("R", "Republicans"), ("D", "Democrats and independents")]:
        q = W[W.party == pty] if pty == "R" else W[W.party != "R"]
        dq = q.nominate_scale.abs() - q.floor.abs()
        lines.append(f"- {nm} (n {len(q)}): mean |podcast| {q.nominate_scale.abs().mean():.2f} vs |floor| {q.floor.abs().mean():.2f}, paired difference {dq.mean():+.2f} (SE {dq.std() / np.sqrt(len(dq)):.2f}); signed podcast - floor {q.gap_floor.mean():+.2f}.")
    within = []
    for pty in ["R", "D"]:
        q = W[W.party == pty] if pty == "R" else W[W.party != "R"]
        within.append(f"{'R' if pty == 'R' else 'D/I'}: podcast {spearmanr(q.nominate_scale, q.roll).statistic:.2f}, floor {spearmanr(q.floor, q.roll).statistic:.2f}")
    lines.append("- Within-party Spearman with roll-call (the hard test): " + "; ".join(within) + ".")
    md = Path(FULL).parents[3] / "results/senators_on_podcasts.md"
    txt = md.read_text(); cut = txt.find("\n### Well-measured subset")
    md.write_text((txt[:cut] if cut > 0 else txt) + "\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"wspace": 0.3})
    lim = (-1.3, 1.9)
    for ax, x, title in [(axes[0], "floor", "Floor speeches vs roll-call votes"), (axes[1], "nominate_scale", "Podcast appearances vs roll-call votes")]:
        ax.plot(lim, lim, color=GRAY, lw=0.8, ls="--")
        ax.scatter(P.roll, P[x], s=14, color=P.col, alpha=0.35, linewidth=0)
        ax.scatter(W.roll, W[x], s=28, color=W.col, alpha=0.95, edgecolor="white", linewidth=0.6)
        b, a = np.polyfit(W.roll, W[x], 1); xs = np.array([-0.75, 1.0]); ax.plot(xs, a + b * xs, color=INK, lw=1.4)
        ax.text(0.03, 0.97, f"well-measured senators (n {len(W)}):\nSpearman {spearmanr(W[x], W.roll).statistic:.2f}, slope {b:.2f}", transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.set_xlabel("roll-call DW-NOMINATE"); ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        if x == "floor": ax.set_ylabel("position on the ruler (NOMINATE units)")
        ax.set_xlim(-0.75, 1.05); ax.set_ylim(*lim)
    ax = axes[2]
    ax.plot(lim, lim, color=GRAY, lw=0.8, ls="--")
    ax.scatter(P.floor, P.nominate_scale, s=14, color=P.col, alpha=0.35, linewidth=0)
    ax.scatter(W.floor, W.nominate_scale, s=28, color=W.col, alpha=0.95, edgecolor="white", linewidth=0.6)
    for r in W.itertuples():
        if abs(r.gap_floor) > 0.6 or r.name in ("Rafael Cruz", "Bernard Sanders", "Rand Paul"):
            nm = r.name.replace("Rafael", "Ted").replace("Bernard", "Bernie").replace("Addison", "Mitch").replace("Joshua", "Josh").replace("Michael", "Mike").replace("Daniel", "Dan").replace("Benjamin", "Ben")
            dx, dy, ha = (6, -3, "left") if r.nominate_scale < 1.3 else (-6, -4, "right")
            if nm == "Rand Paul": dx, dy, ha = (-6, -9, "right")
            ax.annotate(nm, (r.floor, r.nominate_scale), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=MUTE, ha=ha)
    ax.set_xlabel("floor-speech position"); ax.set_ylabel("podcast position"); ax.set_title("Same senator, two venues", loc="left", fontsize=9.5, color=INK)
    ax.set_xlim(*lim); ax.set_ylim(-1.3, 2.05)
    ax.text(0.03, 0.97, f"Pearson {pearsonr(W.nominate_scale, W.floor).statistic:.2f} (well-measured)\nabove the line = further right on podcasts", transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
    fig.text(0.005, -0.02, f"Red = Republican, blue = Democrat/independent. Solid dots: at least {MIN_P} passages from at least {MIN_E} episodes; faint dots: thinner. "
             "Podcast position = the senator's own words as a guest on other people's podcasts, scored on the same 91-senator ruler as the shows. Sources: senators_podcast_vs_floor.csv.", color=MUTE, fontsize=7.4)
    out = FIG / "senators_podcast_vs_floor.png"; fig.savefig(out); print(f"wrote {out}")


if __name__ == "__main__":
    main()
