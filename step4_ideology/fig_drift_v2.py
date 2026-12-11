#!/usr/bin/env python3
"""Revised drift figures after group feedback (4 Dec 2026): the balanced panel is not flat.

Left: field mean vs balanced panel, with the 2019->2026 changes written on the lines.
Right: the SAME balanced panel split by side (40 liberal, 11 conservative), so both panels
describe the same shows. Second figure: change among continuing shows with the all-shows bar
explained as the count-weighted mean of the two sides (inverse-variance weighting is identical
to two decimals).

    .venv/bin/python step4_ideology/fig_drift_v2.py
-> figures/full_drift_v2.png, figures/full_continuing_v2.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from full_report import BLUE, FIG, GRAY, INK, MUTE, ORANGE, RED, YEARS, load, wide  # noqa: E402


def main() -> None:
    m, nb, m30, sen, comp, so = load()
    W = wide(m)
    S = wide(m, "se_nominate")
    lean = m.drop_duplicates("show_id").set_index("show_id").lean.reindex(W.index)
    P = list(range(2019, 2027))
    bal = W.dropna(subset=P)
    bl = lean[bal.index]
    allm = {y: W[y].mean() for y in YEARS}
    balm = {y: bal[y].mean() for y in P}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    ax = axes[0]
    ax.plot(YEARS, [allm[y] for y in YEARS], color=ORANGE, lw=2, marker="o", ms=4, label=f"all scored shows ({W[2019].notna().sum()} in 2019, {W[2026].notna().sum()} in 2026)")
    ax.plot(P, [balm[y] for y in P], color=BLUE, lw=2, marker="o", ms=4, label=f"balanced panel, same {len(bal)} shows every year")
    ax.annotate(f"{allm[2026] - allm[2019]:+.2f}\nsince 2019", (2026, allm[2026]), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=ORANGE, fontsize=8, fontweight="bold")
    ax.annotate(f"{balm[2026] - balm[2019]:+.2f}\nsince 2019", (2026, balm[2026]), xytext=(0, -10), textcoords="offset points", ha="center", va="top", color=BLUE, fontsize=8, fontweight="bold")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_title("Field mean: about half entry, half movement", loc="left", fontsize=9.5, color=INK)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_ylabel("mean position (NOMINATE units)")
    ax.set_xticks(YEARS[::2]); ax.set_xlim(2017.6, 2026.9); ax.set_ylim(-0.4, 0.7); ax.grid(axis="x", visible=False)

    ax = axes[1]
    for k, colr, lab in [("L", BLUE, "liberal"), ("R", RED, "conservative")]:
        q = bal[bl == k]
        ys = [q[y].mean() for y in P]
        ax.plot(P, ys, color=colr, lw=2, marker="o", ms=4, label=f"{lab} shows in the panel (n {len(q)})")
        ax.annotate(f"{ys[-1] - ys[0]:+.2f}", (2026, ys[-1]), xytext=(4, -3), textcoords="offset points", color=colr, fontsize=8, fontweight="bold")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_title("The same panel, by side", loc="left", fontsize=9.5, color=INK)
    ax.legend(fontsize=7, loc="center left")
    ax.set_xticks(P[::2]); ax.set_xlim(2018.6, 2027.6); ax.grid(axis="x", visible=False)
    fig.text(0.01, -0.04, "Panel mean = count-weighted mean of the two sides: "
             f"({(bl == 'L').sum()} x {bal[bl == 'L'][2026].mean() - bal[bl == 'L'][2019].mean():+.2f} + {(bl == 'R').sum()} x {bal[bl == 'R'][2026].mean() - bal[bl == 'R'][2019].mean():+.2f}) / {len(bal)} = {balm[2026] - balm[2019]:+.2f}",
             fontsize=7.5, color=MUTE)
    fig.savefig(FIG / "full_drift_v2.png"); plt.close(fig)

    # continuing shows, with the weighting made explicit
    pairs = [(2018, 2026), (2019, 2021), (2021, 2024), (2024, 2026), (2019, 2025)]
    rows = []
    for y1, y2 in pairs:
        d = W[[y1, y2]].dropna(); ch = d[y2] - d[y1]; l = lean[d.index]
        w = 1 / (S.loc[d.index, y1] ** 2 + S.loc[d.index, y2] ** 2)
        for k in ["all", "L", "R"]:
            sel = np.ones(len(ch), bool) if k == "all" else (l == k).values
            c = ch[sel]
            rows.append({"win": f"{y1}-{y2}", "k": k, "mean": c.mean(), "wmean": np.average(c, weights=w[sel]), "se": c.std(ddof=1) / np.sqrt(len(c)), "n": len(c)})
    import pandas as pd
    R = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.0, 3.1)); x = np.arange(len(pairs)); wdt = 0.26
    for i, (k, colr, lab) in enumerate([("all", GRAY, "all continuing shows (count-weighted mean of the two sides)"), ("L", BLUE, "liberal"), ("R", RED, "conservative")]):
        q = R[R.k == k]
        ax.bar(x + (i - 1) * wdt, q["mean"], width=wdt - 0.03, color=colr, label=lab, edgecolor="white")
        ax.errorbar(x + (i - 1) * wdt, q["mean"], yerr=1.96 * q.se, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.scatter(x + (i - 1) * wdt, q["wmean"], marker="_", s=90, color=INK, zorder=5, label="inverse-variance weighted mean" if i == 0 else None)
    labs = []
    for a, b in pairs:
        g = R[R.win == f"{a}-{b}"].set_index("k")
        labs.append(f"{a} to {b}\n{int(g.loc['L', 'n'])} L + {int(g.loc['R', 'n'])} R = {int(g.loc['all', 'n'])}")
    ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.5); ax.grid(axis="x", visible=False)
    ax.set_ylabel("mean change (NOMINATE units)"); ax.set_ylim(-0.12, 0.5); ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.set_title("Change among shows present in both years (bars 95% CI; dash = precision-weighted mean)", loc="left", fontsize=9.5, color=INK)
    fig.savefig(FIG / "full_continuing_v2.png"); plt.close(fig)

    g = R[R.win == "2019-2025"].set_index("k")
    print(f"field 2019->2026 {allm[2026] - allm[2019]:+.3f}; panel {balm[2026] - balm[2019]:+.3f} (L {bal[bl == 'L'][2026].mean() - bal[bl == 'L'][2019].mean():+.3f} n{(bl == 'L').sum()}, R {bal[bl == 'R'][2026].mean() - bal[bl == 'R'][2019].mean():+.3f} n{(bl == 'R').sum()})")
    print(f"continuing 2019->2025: all {g.loc['all', 'mean']:+.3f} (ivw {g.loc['all', 'wmean']:+.3f}), L {g.loc['L', 'mean']:+.3f}, R {g.loc['R', 'mean']:+.3f}")


if __name__ == "__main__":
    main()
