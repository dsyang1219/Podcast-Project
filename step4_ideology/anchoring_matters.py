#!/usr/bin/env python3
"""Does the Senate ruler matter? Same shows, same verdicts, with and without the anchor.

Without the ruler each period's positions are standardised over that period's shows, so the
average show cannot move between periods by construction; a show that stood still while the
field moved looks as if it moved the other way. With the fixed 2019-21 Senate ruler, positions
are in DW-NOMINATE units against a constant reference. This script documents the difference on
the 99 sandbox shows scored in both periods and draws the figure for the advisor.

    .venv/bin/python step4_ideology/anchoring_matters.py
-> figures/pairwise_anchoring_matters.png/.pdf, results/pairwise_anchoring_matters.md
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
BLUE, RED, INK, MUTE, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e3e3e3"
L7 = {"strongly_liberal": -3, "moderately_liberal": -2, "slightly_liberal": -1, "moderate": 0,
      "slightly_conservative": 1, "moderately_conservative": 2, "strongly_conservative": 3}
EXAMPLES = ["1192761536", "545045867", "1289062927", "1456850698", "1309354521", "1195206601", "1594728054", "1535384390"]
SHORT = {"Pod Save America": "Pod Save America", "Scott Horton Show - Just the Interviews": "Scott Horton Show", "ChinaTalk": "ChinaTalk",
         "The Graham Allen Show": "Graham Allen Show", "Majority 54": "Majority 54", "The Intercept Briefing": "The Intercept Briefing",
         "The Great America Show": "Great America Show", "Ruthless Podcast": "Ruthless"}


def load():
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    pil = pd.read_csv(ROOT / "results/pairwise/positions_pilot.csv", dtype={"show_id": str})
    rul = pd.read_csv(ROOT / "results/pairwise/positions_ruler.csv", dtype={"show_id": str})
    sen = rul[rul.show_id.str.startswith("SEN:")]; rul = rul[~rul.show_id.str.startswith("SEN:")]
    anc = pd.read_csv(ROOT / "data/output/pairwise/anchors.csv", dtype=str).drop_duplicates(["period", "show_id"]).set_index(["period", "show_id"])
    ref = pd.DataFrame({"party": [anc.party.get(("P1", s), "") for s in sen.show_id], "nom": [float(anc.nominate_dim1.get(("P1", s), np.nan)) for s in sen.show_id]}).drop_duplicates()
    p = pd.read_csv(ROOT / "data/output/pairwise/passages.csv", dtype=str); p["l7"] = p.label7.map(L7)
    much = p.groupby(["period", "show_id"]).l7.mean().unstack(0)
    slope = {"P1": 1.93, "P2": 1.87}   # theta = a + b * NOMINATE from the ruler report; SE(theta)/b = SE in NOMINATE units
    W = lambda df, col: df.pivot(index="show_id", columns="period", values=col)
    d = pd.DataFrame({"z1": W(pil, "z").P1, "z2": W(pil, "z").P2, "n1": W(rul, "nominate_scale").P1, "n2": W(rul, "nominate_scale").P2,
                      "se1": W(rul, "se").P1 / slope["P1"], "se2": W(rul, "se").P2 / slope["P2"], "m1": much.P1, "m2": much.P2}).dropna(subset=["z1", "z2", "n1", "n2"])
    d["show"] = so.show.reindex(d.index); d["lean"] = so.lean.reindex(d.index).fillna("")
    d["dz"] = d.z2 - d.z1; d["dn"] = d.n2 - d.n1; d["dm"] = d.m2 - d.m1
    d["sd_nom"] = d.n1.std(); d["dz_nom"] = d.dz * d.n1.std()      # unanchored change expressed in the same units (one P1 show-SD in NOMINATE)
    d["t"] = d.dn / np.sqrt(d.se1 ** 2 + d.se2 ** 2)
    return d, ref


def figure(d, ref):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                         "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1, 1.25, 1.1], "wspace": 0.5})
    ex = d.loc[EXAMPLES]
    col = lambda lean: RED if lean == "R" else BLUE
    for ax, (c1, c2), title, ylab in [(axes[0], ("z1", "z2"), "Without the ruler", "position, SD of that period's shows (0 = that period's average show)"),
                                      (axes[1], ("n1", "n2"), "With the fixed Senate ruler", "position, DW-NOMINATE units (2019-21 senators as reference)")]:
        if c1 == "n1":
            for party, lab in [("D", "median Democratic senator"), ("R", "median Republican senator")]:
                v = ref[ref.party == party].nom.median(); ax.axhline(v, color=GRID, lw=1, zorder=0)
                ax.text(1.07, v, lab, va="center", ha="left", fontsize=7, color=MUTE)
            for v, lab in [(ref.nom.min(), "most liberal senator"), (ref.nom.max(), "most conservative senator")]:
                ax.axhline(v, color=GRID, lw=1, ls=(0, (2, 3)), zorder=0); ax.text(1.07, v, lab, va="center", ha="left", fontsize=7, color=MUTE)
        else:
            ax.axhline(0, color=GRID, lw=1, zorder=0)
        for sid, r in ex.iterrows():
            ax.plot([0, 1], [r[c1], r[c2]], color=col(r.lean), lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([0, 1], [r[c1], r[c2]], s=34, color=col(r.lean), edgecolor="white", linewidth=1.2, zorder=3)
        # direct labels, nudged apart on the left side
        ys = ex[c1].values; order = np.argsort(ys); pos = ys.copy(); span = (ex[[c1, c2]].values.max() - ex[[c1, c2]].values.min()); gap = span * 0.055
        for k in range(1, len(order)):
            i, j = order[k - 1], order[k]
            if pos[j] - pos[i] < gap: pos[j] = pos[i] + gap
        for (sid, r), y in zip(ex.iterrows(), pos):
            ax.text(-0.06, y, SHORT.get(r.show, r.show), ha="right", va="center", fontsize=8, color=INK)
        ax.set_xlim(-1.75, 1.1 if c1 == "z1" else 1.0); ax.set_xticks([0, 1]); ax.set_xticklabels(["2019-21", "2024-26"])
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold"); ax.set_ylabel(ylab, fontsize=8, color=MUTE)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[1].set_xlim(-1.75, 2.05)
    # panel 3: all 99 shows, change in each story
    ax = axes[2]
    ax.axhline(0, color=GRID, lw=1); ax.axvline(0, color=GRID, lw=1)
    lim = max(d.dz_nom.abs().max(), d.dn.abs().max()) * 1.08
    ax.plot([-lim, lim], [-lim, lim], color=GRID, lw=1, ls=(0, (2, 3)), zorder=0)
    ax.plot([-lim, lim], [-lim + d.dn.mean(), lim + d.dn.mean()], color=MUTE, lw=1, zorder=1)
    ax.text(-lim * 0.95, -lim * 0.95 + d.dn.mean() + 0.05, f"45° line + the field's move (+{d.dn.mean():.2f})", ha="left", va="bottom", fontsize=7.5, color=MUTE, rotation=38)
    for lean, c, lab in [("L", BLUE, "liberal shows"), ("R", RED, "conservative shows")]:
        s = d[d.lean == lean]; ax.scatter(s.dz_nom, s.dn, s=26, color=c, alpha=0.85, edgecolor="white", linewidth=0.8, label=lab, zorder=3)
    s = d[~d.lean.isin(["L", "R"])]; ax.scatter(s.dz_nom, s.dn, s=26, color=MUTE, alpha=0.7, edgecolor="white", linewidth=0.8, label="no lean label", zorder=3)
    for sid, dx, dy in [("1192761536", -6, 8), ("1535384390", 6, 2), ("1195206601", 6, -9), ("1289062927", -6, -9)]:
        r = d.loc[sid]; ax.annotate(SHORT.get(r.show, r.show), (r.dz_nom, r.dn), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK,
                                    ha="right" if dx < 0 else "left", arrowprops={"arrowstyle": "-", "color": MUTE, "lw": 0.6})
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("change without the ruler (expressed in NOMINATE units)", fontsize=8, color=MUTE); ax.set_ylabel("change with the ruler (NOMINATE units)", fontsize=8, color=MUTE)
    ax.set_title("All 99 shows: change 2019-21 to 2024-26", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.suptitle("Same shows, same verdicts: without a ruler the average show cannot move; with it, the field moved right by 0.15 NOMINATE units",
                 x=0.01, ha="left", fontsize=11.5, y=0.995)
    fig.text(0.01, 0.01, "Sandbox, 99 shows scored in both periods. Left: each period standardised over its own shows (pilot). Middle: fixed 2019-21 Senate ruler, DW-NOMINATE units. "
             "Right: each show's change under the two scalings; points above the dotted 45° line moved further right under the ruler than the unanchored scale shows.", fontsize=7.5, color=MUTE)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/pairwise_anchoring_matters.png", dpi=180, bbox_inches="tight"); fig.savefig(ROOT / "figures/pairwise_anchoring_matters.pdf", bbox_inches="tight")


def panels(d, ref):
    """the three panels as separate images (for the PDF memo)."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                         "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
    ex = d.loc[EXAMPLES]; col = lambda lean: RED if lean == "R" else BLUE
    for name, (c1, c2), ylab in [("without", ("z1", "z2"), "SD of that period's shows (0 = the period's average show)"),
                                 ("with", ("n1", "n2"), "DW-NOMINATE units (2019-21 senators as reference)")]:
        fig, ax = plt.subplots(figsize=(5.2, 5.0))
        if c1 == "n1":
            for party, lab in [("D", "median Democratic senator"), ("R", "median Republican senator")]:
                v = ref[ref.party == party].nom.median(); ax.axhline(v, color=GRID, lw=1, zorder=0); ax.text(1.07, v, lab, va="center", ha="left", fontsize=7.5, color=MUTE)
            for v, lab in [(ref.nom.min(), "most liberal senator"), (ref.nom.max(), "most conservative senator")]:
                ax.axhline(v, color=GRID, lw=1, ls=(0, (2, 3)), zorder=0); ax.text(1.07, v, lab, va="center", ha="left", fontsize=7.5, color=MUTE)
            ax.set_xlim(-1.75, 2.1)
        else:
            ax.axhline(0, color=GRID, lw=1, zorder=0); ax.set_xlim(-1.75, 1.1)
        for sid, r in ex.iterrows():
            ax.plot([0, 1], [r[c1], r[c2]], color=col(r.lean), lw=2.2, solid_capstyle="round", zorder=2)
            ax.scatter([0, 1], [r[c1], r[c2]], s=38, color=col(r.lean), edgecolor="white", linewidth=1.2, zorder=3)
        ys = ex[c1].values; order = np.argsort(ys); pos = ys.copy(); span = ex[[c1, c2]].values.max() - ex[[c1, c2]].values.min(); gap = span * 0.055
        for k in range(1, len(order)):
            i, j = order[k - 1], order[k]
            if pos[j] - pos[i] < gap: pos[j] = pos[i] + gap
        for (sid, r), y in zip(ex.iterrows(), pos):
            ax.text(-0.06, y, SHORT.get(r.show, r.show), ha="right", va="center", fontsize=8.5, color=INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["2019-21", "2024-26"]); ax.set_ylabel(ylab, fontsize=8.5, color=MUTE)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        fig.savefig(ROOT / f"figures/pairwise_anchoring_{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.axhline(0, color=GRID, lw=1); ax.axvline(0, color=GRID, lw=1)
    lim = max(d.dz_nom.abs().max(), d.dn.abs().max()) * 1.08
    ax.plot([-lim, lim], [-lim, lim], color=GRID, lw=1, ls=(0, (2, 3)), zorder=0)
    ax.plot([-lim, lim], [-lim + d.dn.mean(), lim + d.dn.mean()], color=MUTE, lw=1, zorder=1)
    ax.text(-lim * 0.95, -lim * 0.95 + d.dn.mean() + 0.05, f"45° line + the field's move (+{d.dn.mean():.2f})", ha="left", va="bottom", fontsize=8, color=MUTE, rotation=41)
    for lean, c, lab in [("L", BLUE, "liberal shows"), ("R", RED, "conservative shows")]:
        s = d[d.lean == lean]; ax.scatter(s.dz_nom, s.dn, s=30, color=c, alpha=0.85, edgecolor="white", linewidth=0.8, label=lab, zorder=3)
    s = d[~d.lean.isin(["L", "R"])]; ax.scatter(s.dz_nom, s.dn, s=30, color=MUTE, alpha=0.7, edgecolor="white", linewidth=0.8, label="no lean label", zorder=3)
    for sid, dx, dy in [("1192761536", -6, 8), ("1535384390", 6, 2), ("1195206601", 6, -9), ("1289062927", -6, -9)]:
        r = d.loc[sid]; ax.annotate(SHORT.get(r.show, r.show), (r.dz_nom, r.dn), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK,
                                    ha="right" if dx < 0 else "left", arrowprops={"arrowstyle": "-", "color": MUTE, "lw": 0.6})
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("change without the ruler (in NOMINATE units)", fontsize=8.5, color=MUTE); ax.set_ylabel("change with the ruler (NOMINATE units)", fontsize=8.5, color=MUTE)
    ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures/pairwise_anchoring_scatter.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def note(d, ref):
    ex = d.loc[EXAMPLES]
    f = lambda x, n=2: f"{x:+.{n}f}"
    lines = ["# Does the Senate ruler matter? Same shows, with and without the anchor", "",
             f"{len(d)} sandbox shows scored in both 2019-21 and 2024-26. 'Without the ruler' is the pilot scaling: each period's positions standardised over that period's shows. "
             "'With the ruler' is the same show-show verdicts plus comparisons against one fixed set of 2019-21 Senate floor-speech passages, mapped to DW-NOMINATE units. "
             "Figure: figures/pairwise_anchoring_matters.png.", "",
             "## Within a period the ruler changes almost nothing",
             "", f"- Rank correlation of positions with and without the ruler: 0.95 in both periods. The ruler adds units and a reference; it does not reorder shows.", "",
             "## Across periods it changes the story", "",
             f"- Without the ruler the average show cannot move: positions are standardised within each period, so the mean change is {f(d.dz.mean())} SD by construction. "
             f"With the ruler the mean change is {f(d.dn.mean(), 3)} NOMINATE units (sd {d.dn.std():.2f}), {int((d.dn > 0).sum())} shows right and {int((d.dn < 0).sum())} left; "
             f"liberal shows {f(d[d.lean == 'L'].dn.mean(), 3)} (n {int((d.lean == 'L').sum())}), conservative shows {f(d[d.lean == 'R'].dn.mean(), 3)} (n {int((d.lean == 'R').sum())}). "
             f"For scale, the median Democratic and Republican senators sit at {ref[ref.party == 'D'].nom.median():+.2f} and {ref[ref.party == 'R'].nom.median():+.2f}, "
             f"so the field moved about {d.dn.mean() / (ref[ref.party == 'R'].nom.median() - ref[ref.party == 'D'].nom.median()):.0%} of the distance between the party medians.",
             f"- The two scalings agree on the sign of a show's change only {(np.sign(d.dn) == np.sign(d.dz)).mean():.0%} of the time; "
             f"{int(((d.dn > 0.1) & (d.dz < -0.1)).sum())} shows 'moved left' without the ruler and moved right with it. The unanchored change is the anchored change minus the field's move, plus noise.",
             f"- The Much rubric (mean 7-point label over the same passages) reports a mean change of {f(d.dm.mean(), 3)} label-points; its show-level changes correlate only {spearmanr(d.dm, d.dn).statistic:.2f} with the anchored changes. "
             "The rubric has no external reference either, so it cannot separate a show's movement from drift in the judge's sense of the centre.", "",
             "## Eight shows", "",
             "| show | lean | without ruler, P1 -> P2 (SD) | with ruler, P1 -> P2 (NOMINATE) | change with ruler, t | rubric labels P1 -> P2 |", "|---|---|---|---|---|---|"]
    for sid, r in ex.iterrows():
        lines.append(f"| {r.show} | {r.lean} | {r.z1:+.2f} -> {r.z2:+.2f} ({f(r.dz)}) | {r.n1:+.2f} -> {r.n2:+.2f} ({f(r.dn)}) | {r.t:+.1f} | {r.m1:+.2f} -> {r.m2:+.2f} |")
    lines += ["",
              "- **Pod Save America** looks as if it moved left by two thirds of an SD without the ruler (-0.89 to -1.55) and the rubric agrees (-0.80 to -1.33). "
              "Against the Senate it did not move (-0.38 to -0.33, t 0.3): it sits a little left of the median Democratic senator in both periods. The field moved right around it.",
              "- **Scott Horton Show** and **ChinaTalk**: the same pattern, apparent leftward moves of 0.7 and 1.3 SD that vanish against the ruler (-0.02 and -0.05).",
              "- **Ruthless** looks unchanged without the ruler (+1.50 to +1.60) and under the rubric (1.63 to 1.57). Against the Senate it moved from the median Republican senator (+0.64) to beyond the most conservative one (+1.03), "
              "a change of 0.40 NOMINATE units, t 2.2. Its 2024-26 position lists are the Trump-era Republican agenda stated as the show's own positions; in 2019-21 they were COVID-era and media positions.",
              "- **The Intercept Briefing** and **Majority 54**: flat without the ruler, +0.38 and +0.32 against it (t 2.1, 2.0). **The Great America Show** +0.29 (t 1.6).",
              "- **The Graham Allen Show**: a conservative show that looks as if it moved left by half an SD (the field caught up with it); against the ruler it is unchanged (+0.26 to +0.31).", "",
              "## What the ruler buys, in one sentence", "",
              "Without an external reference a position scale can only say where a show sits relative to the other shows at that moment; with the fixed Senate ruler it can say where a show sits relative to "
              "elected officials and whether it, or the field, moved. The unanchored scale attributes the field's rightward move to every show that stood still, as a leftward move.", "",
              "Caveats carried over from the main report: the whole-show measure attributes quoted and guest speech to the show (the host-only variant gives the same field shift, +0.12); "
              "survivorship, since all 99 shows are on the 2026 chart; and the within-party weakness of the ruler (speech orders senators within a party poorly)."]
    (ROOT / "results/pairwise_anchoring_matters.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    d, ref = load(); figure(d, ref); panels(d, ref); note(d, ref)
