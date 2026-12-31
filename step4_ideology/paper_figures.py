#!/usr/bin/env python3
"""The paper's figures in one style, from the stored outputs (no model calls).
    .venv/bin/python step4_ideology/paper_figures.py      -> figures/paper/fig*.png and figures/paper/numbers.json
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "step4_ideology"))
FIG = ROOT / "figures/paper"; FIG.mkdir(exist_ok=True)
DRIFT = ROOT / "data/output/pairwise/drift"
INK, MUTE, GRID, PALE = "#1c1c1c", "#6b6b6b", "#dcdcdc", "#f1efea"
BLUE, ORANGE, GRAY = "#1f4e79", "#c8601a", "#8a8a8a"          # anchored / rubric / neutral
DEM, REP = "#2c7bb6", "#d7191c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.labelsize": 9, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 170, "savefig.dpi": 170, "savefig.facecolor": "white"})
NUM = {}
JUDGES = [("gpt-4o-mini-2024-07-18", "4o-mini\n2024"), ("gpt-4.1-mini-2025-04-14", "4.1-mini\n2025"), ("gpt-5.4-mini-2026-03-17", "5.4-mini\n2026"),
          ("Qwen_Qwen3-14B", "Qwen3-14B\nopen"), ("Qwen_Qwen3-32B", "Qwen3-32B\nopen")]
REF = "gpt-5.4-mini-2026-03-17"


def note(ax, text, width=165):
    import textwrap
    ax.figure.text(0.01, -0.02, textwrap.fill(text, width), fontsize=7.5, color=MUTE, va="top", ha="left")


def save(fig, name): fig.tight_layout(); fig.savefig(FIG / name, bbox_inches="tight", pad_inches=0.15); plt.close(fig)


def shows_only(df): return df[~df.show_id.str.startswith("SEN:")]


def ci(d): return d.mean(), 1.96 * d.std() / np.sqrt(len(d))


# ---------------------------------------------------------------- figure 1: five judges
def fig1():
    pos = pd.read_csv(DRIFT / "positions_by_judge.csv", dtype={"show_id": str}); rub = pd.read_csv(DRIFT / "rubric_by_judge.csv", dtype={"show_id": str})
    anc = pd.read_csv(ROOT / "data/output/pairwise/anchors.csv", dtype={"show_id": str}).drop_duplicates(["period", "show_id"]); nom = anc[anc.period == "P1"]
    medD, medR = nom[nom.party == "D"].nominate_dim1.median(), nom[nom.party == "R"].nominate_dim1.median()
    pw = shows_only(pos[pos.extraction == "fixed"])
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.95]})
    rng = np.random.default_rng(0); out = {}
    for a, df, col, title, ylab, colr in [(ax[0], rub, "mean", "A. Rubric: show means, 2024-26", "mean 7-point label (-3 liberal to +3 conservative)", ORANGE),
                                        (ax[1], pw, "nominate_scale", "B. Anchored scale: show positions, 2024-26", "DW-NOMINATE units", BLUE)]:
        for i, (m, lab) in enumerate(JUDGES):
            y = df[(df.model == m) & (df.period == "P2")][col].values; x = i + rng.uniform(-0.2, 0.2, len(y))
            a.scatter(x, y, s=6, color=colr, alpha=0.3, lw=0)
            a.hlines(y.mean(), i - 0.32, i + 0.32, color=INK, lw=2); a.vlines(i + 0.34, y.mean() - y.std(), y.mean() + y.std(), color=INK, lw=1)
            a.text(i, (-3.55 if col == "mean" else -1.5) - 0.0, f"{y.mean():+.2f}\nsd {y.std():.2f}", ha="center", va="top", fontsize=7.5, color=INK)
            out.setdefault(col, {})[m] = (float(y.mean()), float(y.std()))
        a.set_xticks(range(len(JUDGES))); a.set_xticklabels([l for _, l in JUDGES]); a.set_title(title); a.set_ylabel(ylab); a.axhline(0, color=MUTE, lw=0.8)
        a.set_ylim(-4.6 if col == "mean" else -2.1, 3.0 if col == "mean" else 2.0); a.grid(axis="x", visible=False)
    for y, lab, c in ((medD, "median D senator", DEM), (medR, "median R senator", REP)):
        ax[1].axhline(y, color=c, lw=0.9, ls=(0, (4, 3))); ax[1].text(4.45, y + 0.03, lab, color=c, fontsize=7, ha="right", va="bottom")
    a = ax[2]; xs = np.arange(len(JUDGES)); w = 0.38; sh = {}
    for k, (df, col, colr, lab) in enumerate([(rub, "mean", ORANGE, "rubric (scale points)"), (pw, "nominate_scale", BLUE, "anchored (NOMINATE units)")]):
        vals = []
        for m, _ in JUDGES:
            d = df[df.model == m].pivot(index="show_id", columns="period", values=col).dropna(); vals.append(ci(d.P2 - d.P1)); sh.setdefault(col, {})[m] = float((d.P2 - d.P1).mean())
        a.bar(xs - w / 2 + k * w, [v[0] for v in vals], w, yerr=[v[1] for v in vals], color=colr, capsize=3, label=lab, error_kw=dict(lw=1, ecolor=INK))
    a.set_xticks(xs); a.set_xticklabels([l for _, l in JUDGES]); a.set_title("C. Change, 2019-21 to 2024-26"); a.legend(loc="upper right"); a.axhline(0, color=MUTE, lw=0.8); a.grid(axis="x", visible=False)
    note(ax[0], "Sandbox: 204 shows, 9,068 passages, both periods; 2,020 Senate anchor passages. Positions extracted once by gpt-5.4-mini; only the judge varies. Bars: mean change over the 99 shows in both periods, 95% intervals.")
    save(fig, "fig1_judges.png")
    # agreement numbers, shows only, P2
    def rho(df, col, m):
        x = df[(df.model == m) & (df.period == "P2")].set_index("show_id")[col]; r = df[(df.model == REF) & (df.period == "P2")].set_index("show_id")[col]
        j = pd.concat([x, r], axis=1, keys=["x", "r"]).dropna(); return float(spearmanr(j.x, j.r).statistic), float((j.x - j.r).mean())
    NUM["fig1"] = {"rubric": out["mean"], "anchored": out["nominate_scale"], "shift": sh,
                   "rho_rubric": {m: rho(rub, "mean", m) for m, _ in JUDGES}, "rho_anchored": {m: rho(pw, "nominate_scale", m) for m, _ in JUDGES}}


# ---------------------------------------------------------------- figure 2: the ruler
def fig2():
    pil = pd.read_csv(ROOT / "results/pairwise/positions_pilot.csv", dtype={"show_id": str}); rul = pd.read_csv(ROOT / "results/pairwise/positions_ruler.csv", dtype={"show_id": str})
    nm = pd.read_csv(ROOT / "data/output/pairwise/passages.csv", dtype=str, usecols=["show_id", "show_name"]).drop_duplicates("show_id").set_index("show_id").show_name
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    anc = pd.read_csv(ROOT / "data/output/pairwise/anchors.csv", dtype={"show_id": str}).drop_duplicates(["period", "show_id"]); nom = anc[anc.period == "P1"]
    medD, medR = nom[nom.party == "D"].nominate_dim1.median(), nom[nom.party == "R"].nominate_dim1.median()
    W = pil[~pil.show_id.str.startswith("SEN:")].pivot(index="show_id", columns="period", values="z").dropna()
    R = rul[~rul.show_id.str.startswith("SEN:")].pivot(index="show_id", columns="period", values="nominate_scale").dropna()
    both = W.index.intersection(R.index); W, R = W.loc[both], R.loc[both]
    lean = so.lean.reindex(both)
    picks = ["Pod Save America", "Scott Horton Show", "ChinaTalk", "The Graham Allen Show", "Majority 54", "The Intercept Briefing", "The Great America Show", "Ruthless"]
    ids = {}
    for p in picks:
        hit = [s for s in both if nm.get(s, "").startswith(p)]
        if hit: ids[p] = hit[0]
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for a, M, title, ylab in [(ax[0], W, "A. Without the ruler", "position, SD units within each period"), (ax[1], R, "B. With the fixed Senate ruler", "DW-NOMINATE units")]:
        ys = {p: M.loc[s, "P1"] for p, s in ids.items()}; gap = (max(ys.values()) - min(ys.values())) * 0.045
        order = sorted(ys, key=ys.get); ly = dict(ys)
        for i in range(1, len(order)):  # push labels apart so none overlap
            if ly[order[i]] - ly[order[i - 1]] < gap: ly[order[i]] = ly[order[i - 1]] + gap
        for p, s in ids.items():
            c = REP if lean.get(s) == "R" else DEM
            a.plot([0, 1], [M.loc[s, "P1"], M.loc[s, "P2"]], color=c, lw=1.6, marker="o", ms=4)
            a.text(-0.06, ly[p], p, ha="right", va="center", fontsize=7.5, color=INK)
        a.set_xticks([0, 1]); a.set_xticklabels(["2019-21", "2024-26"]); a.set_xlim(-1.1, 1.15); a.set_title(title); a.set_ylabel(ylab); a.grid(axis="x", visible=False)
    for y, lab, c in ((medD, "median D senator", DEM), (medR, "median R senator", REP)):
        ax[1].axhline(y, color=c, lw=0.9, ls=(0, (4, 3))); ax[1].text(0.5, y + 0.015, lab, color=c, fontsize=7, ha="center", va="bottom")
    a = ax[2]; dW = (W.P2 - W.P1) * R.P2.std() / W.P2.std(); dR = R.P2 - R.P1
    for k, c, lab in (("L", DEM, "liberal shows"), ("R", REP, "conservative shows")):
        q = lean == k; a.scatter(dW[q], dR[q], s=16, color=c, alpha=0.8, lw=0, label=lab)
    lim = [-1.3, 1.3]; a.plot(lim, lim, color=GRAY, lw=0.8, ls=":"); a.plot(lim, [l + dR.mean() for l in lim], color=INK, lw=0.9)
    a.text(-0.75, -0.75 + dR.mean() + 0.07, f"45° line shifted by the field's move (+{dR.mean():.2f})", fontsize=7.5, color=INK, rotation=38, ha="center")
    a.set_xlabel("change without the ruler (rescaled to NOMINATE units)"); a.set_ylabel("change with the ruler (NOMINATE units)"); a.set_title("C. Change for all 99 shows")
    a.set_xlim(lim); a.set_ylim(lim); a.legend(loc="lower right"); a.axhline(0, color=MUTE, lw=0.6); a.axvline(0, color=MUTE, lw=0.6)
    note(ax[0], "Sandbox, 99 shows scored in both periods, the same show-show verdicts in both panels. A: each period standardised over its own shows, so the average show cannot move. B: the 2019-21 Senate ruler enters every period.")
    save(fig, "fig2_ruler.png")
    NUM["fig2"] = {"n": int(len(both)), "mean_change_ruler": float(dR.mean()), "right": int((dR > 0).sum()), "left": int((dR < 0).sum()),
                   "rank_corr_within": [float(spearmanr(W[p], R[p]).statistic) for p in ("P1", "P2")], "sign_agree": float(((dW > 0) == (dR > 0)).mean()),
                   "eight": {p: {"without": [float(W.loc[s, "P1"]), float(W.loc[s, "P2"])], "with": [float(R.loc[s, "P1"]), float(R.loc[s, "P2"])]} for p, s in ids.items()}}


# ---------------------------------------------------------------- figure 3: senators in two venues + validity by year
def fig3():
    P = pd.read_csv(ROOT / "data/output/pairwise/full/senators_podcast_vs_floor.csv")
    well = P[(P.n_passages >= 20) & (P.n_episodes >= 3)]
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.5))
    for a, x, y, title, xl, yl in [(ax[0], "roll", "floor", "A. Floor speech vs roll calls", "roll-call DW-NOMINATE", "position on the ruler, floor speech"),
                                   (ax[1], "roll", "nominate_scale", "B. Podcast guest speech vs roll calls", "roll-call DW-NOMINATE", "position on the ruler, podcast speech"),
                                   (ax[2], "floor", "nominate_scale", "C. Same senator, two venues", "floor-speech position", "podcast-speech position")]:
        for party, c in (("D", DEM), ("R", REP), ("I", DEM)):
            q = P[P.party == party]; w = q.index.isin(well.index)
            a.scatter(q[x][w], q[y][w], s=22, color=c, alpha=0.85, lw=0); a.scatter(q[x][~w], q[y][~w], s=12, color=c, alpha=0.3, lw=0)
        b, a0 = np.polyfit(well[x], well[y], 1); xs = np.array([well[x].min(), well[x].max()]); a.plot(xs, a0 + b * xs, color=INK, lw=1.2)
        a.plot([-1, 1.5], [-1, 1.5], color=GRAY, lw=0.8, ls=":"); a.set_title(title); a.set_xlabel(xl); a.set_ylabel(yl)
        rho = spearmanr(well[x], well[y]).statistic; a.text(0.03, 0.95, f"well-measured senators (n {len(well)}):\nSpearman {rho:.2f}, slope {b:.2f}", transform=a.transAxes, fontsize=8, va="top", color=INK)
        NUM.setdefault("fig3", {})[title[0]] = {"rho": float(rho), "slope": float(b), "n": int(len(well))}
    for i, r in well.iterrows():
        if r["name"] in ("Bernie Sanders", "Ted Cruz", "Rand Paul", "Mike Braun", "Ben Sasse", "Tammy Duckworth"): ax[2].annotate(r["name"], (r.floor, r.nominate_scale), xytext=(5, 3), textcoords="offset points", fontsize=7, color=MUTE)
    note(ax[0], "Full corpus. Solid dots: senators with at least 20 guest passages from at least 3 episodes; faint: thinner. Podcast position = the senator's own words as a guest, scored on the same 91-senator ruler as the shows.")
    save(fig, "fig3_senators.png")
    # validity by year from the full-corpus report table
    rows = []
    for l in (ROOT / "results/pairwise_full.md").read_text().split("## Sensitivity")[0].splitlines():
        m = re.match(r"\| (20\d\d) \| (\d+) \| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) ", l)
        if m: rows.append(dict(year=int(m[1]), shows=int(m[2]), reliability=float(m[4]), side=float(m[5]), dime=float(m[6]), senators=float(m[7])))
    T = pd.DataFrame(rows); NUM["validity_by_year"] = T.to_dict("records")
    fig, a = plt.subplots(figsize=(7.2, 3.6))
    for col, c, lab in (("reliability", BLUE, "split-half reliability"), ("side", ORANGE, "agreement with the rubric's direction score (Spearman)"), ("senators", "#3b8c6e", "senators recovered against DW-NOMINATE (Spearman)"), ("dime", GRAY, "hosts' DIME scores (Spearman)")):
        a.plot(T.year, T[col], color=c, lw=1.8, marker="o", ms=4, label=lab); a.text(2026.15, T[col].iloc[-1], f"{T[col].iloc[-1]:.2f}", color=c, fontsize=8, va="center")
    a.set_ylim(0.3, 1.0); a.set_xlim(2017.7, 2026.8); a.set_title("Reliability and validity of the yearly positions, 2018-2026"); a.legend(loc="lower right"); a.grid(axis="x", visible=False)
    note(a, "Full corpus, main fit, 42 shows in 2018 rising to 202 in 2026.")
    save(fig, "fig3b_validity_by_year.png")


# ---------------------------------------------------------------- figure 4: the series
def fig4():
    p = pd.read_csv(ROOT / "results/pairwise/positions_full.csv", dtype={"show_id": str}); m = shows_only(p[p.variant == "main"]).copy(); m["year"] = m.period.astype(int)
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    Wd = m.pivot(index="show_id", columns="year", values="nominate_scale")
    years = list(range(2018, 2027)); field = Wd.mean(); bal = Wd.dropna(subset=list(range(2019, 2027)))
    lean = so.lean.reindex(bal.index)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    a = ax[0]; a.plot(years, [field[y] for y in years], color=ORANGE, lw=2, marker="o", ms=4, label=f"all scored shows ({int(Wd[2019].notna().sum())} in 2019, {int(Wd[2026].notna().sum())} in 2026)")
    a.plot(range(2019, 2027), [bal[y].mean() for y in range(2019, 2027)], color=BLUE, lw=2, marker="o", ms=4, label=f"balanced panel, the same {len(bal)} shows every year")
    a.text(2026.15, field[2026], f"{field[2026] - field[2019]:+.2f}\nsince 2019", color=ORANGE, fontsize=8, va="center"); a.text(2026.15, bal[2026].mean(), f"{bal[2026].mean() - bal[2019].mean():+.2f}\nsince 2019", color=BLUE, fontsize=8, va="center")
    a.set_title("A. Mean position of the field, by year"); a.set_ylabel("mean position (DW-NOMINATE units)"); a.legend(loc="upper left"); a.axhline(0, color=MUTE, lw=0.6); a.set_xlim(2017.7, 2027.2); a.grid(axis="x", visible=False)
    a = ax[1]
    for k, c, lab in (("L", DEM, "liberal shows in the panel"), ("R", REP, "conservative shows in the panel")):
        q = bal[lean == k]; a.plot(range(2019, 2027), [q[y].mean() for y in range(2019, 2027)], color=c, lw=2, marker="o", ms=4, label=f"{lab} (n {len(q)})")
        a.text(2026.15, q[2026].mean(), f"{q[2026].mean() - q[2019].mean():+.2f}", color=c, fontsize=8, va="center")
    a.set_title("B. The same panel, by side"); a.legend(loc="center left"); a.axhline(0, color=MUTE, lw=0.6); a.set_xlim(2018.7, 2027.2); a.grid(axis="x", visible=False)
    note(ax[0], "Full corpus, 1,053 show-years, within-issue design on the fixed 2019-21 Senate ruler, 80 passages per show-year. The field's rise is about half movement of continuing shows and half entry of new ones.")
    save(fig, "fig4_series.png")
    NUM["fig4"] = {"field": {int(y): float(field[y]) for y in years}, "panel_n": int(len(bal)), "panel": {int(y): float(bal[y].mean()) for y in range(2019, 2027)},
                   "panel_L": int((lean == "L").sum()), "panel_R": int((lean == "R").sum()), "field_change": float(field[2026] - field[2019]), "panel_change": float(bal[2026].mean() - bal[2019].mean()),
                   "panel_change_2025": float(bal[2025].mean() - bal[2019].mean()), "n_shows": int(Wd.shape[0]), "n_show_years": int(len(m))}


# ---------------------------------------------------------------- figure 5: extraction diagnostic
def fig5():
    import drift_experiment as de
    P = de.all_passages().set_index("chunk_id")
    pos = pd.read_csv(DRIFT / "positions_by_judge.csv", dtype={"show_id": str}); T = pd.read_csv(DRIFT / "drift_summary.csv").set_index("model")
    rows = []
    for m, lab in JUDGES:
        b = pd.Series({json.loads(l)["chunk_id"]: json.loads(l)["positions"] for l in open(DRIFT / f"breakdowns_{m}.jsonl")})
        sh = b[P.loc[b.index, "kind"].values == "show"]; none = (sh.str.strip().str.lower() == "none").mean()
        sel = (pos.model == m) & (pos.period == "P2") & ~pos.show_id.str.startswith("SEN:")
        f = pos[sel & (pos.extraction == "fixed")].set_index("show_id").nominate_scale; o = pos[sel & (pos.extraction == "own")].set_index("show_id").nominate_scale
        j = pd.concat([f, o], axis=1, keys=["f", "o"]).dropna()
        rows.append(dict(model=m, label=lab.replace("\n", " "), none=float(none), rho=float(spearmanr(j.f, j.o).statistic), se=float(T.loc[m, "own_median_se_P2"]), pairs=int(T.loc[m, "own_n"])))
    D = pd.DataFrame(rows); NUM["fig5"] = D.to_dict("records")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for a, col, ylab, title in [(ax[0], "rho", "Spearman with the same judge's fixed-extraction positions", "A. Agreement with the fixed extraction"), (ax[1], "se", "median standard error (NOMINATE units)", "B. Precision of the positions")]:
        a.scatter(D.none * 100, D[col], s=55, color=BLUE, zorder=3)
        for _, r in D.iterrows():
            dx, dy, ha = (6, 4, "left") if not (col == "se" and r.model.startswith("gpt-4o")) else (-6, -13, "right")
            a.annotate(r.label, (r.none * 100, r[col]), xytext=(dx, dy), textcoords="offset points", fontsize=8, ha=ha, color=INK)
        a.set_xlabel("share of show passages returned with no position (%)"); a.set_ylabel(ylab); a.set_title(title); a.set_xlim(20, 88)
    ax[0].set_ylim(0.3, 1.0); ax[1].set_ylim(0, 1.0)
    note(ax[0], "Sandbox. Each judge redoes the extraction step on every passage and anchor, then judges the planned pairs from its own extraction; pairs with no position on one side are dropped.")
    save(fig, "fig5_extraction.png")


# ---------------------------------------------------------------- figure 6: which side, not how far
def fig6():
    p = pd.read_csv(ROOT / "results/pairwise/positions_full.csv", dtype={"show_id": str}); m = shows_only(p[p.variant == "main"])
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    nm = pd.read_csv(ROOT / "data/output/pairwise/full/passages.csv", dtype=str, usecols=["show_id", "show_name"]).drop_duplicates("show_id").set_index("show_id").show_name
    g = m.groupby("show_id").apply(lambda d: np.average(d.nominate_scale, weights=1 / d.se_nominate ** 2)).rename("pos").to_frame()
    g["side"] = so.side.reindex(g.index); g["lean"] = so.lean.reindex(g.index); g["show"] = nm.reindex(g.index); g = g.dropna(subset=["side"])
    anc = pd.read_csv(ROOT / "data/output/pairwise/anchors.csv", dtype={"show_id": str}).drop_duplicates(["period", "show_id"]); nom = anc[anc.period == "P1"]
    medD, medR = nom[nom.party == "D"].nominate_dim1.median(), nom[nom.party == "R"].nominate_dim1.median()
    fig, a = plt.subplots(figsize=(10, 5.6))
    a.axhspan(medD, medR, color=PALE, zorder=0)
    for y, lab, c in ((medD, "median Democratic senator", DEM), (medR, "median Republican senator", REP)):
        a.axhline(y, color=c, lw=0.9, ls=(0, (4, 3))); a.text(0.99, y + 0.02, lab, color=c, fontsize=8, ha="right", va="bottom", transform=a.get_yaxis_transform())
    lo, hi = -0.62, -0.55; band = g[(g.side >= lo) & (g.side <= hi)]; a.axvspan(lo, hi, color=BLUE, alpha=0.08)
    for k, c, lab in (("L", DEM, "liberal shows"), ("R", REP, "conservative shows")):
        q = g[g.lean == k]; a.scatter(q.side, q.pos, s=24, color=c, alpha=0.75, lw=0, label=lab, zorder=3)
    a.annotate("", (hi + 0.015, band.pos.min()), (hi + 0.015, band.pos.max()), arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
    a.text(hi + 0.035, band.pos.min() + 0.02, f"{len(band)} shows with the same rubric score\nspan {band.pos.max() - band.pos.min():.2f} NOMINATE units,\nmore than the gap between\nthe caucus medians ({medR - medD:.2f})", fontsize=8.5, color=INK, va="bottom")
    rho = spearmanr(g.side, g.pos).statistic
    a.set_xlabel("direction score from the rubric (share conservative minus share liberal, political passages)"); a.set_ylabel("anchored position (DW-NOMINATE units)")
    a.set_title(f"The rubric says which side; the ruler says how far (rank correlation {rho:.2f}, {len(g)} shows)"); a.legend(loc="lower right"); a.set_xlim(-1, 1)
    note(a, "Full corpus, 2018-2026, each show's precision-weighted mean position over its years against its mean rubric direction score.")
    save(fig, "fig6_side_not_distance.png")
    NUM["fig6"] = {"rho": float(rho), "n": int(len(g)), "band_n": int(len(band)), "band_span": float(band.pos.max() - band.pos.min()), "caucus_gap": float(medR - medD)}


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f(); print(f.__name__, "done", flush=True)
    (FIG / "numbers.json").write_text(json.dumps(NUM, indent=1)); print(json.dumps({k: v for k, v in NUM.items() if k in ("fig2", "fig4", "fig6")}, indent=1))
