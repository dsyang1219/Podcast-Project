"""Exploratory item scan with the rebuilt exposures (December 2026).

Every survey item in edu_consequences.ITEMS (37 identically worded items pooled over both waves, 17 Year 1 only items,
plus the two composites and the news-source counts) regressed on each exposure (frozen all-speech, full-corpus
all-speech, host-only, listener-directed), three specifications: alone; net of one-sidedness; net of one-sidedness
and listener education. Controls and estimator as in the paper (party, attention, age, share of right-leaning
shows, year; CR2 and wild-bootstrap p, cluster = show). BH within each exposure x specification. Year splits for the
net-of-one-sidedness specification. Exploratory: not pre-registered; reported whole.

    .venv/bin/python step7_audience/10_rebuild/item_scan_rebuild.py [--B 600] [--B-year 300]
Outputs data/output/rebuild/item_scan_rebuild.csv and .md
"""
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.argv, _argv = ["x"], sys.argv
exec(open(ROOT / "step7_audience/9_education_probes/edu_consequences.py").read().split("a_edu=fit(")[0])   # ITEMS, K1, K2, fit, X, mu, sd
sys.argv = _argv
ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=600); ap.add_argument("--B-year", type=int, default=300); a = ap.parse_args()
IN = ROOT / "step7_audience/inputs/rebuild"; REB = ROOT / "data/output/rebuild"

EXPO = {"frozen": X[["show_id", "mfte_z"]].rename(columns={"mfte_z": "x_frozen"})}
for m, col in [("full", "x_full"), ("host", "x_host"), ("listener", "x_listener")]:
    f = IN / (f"mfte_show_scores_{m}.csv" if m != "listener" else "listener_directed_show_scores.csv")
    EXPO[m] = pd.read_csv(f, dtype={"show_id": str})[["show_id", "mfte_z" if m != "listener" else "listener_z"]].rename(columns={"mfte_z": col, "listener_z": col})
XCOLS = [v.columns[1] for v in EXPO.values()]
NAMES = {"x_frozen": "frozen all-speech (paper)", "x_full": "all speech, full corpus", "x_host": "host only", "x_listener": "listener-directed"}
SHOW = X[["show_id", "show", "inten", "lean"]].copy()
for v in EXPO.values():
    SHOW = SHOW.merge(v, on="show_id", how="left")
SHOW["inten_z"] = (SHOW.inten - mu) / sd; SHOW["right"] = (SHOW.lean == "R").astype(float)

def build(K, pairs, year):
    p = pairs.merge(SHOW, on="show_id", how="inner")
    prim = p.sort_values("show_id").groupby("resp").first().reset_index()[["resp", "show_id"]]
    agg = {c: (c, "mean") for c in XCOLS}; agg.update(inten_z=("inten_z", "mean"), share_right=("right", "mean"))
    R = p.groupby("resp").agg(**agg).reset_index().merge(prim, on="resp").merge(K, on="resp"); R["year"] = year
    return R

P1 = pd.read_csv(ROOT / "data/external/kettering/y1_match_maximal.csv", dtype={"show_id": str}); P2 = pd.read_csv(ROOT / "data/external/kettering/y2/y2_match_maximal.csv", dtype={"show_id": str})
R1 = build(K1, P1, 1); R2 = build(K2, P2, 2); R2["resp"] += 10 ** 6; R = pd.concat([R1, R2], ignore_index=True)
print(f"pooled {len(R)} listeners / {R.show_id.nunique()} shows", flush=True)

SPECS = {"alone": (), "net of one-sidedness": ("inten_z",), "net of one-sidedness + education": ("inten_z", "edu_z")}
rows = []; t0 = time.time()
for q, label in ITEMS.items():
    y = q + "_z"; y1only = "(Y1)" in label
    d = R[R.year == 1] if y1only else R
    if y not in d or d[y].notna().sum() < 100:
        continue
    for x in XCOLS:
        for spec, extra in SPECS.items():
            ex = tuple(e for e in extra if e != "edu_z" or y != "edu_z")
            r = fit(d, y, x, ex, B=a.B)
            rows.append(dict(item=q, label=label, exposure=x, spec=spec, b=r["b"], p2=r["p2"], pw=r["pw"], N=r["N"], G=r["G"]))
        if not y1only:
            for yr in (1, 2):
                r = fit(d[d.year == yr], y, x, ("inten_z",), B=a.B_year)
                rows.append(dict(item=q, label=label, exposure=x, spec=f"net of one-sidedness, Year {yr}", b=r["b"], p2=r["p2"], pw=r["pw"], N=r["N"], G=r["G"]))
    print(f"  {q:<10} {label[:38]:<38} done  {time.time()-t0:6.0f}s", flush=True)

T = pd.DataFrame(rows)
T["q"] = np.nan
for (x, s), g in T.groupby(["exposure", "spec"]):
    if s.startswith("net of one-sidedness, Year"): continue
    ok = g.p2.notna()
    T.loc[g.index[ok], "q"] = multipletests(g.p2[ok], method="fdr_bh")[1]
T.to_csv(REB / "item_scan_rebuild.csv", index=False)

def cell(r):
    if r is None or pd.isna(r.b): return "—"
    s = f"{r.b:+.2f} ({r.p2:.2f}/{r.pw:.2f})"
    if not pd.isna(r.q) and r.q < .10: s = "**" + s + "**"
    return s

L = ["# Exploratory item scan with the rebuilt exposures", "",
     f"Pooled maximal match, {len(R)} listeners / {R.show_id.nunique()} shows (Year 1 only items on the {len(R1)} Year 1 listeners). Outcome z-scored on the survey; slope per SD of exposure; CR2 p / wild p; cluster = show. Controls: party, attention, age, share of right-leaning shows, year. BH q within each exposure x specification over the {T.item.nunique()} items; **bold** = q < .10. Not pre-registered.", ""]
hits = T[(T.q < .10)]
L += ["## Items at BH q < .10, any exposure, any specification", ""]
if hits.empty:
    L.append("None.")
else:
    L += ["| item | exposure | specification | b (CR2 p / wild p) | q | N / shows |", "|---|---|---|---|---|---|"]
    for r in hits.sort_values(["exposure", "spec", "p2"]).itertuples():
        L.append(f"| {r.label} | {NAMES[r.exposure]} | {r.spec} | {r.b:+.3f} ({r.p2:.3f}/{r.pw:.3f}) | {r.q:.2f} | {r.N} / {r.G} |")
L.append("")
for spec in SPECS:
    L += [f"## {spec[0].upper()+spec[1:]}: every item by exposure", "", "| item | " + " | ".join(NAMES[x] for x in XCOLS) + " |", "|---|" + "---|" * len(XCOLS)]
    sub = T[T.spec == spec]
    order = sub[sub.exposure == "x_listener"].sort_values("p2").item.tolist()
    for q in order:
        g = sub[sub.item == q].set_index("exposure")
        L.append(f"| {ITEMS[q]} | " + " | ".join(cell(g.loc[x]) if x in g.index else "—" for x in XCOLS) + " |")
    L.append("")
L += ["## Year splits (net of one-sidedness), pooled items with raw p < .05 in either year for the listener-directed exposure", "", "| item | exposure | Year 1 | Year 2 |", "|---|---|---|---|"]
ys = T[T.spec.str.startswith("net of one-sidedness, Year")]
cand = ys[(ys.exposure == "x_listener") & (ys.p2 < .05)].item.unique()
for q in cand:
    for x in XCOLS:
        g = ys[(ys.item == q) & (ys.exposure == x)].set_index("spec")
        y1 = g.loc["net of one-sidedness, Year 1"] if "net of one-sidedness, Year 1" in g.index else None
        y2 = g.loc["net of one-sidedness, Year 2"] if "net of one-sidedness, Year 2" in g.index else None
        f = lambda r: "—" if r is None or pd.isna(r.b) else f"{r.b:+.2f} ({r.p2:.2f}/{r.pw:.2f}, n {r.N})"
        L.append(f"| {ITEMS[q]} | {NAMES[x]} | {f(y1)} | {f(y2)} |")
(REB / "item_scan_rebuild.md").write_text("\n".join(L) + "\n")
print(f"wrote {REB/'item_scan_rebuild.md'}; {len(T)} fits in {time.time()-t0:.0f}s; hits {len(hits)}")
