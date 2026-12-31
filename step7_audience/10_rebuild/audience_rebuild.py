"""Part 2 of the December 2026 rebuild: the audience models with the rebuilt exposures side by side.

Frame: the maximal consistent match of both waves (data/external/kettering/y1_match_maximal.csv, y2/y2_match_maximal.csv;
pooled 1,247 listeners / 64 shows), year indicator, cluster = show, CR2 and wild-bootstrap p; survey preparation,
controls and the estimator are those of step7_audience/9_education_probes/edu_consequences.py (its header is executed),
i.e. party dummies, political attention, age, the listener's share of right-leaning shows and the year indicator. Exposures:
the frozen mfte_z and the rebuilt all-speech, host-only and monologue measures (plus listener-directed address when
Part 1e builds it). Nothing frozen is rewritten; outputs go to data/output/rebuild/audience_*.{md,csv}.

    .venv/bin/python step7_audience/10_rebuild/audience_rebuild.py [--B 2000]
"""
import argparse, re, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.argv, _argv = ["x"], sys.argv
exec(open(ROOT / "step7_audience/9_education_probes/edu_consequences.py").read().split("a_edu=fit(")[0])   # K1, K2, prep, fit, coef_of, X (frozen show table), mu, sd
sys.argv = _argv
ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); ap.add_argument("--B-sub", type=int, default=600); a = ap.parse_args()
IN = ROOT / "step7_audience/inputs/rebuild"; REB = ROOT / "data/output/rebuild"
LETTERS = "1730358737"   # Letters from an American (Heather Cox Richardson's newsletter read aloud)

# ---------------------------------------------------------------- exposures
EXPO = {"frozen": X[["show_id", "mfte_z"]].rename(columns={"mfte_z": "x_frozen"})}
for m, col in [("full", "x_full"), ("host", "x_host"), ("monologue", "x_mono"), ("listener", "x_listener")]:
    f = IN / (f"mfte_show_scores_{m}.csv" if m != "listener" else "listener_directed_show_scores.csv")
    if f.exists():
        EXPO[m] = pd.read_csv(f, dtype={"show_id": str})[["show_id", "mfte_z" if m != "listener" else "listener_z"]].rename(columns={"mfte_z": col, "listener_z": col})
XCOLS = [v.columns[1] for v in EXPO.values()]
SHOW = X[["show_id", "show", "inten", "lean"]].copy()
for v in EXPO.values():
    SHOW = SHOW.merge(v, on="show_id", how="left")
SHOW["inten_z"] = (SHOW.inten - mu) / sd; SHOW["right"] = (SHOW.lean == "R").astype(float)
# command classes on host and monologue text (Part 3), when present
CLS = {}
for m in ("host", "monologue"):
    f = IN / f"mfte_imperative_show_scores_{m}.csv"
    if f.exists():
        CLS[m] = pd.read_csv(f, dtype={"show_id": str})


def build(K, pairs, year):
    p = pairs.merge(SHOW, on="show_id", how="inner")
    prim = p.sort_values("show_id").groupby("resp").first().reset_index()[["resp", "show_id"]]
    agg = {c: (c, "mean") for c in XCOLS}; agg.update(inten_z=("inten_z", "mean"), share_right=("right", "mean"))
    R = p.groupby("resp").agg(**agg).reset_index().merge(prim, on="resp").merge(K, on="resp"); R["year"] = year
    return R


P1 = pd.read_csv(ROOT / "data/external/kettering/y1_match_maximal.csv", dtype={"show_id": str}); P2 = pd.read_csv(ROOT / "data/external/kettering/y2/y2_match_maximal.csv", dtype={"show_id": str})
R1 = build(K1, P1, 1); R2 = build(K2, P2, 2); R2["resp"] += 10 ** 6; R = pd.concat([R1, R2], ignore_index=True)
print(f"pooled {len(R)} listeners / {R.show_id.nunique()} shows; exposures {XCOLS}; coverage: " + ", ".join(f"{c} {R[c].notna().sum()} listeners / {R.loc[R[c].notna(), 'show_id'].nunique()} shows" for c in XCOLS), flush=True)
# Richardson sensitivity: respondents who name Heather Cox Richardson and are matched to no other show, folded into Letters
def richardson(K, pairs):
    src = K[["Q17_1", "Q17_2", "Q17_3"]].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    hcr = K.loc[src.str.contains(r"heather cox richardson|heather richardson|cox richardson|letters from an american", regex=True), "resp"]
    extra = pd.DataFrame({"resp": [r for r in hcr if r not in set(pairs.resp)], "verbatim": "heather cox richardson", "show_id": LETTERS})
    return pd.concat([pairs, extra], ignore_index=True), len(extra)
P1r, n1 = richardson(K1, P1); P2r, n2 = richardson(K2, P2)
Rr = pd.concat([build(K1, P1r, 1), build(K2, P2r, 2).assign(resp=lambda d: d.resp + 10 ** 6)], ignore_index=True)
print(f"Richardson sensitivity adds {n1} + {n2} readers to Letters; Letters scored on: " + ", ".join(c for c in XCOLS if SHOW.loc[SHOW.show_id == LETTERS, c].notna().any()), flush=True)

ROWS = []
_fit_header = fit


def fit(d, y, x, extra=(), B=None):
    """edu_consequences estimator; like the pre-registered Year 2 script, education is a control for every outcome but education"""
    extra = tuple(extra) + (("edu_z",) if y != "edu_z" else ())
    return _fit_header(d, y, x, extra, B=B if B is not None else a.B)


def rec(block, outcome, spec, x, d, extra=(), B=None, note=""):
    r = fit(d, outcome, x, extra, B=B or a.B)
    ROWS.append(dict(block=block, outcome=outcome, spec=spec, exposure=x, b=r["b"], p2=r.get("p2"), pw=r.get("pw"), N=r["N"], G=r["G"], note=note)); return r


def cell(r):
    return "n/a" if pd.isna(r["b"]) else f"{r['b']:+.3f} ({r['p2']:.2f}/{r['pw']:.2f})"


def table(block, outcome, specs, d, B=None, note=""):
    """one row per spec, one column per exposure"""
    hdr = "| spec | " + " | ".join(XCOLS) + " |"; out = [hdr, "|" + "---|" * (len(XCOLS) + 1)]
    NGs = {}
    for spec, fn in specs:
        cells = []
        for x in XCOLS:
            dd = d.dropna(subset=[x]);
            if dd.show_id.nunique() < 8: cells.append("n/a"); continue
            r = fn(dd, x); cells.append(cell(r)); NGs.setdefault(x, f"{r['N']} / {r['G']}")
            ROWS.append(dict(block=block, outcome=outcome, spec=spec, exposure=x, b=r["b"], p2=r.get("p2"), pw=r.get("pw"), N=r["N"], G=r["G"], note=note))
        out.append(f"| {spec} | " + " | ".join(cells) + " |")
    out.append("| listeners / shows | " + " | ".join(NGs.get(x, "") for x in XCOLS) + " |")
    return out


L = ["# Part 2. Audience models with the rebuilt exposures (pooled maximal match, two waves)", "",
     f"Listeners {len(R)}, shows {R.show_id.nunique()}; b per SD of exposure with CR2 p / wild-bootstrap p (two-sided). Controls: party, attention, age, share of right-leaning shows named, year. "
     f"Exposure coverage differs: a listener enters a column only if every show they name is scored on that measure.", ""]
B = a.B
t0 = time.time()
for outcome, lab in [("edu_z", "Education (SD of the survey)"), ("elec_z", "Election distrust composite"), ("cyn4_z", "Cynicism composite (4 items)")]:
    L += [f"## {lab}", ""]
    L += table(lab, outcome, [("exposure alone", lambda d, x: fit(d, outcome, x, (), B=B)), ("exposure | one-sidedness", lambda d, x: fit(d, outcome, x, ("inten_z",), B=B)),
                              ("one-sidedness | exposure", lambda d, x: fit(d.assign(xx=d[x]), outcome, "inten_z", ("xx",), B=B))], R)
    L += ["", "By year (exposure | one-sidedness; alone in brackets):", ""]
    L += table(lab + " by year", outcome, [("Year 1", lambda d, x: fit(d[d.year == 1], outcome, x, ("inten_z",), B=a.B_sub)), ("Year 2", lambda d, x: fit(d[d.year == 2], outcome, x, ("inten_z",), B=a.B_sub)),
                                            ("Year 1, alone", lambda d, x: fit(d[d.year == 1], outcome, x, (), B=a.B_sub)), ("Year 2, alone", lambda d, x: fit(d[d.year == 2], outcome, x, (), B=a.B_sub))], R)
    L.append(""); print(f"{lab} done {time.time()-t0:.0f}s", flush=True)

# leave-one-show-out, Richardson, threshold shape, tercile benchmark: education only
L += ["## Education: robustness", "", "| check | " + " | ".join(XCOLS) + " |", "|" + "---|" * (len(XCOLS) + 1)]
def loso(d, x, extra):
    bs = []; ps = []
    for s in d.show_id.unique():
        r = fit(d[d.show_id != s], "edu_z", x, extra, B=2); bs.append(r["b"]); ps.append(r["p2"])
    return f"[{min(bs):+.3f}, {max(bs):+.3f}], CR2 p<.05 in {sum(p < .05 for p in ps)}/{len(bs)}"
L.append("| leave-one-show-out range, net of one-sidedness | " + " | ".join(loso(R.dropna(subset=[x]), x, ("inten_z",)) for x in XCOLS) + " |")
L.append("| + Richardson readers folded into Letters, alone | " + " | ".join(cell(fit(Rr.dropna(subset=[x]), "edu_z", x, (), B=a.B_sub)) for x in XCOLS) + " |")
L.append("| + Richardson readers folded into Letters, net | " + " | ".join(cell(fit(Rr.dropna(subset=[x]), "edu_z", x, ("inten_z",), B=a.B_sub)) for x in XCOLS) + " |")
for lab, fn in [("excluding the lowest-exposure third of listeners, net", lambda d, x: d[d[x] > d[x].quantile(1 / 3)]), ("excluding the lowest fifth, net", lambda d, x: d[d[x] > d[x].quantile(.2)]),
                ("lowest two-thirds only, net", lambda d, x: d[d[x] <= d[x].quantile(2 / 3)])]:
    L.append(f"| {lab} | " + " | ".join(cell(fit(fn(R.dropna(subset=[x]), x), "edu_z", x, ("inten_z",), B=a.B_sub)) for x in XCOLS) + " |")
L += ["", "### Education by quintile of exposure (listener level; mean education 1-8, share BA+)", "", "| quintile | " + " | ".join(XCOLS) + " |", "|" + "---|" * (len(XCOLS) + 1)]
Q = {}
for x in XCOLS:
    d = R.dropna(subset=[x, "edu"]); d = d.assign(q=pd.qcut(d[x], 5, labels=False, duplicates="drop") + 1)
    Q[x] = d.groupby("q").agg(edu=("edu", "mean"), ba=("edu", lambda s: (s >= 6).mean()), n=("edu", "size"))
for q in range(1, 6):
    L.append(f"| {q} (low) |" if q == 1 else f"| {q} |" if q < 5 else f"| {q} (high) |" + "")
    L[-1] = L[-1] + " " + " | ".join(f"{Q[x].loc[q, 'edu']:.2f} (BA+ {Q[x].loc[q, 'ba']:.0%}, n {Q[x].loc[q, 'n']})" if q in Q[x].index else "n/a" for x in XCOLS) + " |"
L += ["", "### Tercile benchmark (listener level): education in the low versus high exposure tercile, against the Democrat-Republican gap in the full surveys", ""]
KK = pd.concat([K1.assign(year=1), K2.assign(year=2)]); dem, rep = KK[KK.pid.isin(["D", "leanD"])], KK[KK.pid.isin(["R", "leanR"])]
L.append(f"full surveys: BA+ Democrats {(dem.edu >= 6).mean():.0%} vs Republicans {(rep.edu >= 6).mean():.0%}; mean education gap {(dem.edu.mean() - rep.edu.mean()) / KK.edu.std():+.2f} SD of the survey population")
for x in XCOLS:
    d = R.dropna(subset=[x, "edu"]); lo, hi = d[d[x] <= d[x].quantile(1 / 3)], d[d[x] >= d[x].quantile(2 / 3)]
    L.append(f"- {x}: low tercile mean education {lo.edu.mean():.2f} (BA+ {(lo.edu >= 6).mean():.0%}) vs high {hi.edu.mean():.2f} (BA+ {(hi.edu >= 6).mean():.0%}); gap {(lo.edu.mean() - hi.edu.mean()) / KK.edu.std():.2f} SD; "
             f"terciles {hi[x].mean() - lo[x].mean():.2f} SD of exposure apart")
# command classes on host and monologue text
if CLS:
    L += ["", "## Command classes (Biber 2006 verb categories of the imperatives) on host-only and monologue text: education net of one-sidedness", "",
          "Compare results/imperative_classes_audience.log (all speech, frozen). b (CR2 p / wild p); pooled | Year 1 | Year 2.", ""]
    for m, C in CLS.items():
        zc = [c for c in C.columns if c.endswith("_z")]
        SH = SHOW[["show_id", "inten_z", "right"]].merge(C[["show_id"] + zc], on="show_id")
        def build_c(K, pairs, year):
            p = pairs.merge(SH, on="show_id"); prim = p.sort_values("show_id").groupby("resp").first().reset_index()[["resp", "show_id"]]
            agg = {c: (c, "mean") for c in zc}; agg.update(inten_z=("inten_z", "mean"), share_right=("right", "mean"))
            d = p.groupby("resp").agg(**agg).reset_index().merge(prim, on="resp").merge(K, on="resp"); d["year"] = year; return d
        Rc = pd.concat([build_c(K1, P1, 1), build_c(K2, P2, 2).assign(resp=lambda d: d.resp + 10 ** 6)], ignore_index=True)
        L += [f"### {m} text ({len(Rc)} listeners / {Rc.show_id.nunique()} shows)", "", "| class | pooled | Year 1 | Year 2 |", "|---|---|---|---|"]
        for c in zc:
            cells = [cell(fit(d, "edu_z", c, ("inten_z",), B=a.B_sub)) for d in (Rc, Rc[Rc.year == 1], Rc[Rc.year == 2])]
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append("")
(REB / "audience_tables.md").write_text("\n".join(L) + "\n"); pd.DataFrame(ROWS).to_csv(REB / "audience_rows.csv", index=False)
print("\n".join(L)); print(f"total {time.time()-t0:.0f}s")
