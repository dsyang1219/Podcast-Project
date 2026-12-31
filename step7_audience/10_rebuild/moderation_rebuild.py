"""Exploratory moderation tests with the rebuilt exposures (December 2026). Not pre-registered; reported whole.

(A) Amplifier: address x one-sidedness on election distrust, cynicism and every pooled item (BH over items), with the
    address slope within one-sidedness terciles of listeners.
(B) Who the address slope on election distrust and cynicism depends on: party, attention, age, education, share of
    right-leaning shows, number of matched shows, year (the Scan D set that the pooled frame can reproduce).
(C) Address x listener education on every pooled item (BH), with simple slopes by education group for the hits.
Frame, controls and estimator as item_scan_rebuild.py (its header is executed). CR2 p / wild p, cluster = show.

    .venv/bin/python step7_audience/10_rebuild/moderation_rebuild.py [--B 600]
Outputs data/output/rebuild/moderation_rebuild.csv and .md
"""
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.argv, _argv = ["x"], sys.argv
exec(open(ROOT / "step7_audience/10_rebuild/item_scan_rebuild.py").read().split("SPECS = ")[0])   # R, R1, R2, XCOLS, NAMES, ITEMS, fit, SHOW, P1, P2, cr_all
sys.argv = _argv
ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=600); a = ap.parse_args()
REB = ROOT / "data/output/rebuild"
XC = ["x_frozen", "x_full", "x_host", "x_listener"]

# number of matched in-frame shows per respondent
ns = pd.concat([P1.merge(SHOW[["show_id"]]).groupby("resp").show_id.nunique(),
                P2.merge(SHOW[["show_id"]]).groupby("resp").show_id.nunique().rename(index=lambda r: r + 10 ** 6)])
R["multi"] = (R.resp.map(ns) > 1).astype(float)
R["isR"] = R.pid.isin(["R", "leanR"]).astype(float); R["isD"] = R.pid.isin(["D", "leanD"]).astype(float)
R["year2"] = (R.year == 2).astype(float)
POOLED = [q for q in ITEMS if "(Y1)" not in ITEMS[q] and q + "_z" in R and R[q + "_z"].notna().sum() >= 100]


def fit_coef(d, y, x, target, extra=(), B=None):
    """paper's design (party, attention, age, share_right, year, + extra), coefficient of `target` with CR2 / wild p"""
    B = B or a.B
    d = d.dropna(subset=[y, x] + list(extra))
    Xm = pd.get_dummies(d.pid, prefix="pid", drop_first=True).astype(float)
    if y != "Q19_z": Xm["attn"] = d.attn
    if y != "age": Xm["age"] = d.age
    if d.share_right.nunique() > 1: Xm["share_right"] = d.share_right
    if d.year.nunique() > 1: Xm["year2"] = d.year2
    for c in extra: Xm[c] = d[c]
    Xm = pd.concat([pd.Series(1.0, index=d.index, name="const"), Xm], axis=1); Xm["x"] = d[x]
    Xm = Xm.loc[:, ~Xm.columns.duplicated()]
    m = pd.concat([Xm, d[[y, "show_id"]]], axis=1).dropna()
    if len(m) < 60 or m.show_id.nunique() < 8: return dict(b=np.nan, p2=np.nan, pw=np.nan, N=len(m), G=m.show_id.nunique())
    r = cr_all(m[y].values, m[Xm.columns].values, m.show_id.values, list(Xm.columns).index(target), B=B); r["N"] = len(m); r["G"] = m.show_id.nunique(); return r


rows = []; t0 = time.time()
def rec(block, outcome, x, term, r, note=""):
    rows.append(dict(block=block, outcome=outcome, label=ITEMS.get(outcome.replace("_z", ""), outcome), exposure=x, term=term, b=r["b"], p2=r["p2"], pw=r["pw"], N=r["N"], G=r["G"], note=note))

# ---------------------------------------------------------------- (A) amplifier
for x in XC:
    d = R.dropna(subset=[x]).copy(); d["xz"] = (d[x] - d[x].mean()) / d[x].std(); d["inter"] = d.xz * d.inten_z
    for q in POOLED:
        y = q + "_z"; ex = ("inten_z", "inter") + (("edu_z",) if y != "edu_z" else ())
        rec("A interaction", y, x, "address x one-sidedness", fit_coef(d, y, "xz", "inter", ex))
    for y in ("elec_z", "cyn4_z"):
        for yr in (1, 2):
            ex = ("inten_z", "inter", "edu_z")
            rec("A interaction by year", y, x, f"address x one-sidedness, Year {yr}", fit_coef(d[d.year == yr], y, "xz", "inter", ex, B=300))
        d["tercile"] = pd.qcut(d.inten_z.rank(method="first"), 3, labels=["low", "mid", "high"])
        for t in ("low", "mid", "high"):
            rec("A simple slopes", y, x, f"address within {t} one-sidedness tercile", fit_coef(d[d.tercile == t], y, "xz", "x", ("inten_z", "edu_z"), B=300))
    print(f"  (A) {x} done {time.time()-t0:5.0f}s", flush=True)

# ---------------------------------------------------------------- (B) moderators
MODS = {"isR": "Republican or leaner", "isD": "Democrat or leaner", "attn": "political attention", "age": "age", "edu_z": "education", "share_right": "share of right-leaning shows", "multi": "matched to more than one show", "year2": "Year 2"}
for x in XC:
    d = R.dropna(subset=[x]).copy(); d["xz"] = (d[x] - d[x].mean()) / d[x].std()
    for y in ("elec_z", "cyn4_z"):
        for mod, lab in MODS.items():
            dd = d.dropna(subset=[mod]).copy()
            if dd[mod].std() == 0: continue
            dd["modz"] = (dd[mod] - dd[mod].mean()) / dd[mod].std(); dd["inter"] = dd.xz * dd.modz
            ex = ("inten_z", "modz", "inter") + (("edu_z",) if mod != "edu_z" else ())
            rec("B moderators", y, x, f"address x {lab}", fit_coef(dd, y, "xz", "inter", ex, B=400))
    print(f"  (B) {x} done {time.time()-t0:5.0f}s", flush=True)

# ---------------------------------------------------------------- (C) education moderation on every item
for x in XC:
    d = R.dropna(subset=[x, "edu_z"]).copy(); d["xz"] = (d[x] - d[x].mean()) / d[x].std(); d["inter"] = d.xz * d.edu_z
    for q in POOLED:
        y = q + "_z"
        if y == "edu_z": continue
        rec("C education interaction", y, x, "address x education", fit_coef(d, y, "xz", "inter", ("inten_z", "edu_z", "inter")))
    print(f"  (C) {x} done {time.time()-t0:5.0f}s", flush=True)

T = pd.DataFrame(rows); T["q"] = np.nan
for (b, x), g in T[T.block.isin(["A interaction", "C education interaction"])].groupby(["block", "exposure"]):
    ok = g.p2.notna(); T.loc[g.index[ok], "q"] = multipletests(g.p2[ok], method="fdr_bh")[1]
# simple slopes by education group for (C) hits (raw p < .05 on the listener-directed or host exposure)
hitsC = T[(T.block == "C education interaction") & (T.exposure.isin(["x_host", "x_listener"])) & (T.p2 < .05)].outcome.unique()
for y in hitsC:
    for x in ("x_host", "x_listener"):
        d = R.dropna(subset=[x]).copy(); d["xz"] = (d[x] - d[x].mean()) / d[x].std()
        for g in ("HS or less", "some college", "BA+"):
            rec("C simple slopes", y, x, f"address within {g}", fit_coef(d[d.edu_grp == g], y, "xz", "x", ("inten_z",), B=300))
T = pd.DataFrame(rows + []) if False else pd.concat([T, pd.DataFrame(rows[len(T):])], ignore_index=True)
T.to_csv(REB / "moderation_rebuild.csv", index=False)

f = lambda r: "—" if pd.isna(r.b) else (f"**{r.b:+.3f} ({r.p2:.2f}/{r.pw:.2f})**" if (not pd.isna(r.q) and r.q < .10) else f"{r.b:+.3f} ({r.p2:.2f}/{r.pw:.2f})")
L = ["# Exploratory moderation tests with the rebuilt exposures", "",
     f"Pooled maximal match, {len(R)} listeners / {R.show_id.nunique()} shows. Address z-scored across listeners; one-sidedness and education z-scored; interaction = product. Controls: party, attention, age, share of right-leaning shows, year, one-sidedness, education (except where education is the outcome or the moderator). CR2 p / wild p, cluster = show; BH q within block x exposure over items; **bold** = q < .10. Not pre-registered.", ""]
L += ["## (A) Does address amplify one-sidedness? Interaction on election distrust and cynicism", "", "| outcome | term | " + " | ".join(NAMES[x] for x in XC) + " |", "|---|---|" + "---|" * len(XC)]
for y in ("elec_z", "cyn4_z"):
    for blk, terms in (("A interaction", ["address x one-sidedness"]), ("A interaction by year", ["address x one-sidedness, Year 1", "address x one-sidedness, Year 2"]), ("A simple slopes", [f"address within {t} one-sidedness tercile" for t in ("low", "mid", "high")])):
        for term in terms:
            g = T[(T.block == blk) & (T.outcome == y) & (T.term == term)].set_index("exposure")
            L.append(f"| {ITEMS[y[:-2]]} | {term} | " + " | ".join(f(g.loc[x]) if x in g.index else "—" for x in XC) + " |")
L += ["", "### (A) Interaction across every pooled item (sorted by the listener-directed p)", "", "| item | " + " | ".join(NAMES[x] for x in XC) + " |", "|---|" + "---|" * len(XC)]
A = T[T.block == "A interaction"]
for y in A[A.exposure == "x_listener"].sort_values("p2").outcome:
    g = A[A.outcome == y].set_index("exposure"); L.append(f"| {ITEMS[y[:-2]]} | " + " | ".join(f(g.loc[x]) if x in g.index else "—" for x in XC) + " |")
L += ["", "## (B) Moderators of the address slope on election distrust and cynicism (interaction terms)", "", "| outcome | moderator | " + " | ".join(NAMES[x] for x in XC) + " |", "|---|---|" + "---|" * len(XC)]
Bk = T[T.block == "B moderators"]
for y in ("elec_z", "cyn4_z"):
    for lab in MODS.values():
        g = Bk[(Bk.outcome == y) & (Bk.term == f"address x {lab}")].set_index("exposure")
        L.append(f"| {ITEMS[y[:-2]]} | {lab} | " + " | ".join(f(g.loc[x]) if x in g.index else "—" for x in XC) + " |")
L += ["", "## (C) Address x listener education, every pooled item (sorted by the listener-directed p)", "", "| item | " + " | ".join(NAMES[x] for x in XC) + " |", "|---|" + "---|" * len(XC)]
C = T[T.block == "C education interaction"]
for y in C[C.exposure == "x_listener"].sort_values("p2").outcome:
    g = C[C.outcome == y].set_index("exposure"); L.append(f"| {ITEMS[y[:-2]]} | " + " | ".join(f(g.loc[x]) if x in g.index else "—" for x in XC) + " |")
S = T[T.block == "C simple slopes"]
if len(S):
    L += ["", "### (C) Simple slopes of address (net of one-sidedness) within education group, items with raw interaction p < .05", "", "| item | exposure | HS or less | some college | BA+ |", "|---|---|---|---|---|"]
    for (y, x), g in S.groupby(["outcome", "exposure"]):
        g = g.set_index("term"); L.append(f"| {ITEMS[y[:-2]]} | {NAMES[x]} | " + " | ".join(f(g.loc[f'address within {grp}']) for grp in ("HS or less", "some college", "BA+")) + " |")
(REB / "moderation_rebuild.md").write_text("\n".join(L) + "\n"); print(f"wrote moderation_rebuild.md, {len(T)} rows, {time.time()-t0:.0f}s")
