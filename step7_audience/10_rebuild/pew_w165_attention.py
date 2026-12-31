"""Pew ATP W165 (March 2025): the pre-specified check in results/rebuild_exploratory/attention_prereg.md section 2.
Distrust of national news organizations on the mean address of the respondent's regularly used scored sources,
one-sidedness, how closely they follow the news (FOLNEWS), and the two interactions; controls party, age, gender,
education, number of scored sources used; cluster = combination of scored sources; CR2 / wild p.

    .venv/bin/python step7_audience/10_rebuild/pew_w165_attention.py
Outputs data/output/rebuild/pew_w165_attention.csv and .md
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "step7_audience")); from common import cr_all
IN = ROOT / "step7_audience/inputs"; REB = ROOT / "data/output/rebuild"
S = pd.read_csv(IN / "mfte_show_scores.csv", dtype={"show_id": str})[["show_id", "mfte_z"]].rename(columns={"mfte_z": "x_frozen"})
D = pd.read_csv(IN / "directive_final.csv", dtype={"show_id": str})[["show_id", "inten"]]; ID = pd.read_csv(IN / "inten_distilled.csv", dtype={"show_id": str})[["show_id", "inten_use"]]
S = S.merge(D, on="show_id", how="left").merge(ID, on="show_id", how="left"); S["inten_any"] = S.inten.fillna(S.inten_use); mu, sd = D.inten.mean(), D.inten.std(); S["inten_z"] = (S.inten_any - mu) / sd
S = S.merge(pd.read_csv(IN / "rebuild/mfte_show_scores_full.csv", dtype={"show_id": str})[["show_id", "mfte_z"]].rename(columns={"mfte_z": "x_full"}), on="show_id", how="left")
A = S.set_index("show_id")
SRC = {"JOE": "HOLDOUT_rogan", "TUC": "HOLDOUT_tucker", "DAI": "HOLDOUT_shapiro", "BRE": "1592116227", "NPR": "1057255460", "FOX": "1303660358", "NBC": "75462585", "NYT": "HOLDOUT_thedaily", "ATL": "1258635512", "POL": "1480605295"}
d, m = pyreadstat.read_sav(str(ROOT / "data/external/pew_W165_Mar25/W165_Mar25/ATP W165.sav"))
print("GROUP_TRUST_a labels:", m.variable_value_labels.get("GROUP_TRUST_a_W165")); print("SOCTRUST4 labels:", m.variable_value_labels.get("SOCTRUST4_W165")); print("FOLNEWS labels:", m.variable_value_labels.get("FOLNEWS_W165"))
v = lambda s: s.where(s < 99)
use = pd.DataFrame({k: (v(d[f"SOURCEUSE2_{k}_W165"]) == 1).astype(float) for k in SRC})
def expo(col, keys):
    vals = pd.DataFrame({k: use[k] * A.loc[SRC[k], col] for k in keys}); n = use[keys].sum(axis=1)
    return (vals.sum(axis=1) / n.replace(0, np.nan)), n
rows = []
for sub, keys in (("all ten sources", list(SRC)), ("without the Politico proxy", [k for k in SRC if k != "POL"])):
    P = d.copy()
    P["x_full"], P["n_src"] = expo("x_full", keys); P["x_frozen"], _ = expo("x_frozen", keys); P["os"], _ = expo("inten_z", keys)
    P = P[P.n_src >= 1].copy()
    P["attn"] = 5 - v(P.FOLNEWS_W165)                                  # 4 = all or most of the time
    P["distrust_nat"] = v(P.GROUP_TRUST_a_W165)                        # 1 a lot ... 4 not at all: higher = more distrust
    P["soctrust_lo"] = v(P.SOCTRUST4_W165)                             # placebo (generalised trust; orientation printed above)
    P["edu"] = v(P.F_EDUCCAT2); P["rep"] = (P.F_PARTYSUM_FINAL == 1).astype(float); P["dem"] = (P.F_PARTYSUM_FINAL == 2).astype(float); P["age"] = v(P.F_AGECAT); P["female"] = (P.F_GENDER == 2).astype(float)
    P["cluster"] = use.loc[P.index, keys].astype(int).astype(str).agg("".join, axis=1)
    for c in ("attn", "distrust_nat", "soctrust_lo", "os", "x_full", "x_frozen"): P[c + "_z"] = (P[c] - P[c].mean()) / P[c].std(ddof=0)
    print(f"{sub}: {len(P)} respondents, {P.cluster.nunique()} source combinations; FOLNEWS mean {P.attn.mean():.2f}; share using >1 scored source {(P.n_src>1).mean():.2f}", flush=True)
    def fit(y, x, target, shift=0.0, B=1000):
        dd = P.dropna(subset=[y, x, "os_z", "attn_z", "edu", "age"]).copy(); dd["a"] = dd.attn_z - shift; dd["xa"] = dd[x] * dd.a; dd["oa"] = dd.os_z * dd.a
        X = pd.DataFrame({"const": 1.0, "x": dd[x], "os": dd.os_z, "a": dd.a, "xa": dd.xa, "oa": dd.oa, "rep": dd.rep, "dem": dd.dem, "age": dd.age, "female": dd.female, "edu": dd.edu, "n_src": dd.n_src})
        r = cr_all(dd[y].values, X.values, dd.cluster.values, list(X.columns).index(target), B=B); r["N"] = len(dd); r["G"] = dd.cluster.nunique(); return r
    for x in ("x_full_z", "x_frozen_z"):
        for y, ylab in (("distrust_nat_z", "distrust of national news organizations"), ("soctrust_lo_z", "placebo: generalised social (dis)trust")):
            for term, lab in (("xa", "address x follows news"), ("oa", "one-sidedness x follows news")):
                r = fit(y, x, term); rows.append(dict(sample=sub, exposure=x, outcome=ylab, term=lab, **{k: r[k] for k in ("b", "p2", "pw", "N", "G")}))
            for sh, lab in ((-1.0, "address at follows-news -1 SD"), (1.0, "address at follows-news +1 SD")):
                r = fit(y, x, "x", shift=sh, B=600); rows.append(dict(sample=sub, exposure=x, outcome=ylab, term=lab, **{k: r[k] for k in ("b", "p2", "pw", "N", "G")}))
            for sh, lab in ((-1.0, "one-sidedness at follows-news -1 SD"), (1.0, "one-sidedness at follows-news +1 SD")):
                r = fit(y, x, "os", shift=sh, B=600); rows.append(dict(sample=sub, exposure=x, outcome=ylab, term=lab, **{k: r[k] for k in ("b", "p2", "pw", "N", "G")}))
T = pd.DataFrame(rows); T.to_csv(REB / "pew_w165_attention.csv", index=False)
L = ["# Pew W165: address x following the news on distrust of national news organizations (pre-specified check)", "",
     "Respondents who regularly use at least one of the ten scored sources; exposure = mean address of the sources used (all-speech, full corpus; frozen for reference), one-sidedness likewise; FOLNEWS reversed and z-scored; controls party, age, gender, education, number of scored sources used; cluster = combination of scored sources used; CR2 p / wild p. The pre-specified quantity is the first row of each block. Prediction written before running: address x follows-news > 0; one-sidedness x follows-news <= 0.", "",
     "| sample | exposure | outcome | term | b | CR2 p | wild p | N / clusters |", "|---|---|---|---|---|---|---|---|"]
for r in T.itertuples(): L.append(f"| {r.sample} | {r.exposure.replace('_z','')} | {r.outcome} | {r.term} | {r.b:+.3f} | {r.p2:.3f} | {r.pw:.3f} | {r.N} / {r.G} |")
(REB / "pew_w165_attention.md").write_text("\n".join(L) + "\n"); pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
