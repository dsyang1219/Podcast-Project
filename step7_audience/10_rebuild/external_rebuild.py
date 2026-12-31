"""Part 3 of the December 2026 rebuild: the external checks with each exposure.

  Pew W165 (March 2025): weighted BA+ share of the regular audience of nine named sources (ten with the Politico proxy)
  against each exposure, Spearman and Pearson, net of one-sidedness (the rule of step7_audience/8_pew/pew_checks.py).
  Pew W118 (December 2022): listener education (1-6) on the exposure of the podcast listened to most, controls party,
  age, gender; cluster = show.
  Apple reviews: Flesch-Kincaid grade of reviews of >= 15 words, shows with >= 20 such reviews; WLS by sqrt(n) with HC1
  SEs, controls one-sidedness, side, solo host, log episodes per week (the 25 September 2026 specification).

Writes data/output/rebuild/external_tables.md.
    .venv/bin/python step7_audience/10_rebuild/external_rebuild.py
"""
import glob, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat, statsmodels.api as sm, statsmodels.formula.api as smf, textstat
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "step7_audience"))
from common import cr_all  # noqa: E402
IN = ROOT / "step7_audience/inputs/rebuild"; REB = ROOT / "data/output/rebuild"
D = pd.read_csv(ROOT / "step7_audience/inputs/directive_final.csv", dtype={"show_id": str})[["show_id", "inten", "side", "lean", "solo"]]
ID = pd.read_csv(ROOT / "step7_audience/inputs/inten_distilled.csv", dtype={"show_id": str})[["show_id", "inten_use"]]
mu, sd = D.inten.mean(), D.inten.std()
EXPO = {"frozen": pd.read_csv(ROOT / "step7_audience/inputs/mfte_show_scores.csv", dtype={"show_id": str})[["show_id", "mfte_z"]]}
for m in ("full", "host", "monologue"):
    f = IN / f"mfte_show_scores_{m}.csv"
    if f.exists(): EXPO[m] = pd.read_csv(f, dtype={"show_id": str})[["show_id", "mfte_z"]]
f = IN / "listener_directed_show_scores.csv"
if f.exists(): EXPO["listener"] = pd.read_csv(f, dtype={"show_id": str})[["show_id", "listener_z"]].rename(columns={"listener_z": "mfte_z"})
A = D.merge(ID, on="show_id", how="outer"); A["inten_any"] = A.inten.fillna(A.inten_use); A["inten_z"] = (A.inten_any - mu) / sd; A = A.set_index("show_id")
L = ["# Part 3. External checks with each exposure", ""]

# ---------------------------------------------------------------- Pew W165
MAP = {'The Joe Rogan Experience': 'HOLDOUT_rogan', 'Tucker Carlson Network': 'HOLDOUT_tucker', 'The Daily Wire': 'HOLDOUT_shapiro', 'Breitbart': '1592116227', 'NPR': '1057255460', 'Fox News': '1303660358',
       'NBC News': '75462585', 'The New York Times': 'HOLDOUT_thedaily', 'The Atlantic': '1258635512', 'Politico': '1480605295'}
T = pd.read_csv(ROOT / "data/output/pew_w165_source_audiences.csv"); T["show_id"] = T.source.map(MAP); T = T.dropna(subset=["show_id"]); T["one_sided"] = T.show_id.map(A.inten_z)
L += ["## Pew W165: BA+ share of each source's regular audience against the exposure", "", "| exposure | sources scored | Spearman (all) | Spearman without the Politico proxy | Pearson without proxy | net of one-sidedness, pts BA+ per SD (p) |", "|---|---|---|---|---|---|"]
for name, E in EXPO.items():
    t = T.merge(E, on="show_id"); t9 = t[t.source != "Politico"]
    if len(t9) < 4: L.append(f"| {name} | {len(t)} | too few | | | |"); continue
    r_all = stats.spearmanr(t.mfte_z, t.ba_w)[0]; r9 = stats.spearmanr(t9.mfte_z, t9.ba_w); p9 = stats.pearsonr(t9.mfte_z, t9.ba_w)
    m2 = smf.ols("ba_w ~ mfte_z + one_sided", t9.dropna(subset=["one_sided"])).fit()
    L.append(f"| {name} | {len(t)}{(' (missing: ' + ', '.join(sorted(set(T.source) - set(t.source))) + ')') if len(t) < len(T) else ''} | {r_all:+.2f} | {r9[0]:+.2f} (p {r9[1]:.2f}, n {len(t9)}) | {p9[0]:+.2f} (p {p9[1]:.2f}) | {100*m2.params.mfte_z:+.1f} (p {m2.pvalues.mfte_z:.2f}) |")
L.append("")

# ---------------------------------------------------------------- Pew W118
f = glob.glob(str(ROOT / "data/external/pew_w118/W118_Dec22/*.sav"))[0]; d, meta = pyreadstat.read_sav(f); vl = meta.variable_value_labels["PODMAIN_CODES_W118"]; d["podmain"] = d.PODMAIN_CODES_W118.map(vl)
PM = {'The Joe Rogan Experience': 'HOLDOUT_rogan', 'The Daily (NYT)': 'HOLDOUT_thedaily', 'The Dan Bongino Show': 'HOLDOUT_bongino', 'The Ben Shapiro Show': 'HOLDOUT_shapiro', 'Pod Save America': '1192761536', 'Timcast IRL': '1362265400',
      'Breaking Points with Krystal and Saagar': '1570045623', 'The Glenn Beck Program': 'HOLDOUT_beck', 'The Mark Levin Show': '1818658022', 'Mea Culpa with Michael Cohen': '1714009198', 'Daily Wire (general reference)': 'HOLDOUT_shapiro', 'Morning Wire': 'HOLDOUT_shapiro'}
d["show_id"] = d.podmain.map(PM); P = d.dropna(subset=["show_id"]).copy(); v = lambda s: s.where(s < 99)
P["edu6"] = v(P.F_EDUCCAT2); P["ba"] = (P.F_EDUCCAT == 1).astype(float).where(P.F_EDUCCAT < 99); P["rep"] = (P.F_PARTYSUM_FINAL == 1).astype(float); P["dem"] = (P.F_PARTYSUM_FINAL == 2).astype(float); P["age"] = v(P.F_AGECAT); P["female"] = (P.F_GENDER == 2).astype(float)
P["one_sided"] = P.show_id.map(A.inten_z)
L += ["## Pew W118: education of the main podcast's listeners on the exposure (controls party, age, gender; cluster = show; CR2 p / wild p)", "", "| exposure | shows / respondents | education 1-6 per SD | BA+ pts per SD | education net of one-sidedness |", "|---|---|---|---|---|"]
def fitp(dd, y, x, extra=()):
    dd = dd.dropna(subset=[y, x, "age"] + list(extra)); Xm = pd.DataFrame({"const": 1.0, "rep": dd.rep, "dem": dd.dem, "age": dd.age, "female": dd.female})
    for c in extra: Xm[c] = dd[c]
    Xm["x"] = dd[x]; r = cr_all(dd[y].values, Xm.values, dd.show_id.values, list(Xm.columns).index("x"), B=2000); r["N"] = len(dd); r["G"] = dd.show_id.nunique(); return r
for name, E in EXPO.items():
    PP = P.merge(E, on="show_id")
    if PP.show_id.nunique() < 5: L.append(f"| {name} | {PP.show_id.nunique()} / {len(PP)} | too few shows | | |"); continue
    r1 = fitp(PP, "edu6", "mfte_z"); r2 = fitp(PP, "ba", "mfte_z"); r3 = fitp(PP, "edu6", "mfte_z", ("one_sided",))
    L.append(f"| {name} | {PP.show_id.nunique()} / {len(PP)} | {r1['b']:+.3f} ({r1['p2']:.2f}/{r1['pw']:.2f}) | {100*r2['b']:+.1f} ({r2['p2']:.2f}/{r2['pw']:.2f}) | {r3['b']:+.3f} ({r3['p2']:.2f}/{r3['pw']:.2f}) |")
L.append("")

# ---------------------------------------------------------------- Apple reviews reading grade
Rv = pd.read_csv(ROOT / "data/output/apple_reviews.csv", dtype={"show_id": str}).drop_duplicates(["show_id", "review_id"]); Rv["text"] = Rv.text.astype(str); Rv = Rv[Rv.text.str.split().str.len() >= 15].copy()
Rv["fk"] = Rv.text.map(textstat.flesch_kincaid_grade).clip(0, 20)
G = Rv.groupby("show_id").agg(fk=("fk", "mean"), n=("fk", "size"), rating=("rating", "mean")).reset_index(); G = G[G.n >= 20]
O = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str})[["show_id", "inten", "lean", "solo_", "log_epw"]]
G = G.merge(O, on="show_id"); G["inten_z"] = (G.inten - mu) / sd; G["R"] = (G.lean == "R").astype(float)
L += [f"## Apple reviews: reading grade of listener reviews ({len(G)} shows with >= 20 reviews of >= 15 words, {int(G.n.sum()):,} reviews) on the exposure", "",
      "WLS by sqrt(n), HC1; controls one-sidedness, side, solo host, log episodes per week.", "", "| exposure | shows | grade per SD (p) | one-sidedness alongside (p) |", "|---|---|---|---|"]
for name, E in EXPO.items():
    g = G.merge(E, on="show_id")
    m = smf.wls("fk ~ mfte_z + inten_z + R + solo_ + log_epw", g, weights=np.sqrt(g.n)).fit(cov_type="HC1")
    L.append(f"| {name} | {len(g)} | {m.params.mfte_z:+.3f} ({m.pvalues.mfte_z:.3f}) | {m.params.inten_z:+.3f} ({m.pvalues.inten_z:.3f}) |")
(REB / "external_tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
