"""Pew ATP Wave 118 (Dec 2022): every podcast belief and behaviour item against the rebuilt exposures of the
respondent's main podcast. Exploratory, reported whole.

Outcomes (z-scored over matched respondents; higher = more of the labelled thing): felt connection to host; listening
frequency and number of podcasts; reasons for listening; shares podcasts with friends; recommended one; discusses
podcasts; follows host on social media, pays, buys merchandise, joins a group; because of a podcast: watched/read,
lifestyle change, bought a promoted product, donated/volunteered/attended; expects podcast news accurate; trusts it
more than other sources; hears news not heard elsewhere; thinks podcast news is shaped by corporate interests; hears
political opinions; those opinions line up with own; listens to opinion-driven news podcasts. Controls: party, age,
gender, education; cluster = main podcast; CR2 / wild p; BH within exposure x specification.

    .venv/bin/python step7_audience/10_rebuild/pew_w118_rebuild.py
Outputs data/output/rebuild/pew_w118_rebuild.csv and .md
"""
import glob, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "step7_audience")); from common import cr_all
IN = ROOT / "step7_audience/inputs"; REB = ROOT / "data/output/rebuild"

S = pd.read_csv(IN / "mfte_show_scores.csv", dtype={"show_id": str})[["show_id", "mfte_z"]].rename(columns={"mfte_z": "x_frozen"})
D = pd.read_csv(IN / "directive_final.csv", dtype={"show_id": str})[["show_id", "inten"]]; ID = pd.read_csv(IN / "inten_distilled.csv", dtype={"show_id": str})[["show_id", "inten_use"]]
S = S.merge(D, on="show_id", how="left").merge(ID, on="show_id", how="left"); S["inten_any"] = S.inten.fillna(S.inten_use); mu, sd = D.inten.mean(), D.inten.std(); S["inten_z"] = (S.inten_any - mu) / sd
for m, col in [("full", "x_full"), ("host", "x_host"), ("listener", "x_listener")]:
    f = IN / "rebuild" / (f"mfte_show_scores_{m}.csv" if m != "listener" else "listener_directed_show_scores.csv")
    S = S.merge(pd.read_csv(f, dtype={"show_id": str})[["show_id", "mfte_z" if m != "listener" else "listener_z"]].rename(columns={"mfte_z": col, "listener_z": col}), on="show_id", how="left")
A = S.set_index("show_id"); XC = ["x_frozen", "x_full", "x_host", "x_listener"]
NAMES = {"x_frozen": "frozen all-speech (paper)", "x_full": "all speech, full corpus", "x_host": "host only", "x_listener": "listener-directed"}

f = glob.glob(str(ROOT / "data/external/pew_w118/W118_Dec22/*.sav"))[0]; d, m = pyreadstat.read_sav(f); vl = m.variable_value_labels["PODMAIN_CODES_W118"]; d["podmain"] = d.PODMAIN_CODES_W118.map(vl)
PM = {"The Joe Rogan Experience": "HOLDOUT_rogan", "The Daily (NYT)": "HOLDOUT_thedaily", "The Dan Bongino Show": "HOLDOUT_bongino", "The Ben Shapiro Show": "HOLDOUT_shapiro", "Pod Save America": "1192761536", "Timcast IRL": "1362265400", "Breaking Points with Krystal and Saagar": "1570045623", "The Glenn Beck Program": "HOLDOUT_beck", "The Mark Levin Show": "1818658022", "Mea Culpa with Michael Cohen": "1714009198", "Daily Wire (general reference)": "HOLDOUT_shapiro", "Morning Wire": "HOLDOUT_shapiro"}
d["show_id"] = d.podmain.map(PM); P = d.dropna(subset=["show_id"]).copy()
for c in XC + ["inten_z"]: P[c] = P.show_id.map(A[c])
v = lambda s: s.where(s < 99); yes = lambda s: (v(s) == 1).astype(float).where(v(s).notna())
P["edu6"] = v(P.F_EDUCCAT2); P["rep"] = (P.F_PARTYSUM_FINAL == 1).astype(float); P["dem"] = (P.F_PARTYSUM_FINAL == 2).astype(float); P["age"] = v(P.F_AGECAT); P["female"] = (P.F_GENDER == 2).astype(float)
OUT = {}
def add(k, lab, s): OUT[k] = lab; P[k] = s
add("conn", "felt connection to main host (1-5)", 6 - v(P.PODMHOST_W118))
add("freq", "listens to podcasts more often", 6 - v(P.PODFREQ_W118))
add("count", "number of podcasts listened to", v(P.PODCOUNT_W118))
for k, lab in zip("abcdef", ["to stay up to date on current events", "for entertainment", "to have something on while doing other things", "to hear other people's opinions", "for encouragement or inspiration", "to learn"]):
    add(f"why_{k}", f"reason: {lab}", 4 - v(P[f"PODWHY_{k}_W118"]))
add("friends", "listens to the same podcasts as friends/family", yes(P.PODFRIENDS_W118))
add("rec1", "listened because someone recommended it", yes(P.PODREC1_W118)); add("rec2", "has recommended a podcast", yes(P.PODREC2_W118))
add("convo", "discusses podcasts with others", 6 - v(P.PODCONVO_W118))
for k, lab in zip("abcd", ["follows host on social media", "pays for a podcast subscription", "bought podcast merchandise", "joined a podcast discussion group"]):
    add(f"eng1_{k}", lab, yes(P[f"PODENG1_{k}_W118"]))
for k, lab in zip("abcd", ["because of a podcast: watched/read/listened to something", "because of a podcast: made a lifestyle change", "because of a podcast: bought a promoted product", "because of a podcast: donated, volunteered or attended an event"]):
    add(f"eng2_{k}", lab, yes(P[f"PODENG2_{k}_W118"]))
add("acc", "expects podcast news to be mostly accurate", yes(P.PODACC_W118))
add("trust_more", "trusts podcast news MORE than other sources", yes(P.PODTRUST_W118)); add("trust_less", "trusts podcast news LESS than other sources", (v(P.PODTRUST_W118) == 2).astype(float).where(v(P.PODTRUST_W118).notna()))
add("else", "hears news on podcasts not heard elsewhere", 6 - v(P.PODELSE_W118))
add("fincorp", "thinks podcast news is shaped by corporate interests", 6 - v(P.PODFINCORP_W118))
add("comm", "hears hosts' political opinions", 6 - v(P.PODCOMM_W118))
add("lineup", "those opinions line up with own", yes(P.PODLINEUP_W118)); add("lineup_not", "those opinions do NOT line up with own", (v(P.PODLINEUP_W118) == 2).astype(float).where(v(P.PODLINEUP_W118).notna()))
add("news2_c", "listens to opinion-driven news podcasts", 7 - v(P.PODNEWS2_c_W118))
add("ba", "listener has BA+ (reference)", (P.F_EDUCCAT == 1).astype(float).where(P.F_EDUCCAT < 99))
for k in OUT: P[k + "_z"] = (P[k] - P[k].mean()) / P[k].std(ddof=0)

def fit(y, x, extra=(), B=1000):
    dd = P.dropna(subset=[y, x, "edu6", "age"] + list(extra)); X = pd.DataFrame({"const": 1.0, "rep": dd.rep, "dem": dd.dem, "age": dd.age, "female": dd.female})
    if not y.startswith("ba"): X["edu"] = dd.edu6
    for c in extra: X[c] = dd[c]
    X["x"] = dd[x]
    if len(dd) < 30 or dd.show_id.nunique() < 5: return dict(b=np.nan, p2=np.nan, pw=np.nan, N=len(dd), G=dd.show_id.nunique())
    r = cr_all(dd[y].values, X.values, dd.show_id.values, list(X.columns).index("x"), B=B); r["N"] = len(dd); r["G"] = dd.show_id.nunique(); return r

print("coverage: " + ", ".join(f"{x} {P[x].notna().sum()} resp / {P.loc[P[x].notna(), 'show_id'].nunique()} shows" for x in XC), flush=True)
rows = []
for k, lab in OUT.items():
    for x in XC:
        for spec, extra in (("alone", ()), ("net of one-sidedness", ("inten_z",))):
            r = fit(k + "_z", x, extra); rows.append(dict(item=k, label=lab, exposure=x, spec=spec, b=r["b"], p2=r["p2"], pw=r["pw"], N=r["N"], G=r["G"], mean=P[k].mean()))
    print("  ", k, flush=True)
T = pd.DataFrame(rows); T["q"] = np.nan
for (x, s), g in T.groupby(["exposure", "spec"]):
    ok = g.p2.notna(); T.loc[g.index[ok], "q"] = multipletests(g.p2[ok], method="fdr_bh")[1]
T.to_csv(REB / "pew_w118_rebuild.csv", index=False)
f_ = lambda r: "—" if pd.isna(r.b) else (f"**{r.b:+.2f} ({r.p2:.2f}/{r.pw:.2f})**" if r.q < .10 else f"{r.b:+.2f} ({r.p2:.2f}/{r.pw:.2f})")
L = ["# Pew W118: podcast belief and behaviour items against the rebuilt exposures", "",
     "Respondents whose main podcast is a scored show. Slope in SD of the item per SD of the main podcast's exposure; controls party, age, gender, education (except for the education row); cluster = main podcast; CR2 p / wild p. BH q within exposure x specification; **bold** = q < .10. Shows per exposure: " + ", ".join(f"{NAMES[x]} {P.loc[P[x].notna(), 'show_id'].nunique()} shows / {P[x].notna().sum()} respondents" for x in XC) + ". Exploratory.", ""]
for spec in ("alone", "net of one-sidedness"):
    L += [f"## Address {spec}", "", "| item | sample mean | " + " | ".join(NAMES[x] for x in XC) + " |", "|---|---|" + "---|" * len(XC)]
    sub = T[T.spec == spec]
    for k in sub[sub.exposure == "x_host"].sort_values("p2").item:
        g = sub[sub.item == k].set_index("exposure"); L.append(f"| {OUT[k]} | {g.iloc[0]['mean']:.2f} | " + " | ".join(f_(g.loc[x]) for x in XC) + " |")
    L.append("")
(REB / "pew_w118_rebuild.md").write_text("\n".join(L) + "\n"); print("wrote pew_w118_rebuild.md; hits:", (T.q < .10).sum())
