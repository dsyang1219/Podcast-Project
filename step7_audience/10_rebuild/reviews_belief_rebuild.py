"""Belief and behaviour language in Apple reviews (coded by code_reviews_local.py) against the rebuilt exposures.
Show-level share of reviews in each category (reviews of >= 5 words; shows with >= 20 coded reviews), WLS by sqrt(n),
HC1, controls one-sidedness, side, solo host, log episodes per week: the review reading-grade specification of
external_rebuild.py. Also the respondent-level mean rating as a check. Exploratory, reported whole.

    .venv/bin/python step7_audience/10_rebuild/reviews_belief_rebuild.py
Outputs data/output/rebuild/reviews_belief_rebuild.csv and .md
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
ROOT = Path(__file__).resolve().parents[2]; IN = ROOT / "step7_audience/inputs"; REB = ROOT / "data/output/rebuild"
CATS = ["changed_mind", "learned", "only_truth", "took_action", "spoken_to", "agree", "disagree"]
LAB = {"changed_mind": "show changed my mind / opened my eyes", "learned": "I learned / understand better", "only_truth": "tells the truth others hide / trust it over the media", "took_action": "did something because of the show", "spoken_to": "the host speaks to me / people like me", "agree": "agrees with the show's politics", "disagree": "disagrees with the show's politics"}
L = pd.DataFrame([json.loads(l) for l in open(REB / "reviews_belief_labels.jsonl")]).drop_duplicates("review_id")
L = L[L.categories.notna()]
for c in CATS: L[c] = L.categories.map(lambda cs: float(c in cs))
Rv = pd.read_csv(ROOT / "data/output/apple_reviews.csv", dtype={"show_id": str, "review_id": str}).drop_duplicates(["show_id", "review_id"])
Rv = Rv.merge(L[["review_id"] + CATS], on="review_id")
G = Rv.groupby("show_id").agg(n=("review_id", "size"), rating=("rating", "mean"), **{c: (c, "mean") for c in CATS}).reset_index(); G = G[G.n >= 20]
X = pd.read_csv(IN / "mfte_show_scores.csv", dtype={"show_id": str})[["show_id", "mfte_z"]].rename(columns={"mfte_z": "x_frozen"})
for m, col in [("full", "x_full"), ("host", "x_host"), ("listener", "x_listener")]:
    f = IN / "rebuild" / (f"mfte_show_scores_{m}.csv" if m != "listener" else "listener_directed_show_scores.csv")
    X = X.merge(pd.read_csv(f, dtype={"show_id": str})[["show_id", "mfte_z" if m != "listener" else "listener_z"]].rename(columns={"mfte_z": col, "listener_z": col}), on="show_id", how="left")
O = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str})[["show_id", "inten", "lean", "solo_", "log_epw"]]
D = pd.read_csv(IN / "directive_final.csv", dtype={"show_id": str})[["show_id", "inten"]]; mu, sd = D.inten.mean(), D.inten.std()
G = G.merge(X, on="show_id").merge(O, on="show_id"); G["inten_z"] = (G.inten - mu) / sd; G["R"] = (G.lean == "R").astype(float)
XC = ["x_frozen", "x_full", "x_host", "x_listener"]; NAMES = {"x_frozen": "frozen all-speech (paper)", "x_full": "all speech, full corpus", "x_host": "host only", "x_listener": "listener-directed"}
rows = []
for y in CATS + ["rating"]:
    for x in XC:
        g = G.dropna(subset=[x, y, "inten_z", "log_epw"]).copy(); g["x"] = (g[x] - g[x].mean()) / g[x].std(); g["y"] = 100 * g[y] if y != "rating" else g[y]
        for spec, f in (("alone", "y ~ x + R + solo_ + log_epw"), ("net of one-sidedness", "y ~ x + inten_z + R + solo_ + log_epw")):
            m = smf.wls(f, g, weights=np.sqrt(g.n)).fit(cov_type="HC1")
            rows.append(dict(outcome=y, exposure=x, spec=spec, b=m.params.x, p=m.pvalues.x, b_os=m.params.get("inten_z", np.nan), p_os=m.pvalues.get("inten_z", np.nan), shows=len(g), mean=g.y.mean()))
T = pd.DataFrame(rows); T["q"] = np.nan
for (x, s), g in T[T.outcome != "rating"].groupby(["exposure", "spec"]): T.loc[g.index, "q"] = multipletests(g.p, method="fdr_bh")[1]
T.to_csv(REB / "reviews_belief_rebuild.csv", index=False)
f_ = lambda r: (f"**{r.b:+.2f} ({r.p:.3f})**" if (not pd.isna(r.q) and r.q < .10) else f"{r.b:+.2f} ({r.p:.3f})")
M = ["# Belief and behaviour language in Apple reviews against the rebuilt exposures", "",
     f"{len(L):,} coded reviews (local Qwen3-32B, codebook step7_audience/7_reviews/prompts/belief.md), {len(G)} shows with >= 20 coded reviews. Outcome = percentage of a show's reviews in the category; slope in percentage points per SD of exposure; WLS by sqrt(n), HC1; controls side, solo host, log episodes per week, and one-sidedness in the second specification. BH q within exposure x specification over the seven categories; **bold** = q < .10. Exploratory.", "",
     "Share of all coded reviews in each category: " + ", ".join(f"{LAB[c]} {100*L[c].mean():.1f}%" for c in CATS) + ".", ""]
for spec in ("alone", "net of one-sidedness"):
    M += [f"## Address {spec}", "", "| category | mean % | " + " | ".join(NAMES[x] for x in XC) + " |", "|---|---|" + "---|" * len(XC)]
    sub = T[T.spec == spec]
    for y in CATS + ["rating"]:
        g = sub[sub.outcome == y].set_index("exposure"); M.append(f"| {LAB.get(y, 'mean star rating (1-5)')} | {g.iloc[0]['mean']:.1f} | " + " | ".join(f_(g.loc[x]) for x in XC) + " |")
    M.append("")
sub = T[(T.spec == "net of one-sidedness")]
M += ["## One-sidedness alongside (net of address), host-only exposure", "", "| category | one-sidedness pts per SD (p) |", "|---|---|"]
for r in sub[sub.exposure == "x_host"].itertuples(): M.append(f"| {LAB.get(r.outcome, 'mean star rating')} | {r.b_os:+.2f} ({r.p_os:.3f}) |")
(REB / "reviews_belief_rebuild.md").write_text("\n".join(M) + "\n"); print("wrote reviews_belief_rebuild.md; hits", (T.q < .10).sum())
