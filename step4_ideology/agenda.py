#!/usr/bin/env python3
"""Coverage agenda of each show-year: what the shows talk about, measured on the frozen random chunk sample
(data/output/scoring_chunks_cap40.csv: 40 chunks of ~750 characters per show-quarter, round-robin one chunk per
episode per pass, hash-ordered; 152,152 chunks, 18,798 episodes, 219 shows), not on the ideological passages
the pairwise scale is built from. Penn's Media Bias Detector measures selection from the top 20 homepage slots;
this is the podcast analog: shares of sampled airtime by topic.

Discovery first, then measurement (Grimmer, Roberts & Stewart 2022: topic models discover categories, codebooks
measure them):
  embed    sentence embeddings of every chunk (all-mpnet-base-v2, local GPU)
  cluster  PCA + k-means into K clusters; c-TF-IDF top words per cluster
  name     gpt-5.4-mini names each cluster from 12 sample chunks + top words and maps it to the CAP list or says it
           has no CAP home -> results/agenda_discovery.md (which categories the CAP list misses for podcast talk)
  code     one gpt-5.4-mini call per chunk on the final codebook (CAP major topics as in pairwise_issue.py, the
           three government-operations splits, plus the non-policy codes the discovery step justified)
  sheet    a simple random sample of chunks for human coding (the gold set for validation and the DSL correction)
  shares   show-year topic shares (naive), argued-content profile from the pairwise codes, left/right contrasts,
           results/agenda.md
  dsl      design-based supervised learning correction (Egami et al. 2023) once the gold sheet is coded

    .venv/bin/python step4_ideology/agenda.py embed
    .venv/bin/python step4_ideology/agenda.py cluster --k 100
    .venv/bin/python step4_ideology/agenda.py name
    .venv/bin/python step4_ideology/agenda.py code --workers 16 --tpm 2000000
    .venv/bin/python step4_ideology/agenda.py sheet --n 300
    .venv/bin/python step4_ideology/agenda.py shares
Outputs under data/output/agenda/ (gitignored); reports in results/.
"""
import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step4_ideology"))
import pairwise_scale as ps  # noqa: E402
import pairwise_issue as pi  # noqa: E402
import score_ideology  # noqa: E402
from pairwise_scale import ask, client, cost, jschema  # noqa: E402

OUT = ROOT / "data/output/agenda"
CHUNKS = ROOT / "data/output/scoring_chunks_cap40.csv"
LABELS = ROOT / "data/output/ideology_cap40.csv"
EMB = OUT / "emb_mpnet.npy"
IDS = OUT / "emb_ids.csv"
SEED = 20261213
_lock = threading.Lock()
# conversational fillers and contraction pieces that the default tokenizer leaves behind ("don't" -> "don", "I've" -> "ve")
FILLERS = {"yeah", "like", "know", "just", "really", "going", "think", "got", "kind", "say", "said", "want", "thing", "things", "people", "right",
           "don", "ve", "ll", "didn", "doesn", "isn", "wasn", "won", "aren", "couldn", "wouldn", "shouldn", "hasn", "haven", "weren", "mean", "actually",
           "okay", "ok", "gonna", "wanna", "lot", "way", "time", "good", "oh", "um", "uh", "don't", "i've", "it's", "that's", "you're", "we're", "they're",
           "there's", "he's", "she's", "i'm", "didn't", "doesn't", "isn't", "wasn't", "can't", "won't", "let's", "we've", "you've", "i'll", "we'll"}

# ----------------------------------------------------------------------------- codebook
# CAP major topics (pairwise_issue.CAP) + non-policy codes for podcast talk. The non-policy codes are filled in
# after `name` (see results/agenda_discovery.md); each carries the discovery cluster(s) that justified it.
EXTRA = {
    "P": "General politics without a policy domain: character and conduct of politicians and parties, Trump as a figure, polarization and partisan conflict, democratic norms and authoritarianism, political philosophy and ideology, political history and biography (discovery clusters: Trump commentary, civic nationalism, liberalism/conservatism debate, Marxist theory, presidential biographies)",
    "M": "Media and journalism as the subject: criticism of news outlets, commentators, pundits, social-media platforms' coverage and bias; reacting to clips (not media regulation, which is 17) (discovery: media criticism clusters)",
    "E": "Entertainment, sport, celebrity, film, music, books, religion and personal faith as subject matter, not as a policy issue (discovery: celebrity banter, film talk, sermons, Catholic theology, literary biography)",
    "B": "Host banter and personal life: small talk, lifestyle, mental health and self-help, personal stories, humor with no political subject (discovery: banter and self-help clusters)",
    "A": "Advertising and show housekeeping: sponsor reads, promos for other shows, credits, subscription and patron appeals, intros and outros (discovery: ad-read clusters)",
    "X": "Other or unclassifiable (too short, garbled, or no identifiable subject)",
}
CODEBOOK = {**pi.CAP, **EXTRA}


def load_chunks(cols=("chunk_id", "episode_id", "collection_id", "show_name", "pub_date", "text", "n_words")) -> pd.DataFrame:
    c = pd.read_csv(CHUNKS, dtype=str, usecols=list(cols))
    c["year"] = pd.to_datetime(c.pub_date, errors="coerce", utc=True).dt.year
    return c


# ----------------------------------------------------------------------------- embed
def cmd_embed(args):
    OUT.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer
    c = load_chunks()
    m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    m.max_seq_length = 384
    t0 = time.monotonic()
    E = m.encode(c.text.fillna("").tolist(), batch_size=256, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)
    np.save(EMB, E.astype(np.float16))
    c[["chunk_id"]].to_csv(IDS, index=False)
    print(f"embedded {len(c):,} chunks in {time.monotonic() - t0:.0f}s -> {EMB}")


# ----------------------------------------------------------------------------- cluster
def cmd_cluster(args):
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import CountVectorizer
    E = np.load(EMB).astype(np.float32)
    ids = pd.read_csv(IDS, dtype=str).chunk_id
    c = load_chunks().set_index("chunk_id").loc[ids].reset_index()
    Z = PCA(n_components=args.dims, random_state=SEED).fit_transform(E)
    km = MiniBatchKMeans(n_clusters=args.k, random_state=SEED, batch_size=4096, n_init=5, max_iter=300).fit(Z)
    c["cluster"] = km.labels_
    # distance to own centroid, for picking representative chunks
    c["dist"] = np.linalg.norm(Z - km.cluster_centers_[km.labels_], axis=1)
    # c-TF-IDF: term counts pooled by cluster, weighted by inverse cluster frequency
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop = list(ENGLISH_STOP_WORDS | FILLERS)
    cv = CountVectorizer(stop_words=stop, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b", min_df=20, max_df=0.3, ngram_range=(1, 2), max_features=60000)
    X = cv.fit_transform(c.text.fillna(""))
    vocab = np.array(cv.get_feature_names_out())
    top = {}
    import scipy.sparse as sp
    G = sp.csr_matrix((np.ones(len(c)), (c.cluster.values, np.arange(len(c)))), shape=(args.k, len(c)))
    T = (G @ X).toarray().astype(np.float64)                      # cluster x term
    tf = T / np.maximum(T.sum(1, keepdims=True), 1)
    df_ = (T > 0).sum(0)
    idf = np.log(1 + args.k / np.maximum(df_, 1))
    W = tf * idf
    for k in range(args.k):
        top[k] = vocab[np.argsort(-W[k])[:15]].tolist()
    c[["chunk_id", "cluster", "dist"]].to_csv(OUT / "clusters.csv", index=False)
    json.dump({"k": args.k, "dims": args.dims, "top_words": {str(k): v for k, v in top.items()},
               "size": {str(k): int(v) for k, v in c.cluster.value_counts().items()}}, open(OUT / "clusters_meta.json", "w"), indent=1)
    sizes = c.cluster.value_counts()
    print(f"k={args.k}: sizes median {sizes.median():.0f}, min {sizes.min()}, max {sizes.max()}")
    for k in sizes.index[:10]:
        print(f"  {k:>3} {sizes[k]:>6,}  {' | '.join(top[k][:8])}")


# ----------------------------------------------------------------------------- name
SYSTEM_NAME = "You are a research assistant classifying the subject matter of political podcast transcript segments. Return only valid JSON."
PROMPT_NAME = """Below are {n} transcript segments (about 750 characters each) drawn from one cluster of similar segments found in a corpus of
political podcasts, plus the words most distinctive of the cluster. Describe what the cluster is about and decide whether
it fits one of the Comparative Agendas Project (CAP) policy topics listed at the end.

Distinctive words: {words}

Segments:
{samples}

Return JSON with:
- "label": a short name for the cluster's subject (at most 8 words)
- "description": one sentence on what these segments are doing (e.g. arguing a policy, recapping election news, reading an ad, hosting banter, discussing a celebrity)
- "cap": the single best CAP code from the list below for the cluster's main content, or "NONE" if no listed topic fits
- "fit": "good" if most segments belong under that CAP code, "partial" if roughly half do, "none" if the cluster is not about any listed policy topic
- "political": "yes" if most segments are about politics, government or public affairs; "mixed"; or "no"
- "proposed": if fit is not "good", the name of a category that WOULD hold these segments (e.g. "advertising", "media criticism", "sports", "host banter and show business", "crime stories without policy", "religion and personal faith", "culture war and identity politics", "conspiracy and distrust of institutions"); otherwise ""

CAP codes:
{topics}"""


def cmd_name(args):
    c = load_chunks(); cl = pd.read_csv(OUT / "clusters.csv", dtype={"chunk_id": str})
    c = c.merge(cl, on="chunk_id")
    meta = json.load(open(OUT / "clusters_meta.json"))
    lab = pd.read_csv(LABELS, dtype=str).set_index("chunk_id").politics
    c["politics"] = c.chunk_id.map(lab)
    out = OUT / "cluster_names.jsonl"
    done = {json.loads(l)["cluster"] for l in open(out)} if out.exists() else set()
    rng = random.Random(SEED)
    topics = "\n".join(f"{k}: {v}" for k, v in pi.CAP.items())
    schema = jschema("name", {"label": {"type": "string"}, "description": {"type": "string"},
                              "cap": {"type": "string", "enum": list(pi.CAP) + ["NONE"]},
                              "fit": {"type": "string", "enum": ["good", "partial", "none"]},
                              "political": {"type": "string", "enum": ["yes", "mixed", "no"]},
                              "proposed": {"type": "string"}})
    oc = client()
    score_ideology.MIN_INTERVAL = 0.2
    todo = [k for k in sorted(c.cluster.unique()) if int(k) not in done]
    print(f"clusters to name: {len(todo)} ({len(done)} done)")

    def one(k):
        g = c[c.cluster == k]
        near = g.nsmallest(6, "dist"); rest = g.drop(near.index)
        samp = pd.concat([near, rest.sample(min(6, len(rest)), random_state=rng.randint(0, 10**9))])
        samples = "\n\n".join(f"[{i + 1}] {str(t)[:700]}" for i, t in enumerate(samp.text))
        res = ask(oc, SYSTEM_NAME, PROMPT_NAME.format(n=len(samp), words=", ".join(meta["top_words"][str(k)]), samples=samples, topics=topics), schema, 200)
        return k, g, res
    with open(out, "a") as f, ThreadPoolExecutor(max_workers=8) as ex:
        for fu in as_completed([ex.submit(one, k) for k in todo]):
            k, g, res = fu.result()
            if res:
                res.update({"cluster": int(k), "n": int(len(g)), "pol_share": float((g.politics == "Yes").mean()),
                            "n_shows": int(g.collection_id.nunique()), "top_words": meta["top_words"][str(k)][:10]})
                with _lock:
                    f.write(json.dumps(res) + "\n"); f.flush()
    print(f"named: ${cost():.2f}")
    write_discovery()


def write_discovery():
    N = pd.DataFrame([json.loads(l) for l in open(OUT / "cluster_names.jsonl")]).sort_values("n", ascending=False)
    total = N.n.sum()
    N["share"] = N.n / total
    md = [f"# Agenda discovery: what the CAP list misses in podcast talk\n",
          f"Embedding clusters of the {total:,} random chunks (all-mpnet-base-v2, PCA {json.load(open(OUT / 'clusters_meta.json'))['dims']} dims, k-means k={len(N)}), each named by gpt-5.4-mini from 12 sample chunks and its distinctive words, and mapped to the CAP list used by the pairwise scale or declared to have no CAP home. Script step4_ideology/agenda.py.\n"]
    for fit, title in [("none", "## Clusters with no CAP home"), ("partial", "## Clusters that fit a CAP code only partly"), ("good", "## Clusters that fit a CAP code")]:
        S = N[N.fit == fit]
        md.append(f"{title} ({len(S)} clusters, {S.share.sum():.1%} of chunks)\n")
        md.append("| share | n | political | label | CAP | proposed category | description |\n|---|---|---|---|---|---|---|")
        for r in S.itertuples():
            md.append(f"| {r.share:.1%} | {r.n:,} | {r.pol_share:.0%} | {r.label} | {r.cap} | {r.proposed} | {r.description} |")
        md.append("")
    md.append("## Proposed categories, pooled\n")
    P = N[N.fit != "good"].groupby("proposed").agg(n=("n", "sum"), clusters=("cluster", "count")).sort_values("n", ascending=False)
    md.append("| proposed | chunks | share | clusters |\n|---|---|---|---|")
    for p, r in P.iterrows():
        md.append(f"| {p} | {r.n:,} | {r.n / total:.1%} | {r.clusters} |")
    md.append("\n## CAP codes, pooled over clusters with good or partial fit\n")
    C = N[N.fit != "none"].groupby("cap").n.sum().sort_values(ascending=False)
    md.append("| CAP | chunks | share |\n|---|---|---|")
    for k, v in C.items():
        md.append(f"| {k} {pi.CAP.get(k, '')[:50]} | {v:,} | {v / total:.1%} |")
    (ROOT / "results/agenda_discovery.md").write_text("\n".join(md) + "\n")
    print(f"wrote results/agenda_discovery.md: {len(N[N.fit == 'none'])} no-home clusters ({N[N.fit == 'none'].share.sum():.1%}), {len(N[N.fit == 'partial'])} partial")


# ----------------------------------------------------------------------------- code
SYSTEM_CODE = "You are a research assistant coding the subject matter of political podcast transcript segments into a fixed topic list. Return only valid JSON."
PROMPT_CODE = """Assign this transcript segment (about 750 characters from a podcast episode) to the ONE topic it is mainly about, from the list below.
Code what the segment is about, not what the show is usually about. If the segment mixes topics, choose the one that takes the most of it.
Use the policy topics (1-23) when the segment discusses an issue, policy, event or actor in that domain, even in passing or as commentary.
Use the non-policy codes only when no policy topic takes most of the segment.

Segment:
{text}

Topics:
{topics}"""


def cmd_code(args):
    OUT.mkdir(parents=True, exist_ok=True)
    assert EXTRA, "fill EXTRA from results/agenda_discovery.md before coding"
    c = load_chunks()
    if args.limit: c = c.sample(args.limit, random_state=SEED)
    out = OUT / "codes.jsonl"
    done = {json.loads(l)["chunk_id"] for l in open(out)} if out.exists() else set()
    todo = c[~c.chunk_id.isin(done)]
    print(f"chunks to code: {len(todo):,} ({len(done):,} done)", flush=True)
    score_ideology.MIN_INTERVAL = 60.0 / (args.tpm / args.tokens_per_call) * 1.1
    oc = client(); topics = "\n".join(f"{k}: {v.split(' (discovery')[0]}" for k, v in CODEBOOK.items())
    schema = jschema("topic", {"primary": {"type": "string", "enum": list(CODEBOOK)}, "secondary": {"type": "string", "enum": list(CODEBOOK) + [""]}})

    def one(r):
        return r.chunk_id, ask(oc, SYSTEM_CODE, PROMPT_CODE.format(text=str(r.text)[:1200], topics=topics), schema, 24)
    f = open(out, "a"); n = 0; t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fu in as_completed([ex.submit(one, r) for r in todo.itertuples()]):
            cid, res = fu.result()
            if res:
                with _lock:
                    f.write(json.dumps({"chunk_id": cid, "primary": res["primary"], "secondary": res.get("secondary", "")}) + "\n"); f.flush()
            n += 1
            if n % 2000 == 0: print(f"  {n:,}/{len(todo):,}  ${cost():.2f}  {n / (time.monotonic() - t0) * 60:.0f}/min", flush=True)
    print(f"code done: ${cost():.2f}", flush=True)


# ----------------------------------------------------------------------------- sheet
def cmd_sheet(args):
    c = load_chunks()
    s = c.sample(args.n, random_state=SEED).copy()           # simple random sample: the DSL correction needs it
    s["gold_primary"] = ""; s["gold_note"] = ""
    s[["chunk_id", "show_name", "pub_date", "text", "gold_primary", "gold_note"]].to_csv(OUT / "gold_sheet.csv", index=False)
    cb = ["# Agenda codebook\n", "One code per chunk: the topic that takes most of the segment. Policy codes when an issue, policy, event or actor in that domain is discussed; non-policy codes only when no policy topic takes most of it.\n",
          "| code | topic |\n|---|---|"] + [f"| {k} | {v} |" for k, v in CODEBOOK.items()]
    (OUT / "codebook.md").write_text("\n".join(cb) + "\n")
    print(f"gold sheet: {len(s)} chunks -> {OUT / 'gold_sheet.csv'}; codebook -> {OUT / 'codebook.md'}")


# ----------------------------------------------------------------------------- shares
POLICY = [k for k in pi.CAP]                      # CAP codes = policy and government
NONPOL = ["P", "M", "E", "B", "A", "X"]
GROUPS = {"policy": [k for k in pi.CAP if k not in ("20a", "20b")], "elections and scandals": ["20a", "20b"], "politics without policy": ["P", "M"],
          "entertainment and personal": ["E", "B"], "ads and housekeeping": ["A", "X"]}
SHORT = {**{k: v.split(" (")[0] for k, v in pi.CAP.items()}, "2": "Civil rights and liberties", "12": "Law and crime", "14": "Housing and community development",
         "15": "Banking, finance, domestic commerce", "17": "Technology, science, communications", "19": "International affairs", "20a": "Elections and campaigns",
         "20b": "Scandals, investigations, impeachment", "20c": "Other government operations", "23": "Culture, arts, religion as culture",
         "P": "General politics (figures, parties, norms)", "M": "Media criticism", "E": "Entertainment, sport, religion",
         "B": "Banter and personal life", "A": "Ads and housekeeping", "X": "Other"}


def load_codes() -> pd.DataFrame:
    c = load_chunks(cols=("chunk_id", "episode_id", "collection_id", "show_name", "pub_date", "n_words"))
    k = pd.DataFrame([json.loads(l) for l in open(OUT / "codes.jsonl")]).drop_duplicates("chunk_id")
    d = c.merge(k, on="chunk_id")
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    d["lean"] = d.collection_id.map(so.lean)
    return d


def argued_profile() -> pd.DataFrame:
    """Topic shares of the ideological passages the pairwise scale is built from (the free route), by show-year."""
    P = pd.read_csv(ROOT / "data/output/pairwise/full/passages.csv", dtype=str)
    D = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/output/pairwise/full/domains.jsonl")]).drop_duplicates("chunk_id")
    m = P.merge(D, on="chunk_id"); m = m[~m.show_id.str.startswith(("SEN:", "SENPOD:"))]
    m["year"] = m.period.astype(int)
    return m.rename(columns={"show_id": "collection_id"})[["collection_id", "year", "chunk_id", "primary"]]


def wilson(p, n, z=1.96):
    return z * np.sqrt(p * (1 - p) / np.maximum(n, 1))


def cmd_shares(args):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr, ttest_ind
    BLUE, RED, ORANGE, AQUA, INK, MUTE, GRID, GRAY = "#257de0", "#ec4647", "#f47230", "#00b894", "#191919", "#666666", "#e3e3e3", "#9c9c9c"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
    FIG = ROOT / "figures"
    d = load_codes(); d = d[d.year.between(2018, 2026)]
    pos = pd.read_csv(ROOT / "results/pairwise/positions_full.csv", dtype={"show_id": str})
    pos = pos[pos.variant == "main"].rename(columns={"show_id": "collection_id", "period": "year"})[["collection_id", "year", "nominate_scale", "se_nominate"]]
    # ---- show-year shares
    tab = d.groupby(["collection_id", "show_name", "year", "primary"]).size().rename("n").reset_index()
    tot = d.groupby(["collection_id", "year"]).size().rename("N").reset_index()
    tab = tab.merge(tot, on=["collection_id", "year"]); tab["share"] = tab.n / tab.N; tab["se"] = np.sqrt(tab.share * (1 - tab.share) / tab.N)
    tab.to_csv(OUT / "show_year_shares.csv", index=False)
    wide = tab.pivot_table(index=["collection_id", "show_name", "year"], columns="primary", values="share", fill_value=0)
    for k in CODEBOOK:
        if k not in wide.columns: wide[k] = 0.0
    wide = wide.reset_index().merge(tot, on=["collection_id", "year"])
    for g, ks in GROUPS.items(): wide[g] = wide[ks].sum(axis=1)
    sh = wide[[k for k in CODEBOOK]].values
    wide["hhi"] = (sh ** 2).sum(axis=1)                                       # agenda concentration over all codes
    pol = wide[POLICY].values; pol = pol / np.maximum(pol.sum(1, keepdims=True), 1e-9)
    wide["hhi_policy"] = (pol ** 2).sum(axis=1)                               # concentration within policy topics only
    wide = wide.merge(pos, on=["collection_id", "year"], how="left")
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    wide["lean"] = wide.collection_id.map(so.lean)
    wide.to_csv(OUT / "show_year_shares_wide.csv", index=False)
    # ---- argued-content profile (free route) for comparison
    A = argued_profile()
    # ---- overall distributions
    cov = d.primary.value_counts(normalize=True); arg = A.primary.value_counts(normalize=True)
    md = ["# Coverage agenda of the shows\n",
          f"What the shows talk about, measured on the frozen random chunk sample behind the ideology scoring ({len(d):,} chunks of about 750 characters, 40 per show-quarter round-robin across episodes, {d.episode_id.nunique():,} episodes, {d.collection_id.nunique()} shows, {len(wide):,} show-years 2018-2026). Every chunk coded once by gpt-5.4-mini into the Comparative Agendas Project major topics used by the pairwise scale (government operations split into elections 20a, scandals 20b, other 20c) plus six non-policy codes that the discovery step (results/agenda_discovery.md) showed the CAP list needs for podcast talk: general politics without a policy domain (P), media criticism (M), entertainment and religion (E), banter and personal life (B), ads and housekeeping (A), other (X). Codebook: data/output/agenda/codebook.md. Script step4_ideology/agenda.py. These are shares of sampled content with episodes weighted about equally, not shares of minutes.\n",
          "The ideological passages the pairwise scale is built from are a different sample: text selected for taking a position. Their topic profile (the 'argued' column, from the compare step's CAP codes) is what the shows argue about; the coverage column is what they spend their time on.\n",
          "## Topic shares, all shows pooled\n", "| code | topic | coverage | argued |\n|---|---|---|---|"]
    for k in CODEBOOK:
        md.append(f"| {k} | {SHORT[k]} | {cov.get(k, 0):.1%} | {arg.get(k, np.nan):.1%} |" if k in pi.CAP else f"| {k} | {SHORT[k]} | {cov.get(k, 0):.1%} | |")
    gshare = {g: wide[g].mean() for g in GROUPS}
    md.append("\n## Grouped, mean over show-years\n\n| group | share |\n|---|---|")
    for g, v in gshare.items(): md.append(f"| {g} | {v:.1%} |")
    # ---- left vs right, show-level (mean over a show's years, then two-sample test across shows)
    S = wide.groupby(["collection_id", "lean"])[list(CODEBOOK) + list(GROUPS) + ["hhi", "hhi_policy"]].mean().reset_index()
    L, R = S[S.lean == "L"], S[S.lean == "R"]
    rows = []
    for k in list(CODEBOOK) + list(GROUPS):
        t = ttest_ind(R[k], L[k], equal_var=False)
        rows.append({"code": k, "topic": SHORT.get(k, k), "L": L[k].mean(), "R": R[k].mean(), "diff": R[k].mean() - L[k].mean(),
                     "se": np.sqrt(L[k].var() / len(L) + R[k].var() / len(R)), "p": t.pvalue})
    LR = pd.DataFrame(rows); LR.to_csv(OUT / "left_right_topics.csv", index=False)
    md.append(f"\n## Left versus right ({len(L)} liberal and {len(R)} conservative shows by the direction score's side; show means over years, Welch t)\n")
    md.append("| code | topic | liberal | conservative | R minus L | se | p |\n|---|---|---|---|---|---|---|")
    for r in LR.sort_values("diff").itertuples():
        md.append(f"| {r.code} | {r.topic} | {r.L:.1%} | {r.R:.1%} | {r.diff:+.1%} | {r.se:.1%} | {r.p:.3f} |")
    # ---- agenda and position
    W = wide.dropna(subset=["nominate_scale"]).copy(); W["abs"] = W.nominate_scale.abs()
    md.append(f"\n## Agenda and position ({len(W):,} show-years with a pairwise position)\n")
    md.append("| quantity | Spearman with position | with distance from midpoint |\n|---|---|---|")
    for k in ["policy", "elections and scandals", "politics without policy", "P", "M", "entertainment and personal", "ads and housekeeping", "hhi", "hhi_policy", "9", "2", "19", "12", "1"]:
        md.append(f"| {SHORT.get(k, k)} | {spearmanr(W[k], W.nominate_scale).statistic:+.2f} | {spearmanr(W[k], W['abs']).statistic:+.2f} |")
    # the midpoint puzzle: liberal-side shows near the midpoint vs further out
    Wl = W[W.lean == "L"]; near = Wl[Wl.nominate_scale > -0.2]; far = Wl[Wl.nominate_scale <= -0.4]
    md.append(f"\nLiberal-side shows near the midpoint (position above -0.20, {len(near)} show-years) against those at or beyond -0.40 ({len(far)} show-years): politics-without-policy share {near['politics without policy'].mean():.1%} vs {far['politics without policy'].mean():.1%}; elections and scandals {near['elections and scandals'].mean():.1%} vs {far['elections and scandals'].mean():.1%}; policy {near.policy.mean():.1%} vs {far.policy.mean():.1%}.\n")
    # ---- top shows by group
    Sy = wide[wide.year >= 2024].groupby(["collection_id", "show_name"])[list(GROUPS) + ["N"]].mean().reset_index()
    Sy = Sy[Sy.N >= 60]
    for g in ["politics without policy", "elections and scandals", "policy", "entertainment and personal", "ads and housekeeping"]:
        top = Sy.sort_values(g, ascending=False).head(8)
        md.append(f"\nHighest **{g}** share, 2024-2026 (shows with at least 60 sampled chunks a year): " + "; ".join(f"{r['show_name']} {r[g]:.0%}" for _, r in top.iterrows()) + ".")
    # ---- figures
    order = [k for k in LR.sort_values("diff").code if k in CODEBOOK and k != "X"]
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    y = np.arange(len(order))
    sub = LR.set_index("code").loc[order]
    ax.barh(y, sub["diff"] * 100, xerr=1.96 * sub.se * 100, color=[RED if v > 0 else BLUE for v in sub["diff"]], height=0.62, error_kw={"ecolor": GRAY, "lw": 0.8, "capsize": 0})
    ax.set_yticks(y); ax.set_yticklabels([SHORT[k] for k in order]); ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("conservative minus liberal shows, percentage points of sampled content (95% CI)", fontsize=8.5)
    ax.set_title("Coverage share by side", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "agenda_left_right.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for lab, col in [("L", BLUE), ("R", RED)]:
        q = W[W.lean == lab]
        ax.scatter(q.nominate_scale, q["politics without policy"] * 100, s=12, color=col, alpha=0.5, lw=0, label={"L": "liberal shows", "R": "conservative shows"}[lab])
    q = W[W.lean.isna()]; ax.scatter(q.nominate_scale, q["politics without policy"] * 100, s=12, color=GRAY, alpha=0.5, lw=0, label="unclassified")
    ax.set_xlabel("pairwise position (NOMINATE units)"); ax.set_ylabel("general politics + media criticism, % of sampled content")
    ax.set_title("Politics without policy, against position", loc="left", fontsize=11, color=INK); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "agenda_vs_position.png", dpi=170); plt.close(fig)
    # stacked composition by side and year
    comp = wide.groupby(["lean", "year"])[list(GROUPS)].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), sharey=True, gridspec_kw={"wspace": 0.08})
    cols = [AQUA, ORANGE, RED, BLUE, GRAY]
    for ax, lab, title in zip(axes, ["L", "R"], ["liberal shows", "conservative shows"]):
        q = comp[comp.lean == lab].set_index("year"); bottom = np.zeros(len(q))
        for g, c in zip(GROUPS, cols):
            ax.bar(q.index, q[g] * 100, bottom=bottom, color=c, width=0.8, label=g, lw=0); bottom += q[g].values * 100
        ax.set_title(title, loc="left", fontsize=10, color=INK); ax.set_xticks(q.index); ax.tick_params(axis="x", labelsize=7.5)
    axes[0].set_ylabel("% of sampled content"); axes[1].legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, -0.12), ncol=3)
    fig.suptitle("Composition of sampled content by side and year", x=0.01, y=1.04, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "agenda_composition.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    md.append("\n## Figures\n\n- figures/agenda_left_right.png: conservative minus liberal coverage share by topic, 95% CI.\n- figures/agenda_vs_position.png: politics-without-policy share against pairwise position.\n- figures/agenda_composition.png: grouped composition by side and year.\n")
    md.append("## Validation status\n\nThe gold sheet (data/output/agenda/gold_sheet.csv, 300 simple-random chunks) is not yet coded. Per-code precision and recall, chance-corrected agreement, and the design-based correction of the pooled and by-side shares (`agenda.py dsl`) follow once it is.\n")
    (ROOT / "results/agenda.md").write_text("\n".join(md) + "\n")
    print(f"show-years: {len(wide):,}; chunks per show-year median {wide.N.median():.0f}; wrote results/agenda.md and 3 figures")
    print(LR.sort_values("diff")[["code", "L", "R", "diff", "p"]].round(3).to_string(index=False))


# ----------------------------------------------------------------------------- dsl
def cmd_dsl(args):
    """Validation against the hand-coded gold sample and design-based supervised learning (Egami, Hinck, Stewart & Wei 2023)
    with the LLM label as the predictor: for each code k, Y_i = 1[gold_i == k], Yhat_i = 1[llm_i == k]; the corrected share is
    mean(Yhat) + mean over the gold sample of (Y - Yhat), with its sampling variance from the gold residuals (simple random
    sample, so pi_i = n_gold / N). Two gold columns: gold_primary (blind first pass) and gold_final (adjudicated second pass in
    which the coder saw the three model codes on the disagreements and kept or changed her call). Agreement is reported at the
    fine level (28 codes) and at the five-group level (GROUPS)."""
    from sklearn.metrics import cohen_kappa_score
    d = load_codes()
    g = pd.read_csv(OUT / "gold_sheet.csv", dtype=str)
    g = g[g.gold_primary.fillna("").str.strip() != ""]
    if g.empty: print("gold sheet has no codes yet"); return
    if "gold_final" not in g: g["gold_final"] = g.gold_primary
    g["gold_final"] = g.gold_final.fillna(g.gold_primary)
    m = g.merge(d[["chunk_id", "primary", "lean"]], on="chunk_id")
    for c in ("gold_primary", "gold_final", "primary"): m[c] = m[c].str.strip()
    models = {"gpt-5.4-mini (production)": m.primary}
    mp = OUT / "gold_models_300.csv"
    if mp.exists():
        mm = pd.read_csv(mp, dtype=str).set_index("chunk_id").reindex(m.chunk_id)
        for c in ("gpt-5.4", "gpt-5.5"):
            if c in mm: models[c] = mm[c].values
    grp = {k: gname for gname, ks in GROUPS.items() for k in ks}
    def G(x): return pd.Series(x).map(grp).fillna("other").values
    def pol(x): return pd.Series(x).map(lambda k: "policy" if k in pi.CAP else "non-policy").values
    n = len(m); changed = (m.gold_primary != m.gold_final).sum()
    md = [f"# Agenda codes: validation and corrected shares\n",
          f"Gold sample: {n} simple-random chunks from the frozen 152,152-chunk sample, hand-coded blind (gold_primary), then adjudicated "
          f"(gold_final): on the {changed} segments where the blind code differed from the model majority the coder saw the three model codes "
          f"and kept or changed her call. Production labels are gpt-5.4-mini; gpt-5.4 and gpt-5.5 coded the same {n} segments with the same prompt.\n",
          "## Agreement with the coder\n",
          "| model | gold | exact | kappa (28 codes) | kappa (5 groups) | kappa (policy vs non) |", "|---|---|---|---|---|---|"]
    for name, lab in models.items():
        for gcol in ("gold_primary", "gold_final"):
            y = m[gcol].values
            md.append(f"| {name} | {'blind' if gcol == 'gold_primary' else 'adjudicated'} | {(y == lab).mean():.1%} | "
                      f"{cohen_kappa_score(y, lab):.2f} | {cohen_kappa_score(G(y), G(lab)):.2f} | {cohen_kappa_score(pol(y), pol(lab)):.2f} |")
    names = list(models); md.append("\nBetween models (fine kappa): " + "; ".join(
        f"{a} vs {b} {cohen_kappa_score(models[a], models[b]):.2f}" for i, a in enumerate(names) for b in names[i + 1:]) + ".\n")
    md.append(f"Blind vs adjudicated coder: exact {(m.gold_primary == m.gold_final).mean():.1%}, kappa {cohen_kappa_score(m.gold_primary, m.gold_final):.2f}; "
              f"group kappa {cohen_kappa_score(G(m.gold_primary), G(m.gold_final)):.2f}.\n")
    # where did the adjudication go: toward the production model, toward another model, or a fresh code
    ch = m[m.gold_primary != m.gold_final]
    if len(ch) and "gpt-5.4" in models:
        allm = pd.DataFrame({k: v for k, v in models.items()}, index=m.index).loc[ch.index]
        to_mini = (np.asarray(ch.gold_final.tolist(), dtype=object) == allm.iloc[:, 0].to_numpy(dtype=object)).mean()
        to_any = (allm.to_numpy(dtype=object) == np.asarray(ch.gold_final.tolist(), dtype=object)[:, None]).any(axis=1).mean()
        md.append(f"Of the {len(ch)} changed codes, {to_mini:.0%} moved to the production model's code and {to_any:.0%} to a code one of the three models gave; "
                  f"the rest are fresh codes.\n")
    md.append("## Per code, adjudicated gold, production model\n")
    md.append("| code | topic | gold n | precision | recall | naive share | DSL share | se |\n|---|---|---|---|---|---|---|---|")
    N = len(d)
    for k in CODEBOOK:
        Y = (m.gold_final == k).astype(float); Yh = (m.primary == k).astype(float)
        tp = ((Y == 1) & (Yh == 1)).sum()
        prec = tp / max(Yh.sum(), 1); rec = tp / max(Y.sum(), 1)
        naive = (d.primary == k).mean()
        resid = Y - Yh
        dsl = naive + resid.mean(); se = np.sqrt(resid.var(ddof=1) / n + naive * (1 - naive) / N)
        md.append(f"| {k} | {SHORT[k]} | {int(Y.sum())} | {prec:.2f} | {rec:.2f} | {naive:.1%} | {dsl:.1%} | {se:.1%} |")
    md.append("\n## Per group, adjudicated gold, production model\n")
    md.append("| group | gold n | precision | recall | naive share | DSL share | se | blind-gold DSL share |\n|---|---|---|---|---|---|---|---|")
    gd = G(d.primary.values); gm = G(m.primary.values); gy = G(m.gold_final.values); gb = G(m.gold_primary.values)
    for gname in GROUPS:
        Y = (gy == gname).astype(float); Yh = (gm == gname).astype(float); Yb = (gb == gname).astype(float)
        tp = ((Y == 1) & (Yh == 1)).sum(); prec = tp / max(Yh.sum(), 1); rec = tp / max(Y.sum(), 1)
        naive = (gd == gname).mean(); resid = Y - Yh
        dsl = naive + resid.mean(); se = np.sqrt(resid.var(ddof=1) / n + naive * (1 - naive) / N)
        dslb = naive + (Yb - Yh).mean()
        md.append(f"| {gname} | {int(Y.sum())} | {prec:.2f} | {rec:.2f} | {naive:.1%} | {dsl:.1%} | {se:.1%} | {dslb:.1%} |")
    (ROOT / "results/agenda_validation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("embed")
    s = sub.add_parser("cluster"); s.add_argument("--k", type=int, default=100); s.add_argument("--dims", type=int, default=64)
    sub.add_parser("name")
    s = sub.add_parser("code"); s.add_argument("--workers", type=int, default=16); s.add_argument("--tpm", type=int, default=2_000_000)
    s.add_argument("--tokens-per-call", type=int, default=700); s.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("sheet"); s.add_argument("--n", type=int, default=300)
    sub.add_parser("shares"); sub.add_parser("dsl")
    args = ap.parse_args()
    {"embed": cmd_embed, "cluster": cmd_cluster, "name": cmd_name, "code": cmd_code, "sheet": cmd_sheet, "shares": cmd_shares, "dsl": cmd_dsl}[args.cmd](args)


if __name__ == "__main__":
    main()
