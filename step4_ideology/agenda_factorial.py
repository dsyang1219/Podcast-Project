#!/usr/bin/env python3
"""Topic coding head to head: two codebooks x five prompting methods x two models on the 300 hand-coded gold chunks.

Codebooks
  ours  CAP major topics + six podcast codes (agenda.CODEBOOK), prompt agenda_unit_test.PROMPT_V2.
  penn  the Media Bias Detector's 36 topics (data/external/penn_mbd/taxonomy.csv), with the Detector's published topic
        prompt (methodology page, "Category/Topic/Subtopic", model GPT-4o), 'news article' replaced by 'podcast transcript segment'.
Methods
  zero      codebook in the prompt, one label (Penn's protocol; our production protocol).
  zero_none zero plus an explicit 'NONE: no listed topic fits' option (codebook fit).
  context   zero plus the neighbouring chunks before and after the target (about 2,000 characters).
  exemplar  zero plus one labelled example segment per code inside the prompt. Examples are gold chunks from the other
            folds (5-fold by chunk id) whose label is confirmed by the coder and by both models' zero-shot labels; for the
            Penn codebook 'confirmed by the coder' means the chunk's CAP gold code crosswalks to that Penn topic.
  relative  the example set only, no definitions: 'which example is this segment most like?' Codes without an example
            cannot be chosen.
Gold: gold_primary (blind) and gold_final (adjudicated). Penn labels are scored at a common five-group level through the
crosswalk below; our labels at the fine level and at the same common level.

    .venv/bin/python step4_ideology/agenda_factorial.py [--models gpt-5.4-mini-2026-03-17,gpt-5.4] [--workers 8]
"""
import argparse, csv, gzip, hashlib, json, random, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step4_ideology"))
import agenda, pairwise_scale as ps, score_ideology  # noqa: E402
from agenda_unit_test import PROMPT_V2  # noqa: E402
from pairwise_scale import ask, client, jschema  # noqa: E402

OUT = agenda.OUT
LAB = OUT / "factorial_labels.jsonl"
PENN_TAX = ROOT / "data/external/penn_mbd/taxonomy.csv"
PRICES = {"gpt-5.4-mini-2026-03-17": (0.25e-6, 2.0e-6), "gpt-5.4": (2.5e-6, 15e-6)}   # $/token, output price approximate for gpt-5.4
SEED = 20261216
NONE = "NONE"

# ---------------------------------------------------------------- Penn taxonomy and the crosswalk to a common level
def penn_taxonomy():
    rows = list(csv.reader(open(PENN_TAX, encoding="utf-8")))[1:]
    cat = None; topics = {}
    for r in rows:
        if r[0].strip(): cat = r[0].strip()
        t = r[1].strip()
        if t: topics[t] = {"category": cat, "subtopics": [x.strip() for x in r[2:] if x.strip()]}
    return topics

# common five-group level used to score both codebooks against the CAP gold
COMMON_OURS = {**{k: "policy" for k in agenda.pi.CAP if k not in ("20a", "20b", "20c")},
               "20a": "elections", "20b": "government and politicians", "20c": "government and politicians", "P": "government and politicians",
               "23": "culture and entertainment", "E": "culture and entertainment", "B": "culture and entertainment",
               "M": "no home", "A": "no home", "X": "no home", NONE: "no home"}
COMMON_PENN = {"War and International Conflict": "policy", "Crime": "policy", "Guns": "policy", "Immigration": "policy", "Environment": "policy",
               "Taxes": "policy", "Education": "policy", "Foreign Policy": "policy", "Reproductive Rights": "policy", "Healthcare": "policy",
               "LGBTQ": "policy", "Transportation": "policy", "Business": "policy", "Economy": "policy", "Science": "policy", "Technology": "policy",
               "Elections": "elections",
               "Biden Administration": "government and politicians", "Trump Administration": "government and politicians",
               "Politician": "government and politicians", "Democracy": "government and politicians",
               "Animals": "culture and entertainment", "Arts and Entertainment": "culture and entertainment", "Celebrity": "culture and entertainment",
               "Religion": "culture and entertainment", "Health and Wellness": "culture and entertainment", "Culture and Lifestyle - Other": "culture and entertainment",
               "Sports - Baseball": "culture and entertainment", "Sports - Basketball": "culture and entertainment", "Sports - Football": "culture and entertainment",
               "Sports - Other": "culture and entertainment",
               "Incidents": "no home", "Disasters": "no home", NONE: "no home"}
# CAP code -> Penn topics it may legitimately land in (for exemplar confirmation)
CAP_TO_PENN = {"1": {"Economy", "Taxes"}, "2": {"Reproductive Rights", "LGBTQ", "Guns", "Democracy"}, "3": {"Healthcare", "Health and Wellness"},
               "4": {"Environment", "Business"}, "5": {"Economy", "Business"}, "6": {"Education"}, "7": {"Environment"}, "8": {"Environment", "Business", "Economy"},
               "9": {"Immigration"}, "10": {"Transportation"}, "12": {"Crime", "Guns"}, "13": {"Economy", "Healthcare"}, "14": {"Business", "Economy"},
               "15": {"Business", "Economy"}, "16": {"War and International Conflict", "Foreign Policy"}, "17": {"Technology", "Science"},
               "18": {"Economy", "Foreign Policy"}, "19": {"War and International Conflict", "Foreign Policy"}, "20a": {"Elections"},
               "20b": {"Crime", "Politician", "Trump Administration", "Biden Administration"}, "20c": {"Trump Administration", "Biden Administration", "Democracy", "Politician"},
               "21": {"Environment"}, "23": {"Religion", "Arts and Entertainment", "Culture and Lifestyle - Other"},
               "P": {"Politician", "Trump Administration", "Biden Administration", "Democracy"}, "M": set(),
               "E": {"Arts and Entertainment", "Celebrity", "Religion", "Sports - Baseball", "Sports - Basketball", "Sports - Football", "Sports - Other", "Health and Wellness", "Animals"},
               "B": {"Culture and Lifestyle - Other", "Health and Wellness"}, "A": set(), "X": set()}

PENN_PROMPT = """The following is a podcast transcript segment. Read it and perform the task that follows. Respond with a JSON object of key-value pairs.
####################
{article}
####################
Task: Classify the segment into one of the listed topics.
Instruction: Try your best to bucket the segment into one of these topics. DO NOT write anything that is not listed.{extra}
Key: "topic"
Value: One of: {topic_list}.
Do not return anything except the JSON object of key-value pairs as output."""
PENN_SYSTEM = "Return only valid JSON."

RELATIVE_PROMPT = """Below are example podcast transcript segments, each labelled with a code. Then a target segment.
Decide which example the target segment is most similar to in subject matter, and return that example's code. Judge by what the segment is about, not by tone or speaker.

Examples:
{examples}

Target segment:
{segment}"""


def fold(cid): return int(hashlib.md5(cid.encode()).hexdigest(), 16) % 5


def load_gold():
    g = pd.read_csv(OUT / "gold_sheet.csv", dtype=str)
    g = g[g.gold_primary.fillna("").str.strip() != ""].copy()
    g["gold_final"] = g.gold_final.fillna(g.gold_primary)
    d = agenda.load_codes()[["chunk_id", "primary"]].rename(columns={"primary": "v1_production"})
    g = g.merge(d, on="chunk_id", how="left")
    g["fold"] = g.chunk_id.map(fold)
    return g.reset_index(drop=True)


def load_neighbours(g):
    want = set()
    for cid in g.chunk_id:
        e, n = cid.rsplit("_", 1); n = int(n); want.update({f"{e}_{n - 1}", f"{e}_{n + 1}"})
    nb = {}
    csv.field_size_limit(10_000_000)
    with gzip.open(ROOT / "data/output/scoring_chunks.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["chunk_id"] in want: nb[r["chunk_id"]] = r["text"]
    return nb


class Store:
    def __init__(self):
        self.d = {}
        if LAB.exists():
            for line in open(LAB):
                r = json.loads(line); self.d[(r["model"], r["codebook"], r["method"], r["chunk_id"])] = r["label"]
        self.f = open(LAB, "a")
    def get(self, *k): return self.d.get(k)
    def put(self, model, codebook, method, cid, label):
        self.d[(model, codebook, method, cid)] = label
        self.f.write(json.dumps({"model": model, "codebook": codebook, "method": method, "chunk_id": cid, "label": label}) + "\n"); self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt-5.4-mini-2026-03-17,gpt-5.4"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report-only", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    models = args.models.split(",")
    g = load_gold()
    if args.limit: g = g.head(args.limit).copy()
    print(f"gold chunks: {len(g)}")
    tax = penn_taxonomy(); penn_topics = list(tax); print(f"penn topics: {len(penn_topics)}")
    assert set(penn_topics) <= set(COMMON_PENN), set(penn_topics) - set(COMMON_PENN)
    store = Store()
    if not args.report_only:
        nb = load_neighbours(g); print(f"neighbours: {len(nb)}")
        oc = client(); score_ideology.MIN_INTERVAL = 0.05
        ours_topics = "\n".join(f"{k}: {v.split(' (discovery')[0]}" for k, v in agenda.CODEBOOK.items())
        ours_topics_none = ours_topics + f"\n{NONE}: no listed topic fits this segment"
        penn_list = ", ".join(penn_topics); penn_list_none = penn_list + f", {NONE} (no listed topic fits)"

        def ctx(r):
            e, n = r.chunk_id.rsplit("_", 1); n = int(n)
            return nb.get(f"{e}_{n - 1}", "")[-700:], nb.get(f"{e}_{n + 1}", "")[:700]

        def build(codebook, method, r, examples=None):
            seg = str(r.text)[:1200]
            if codebook == "ours":
                if method == "zero": return agenda.SYSTEM_CODE, PROMPT_V2.format(context=f"\nSegment:\n{seg}\n", topics=ours_topics), list(agenda.CODEBOOK)
                if method == "zero_none": return agenda.SYSTEM_CODE, PROMPT_V2.format(context=f"\nSegment:\n{seg}\n", topics=ours_topics_none), list(agenda.CODEBOOK) + [NONE]
                if method == "context":
                    b, a = ctx(r)
                    return agenda.SYSTEM_CODE, PROMPT_V2.format(context=f"\nThe segment to code is between the markers. The text before and after it is context only.\n\n[before] {b}\n\n<<< SEGMENT >>>\n{seg}\n<<< END >>>\n\n[after] {a}\n", topics=ours_topics), list(agenda.CODEBOOK)
                if method == "exemplar":
                    ex = "\n\n".join(f"[{c}] {t}" for c, t in examples)
                    return agenda.SYSTEM_CODE, PROMPT_V2.format(context=f"\nExamples of segments already coded (one per code where available):\n\n{ex}\n\nSegment to code:\n{seg}\n", topics=ours_topics), list(agenda.CODEBOOK)
                if method == "relative":
                    ex = "\n\n".join(f"[{c}] {t}" for c, t in examples)
                    return agenda.SYSTEM_CODE, RELATIVE_PROMPT.format(examples=ex, segment=seg), [c for c, _ in examples]
            else:
                if method == "zero": return PENN_SYSTEM, PENN_PROMPT.format(article=seg, extra="", topic_list=penn_list), penn_topics
                if method == "zero_none": return PENN_SYSTEM, PENN_PROMPT.format(article=seg, extra=f" If no listed topic fits, answer {NONE}.", topic_list=penn_list_none), penn_topics + [NONE]
                if method == "context":
                    b, a = ctx(r)
                    art = f"[context before] {b}\n\n<<< SEGMENT TO CLASSIFY >>>\n{seg}\n<<< END >>>\n\n[context after] {a}"
                    return PENN_SYSTEM, PENN_PROMPT.format(article=art, extra=" Classify the segment between the markers; the text before and after is context only.", topic_list=penn_list), penn_topics
                if method == "exemplar":
                    ex = "\n\n".join(f"[{c}] {t}" for c, t in examples)
                    return PENN_SYSTEM, PENN_PROMPT.format(article=seg, extra=f"\nExamples of segments already classified (one per topic where available):\n\n{ex}\n", topic_list=penn_list), penn_topics
                if method == "relative":
                    ex = "\n\n".join(f"[{c}] {t}" for c, t in examples)
                    return PENN_SYSTEM, RELATIVE_PROMPT.format(examples=ex, segment=seg), [c for c, _ in examples]
            raise ValueError(method)

        usage = defaultdict(lambda: {"in": 0, "out": 0})
        def run(model, codebook, method, example_fn=None):
            before = dict(score_ideology._usage)
            todo = [r for r in g.itertuples() if store.get(model, codebook, method, r.chunk_id) is None]
            if not todo: return
            ps.MODEL = model; mt = 48 if "mini" in model else 2000
            print(f"  {model} {codebook} {method}: {len(todo)} calls", flush=True)
            def one(r):
                sysm, prompt, enum = build(codebook, method, r, example_fn(r) if example_fn else None)
                key = "primary" if codebook == "ours" else "topic"
                res = ask(oc, sysm, prompt, jschema("topic", {key: {"type": "string", "enum": enum}}), mt)
                return r.chunk_id, (res or {}).get(key)
            with ThreadPoolExecutor(args.workers) as ex:
                for cid, lab in ex.map(one, todo): store.put(model, codebook, method, cid, lab)
            usage[model]["in"] += score_ideology._usage["in"] - before["in"]; usage[model]["out"] += score_ideology._usage["out"] - before["out"]

        # pass 1: zero-shot everywhere (needed to confirm exemplars)
        for m in models:
            for cb in ("ours", "penn"):
                for meth in ("zero", "zero_none", "context"): run(m, cb, meth)
        # exemplar pools: gold chunk confirmed by coder (exact / crosswalk) and by both models' zero-shot labels
        rng = random.Random(SEED)
        def pool(codebook):
            p = defaultdict(list)
            for r in g.itertuples():
                labs = {store.get(m, codebook, "zero", r.chunk_id) for m in models}
                if len(labs) != 1: continue
                lab = labs.pop()
                if lab is None: continue
                ok = (lab == r.gold_primary) if codebook == "ours" else (lab in CAP_TO_PENN.get(r.gold_primary, set()))
                if ok: p[lab].append((r.fold, str(r.text)[:500].replace("\n", " ")))
            for k in p: rng.shuffle(p[k])
            return p
        pools = {cb: pool(cb) for cb in ("ours", "penn")}
        codes = {"ours": list(agenda.CODEBOOK), "penn": penn_topics}
        for cb in pools:
            have = [c for c in codes[cb] if pools[cb][c]]
            print(f"  exemplar pool {cb}: {len(have)} of {len(codes[cb])} codes have a confirmed example; missing {[c for c in codes[cb] if c not in have]}")
        json.dump({cb: {c: len(v) for c, v in pools[cb].items()} for cb in pools}, open(OUT / "factorial_pools.json", "w"), indent=1)
        def examples_for(codebook):
            def fn(r):
                out = []
                for c in codes[codebook]:
                    cand = [t for f, t in pools[codebook][c] if f != r.fold]
                    if cand: out.append((c, cand[0]))
                return out
            return fn
        for m in models:
            for cb in ("ours", "penn"):
                for meth in ("exemplar", "relative"): run(m, cb, meth, examples_for(cb))
        for m, u in usage.items():
            pi_, po_ = PRICES.get(m, (0, 0)); print(f"{m}: tokens in {u['in']:,} out {u['out']:,} ~ ${u['in'] * pi_ + u['out'] * po_:.2f}")

    # ---------------------------------------------------------------- report
    methods = ["zero", "zero_none", "context", "exemplar", "relative"]
    rows = []; dist = []
    for m in models:
        for cb in ("ours", "penn"):
            for meth in methods:
                lab = g.chunk_id.map(lambda c: store.get(m, cb, meth, c))
                ok = lab.notna()
                if ok.sum() == 0: continue
                common = COMMON_OURS if cb == "ours" else COMMON_PENN
                lc = lab[ok].map(common); gc = g.gold_primary[ok].map(COMMON_OURS); gf = g.gold_final[ok].map(COMMON_OURS)
                row = {"model": m, "codebook": cb, "method": meth, "n": int(ok.sum()), "none_rate": float((lab[ok] == NONE).mean()),
                       "common_kappa_blind": cohen_kappa_score(gc, lc), "common_kappa_adj": cohen_kappa_score(gf, lc),
                       "common_exact_blind": float((gc == lc).mean())}
                if cb == "ours":
                    row.update(fine_kappa_blind=cohen_kappa_score(g.gold_primary[ok], lab[ok]), fine_kappa_adj=cohen_kappa_score(g.gold_final[ok], lab[ok]),
                               fine_exact_blind=float((g.gold_primary[ok] == lab[ok]).mean()))
                rows.append(row)
                for c, k in Counter(lab[ok]).items(): dist.append({"model": m, "codebook": cb, "method": meth, "label": c, "share": k / ok.sum()})
    # reference: production v1 labels
    ok = g.v1_production.notna(); lab = g.v1_production[ok]
    rows.insert(0, {"model": "gpt-5.4-mini-2026-03-17", "codebook": "ours", "method": "v1 production", "n": int(ok.sum()), "none_rate": 0.0,
                    "common_kappa_blind": cohen_kappa_score(g.gold_primary[ok].map(COMMON_OURS), lab.map(COMMON_OURS)),
                    "common_kappa_adj": cohen_kappa_score(g.gold_final[ok].map(COMMON_OURS), lab.map(COMMON_OURS)),
                    "common_exact_blind": float((g.gold_primary[ok].map(COMMON_OURS) == lab.map(COMMON_OURS)).mean()),
                    "fine_kappa_blind": cohen_kappa_score(g.gold_primary[ok], lab), "fine_kappa_adj": cohen_kappa_score(g.gold_final[ok], lab),
                    "fine_exact_blind": float((g.gold_primary[ok] == lab).mean())})
    R = pd.DataFrame(rows); R.to_csv(OUT / "factorial_results.csv", index=False)
    D = pd.DataFrame(dist); D.to_csv(OUT / "factorial_label_shares.csv", index=False)

    # where does the coder's content land under each codebook (zero-shot, first model)
    m0 = models[0]
    flow = []
    for cb in ("ours", "penn"):
        lab = g.chunk_id.map(lambda c: store.get(m0, cb, "zero", c))
        for grp in ["policy", "elections", "government and politicians", "culture and entertainment", "no home"]:
            sel = g.gold_primary.map(COMMON_OURS) == grp
            if sel.sum() == 0: continue
            cnt = Counter(lab[sel].dropna()); tot = sum(cnt.values())
            top = ", ".join(f"{k} {v / tot:.0%}" for k, v in cnt.most_common(4))
            flow.append({"codebook": cb, "gold group": grp, "n": int(sel.sum()), "top destinations": top,
                         "share kept in group": float(lab[sel].map(COMMON_OURS if cb == "ours" else COMMON_PENN).eq(grp).mean())})
    F = pd.DataFrame(flow)
    # fine-level flow for the no-home codes under Penn
    nh = []
    lab = g.chunk_id.map(lambda c: store.get(m0, "penn", "zero", c))
    for code in ["A", "B", "M", "P", "20b", "20c", "23", "E", "X"]:
        sel = g.gold_primary == code
        if sel.sum() == 0: continue
        cnt = Counter(lab[sel].dropna()); tot = max(sum(cnt.values()), 1)
        nh.append({"gold code": f"{code} {agenda.SHORT[code]}", "n": int(sel.sum()), "Penn zero-shot destinations": ", ".join(f"{k} {v / tot:.0%}" for k, v in cnt.most_common(4))})
    NH = pd.DataFrame(nh)

    gold_common = g.gold_primary.map(COMMON_OURS).value_counts(normalize=True)
    md = ["# Topic coding head to head: two codebooks, five prompting methods, two models\n",
          f"{len(g)} simple-random gold chunks, hand-coded blind (gold_primary) and adjudicated (gold_final). Our codebook: CAP + six podcast codes, prompt v2. "
          "Penn codebook: the Media Bias Detector's 36 topics with its published topic prompt, 'news article' replaced by 'podcast transcript segment'. "
          "Penn labels are scored through a crosswalk at a common five-group level (policy; elections; government and politicians; culture and entertainment; no home). "
          "Exemplars: one confirmed gold chunk per code from the other folds (5-fold); pools in data/output/agenda/factorial_pools.json.\n",
          "## Agreement with the coder\n",
          "| model | codebook | method | n | fine kappa blind | fine kappa adj | common kappa blind | common kappa adj | common exact | NONE rate |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        fk = f"{r.fine_kappa_blind:.2f}" if r.codebook == "ours" else "-"; fa = f"{r.fine_kappa_adj:.2f}" if r.codebook == "ours" else "-"
        md.append(f"| {r.model.replace('-2026-03-17', '')} | {r.codebook} | {r.method} | {r.n} | {fk} | {fa} | {r.common_kappa_blind:.2f} | {r.common_kappa_adj:.2f} | {r.common_exact_blind:.0%} | {r.none_rate:.0%} |")
    md += ["\n## Expected versus realized: common-level shares, blind gold against each zero-shot codebook\n",
           "| group | gold | " + " | ".join(f"{cb} {m.replace('-2026-03-17', '')}" for m in models for cb in ("ours", "penn")) + " |",
           "|---|---|" + "---|" * (2 * len(models))]
    for grp in ["policy", "elections", "government and politicians", "culture and entertainment", "no home"]:
        cells = []
        for m in models:
            for cb in ("ours", "penn"):
                lab = g.chunk_id.map(lambda c: store.get(m, cb, "zero", c)).dropna()
                cells.append(f"{lab.map(COMMON_OURS if cb == 'ours' else COMMON_PENN).eq(grp).mean():.0%}")
        md.append(f"| {grp} | {gold_common.get(grp, 0):.0%} | " + " | ".join(cells) + " |")
    md += [f"\n## Where the coder's content lands, zero-shot, {m0.replace('-2026-03-17', '')}\n",
           "| codebook | gold group | n | kept in group | top destinations |", "|---|---|---|---|---|"]
    for r in F.itertuples(): md.append(f"| {r.codebook} | {r._2} | {r.n} | {r._5:.0%} | {r._4} |")
    md += ["\nFine level, Penn zero-shot destinations of our non-issue codes:\n", "| gold code | n | Penn destinations |", "|---|---|---|"]
    for r in NH.itertuples(): md.append(f"| {r._1} | {r.n} | {r._3} |")
    md += ["\n## Penn zero-shot topic distribution on podcast chunks\n", "| Penn topic | category | share |", "|---|---|---|"]
    lab = g.chunk_id.map(lambda c: store.get(m0, "penn", "zero", c)).dropna()
    for k, v in lab.value_counts(normalize=True).items(): md.append(f"| {k} | {tax.get(k, {}).get('category', '-')} | {v:.1%} |")
    md += ["\n## Figure\n", "figures/agenda_factorial.png: left, common-level kappa against the blind gold by prompting method, both codebooks and models; "
           "right, expected (gold) against realized shares at the common level for each zero-shot codebook (gpt-5.4)."]
    (ROOT / "results/agenda_factorial.md").write_text("\n".join(md) + "\n")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    col = {"ours": "#1f4e79", "penn": "#c8601a"}; mk = {models[0]: "o", models[-1]: "s"}; ls = {models[0]: "--", models[-1]: "-"}
    x = np.arange(len(methods))
    for m in models:
        for cb in ("ours", "penn"):
            sub = R[(R.model == m) & (R.codebook == cb) & (R.method.isin(methods))].set_index("method").reindex(methods)
            a1.plot(x, sub.common_kappa_blind, marker=mk[m], ls=ls[m], color=col[cb], ms=6, lw=1.6,
                    label=f"{'CAP + podcast codes' if cb == 'ours' else 'Penn 33 topics'}, {m.replace('-2026-03-17', '')}")
    a1.set_xticks(x); a1.set_xticklabels(["codebook\nonly", "+ none\noption", "+ context", "+ one example\nper code", "examples\nonly"], fontsize=8.5)
    a1.set_ylabel("Cohen's kappa, five common groups, blind gold"); a1.set_ylim(0, 0.75); a1.grid(axis="y", color="#eee"); a1.spines[["top", "right"]].set_visible(False)
    a1.legend(fontsize=7.5, frameon=False, loc="lower left"); a1.set_title("Agreement with the blind hand codes, by prompting method", fontsize=10, loc="left")
    grps = ["policy", "elections", "government and politicians", "culture and entertainment", "no home"]
    mref = models[-1]
    sh = {"gold": [gold_common.get(gq, 0) for gq in grps]}
    for cb in ("ours", "penn"):
        lab = g.chunk_id.map(lambda c: store.get(mref, cb, "zero", c)).dropna().map(COMMON_OURS if cb == "ours" else COMMON_PENN)
        sh[cb] = [lab.eq(gq).mean() for gq in grps]
    w = 0.26; xx = np.arange(len(grps))
    a2.bar(xx - w, sh["gold"], w, color="#8a8a8a", label="hand-coded (expected)")
    a2.bar(xx, sh["ours"], w, color=col["ours"], label="CAP + podcast codes, realized")
    a2.bar(xx + w, sh["penn"], w, color=col["penn"], label="Penn 33 topics, realized")
    a2.set_xticks(xx); a2.set_xticklabels(["policy", "elections", "government,\npoliticians", "culture,\nentertainment", "no home\n(ads, banter,\nmedia)"], fontsize=8.5)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); a2.grid(axis="y", color="#eee"); a2.spines[["top", "right"]].set_visible(False)
    a2.legend(fontsize=7.5, frameon=False); a2.set_title(f"Where 300 podcast segments land, zero-shot, {mref}", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(ROOT / "figures/agenda_factorial.png", dpi=170); plt.close(fig)
    print("\n".join(md[:5 + len(R)]))
    print(f"\ncost this run ${ps.cost():.2f} at mini prices; see token counts above")


if __name__ == "__main__":
    main()
