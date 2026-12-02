#!/usr/bin/env python3
"""Partisan strength of a passage: a frontier-model benchmark and cheaper scalers, compared.

Working definition (see REFERENCES in the report): the degree to which the speaker talks as a committed member of
one political side, regardless of which side and regardless of how extreme the policy positions are. Four
observable markers, each rated separately:
  one_sided   0-2  only one side's positions and frames are presented as valid (media slant; integrative complexity)
  team        0-2  party/side spoken of as "we" vs "they", politics as a team contest, loyalty (expressive partisanship)
  derogation  0-2  the other side characterised as corrupt, stupid, dangerous or in bad faith (affective / negative partisanship)
  certainty   0-1  no hedging or acknowledgement of trade-offs; moral absolutes
  strength = sum, 0-7.

Pipeline:
  sample    stratified sample of political passages from the sandbox (show side x period x |7-point label|)
  label     --model <id> --tag <name> [--n N]: rate the sample (resumable); the frontier model's labels are the benchmark
  embed     text embeddings + ridge regression (cross-validated) as the cheap decision model
  report    agreement of each scaler with the benchmark, cost, show-level relations, references

    .venv/bin/python step4_ideology/partisan_strength.py sample
    .venv/bin/python step4_ideology/partisan_strength.py label --model gpt-5.5-2026-04-23 --tag frontier
    .venv/bin/python step4_ideology/partisan_strength.py label --model gpt-5.4-2026-03-05 --tag frontier2 --n 300
    .venv/bin/python step4_ideology/partisan_strength.py label --model gpt-5.4-mini-2026-03-17 --tag mini
    .venv/bin/python step4_ideology/partisan_strength.py label --model gpt-5.4-nano-2026-03-17 --tag nano
    .venv/bin/python step4_ideology/partisan_strength.py embed
    .venv/bin/python step4_ideology/partisan_strength.py report
Outputs under data/output/partisan_strength/; report results/partisan_strength.md.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "step4_ideology"))
import score_ideology  # noqa: E402
from score_ideology import load_env, pace  # noqa: E402

OUT = ROOT / "data/output/partisan_strength"
SEED = 20261202
N_SAMPLE = 1000
COMPONENTS = ["inferable", "one_sided", "team", "derogation", "certainty"]      # rated markers
STRENGTH = ["one_sided", "team", "derogation", "certainty"]                      # strength = sum of these (0-7); inferable reported separately
MAXES = {"inferable": 2, "one_sided": 2, "team": 2, "derogation": 2, "certainty": 1}
PRICE = {"gpt-5.5-2026-04-23": (5.00, 20.00), "gpt-5.4-2026-03-05": (2.50, 15.00), "gpt-5.4-mini-2026-03-17": (0.25, 2.00),
         "gpt-5.4-nano-2026-03-17": (0.05, 0.40), "text-embedding-3-small": (0.02, 0.0)}   # $/M tokens; mini is the project's known price, others approximate list prices
L7 = {"strongly_liberal": -3, "moderately_liberal": -2, "slightly_liberal": -1, "moderate": 0, "slightly_conservative": 1, "moderately_conservative": 2, "strongly_conservative": 3}

SYSTEM = "You are a research assistant coding political speech with a fixed codebook drawn from published political-science measures. Return only valid JSON."
PROMPT = """Codebook. PARTISAN STRENGTH is the degree to which the speaker talks as a committed member of one political side (party, movement or ideological camp), REGARDLESS of which side and REGARDLESS of how extreme or moderate the policy positions are. A speaker can be strongly partisan about a moderate position or mildly partisan about an extreme one. Rate five markers from the passage alone; do not use anything you know about the speaker or the show.

A. inferable (0-2). Partisanship as predictability (Gentzkow, Shapiro & Taddy 2019; Peterson & Spirling 2018): from this passage alone, how confidently could an observer tell which side the speaker is on (Democratic/liberal vs Republican/conservative)?
   0 = could not tell; 1 = a reasonable guess; 2 = confidently.

B. one_sided (0-2). Slant / one-sidedness (Gentzkow & Shapiro 2010; Levendusky 2013; integrative complexity, Suedfeld, Tetlock & Streufert 1992): are only one side's positions and frames presented as valid?
   0 = balanced, nonpartisan, or no side taken; or the other side's arguments are engaged on their merits
   1 = leans to one side but states or acknowledges the other side's view fairly at least once
   2 = entirely one-sided; the other side's arguments are absent, caricatured or dismissed without engagement

C. team (0-2). In-group/out-group framing (Ballard et al. 2023; Huddy, Mason & Aaroe 2015; Mason 2018): does the speaker align with an in-group against an out-group and treat politics as a contest between sides?
   0 = no team framing
   1 = some team framing: a party or side referred to as "we"/"our side" or the other as "they"/"them", or clear loyalty cues
   2 = pervasive team framing: politics is us against them, winning and losing for the side, loyalty is explicit

D. derogation (0-2). Out-party animosity / affective polarization (Iyengar, Sood & Lelkes 2012; Abramowitz & Webster 2016; Pew Research Center 2017 "indignation"): is the other side characterised as bad rather than wrong?
   0 = the other side is criticised on substance only, or not at all
   1 = some derogation: the other side is called dishonest, hypocritical, incompetent, or similar; or indignation and anger directed at it
   2 = strong derogation: the other side is corrupt, evil, dangerous, un-American, an enemy, acting in bad faith, or dehumanised

E. certainty (0-1). Absence of integrative complexity (Suedfeld, Tetlock & Streufert 1992): 1 if the speaker expresses no hedging, uncertainty or trade-offs and states political judgements as absolutes; 0 otherwise.

{genre} ({date}):

{text}

Return JSON with integer fields inferable, one_sided, team, derogation, certainty."""

_lock = threading.Lock()
_usage = {"in": 0, "out": 0}


def jschema():
    props = {k: {"type": "integer"} for k in COMPONENTS}
    return {"type": "json_schema", "json_schema": {"name": "strength", "strict": True, "schema": {"type": "object", "additionalProperties": False, "required": COMPONENTS, "properties": props}}}


def cmd_sample(args):
    OUT.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(ROOT / "data/output/scoring_chunks_cap40.csv", dtype=str, usecols=["chunk_id", "episode_id", "collection_id", "show_name", "pub_date", "text", "n_words"])
    lab = pd.read_csv(ROOT / "data/output/ideology_cap40.csv", dtype=str)
    m = c.merge(lab, on="chunk_id")
    sb = set(pd.read_csv(ROOT / "sandbox/episodes.csv", dtype=str).episode_id)
    m = m[m.episode_id.isin(sb) & (m.politics == "Yes") & (pd.to_numeric(m.n_words, errors="coerce") >= 60)].copy()
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    m["lean"] = m.collection_id.map(so.lean).fillna("other")
    m["year"] = pd.to_datetime(m.pub_date, errors="coerce", utc=True).dt.year
    m["period"] = np.where(m.year.between(2019, 2021), "P1", np.where(m.year.between(2024, 2026), "P2", "other"))
    m["abs7"] = m.ideology.map(L7).abs().fillna(0).astype(int)
    m["stratum"] = m.lean + "|" + m.period + "|" + m.abs7.astype(str)
    rng = np.random.default_rng(SEED)
    cells = m.groupby("stratum").size(); per = max(1, N_SAMPLE // len(cells))
    picks = []
    for s, g in m.groupby("stratum"):
        idx = rng.permutation(g.index)[:per]; picks += list(idx)
    rest = m.drop(index=picks); extra = rng.permutation(rest.index)[: max(0, N_SAMPLE - len(picks))]
    s = m.loc[list(picks) + list(extra)].sample(frac=1, random_state=SEED)
    s[["chunk_id", "episode_id", "collection_id", "show_name", "pub_date", "lean", "period", "ideology", "abs7", "stratum", "n_words", "text"]].to_csv(OUT / "sample.csv", index=False)
    print(f"sample: {len(s)} passages, {s.collection_id.nunique()} shows; by lean {s.lean.value_counts().to_dict()}; by period {s.period.value_counts().to_dict()}; by |label| {s.abs7.value_counts().sort_index().to_dict()}")


def ask(cl, model, prompt, tries=5):
    backoff = 4.0
    for k in range(tries):
        pace()
        try:
            r = cl.chat.completions.create(model=model, messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                           response_format=jschema(), max_completion_tokens=1500)
            u = r.usage
            with _lock:
                _usage["in"] += u.prompt_tokens or 0; _usage["out"] += u.completion_tokens or 0
            d = json.loads(r.choices[0].message.content)
            return {k: int(min(max(d[k], 0), MAXES[k])) for k in COMPONENTS}
        except Exception as e:
            if k == tries - 1:
                print(f"    give up: {type(e).__name__} {str(e)[:120]}", flush=True); return None
            time.sleep(backoff if "429" in str(e) else 3); backoff = min(backoff * 2, 240)


def cmd_label(args):
    s = pd.read_csv(OUT / (args.sample or "sample.csv"), dtype=str)
    if args.n: s = s.head(args.n)
    out = OUT / f"labels_{args.tag}.jsonl"
    done = {json.loads(l)["chunk_id"] for l in open(out)} if out.exists() else set()
    todo = s[~s.chunk_id.isin(done)]
    print(f"{args.tag} ({args.model}): {len(todo)} to label ({len(done)} done)", flush=True)
    score_ideology.MIN_INTERVAL = 60.0 / (args.tpm / args.tokens_per_call) * 1.1
    load_env(); from openai import OpenAI; cl = OpenAI()
    f = open(out, "a"); n = 0; t0 = time.monotonic()
    def one(r):
        return r.chunk_id, ask(cl, args.model, PROMPT.format(genre=args.genre, date=str(r.pub_date)[:10], text=r.text))
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fu in as_completed([ex.submit(one, r) for r in todo.itertuples()]):
            cid, res = fu.result()
            if res:
                res["chunk_id"] = cid; res["strength"] = sum(res[k] for k in STRENGTH); res["model"] = args.model
                with _lock: f.write(json.dumps(res) + "\n"); f.flush()
            n += 1
            if n % 200 == 0: print(f"  {n}/{len(todo)}  {n / (time.monotonic() - t0) * 60:.0f}/min  tokens in {_usage['in']:,}", flush=True)
    pin, pout = PRICE.get(args.model, (0, 0))
    up = OUT / f"usage_{args.tag}.json"; prev = json.load(open(up)) if up.exists() else {"n": 0, "tokens_in": 0, "tokens_out": 0}
    tin, tout, nn = prev["tokens_in"] + _usage["in"], prev["tokens_out"] + _usage["out"], prev["n"] + n      # accumulate across resumed runs
    cost = (tin * pin + tout * pout) / 1e6
    json.dump({"model": args.model, "tag": args.tag, "n": nn, "tokens_in": tin, "tokens_out": tout, "cost_approx": cost}, open(up, "w"))
    print(f"{args.tag} done: {n} labelled, tokens in {_usage['in']:,} out {_usage['out']:,}, approx ${cost:.2f}", flush=True)


def cmd_embed(args):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    s = pd.read_csv(OUT / "sample.csv", dtype=str)
    bench = pd.DataFrame([json.loads(l) for l in open(OUT / "labels_frontier.jsonl")]).drop_duplicates("chunk_id").set_index("chunk_id")
    s = s[s.chunk_id.isin(bench.index)].reset_index(drop=True)
    cache = OUT / "embeddings.npy"
    if cache.exists() and len(np.load(cache)) == len(s):
        X = np.load(cache)
    else:
        load_env(); from openai import OpenAI; cl = OpenAI(); X = []
        for i in range(0, len(s), 100):
            r = cl.embeddings.create(model="text-embedding-3-small", input=[t[:6000] for t in s.text.iloc[i:i + 100]])
            X += [e.embedding for e in r.data]; _usage["in"] += r.usage.prompt_tokens
        X = np.array(X); np.save(cache, X)
    y = bench.loc[s.chunk_id, ["strength"] + COMPONENTS].values.astype(float)
    pred = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
    df = pd.DataFrame(pred, columns=["strength"] + COMPONENTS); df["chunk_id"] = s.chunk_id.values; df["model"] = "text-embedding-3-small + ridge (5-fold CV)"
    df.to_json(OUT / "labels_embed.jsonl", orient="records", lines=True)
    json.dump({"model": "text-embedding-3-small", "tag": "embed", "n": len(s), "tokens_in": _usage["in"], "tokens_out": 0, "cost_approx": _usage["in"] * 0.02 / 1e6}, open(OUT / "usage_embed.json", "w"))
    print(f"embed done: {len(s)} passages, {_usage['in']:,} tokens")


BALLARD = ROOT / "data/external/ballard2023"


def cmd_external_sample(args):
    """Ballard et al. (2023) hand-coded congressional tweets (replication data, Harvard Dataverse doi:10.7910/DVN/2ET6VL):
    a balanced sample of polarizing (1) and non-polarizing (0) tweets, as an external human-coded standard."""
    a = pd.read_csv(BALLARD / "combined_training_ab.csv", encoding="latin1")[["text", "uncivil_final", "coder", "screen_name", "date"]]
    n = pd.read_csv(BALLARD / "training_final.csv", encoding="latin1")[["text", "uncivil_final", "original", "screen_name", "date"]].rename(columns={"original": "coder"})
    d = pd.concat([a, n]).dropna(subset=["text", "uncivil_final"]).drop_duplicates("text")
    d = d[d.uncivil_final.isin([0, 1])].copy(); d["label"] = d.uncivil_final.astype(int)
    d["text"] = d.text.astype(str).str.replace(r"https?://\S+", "", regex=True).str.replace(r"^RT @\w+: ", "", regex=True).str.strip()
    d = d[d.text.str.split().str.len() >= 6]
    rng = np.random.default_rng(SEED)
    pos = d[d.label == 1]; neg = d[d.label == 0].sample(len(pos), random_state=SEED)
    s = pd.concat([pos, neg]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["chunk_id"] = [f"bal_{i:04d}" for i in range(len(s))]; s["pub_date"] = s.date.fillna("").astype(str).str[:10]
    s[["chunk_id", "label", "coder", "screen_name", "pub_date", "text"]].to_csv(OUT / "sample_ballard.csv", index=False)
    print(f"ballard sample: {len(s)} tweets ({len(pos)} polarizing, {len(neg)} not), {s.screen_name.nunique()} accounts; median words {s.text.str.split().str.len().median():.0f}")


def cmd_external_report(args):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    s = pd.read_csv(OUT / "sample_ballard.csv", dtype={"label": int}).set_index("chunk_id")
    lines = ["# External check: the codebook against Ballard et al.'s hand-coded polarizing tweets", "",
             f"Ballard, DeTamble, Dorsey, Heseltine & Johnson (2023) hand-coded congressional tweets for polarizing rhetoric (binary; replication data, Harvard Dataverse doi:10.7910/DVN/2ET6VL; "
             "two coders, agreement 0.85 and Cohen's kappa 0.32 on the 257 double-coded tweets, 0.92 agreement on the second coding pass). "
             f"We ran our codebook unchanged except for the genre line ('Tweet by a member of Congress') on a balanced sample of {len(s):,} unique tweets ({int(s.label.sum())} polarizing). "
             "The question: do our markers, defined from the literature without reference to their data, reproduce their human label?", ""]
    for p in sorted(OUT.glob("labels_ballard_*.jsonl")):
        L = pd.DataFrame([json.loads(l) for l in open(p)]).drop_duplicates("chunk_id").set_index("chunk_id")
        j = s.join(L, how="inner"); tag = p.stem[len("labels_ballard_"):]
        if len(j) < 50: continue
        lines += [f"## {tag} ({L.model.iloc[0]}), n {len(j)}", "", "| marker | AUC vs human label | mean when polarizing | mean when not | Spearman |", "|---|---|---|---|---|"]
        for c in COMPONENTS + ["strength"]:
            lines.append(f"| {c} | {roc_auc_score(j.label, j[c]):.3f} | {j[j.label == 1][c].mean():.2f} | {j[j.label == 0][c].mean():.2f} | {spearmanr(j.label, j[c]).statistic:.2f} |")
        X = j[COMPONENTS].values; y = j.label.values
        pr = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
        lr = LogisticRegression(max_iter=1000).fit(X, y)
        lines += ["", f"- All five markers in a logistic regression (5-fold cross-validated): AUC {roc_auc_score(y, pr):.3f}; accuracy at 0.5 {((pr > .5) == y).mean():.3f} (chance 0.5). "
                  "Coefficients: " + ", ".join(f"{c} {b:+.2f}" for c, b in zip(COMPONENTS, lr.coef_[0])) + ".",
                  f"- Simple rule 'derogation >= 1 or team == 2': accuracy {(((j.derogation >= 1) | (j.team == 2)).astype(int) == j.label).mean():.3f}; "
                  f"'derogation >= 1' alone: accuracy {((j.derogation >= 1).astype(int) == j.label).mean():.3f}, agreement with their coders' own double-coded agreement of 0.85 is the ceiling to read this against.", ""]
    lines += ["Reading: Ballard et al. define polarizing rhetoric as language aligning the speaker with an in-group against an out-group, 'the language of affective polarization'. "
              "If our team and derogation markers carry the prediction and one_sided / certainty add little, the codebook's decomposition matches their construct; if the AUC is near their inter-coder ceiling, the LLM applies it about as consistently as their coders did.", ""]
    (ROOT / "results/partisan_strength_external.md").write_text("\n".join(lines)); print("\n".join(lines))


def wkappa(a, b, kmax):
    """quadratic weighted kappa on integer scales 0..kmax"""
    a = np.asarray(a).astype(int); b = np.asarray(b).astype(int); k = kmax + 1
    O = np.zeros((k, k)); np.add.at(O, (a, b), 1)
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / max((W * E).sum(), 1e-12)


def cmd_report(args):
    from scipy.stats import spearmanr, pearsonr
    s = pd.read_csv(OUT / "sample.csv", dtype=str)
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    labs = {}
    for p in sorted(OUT.glob("labels_*.jsonl")):
        tag = p.stem[len("labels_"):]; labs[tag] = pd.DataFrame([json.loads(l) for l in open(p)]).drop_duplicates("chunk_id").set_index("chunk_id")
    bench = labs["frontier"]; usage = {p.stem[len("usage_"):]: json.load(open(p)) for p in OUT.glob("usage_*.json")}
    lines = ["# Partisan strength: a frontier-model benchmark and cheaper scalers", "",
             f"Sample: {len(s):,} political passages from the sandbox, stratified by show side (L/R/other) x period (2019-21 / 2024-26 / other) x |7-point label|; {s.collection_id.nunique()} shows. "
             f"Benchmark: `{bench.model.iloc[0]}` under the codebook in Appendix A (five markers rated separately; strength = one_sided + team + derogation + certainty, 0-7; `inferable` is the Gentzkow-Shapiro-Taddy notion of partisanship as predictability, reported separately). "
             "Scalers are scored against the benchmark passage by passage. Agreement statistics: Spearman, exact agreement, quadratic weighted kappa (Cohen 1968), mean absolute error.", "",
             "## Benchmark distribution", "",
             f"- strength (0-7): mean {bench.strength.mean():.2f}, sd {bench.strength.std():.2f}; distribution " + ", ".join(f"{k}: {v}" for k, v in bench.strength.value_counts().sort_index().items()) + ".",
             "- component means: " + ", ".join(f"{c} {bench[c].mean():.2f} (max {MAXES[c]})" for c in COMPONENTS) + ".",
             "- component inter-correlations (Spearman): " + ", ".join(f"{a}-{b} {spearmanr(bench[a], bench[b]).statistic:.2f}" for i, a in enumerate(COMPONENTS) for b in COMPONENTS[i + 1:]) + ".", ""]
    j = s.set_index("chunk_id").join(bench[["strength"] + COMPONENTS])
    j["abs7"] = j.abs7.astype(int)
    lines += [f"- Benchmark strength by |7-point label| of the existing rubric: " + ", ".join(f"|{k}| {v:.2f}" for k, v in j.groupby("abs7").strength.mean().items()) +
              f"; Spearman with |label| {spearmanr(j.strength, j.abs7).statistic:.2f}. By show side: " + ", ".join(f"{k} {v:.2f}" for k, v in j.groupby("lean").strength.mean().items()) + ".", ""]
    lines += ["## Scalers against the benchmark", "", "| scaler | n | strength: Spearman | exact | weighted kappa | MAE | " + " | ".join(f"{c}: wkappa" for c in COMPONENTS) + " | approx cost / 1k passages |",
              "|---|---|---|---|---|---|" + "---|" * len(COMPONENTS) + "---|"]
    for tag, L in labs.items():
        if tag == "frontier": continue
        both = bench.join(L, rsuffix="_s", how="inner")
        if len(both) < 20: continue
        cont = tag == "embed"
        sp = spearmanr(both.strength, both.strength_s).statistic
        ex = np.nan if cont else (both.strength == both.strength_s).mean()
        wk = wkappa(both.strength, both.strength_s.round().clip(0, 7), 7)
        mae = (both.strength - both.strength_s).abs().mean()
        comps = " | ".join(f"{wkappa(both[c], both[c + '_s'].round().clip(0, MAXES[c]), MAXES[c]):.2f}" for c in COMPONENTS)
        u = usage.get(tag, {}); cost = f"${u['cost_approx'] / max(u['n'], 1) * 1000:.2f}" if u else ""
        lines.append(f"| {tag} ({L.model.iloc[0]}) | {len(both)} | {sp:.2f} | {'' if cont else f'{ex:.2f}'} | {wk:.2f} | {mae:.2f} | {comps} | {cost} |")
    u = usage.get("frontier", {}); lines += ["", f"Benchmark cost: approx ${u.get('cost_approx', 0):.2f} for {u.get('n', 0)} passages ({u.get('tokens_in', 0):,} input tokens). Prices other than gpt-5.4-mini are approximate list prices.", ""]
    # show level
    lines += ["## Show level", ""]
    for tag in ["frontier", "mini"]:
        if tag not in labs: continue
        jj = s.set_index("chunk_id").join(labs[tag][["strength"] + COMPONENTS], how="inner")
        g = jj.groupby("collection_id").agg(strength=("strength", "mean"), n=("strength", "size"), **{c: (c, "mean") for c in COMPONENTS}); g = g[g.n >= 4]
        g["inten"] = g.index.map(so.inten); g["outrage"] = g.index.map(so.outrage_z); g["abs_side"] = pd.Series(g.index.map(so.side), index=g.index).abs(); g["mfte"] = g.index.map(so.mfte_z)
        try:
            pos = pd.read_csv(ROOT / "results/pairwise/positions_issue.csv", dtype={"show_id": str}); pos = pos[(pos.period == "P2") & ~pos.show_id.str.startswith("SEN:")].set_index("show_id").z
            g["abs_pos"] = pd.Series(g.index.map(pos), index=g.index).abs()
        except FileNotFoundError:
            g["abs_pos"] = np.nan
        def r(a, b):
            d = g.dropna(subset=[a, b]); return f"{spearmanr(d[a], d[b]).statistic:+.2f} (n {len(d)})" if len(d) > 5 else "n/a"
        lines += [f"**{tag} labels, {len(g)} shows with >= 4 sampled passages (mean strength per show):**", "",
                  f"- strength vs one-sidedness `inten` {r('strength', 'inten')}; vs outrage {r('strength', 'outrage')}; vs |direction score| {r('strength', 'abs_side')}; vs |pairwise position| {r('strength', 'abs_pos')}; vs address (MFTE) {r('strength', 'mfte')}.",
                  "- components vs one-sidedness: " + ", ".join(f"{c} {r(c, 'inten')}" for c in COMPONENTS) + "; components vs outrage: " + ", ".join(f"{c} {r(c, 'outrage')}" for c in COMPONENTS) + ".",
                  "- Most / least partisan shows: " + ", ".join(f"{so.show.get(i, i)} ({v:.2f})" for i, v in g.strength.nlargest(5).items()) + " | " + ", ".join(f"{so.show.get(i, i)} ({v:.2f})" for i, v in g.strength.nsmallest(5).items()) + ".", ""]
    if "frontier2" in labs:
        both = bench.join(labs["frontier2"], rsuffix="_s", how="inner")
        lines += [f"Inter-model reliability of the benchmark (`{labs['frontier2'].model.iloc[0]}` on {len(both)} of the same passages): strength Spearman {spearmanr(both.strength, both.strength_s).statistic:.2f}, weighted kappa {wkappa(both.strength, both.strength_s, 7):.2f}; "
                  "components: " + ", ".join(f"{c} {wkappa(both[c], both[c + '_s'], MAXES[c]):.2f}" for c in COMPONENTS) + ".", ""]
    lines += ["## How the codebook maps onto the literature", "",
              "- **Partisanship as predictability** (marker A). Gentzkow, Shapiro & Taddy (2019) define the partisanship of speech as the ease with which an observer could infer a speaker's party from a single utterance; Peterson & Spirling (2018) use classifier accuracy the same way. Marker A asks the judge for that inference directly, per passage, which is the human-readable analogue of their classifier.",
              "- **One-sidedness / slant** (marker B). Media-slant measures (Groseclose & Milyo 2005; Gentzkow & Shapiro 2010) and the partisan-media literature (Levendusky 2013) treat the exclusive presentation of one side's frames as the defining property of partisan media; the integrative-complexity tradition (Suedfeld, Tetlock & Streufert 1992) scores whether a speaker differentiates and integrates alternative perspectives. Marker B scores the presence or absence of the other side's arguments.",
              "- **In-group / out-group framing** (marker C). Ballard et al. (2023) define polarizing rhetoric as language that aligns the speaker with an in-group against an out-group rather than merely addressing divisive issues, and call it 'the language of affective polarization'; expressive partisanship (Huddy, Mason & Aaroe 2015; Mason 2018) treats party as a social identity. Marker C scores team framing and loyalty cues.",
              "- **Out-party animosity** (marker D). Affective polarization (Iyengar, Sood & Lelkes 2012; Iyengar et al. 2019) and negative partisanship (Abramowitz & Webster 2016) are defined by dislike and distrust of the other party rather than disagreement; Pew Research Center's (2017) content analysis coded 'indignation' toward political targets with the instruction to exclude disagreement without emotional rhetoric. Marker D scores characterisation of the other side as bad rather than wrong.",
              "- **Certainty** (marker E). The integrative-complexity tradition scores undifferentiated, absolute statements at the bottom of its scale; marker E records that as a binary.",
              "- **Benchmark-then-scale workflow.** A stratified sample is labelled by a strong model under a written codebook and used as the benchmark against which cheaper models are scored (Tornberg 2024; Ziems et al. 2024; Gilardi, Alizadeh & Kubli 2023; Heseltine & Clemm von Hohenberg 2024). Party cues can bias LLM annotators (Kronert et al. 2025), which is why the codebook instructs the judge to rate the passage alone and why strength is defined independently of side.",
              "- **What the project already measures.** One-sidedness `inten` and the Sobieraj & Berry (2011) outrage score are compared with the new markers at show level below; the pairwise position (results/pairwise_issue.md) supplies direction, which strength deliberately excludes.", "",
              "## Appendix A. Codebook given to every model, verbatim", "", "```", SYSTEM, "", PROMPT, "```", "",
              "## References", "",
              "- Abramowitz, A. I., & Webster, S. (2016). The rise of negative partisanship and the nationalization of U.S. elections in the 21st century. *Electoral Studies*, 41, 12-22. [derogation marker: negative partisanship]",
              "- Campbell, A., Converse, P. E., Miller, W. E., & Stokes, D. E. (1960). *The American Voter*. University of Chicago Press. [partisan strength as strength of identification]",
              "- Cohen, J. (1968). Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4), 213-220. [agreement statistic]",
              "- Ballard, A. O., DeTamble, R., Dorsey, S., Heseltine, M., & Johnson, M. (2023). Dynamics of polarizing rhetoric in congressional tweets. *Legislative Studies Quarterly*, 48(1), 105-144. https://doi.org/10.1111/lsq.12374 [team and derogation markers: polarizing rhetoric as in-group vs out-group language]",
              "- Gentzkow, M., & Shapiro, J. M. (2010). What drives media slant? Evidence from U.S. daily newspapers. *Econometrica*, 78(1), 35-71. [one-sidedness marker: slant]",
              "- Gentzkow, M., Shapiro, J. M., & Taddy, M. (2019). Measuring group differences in high-dimensional choices: Method and application to congressional speech. *Econometrica*, 87(4), 1307-1340. [inferable marker: partisanship as predictability of party from speech]",
              "- Kronert, E., et al. (2025). LLMs as annotators: the effect of party cues on labelling decisions by large language models. *Humanities and Social Sciences Communications*. https://www.nature.com/articles/s41599-025-05834-4 [party-cue bias in LLM annotation]",
              "- Peterson, A., & Spirling, A. (2018). Classification accuracy as a substantive quantity of interest: Measuring polarization in Westminster systems. *Political Analysis*, 26(1), 120-128. [inferable marker: classifier accuracy as polarization]",
              "- Pew Research Center (2017). Partisan antipathy: Methodology (content analysis codebook: indignation, opposition to political targets, bipartisanship). https://www.pewresearch.org/politics/2017/02/23/methodology-83/ [derogation marker: indignation coding]",
              "- Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd-workers for text-annotation tasks. *Proceedings of the National Academy of Sciences*, 120(30), e2305016120. [LLM annotation]",
              "- Groseclose, T., & Milyo, J. (2005). A measure of media bias. *Quarterly Journal of Economics*, 120(4), 1191-1237. [one-sidedness marker]",
              "- Heseltine, M., & Clemm von Hohenberg, B. (2024). Large language models as a substitute for human experts in annotating political text. *Research & Politics*, 11(1). [LLM annotation of political text]",
              "- Huddy, L., Mason, L., & Aaroe, L. (2015). Expressive partisanship: Campaign involvement, political emotion, and partisan identity. *American Political Science Review*, 109(1), 1-17. [team marker: expressive partisanship]",
              "- Iyengar, S., Sood, G., & Lelkes, Y. (2012). Affect, not ideology: A social identity perspective on polarization. *Public Opinion Quarterly*, 76(3), 405-431. [derogation marker: affective polarization]",
              "- Iyengar, S., Lelkes, Y., Levendusky, M., Malhotra, N., & Westwood, S. J. (2019). The origins and consequences of affective polarization in the United States. *Annual Review of Political Science*, 22, 129-146. [derogation marker]",
              "- Levendusky, M. (2013). *How Partisan Media Polarize America*. University of Chicago Press. [one-sided partisan media]",
              "- Mason, L. (2018). *Uncivil Agreement: How Politics Became Our Identity*. University of Chicago Press. [team marker: partisan identity]",
              "- Sobieraj, S., & Berry, J. M. (2011). From incivility to outrage: Political discourse in blogs, talk radio, and cable news. *Political Communication*, 28(1), 19-41. [the project's outrage measure, compared here]",
              "- Suedfeld, P., Tetlock, P. E., & Streufert, S. (1992). Conceptual/integrative complexity. In C. P. Smith (Ed.), *Motivation and Personality: Handbook of Thematic Content Analysis* (pp. 393-400). Cambridge University Press. [one-sidedness and certainty markers: integrative complexity]",
              "- Tornberg, P. (2024). Best practices for text annotation with large language models. *Sociologica*, 18(2), 67-85. [benchmark-then-scale workflow]",
              "- Ziems, C., Held, W., Shaikh, O., Chen, J., Zhang, Z., & Yang, D. (2024). Can large language models transform computational social science? *Computational Linguistics*, 50(1), 237-291. [LLM annotation; cheaper models validated against stronger ones]", ""]
    (ROOT / "results/partisan_strength.md").write_text("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    l = sub.add_parser("label"); l.add_argument("--model", required=True); l.add_argument("--tag", required=True); l.add_argument("--n", type=int, default=0)
    l.add_argument("--workers", type=int, default=8); l.add_argument("--tpm", type=float, default=600_000); l.add_argument("--tokens-per-call", type=float, default=700)
    l.add_argument("--sample", default=""); l.add_argument("--genre", default="Passage from a US political podcast")
    sub.add_parser("embed"); sub.add_parser("report"); sub.add_parser("external_sample"); sub.add_parser("external_report")
    args = ap.parse_args()
    {"sample": cmd_sample, "label": cmd_label, "embed": cmd_embed, "report": cmd_report, "external_sample": cmd_external_sample, "external_report": cmd_external_report}[args.cmd](args)
