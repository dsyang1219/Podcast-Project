#!/usr/bin/env python3
"""Pairwise position scaling of shows (pilot on the sandbox).

Instead of absolute 7-point labels, the model compares two speakers' stated
policy positions and says whose are further right; a Bradley-Terry fit turns
thousands of such verdicts into a relative position per show, within a time
period. Design per results/ideology_scaling_notes.md §5:

  prepare    political passages (stage-1 "Yes") from sandbox episodes, up to
             N per show per period
  breakdown  one LLM call per passage: the policy positions the speaker takes
             (concept-guided breakdown; Wu et al. 2025)
  compare    K matchups per show within a period, random opponent shows, one
             random breakdown each, both orderings, A / B / Tie
  fit        Bradley-Terry (ties = half win), bootstrap SEs, z within period;
             validation against side/one-sidedness, DIME, Brookings; order
             consistency; monotonicity against the 7-point gap; cross-period
             agreement -> results/pairwise_pilot.md

    .venv/bin/python step4_ideology/pairwise_scale.py prepare
    .venv/bin/python step4_ideology/pairwise_scale.py breakdown
    .venv/bin/python step4_ideology/pairwise_scale.py compare
    .venv/bin/python step4_ideology/pairwise_scale.py fit

API key from .env (same as score_ideology.py). Outputs under data/output/pairwise/.
"""
from __future__ import annotations

import argparse
import json
import os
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
from score_ideology import load_env, pace, _usage, PRICE_IN, PRICE_OUT  # noqa: E402
_errors = {"n": 0}

OUT = ROOT / "data/output/pairwise"
ANCHORS = OUT / "anchors.csv"      # shared by variants
VARIANT = ""                       # --variant host: own passages/breakdowns/comparisons under OUT/<variant>, reports suffixed _<variant>
PER_SHOW_HOST = 45                 # host-only windows drawn per show per period (no politics pre-filter; "none" breakdowns drop out)
HOST_PURITY = 0.8
MODEL = "gpt-5.4-mini-2026-03-17"
PERIODS = {"P1": (2019, 2021), "P2": (2024, 2026)}
PER_SHOW = 30          # passages per show per period
MATCHUPS = 20          # opponents per show per period
MIN_PASSAGES = 12
SEED = 20261128
LABEL7 = {"strongly_liberal": -3, "moderately_liberal": -2, "slightly_liberal": -1, "moderate": 0,
          "slightly_conservative": 1, "moderately_conservative": 2, "strongly_conservative": 3}

# anchored design (--anchored): Senate floor-speech passages from senate_anchors.py join as pseudo-shows "SEN:<bioguide>"
ANCHOR_MATCHUPS = 12   # anchor opponents per show per period
ANCHOR_SELF = 12       # anchor opponents per anchor per period
ANCHORED = False
RULER = False           # --ruler: the RULER_PERIOD anchors are the single reference set for every period (fixed ruler)
RULER_PERIOD = "P1"
GENRE = {"show": "a US political podcast", "anchor": "a US Senate floor speech (Congressional Record)"}

SYSTEM_BREAK = "You are a research assistant extracting the policy positions a speaker takes in a transcript passage. Return only valid JSON."
PROMPT_BREAK = """Passage from {genre}, {date}:

{text}

List the policy positions the SPEAKER personally takes or endorses in this passage, one per line in the form "issue: stance", at most 6 lines. Include only positions the speaker holds; do not include positions they merely describe, quote or attack. Do not evaluate or rate anything. If the speaker takes no identifiable policy position, write exactly: none"""

SYSTEM_CMP = "You are a research assistant comparing the policy positions of two speakers. Return only valid JSON."
PROMPT_CMP_PILOT = """Two speakers on US political podcasts, both recorded in {period}. Their stated policy positions, as extracted from one passage each:"""
PROMPT_CMP_ANCHORED = """Two US political speakers, both recorded in {period}. Their stated policy positions, as extracted from one passage each:"""
PROMPT_CMP_RULER = """Two US political speakers, recorded between 2019 and 2026. Their stated policy positions, as extracted from one passage each:"""
JUDGE_PERIOD = "judged against the US politics of {period}"
JUDGE_RULER = "judged against US politics of 2019-2026 as a whole"
PROMPT_CMP = """{head}

Speaker A:
{a}

Speaker B:
{b}

Based only on these stated positions, and {judge}, whose policy positions are further to the RIGHT (more conservative)? Answer "A", "B", or "Tie" if they are about equally placed or there is too little to compare."""

_lock = threading.Lock()


def client():
    load_env()
    from openai import OpenAI
    return OpenAI()


def jschema(name, props):
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": list(props), "properties": props}}}


def ask(cl, system, prompt, schema, max_tokens, tries=5):
    backoff = 4.0
    for k in range(tries):
        pace()
        try:
            r = cl.chat.completions.create(model=MODEL, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                           response_format=schema, max_completion_tokens=max_tokens)
            u = getattr(r, "usage", None)
            if u is not None:
                with _lock:
                    _usage["in"] += getattr(u, "prompt_tokens", 0) or 0
                    _usage["out"] += getattr(u, "completion_tokens", 0) or 0
            return json.loads(r.choices[0].message.content)
        except Exception as e:
            with _lock:
                _errors["n"] += 1
            if k == tries - 1:
                print(f"    give up: {type(e).__name__} {str(e)[:100]}", flush=True)
                return None
            time.sleep(backoff if "429" in str(e) else 3)
            backoff = min(backoff * 2, 240)


def cost():
    return _usage["in"] * PRICE_IN + _usage["out"] * PRICE_OUT


# ----------------------------------------------------------------------------- prepare

def cmd_prepare(args):
    OUT.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(ROOT / "data/output/scoring_chunks_cap40.csv", dtype=str,
                    usecols=["chunk_id", "episode_id", "collection_id", "show_name", "pub_date", "text", "n_words"])
    lab = pd.read_csv(ROOT / "data/output/ideology_cap40.csv", dtype=str)
    m = c.merge(lab, on="chunk_id")
    sb = set(pd.read_csv(ROOT / "sandbox/episodes.csv", dtype=str).episode_id)
    m = m[m.episode_id.isin(sb) & (m.politics == "Yes") & (pd.to_numeric(m.n_words, errors="coerce") >= 60)].copy()
    m["year"] = pd.to_datetime(m.pub_date, errors="coerce", utc=True).dt.year
    rng = random.Random(SEED)
    rows = []
    for period, (lo, hi) in PERIODS.items():
        mp = m[m.year.between(lo, hi)]
        for sid, g in mp.groupby("collection_id"):
            if len(g) < MIN_PASSAGES:
                continue
            idx = list(g.index); rng.shuffle(idx)
            for i in idx[:PER_SHOW]:
                r = g.loc[i]
                rows.append({"period": period, "show_id": sid, "show_name": r.show_name, "chunk_id": r.chunk_id, "episode_id": r.episode_id,
                             "pub_date": str(r.pub_date)[:10], "label7": r.ideology, "text": r.text})
    p = pd.DataFrame(rows)
    p.to_csv(OUT / "passages.csv", index=False)
    print(f"passages: {len(p):,}; shows per period: {p.groupby('period').show_id.nunique().to_dict()}")


def load_passages() -> pd.DataFrame:
    """podcast passages (kind=show) plus, under --anchored, Senate anchors (kind=anchor)."""
    p = pd.read_csv(OUT / "passages.csv", dtype=str); p["kind"] = "show"
    if ANCHORED:
        a = pd.read_csv(ANCHORS, dtype=str); a["kind"] = "anchor"
        p = pd.concat([p, a[p.columns.intersection(a.columns).tolist() + ["nominate_dim1"]]], ignore_index=True)
    return p


def comp_path() -> Path:
    if RULER:
        return OUT / "comparisons_ruler.jsonl"
    return OUT / ("comparisons_anchored.jsonl" if ANCHORED else "comparisons.jsonl")


def cmd_prepare_host(args):
    """Host-only passages from the sandbox speaker layer: segments spoken by an identified host
    (speakers/episode_speakers.csv is_host = 1) with purity >= HOST_PURITY, concatenated per episode and
    cut into ~125-word windows. Rotating-presenter feeds and guest-hosted episodes are excluded
    (host_status != host_found). Seeds this variant's breakdowns and ruler-ruler verdicts from the main run."""
    OUT.mkdir(parents=True, exist_ok=True)
    sb = ROOT / "sandbox"
    ep = pd.read_csv(sb / "episodes.csv", dtype={"show_id": str, "episode_id": str})
    ep = ep[ep.host_status == "host_found"].copy()
    ep["year"] = pd.to_datetime(ep.pub_date, errors="coerce", utc=True).dt.year
    sp = pd.read_csv(sb / "speakers/episode_speakers.csv", dtype={"show_id": str, "episode_id": str})
    hosts = sp[sp.is_host == 1].groupby("episode_id").speaker.apply(set).to_dict()
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    rng = random.Random(SEED)
    rows = []
    for period, (lo, hi) in PERIODS.items():
        for sid, g in ep[ep.year.between(lo, hi)].groupby("show_id"):
            cands = []
            for r in g.itertuples():
                f = sb / "diarization" / sid / f"{r.episode_id}.json"
                if not f.exists() or r.episode_id not in hosts:
                    continue
                rec = json.load(open(f))
                words = " ".join(sg["text"] for sg in rec["segments"] if sg["speaker"] in hosts[r.episode_id] and sg.get("purity", 0) >= HOST_PURITY).split()
                n = len(words)
                if n < 70:
                    continue
                k = max(1, round(n / 125)); step = n / k
                wins = [" ".join(words[int(i * step): int((i + 1) * step)]) for i in range(k)]
                wins = [w for w in wins if len(w.split()) >= 70]
                rng.shuffle(wins)
                for j, w in enumerate(wins[:3]):
                    cands.append((r.episode_id, str(r.pub_date)[:10], j, w))
            if len(cands) < MIN_PASSAGES:
                continue
            rng.shuffle(cands)
            for eid, date, j, w in cands[:PER_SHOW_HOST]:
                rows.append({"period": period, "show_id": sid, "show_name": so.show.get(sid, sid), "chunk_id": f"host_{eid}_{j}",
                             "episode_id": eid, "pub_date": date, "label7": "", "text": w})
    p = pd.DataFrame(rows)
    p.to_csv(OUT / "passages.csv", index=False)
    print(f"host-only passages: {len(p):,}; shows per period: {p.groupby('period').show_id.nunique().to_dict()}; median words {p.text.str.split().str.len().median():.0f}")
    main_out = ROOT / "data/output/pairwise"
    if VARIANT and main_out != OUT:
        anchor_ids = set(pd.read_csv(ANCHORS, dtype=str).chunk_id)
        with open(OUT / "breakdowns.jsonl", "w") as f:
            for l in open(main_out / "breakdowns.jsonl"):
                if json.loads(l)["chunk_id"] in anchor_ids:
                    f.write(l)
        with open(OUT / "comparisons_ruler.jsonl", "w") as f:
            for l in open(main_out / "comparisons_ruler.jsonl"):
                if json.loads(l)["period"] == "R":
                    f.write(l)
        print("seeded anchor breakdowns and ruler-ruler verdicts from the main run")


# ----------------------------------------------------------------------------- breakdown

def cmd_breakdown(args):
    p = load_passages()
    out = OUT / "breakdowns.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["chunk_id"] for l in open(out)}
    todo = p[~p.chunk_id.isin(done)]
    print(f"breakdown: {len(todo):,} to do ({len(done):,} done)")
    cl = client(); schema = jschema("positions", {"positions": {"type": "string"}})
    f = open(out, "a")
    def one(r):
        res = ask(cl, SYSTEM_BREAK, PROMPT_BREAK.format(genre=GENRE[r.kind], date=r.pub_date, text=r.text), schema, 320)
        return r.chunk_id, (res or {}).get("positions")
    n = 0; t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, r) for r in todo.itertuples()]
        for fu in as_completed(futs):
            cid, pos = fu.result()
            if pos is not None:
                with _lock:
                    f.write(json.dumps({"chunk_id": cid, "positions": pos.strip()}) + "\n"); f.flush()
            n += 1
            if n % 500 == 0:
                print(f"  {n:,}/{len(todo):,}  ${cost():.2f}  {n / (time.monotonic() - t0) * 60:.0f}/min", flush=True)
    print(f"breakdown done: ${cost():.2f}")


# ----------------------------------------------------------------------------- compare

def cmd_compare(args):
    p = load_passages()
    br = {}
    for l in open(OUT / "breakdowns.jsonl"):
        d = json.loads(l); br[d["chunk_id"]] = d["positions"]
    p["positions"] = p.chunk_id.map(br)
    usable = p[p.positions.notna() & (p.positions.str.strip().str.lower() != "none") & (p.positions.str.len() > 8)]
    print(f"passages with positions: {len(usable):,} of {len(p):,} ({len(usable) / len(p):.0%})")
    rng = random.Random(SEED + 1)
    out = comp_path()
    done = set()
    if out.exists():
        done = {json.loads(l)["pair_id"] for l in open(out)}
    rng_a = random.Random(SEED + 2)   # anchor draws on their own stream: show-show matchups stay identical to the pilot
    plan = []
    def add(period, s, o, k, by, rng=rng):
        a, b = rng.choice(by[s]), rng.choice(by[o])
        for order in (0, 1):
            pid = f"{period}:{s}:{o}:{k}:{order}"
            first, second = (a, b) if order == 0 else (b, a)
            if pid in done:
                continue
            plan.append({"pair_id": pid, "period": period, "show_a": first["show_id"], "show_b": second["show_id"],
                         "chunk_a": first["chunk_id"], "chunk_b": second["chunk_id"], "order": order,
                         "pa": first["positions"], "pb": second["positions"],
                         "l7a": first["label7"], "l7b": second["label7"]})
    for period in PERIODS:
        up = usable[usable.period == period]
        by = {s: g.to_dict("records") for s, g in up.groupby("show_id")}
        shows = sorted(s for s in by if not s.startswith("SEN:"))
        anchors = sorted(s for s in by if s.startswith("SEN:"))
        if not RULER or not (OUT / "comparisons_anchored.jsonl").exists():   # ruler mode reuses the anchored run's show-show verdicts when present
            for s in shows:                               # show vs show: identical draws to the pilot (same seed)
                opps = [o for o in shows if o != s]
                for k in range(MATCHUPS):
                    add(period, s, rng.choice(opps), k, by)
        if RULER:
            ruler = sorted(s for s in usable[usable.period == RULER_PERIOD].show_id.unique() if s.startswith("SEN:"))
            byr = {s: g.to_dict("records") for s, g in usable[(usable.period == RULER_PERIOD) & usable.show_id.str.startswith("SEN:")].groupby("show_id")}
            for s in shows:                               # show (this period) vs ruler passage (fixed set)
                for k in range(ANCHOR_MATCHUPS):
                    add(f"R{period}", s, rng_a.choice(ruler), f"r{k}", {**by, **byr}, rng_a)
            if period == RULER_PERIOD:                    # ruler vs ruler, once
                for s in ruler:
                    opps = [o for o in ruler if o != s]
                    for k in range(ANCHOR_SELF):
                        add("R", s, rng_a.choice(opps), f"r{k}", byr, rng_a)
            continue
        if ANCHORED:
            for s in shows:                               # show vs anchor
                for k in range(ANCHOR_MATCHUPS):
                    add(period, s, rng_a.choice(anchors), f"a{k}", by, rng_a)
            for s in anchors:                             # anchor vs anchor
                opps = [o for o in anchors if o != s]
                for k in range(ANCHOR_SELF):
                    add(period, s, rng_a.choice(opps), f"a{k}", by, rng_a)
        print(f"  {period}: {len(shows)} shows, {len(anchors)} anchors")
    print(f"comparisons to run: {len(plan):,} ({len(done):,} done)")
    cl = client(); schema = jschema("answer", {"answer": {"type": "string", "enum": ["A", "B", "Tie"]}})
    f = open(out, "a")
    labels = {"P1": "2019-2021", "P2": "2024-2026"}
    def one(d):
        if RULER and (d["show_a"].startswith("SEN:") or d["show_b"].startswith("SEN:")):
            head, judge = PROMPT_CMP_RULER, JUDGE_RULER
        elif RULER:
            head = PROMPT_CMP_ANCHORED.format(period=labels[d["period"]]); judge = JUDGE_PERIOD.format(period=labels[d["period"]])
        else:
            head = (PROMPT_CMP_ANCHORED if ANCHORED else PROMPT_CMP_PILOT).format(period=labels[d["period"]])
            judge = JUDGE_PERIOD.format(period=labels[d["period"]])
        res = ask(cl, SYSTEM_CMP, PROMPT_CMP.format(head=head, judge=judge, a=d["pa"], b=d["pb"]), schema, 48)
        return d, (res or {}).get("answer")
    n = 0; t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, d) for d in plan]
        for fu in as_completed(futs):
            d, ans = fu.result()
            if ans is not None:
                rec = {k: v for k, v in d.items() if k not in ("pa", "pb")}; rec["answer"] = ans
                with _lock:
                    f.write(json.dumps(rec) + "\n"); f.flush()
            n += 1
            if n % 1000 == 0:
                print(f"  {n:,}/{len(plan):,}  ${cost():.2f}  {n / (time.monotonic() - t0) * 60:.0f}/min  api errors/retries {_errors['n']}", flush=True)
    print(f"compare done: ${cost():.2f}")


# ----------------------------------------------------------------------------- fit

def bradley_terry(items, wins, ties, iters=2000, tol=1e-9):
    """MM algorithm (Hunter 2004) for Bradley-Terry with ties counted as half a
    win for each side. items: list of ids; wins: dict (i, j) -> count of i over j."""
    idx = {it: k for k, it in enumerate(items)}; n = len(items)
    W = np.zeros((n, n))
    for (i, j), c in wins.items():
        W[idx[i], idx[j]] += c
    for (i, j), c in ties.items():
        W[idx[i], idx[j]] += 0.5 * c; W[idx[j], idx[i]] += 0.5 * c
    N = W + W.T
    p = np.ones(n)
    for _ in range(iters):
        denom = (N / (p[:, None] + p[None, :])).sum(axis=1)
        new = W.sum(axis=1) / np.maximum(denom, 1e-12)
        new = np.maximum(new, 1e-9); new /= np.exp(np.mean(np.log(new)))
        if np.max(np.abs(np.log(new) - np.log(p))) < tol:
            p = new; break
        p = new
    return dict(zip(items, np.log(p)))


def fit_period(comp: pd.DataFrame, period: str, n_boot: int = 200, seed: int = SEED):
    c = comp[comp.period == period]
    # verdict in terms of "first show more conservative"; use both orderings as independent verdicts
    items = sorted(set(c.show_a) | set(c.show_b))
    def tally(df):
        wins, ties = {}, {}
        for r in df.itertuples():
            if r.answer == "A": wins[(r.show_a, r.show_b)] = wins.get((r.show_a, r.show_b), 0) + 1
            elif r.answer == "B": wins[(r.show_b, r.show_a)] = wins.get((r.show_b, r.show_a), 0) + 1
            else: ties[(r.show_a, r.show_b)] = ties.get((r.show_a, r.show_b), 0) + 1
        return wins, ties
    w, t = tally(c); theta = bradley_terry(items, w, t)
    rng = np.random.default_rng(seed); boots = {it: [] for it in items}
    for _ in range(n_boot):
        bs = c.sample(len(c), replace=True, random_state=int(rng.integers(1e9)))
        w, t = tally(bs); th = bradley_terry(items, w, t)
        for it in items: boots[it].append(th.get(it, np.nan))
    df = pd.DataFrame({"show_id": items, "theta": [theta[i] for i in items],
                       "se": [np.nanstd(boots[i]) for i in items], "n_comparisons": [int(((c.show_a == i) | (c.show_b == i)).sum()) for i in items]})
    sh = df[~df.show_id.str.startswith("SEN:")]
    df["z"] = (df.theta - sh.theta.mean()) / sh.theta.std()     # anchors expressed in show-SD units
    df["period"] = period
    return df


def cmd_fit(args):
    from scipy.stats import spearmanr, pearsonr
    comp = pd.DataFrame([json.loads(l) for l in open(comp_path())])
    if RULER:   # show-show verdicts (anchored run if present, else this file) + ruler comparisons; ruler-ruler rows ("R") enter every period's fit
        is_ss = ~(comp.show_a.str.startswith("SEN:") | comp.show_b.str.startswith("SEN:"))
        if (OUT / "comparisons_anchored.jsonl").exists():
            ss = pd.DataFrame([json.loads(l) for l in open(OUT / "comparisons_anchored.jsonl")])
            ss = ss[~(ss.show_a.str.startswith("SEN:") | ss.show_b.str.startswith("SEN:"))]
        else:
            ss = comp[is_ss].copy(); comp = comp[~is_ss]
        comp["period"] = comp.period.str.replace("^R(P)", r"\1", regex=True)      # "RP2" -> "P2"; "R" stays
        parts = [ss]
        for period in PERIODS:
            rr = comp[comp.period == "R"].copy(); rr["period"] = period
            parts += [comp[comp.period == period], rr]
        comp = pd.concat(parts, ignore_index=True)
    comp["key"] = comp.pair_id.str.rsplit(":", n=1).str[0]
    comp["kind"] = np.where(comp.show_a.str.startswith("SEN:") & comp.show_b.str.startswith("SEN:"), "anchor-anchor",
                            np.where(comp.show_a.str.startswith("SEN:") | comp.show_b.str.startswith("SEN:"), "show-anchor", "show-show"))
    if ANCHORED:
        anc = pd.read_csv(ANCHORS, dtype={"show_id": str})
        nom = anc.drop_duplicates(["period", "show_id"]).set_index(["period", "show_id"])
        if RULER:
            lines = ["# Pairwise position scaling with a fixed Senate ruler: sandbox run", "",
                     f"Model `{MODEL}`; {len(comp):,} comparisons in the fits ({comp.kind.value_counts().to_dict()}; ruler-ruler verdicts enter both periods). The {nom.loc[RULER_PERIOD].shape[0]} senators' {PERIODS[RULER_PERIOD][0]}–{PERIODS[RULER_PERIOD][1]} floor-speech passages are the single reference set: each period's shows are compared with the same ruler passages under one period-neutral prompt, so a shift between periods is a shift of the shows against a constant reference. Show-show verdicts are those of the anchored run. The ruler's DW-NOMINATE scores map each period's scale onto NOMINATE units.", ""]
        else:
          lines = ["# Pairwise position scaling with Senate anchors: sandbox run", "",
                 f"Model `{MODEL}`; {len(comp):,} comparisons ({comp.kind.value_counts().to_dict()}); periods {PERIODS}; {PER_SHOW} passages and {MATCHUPS} show matchups + {ANCHOR_MATCHUPS} anchor matchups per show per period; {ANCHOR_SELF} anchor-anchor matchups per senator; both orderings. "
                 f"Anchors: Senate floor-speech passages (Congressional Record via govinfo) from {nom.groupby(level=0).size().to_dict()} senators (P1/P2), with DW-NOMINATE first-dimension scores (Voteview). The latent scale of each period is mapped onto NOMINATE units through the anchors, which bridges the periods.", ""]
        pilot = OUT / "comparisons.jsonl"
        if pilot.exists() and not RULER:
            old = pd.DataFrame([json.loads(l) for l in open(pilot)]).set_index("pair_id")
            m = comp[comp.kind == "show-show"].set_index("pair_id").join(old[["chunk_a", "chunk_b", "answer"]], rsuffix="_pilot", how="inner")
            m = m[(m.chunk_a == m.chunk_a_pilot) & (m.chunk_b == m.chunk_b_pilot)]
            if len(m):
                lines += [f"- Test-retest: {len(m):,} show-show comparisons were re-run on identical passage pairs (new prompt header, fresh calls); the verdict agrees with the pilot's in {(m.answer == m.answer_pilot).mean():.1%}.", ""]
    else:
        lines = ["# Pairwise position scaling: sandbox pilot", "", f"Model `{MODEL}`; {len(comp):,} comparisons; periods {PERIODS}; {PER_SHOW} passages and {MATCHUPS} matchups per show per period, both orderings.", ""]
    # order consistency & ties
    def flip(a): return {"A": "B", "B": "A", "Tie": "Tie"}[a]
    g = comp.groupby("key").apply(lambda d: None if len(d) < 2 else (d.sort_values("order").answer.iloc[0], flip(d.sort_values("order").answer.iloc[1])))
    g = g.dropna()
    agree = np.mean([a == b for a, b in g]); ties = (comp.answer == "Tie").mean()
    lines += [f"- Order consistency (verdict unchanged when A/B are swapped): {agree:.1%} of {len(g):,} matchups; tie rate {ties:.1%}.", ""]
    # monotonicity vs 7-point gap
    comp["gap"] = comp.l7a.map(LABEL7) - comp.l7b.map(LABEL7)
    cc = comp.dropna(subset=["gap"]); cc = cc[cc.answer != "Tie"]
    mono = cc.groupby(cc.gap.clip(-4, 4)).apply(lambda d: pd.Series({"p_A_right": (d.answer == "A").mean(), "n": len(d)}))
    lines += ["**Monotonicity against the 7-point labels of the two passages** (P(A judged further right) by the gap in 7-point codes, A minus B; a working scale rises left to right):", "", "| gap | P(A right) | n |", "|---|---|---|"]
    for gp, r in mono.iterrows(): lines.append(f"| {int(gp):+d} | {r.p_A_right:.2f} | {int(r.n)} |")
    lines.append("")
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    dime = pd.read_csv(ROOT / "data/output/shows_205_host_dime_scores.csv", dtype={"show_id": str}).set_index("show_id")
    lv = pd.read_csv(ROOT / "data/output/lean_validation.csv", dtype={"collection_id": str}); lv = lv[lv.match_status == "matched"].set_index("collection_id")
    fits = []
    for period in PERIODS:
        if (comp.period == period).sum() == 0: continue
        dfa = fit_period(comp, period, n_boot=args.boot)
        df = dfa[~dfa.show_id.str.startswith("SEN:")].copy(); A = dfa[dfa.show_id.str.startswith("SEN:")].copy()
        if ANCHORED and len(A):
            aper = RULER_PERIOD if RULER else period
            A["nominate"] = [nom.nominate_dim1.get((aper, s), np.nan) for s in A.show_id]
            A["party"] = [nom.party.get((aper, s), "") for s in A.show_id]
            A["name"] = [nom.show_name.get((aper, s), s) for s in A.show_id]
            A = A.dropna(subset=["nominate"])
            b, a = np.polyfit(A.nominate, A.theta, 1)          # theta = a + b * NOMINATE (NOMINATE is the near-error-free side)
            dfa["nominate_scale"] = (dfa.theta - a) / b; df["nominate_scale"] = (df.theta - a) / b; A["nominate_scale"] = (A.theta - a) / b
            rs = spearmanr(A.theta, A.nominate); rp = pearsonr(A.theta, A.nominate)
            rng_s = np.random.default_rng(SEED); sp, rmse = [], []
            for _ in range(200):
                idx = rng_s.permutation(len(A)); h1, h2 = A.iloc[idx[: len(A) // 2]], A.iloc[idx[len(A) // 2:]]
                b1, a1 = np.polyfit(h1.nominate, h1.theta, 1); pred = (h2.theta - a1) / b1
                sp.append(spearmanr(pred, h2.nominate).statistic); rmse.append(np.sqrt(np.mean((pred - h2.nominate) ** 2)))
            wrong = int(((A.party == "D") & (A.theta > A[A.party == "R"].theta.min())).sum() + ((A.party == "R") & (A.theta < A[A.party == "D"].theta.max())).sum())
            lines += [f"## Period {period}: {'ruler' if RULER else 'anchors'} ({len(A)} senators: {(A.party == 'D').sum()} D, {(A.party == 'R').sum()} R, {(A.party == 'I').sum()} I)", "",
                      f"- Anchor θ vs DW-NOMINATE dim 1: Spearman {rs.statistic:.2f}, Pearson {rp.statistic:.2f}; party means θ (show-SD units) D {A[A.party == 'D'].z.mean():+.2f}, R {A[A.party == 'R'].z.mean():+.2f}; senators inside the other party's range: {wrong}.",
                      f"- Split-half recovery of NOMINATE (map fitted on half the senators, applied to the other half, 200 splits): Spearman {np.mean(sp):.2f} (sd {np.std(sp):.2f}), RMSE {np.mean(rmse):.2f} NOMINATE units (anchor NOMINATE SD {A.nominate.std():.2f}).",
                      f"- Map: θ = {a:+.2f} + {b:.2f} × NOMINATE; one show-SD of θ = {df.theta.std() / b:.2f} NOMINATE units. Shows placed on the NOMINATE scale: median {df.nominate_scale.median():+.2f}, IQR {df.nominate_scale.quantile(.25):+.2f} to {df.nominate_scale.quantile(.75):+.2f}; "
                      f"{int((df.nominate_scale < A.nominate.min()).sum())} shows left of the most liberal senator ({A.nominate.min():+.2f}), {int((df.nominate_scale > A.nominate.max()).sum())} right of the most conservative ({A.nominate.max():+.2f}).",
                      "", "Anchors most left / most right (θ in show-SD units, NOMINATE in brackets):",
                      ", ".join(f"{n} ({z:+.2f} [{v:+.2f}])" for n, z, v in A.nsmallest(4, 'theta')[['name', 'z', 'nominate']].values), "",
                      ", ".join(f"{n} ({z:+.2f} [{v:+.2f}])" for n, z, v in A.nlargest(4, 'theta')[['name', 'z', 'nominate']].values), ""]
        fits.append(dfa)
        df["side"] = df.show_id.map(so.side); df["inten"] = df.show_id.map(so.inten); df["lean"] = df.show_id.map(so.lean)
        df["cfscore"] = pd.to_numeric(df.show_id.map(dime.avg_host_cfscore), errors="coerce")
        df["brookings"] = df.show_id.map(lv.brookings_partisan_leaning)
        lines += [f"## Period {period} ({PERIODS[period][0]}–{PERIODS[period][1]}): {len(df)} shows", "",
                  f"- Bootstrap SE of θ: median {df.se.median():.2f} (θ SD {df.theta.std():.2f}); reliability (1 − median SE²/var) ≈ {1 - (df.se.median() ** 2) / df.theta.var():.2f}.",]
        d = df.dropna(subset=["side"]); r1 = spearmanr(d.z, d.side); r2 = pearsonr(d.z, d.side)
        lines.append(f"- vs current direction score `side` (n={len(d)}): Spearman {r1.statistic:.2f}, Pearson {r2.statistic:.2f}.")
        d = df.dropna(subset=["inten"]); r1 = spearmanr(d.z.abs(), d.inten)
        lines.append(f"- |position| vs one-sidedness `inten` (n={len(d)}): Spearman {r1.statistic:.2f} (should be well below 1 if position ≠ emphasis).")
        d = df.dropna(subset=["cfscore"]); r1 = spearmanr(d.z, d.cfscore) if len(d) > 5 else None
        lines.append(f"- vs hosts' DIME CFscore (n={len(d)}): Spearman {r1.statistic:.2f}." if r1 else f"- DIME: n={len(d)}, too few.")
        d = df.dropna(subset=["lean"]);
        if len(d): lines.append(f"- Known groups: mean z for L shows {d[d.lean == 'L'].z.mean():+.2f} (n={int((d.lean == 'L').sum())}), R shows {d[d.lean == 'R'].z.mean():+.2f} (n={int((d.lean == 'R').sum())}); shows on the wrong side of 0: {int(((d.lean == 'L') & (d.z > 0)).sum() + ((d.lean == 'R') & (d.z < 0)).sum())}.")
        d = df.dropna(subset=["brookings"])
        if len(d) >= 5:
            lines.append(f"- Brookings matched shows (n={len(d)}): mean z by Brookings label {d.groupby('brookings').z.mean().round(2).to_dict()}.")
        lines += ["", "Most left / most right (z):", ", ".join(f"{so.show.get(s, s)} ({z:+.2f})" for s, z in df.nsmallest(5, 'z')[['show_id', 'z']].values), "", ", ".join(f"{so.show.get(s, s)} ({z:+.2f})" for s, z in df.nlargest(5, 'z')[['show_id', 'z']].values), ""]
    allf = pd.concat(fits); allf.to_csv(OUT / ("positions_ruler.csv" if RULER else "positions_anchored.csv" if ANCHORED else "positions.csv"), index=False)
    suffix = f"_{VARIANT}" if VARIANT else ""
    if len(fits) == 2:
        f1, f2 = (f[~f.show_id.str.startswith("SEN:")] for f in fits)
        cols = ["show_id", "z"] + (["nominate_scale"] if ANCHORED else [])
        both = f1[cols].merge(f2[cols], on="show_id", suffixes=("_P1", "_P2"))
        r = spearmanr(both.z_P1, both.z_P2)
        lines += ["## Across periods", "", f"- Shows in both periods: {len(both)}; Spearman of within-period z, P1 vs P2: {r.statistic:.2f}" + ("." if ANCHORED else " (each period scaled relative to itself; no external bridge yet).")]
        if RULER:
            r1, r2 = (f[f.show_id.str.startswith("SEN:")].set_index("show_id") for f in fits)
            cm = r1[["theta", "z"]].join(r2[["theta", "z"]], lsuffix="_P1", rsuffix="_P2").dropna()
            lines.append(f"- Ruler stability: the same {len(cm)} senators' passages fitted inside each period give positions with Spearman {spearmanr(cm.theta_P1, cm.theta_P2).statistic:.2f} (P1 fit vs P2 fit); their mean z (show-SD units) {cm.z_P1.mean():+.2f} in P1 vs {cm.z_P2.mean():+.2f} in P2, i.e. the show distribution sits {'further left of' if cm.z_P2.mean() > cm.z_P1.mean() else 'closer to / right of'} the ruler in P2.")
        if ANCHORED:
            d = both.nominate_scale_P2 - both.nominate_scale_P1
            rp = pearsonr(both.nominate_scale_P1, both.nominate_scale_P2)
            lines += [f"- Bridged through the anchors (NOMINATE units): Pearson {rp.statistic:.2f}; mean change P2 − P1 {d.mean():+.3f} (sd {d.std():.2f}); {int((d > 0).sum())} shows moved right, {int((d < 0).sum())} left; "
                      f"mean |change| {d.abs().mean():.2f} vs median bootstrap SE in NOMINATE units {(allf[~allf.show_id.str.startswith('SEN:')].se / allf.theta.std() * both.nominate_scale_P1.std()).median():.2f}.",
                      f"- Largest moves: right {', '.join(f'{so.show.get(s, s)} ({v:+.2f})' for s, v in both.assign(d=d).nlargest(3, 'd')[['show_id', 'd']].values)}; left {', '.join(f'{so.show.get(s, s)} ({v:+.2f})' for s, v in both.assign(d=d).nsmallest(3, 'd')[['show_id', 'd']].values)}."]
        lines.append("")
    lines += [f"API cost so far: ${cost():.2f} (this fit run only counts fit-time usage; see logs for scoring cost).", ""]
    if VARIANT:
        lines.insert(2, f"Variant `{VARIANT}`: show passages are host-only speech from the sandbox speaker layer (identified host voice, segment purity ≥ {HOST_PURITY}); {PER_SHOW_HOST} windows drawn per show per period, no politics pre-filter (passages without a stated position drop out at the breakdown step); rotating-presenter feeds and guest-hosted episodes excluded. Anchors, their breakdowns and the ruler-ruler verdicts are shared with the main run.")
        lines.insert(3, "")
    (ROOT / (f"results/pairwise_ruler{suffix}.md" if RULER else f"results/pairwise_anchored{suffix}.md" if ANCHORED else f"results/pairwise_pilot{suffix}.md")).write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare"); pr.add_argument("--host", action="store_true", help="host-only passages from the sandbox speaker layer")
    b = sub.add_parser("breakdown"); b.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("compare"); c.add_argument("--workers", type=int, default=4)
    f = sub.add_parser("fit"); f.add_argument("--boot", type=int, default=200)
    for x in (pr, b, c, f):
        x.add_argument("--variant", default="", help="name of a passage variant (own directory under data/output/pairwise/)")
    for x in (b, c, f):
        x.add_argument("--anchored", action="store_true", help="include Senate anchors (anchors.csv); separate comparison file and report")
        x.add_argument("--ruler", action="store_true", help="fixed ruler: the P1 anchors are the reference set for every period (implies --anchored)")
    for x in (b, c):
        x.add_argument("--tpm", type=int, default=None, help="tokens-per-minute budget for the pacer (default: score_ideology's 200k at 560 tokens/call)")
        x.add_argument("--tokens-per-call", type=int, default=560)
    args = ap.parse_args()
    if getattr(args, "tpm", None):
        score_ideology.MIN_INTERVAL = 60.0 / (args.tpm / args.tokens_per_call) * 1.1
    global ANCHORED, RULER, VARIANT, OUT
    VARIANT = getattr(args, "variant", "") or ""
    if VARIANT:
        OUT = ROOT / "data/output/pairwise" / VARIANT
    RULER = bool(getattr(args, "ruler", False))
    ANCHORED = bool(getattr(args, "anchored", False)) or RULER
    if args.cmd == "prepare" and args.host:
        cmd_prepare_host(args); return
    {"prepare": cmd_prepare, "breakdown": cmd_breakdown, "compare": cmd_compare, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
