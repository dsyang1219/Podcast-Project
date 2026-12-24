#!/usr/bin/env python3
"""Does the measure move when the model changes? Absolute rubric versus anchored pairwise positions, same text, different judges.

Two arms on the sandbox passages (passages.csv: 9,068 show passages, 204 shows, P1 2019-21 and P2 2024-26; anchors.csv: 2,020 Senate
floor passages of the 91 ruler senators), each run under several judge models:

  rubric   the production two-stage rubric (score_ideology.POLITICS then IDEOLOGY, 7-point, no context window) on every passage;
           show-period mean of the 7-point score over political passages; senators scored the same way.
  compare  the fixed-ruler pairwise design: every show-show verdict of the anchored run and every ruler comparison
           (comparisons_anchored.jsonl show-show rows + comparisons_ruler.jsonl), same passage pairs, same orderings, same extracted
           positions (breakdowns.jsonl, gpt-5.4-mini); only the judge changes. Bradley-Terry per period with the P1 ruler senators'
           DW-NOMINATE mapping the scale onto NOMINATE units.
  extract  the breakdown step itself (pairwise_scale.PROMPT_BREAK) redone by the judge on every passage -> breakdowns_<judge>.jsonl;
           compare --own-extraction then judges the same pairs from the judge's own breakdowns (comparisons_<judge>_own.jsonl), so the
           whole pipeline, not only the verdict step, varies with the model.
  fit      per judge: rubric means and spreads, anchored positions, senator recovery, cross-judge agreement, the P1->P2 shift under each.

Judges: OpenAI models by name, or a local open-weight model as local:<hf repo id> (transformers, greedy decoding, bf16; --shardwise builds
the model on the meta device and copies each safetensors shard straight to the GPU, which keeps the peak at model size + one shard).

    .venv/bin/python step4_ideology/drift_experiment.py rubric  --model gpt-4o-mini-2024-07-18
    .venv/bin/python step4_ideology/drift_experiment.py compare --model gpt-4o-mini-2024-07-18
    .venv/bin/python step4_ideology/drift_experiment.py rubric  --model local:Qwen/Qwen3-32B --batch 16 --shardwise
    .venv/bin/python step4_ideology/drift_experiment.py extract --model gpt-4o-mini-2024-07-18
    .venv/bin/python step4_ideology/drift_experiment.py compare --model gpt-4o-mini-2024-07-18 --own-extraction
    .venv/bin/python step4_ideology/drift_experiment.py fit
"""
from __future__ import annotations

import argparse, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step4_ideology"))
import score_ideology as si  # noqa: E402
import pairwise_scale as ps  # noqa: E402
from pairwise_scale import (OUT, PERIODS, SYSTEM_CMP, PROMPT_CMP, PROMPT_CMP_ANCHORED, PROMPT_CMP_RULER, JUDGE_PERIOD, JUDGE_RULER,  # noqa: E402
                            LABEL7, jschema, fit_period, load_env, pace)

DOUT = OUT / "drift"; DOUT.mkdir(parents=True, exist_ok=True)
LABELS = {"P1": "2019-2021", "P2": "2024-2026"}
RULER_PERIOD = "P1"
# $/M tokens (in, out); mini is the project's known price, the rest are list prices at the time of writing, for the cost line only
PRICE = {"gpt-4o-mini-2024-07-18": (0.15, 0.60), "gpt-4.1-mini-2025-04-14": (0.40, 1.60), "gpt-5.4-mini-2026-03-17": (0.25, 2.00),
         "gpt-5.4-nano-2026-03-17": (0.05, 0.40), "gpt-5.4-2026-03-05": (2.50, 15.00), "gpt-5.5-2026-04-23": (2.50, 15.00), "gpt-5.2-2025-12-11": (1.75, 14.00)}
REASONING = ("gpt-5.1", "gpt-5.2", "gpt-5.4-2", "gpt-5.5")   # non-mini gpt-5.x reason before answering and need output room
_lock = threading.Lock(); _usage = {}; _errors = {"n": 0}


def tag(model): return model.replace("local:", "").replace("/", "_")


# ---------------------------------------------------------------- backends
class OpenAIBackend:
    def __init__(self, model):
        load_env(); from openai import OpenAI
        self.cl = OpenAI(); self.model = model
        self.max_tokens = 2000 if model.startswith(REASONING) else 48
        _usage.setdefault(model, {"in": 0, "out": 0})

    def ask(self, system, prompt, key, values, tries=5):
        backoff = 4.0
        for k in range(tries):
            pace()
            try:
                r = self.cl.chat.completions.create(model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                                    response_format=jschema(key, {key: {"type": "string", "enum": values}}), max_completion_tokens=self.max_tokens)
                u = getattr(r, "usage", None)
                if u is not None:
                    with _lock: _usage[self.model]["in"] += u.prompt_tokens or 0; _usage[self.model]["out"] += u.completion_tokens or 0
                return json.loads(r.choices[0].message.content)[key]
            except Exception as e:
                with _lock: _errors["n"] += 1
                if k == tries - 1: print(f"    give up: {type(e).__name__} {str(e)[:100]}", flush=True); return None
                time.sleep(backoff if "429" in str(e) else 3); backoff = min(backoff * 2, 240)

    def ask_many(self, items, workers):
        """items: list of (id, system, prompt, key, values) -> dict id -> answer"""
        out = {}
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(self.ask, s, p, k, v): i for i, s, p, k, v in items}
            for fu in as_completed(futs): out[futs[fu]] = fu.result()
        return out

    def ask_text(self, system, prompt, key, max_tokens=320, tries=5):
        """free-text answer under a one-string JSON schema (the production breakdown call)"""
        backoff = 4.0
        for k in range(tries):
            pace()
            try:
                r = self.cl.chat.completions.create(model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                                    response_format=jschema(key, {key: {"type": "string"}}),
                                                    max_completion_tokens=max_tokens + (2000 if self.model.startswith(REASONING) else 0))
                u = getattr(r, "usage", None)
                if u is not None:
                    with _lock: _usage[self.model]["in"] += u.prompt_tokens or 0; _usage[self.model]["out"] += u.completion_tokens or 0
                return json.loads(r.choices[0].message.content)[key]
            except Exception as e:
                with _lock: _errors["n"] += 1
                if k == tries - 1: print(f"    give up: {type(e).__name__} {str(e)[:100]}", flush=True); return None
                time.sleep(backoff if "429" in str(e) else 3); backoff = min(backoff * 2, 240)

    def ask_text_many(self, items, workers):
        """items: list of (id, system, prompt, key) -> dict id -> text"""
        out = {}
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(self.ask_text, s, p, k): i for i, s, p, k in items}
            for fu in as_completed(futs): out[futs[fu]] = fu.result()
        return out

    def cost(self):
        pin, pout = PRICE.get(self.model, (0, 0)); u = _usage[self.model]
        return (u["in"] * pin + u["out"] * pout) / 1e6


class LocalBackend:
    """Open-weight judge through transformers: chat template, greedy decoding, answer parsed against the allowed values."""
    def __init__(self, repo, batch=16, shardwise=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = repo; self.batch = batch
        self.tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        self.m = self._load_shardwise(repo, torch) if shardwise else AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda")
        self.m.eval(); self.torch = torch
        self.parse_fail = 0; self.raw = {}           # raw replies, written next to the parsed answer
        print(f"    loaded {repo}: {torch.cuda.memory_allocated() / 2**30:.1f} GiB on the GPU", flush=True)

    @staticmethod
    def _load_shardwise(repo, torch):
        """Skeleton on the meta device, storage allocated empty on the GPU, each safetensors shard copied in directly (no CPU copy of the
        whole model, which is what runs the 121 GB unified memory out for Qwen3-32B). Non-persistent buffers (rotary inv_freq) are recomputed."""
        from transformers import AutoConfig, AutoModelForCausalLM
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        cfg = AutoConfig.from_pretrained(repo)
        with torch.device("meta"): m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
        m.to_empty(device="cuda")
        d = Path(snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"]))
        targets = dict(m.named_parameters()); targets.update({k: v for k, v in m.named_buffers()})
        loaded, unknown = set(), []
        for shard in sorted(d.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt", device="cuda") as f:
                for name in f.keys():
                    if name in targets:
                        with torch.no_grad(): targets[name].copy_(f.get_tensor(name).to(targets[name].dtype))
                        loaded.add(name)
                    else: unknown.append(name)
            torch.cuda.empty_cache(); print(f"    {shard.name}  {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
        if getattr(cfg, "tie_word_embeddings", False): m.tie_weights()
        persistent = {k for k, _ in m.named_parameters()} | {n + ("." if n else "") + bn for n, mod in m.named_modules() for bn in mod._buffers if bn not in mod._non_persistent_buffers_set}
        missing = sorted(persistent - loaded - ({"lm_head.weight"} if getattr(cfg, "tie_word_embeddings", False) else set()))
        if missing or unknown: print(f"    shardwise: {len(missing)} missing {missing[:5]}, {len(unknown)} unknown {unknown[:5]}", flush=True)
        assert not missing, "shard-wise load left parameters uninitialised"
        for name, mod in list(m.named_modules()):      # rotary embeddings: inv_freq is computed in __init__, not stored in the checkpoint; rebuild the module
            if hasattr(mod, "inv_freq") and hasattr(mod, "rope_type"):
                parent, attr = name.rsplit(".", 1); setattr(m.get_submodule(parent), attr, type(mod)(mod.config, device="cuda"))
        return m

    def _render(self, system, prompt, values):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt + "\n\nAnswer with exactly one of: " + ", ".join(values) + ". Output the answer only."}]
        try: return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @staticmethod
    def _match(text, values):
        """Allowed value named by the reply. A JSON reply ({"answer": "B"}) is read as JSON; otherwise the reply must start with a value or
        contain it as a whole word. Substring matching is not used: it read {"answer": "B"} as A, because "answer" contains an a."""
        import re
        t = text.strip()
        if t.startswith("```"): t = t.strip("`").removeprefix("json").strip()
        if t.startswith("{"):
            try:
                obj = json.loads(t[: t.index("}") + 1]); t = str(next(iter(obj.values()))) if obj else ""
            except Exception: pass
        t = t.strip().strip('"\'.`*').lower()
        if not t: return None
        for v in sorted(values, key=len, reverse=True):       # longest first: "moderately_liberal" before "moderate"; whole word only
            if re.match(re.escape(v.lower()) + r"(?![a-z_])", t): return v
        for v in sorted(values, key=len, reverse=True):
            if re.search(r"(?<![a-z_])" + re.escape(v.lower()) + r"(?![a-z_])", t): return v
        return None

    def ask_many(self, items, workers=None):
        out = {}
        order = sorted(range(len(items)), key=lambda i: len(items[i][2]))   # length-sorted batches, less padding
        for s in range(0, len(order), self.batch):
            idx = order[s: s + self.batch]
            texts = [self._render(items[i][1], items[i][2], items[i][4]) for i in idx]
            enc = self.tok(texts, return_tensors="pt", padding=True).to("cuda")
            with self.torch.no_grad():
                gen = self.m.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=self.tok.pad_token_id)
            dec = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, txt in zip(idx, dec):
                ans = self._match(txt, items[i][4])
                if ans is None: self.parse_fail += 1
                out[items[i][0]] = ans; self.raw[items[i][0]] = txt
            if (s // self.batch) % 50 == 0: print(f"    {s + len(idx):,}/{len(items):,}  parse failures {self.parse_fail}", flush=True)
        return out

    def ask_text_many(self, items, workers=None, max_new_tokens=320):
        """items: list of (id, system, prompt, key) -> dict id -> text (free generation, thinking off)"""
        out = {}
        order = sorted(range(len(items)), key=lambda i: len(items[i][2]))
        for s in range(0, len(order), self.batch):
            idx = order[s: s + self.batch]
            msgs = [[{"role": "system", "content": items[i][1]}, {"role": "user", "content": items[i][2]}] for i in idx]
            try: texts = [self.tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True, enable_thinking=False) for mm in msgs]
            except TypeError: texts = [self.tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True) for mm in msgs]
            enc = self.tok(texts, return_tensors="pt", padding=True).to("cuda")
            with self.torch.no_grad():
                gen = self.m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id)
            dec = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, txt in zip(idx, dec): out[items[i][0]] = txt.strip()
            if (s // self.batch) % 20 == 0: print(f"    {s + len(idx):,}/{len(items):,}", flush=True)
        return out

    def cost(self): return 0.0


def backend(model, batch=16, shardwise=False):
    return LocalBackend(model[len("local:"):], batch, shardwise) if model.startswith("local:") else OpenAIBackend(model)


# ---------------------------------------------------------------- data
def all_passages():
    cols = ["period", "show_id", "chunk_id", "pub_date", "text"]
    p = pd.read_csv(OUT / "passages.csv", dtype=str)[cols]; p["kind"] = "show"
    a = pd.read_csv(OUT / "anchors.csv", dtype=str)[cols]; a["kind"] = "anchor"
    return pd.concat([p, a], ignore_index=True).drop_duplicates("chunk_id")


def usable(pos):
    return pos is not None and isinstance(pos, str) and pos.strip().lower() != "none" and len(pos.strip()) > 8   # pairwise_scale.cmd_compare's rule


def comparison_plan(breakdowns=None):
    """every show-show verdict of the anchored run plus every ruler comparison, with the positions from `breakdowns` (default: the production
    gpt-5.4-mini file). With a judge's own breakdowns, pairs where either passage yielded no position are dropped, as they would be in production."""
    rows = []
    for l in open(OUT / "comparisons_anchored.jsonl"):
        d = json.loads(l)
        if d["show_a"].startswith("SEN:") or d["show_b"].startswith("SEN:"): continue
        rows.append(d)
    rows += [json.loads(l) for l in open(OUT / "comparisons_ruler.jsonl")]
    br = {}
    for l in open(breakdowns or OUT / "breakdowns.jsonl"):
        d = json.loads(l); br[d["chunk_id"]] = d["positions"]
    keep = []
    for d in rows:
        d["pa"], d["pb"] = br.get(d["chunk_a"]), br.get(d["chunk_b"])
        if usable(d["pa"]) and usable(d["pb"]): keep.append(d)
    if len(keep) < len(rows): print(f"  {len(rows) - len(keep):,} of {len(rows):,} planned comparisons dropped: no usable position on one side under this extraction", flush=True)
    return keep


def cmp_prompt(d):
    if d["show_a"].startswith("SEN:") or d["show_b"].startswith("SEN:"): head, judge = PROMPT_CMP_RULER, JUDGE_RULER
    else: head = PROMPT_CMP_ANCHORED.format(period=LABELS[d["period"]]); judge = JUDGE_PERIOD.format(period=LABELS[d["period"]])
    return PROMPT_CMP.format(head=head, judge=judge, a=d["pa"], b=d["pb"])


# ---------------------------------------------------------------- commands
def cmd_rubric(args):
    out = DOUT / f"rubric_{tag(args.model)}.jsonl"
    done = {json.loads(l)["chunk_id"] for l in open(out)} if out.exists() else set()
    P = all_passages(); P = P[~P.chunk_id.isin(done)]
    if args.limit: P = P.head(args.limit)
    print(f"rubric {args.model}: {len(P):,} passages to score ({len(done):,} done)", flush=True)
    if P.empty: return
    be = backend(args.model, args.batch, args.shardwise); si.MIN_INTERVAL = args.interval
    f = open(out, "a"); t0 = time.monotonic()
    for s in range(0, len(P), args.chunk):
        part = P.iloc[s: s + args.chunk]
        items = [(r.chunk_id, si.SYSTEM, si.POLITICS.replace("{CONTEXT}", "").replace("{TRANSCRIPT}", r.text), "politics", ["Yes", "No"]) for r in part.itertuples()]
        pol = be.ask_many(items, args.workers)
        yes = [r for r in part.itertuples() if pol.get(r.chunk_id) == "Yes"]
        items = [(r.chunk_id, si.SYSTEM, si.IDEOLOGY.replace("{CONTEXT}", "").replace("{TRANSCRIPT}", r.text), "ideology", si.IDEO_VALUES) for r in yes]
        ide = be.ask_many(items, args.workers) if items else {}
        for r in part.itertuples():
            if pol.get(r.chunk_id) is None: continue
            rec = {"chunk_id": r.chunk_id, "period": r.period, "show_id": r.show_id, "politics": pol[r.chunk_id], "ideology": ide.get(r.chunk_id, ""), "model": args.model}
            if getattr(be, "raw", None): rec["raw_politics"] = be.raw.get(r.chunk_id)
            f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"  {min(s + args.chunk, len(P)):,}/{len(P):,}  {(time.monotonic() - t0) / 60:.1f} min  ~${be.cost():.2f}  errors {_errors['n']}", flush=True)


def cmd_extract(args):
    """the production breakdown prompt, answered by the judge, for every show passage and anchor"""
    out = DOUT / f"breakdowns_{tag(args.model)}.jsonl"
    done = {json.loads(l)["chunk_id"] for l in open(out)} if out.exists() else set()
    P = all_passages(); P = P[~P.chunk_id.isin(done)]
    if args.limit: P = P.head(args.limit)
    print(f"extract {args.model}: {len(P):,} passages to break down ({len(done):,} done)", flush=True)
    if P.empty: return
    be = backend(args.model, args.batch, args.shardwise); si.MIN_INTERVAL = args.interval
    f = open(out, "a"); t0 = time.monotonic()
    for s in range(0, len(P), args.chunk):
        part = P.iloc[s: s + args.chunk]
        items = [(r.chunk_id, ps.SYSTEM_BREAK, ps.PROMPT_BREAK.format(genre=ps.GENRE[r.kind], date=r.pub_date, text=r.text), "positions") for r in part.itertuples()]
        res = be.ask_text_many(items, args.workers)
        for r in part.itertuples():
            pos = res.get(r.chunk_id)
            if pos is None: continue
            f.write(json.dumps({"chunk_id": r.chunk_id, "positions": pos.strip(), "model": args.model}) + "\n")
        f.flush()
        print(f"  {min(s + args.chunk, len(P)):,}/{len(P):,}  {(time.monotonic() - t0) / 60:.1f} min  ~${be.cost():.2f}  errors {_errors['n']}", flush=True)


def cmd_compare(args):
    own = DOUT / f"breakdowns_{tag(args.model)}.jsonl" if args.own_extraction else None
    out = DOUT / f"comparisons_{tag(args.model)}{'_own' if own else ''}.jsonl"
    done = {json.loads(l)["pair_id"] for l in open(out)} if out.exists() else set()
    plan = [d for d in comparison_plan(own) if d["pair_id"] not in done]
    if args.limit: plan = plan[: args.limit]
    print(f"compare {args.model}{' (own extraction)' if own else ''}: {len(plan):,} comparisons to judge ({len(done):,} done)", flush=True)
    if not plan: return
    be = backend(args.model, args.batch, args.shardwise); si.MIN_INTERVAL = args.interval
    f = open(out, "a"); t0 = time.monotonic()
    for s in range(0, len(plan), args.chunk):
        part = plan[s: s + args.chunk]
        items = [(d["pair_id"], SYSTEM_CMP, cmp_prompt(d), "answer", ["A", "B", "Tie"]) for d in part]
        ans = be.ask_many(items, args.workers)
        for d in part:
            a = ans.get(d["pair_id"])
            if a is None: continue
            rec = {k: v for k, v in d.items() if k not in ("pa", "pb", "answer")}; rec["answer"] = a; rec["model"] = args.model
            if getattr(be, "raw", None): rec["raw"] = be.raw.get(d["pair_id"])
            f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"  {min(s + args.chunk, len(plan)):,}/{len(plan):,}  {(time.monotonic() - t0) / 60:.1f} min  ~${be.cost():.2f}  errors {_errors['n']}", flush=True)


def assemble(comp):
    """replicates cmd_fit's RULER assembly: show-show rows per period + ruler rows (RP1 -> P1) + ruler-ruler rows (R) into both periods"""
    is_ss = ~(comp.show_a.str.startswith("SEN:") | comp.show_b.str.startswith("SEN:"))
    ss = comp[is_ss].copy(); rr = comp[~is_ss].copy()
    rr["period"] = rr.period.str.replace("^R(P)", r"\1", regex=True)
    parts = [ss]
    for period in PERIODS:
        r0 = rr[rr.period == "R"].copy(); r0["period"] = period
        parts += [rr[rr.period == period], r0]
    return pd.concat(parts, ignore_index=True)


def fit_judge(c, nom, n_boot):
    """fixed-ruler fit per period, mapped onto NOMINATE through the P1 ruler senators; returns positions and the summary statistics"""
    from scipy.stats import spearmanr
    fits = []
    for period in PERIODS:
        dfa = fit_period(c, period, n_boot=n_boot)
        A = dfa[dfa.show_id.str.startswith("SEN:")].copy(); A["nominate"] = A.show_id.map(nom.nominate_dim1); A = A.dropna(subset=["nominate"])
        b, a = np.polyfit(A.nominate, A.theta, 1)
        dfa["nominate_scale"] = (dfa.theta - a) / b; dfa["se_nominate"] = dfa.se / b
        dfa["sen_spearman"] = spearmanr(A.theta, A.nominate).statistic
        fits.append(dfa)
    F = pd.concat(fits)
    shows = F[~F.show_id.str.startswith("SEN:")]
    p2 = shows[shows.period == "P2"]; p1 = shows[shows.period == "P1"]
    c2 = c.copy(); c2["key"] = c2.pair_id.str.rsplit(":", n=1).str[0]
    both = c2.groupby("key").answer.agg(list); both = both[both.str.len() == 2]
    stats = dict(n=len(c), ties=float((c.answer == "Tie").mean()), order_consistent=float(np.mean([(x[0] != x[1]) and "Tie" not in x for x in both])),
                 mean_P2=p2.nominate_scale.mean(), sd_P2=p2.nominate_scale.std(), mean_P1=p1.nominate_scale.mean(), sd_P1=p1.nominate_scale.std(),
                 median_se_P2=p2.se_nominate.median(), sen_spearman_P1=F[F.period == "P1"].sen_spearman.iloc[0], sen_spearman_P2=F[F.period == "P2"].sen_spearman.iloc[0])
    return F, stats


def cmd_fit(args):
    from scipy.stats import spearmanr, pearsonr
    anc = pd.read_csv(OUT / "anchors.csv", dtype={"show_id": str}).drop_duplicates(["period", "show_id"])
    nom = anc[anc.period == RULER_PERIOD].set_index("show_id")
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    models = sorted({p.stem.split("_", 1)[1] for p in DOUT.glob("rubric_*.jsonl")} | {p.stem.split("_", 1)[1].removesuffix("_own") for p in DOUT.glob("comparisons_*.jsonl")})
    if args.models: models = args.models.split(",")
    R, PW, PWO, SEN_R, SEN_P = {}, {}, {}, {}, {}     # PWO: positions when the judge also did the extraction
    rows = []
    for m in models:
        row = {"model": m}
        rp = DOUT / f"rubric_{m}.jsonl"
        if rp.exists() and sum(1 for _ in open(rp)) >= 1000:      # partial files (a run in progress) are skipped
            r = pd.DataFrame([json.loads(l) for l in open(rp)])
            r["score"] = r.ideology.map(LABEL7)
            pol = r[r.politics == "Yes"]
            sh = pol[~pol.show_id.str.startswith("SEN:")]; se = pol[pol.show_id.str.startswith("SEN:")]
            R[m] = sh.groupby(["period", "show_id"]).score.agg(["mean", "count"]).reset_index()
            SEN_R[m] = se.groupby("show_id").score.mean()
            sj = SEN_R[m].to_frame("score").join(nom[["nominate_dim1", "party"]]).dropna()
            row.update(rubric_n=len(r), rubric_political=float((r.politics == "Yes").mean()), rubric_moderate=float((pol.ideology == "moderate").mean()),
                       rubric_mean_P2=R[m][R[m].period == "P2"]["mean"].mean(), rubric_sd_P2=R[m][R[m].period == "P2"]["mean"].std(),
                       rubric_mean_P1=R[m][R[m].period == "P1"]["mean"].mean(), rubric_sd_P1=R[m][R[m].period == "P1"]["mean"].std(),
                       rubric_sen_spearman=spearmanr(sj.score, sj.nominate_dim1).statistic, rubric_sen_D=sj[sj.party == "D"].score.mean(), rubric_sen_R=sj[sj.party == "R"].score.mean())
        for suffix, dic, pre in (("", PW, "pw_"), ("_own", PWO, "own_")):
            cp = DOUT / f"comparisons_{m}{suffix}.jsonl"
            if not cp.exists() or sum(1 for _ in open(cp)) < 1000: continue
            c = assemble(pd.DataFrame([json.loads(l) for l in open(cp)]))
            F, stats = fit_judge(c, nom, args.boot); dic[m] = F
            row.update({pre + k: v for k, v in stats.items()})
        if len(row) > 1: rows.append(row)
    models = [r["model"] for r in rows]
    T = pd.DataFrame(rows).set_index("model"); T.to_csv(DOUT / "drift_summary.csv")
    ref = "gpt-5.4-mini-2026-03-17" if "gpt-5.4-mini-2026-03-17" in models else models[0]

    def pairs(dic, key, period, col):
        names = [m for m in dic if m in models]; M = pd.DataFrame(index=names, columns=names, dtype=float)
        for a_ in names:
            for b_ in names:
                x = dic[a_][dic[a_].period == period].set_index("show_id")[col]; y = dic[b_][dic[b_].period == period].set_index("show_id")[col]
                j = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna(); j = j[~j.index.str.startswith("SEN:")]      # shows only; the senators are the ruler
                M.loc[a_, b_] = spearmanr(j.x, j.y).statistic if len(j) > 5 else np.nan
        return M
    md = ["# Does the measure move when the model changes?\n",
          "Same sandbox passages, same extracted positions, same comparison pairs; only the judge model changes. Rubric arm: the production two-stage 7-point rubric "
          "(no context window), show-period mean over political passages. Pairwise arm: fixed-ruler design refitted per judge, positions in DW-NOMINATE units through the P1 ruler senators.\n",
          "## Per judge\n",
          "| judge | rubric: political | moderate | mean P2 (sd) | mean P1 (sd) | senators rho | D / R mean | pairwise: ties | order-consistent | mean P2 (sd) | mean P1 (sd) | median SE | senators rho P1 / P2 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def f(x, nd=2): return "" if pd.isna(x) else f"{x:.{nd}f}"
    for m, r in T.iterrows():
        md.append(f"| {m} | {f(r.get('rubric_political'))} | {f(r.get('rubric_moderate'))} | {f(r.get('rubric_mean_P2'))} ({f(r.get('rubric_sd_P2'))}) | {f(r.get('rubric_mean_P1'))} ({f(r.get('rubric_sd_P1'))}) | "
                  f"{f(r.get('rubric_sen_spearman'))} | {f(r.get('rubric_sen_D'))} / {f(r.get('rubric_sen_R'))} | {f(r.get('pw_ties'))} | {f(r.get('pw_order_consistent'))} | "
                  f"{f(r.get('pw_mean_P2'))} ({f(r.get('pw_sd_P2'))}) | {f(r.get('pw_mean_P1'))} ({f(r.get('pw_sd_P1'))}) | {f(r.get('pw_median_se_P2'))} | {f(r.get('pw_sen_spearman_P1'))} / {f(r.get('pw_sen_spearman_P2'))} |")
    for name, dic, col, unit in [("rubric show means", R, "mean", "scale points"), ("anchored positions", PW, "nominate_scale", "NOMINATE units")]:
        if len([m for m in dic if m in models]) < 2: continue
        M = pairs(dic, name, "P2", col)
        md += [f"\n## Cross-judge agreement, {name}, P2 (Spearman over shows)\n", "| | " + " | ".join(M.columns) + " |", "|---|" + "---|" * len(M.columns)]
        for a_ in M.index: md.append(f"| {a_} | " + " | ".join(f(M.loc[a_, b_]) for b_ in M.columns) + " |")
        md += [f"\nMean difference from {ref}, P2, shows only ({unit}; a level shift between judges is what an absolute scale cannot rule out):\n"]
        xr = dic[ref][(dic[ref].period == "P2") & ~dic[ref].show_id.str.startswith("SEN:")].set_index("show_id")[col]
        for m in dic:
            if m == ref or m not in models: continue
            x = dic[m][dic[m].period == "P2"].set_index("show_id")[col]; j = pd.concat([x, xr], axis=1, keys=["x", "r"]).dropna()
            d = j.x - j.r; md.append(f"- {m}: mean {d.mean():+.3f}, sd of differences {d.std():.3f}, mean |diff| {d.abs().mean():.3f}, n {len(j)}")
    # the P1 -> P2 shift under each judge
    md += ["\n## The 2019-21 to 2024-26 shift under each judge (shows in both periods)\n", "| judge | rubric mean change (sd) | n | anchored mean change in NOMINATE units (sd) | right / left | n |", "|---|---|---|---|---|---|"]
    for m in models:
        cells = [m]
        if m in R:
            w = R[m].pivot(index="show_id", columns="period", values="mean").dropna(); d = w.P2 - w.P1; cells += [f"{d.mean():+.3f} ({d.std():.2f})", str(len(d))]
        else: cells += ["", ""]
        if m in PW:
            s_ = PW[m][~PW[m].show_id.str.startswith("SEN:")].pivot(index="show_id", columns="period", values="nominate_scale").dropna(); d = s_.P2 - s_.P1
            cells += [f"{d.mean():+.3f} ({d.std():.2f})", f"{int((d > 0).sum())} / {int((d < 0).sum())}", str(len(d))]
        else: cells += ["", "", ""]
        md.append("| " + " | ".join(cells) + " |")
    def shift(F):
        w = F[~F.show_id.str.startswith("SEN:")].pivot(index="show_id", columns="period", values="nominate_scale").dropna(); return w.P2 - w.P1
    if PWO:
        md += ["\n## Full pipeline: positions extracted by the judge itself\n",
               "Above, the extracted positions came from gpt-5.4-mini for every judge, so only the verdict step varied. Here each judge also redoes the extraction "
               "step (the production breakdown prompt) on every passage and anchor, and then judges the same planned pairs from its own extraction; pairs where its "
               "extraction found no position on one side are dropped, as in production.\n",
               "| judge | pairs judged | ties | order-consistent | mean P2 (sd) | mean P1 (sd) | median SE | senators rho P1 / P2 | rho with fixed-extraction positions, P2 | shift P1->P2 (sd) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for m in models:
            if m not in PWO: continue
            r = T.loc[m]; F = PWO[m]
            x = F[(F.period == "P2") & ~F.show_id.str.startswith("SEN:")].set_index("show_id").nominate_scale
            rho = ""
            if m in PW:
                y = PW[m][(PW[m].period == "P2") & ~PW[m].show_id.str.startswith("SEN:")].set_index("show_id").nominate_scale
                j = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna(); rho = f(spearmanr(j.x, j.y).statistic)
            d = shift(F)
            md.append(f"| {m} | {int(r.own_n):,} | {f(r.own_ties)} | {f(r.own_order_consistent)} | {f(r.own_mean_P2)} ({f(r.own_sd_P2)}) | {f(r.own_mean_P1)} ({f(r.own_sd_P1)}) | "
                      f"{f(r.own_median_se_P2)} | {f(r.own_sen_spearman_P1)} / {f(r.own_sen_spearman_P2)} | {rho} | {d.mean():+.3f} ({d.std():.2f}) |")
        if len(PWO) >= 2:
            M = pairs(PWO, "own", "P2", "nominate_scale")
            md += ["\nCross-judge agreement with each judge's own extraction, P2 (Spearman over shows):\n", "| | " + " | ".join(M.columns) + " |", "|---|" + "---|" * len(M.columns)]
            for a_ in M.index: md.append(f"| {a_} | " + " | ".join(f(M.loc[a_, b_]) for b_ in M.columns) + " |")
            refo = ref if ref in PWO else list(PWO)[0]
            md += [f"\nMean difference from {refo}, P2 (NOMINATE units), each judge's own extraction:\n"]
            xr = PWO[refo][(PWO[refo].period == "P2") & ~PWO[refo].show_id.str.startswith("SEN:")].set_index("show_id").nominate_scale
            for m in PWO:
                if m == refo: continue
                x = PWO[m][PWO[m].period == "P2"].set_index("show_id").nominate_scale; j = pd.concat([x, xr], axis=1, keys=["x", "r"]).dropna(); d = j.x - j.r
                md.append(f"- {m}: mean {d.mean():+.3f}, sd of differences {d.std():.3f}, mean |diff| {d.abs().mean():.3f}, n {len(j)}")
    md += ["\n## Figure\n", "figures/drift_experiment.png: per judge, the distribution of show scores in 2024-26 under the rubric (left) and under the anchored scale (middle), "
           "and the estimated 2019-21 to 2024-26 shift under each (right)."]
    if PWO: md.append("figures/drift_experiment_own.png: the same with each judge's own extraction (left), and the shift under the rubric, the anchored scale with fixed "
                      "extraction and the anchored scale with the judge's own extraction (right).")
    (ROOT / "results/drift_experiment.md").write_text("\n".join(md) + "\n")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    short = {"gpt-4o-mini-2024-07-18": "gpt-4o-mini\n(2024)", "gpt-4.1-mini-2025-04-14": "gpt-4.1-mini\n(2025)", "gpt-5.4-mini-2026-03-17": "gpt-5.4-mini\n(2026)",
             "Qwen_Qwen3-32B": "Qwen3-32B\n(open)", "Qwen_Qwen3-14B": "Qwen3-14B\n(open)", "gpt-5.5-2026-04-23": "gpt-5.5\n(2026)"}
    ms = [m for m in models if m in R and m in PW]
    rng = np.random.default_rng(0)

    def strip(a, dic, col, title, ylab, ms):
        allv = np.concatenate([dic[m][(dic[m].period == "P2") & ~dic[m].show_id.str.startswith("SEN:")][col].values for m in ms])
        ylo, yhi = np.percentile(allv, 0.5) - 1.0, np.percentile(allv, 99.5) + 1.0     # a show with almost no surviving pairs can sit far outside; clip and mark it
        for i, m in enumerate(ms):
            d = dic[m][dic[m].period == "P2"]
            if col == "nominate_scale": d = d[~d.show_id.str.startswith("SEN:")]
            y = d[col].values; x = i + rng.uniform(-0.18, 0.18, len(y))
            out = (y < ylo) | (y > yhi)
            a.scatter(x[~out], y[~out], s=7, color="#1f4e79", alpha=0.35, lw=0)
            if out.any(): a.scatter(x[out], np.clip(y[out], ylo, yhi), s=18, color="#1f4e79", alpha=0.8, marker="v", lw=0); a.text(i + 0.22, ylo, f"{out.sum()} off scale", fontsize=6.5, color="#1f4e79", va="bottom")
            a.hlines(y.mean(), i - 0.3, i + 0.3, color="#c8601a", lw=2.2)
            a.vlines(i + 0.3, y.mean() - y.std(), y.mean() + y.std(), color="#c8601a", lw=1.2)
            yc = np.clip(y, ylo, yhi)
            a.text(i, yc.min() - (0.12 + 0.1 * (i % 2)) * (yc.max() - yc.min()), f"mean {y.mean():+.2f}\nsd {y.std():.2f}", ha="center", va="top", fontsize=7.5, color="#c8601a")
        a.set_xticks(range(len(ms))); a.set_xticklabels([short.get(m, m) for m in ms], fontsize=7.5); a.set_title(title, fontsize=10, loc="left"); a.set_ylabel(ylab, fontsize=8.5)
        a.axhline(0, color="#bbb", lw=0.8, zorder=0); a.spines[["top", "right"]].set_visible(False)
        lo, hi = max(allv.min(), ylo), min(allv.max(), yhi)
        a.set_ylim(lo - 0.35 * (hi - lo), hi + 0.05 * (hi - lo))
        if col == "nominate_scale":
            nomP = nom.nominate_dim1.dropna()
            a.axhline(nomP[nom.party == "D"].median(), color="#2c7bb6", lw=0.8, ls=":"); a.axhline(nomP[nom.party == "R"].median(), color="#d7191c", lw=0.8, ls=":")
            a.text(len(ms) - 0.5, nomP[nom.party == "D"].median(), "median D senator", fontsize=7, color="#2c7bb6", va="bottom", ha="right")
            a.text(len(ms) - 0.5, nomP[nom.party == "R"].median(), "median R senator", fontsize=7, color="#d7191c", va="bottom", ha="right")

    def ci(d): return d.mean(), 1.96 * d.std() / np.sqrt(len(d))

    def bars(a, ms, series):
        """series: list of (label, colour, {model: (mean, halfwidth)})"""
        xs = np.arange(len(ms)); w = 0.8 / len(series)
        for k, (lab, colr, vals) in enumerate(series):
            a.bar(xs - 0.4 + w * (k + 0.5), [vals.get(m, (np.nan, 0))[0] for m in ms], w, yerr=[vals.get(m, (np.nan, 0))[1] for m in ms], color=colr, capsize=3, label=lab)
        a.set_xticks(xs); a.set_xticklabels([short.get(m, m) for m in ms], fontsize=7.5); a.axhline(0, color="#bbb", lw=0.8)
        a.set_title("Estimated shift, 2019-21 to 2024-26", fontsize=10, loc="left"); a.legend(fontsize=7.5, frameon=False, loc="upper right"); a.spines[["top", "right"]].set_visible(False)

    rub = {m: ci(R[m].pivot(index="show_id", columns="period", values="mean").dropna().eval("P2 - P1")) for m in R}
    pw_ = {m: ci(shift(PW[m])) for m in PW}; own_ = {m: ci(shift(PWO[m])) for m in PWO}
    fig, ax = plt.subplots(1, 3, figsize=(3.0 + 2.1 * len(ms), 4.5), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    strip(ax[0], R, "mean", "Rubric: show means, 2024-26", "mean 7-point score (-3 liberal to +3 conservative)", ms)
    strip(ax[1], PW, "nominate_scale", "Anchored pairwise: show positions, 2024-26", "DW-NOMINATE units", ms)
    bars(ax[2], ms, [("rubric (scale points)", "#8a8a8a", rub), ("anchored (NOMINATE units)", "#1f4e79", pw_)])
    fig.tight_layout(); fig.savefig(ROOT / "figures/drift_experiment.png", dpi=170); plt.close(fig)
    mo = [m for m in models if m in PWO and m in R]
    if mo:
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.3), gridspec_kw={"width_ratios": [1, 1]})
        strip(ax[0], PWO, "nominate_scale", "Anchored pairwise, judge's own extraction, 2024-26", "DW-NOMINATE units", mo)
        bars(ax[1], mo, [("rubric (scale points)", "#8a8a8a", rub), ("anchored, fixed extraction", "#1f4e79", pw_), ("anchored, own extraction", "#c8601a", own_)])
        fig.tight_layout(); fig.savefig(ROOT / "figures/drift_experiment_own.png", dpi=170); plt.close(fig)
    print("\n".join(md))
    pd.concat([v.assign(model=k, extraction="fixed") for k, v in PW.items()] + [v.assign(model=k, extraction="own") for k, v in PWO.items()]).to_csv(DOUT / "positions_by_judge.csv", index=False) if PW else None
    pd.concat([v.assign(model=k) for k, v in R.items()]).to_csv(DOUT / "rubric_by_judge.csv", index=False) if R else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rubric", "compare", "extract"):
        s = sub.add_parser(name); s.add_argument("--model", required=True); s.add_argument("--workers", type=int, default=12); s.add_argument("--batch", type=int, default=16)
        s.add_argument("--chunk", type=int, default=400); s.add_argument("--limit", type=int, default=0); s.add_argument("--interval", type=float, default=0.04)
        s.add_argument("--shardwise", action="store_true")
        if name == "compare": s.add_argument("--own-extraction", action="store_true")
    s = sub.add_parser("fit"); s.add_argument("--boot", type=int, default=100); s.add_argument("--models", default="")
    args = ap.parse_args()
    {"rubric": cmd_rubric, "compare": cmd_compare, "extract": cmd_extract, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
