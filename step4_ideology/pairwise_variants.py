#!/usr/bin/env python3
"""Robustness of the pairwise scale to the judge model and the prompt wording.

Re-judges the pilot's P2 show-show matchups (same passage pairs, same extracted
positions, same A/B orderings as data/output/pairwise/comparisons.jsonl) under
several variants, fits Bradley-Terry per variant and compares the positions
with the pilot's. Only the judge changes; the sample of pairs is held fixed.

Variants (see VARIANTS): a smaller OpenAI model, a larger one, a model from
another vendor (Anthropic), a prompt that asks who is further LEFT (answers are
recoded), a terse prompt without the "based only on these stated positions"
framing, and a prompt that judges the raw passages with no extraction step.

    .venv/bin/python step4_ideology/pairwise_variants.py compare --variant nano --workers 12
    .venv/bin/python step4_ideology/pairwise_variants.py fit

Outputs data/output/pairwise/variants/comparisons_<variant>.jsonl (resumable),
positions_variants.csv and results/pairwise_variants.md.
"""
from __future__ import annotations

import argparse
import json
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
import pairwise_scale as ps  # noqa: E402
from pairwise_scale import (OUT, PERIODS, SEED, SYSTEM_CMP, PROMPT_CMP, PROMPT_CMP_PILOT, JUDGE_PERIOD,  # noqa: E402
                            jschema, fit_period, load_env, pace)

VOUT = OUT / "variants"
PERIOD = "P2"
LABEL = "2024-2026"
MINI = "gpt-5.4-mini-2026-03-17"

VARIANTS = {
    "base":  dict(model=MINI, prompt="base", note="the pilot itself (verdicts copied from comparisons.jsonl, no new calls)"),
    "nano":  dict(model="gpt-5.4-nano-2026-03-17", prompt="base", note="smaller OpenAI model, pilot prompt"),
    "gpt54": dict(model="gpt-5.4-2026-03-05", prompt="base", note="larger OpenAI model, pilot prompt"),
    "haiku": dict(model="claude-haiku-5-5", prompt="base", vendor="anthropic", note="another vendor (Anthropic), pilot prompt"),
    "left":  dict(model=MINI, prompt="left", note="pilot model; asks who is further LEFT, answers recoded"),
    "terse": dict(model=MINI, prompt="terse", note="pilot model; short prompt, no 'based only on these stated positions' framing, no period anchoring"),
    "raw":   dict(model=MINI, prompt="raw", note="pilot model; judges the raw passages, no extraction step"),
}
# $/M tokens in, out — mini is the project's known price; the others are approximate list prices for the cost line only
PRICE = {MINI: (0.25, 2.00), "gpt-5.4-nano-2026-03-17": (0.05, 0.40), "gpt-5.4-2026-03-05": (2.50, 15.00), "claude-haiku-5-5": (1.00, 5.00)}

PROMPT_LEFT = PROMPT_CMP.replace('further to the RIGHT (more conservative)', 'further to the LEFT (more liberal)')
PROMPT_TERSE = """Here are the policy positions two speakers expressed on US political podcasts.

Speaker A:
{a}

Speaker B:
{b}

Which speaker is more conservative? Answer "A", "B", or "Tie"."""
PROMPT_RAW = """Two passages from US political podcasts, both recorded in {period}.

Passage A:
{a}

Passage B:
{b}

Consider only the policy positions each speaker personally takes or endorses (not positions they describe, quote or attack). Judged against the US politics of {period}, whose policy positions are further to the RIGHT (more conservative)? Answer "A", "B", or "Tie" if they are about equally placed or there is too little to compare."""

_lock = threading.Lock()
_usage = {"in": 0, "out": 0}
_errors = {"n": 0}


def build_prompt(variant: str, a: str, b: str) -> str:
    kind = VARIANTS[variant]["prompt"]
    if kind == "base":
        return PROMPT_CMP.format(head=PROMPT_CMP_PILOT.format(period=LABEL), judge=JUDGE_PERIOD.format(period=LABEL), a=a, b=b)
    if kind == "left":
        return PROMPT_LEFT.format(head=PROMPT_CMP_PILOT.format(period=LABEL), judge=JUDGE_PERIOD.format(period=LABEL), a=a, b=b)
    if kind == "terse":
        return PROMPT_TERSE.format(a=a, b=b)
    if kind == "raw":
        return PROMPT_RAW.format(period=LABEL, a=a, b=b)
    raise ValueError(kind)


def ask_openai(cl, model, prompt, schema, tries=5):
    backoff = 4.0
    for k in range(tries):
        pace()
        try:
            r = cl.chat.completions.create(model=model, messages=[{"role": "system", "content": SYSTEM_CMP}, {"role": "user", "content": prompt}],
                                           response_format=schema, max_completion_tokens=48)
            u = getattr(r, "usage", None)
            if u is not None:
                with _lock:
                    _usage["in"] += u.prompt_tokens or 0; _usage["out"] += u.completion_tokens or 0
            return json.loads(r.choices[0].message.content)["answer"]
        except Exception as e:
            with _lock: _errors["n"] += 1
            if k == tries - 1:
                print(f"    give up: {type(e).__name__} {str(e)[:100]}", flush=True); return None
            time.sleep(backoff if "429" in str(e) else 3); backoff = min(backoff * 2, 240)


def ask_anthropic(cl, model, prompt, tries=6):
    backoff = 4.0
    for k in range(tries):
        try:
            r = cl.messages.create(model=model, max_tokens=5, system=SYSTEM_CMP.replace("Return only valid JSON.", "Reply with exactly one word: A, B, or Tie."),
                                   messages=[{"role": "user", "content": prompt + '\n\nReply with exactly one word: A, B, or Tie.'}])
            with _lock:
                _usage["in"] += r.usage.input_tokens; _usage["out"] += r.usage.output_tokens
            txt = "".join(getattr(b, "text", "") for b in r.content).strip().strip('".').lower()
            if txt.startswith("tie"): return "Tie"
            if txt[:1] == "a": return "A"
            if txt[:1] == "b": return "B"
            return None
        except Exception as e:
            with _lock: _errors["n"] += 1
            if k == tries - 1:
                print(f"    give up: {type(e).__name__} {str(e)[:100]}", flush=True); return None
            time.sleep(backoff); backoff = min(backoff * 2, 120)


def cost(model):
    pin, pout = PRICE.get(model, (0, 0))
    return (_usage["in"] * pin + _usage["out"] * pout) / 1e6


def load_plan() -> list[dict]:
    """the pilot's P2 show-show comparisons with positions and raw text attached."""
    base = [json.loads(l) for l in open(OUT / "comparisons.jsonl")]
    base = [d for d in base if d["period"] == PERIOD]
    br = {}
    for l in open(OUT / "breakdowns.jsonl"):
        d = json.loads(l); br[d["chunk_id"]] = d["positions"]
    text = pd.read_csv(OUT / "passages.csv", dtype=str).set_index("chunk_id").text.to_dict()
    for d in base:
        d["pa"], d["pb"] = br[d["chunk_a"]], br[d["chunk_b"]]
        d["ta"], d["tb"] = text[d["chunk_a"]], text[d["chunk_b"]]
    return base


def cmd_compare(args):
    v = args.variant; spec = VARIANTS[v]
    VOUT.mkdir(parents=True, exist_ok=True)
    out = VOUT / f"comparisons_{v}.jsonl"
    plan = load_plan()
    if v == "base":
        with open(out, "w") as f:
            for d in plan:
                f.write(json.dumps({k: val for k, val in d.items() if k not in ("pa", "pb", "ta", "tb")}) + "\n")
        print(f"base: copied {len(plan):,} pilot verdicts"); return
    done = {json.loads(l)["pair_id"] for l in open(out)} if out.exists() else set()
    plan = [d for d in plan if d["pair_id"] not in done]
    print(f"{v}: {len(plan):,} comparisons to run ({len(done):,} done); model {spec['model']}", flush=True)
    score_ideology.MIN_INTERVAL = 60.0 / (args.tpm / args.tokens_per_call) * 1.1
    load_env()
    if spec.get("vendor") == "anthropic":
        import anthropic; cl = anthropic.Anthropic(); call = lambda p: ask_anthropic(cl, spec["model"], p)
    else:
        from openai import OpenAI; cl = OpenAI(); schema = jschema("answer", {"answer": {"type": "string", "enum": ["A", "B", "Tie"]}})
        call = lambda p: ask_openai(cl, spec["model"], p, schema)
    raw = spec["prompt"] == "raw"
    def one(d):
        a, b = (d["ta"], d["tb"]) if raw else (d["pa"], d["pb"])
        ans = call(build_prompt(v, a, b))
        return d, ans
    f = open(out, "a"); n = 0; t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fu in as_completed([ex.submit(one, d) for d in plan]):
            d, ans = fu.result()
            if ans is not None:
                rec = {k: val for k, val in d.items() if k not in ("pa", "pb", "ta", "tb", "answer")}
                rec["raw_answer"] = ans
                rec["answer"] = {"A": "B", "B": "A"}.get(ans, ans) if spec["prompt"] == "left" else ans   # recode LEFT verdicts to "further right"
                rec["variant"] = v
                with _lock:
                    f.write(json.dumps(rec) + "\n"); f.flush()
            n += 1
            if n % 1000 == 0:
                print(f"  {n:,}/{len(plan):,}  ~${cost(spec['model']):.2f}  {n / (time.monotonic() - t0) * 60:.0f}/min  errors/retries {_errors['n']}", flush=True)
    print(f"{v} done: {n:,} judged, tokens in {_usage['in']:,} out {_usage['out']:,}, approx ${cost(spec['model']):.2f}", flush=True)


def matchup_verdicts(c: pd.DataFrame) -> pd.Series:
    """per matchup (both orderings): +1 first-listed show judged further right in both orders, -1 the opposite, 0 inconsistent/tie."""
    c = c.copy(); c["key"] = c.pair_id.str.rsplit(":", n=1).str[0]
    # express each verdict as the show named first in the pair key being further right
    first = c.key.str.split(":").str[1]
    c["v"] = np.where(c.answer == "Tie", 0, np.where((c.answer == "A") == (c.show_a == first), 1, -1))
    g = c.groupby("key").v.agg(["sum", "count"])
    return pd.Series(np.where(g["count"] == 2, np.sign(g["sum"]) * (g["sum"].abs() == 2), np.nan), index=g.index).dropna()


def cmd_fit(args):
    from scipy.stats import spearmanr, pearsonr
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    dime = pd.read_csv(ROOT / "data/output/shows_205_host_dime_scores.csv", dtype={"show_id": str}).set_index("show_id")
    comps = {}
    for v in VARIANTS:
        p = VOUT / f"comparisons_{v}.jsonl"
        if p.exists():
            comps[v] = pd.DataFrame([json.loads(l) for l in open(p)])
    base = comps["base"]; bkeys = set(base.pair_id)
    fits = {}
    rows = []
    for v, c in comps.items():
        c = c[c.pair_id.isin(bkeys)]
        fit = fit_period(c, PERIOD, n_boot=args.boot); fit["variant"] = v; fits[v] = fit.set_index("show_id")
        c2 = c.copy(); c2["key"] = c2.pair_id.str.rsplit(":", n=1).str[0]
        both = c2.groupby("key").answer.agg(list); both = both[both.str.len() == 2]
        consist = np.mean([(a[0] != a[1]) and "Tie" not in a for a in both]) if len(both) else np.nan   # A then B (or B then A) = same show picked both times
        same = np.mean([a[0] == a[1] and "Tie" not in a for a in both]) if len(both) else np.nan     # same letter = position bias
        mv = matchup_verdicts(c); mb = matchup_verdicts(base)
        j = pd.concat([mv.rename("v"), mb.rename("b")], axis=1).dropna(); j = j[(j.v != 0) & (j.b != 0)]
        agree = (j.v == j.b).mean() if len(j) else np.nan
        f = fits[v].join(fits["base"][["theta", "z"]], rsuffix="_base")
        f["side"] = f.index.map(so.side); f["lean"] = f.index.map(so.lean); f["cf"] = pd.to_numeric(f.index.map(dime.avg_host_cfscore), errors="coerce")
        d = f.dropna(subset=["side"]); dd = f.dropna(subset=["cf"]); dl = f.dropna(subset=["lean"])
        rows.append({"variant": v, "model": VARIANTS[v]["model"], "prompt": VARIANTS[v]["prompt"], "n_comparisons": len(c), "ties": (c.answer == "Tie").mean(),
                     "order_consistent": consist, "same_letter": same, "agree_with_pilot_matchups": agree, "n_decided_matchups_both": len(j),
                     "spearman_theta_vs_pilot": spearmanr(f.theta, f.theta_base).statistic, "pearson_theta_vs_pilot": pearsonr(f.theta, f.theta_base).statistic,
                     "mean_abs_dz_vs_pilot": (f.z - f.z_base).abs().mean(), "median_se": fit.se.median(), "reliability": 1 - fit.se.median() ** 2 / fit.theta.var(),
                     "spearman_vs_side": spearmanr(d.z, d.side).statistic, "spearman_vs_dime": spearmanr(dd.z, dd.cf).statistic,
                     "wrong_side": int(((dl.lean == "L") & (dl.z > 0)).sum() + ((dl.lean == "R") & (dl.z < 0)).sum()), "n_shows": len(f)})
    t = pd.DataFrame(rows).set_index("variant")
    allf = pd.concat([f.reset_index() for f in fits.values()]); allf.to_csv(VOUT / "positions_variants.csv", index=False)
    # agreement matrix between variants at the matchup level (decided matchups only)
    mvs = {v: matchup_verdicts(c[c.pair_id.isin(bkeys)]) for v, c in comps.items()}
    names = list(mvs)
    M = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            j = pd.concat([mvs[a].rename("a"), mvs[b].rename("b")], axis=1).dropna(); j = j[(j.a != 0) & (j.b != 0)]
            M.loc[a, b] = (j.a == j.b).mean() if len(j) else np.nan
    T = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            T.loc[a, b] = spearmanr(fits[a].theta, fits[b].theta.reindex(fits[a].index)).statistic

    def fmt(x, nd=2):
        return "" if pd.isna(x) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))
    lines = ["# Pairwise scale: robustness to judge model and prompt wording", "",
             f"Same matchups as the pilot ({PERIOD}, {len(base):,} comparisons = {len(base) // 2:,} show-show matchups × both orderings, {fits['base'].shape[0]} shows), "
             "same extracted positions (except `raw`, which judges the passages themselves). Only the judge changes. Bradley-Terry fit per variant; ties count half. "
             "Agreement with the pilot is computed on matchups that both judges decided consistently across the two orderings.", "",
             "| variant | judge | prompt | order-consistent | ties | agree w/ pilot (matchups) | Spearman θ vs pilot | mean abs Δz | reliability | vs side | vs DIME | wrong side |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, r in t.iterrows():
        lines.append(f"| {v} | {r.model} | {r.prompt} | {fmt(r.order_consistent)} | {fmt(r.ties)} | {fmt(r.agree_with_pilot_matchups)} (n {r.n_decided_matchups_both}) | {fmt(r.spearman_theta_vs_pilot)} | {fmt(r.mean_abs_dz_vs_pilot)} | {fmt(r.reliability)} | {fmt(r.spearman_vs_side)} | {fmt(r.spearman_vs_dime)} | {r.wrong_side}/{r.n_shows} |")
    lines += ["", "Variants: " + "; ".join(f"`{v}` = {s['note']}" for v, s in VARIANTS.items() if v in comps) + ".", "",
              "**Matchup-level agreement between judges** (share of matchups decided the same way, among matchups both decided consistently):", "",
              "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for a in names:
        lines.append(f"| {a} | " + " | ".join(fmt(M.loc[a, b]) for b in names) + " |")
    lines += ["", "**Spearman correlation of show positions (θ) between judges:**", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for a in names:
        lines.append(f"| {a} | " + " | ".join(fmt(T.loc[a, b]) for b in names) + " |")
    # shows that move most under any variant
    Z = pd.DataFrame({v: f.z for v, f in fits.items()})
    Z["spread"] = Z.drop(columns=["base"]).sub(Z["base"], axis=0).abs().max(axis=1)
    top = Z.nlargest(8, "spread")
    lines += ["", f"Shows whose z moves most under any variant (max |Δz| vs pilot): " + ", ".join(f"{so.show.get(s, s)} ({v:.2f})" for s, v in top.spread.items()) + ".", ""]
    (ROOT / "results/pairwise_variants.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare"); c.add_argument("--variant", required=True, choices=list(VARIANTS)); c.add_argument("--workers", type=int, default=12)
    c.add_argument("--tpm", type=float, default=1_000_000); c.add_argument("--tokens-per-call", type=float, default=320)
    f = sub.add_parser("fit"); f.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()
    {"compare": cmd_compare, "fit": cmd_fit}[args.cmd](args)
