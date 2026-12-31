"""Code every Apple Podcasts review with the belief/behaviour codebook (step7_audience/7_reviews/prompts/belief.md)
using the local Qwen3-32B judge of the rebuild (no paid API). Reviews of >= 15 words, at most 120 per show (seeded sample). Resumable; one JSON answer per review.

    .venv/bin/python step7_audience/10_rebuild/code_reviews_local.py [--model local:Qwen/Qwen3-32B] [--shardwise] [--batch 32] [--chunk 640]
Writes data/output/rebuild/reviews_belief_labels.jsonl
"""
import argparse, json, re, sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "step4_ideology"))
REB = ROOT / "data/output/rebuild"; PROMPT = ROOT / "step7_audience/7_reviews/prompts/belief.md"
CATS = ["changed_mind", "learned", "only_truth", "took_action", "spoken_to", "agree", "disagree", "none"]
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="local:Qwen/Qwen3-32B"); ap.add_argument("--shardwise", action="store_true"); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--chunk", type=int, default=640); a = ap.parse_args()
txt = PROMPT.read_text(); SYSTEM = txt.split("## System")[1].split("## Task")[0].strip(); TASK = txt.split("## Task")[1].strip()

def parse(t):
    t = t.strip()
    if t.startswith("```"): t = t.strip("`").removeprefix("json").strip()
    m = re.search(r"\{.*?\}", t, flags=re.S)
    if not m: return None
    try: cats = json.loads(m.group(0)).get("categories", [])
    except Exception: return None
    cats = [c for c in cats if isinstance(c, str) and c in CATS]
    return cats if cats else None

R = pd.read_csv(ROOT / "data/output/apple_reviews.csv", dtype={"show_id": str, "review_id": str}).drop_duplicates(["show_id", "review_id"])
R["title"] = R.title.fillna("").astype(str); R["text"] = R.text.fillna("").astype(str)
R = R[R.text.str.split().str.len() >= 15]                      # the reading-grade specification's reviews
R = R.groupby("show_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 120), random_state=0))   # at most 120 per show
out = REB / "reviews_belief_labels.jsonl"; done = set()
if out.exists(): done = {json.loads(l)["review_id"] for l in open(out)}
items = [(r.review_id, SYSTEM, f"{TASK}\n\nREVIEW (rating {r.rating}/5)\nTitle: {r.title[:200]}\nText: {r.text[:1500]}", None) for r in R.itertuples() if r.review_id not in done]
print(f"{len(items):,} reviews to code ({len(done):,} done) with {a.model}", flush=True)
if items:
    from drift_experiment import backend
    be = backend(a.model, batch=a.batch, shardwise=a.shardwise); t0 = time.time(); fails = 0
    with open(out, "a") as fh:
        for s in range(0, len(items), a.chunk):
            res = be.ask_text_many(items[s: s + a.chunk], max_new_tokens=40)
            for k, t in res.items():
                cats = parse(t); fails += cats is None
                fh.write(json.dumps(dict(review_id=k, categories=cats, raw=t[:200])) + "\n")
            fh.flush(); print(f"  {min(s + a.chunk, len(items)):,}/{len(items):,}  {time.time() - t0:.0f}s  parse failures {fails}", flush=True)
print("done")
