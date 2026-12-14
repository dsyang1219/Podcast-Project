#!/usr/bin/env python3
"""Can the agenda coder be made more reliable? Three changes tested on the hand-coded gold chunks:
  (a) the production prompt on the single 750-character chunk (what the corpus run used);
  (b) a revised prompt that no longer tells the model to prefer a policy code when a domain is merely mentioned,
      and draws the line between general politics (P) and the policy domains explicitly;
  (c) the revised prompt with the chunk's neighbours attached as context (about 2,000 characters, target marked).
Each with gpt-5.4-mini; agreement with the human codes (exact, kappa, policy/non-policy kappa) and with the
gpt-5.4 / gpt-5.5 codes of the same chunks (data/output/agenda/gold_model_check.csv).

    .venv/bin/python step4_ideology/agenda_unit_test.py
"""
import gzip, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step4_ideology"))
import agenda, pairwise_scale as ps, score_ideology  # noqa: E402
from pairwise_scale import ask, client, jschema, cost  # noqa: E402

PROMPT_V2 = """Assign this podcast transcript segment to the ONE topic that takes most of it, from the list below.
Rules:
- Code what the segment is about, not what the show is usually about.
- Use a policy code (1-23) when a specific issue, policy, law, event or decision in that domain is the main subject of the segment, even if a politician is the vehicle for it.
- Use P (general politics) when the segment is mainly about a politician's or party's character, conduct, rhetoric, strategy, standing or legacy, about polarization, democratic norms, political philosophy or political history, and no specific policy issue is its main subject. A passing mention of an issue does not make the segment about that issue.
- Use 20a only for elections, campaigns, polls, candidates and party strategy for office; 20b for scandals, investigations and prosecutions of officials; 20c for the workings of government institutions.
- Use M when the segment is mainly about news outlets, journalists, pundits or platforms and how they cover things.
- Use A for show intros, outros, credits, sponsor reads and promotions; B for personal chat, stories and humour with no political subject; E for entertainment, sport, religion or books as subject matter; X only if there is no identifiable subject.
{context}
Topics:
{topics}"""


def main():
    g = pd.read_csv(agenda.OUT / "gold_model_check.csv", dtype=str)
    g = g[g.gold_primary.notna() & (g.gold_primary != "")].copy()
    eps = set(g.chunk_id.str.rsplit("_", n=1).str[0])
    # neighbours from the full chunk file: same episode prefix, index +/- 1
    want = set()
    for cid in g.chunk_id:
        e, n = cid.rsplit("_", 1); n = int(n)
        want.update({f"{e}_{n - 1}", f"{e}_{n + 1}"})
    nb = {}
    with gzip.open(ROOT / "data/output/scoring_chunks.csv.gz", "rt") as f:
        import csv
        csv.field_size_limit(10_000_000)
        rd = csv.DictReader(f)
        for r in rd:
            if r["chunk_id"] in want: nb[r["chunk_id"]] = r["text"]
    print(f"neighbours found: {len(nb)} of {len(want)}")
    topics = "\n".join(f"{k}: {v.split(' (discovery')[0]}" for k, v in agenda.CODEBOOK.items())
    schema = jschema("topic", {"primary": {"type": "string", "enum": list(agenda.CODEBOOK)}, "secondary": {"type": "string", "enum": list(agenda.CODEBOOK) + [""]}})
    oc = client(); score_ideology.MIN_INTERVAL = 0.1; ps.MODEL = "gpt-5.4-mini-2026-03-17"

    def run(col, build):
        def one(r):
            res = ask(oc, agenda.SYSTEM_CODE, build(r), schema, 24); return r.chunk_id, (res or {}).get("primary")
        with ThreadPoolExecutor(8) as ex: res = dict(ex.map(one, g.itertuples()))
        g[col] = g.chunk_id.map(res)
    run("v2_single", lambda r: PROMPT_V2.format(context=f"\nSegment:\n{str(r.text)[:1200]}\n", topics=topics))
    def with_ctx(r):
        e, n = r.chunk_id.rsplit("_", 1); n = int(n)
        before = nb.get(f"{e}_{n - 1}", ""); after = nb.get(f"{e}_{n + 1}", "")
        return PROMPT_V2.format(context=f"\nThe segment to code is between the markers. The text before and after it is context only.\n\n[before] {before[-700:]}\n\n<<< SEGMENT >>>\n{str(r.text)[:1200]}\n<<< END >>>\n\n[after] {after[:700]}\n", topics=topics)
    run("v2_context", with_ctx)
    run("v1_single_rerun", lambda r: agenda.PROMPT_CODE.format(text=str(r.text)[:1200], topics=topics))
    g.to_csv(agenda.OUT / "gold_unit_test.csv", index=False)
    pol = lambda s: s.map(lambda c: "policy" if c in agenda.pi.CAP else "non")
    print(f"\n{'condition':<18} {'exact':>6} {'kappa':>6} {'pol/non':>8} {'vs 5.4':>7} {'vs 5.5':>7} {'P share':>8} {'20a':>5}")
    for col, lab in [("mini", "v1 production"), ("v1_single_rerun", "v1 rerun"), ("v2_single", "v2 prompt"), ("v2_context", "v2 + context"), ("gpt-5.4", "gpt-5.4 v1"), ("gpt-5.5", "gpt-5.5 v1")]:
        ok = g[col].notna(); gg = g[ok]
        print(f"{lab:<18} {(gg[col] == gg.gold_primary).mean():>6.2f} {cohen_kappa_score(gg.gold_primary, gg[col]):>6.2f} {cohen_kappa_score(pol(gg.gold_primary), pol(gg[col])):>8.2f} "
              f"{cohen_kappa_score(gg['gpt-5.4'], gg[col]):>7.2f} {cohen_kappa_score(gg['gpt-5.5'], gg[col]):>7.2f} {(gg[col] == 'P').mean():>8.2f} {(gg[col] == '20a').mean():>5.2f}")
    print(f"gold P share {(g.gold_primary == 'P').mean():.2f}, 20a {(g.gold_primary == '20a').mean():.2f}; cost ${cost():.2f}")


if __name__ == "__main__":
    main()
