#!/usr/bin/env python3
"""Within-issue pairwise design (after Lauderdale & Herzog's debate-level scaling): compare passages only when
they concern the same policy domain, then estimate a show's common position across domains.

Step 1 `code`: assign every passage's extracted positions (show passages and Senate ruler passages) to a
Comparative Agendas Project major topic (21 categories; Government Operations split into elections,
scandals/investigations and other, following CAP subtopics 2012 and 2010). One call per usable passage.
Step 2 `compare`: the fixed-ruler design of pairwise_scale.py (show vs show, show vs 2019-21 Senate ruler,
ruler vs ruler; both orderings; same prompts) but every matchup pairs two passages with the same primary
domain. Step 3 `fit`: pooled Bradley-Terry on the within-domain verdicts (shows + ruler, per period) and a
domain-offset model theta_{s,k} = theta_s + delta_{s,k} with delta shrunk; validity as in the main reports;
order consistency and tie rate compared with the cross-domain ruler run.

    .venv/bin/python step4_ideology/pairwise_issue.py code --workers 12 --tpm 1000000 --tokens-per-call 400
    .venv/bin/python step4_ideology/pairwise_issue.py compare --workers 12 --tpm 1000000 --tokens-per-call 320
    .venv/bin/python step4_ideology/pairwise_issue.py fit --boot 200
Outputs under data/output/pairwise/issue/; report results/pairwise_issue.md; positions results/pairwise/positions_issue.csv.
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
import pairwise_scale as ps  # noqa: E402
from pairwise_scale import (OUT, PERIODS, SEED, RULER_PERIOD, MATCHUPS, ANCHOR_MATCHUPS, ANCHOR_SELF, SYSTEM_CMP, PROMPT_CMP, PROMPT_CMP_ANCHORED,  # noqa: E402
                            PROMPT_CMP_RULER, JUDGE_PERIOD, JUDGE_RULER, ask, client, jschema, cost, bradley_terry, fit_period, _lock)

IOUT = OUT / "issue"
LABELS = {"P1": "2019-2021", "P2": "2024-2026"}   # period text in the show-show prompt; other period keys (years) are used as-is
BALANCED = False                                   # True: the subject passage of each new matchup is the show's least-used passage so far (full-corpus driver)
REUSE_RR = False                                   # True: do not generate ruler-ruler matchups (they are copied in from an earlier run)
CAP = {
    "1": "Macroeconomics (taxes, budget, inflation, interest rates, unemployment)",
    "2": "Civil rights, minority issues, civil liberties (discrimination, voting rights, abortion, LGBTQ rights, free speech, religious liberty, gun rights as a right)",
    "3": "Health (health care, insurance, drugs, public health, COVID policy)",
    "4": "Agriculture",
    "5": "Labor and employment (unions, wages, workplace)",
    "6": "Education",
    "7": "Environment and climate",
    "8": "Energy",
    "9": "Immigration and refugees",
    "10": "Transportation",
    "12": "Law, crime and family issues (policing, courts, criminal justice, gun control as crime policy, drugs enforcement)",
    "13": "Social welfare (poverty, social security, assistance programs)",
    "14": "Community development and housing",
    "15": "Banking, finance and domestic commerce (business regulation, consumer protection, antitrust, bankruptcy)",
    "16": "Defense and the military (armed forces, veterans, military procurement, use of force)",
    "17": "Technology, science, space and communications (internet, media regulation, AI, tech platforms)",
    "18": "Foreign trade (tariffs, trade agreements)",
    "19": "International affairs and foreign aid (diplomacy, wars abroad, Israel, Ukraine, China relations, alliances, foreign aid)",
    "20a": "Elections, campaigns, parties and candidates (CAP 2012: election rules, campaign finance, party strategy, candidate quality, election results)",
    "20b": "Government scandals, impeachment, investigations and prosecutions of officials (CAP 2010)",
    "20c": "Other government operations (bureaucracy, appointments, executive power, federal workforce, shutdowns, congressional procedure, Supreme Court as institution)",
    "21": "Public lands and water",
    "23": "Culture, arts, entertainment, religion as culture",
}
SYSTEM_CODE = "You are a research assistant coding policy positions into Comparative Agendas Project major topics. Return only valid JSON."
PROMPT_CODE = """These are the policy positions a speaker took in one passage (one per line, "issue: stance"):

{positions}

Assign the passage to the ONE Comparative Agendas Project major topic that best fits the positions as a whole (primary), and optionally a second topic if a substantial part of the positions belongs elsewhere (secondary, or "" if none). Topics:

{topics}

Answer with the topic codes only."""


def load_usable() -> pd.DataFrame:
    ps.ANCHORED = True
    p = ps.load_passages()
    br = {}
    for l in open(OUT / "breakdowns.jsonl"):
        d = json.loads(l); br[d["chunk_id"]] = d["positions"]
    p["positions"] = p.chunk_id.map(br)
    return p[p.positions.notna() & (p.positions.str.strip().str.lower() != "none") & (p.positions.str.len() > 8)].copy()


def cmd_code(args):
    IOUT.mkdir(parents=True, exist_ok=True)
    u = load_usable(); u = u.drop_duplicates("chunk_id")
    out = IOUT / "domains.jsonl"
    done = {json.loads(l)["chunk_id"] for l in open(out)} if out.exists() else set()
    todo = u[~u.chunk_id.isin(done)]
    print(f"passages to code: {len(todo):,} ({len(done):,} done)", flush=True)
    score_ideology.MIN_INTERVAL = 60.0 / (args.tpm / args.tokens_per_call) * 1.1
    cl = client(); topics = "\n".join(f"{k}: {v}" for k, v in CAP.items())
    codes = list(CAP)
    schema = jschema("domain", {"primary": {"type": "string", "enum": codes}, "secondary": {"type": "string", "enum": codes + [""]}})
    def one(r):
        res = ask(cl, SYSTEM_CODE, PROMPT_CODE.format(positions=r.positions, topics=topics), schema, 24)
        return r.chunk_id, res
    f = open(out, "a"); n = 0; t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fu in as_completed([ex.submit(one, r) for r in todo.itertuples()]):
            cid, res = fu.result()
            if res:
                with _lock:
                    f.write(json.dumps({"chunk_id": cid, "primary": res["primary"], "secondary": res.get("secondary", "")}) + "\n"); f.flush()
            n += 1
            if n % 1000 == 0: print(f"  {n:,}/{len(todo):,}  ${cost():.2f}  {n / (time.monotonic() - t0) * 60:.0f}/min", flush=True)
    print(f"code done: ${cost():.2f}", flush=True)


def load_coded() -> pd.DataFrame:
    u = load_usable()
    dom = pd.DataFrame([json.loads(l) for l in open(IOUT / "domains.jsonl")]).drop_duplicates("chunk_id").set_index("chunk_id")
    u["domain"] = u.chunk_id.map(dom.primary); u["domain2"] = u.chunk_id.map(dom.secondary)
    return u.dropna(subset=["domain"])


def cmd_compare(args):
    u = load_coded()
    print(f"coded usable passages: {len(u):,}; domains: {u.domain.value_counts().head(8).to_dict()}", flush=True)
    out = IOUT / "comparisons.jsonl"
    done, done_k, uses = set(), set(), {}
    if out.exists():
        for l in open(out):
            d = json.loads(l); done.add(d["pair_id"])
            parts = d["pair_id"].split(":"); done_k.add((parts[0], parts[1], d["pair_id"].rsplit(":", 2)[1]))   # opponent ids may contain ':' (SEN:...)
            uses[d["chunk_a"]] = uses.get(d["chunk_a"], 0) + 1; uses[d["chunk_b"]] = uses.get(d["chunk_b"], 0) + 1
    rng = random.Random(SEED + 11); plan = []
    def add(period, s, o, a, b, k):
        for order in (0, 1):
            pid = f"{period}:{s}:{o}:{k}:{order}"
            if pid in done: continue
            first, second = (a, b) if order == 0 else (b, a)
            plan.append({"pair_id": pid, "period": period, "show_a": first["show_id"], "show_b": second["show_id"], "chunk_a": first["chunk_id"], "chunk_b": second["chunk_id"],
                         "order": order, "domain": a["domain"], "pa": first["positions"], "pb": second["positions"]})
        uses[a["chunk_id"]] = uses.get(a["chunk_id"], 0) + 2; uses[b["chunk_id"]] = uses.get(b["chunk_id"], 0) + 2
    def pick(mine):
        if not BALANCED: return rng.choice(mine)
        lo = min(uses.get(r["chunk_id"], 0) for r in mine)
        return rng.choice([r for r in mine if uses.get(r["chunk_id"], 0) == lo])
    ruler = u[(u.period == RULER_PERIOD) & u.show_id.str.startswith("SEN:")]
    byr = {s: g.to_dict("records") for s, g in ruler.groupby("show_id")}
    byr_dom = {k: g.to_dict("records") for k, g in ruler.groupby("domain")}
    for period in PERIODS:
        up = u[(u.period == period) & ~u.show_id.str.startswith("SEN:")]
        by = {s: g.to_dict("records") for s, g in up.groupby("show_id")}
        by_dom = {k: g.to_dict("records") for k, g in up.groupby("domain")}
        shows = sorted(by)
        for s in shows:
            mine = by[s]
            k = 0; tries = 0
            while k < MATCHUPS and tries < 200:          # show vs show, same domain
                if BALANCED and (period, s, str(k)) in done_k: k += 1; continue     # matchup k already judged in an earlier run (whatever its opponent)
                tries += 1; a = pick(mine)
                pool = [r for r in by_dom.get(a["domain"], []) if r["show_id"] != s]
                if not pool: continue
                b = rng.choice(pool); add(period, s, b["show_id"], a, b, k); k += 1
            k = 0; tries = 0
            while k < ANCHOR_MATCHUPS and tries < 200:   # show vs ruler, same domain
                if BALANCED and (f"R{period}", s, f"r{k}") in done_k: k += 1; continue
                tries += 1; a = pick(mine)
                pool = byr_dom.get(a["domain"], [])
                if not pool: continue
                b = rng.choice(pool); add(f"R{period}", s, b["show_id"], a, b, f"r{k}"); k += 1
        print(f"  {period}: {len(shows)} shows", flush=True)
    for s, mine in ([] if REUSE_RR else byr.items()):     # ruler vs ruler, same domain, once (or reused from an earlier run)
        k = 0; tries = 0
        while k < ANCHOR_SELF and tries < 200:
            tries += 1; a = rng.choice(mine)
            pool = [r for r in byr_dom.get(a["domain"], []) if r["show_id"] != s]
            if not pool: continue
            b = rng.choice(pool); add("R", s, b["show_id"], a, b, f"r{k}"); k += 1
    print(f"comparisons to run: {len(plan):,} ({len(done):,} done)", flush=True)
    if getattr(args, "plan_only", False): return
    score_ideology.MIN_INTERVAL = 60.0 / (args.tpm / args.tokens_per_call) * 1.1
    cl = client(); schema = jschema("answer", {"answer": {"type": "string", "enum": ["A", "B", "Tie"]}})
    labels = LABELS
    def one(d):
        if d["show_a"].startswith("SEN:") or d["show_b"].startswith("SEN:"):
            head, judge = PROMPT_CMP_RULER, JUDGE_RULER
        else:
            head = PROMPT_CMP_ANCHORED.format(period=labels.get(d["period"], d["period"])); judge = JUDGE_PERIOD.format(period=labels.get(d["period"], d["period"]))
        res = ask(cl, SYSTEM_CMP, PROMPT_CMP.format(head=head, judge=judge, a=d["pa"], b=d["pb"]), schema, 48)
        return d, (res or {}).get("answer")
    f = open(out, "a"); n = 0; t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fu in as_completed([ex.submit(one, d) for d in plan]):
            d, ans = fu.result()
            if ans is not None:
                rec = {k: v for k, v in d.items() if k not in ("pa", "pb")}; rec["answer"] = ans
                with _lock:
                    f.write(json.dumps(rec) + "\n"); f.flush()
            n += 1
            if n % 1000 == 0: print(f"  {n:,}/{len(plan):,}  ${cost():.2f}  {n / (time.monotonic() - t0) * 60:.0f}/min", flush=True)
    print(f"compare done: ${cost():.2f}", flush=True)


def domain_offsets(c: pd.DataFrame, items: list[str], lam: float = 2.0):
    """theta_{s,k} = theta_s + delta_{s,k}; ties half wins; ridge lam on delta. Returns theta (dict), delta SD per show, share of variance."""
    from scipy.optimize import minimize
    doms = sorted(c.domain.unique()); n, K = len(items), len(doms)
    si = {s: i for i, s in enumerate(items)}; di = {d: j for j, d in enumerate(doms)}
    a = c.show_a.map(si).values; b = c.show_b.map(si).values; k = c.domain.map(di).values
    ya = np.where(c.answer == "A", 1.0, np.where(c.answer == "Tie", 0.5, 0.0))
    def unpack(x): return x[:n], x[n:].reshape(n, K)
    def nll(x):
        th, de = unpack(x); z = (th[a] + de[a, k]) - (th[b] + de[b, k])
        return -(ya * z - np.logaddexp(0, z)).sum() + lam * (de ** 2).sum() / 2 + 0.01 * (th ** 2).sum()
    def grad(x):
        th, de = unpack(x); z = (th[a] + de[a, k]) - (th[b] + de[b, k]); r = ya - 1 / (1 + np.exp(-z))
        gt = np.zeros(n); gd = np.zeros((n, K)); np.add.at(gt, a, r); np.add.at(gt, b, -r); np.add.at(gd, (a, k), r); np.add.at(gd, (b, k), -r)
        return -np.concatenate([gt - 0.02 * th, (gd - lam * de).ravel()])
    res = minimize(nll, np.zeros(n + n * K), jac=grad, method="L-BFGS-B", options={"maxiter": 3000})
    th, de = unpack(res.x); th = th - th.mean()
    present = np.zeros((n, K), bool); present[a, k] = True; present[b, k] = True
    sd = np.array([de[i, present[i]].std() if present[i].sum() > 1 else np.nan for i in range(n)])
    return dict(zip(items, th)), dict(zip(items, sd)), doms


def cmd_fit(args):
    from scipy.stats import spearmanr, pearsonr
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    dime = pd.read_csv(ROOT / "data/output/shows_205_host_dime_scores.csv", dtype={"show_id": str}).set_index("show_id")
    nom = pd.read_csv(ps.ANCHORS, dtype=str).drop_duplicates(["period", "show_id"]).set_index(["period", "show_id"])
    comp = pd.DataFrame([json.loads(l) for l in open(IOUT / "comparisons.jsonl")])
    comp["period"] = comp.period.str.replace("^R(P)", r"\1", regex=True)
    parts = []
    for period in PERIODS:
        r0 = comp[comp.period == "R"].copy(); r0["period"] = period; parts += [comp[comp.period == period], r0]
    comp = pd.concat(parts, ignore_index=True)
    comp["key"] = comp.pair_id.str.rsplit(":", n=1).str[0]
    ruler_prev = pd.read_csv(ROOT / "results/pairwise/positions_ruler.csv", dtype={"show_id": str})
    u = load_coded()
    both = comp.groupby("key").answer.agg(list); both = both[both.str.len() == 2]
    consist = np.mean([(x[0] != x[1]) and "Tie" not in x for x in both]); tie = (comp.answer == "Tie").mean()
    lines = ["# Within-issue pairwise design: sandbox run", "",
             f"Every matchup pairs two passages with the same CAP major topic (primary code from the LLM; {len(u):,} usable passages coded). Same prompts, ruler and matchup counts as the fixed-ruler run; "
             f"{len(comp):,} comparisons in the fits (ruler-ruler verdicts enter both periods).", "",
             f"- Domain coverage of usable passages: " + ", ".join(f"{k} {v / len(u):.0%}" for k, v in u.domain.value_counts().head(10).items()) + ".",
             f"- Order consistency {consist:.1%} (cross-domain ruler run: 66.6% on the same design, 72.7% show-show pilot); tie rate {tie:.1%} (ruler run 4.4%).", ""]
    fits = []
    for period in PERIODS:
        c = comp[comp.period == period]
        dfa = fit_period(c, period, n_boot=args.boot)
        items = list(dfa.show_id); th, sd, doms = domain_offsets(c, items)
        dfa["theta_dom"] = dfa.show_id.map(th); dfa["domain_sd"] = dfa.show_id.map(sd)
        A = dfa[dfa.show_id.str.startswith("SEN:")].copy(); df = dfa[~dfa.show_id.str.startswith("SEN:")].copy()
        A["nominate"] = [float(nom.nominate_dim1.get((RULER_PERIOD, s), np.nan)) for s in A.show_id]; A = A.dropna(subset=["nominate"])
        A["party"] = [nom.party.get((RULER_PERIOD, s), "") for s in A.show_id]
        b, a = np.polyfit(A.nominate, A.theta, 1); dfa["nominate_scale"] = (dfa.theta - a) / b; df["nominate_scale"] = (df.theta - a) / b
        within = {p: spearmanr(A[A.party == p].theta, A[A.party == p].nominate).statistic for p in ["D", "R"]}
        df["side"] = df.show_id.map(so.side); df["inten"] = df.show_id.map(so.inten); df["lean"] = df.show_id.map(so.lean)
        df["cf"] = pd.to_numeric(df.show_id.map(dime.avg_host_cfscore), errors="coerce")
        prev = ruler_prev[(ruler_prev.period == period) & ~ruler_prev.show_id.str.startswith("SEN:")].set_index("show_id").z
        df["prev_z"] = df.show_id.map(prev)
        d = df.dropna(subset=["side"]); dd = df.dropna(subset=["cf"]); dp = df.dropna(subset=["prev_z"]); di = df.dropna(subset=["inten"])
        lines += [f"## Period {period}: {len(df)} shows, {len(A)} senators, {len(c):,} comparisons", "",
                  f"- Bootstrap SE median {df.se.median():.2f} (theta SD {df.theta.std():.2f}); reliability ~ {1 - df.se.median() ** 2 / df.theta.var():.2f}.",
                  f"- vs side Spearman {spearmanr(d.z, d.side).statistic:.2f} (n {len(d)}); vs DIME {spearmanr(dd.z, dd.cf).statistic:.2f} (n {len(dd)}); |z| vs inten {spearmanr(di.z.abs(), di.inten).statistic:.2f}.",
                  f"- Senators vs NOMINATE: Spearman {spearmanr(A.theta, A.nominate).statistic:.2f}, within-party D {within['D']:.2f} / R {within['R']:.2f} (cross-domain ruler run: 0.79 overall, within-party 0.17-0.39).",
                  f"- Agreement with the cross-domain ruler positions: Spearman {spearmanr(dp.z, dp.prev_z).statistic:.2f} (n {len(dp)}).",
                  f"- Domain-offset model: common position theta_s correlates {spearmanr(df.theta, df.theta_dom).statistic:.2f} with the pooled fit; median SD of a show's domain offsets {df.domain_sd.median():.2f} vs theta SD {df.theta_dom.std():.2f}.",
                  "", "Most left / right (z): " + ", ".join(f"{so.show.get(s, s)} ({z:+.2f})" for s, z in df.nsmallest(4, 'z')[['show_id', 'z']].values) + " | " +
                  ", ".join(f"{so.show.get(s, s)} ({z:+.2f})" for s, z in df.nlargest(4, 'z')[['show_id', 'z']].values), ""]
        # consistency by domain
        cc = c.copy(); cc["key"] = cc.pair_id.str.rsplit(":", n=1).str[0]
        g = cc.groupby("key").agg(dom=("domain", "first"), ans=("answer", list)); g = g[g.ans.str.len() == 2]
        g["cons"] = [(x[0] != x[1]) and "Tie" not in x for x in g.ans]
        bd = g.groupby("dom").cons.agg(["mean", "size"]).sort_values("size", ascending=False).head(8)
        lines += ["Order consistency by domain (largest domains): " + ", ".join(f"{k} {m:.2f} (n {n})" for k, (m, n) in bd.iterrows()) + ".", ""]
        fits.append(dfa.assign(period=period))
    allf = pd.concat(fits); allf.to_csv(ROOT / "results/pairwise/positions_issue.csv", index=False)
    if len(fits) == 2:
        f1, f2 = (f[~f.show_id.str.startswith("SEN:")].set_index("show_id") for f in fits)
        j = f1[["z", "nominate_scale"]].join(f2[["z", "nominate_scale"]], lsuffix="_P1", rsuffix="_P2").dropna()
        dn = j.nominate_scale_P2 - j.nominate_scale_P1
        lines += ["## Across periods", "", f"- Shows in both periods {len(j)}; Spearman of z {spearmanr(j.z_P1, j.z_P2).statistic:.2f}; "
                  f"bridged change mean {dn.mean():+.3f} NOMINATE units (sd {dn.std():.2f}), {int((dn > 0).sum())} right / {int((dn < 0).sum())} left (cross-domain ruler run: +0.149, 65/34).", ""]
    (ROOT / "results/pairwise_issue.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["code", "compare"]:
        s = sub.add_parser(name); s.add_argument("--workers", type=int, default=12); s.add_argument("--tpm", type=float, default=1_000_000); s.add_argument("--tokens-per-call", type=float, default=320)
    f = sub.add_parser("fit"); f.add_argument("--boot", type=int, default=200)
    args = ap.parse_args()
    {"code": cmd_code, "compare": cmd_compare, "fit": cmd_fit}[args.cmd](args)
