#!/usr/bin/env python3
"""Full-corpus pairwise ideology scale: yearly positions for every show, within-issue pairing, fixed Senate ruler.

Design (the one validated on the sandbox, results/pairwise_issue.md): up to PER_SHOW political passages per show-year
(2018-2026, shows with >= MIN_PASSAGES that year), positions extracted per passage, CAP major-topic coded,
matchups only between passages of the same topic: MATCHUPS show opponents + ANCHOR_MATCHUPS ruler (2019-21 Senate)
passages per show-year, both orderings, the subject passage of each matchup drawn from the show's least-used passages;
ruler-ruler verdicts reused from the sandbox issue run. The first pass (3 Dec 2026) used 30 passages and 20 + 12
matchups; `prepare` is incremental, so raising PER_SHOW keeps every earlier passage, extraction, topic code and verdict
and only adds (positions_full_30.csv keeps the first pass for comparison). Bradley-Terry per year, the
ruler's DW-NOMINATE scores map each year onto NOMINATE units. Whole-show speech (the construct is positions
voiced on the show); the host-only column can be added from the speaker layer later.

    .venv/bin/python step4_ideology/pairwise_full.py prepare
    .venv/bin/python step4_ideology/pairwise_full.py breakdown --workers 12
    .venv/bin/python step4_ideology/pairwise_full.py code --workers 12
    .venv/bin/python step4_ideology/pairwise_full.py compare --workers 12
    .venv/bin/python step4_ideology/pairwise_full.py fit --boot 200
Outputs under data/output/pairwise/full/; results/pairwise_full.md; results/pairwise/positions_full.csv.
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "step4_ideology"))
import score_ideology  # noqa: E402
import pairwise_scale as ps  # noqa: E402
import pairwise_issue as pi  # noqa: E402

FULL = ROOT / "data/output/pairwise/full"
MAIN = ROOT / "data/output/pairwise"
YEARS = list(range(2018, 2027))
PERIODS = {str(y): (y, y) for y in YEARS}
PER_SHOW = 80
MATCHUPS, ANCHOR_MATCHUPS = 50, 30
MIN_PASSAGES = 12
MIN_EPISODES = 3       # a show-year built from fewer episodes is one or two conversations, not a year of the show (fit only; passages stay in the pool)
SEED = 20261203
BAD_DOMAINS = {"20a", "20b", "20c", "3"}      # ill-defined on the left-right axis in the sandbox (consistency .57-.64); sensitivity fit drops them


def configure():
    ps.OUT = FULL; ps.PERIODS = PERIODS; ps.ANCHORED = True
    pi.OUT = FULL; pi.IOUT = FULL; pi.PERIODS = PERIODS; pi.REUSE_RR = True
    pi.LABELS = {str(y): str(y) for y in YEARS}
    pi.MATCHUPS = MATCHUPS; pi.ANCHOR_MATCHUPS = ANCHOR_MATCHUPS; pi.BALANCED = True


def cmd_prepare(args):
    FULL.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(ROOT / "data/output/scoring_chunks_cap40.csv", dtype=str, usecols=["chunk_id", "episode_id", "collection_id", "show_name", "pub_date", "text", "n_words"])
    lab = pd.read_csv(ROOT / "data/output/ideology_cap40.csv", dtype=str)
    m = c.merge(lab, on="chunk_id")
    m = m[(m.politics == "Yes") & (pd.to_numeric(m.n_words, errors="coerce") >= 60)].copy()
    m["year"] = pd.to_datetime(m.pub_date, errors="coerce", utc=True).dt.year
    # incremental: passages already in passages.csv stay (their verdicts are in comparisons.jsonl); fill each show-year up to PER_SHOW from the rest
    prev = pd.read_csv(FULL / "passages.csv", dtype=str) if (FULL / "passages.csv").exists() else pd.DataFrame(columns=["chunk_id"])
    kept = set(prev.chunk_id)
    rng = random.Random(SEED if prev.empty else SEED + len(kept)); rows = []
    for (sid, y), g in m.groupby(["collection_id", "year"]):
        if y not in YEARS or len(g) < MIN_PASSAGES: continue
        old = [i for i in g.index if g.chunk_id[i] in kept]; new = [i for i in g.index if g.chunk_id[i] not in kept]; rng.shuffle(new)
        for i in (old + new)[:PER_SHOW]:
            r = g.loc[i]
            rows.append({"period": str(int(y)), "show_id": sid, "show_name": r.show_name, "chunk_id": r.chunk_id, "episode_id": r.episode_id,
                         "pub_date": str(r.pub_date)[:10], "label7": r.ideology, "text": r.text})
    p = pd.DataFrame(rows)
    if not prev.empty and "show_id" in prev.columns:   # keep senator-guest passages added by senators_on_podcasts.py
        p = pd.concat([p, prev[prev.show_id.str.startswith("SENPOD:")]], ignore_index=True)
    p.to_csv(FULL / "passages.csv", index=False)
    # reuse what earlier runs already produced: extractions for any shared chunk and for the anchors, CAP codes, ruler-ruler verdicts; never drop this run's own rows
    have = set(p.chunk_id) | set(pd.read_csv(ps.ANCHORS, dtype=str).chunk_id)
    def merge(dst, src, key, keep):
        got = set()
        if dst.exists():
            got = {json.loads(l)[key] for l in open(dst)}
        n = 0
        with open(dst, "a") as f:
            for l in open(src):
                d = json.loads(l)
                if keep(d) and d[key] not in got: f.write(l); got.add(d[key]); n += 1
        return n
    n_b = merge(FULL / "breakdowns.jsonl", MAIN / "breakdowns.jsonl", "chunk_id", lambda d: d["chunk_id"] in have)
    n_d = merge(FULL / "domains.jsonl", MAIN / "issue/domains.jsonl", "chunk_id", lambda d: d["chunk_id"] in have)
    n_r = merge(FULL / "comparisons.jsonl", MAIN / "issue/comparisons.jsonl", "pair_id", lambda d: d["period"] == "R")
    print(f"passages: {len(p):,} ({len(kept):,} kept from the earlier pass) over {p.show_id.nunique()} shows and {p.groupby(['show_id', 'period']).ngroups:,} show-years; per year {p.groupby('period').show_id.nunique().to_dict()}")
    print(f"per show-year: median {p.groupby(['show_id', 'period']).size().median():.0f}, at cap {(p.groupby(['show_id', 'period']).size() >= PER_SHOW).sum()}")
    print(f"newly reused from sandbox: {n_b:,} extractions, {n_d:,} topic codes, {n_r:,} ruler-ruler verdicts")


def thin_show_years() -> set:
    """(period, show_id) pairs whose scored passages come from fewer than MIN_EPISODES distinct episodes."""
    P = pd.read_csv(FULL / "passages.csv", dtype=str)
    P = P[~P.show_id.str.startswith(("SEN:", "SENPOD:"))]   # senator-guest entities (senators_on_podcasts.py) are pooled across years and exempt
    eps = P.groupby(["period", "show_id"]).episode_id.nunique()
    return set(eps[eps < MIN_EPISODES].index)


def cmd_fit(args):
    from scipy.stats import spearmanr, pearsonr
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    dime = pd.read_csv(ROOT / "data/output/shows_205_host_dime_scores.csv", dtype={"show_id": str}).set_index("show_id")
    nom = pd.read_csv(ps.ANCHORS, dtype=str).drop_duplicates(["period", "show_id"]).set_index(["period", "show_id"])
    comp = pd.DataFrame([json.loads(l) for l in open(FULL / "comparisons.jsonl")])
    comp["period"] = comp.period.str.replace("^R(\\d{4})$", r"\1", regex=True)
    thin = thin_show_years()
    n_before = len(comp)
    comp = comp[~(comp.show_a.str.startswith("SENPOD:") | comp.show_b.str.startswith("SENPOD:"))]   # senator-guest entities live in senators_on_podcasts.py fit
    comp = comp[~(pd.Series(list(zip(comp.period, comp.show_a))).isin(thin).values | pd.Series(list(zip(comp.period, comp.show_b))).isin(thin).values)]
    print(f"dropped {n_before - len(comp):,} comparisons from {len(thin)} show-years with fewer than {MIN_EPISODES} episodes")
    u = pi.load_coded(); nus = u[~u.show_id.str.startswith(("SEN:", "SENPOD:"))].groupby(["period", "show_id"]).size()
    nus = nus[[k not in thin for k in nus.index]]
    rr = comp[comp.period == "R"]
    lines = ["# Full-corpus pairwise scale: yearly positions, within-issue pairing, fixed Senate ruler", "",
             f"{len(comp) - len(rr):,} show comparisons + {len(rr):,} ruler-ruler verdicts (reused, entering every year); up to {PER_SHOW} passages per show-year (median {nus.median():.0f}), {MATCHUPS} show + {ANCHOR_MATCHUPS} ruler matchups per show-year, both orderings; shows with >= {MIN_PASSAGES} political passages in a year; "
             f"{nus.index.get_level_values(1).nunique()} shows, {len(nus):,} show-years with usable passages after dropping {len(thin)} show-years whose passages came from fewer than {MIN_EPISODES} episodes (a single interview is not a year of a show). Matchups pair passages of the same CAP topic. Ruler: 91 senators' 2019-21 floor-speech passages; positions mapped to DW-NOMINATE units per year. "
             "Sensitivity fit drops the topics that were ill-defined on the axis in the sandbox (elections/campaigns, scandals, other government operations, health).", ""]
    fits, rulers, rows = [], [], []
    for variant, keep in [("main", None), ("no_bad_domains", lambda d: ~d.domain.isin(BAD_DOMAINS))]:
        for y in YEARS:
            c = pd.concat([comp[comp.period == str(y)], rr.assign(period=str(y))], ignore_index=True)
            if keep is not None: c = c[keep(c) | c.show_a.str.startswith("SEN:") & c.show_b.str.startswith("SEN:")]
            if c.empty or (~c.show_a.str.startswith("SEN:")).sum() < 50: continue
            dfa = ps.fit_period(c, str(y), n_boot=args.boot)
            A = dfa[dfa.show_id.str.startswith("SEN:")].copy(); df = dfa[~dfa.show_id.str.startswith("SEN:")].copy()
            A["nominate"] = [float(nom.nominate_dim1.get(("P1", s), np.nan)) for s in A.show_id]; A["party"] = [nom.party.get(("P1", s), "") for s in A.show_id]; A = A.dropna(subset=["nominate"])
            b, a = np.polyfit(A.nominate, A.theta, 1)
            dfa["nominate_scale"] = (dfa.theta - a) / b; dfa["se_nominate"] = dfa.se / b; dfa["variant"] = variant
            dfa["n_usable"] = [nus.get((str(y), s), np.nan) for s in dfa.show_id]
            fits.append(dfa); rulers.append(A.assign(year=y, variant=variant))
            df = dfa[~dfa.show_id.str.startswith("SEN:")].copy()
            df["side"] = df.show_id.map(so.side); df["cf"] = pd.to_numeric(df.show_id.map(dime.avg_host_cfscore), errors="coerce"); df["lean"] = df.show_id.map(so.lean)
            d = df.dropna(subset=["side"]); dd = df.dropna(subset=["cf"])
            rows.append({"variant": variant, "year": y, "shows": len(df), "comparisons": int((~c.show_a.str.startswith("SEN:")).sum()), "rel": 1 - df.se.median() ** 2 / df.theta.var(),
                         "side": spearmanr(d.z, d.side).statistic if len(d) > 5 else np.nan, "dime": spearmanr(dd.z, dd.cf).statistic if len(dd) > 5 else np.nan,
                         "nominate": spearmanr(A.theta, A.nominate).statistic, "withinD": spearmanr(A[A.party == "D"].theta, A[A.party == "D"].nominate).statistic, "withinR": spearmanr(A[A.party == "R"].theta, A[A.party == "R"].nominate).statistic,
                         "med": df.nominate_scale.median(), "meanL": df[df.lean == "L"].nominate_scale.mean(), "meanR": df[df.lean == "R"].nominate_scale.mean(),
                         "nL": int((df.lean == "L").sum()), "nR": int((df.lean == "R").sum()), "ruler_mean_z": A.z.mean()})
    allf = pd.concat(fits); allf.to_csv(FULL / "positions_full.csv", index=False)
    (ROOT / "results/pairwise").mkdir(exist_ok=True, parents=True); allf.to_csv(ROOT / "results/pairwise/positions_full.csv", index=False)
    T = pd.DataFrame(rows)
    for variant in ["main", "no_bad_domains"]:
        t = T[T.variant == variant]
        lines += [f"## {'Main fit' if variant == 'main' else 'Sensitivity: ill-defined topics dropped'}", "",
                  "| year | shows | comparisons | reliability | vs side | vs DIME | senators vs NOMINATE (D / R within) | median show (NOMINATE) | mean L | mean R | n L / R |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in t.itertuples():
            lines.append(f"| {r.year} | {r.shows} | {r.comparisons:,} | {r.rel:.2f} | {r.side:.2f} | {r.dime:.2f} | {r.nominate:.2f} ({r.withinD:.2f} / {r.withinR:.2f}) | {r.med:+.2f} | {r.meanL:+.2f} | {r.meanR:+.2f} | {r.nL} / {r.nR} |")
        lines.append("")
    # ruler stability across years, drift of continuing shows
    R = pd.concat(rulers); R = R[R.variant == "main"].pivot(index="show_id", columns="year", values="theta")
    stab = [spearmanr(R[y1].dropna(), R[y2].reindex(R[y1].dropna().index)).statistic for y1, y2 in zip(YEARS[:-1], YEARS[1:]) if y1 in R and y2 in R]
    lines += ["## Across years", "", f"- Ruler stability (same senators' passages fitted inside adjacent years, Spearman): " + ", ".join(f"{a:.2f}" for a in stab) + ".", ""]
    M = allf[(allf.variant == "main") & ~allf.show_id.str.startswith("SEN:")].pivot(index="show_id", columns="period", values="nominate_scale")
    M.columns = [int(c) for c in M.columns]; lean = M.index.map(so.lean)
    def mean_change(mask, y1, y2):
        d = M.loc[mask, [y1, y2]].dropna(); return (d[y2] - d[y1]).mean(), len(d)
    lines += ["Change in NOMINATE units among shows present in both years (continuing shows only, so composition is held fixed):", "", "| years | all shows | liberal shows | conservative shows |", "|---|---|---|---|"]
    for y1, y2 in [(2018, 2026), (2019, 2021), (2021, 2024), (2024, 2026), (2019, 2025)]:
        if y1 in M and y2 in M:
            a, n = mean_change(np.ones(len(M), bool), y1, y2); l, nl = mean_change(lean == "L", y1, y2); r, nr = mean_change(lean == "R", y1, y2)
            lines.append(f"| {y1} -> {y2} | {a:+.3f} (n {n}) | {l:+.3f} (n {nl}) | {r:+.3f} (n {nr}) |")
    yearly = [(y, M[y].mean(), M[y].count()) for y in YEARS if y in M]
    lines += ["", "Mean position of all scored shows by year (composition changes with entry): " + ", ".join(f"{y} {m:+.2f} (n {n})" for y, m, n in yearly) + ".", ""]
    bal = M.dropna(subset=[y for y in [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026] if y in M])
    if len(bal) >= 10:
        lines += [f"Balanced panel, shows scored every year 2019-2026 (n {len(bal)}): mean position by year " + ", ".join(f"{y} {bal[y].mean():+.2f}" for y in range(2019, 2027) if y in bal) + ".", ""]
    # year-to-year stability of single-show positions; the 30-passage first pass alongside if it was kept
    S = allf[(allf.variant == "main") & ~allf.show_id.str.startswith("SEN:")].pivot(index="show_id", columns="period", values="se_nominate"); S.columns = [int(c) for c in S.columns]
    old = FULL / "positions_full_30.csv"
    M0 = None
    if old.exists():
        o = pd.read_csv(old, dtype={"show_id": str}); o = o[(o.variant == "main") & ~o.show_id.str.startswith("SEN:")]
        M0 = o.pivot(index="show_id", columns="period", values="nominate_scale"); M0.columns = [int(c) for c in M0.columns]
    lines += ["## Year-to-year stability of single-show positions", "",
              "Same show fitted in adjacent years, continuing shows only. 'Expected' is the mean absolute change the bootstrap SEs alone would produce if nothing moved (the bootstrap resamples comparisons, not passages, so it understates sampling noise). "
              + ("The 30-passage first pass is shown alongside." if M0 is not None else ""), "",
              "| years | n | Spearman | Pearson | mean abs change | expected from SEs | changes > 1.96 SE" + (" | Spearman, 30-passage pass | mean abs change, 30-passage pass |" if M0 is not None else " |"),
              "|---|---|---|---|---|---|---|" + ("---|---|" if M0 is not None else "")]
    for y1, y2 in zip(YEARS[:-1], YEARS[1:]):
        if y1 not in M or y2 not in M: continue
        d = M[[y1, y2]].dropna(); se2 = np.sqrt(S.loc[d.index, y1] ** 2 + S.loc[d.index, y2] ** 2)
        row = f"| {y1} -> {y2} | {len(d)} | {spearmanr(d[y1], d[y2]).statistic:.2f} | {pearsonr(d[y1], d[y2]).statistic:.2f} | {(d[y2] - d[y1]).abs().mean():.2f} | {(se2 * np.sqrt(2 / np.pi)).mean():.2f} | {(((d[y2] - d[y1]).abs() / se2) > 1.96).mean():.0%} |"
        if M0 is not None and y1 in M0 and y2 in M0:
            d0 = M0[[y1, y2]].dropna(); row += f" {spearmanr(d0[y1], d0[y2]).statistic:.2f} | {(d0[y2] - d0[y1]).abs().mean():.2f} |"
        lines.append(row)
    if 2019 in M and 2026 in M:
        d = M[[2019, 2026]].dropna(); lines += ["", f"2019 -> 2026 (n {len(d)}): Spearman {spearmanr(d[2019], d[2026]).statistic:.2f}, Pearson {pearsonr(d[2019], d[2026]).statistic:.2f}."]
    if M0 is not None:
        both = [(y, spearmanr(M[y].dropna(), M0[y].reindex(M[y].dropna().index)).statistic) for y in YEARS if y in M and y in M0]
        lines += ["", "Agreement of each year's cross-section with the 30-passage first pass (Spearman): " + ", ".join(f"{y} {r:.2f}" for y, r in both) + ".", ""]
    nm = pd.read_csv(FULL / "passages.csv", dtype=str, usecols=["show_id", "show_name"]).drop_duplicates("show_id").set_index("show_id").show_name
    last = M[YEARS[-1]].dropna().sort_values()
    lines += [f"Face validity, {YEARS[-1]} (NOMINATE units). Most left: " + "; ".join(f"{nm.get(s, s)[:40]} {v:+.2f}" for s, v in last.head(6).items()) + ". Most right: " + "; ".join(f"{nm.get(s, s)[:40]} {v:+.2f}" for s, v in last.tail(6)[::-1].items())
              + ". Nearest the Senate midpoint: " + "; ".join(f"{nm.get(s, s)[:40]} {v:+.2f}" for s, v in last.iloc[(last.abs()).argsort()[:8]].items()) + ".", ""]
    (ROOT / "results/pairwise_full.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    for name in ["breakdown", "code", "compare"]:
        s = sub.add_parser(name); s.add_argument("--workers", type=int, default=12); s.add_argument("--tpm", type=float, default=1_000_000); s.add_argument("--tokens-per-call", type=float, default=320)
        s.add_argument("--plan-only", action="store_true", help="compare: print the number of comparisons to run and exit")
    f = sub.add_parser("fit"); f.add_argument("--boot", type=int, default=200)
    args = ap.parse_args(); configure()
    if args.cmd == "prepare": cmd_prepare(args)
    elif args.cmd == "breakdown":
        score_ideology.MIN_INTERVAL = 60.0 / (args.tpm / args.tokens_per_call) * 1.1; ps.cmd_breakdown(args)
    elif args.cmd == "code": pi.cmd_code(args)
    elif args.cmd == "compare": pi.cmd_compare(args)
    elif args.cmd == "fit": cmd_fit(args)
