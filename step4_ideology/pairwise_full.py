#!/usr/bin/env python3
"""Full-corpus pairwise ideology scale: yearly positions for every show, within-issue pairing, fixed Senate ruler.

Design (the one validated on the sandbox, results/pairwise_issue.md): 30 political passages per show-year
(2018-2026, shows with >= MIN_PASSAGES that year), positions extracted per passage, CAP major-topic coded,
matchups only between passages of the same topic: 20 show opponents + 12 ruler (2019-21 Senate) passages per
show-year, both orderings; ruler-ruler verdicts reused from the sandbox issue run. Bradley-Terry per year, the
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
PER_SHOW = 30
MIN_PASSAGES = 12
SEED = 20261203
BAD_DOMAINS = {"20a", "20b", "20c", "3"}      # ill-defined on the left-right axis in the sandbox (consistency .57-.64); sensitivity fit drops them


def configure():
    ps.OUT = FULL; ps.PERIODS = PERIODS; ps.ANCHORED = True
    pi.OUT = FULL; pi.IOUT = FULL; pi.PERIODS = PERIODS; pi.REUSE_RR = True
    pi.LABELS = {str(y): str(y) for y in YEARS}


def cmd_prepare(args):
    FULL.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(ROOT / "data/output/scoring_chunks_cap40.csv", dtype=str, usecols=["chunk_id", "episode_id", "collection_id", "show_name", "pub_date", "text", "n_words"])
    lab = pd.read_csv(ROOT / "data/output/ideology_cap40.csv", dtype=str)
    m = c.merge(lab, on="chunk_id")
    m = m[(m.politics == "Yes") & (pd.to_numeric(m.n_words, errors="coerce") >= 60)].copy()
    m["year"] = pd.to_datetime(m.pub_date, errors="coerce", utc=True).dt.year
    rng = random.Random(SEED); rows = []
    for (sid, y), g in m.groupby(["collection_id", "year"]):
        if y not in YEARS or len(g) < MIN_PASSAGES: continue
        idx = list(g.index); rng.shuffle(idx)
        for i in idx[:PER_SHOW]:
            r = g.loc[i]
            rows.append({"period": str(int(y)), "show_id": sid, "show_name": r.show_name, "chunk_id": r.chunk_id, "episode_id": r.episode_id,
                         "pub_date": str(r.pub_date)[:10], "label7": r.ideology, "text": r.text})
    p = pd.DataFrame(rows); p.to_csv(FULL / "passages.csv", index=False)
    # reuse what the sandbox runs already produced: extractions for any shared chunk and for the anchors, CAP codes, ruler-ruler verdicts
    have = set(p.chunk_id) | set(pd.read_csv(ps.ANCHORS, dtype=str).chunk_id)
    n_b = 0
    with open(FULL / "breakdowns.jsonl", "w") as f:
        for l in open(MAIN / "breakdowns.jsonl"):
            if json.loads(l)["chunk_id"] in have: f.write(l); n_b += 1
    n_d = 0
    with open(FULL / "domains.jsonl", "w") as f:
        for l in open(MAIN / "issue/domains.jsonl"):
            if json.loads(l)["chunk_id"] in have: f.write(l); n_d += 1
    n_r = 0
    with open(FULL / "comparisons.jsonl", "w") as f:
        for l in open(MAIN / "issue/comparisons.jsonl"):
            if json.loads(l)["period"] == "R": f.write(l); n_r += 1
    print(f"passages: {len(p):,} over {p.show_id.nunique()} shows and {p.groupby(['show_id', 'period']).ngroups:,} show-years; per year {p.groupby('period').show_id.nunique().to_dict()}")
    print(f"reused: {n_b:,} extractions, {n_d:,} topic codes, {n_r:,} ruler-ruler verdicts")


def cmd_fit(args):
    from scipy.stats import spearmanr, pearsonr
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    dime = pd.read_csv(ROOT / "data/output/shows_205_host_dime_scores.csv", dtype={"show_id": str}).set_index("show_id")
    nom = pd.read_csv(ps.ANCHORS, dtype=str).drop_duplicates(["period", "show_id"]).set_index(["period", "show_id"])
    comp = pd.DataFrame([json.loads(l) for l in open(FULL / "comparisons.jsonl")])
    comp["period"] = comp.period.str.replace("^R(\\d{4})$", r"\1", regex=True)
    u = pi.load_coded(); nus = u[~u.show_id.str.startswith("SEN:")].groupby(["period", "show_id"]).size()
    rr = comp[comp.period == "R"]
    lines = ["# Full-corpus pairwise scale: yearly positions, within-issue pairing, fixed Senate ruler", "",
             f"{len(comp) - len(rr):,} show comparisons + {len(rr):,} ruler-ruler verdicts (reused, entering every year); {PER_SHOW} passages per show-year, shows with >= {MIN_PASSAGES} political passages in a year; "
             f"{nus.index.get_level_values(1).nunique()} shows, {len(nus):,} show-years with usable passages. Matchups pair passages of the same CAP topic. Ruler: 91 senators' 2019-21 floor-speech passages; positions mapped to DW-NOMINATE units per year. "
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
    (ROOT / "results/pairwise_full.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    for name in ["breakdown", "code", "compare"]:
        s = sub.add_parser(name); s.add_argument("--workers", type=int, default=12); s.add_argument("--tpm", type=float, default=1_000_000); s.add_argument("--tokens-per-call", type=float, default=320)
    f = sub.add_parser("fit"); f.add_argument("--boot", type=int, default=200)
    args = ap.parse_args(); configure()
    if args.cmd == "prepare": cmd_prepare(args)
    elif args.cmd == "breakdown":
        score_ideology.MIN_INTERVAL = 60.0 / (args.tpm / args.tokens_per_call) * 1.1; ps.cmd_breakdown(args)
    elif args.cmd == "code": pi.cmd_code(args)
    elif args.cmd == "compare": pi.cmd_compare(args)
    elif args.cmd == "fit": cmd_fit(args)
