#!/usr/bin/env python3
"""Score the human pairwise check against the LLM judge.
    .venv/bin/python step4_ideology/human_pairs/score.py
Reads data/output/pairwise/human/pairs_key.csv and judgments_<coder>.csv; the
last answer per pair and coder counts. Writes results/pairwise_human_check.md."""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HUM = ROOT / "data/output/pairwise/human"


def kappa(a, b):
    a, b = pd.Series(list(a)), pd.Series(list(b))
    cats = sorted(set(a) | set(b)); po = (a.values == b.values).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def agree(x, y):
    """3-way exact agreement, kappa, and agreement on pairs both decided (no Tie/undecided)."""
    j = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(j) == 0: return dict(n=0)
    dec = j[~j.x.isin(["Tie", "undecided"]) & ~j.y.isin(["Tie", "undecided"])]
    return dict(n=len(j), exact=(j.x == j.y).mean(), kappa=kappa(j.x, j.y), n_decided=len(dec), decided=(dec.x == dec.y).mean() if len(dec) else np.nan)


def main():
    key = pd.read_csv(HUM / "pairs_key.csv", dtype=str).set_index("id")
    key["dz"] = key.dz.astype(float)
    coders = {}
    for p in sorted(HUM.glob("judgments_*.csv")):
        d = pd.read_csv(p, dtype=str).drop_duplicates("pair_id", keep="last").set_index("pair_id")
        coders[p.stem[len("judgments_"):]] = d
    if not coders:
        print("no judgments yet"); return
    llm = key.llm_A_right
    lines = ["# Human check of the pairwise judge", "", f"{len(key)} pairs ({key.kind.value_counts().to_dict()}); coders see the extracted 'issue: stance' lines the LLM judged (raw passage available on click). "
             "LLM verdict = `A`/`B` when both orderings agreed, `undecided` otherwise (inconsistent or Tie). 'Decided' agreement drops pairs where either side said Tie/undecided.", ""]
    lines += ["| comparison | n | exact (3-way) | kappa | n decided | decided agreement |", "|---|---|---|---|---|---|"]
    def row(name, r):
        if r["n"] == 0: return f"| {name} | 0 | | | | |"
        return f"| {name} | {r['n']} | {r['exact']:.2f} | {r['kappa']:.2f} | {r['n_decided']} | {r['decided']:.2f} |"
    for a, b in combinations(coders, 2):   # a coder's '_retest' file counts as a second coder (same person, shuffled order, A/B swapped on screen)
        lines.append(row(f"{a} vs {b}", agree(coders[a].answer, coders[b].answer)))
    for c, d in coders.items():
        lines.append(row(f"LLM vs {c}", agree(llm, d.answer)))
    lines += ["", "**By kind and by fitted distance between the two shows (decided agreement with the LLM):**", "", "| coder | show-show close | show-show middle | show-show far | show-senator | human Tie rate | LLM undecided rate |", "|---|---|---|---|---|---|---|"]
    for c, d in coders.items():
        cells = []
        for t in ["close", "middle", "far"]:
            idx = key.index[(key.kind == "show-show") & (key.tercile == t)]
            r = agree(llm.loc[idx], d.answer.reindex(idx)); cells.append(f"{r.get('decided', np.nan):.2f} (n {r.get('n_decided', 0)})" if r["n"] else "")
        idx = key.index[key.kind == "show-senator"]; r = agree(llm.loc[idx], d.answer.reindex(idx))
        cells.append(f"{r.get('decided', np.nan):.2f} (n {r.get('n_decided', 0)})" if r["n"] else "")
        j = d.answer.reindex(key.index).dropna()
        cells += [f"{(j == 'Tie').mean():.2f}", f"{(llm.loc[j.index] == 'undecided').mean():.2f}"]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    # does the LLM's indecision track human difficulty?
    for c, d in coders.items():
        j = pd.concat([llm.rename("llm"), d.answer.rename("h")], axis=1).dropna()
        tie_und = (j[j.llm == "undecided"].h == "Tie").mean(); tie_dec = (j[j.llm != "undecided"].h == "Tie").mean()
        lines.append(f"\n{c}: human Tie rate when LLM undecided {tie_und:.2f} vs when LLM decided {tie_dec:.2f}; median seconds per pair {pd.to_numeric(d.seconds, errors='coerce').median():.0f}.")
    if len(coders) >= 2:
        a, b = list(coders)[:2]
        j = pd.concat([coders[a].answer.rename("a"), coders[b].answer.rename("b"), llm.rename("llm")], axis=1).dropna()
        dec = j[~j.a.isin(["Tie"]) & ~j.b.isin(["Tie"]) & (j.llm != "undecided")]
        if len(dec):
            lines.append(f"\nPairs all three decided (n {len(dec)}): humans agree with each other {(dec.a == dec.b).mean():.2f}; LLM agrees with {a} {(dec.llm == dec.a).mean():.2f}, with {b} {(dec.llm == dec.b).mean():.2f}; "
                         f"where the two humans agree (n {(dec.a == dec.b).sum()}), LLM matches them {(dec[dec.a == dec.b].llm == dec[dec.a == dec.b].a).mean():.2f}.")
    # disagreements for inspection
    for c, d in coders.items():
        j = pd.concat([llm.rename("llm"), d.answer.rename("h"), d.note.rename("note")], axis=1).dropna(subset=["h"])
        dis = j[(j.llm != "undecided") & (j.h != "Tie") & (j.llm != j.h)]
        lines += ["", f"**{c}: pairs decided opposite to the LLM ({len(dis)}):** " + "; ".join(f"{i} ({key.loc[i, 'name_first']} vs {key.loc[i, 'name_second']}{', note: ' + n if isinstance(n, str) and n else ''})" for i, n in zip(dis.index, dis.note))]
    out = ROOT / "results/pairwise_human_check.md"; out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
