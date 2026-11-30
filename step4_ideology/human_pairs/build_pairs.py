#!/usr/bin/env python3
"""Draw the pairs for the human check of the pairwise scale.

200 matchups the LLM judged in the sandbox runs: 160 podcast-vs-podcast
(whole-show pilot, P1 and P2, stratified by the fitted distance |Δz| between
the two shows, a third from each tercile) and 40 podcast-vs-Senate-speech (the
fixed-ruler run). Coders see the two raw passages (not the extracted positions)
and answer the LLM's question. Which passage is shown as A is randomised,
independently of the LLM's ordering.

Writes data/output/pairwise/human/pairs.json (what coders see) and
pairs_key.csv (hidden: LLM verdicts, |Δz|, kind, presentation order).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/output/pairwise"
HUM = OUT / "human"
N_SHOW, N_RULER = 160, 40
SEED = 20261129
LABEL = {"P1": "2019–2021", "P2": "2024–2026"}


def verdicts(path: Path) -> pd.DataFrame:
    c = pd.DataFrame([json.loads(l) for l in open(path)])
    c["key"] = c.pair_id.str.rsplit(":", n=1).str[0]
    # "first" = the passage listed as chunk_a in the first-written row of the pair (rows are written in completion order, so
    # this is NOT always the pair key's first show); verdicts are expressed relative to that passage by chunk id
    cf = c.groupby("key").chunk_a.transform("first")
    c["v"] = np.where(c.answer == "Tie", 0, np.where((c.answer == "A") == (c.chunk_a == cf), 1, -1))   # +1: chunk_first judged further right
    g = c.groupby("key").agg(period=("period", "first"), n=("v", "size"), vsum=("v", "sum"),
                             show_first=("show_a", lambda s: s.iloc[0]), show_second=("show_b", lambda s: s.iloc[0]),
                             chunk_first=("chunk_a", lambda s: s.iloc[0]), chunk_second=("chunk_b", lambda s: s.iloc[0]),
                             answers=("answer", lambda s: "/".join(s)))
    g = g[g.n == 2].copy()
    g["llm"] = np.where(g.vsum == 2, "first", np.where(g.vsum == -2, "second", "undecided"))
    return g.reset_index()


def main():
    rng = random.Random(SEED)
    text = pd.read_csv(OUT / "passages.csv", dtype=str).set_index("chunk_id")
    anch = pd.read_csv(OUT / "anchors.csv", dtype=str).set_index("chunk_id")
    text = pd.concat([text[["period", "show_id", "show_name", "pub_date", "text"]], anch[["period", "show_id", "show_name", "pub_date", "text"]]])
    pos = pd.read_csv(OUT / "positions.csv", dtype={"show_id": str}).set_index(["period", "show_id"]).z
    posr = pd.read_csv(OUT / "positions_ruler.csv", dtype={"show_id": str}).set_index(["period", "show_id"]).z

    ss = verdicts(OUT / "comparisons.jsonl")
    ss["kind"] = "show-show"
    ss["dz"] = [abs(pos.get((p, a), np.nan) - pos.get((p, b), np.nan)) for p, a, b in zip(ss.period, ss.show_first, ss.show_second)]
    ss = ss.dropna(subset=["dz"])
    ss["tercile"] = pd.qcut(ss.dz, 3, labels=["close", "middle", "far"])
    picks = []
    for t, n in zip(["close", "middle", "far"], [N_SHOW // 3, N_SHOW // 3, N_SHOW - 2 * (N_SHOW // 3)]):
        idx = ss.index[ss.tercile == t].tolist(); rng.shuffle(idx); picks += idx[:n]
    ss = ss.loc[picks]

    rr = verdicts(OUT / "comparisons_ruler.jsonl")
    rr = rr[rr.period.isin(["RP1", "RP2"])].copy()
    rr["period"] = rr.period.str[1:]
    rr["kind"] = "show-senator"
    rr["dz"] = [abs(posr.get((p, a), np.nan) - posr.get((p, b), np.nan)) for p, a, b in zip(rr.period, rr.show_first, rr.show_second)]
    rr = rr.dropna(subset=["dz"]); rr["tercile"] = ""
    idx = rr.index.tolist(); rng.shuffle(idx); rr = rr.loc[idx[:N_RULER]]

    df = pd.concat([ss, rr], ignore_index=True)
    order = list(df.index); rng.shuffle(order); df = df.loc[order].reset_index(drop=True)
    df["id"] = [f"h{i:03d}" for i in range(len(df))]
    df["first_shown_as_A"] = [rng.random() < 0.5 for _ in range(len(df))]
    br = {}
    for l in open(OUT / "breakdowns.jsonl"):
        d = json.loads(l); br[d["chunk_id"]] = d["positions"]
    pairs = []
    for r in df.itertuples():
        a, b = (r.chunk_first, r.chunk_second) if r.first_shown_as_A else (r.chunk_second, r.chunk_first)
        pairs.append({"id": r.id, "period": LABEL[r.period], "A": text.loc[a, "text"], "B": text.loc[b, "text"],
                      "posA": br.get(a, ""), "posB": br.get(b, "")})   # the extracted positions the LLM judge saw
    HUM.mkdir(parents=True, exist_ok=True)
    (HUM / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=0))
    df["llm_A_right"] = np.where(df.llm == "undecided", "undecided", np.where((df.llm == "first") == df.first_shown_as_A, "A", "B"))
    df["name_first"] = df.chunk_first.map(text.show_name); df["name_second"] = df.chunk_second.map(text.show_name)
    df.to_csv(HUM / "pairs_key.csv", index=False)
    print(f"{len(df)} pairs -> {HUM}/pairs.json; kinds {df.kind.value_counts().to_dict()}; LLM {df.llm.value_counts().to_dict()}; "
          f"median words A {np.median([len(p['A'].split()) for p in pairs]):.0f}")


if __name__ == "__main__":
    main()
