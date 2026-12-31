"""Map MFTE's tagged tokens for the host-only text back to the diarization segments, so monologue rates come from the
same tagging pass as the host-only rates.

MFTE writes one token per line ("word_TAG [semantic tags]") in text order and drops paragraph breaks. The host text
of an episode is its host segments joined by spaces, cut into pieces p0, p1, ... at sentence ends (stage_rebuild.py).
Reading the pieces in order gives the tokens in segment order; walking a character pointer through the segments'
whitespace-free, lower-cased text assigns each token to a segment. MFTE lower-cases some sentence-initial tokens and
occasionally normalises a character, so the walk is tolerant: a token that does not match at the pointer is searched
for within the next 60 characters (skipping ahead if found) and otherwise charged to the current segment.

Per episode the script writes the MFTE totals (Words, VIMP, PP2 from counts_raw.csv, exactly as mfte_address.py
uses them) and, for monologue windows of 15, 30 and 60 s, the token-level word, VIMP and PP2 counts inside monologue
segments. A per-episode check compares the token-level VIMP/PP2 totals with counts_raw.

    .venv/bin/python step6_register/rebuild/align_host_tags.py            -> data/output/rebuild/host_episode_counts.csv
"""
import glob, json, re, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REB = ROOT / "data/output/rebuild"
MF = REB / "mfte_host"
WINDOWS = (15, 30, 60)
WORD = re.compile(r"[A-Za-z0-9]")
CLASSES = ["ACT", "COMM", "MENTAL", "CAUSE", "OCCUR", "EXIST", "ASPECT", "DOAUX"]   # Biber (2006) verb classes as mfte_imperative_classes.py reads them
CLS_ALL = CLASSES + ["NONE"]


QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


SEGDIR = REB / "host_segment_tags"


def norm(s):
    return re.sub(r"\s+", "", s).lower().translate(QUOTES)


def lcp(a, b):
    n = min(len(a), len(b)); k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return k


def tokens_of(piece_files):
    for f in piece_files:
        with open(f, errors="ignore") as fh:
            for line in fh:
                p = line.split()
                if not p:
                    continue
                tok = p[0]
                if "_" in tok:
                    w, tag = tok.rsplit("_", 1)
                else:
                    w, tag = tok, ""
                cls = next((x for x in p[1:] if x in CLASSES), "NONE") if tag == "VIMP" else ""
                yield w, tag, cls


def align_episode(args):
    show, ep, segs, files = args
    segn = [norm(s["t"]) for s in segs]
    nseg = len(segs)
    counts = [[0, 0, 0] for _ in segs]   # words, VIMP, PP2 per segment
    cls_counts = [dict.fromkeys(CLS_ALL + ["youknow", "lets"], 0) for _ in segs]
    prev_pp2 = False
    i, pos = 0, 0                        # current segment, char pointer inside it
    skipped = 0
    toks = list(tokens_of(files))
    tn = [norm(w) for w, _, _ in toks]
    for idx, (w, tag, cls) in enumerate(toks):
        wn = tn[idx]
        while i < nseg and pos >= len(segn[i]):   # advance past exhausted segments
            i += 1; pos = 0
        if i >= nseg:
            i = nseg - 1
        if wn:
            seg = segn[i]
            if seg.startswith(wn, pos):
                pos += len(wn)
            else:
                l = lcp(wn, seg[pos: pos + len(wn)])
                if l >= 3 and l >= len(wn) - 3:            # tokenizer re-split a word ("you're" -> "your" + "'re"): consume the shared prefix
                    pos += l
                elif len(wn) >= 4:                           # MFTE dropped or changed something: look ahead, confirmed by the next word token
                    nxt = next((tn[k] for k in range(idx + 1, min(idx + 4, len(toks))) if WORD.search(toks[k][0])), "")
                    found = False
                    for j in (i, i + 1):
                        if j >= nseg:
                            break
                        start = pos if j == i else 0
                        k = segn[j].find(wn, start, start + 80)
                        while k >= 0 and nxt and lcp(nxt, segn[j][k + len(wn): k + len(wn) + len(nxt)]) < min(3, len(nxt)):
                            k = segn[j].find(wn, k + 1, start + 80)
                        if k >= 0:
                            i, pos, found = j, k + len(wn), True
                            break
                    if not found:
                        skipped += 1
                else:
                    skipped += 1
        if WORD.search(w):
            counts[i][0] += 1
        if tag == "VIMP":
            counts[i][1] += 1; cls_counts[i][cls] += 1
            if w.lower() == "let":
                cls_counts[i]["lets"] += 1
        elif tag == "PP2":
            counts[i][2] += 1
        if prev_pp2 and w.lower() == "know":
            cls_counts[i]["youknow"] += 1
        prev_pp2 = tag == "PP2"
    rec = dict(show_id=show, episode_id=ep, tok_words=sum(c[0] for c in counts), tok_vimp=sum(c[1] for c in counts), tok_pp2=sum(c[2] for c in counts), tok_skipped=skipped)
    for k in CLS_ALL + ["youknow", "lets"]:
        rec[f"host_{k}"] = sum(c[k] for c in cls_counts)
    for wdw in WINDOWS:
        m = [c for c, s in zip(counts, segs) if s[f"m{wdw}"]]
        rec[f"mono{wdw}_tok_words"] = sum(c[0] for c in m); rec[f"mono{wdw}_vimp"] = sum(c[1] for c in m); rec[f"mono{wdw}_pp2"] = sum(c[2] for c in m)
        if wdw == 30:
            mc = [c for c, s in zip(cls_counts, segs) if s["m30"]]
            for k in CLS_ALL + ["youknow", "lets"]:
                rec[f"mono30_{k}"] = sum(c[k] for c in mc)
    rec["_segs"] = [[s.get("s"), s.get("e"), c[0], c[1], c[2]] for s, c in zip(segs, counts)]   # per-segment counts, written per show by align_show
    return rec


def align_show(job):
    """align every episode of one show and write its per-segment tag counts (start, end, words, VIMP, PP2) to host_segment_tags/<show>.jsonl"""
    show, eps = job
    SEGDIR.mkdir(exist_ok=True)
    recs = []
    with open(SEGDIR / f"{show}.jsonl", "w") as fh:
        for ep, segs, files in eps:
            rec = align_episode((show, ep, segs, files))
            fh.write(json.dumps({"episode_id": ep, "segs": rec.pop("_segs")}) + "\n")
            recs.append(rec)
    return recs


def main():
    t0 = time.time()
    # MFTE totals per episode from the shard statistics (the rule of mfte_address.py)
    frames = [pd.read_csv(f, usecols=["Filename", "Words", "VIMP", "PP2"]) for f in sorted(glob.glob(str(MF / "shard*_MFTE/Statistics/counts_raw.csv")))]
    if not frames:
        sys.exit("no statistics yet")
    P = pd.concat(frames, ignore_index=True); parts = P.Filename.str.split("__", n=2)
    P["show_id"] = parts.str[0]; P["episode_id"] = parts.str[1]
    E = P.groupby(["show_id", "episode_id"], as_index=False)[["Words", "VIMP", "PP2"]].sum()
    print(f"{len(E):,} episodes with MFTE statistics", flush=True)
    # tagged piece files per episode, in piece order
    files = defaultdict(list)
    for f in glob.glob(str(MF / "shard*_MFTE/MFTE_Tagged/*.txt")):
        name = Path(f).name[:-4]; s, e, pk = name.split("__"); files[(s, e)].append((int(pk[1:]), f))
    jobs = []
    for sf in sorted((REB / "host_segments").glob("*.jsonl")):
        eps = []
        for line in open(sf):
            d = json.loads(line); key = (sf.stem, d["episode_id"])
            if key in files:
                eps.append((d["episode_id"], d["segs"], [f for _, f in sorted(files[key])]))
        if eps:
            jobs.append((sf.stem, eps))
    jobs.sort(key=lambda j: -len(j[1]))   # largest shows first for load balance
    print(f"{sum(len(j[1]) for j in jobs):,} episodes in {len(jobs)} shows to align", flush=True)
    with Pool(12) as pool:
        rows = [r for recs in pool.imap_unordered(align_show, jobs) for r in recs]
    A = pd.DataFrame(rows).merge(E, on=["show_id", "episode_id"], how="left")
    A.to_csv(REB / "host_episode_counts.csv", index=False)
    ok = (A.tok_vimp == A.VIMP) & (A.tok_pp2 == A.PP2)
    print(f"written {len(A):,} episodes in {time.time()-t0:.0f}s; token totals equal counts_raw for {ok.mean():.1%}; "
          f"median skipped tokens per episode {A.tok_skipped.median():.0f} ({(A.tok_skipped / A.tok_words.clip(lower=1)).median():.2%} of tokens); "
          f"token words / MFTE Words median ratio {(A.tok_words / A.Words.clip(lower=1)).median():.3f}", flush=True)


if __name__ == "__main__":
    main()
