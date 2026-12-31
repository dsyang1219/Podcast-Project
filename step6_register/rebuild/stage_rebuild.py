"""Stage text for the full-corpus MFTE rebuild (December 2026). Nothing here touches the September outputs.

Two staging sets, each in the layout run_mfte_corpus.sh / mfte_supervise.sh expect (<OUT>/shard<i>/<show>__<episode>__p<k>.txt):

  --full   whole transcripts (data/transcripts/) of every episode in data/output/corpus_episode_table.csv that the
           September run did not tag                                   -> data/output/rebuild/mfte_full/
  --host   host-only speech of every aligned episode with a found host  -> data/output/rebuild/mfte_host/
           (episode_hosts.csv: host_status == host_found, aligned == 1; this excludes the rotating-presenter feeds
           (no_fixed_host) and guest-hosted episodes (host_absent) as step4_diarize defines them). Segments assigned to
           an identified host voice (episode_speakers.csv is_host == 1) with purity >= 0.8, in order, joined by spaces,
           exactly as identify_hosts.py --write-host-text builds data/transcripts_host/.

Pieces are cut at sentence ends into <= MAX_WORDS words (stage_mfte_corpus.py's rule) and dealt round-robin into
SHARDS folders. For the host set a segment index is also written, data/output/rebuild/host_segments/<show>.jsonl
(one line per episode: the host segments in order with text, timing and whether the segment is a monologue stretch at
15 / 30 / 60 s, i.e. no non-host voice speaks within that window before or after it, from the diarization turns),
so that the tagged tokens can be mapped back to segments (align_host_tags.py) and monologue rates computed from the
same tagging pass. data/output/rebuild/host_episode_index.csv summarises each episode (host words, monologue words).

    .venv/bin/python step6_register/rebuild/stage_rebuild.py --full --host
"""
import argparse, glob, json, os, re, sys, time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REB = ROOT / "data/output/rebuild"
SENT_END = re.compile(r"(?<=[.!?])\s+")
WINDOWS = (15, 30, 60)


def pieces_of(text, max_words):
    words = text.split()
    if not words:
        return []
    out, cur, cur_n = [], [], 0
    for sent in SENT_END.split(text):
        sw = len(sent.split())
        if cur_n + sw > max_words and cur:
            out.append(" ".join(cur)); cur, cur_n = [], 0
        cur.append(sent); cur_n += sw
    if cur:
        out.append(" ".join(cur))
    return out


def write_pieces(out, shards, show, ep, text, k0, max_words):
    n = 0
    for j, p in enumerate(pieces_of(text, max_words)):
        (out / f"shard{(k0 + n) % shards}" / f"{show}__{ep}__p{j}.txt").write_text(p)
        n += 1
    return n


# ------------------------------------------------------------------ whole transcripts not tagged in September
def stage_full(a):
    T = pd.read_csv(ROOT / "data/output/corpus_episode_table.csv", usecols=["show_id", "episode_id"], dtype=str)
    tagged = set()
    for f in glob.glob(str(ROOT / "data/output/mfte_corpus/shard*_MFTE/Statistics/counts_raw.csv")):
        p = pd.read_csv(f, usecols=["Filename"]).Filename.str.split("__", n=2)
        tagged |= set(zip(p.str[0], p.str[1]))
    todo = [(s, e) for s, e in zip(T.show_id, T.episode_id) if (s, e) not in tagged]
    out = REB / "mfte_full"
    for i in range(a.shards):
        (out / f"shard{i}").mkdir(parents=True, exist_ok=True)
    k = n_words = 0
    for s, e in todo:
        fs = glob.glob(str(ROOT / f"data/transcripts/{s}/{e}_*.txt")) or glob.glob(str(ROOT / f"data/transcripts/{s}/{e}.txt"))
        if not fs:
            continue
        text = Path(fs[0]).read_text(errors="replace"); n_words += len(text.split())
        k += write_pieces(out, a.shards, s, e, text, k, a.max_words)
    (out / "staged.ok").write_text(f"{len(todo)} transcripts, {k} pieces, {n_words} words\n")
    print(f"full: {len(todo)} untagged transcripts -> {k} pieces ({n_words/1e6:.0f}M words) in {a.shards} shards", flush=True)


# ------------------------------------------------------------------ host-only speech with a segment index
def host_episode(args):
    show, ep, hosts, max_words = args
    f = ROOT / f"data/diarization/{show}/{ep}.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    p = d.get("provenance", {})   # identify_hosts.is_aligned: the provenance flag if present, else duration agreement within 0.5 s
    aligned = bool(p["aligned"]) if "aligned" in p else (p.get("transcript_duration") is not None and abs(float(d["duration"]) - float(p["transcript_duration"])) <= 0.5)
    if not aligned:
        return None
    other = [(t["start"], t["end"]) for t in d["turns"] if t["speaker"] not in hosts]
    segs = []
    for s in d["segments"]:
        if s.get("speaker") in hosts and s.get("purity", 0) >= 0.8 and s.get("text", "").strip():
            st, en = s["start"], s["end"]
            flags = {w: not any(os_ < en + w and oe > st - w for os_, oe in other) for w in WINDOWS}
            segs.append(dict(t=s["text"].strip(), s=st, e=en, **{f"m{w}": int(flags[w]) for w in WINDOWS}))
    if not segs:
        return None
    text = " ".join(x["t"] for x in segs)
    nw = [len(x["t"].split()) for x in segs]
    rec = dict(show_id=show, episode_id=ep, host_segments=len(segs), host_words=sum(nw),
               host_seconds=round(sum(x["e"] - x["s"] for x in segs), 1),
               **{f"mono{w}_words": sum(n for n, x in zip(nw, segs) if x[f"m{w}"]) for w in WINDOWS},
               **{f"mono{w}_segments": sum(x[f"m{w}"] for x in segs) for w in WINDOWS})
    return rec, pieces_of(text, max_words), segs


def stage_host(a):
    H = pd.read_csv(ROOT / "data/output/diarization/episode_hosts.csv", dtype=str)
    H = H[(H.host_status == "host_found") & (H.aligned == "1") & (H.show_fixed_host == "1")]
    S = pd.read_csv(ROOT / "data/output/diarization/episode_speakers.csv", dtype=str, usecols=["show_id", "episode_id", "speaker", "is_host"])
    S = S[S.is_host == "1"]
    hosts = S.groupby(["show_id", "episode_id"]).speaker.agg(frozenset).to_dict()
    jobs = [(s, e, hosts.get((s, e), frozenset()), a.max_words) for s, e in zip(H.show_id, H.episode_id) if hosts.get((s, e))]
    print(f"host: {len(jobs):,} aligned host_found episodes in {H.show_id.nunique()} shows", flush=True)
    out = REB / "mfte_host"; seg_dir = REB / "host_segments"; seg_dir.mkdir(parents=True, exist_ok=True)
    for i in range(a.shards):
        (out / f"shard{i}").mkdir(parents=True, exist_ok=True)
    rows, k, handles = [], 0, {}
    with Pool(a.procs) as pool:
        for res in pool.imap(host_episode, jobs, chunksize=50):
            if res is None:
                continue
            rec, pieces, segs = res
            for j, p in enumerate(pieces):
                (out / f"shard{k % a.shards}" / f"{rec['show_id']}__{rec['episode_id']}__p{j}.txt").write_text(p); k += 1
            rec["pieces"] = len(pieces); rows.append(rec)
            h = handles.get(rec["show_id"])
            if h is None:
                h = handles[rec["show_id"]] = open(seg_dir / f"{rec['show_id']}.jsonl", "w")
            h.write(json.dumps({"episode_id": rec["episode_id"], "segs": segs}) + "\n")
            if len(rows) % 5000 == 0:
                print(f"  {len(rows):,} episodes staged", flush=True)
    for h in handles.values():
        h.close()
    E = pd.DataFrame(rows); E.to_csv(REB / "host_episode_index.csv", index=False)
    (out / "staged.ok").write_text(f"{len(E)} episodes, {k} pieces, {E.host_words.sum()} words\n")
    print(f"host: {len(E):,} episodes -> {k:,} pieces ({E.host_words.sum()/1e6:.0f}M host words); monologue share of host words at 30 s "
          f"{E.mono30_words.sum()/E.host_words.sum():.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true"); ap.add_argument("--host", action="store_true")
    ap.add_argument("--shards", type=int, default=4); ap.add_argument("--max-words", type=int, default=3000); ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    REB.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.host:
        stage_host(a); print(f"host staging {time.time()-t0:.0f}s", flush=True)
    t1 = time.time()
    if a.full:
        stage_full(a); print(f"full staging {time.time()-t1:.0f}s", flush=True)
