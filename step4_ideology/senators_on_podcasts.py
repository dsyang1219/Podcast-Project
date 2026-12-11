#!/usr/bin/env python3
"""Ruler senators who appear on the podcasts.

`inventory`: find episodes where a ruler senator (SEN:* rows of positions_full.csv) appears as a guest. Two channels:
  (a) the episode title names the senator ("Sen. Cruz", "Senator Elizabeth Warren", "Ted Cruz");
  (b) the diarized transcript introduces the senator near the start of a non-host speaker's first long turn
      ("Senator Warren, thanks for joining", "joined by Senator ...", "welcome ... Senator ...").
For each hit the episode's guest speakers (episode_speakers.csv) are listed; when exactly one non-host speaker has
>= GUEST_MIN share, that speaker is taken to be the senator. Output: data/output/pairwise/full/senator_guest_episodes.csv
(show_id, episode_id, title, pub_date, bioguide, senator, party, nominate, channel, speaker, speaker_share, n_guests, speaker_words,
 n_scored_guest_passages, guest_opening). Plus a per-senator summary printed and written to results/senators_on_podcasts.md.

    .venv/bin/python step4_ideology/senators_on_podcasts.py inventory [--workers 16]
"""
import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data/output/pairwise/full"
DIAR = ROOT / "data/diarization"
SPK = ROOT / "data/output/diarization/episode_speakers.csv"
EPT = ROOT / "data/output/corpus_episode_table.csv"
OUT = FULL / "senator_guest_episodes.csv"
GUEST_MIN = 0.10
REGULAR_SHARE = 0.20
COHOSTS = {"C001098": ["ben ferguson"]}  # co-hosts the host table does not name: Ferguson re-airs Verdict on his own feeds
INTRO = re.compile(r"(joined by|joining (us|me)|welcome|thanks for (joining|being|coming)|thank you for (joining|being|coming)|my guest|our guest|with us|here with|sat down with|talk(ed|ing)? (to|with)|interview)", re.I)


def ruler_senators() -> pd.DataFrame:
    W = pd.read_csv(FULL / "positions_full.csv", dtype={"show_id": str})
    ids = set(W[W.show_id.str.startswith("SEN:")].show_id)
    A = pd.read_csv(ROOT / "data/output/pairwise/anchors.csv", dtype=str).drop_duplicates("show_id")
    A = A[A.show_id.isin(ids)].copy()
    rows = []
    for r in A.itertuples():
        m = re.match(r"Sen\. ([A-Z'\- ]+), ([^()]+?)(?: \(([^)]+)\))?(?:, (?:Jr|Sr|III|II)\.?)? \(([DRI])-([A-Z]{2})\)", r.show_name)
        assert m, r.show_name
        last = m.group(1).title(); first = m.group(2).split()[0]; nick = m.group(3)
        rows.append(dict(bioguide=r.show_id.split(":")[1], show_id=r.show_id, last=last, first=first, nick=nick, party=r.party, state=r.state, nominate=float(r.nominate_dim1)))
    S = pd.DataFrame(rows)
    # patterns: "Sen(ator). Last", "First Last", "Nick Last", common diminutives of the first name
    def pats(r):
        firsts = {r.first} | ({r.nick} if isinstance(r.nick, str) else set()) | set(NICKS.get(r.first, []))
        if r.last == "Kennedy":
            firsts = set()  # "John Kennedy" is mostly JFK; keep "Senator Kennedy" only
        p = [rf"sen(?:ator|\.)?\s+{re.escape(r.last)}"] + [rf"{re.escape(f)}\s+{re.escape(r.last)}" for f in sorted(firsts)]
        return "(?:" + "|".join(p) + ")"
    S["pat_src"] = [pats(r) for r in S.itertuples()]
    S["pat"] = [re.compile(rf"\b{x}\b", re.I) for x in S.pat_src]
    return S


NICKS = {"Michael": ["Mike"], "Bernard": ["Bernie"], "Christopher": ["Chris"], "Patrick": ["Pat"], "Joseph": ["Joe"], "Richard": ["Dick", "Rick", "Rich"],
         "Benjamin": ["Ben"], "Joshua": ["Josh"], "Daniel": ["Dan"], "James": ["Jim"], "Ronald": ["Ron"], "Charles": ["Chuck", "Charlie"], "Thomas": ["Tom"],
         "Robert": ["Bob", "Rob"], "Edward": ["Ed"], "William": ["Bill"], "Steven": ["Steve"], "Patricia": ["Patty"], "Deborah": ["Debbie", "Deb"],
         "Jacklyn": ["Jacky"], "Randal": ["Rand"], "Timothy": ["Tim"], "Margaret": ["Maggie"], "Jonathan": ["Jon"], "Jeffrey": ["Jeff"], "Jerry": ["Gerald"],
         "Gerald": ["Jerry"], "Kirsten": [], "Cory": [], "Martin": ["Marty"], "Mazie": [], "Catherine": ["Cathy"], "Gary": [], "Sheldon": [], "Lindsey": [], "Angus": []}


def combined_regex(S: pd.DataFrame) -> re.Pattern:
    return re.compile("|".join(rf"(?P<b{b}>\b{x}\b)" for b, x in zip(S.bioguide, S.pat_src)), re.I)


_RX = None
GREET = re.compile(r"(welcome|thanks?(?: so much| very much)? for (?:joining|being|coming|taking|making|doing)|thank you(?: so much| very much)? for (?:joining|being|coming|taking|making|doing)|"
                   r"good to (?:see|have|talk)|great to (?:see|have|talk)|nice to (?:see|have|talk)|pleasure to (?:have|see|talk)|honou?r to have|joins? (?:us|me)|joining (?:us|me)|"
                   r"is here|is with (?:us|me)|with (?:us|me) (?:now|today)|sat down with|sits? down with|my guest|our guest|conversation with|spoke with|speaking with|talk(?:ed|ing)? (?:to|with))", re.I)
WIN_BEFORE, WIN_AFTER = 150.0, 240.0


def _init(src):
    global _RX
    _RX = re.compile(src, re.I)


FP = re.compile(r"\b(my colleagues?|my (?:bill|legislation|amendment|office|staff|state|constituents|caucus|committee)|i (?:voted|introduced|sponsored|cosponsored|co-sponsored|chair|serve on|sit on)|"
                r"on the (?:senate )?floor|in the senate|my fellow senators|our caucus|the judiciary committee|markup|cloture|my republican colleagues|my democratic colleagues)\b", re.I)
ADJ = 70  # characters: the greeting must sit this close to the senator's name


def scan_episode(job):
    """For each guest-sized non-host speaker, test whether a ruler senator is named by someone else within the window
    around that speaker's first substantial turn, with a greeting phrase within ADJ characters of the name. Also counts
    first-person senatorial markers in the speaker's own first 2,000 words. One row per (episode, speaker, senator)."""
    show_id, episode_id, guests, host_spk = job
    f = DIAR / show_id / f"{episode_id}.json"
    if not f.exists():
        return []
    segs = json.load(open(f))["segments"]
    out = []
    for g in guests:
        first = next((s["start"] for s in segs if s["speaker"] == g and len(s.get("text", "")) > 120), None)
        if first is None:
            continue
        win = [s for s in segs if first - WIN_BEFORE <= s["start"] <= first + WIN_AFTER and s["speaker"] != g]
        if not win:
            continue
        text = " ".join(s.get("text", "") for s in win)
        names = {}
        for m in _RX.finditer(text):
            d = names.setdefault(m.lastgroup[1:], dict(n_named=0, greet=0))
            d["n_named"] += 1
            if not d["greet"] and GREET.search(text[max(0, m.start() - ADJ): m.end() + ADJ]):
                d["greet"] = 1
        if not names:
            continue
        gwords = " ".join(s.get("text", "") for s in segs if s["speaker"] == g and s["start"] >= first)
        gtext = gwords[:300]
        fp = len(FP.findall(" ".join(gwords.split()[:2000])))
        for bio, d in names.items():
            out.append(dict(show_id=show_id, episode_id=episode_id, speaker=g, bioguide=bio, n_named=d["n_named"], greet=d["greet"], fp_markers=fp, first_turn=first, guest_opening=gtext))
    return out


def cmd_inventory(args):
    S = ruler_senators()
    print(f"{len(S)} ruler senators")
    E = pd.read_csv(EPT, dtype=str, usecols=["show_id", "episode_id", "title", "pub_date", "n_words"])
    sp = pd.read_csv(SPK, dtype={"show_id": str, "episode_id": str})
    aligned = sp[sp.aligned == 1]
    # channel (a): titles
    title_hits = []
    for r in S.itertuples():
        m = E[E.title.fillna("").str.contains(r.pat)]
        for e in m.itertuples():
            title_hits.append(dict(show_id=e.show_id, episode_id=e.episode_id, bioguide=r.bioguide, channel="title"))
    T = pd.DataFrame(title_hits)
    print(f"title channel: {len(T)} episode-senator pairs, {T.episode_id.nunique()} episodes, {T.bioguide.nunique()} senators")
    # channel (b): transcripts of aligned episodes, speaker-level test
    g = aligned[(aligned.role != "host") & (aligned.share >= GUEST_MIN)]
    guests = g.groupby("episode_id").speaker.apply(list)
    hosts = aligned[aligned.role == "host"].groupby("episode_id").speaker.first()
    cand = g[["show_id", "episode_id"]].drop_duplicates()
    print(f"transcript channel: scanning {len(cand):,} aligned episodes with a guest-sized non-host voice")
    scan_file = FULL / "senator_speaker_scan.csv"
    if args.reuse_scan and scan_file.exists():
        H = pd.read_csv(scan_file, dtype={"show_id": str, "episode_id": str, "speaker": str, "bioguide": str})
        print(f"reusing {scan_file.name}")
    else:
        if args.narrow and scan_file.exists():
            prev = pd.read_csv(scan_file, dtype=str, usecols=["episode_id"]).episode_id
            keep = set(prev) | set(T.episode_id)
            cand = cand[cand.episode_id.isin(keep)]
            print(f"narrowed to {len(cand):,} episodes that produced a hit in the earlier scan or a title hit")
        jobs = [(r.show_id, r.episode_id, guests[r.episode_id], hosts.get(r.episode_id)) for r in cand.itertuples()]
        hits = []
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(combined_regex(S).pattern,)) as ex:
            for i, out in enumerate(ex.map(scan_episode, jobs, chunksize=32)):
                hits.extend(out)
                if i % 10000 == 0:
                    print(f"  {i}/{len(jobs)}", flush=True)
        H = pd.DataFrame(hits)
        H.to_csv(scan_file, index=False)
    print(f"speaker-level hits: {len(H)} (episode, speaker, senator) rows; with greeting: {int(H.greet.sum())}")
    B = H[H.greet == 1][["show_id", "episode_id", "speaker", "bioguide", "guest_opening", "fp_markers"]].assign(channel="transcript")
    # title channel: the title must present the senator as the guest ("with Sen. X", "X joins", "interview with X", "(w/ X)"), and the
    # episode must have exactly one guest-sized voice unless the transcript scan already tied a speaker to the senator
    T = T.merge(E[["episode_id", "title"]], on="episode_id", how="left").merge(S[["bioguide", "pat_src"]], on="bioguide")
    def title_as_guest(t, src):
        return bool(re.search(rf"(?:\bwith\b|\bw/|\bft\.?|\bfeat(?:uring|\.)?|interview(?:s|ing)?(?: with)?|conversation with|talks? (?:to|with)|sits? down with|\bq ?& ?a with|\bguest:?)\W+(?:\w+\W+){0,3}?{src}|"
                             rf"{src}\W+(?:\w+\W+){0,2}?(?:joins|interview|on the show|talks|in conversation)", str(t), re.I))
    T = T[[title_as_guest(t, src) for t, src in zip(T.title, T.pat_src)]].drop(columns=["title", "pat_src"])
    T = T.merge(B[["episode_id", "bioguide", "speaker", "guest_opening", "fp_markers"]], on=["episode_id", "bioguide"], how="left")
    one = guests[guests.map(len) == 1].map(lambda x: x[0])
    T["speaker"] = T.speaker.fillna(T.episode_id.map(one))
    fpm = H.drop_duplicates(["episode_id", "speaker"]).set_index(["episode_id", "speaker"]).fp_markers
    T["fp_markers"] = T.fp_markers.fillna(pd.Series([fpm.get((e, sp), np.nan) for e, sp in zip(T.episode_id, T.speaker)], index=T.index))
    print(f"title channel after requiring a guest structure in the title: {len(T)} pairs")
    C = pd.concat([T, B], ignore_index=True).drop_duplicates(["episode_id", "bioguide"], keep="first")
    C = C.merge(E[["episode_id", "title", "pub_date", "n_words"]], on="episode_id", how="left").merge(S[["bioguide", "last", "first", "party", "nominate"]], on="bioguide")
    # the senator's own show (host) is not a guest appearance
    C["senator"] = C["first"] + " " + C["last"]
    nm_show = pd.read_csv(FULL / "passages.csv", dtype=str, usecols=["show_id", "show_name"]).drop_duplicates("show_id").set_index("show_id").show_name
    sh = pd.read_csv(ROOT / "data/output/diarization/show_hosts.csv", dtype=str).set_index("show_id").host_names_known.fillna("")
    C["host_is_senator"] = [int(r.last.lower() in sh.get(r.show_id, "").lower()) for r in C.itertuples()]
    n_own = int(C.host_is_senator.sum())
    C = C[C.host_is_senator == 0].drop(columns="host_is_senator")
    print(f"{n_own} pairs dropped because the senator hosts that show")
    # a senator identified in more than REGULAR_SHARE of a show's aligned episodes is a co-host or a re-aired own show, not a guest
    n_ep_show = aligned.groupby("show_id").episode_id.nunique()
    per = C.groupby(["show_id", "bioguide"]).episode_id.nunique()
    reg = {k for k, v in per.items() if v >= 5 and v / n_ep_show.get(k[0], np.inf) > REGULAR_SHARE}
    # shows hosted by a senator's own co-host (Verdict's Ben Ferguson re-airs Cruz on his other feeds)
    hn = pd.read_csv(ROOT / "data/output/diarization/show_hosts.csv", dtype=str).set_index("show_id").host_names_known.fillna("")
    for r in S.itertuples():
        own = [sid for sid, names in hn.items() if r.last.lower() in names.lower()]
        cohosts = {n.strip().lower() for sid in own for n in hn[sid].split(";") if n.strip() and r.last.lower() not in n.lower()} | set(COHOSTS.get(r.bioguide, []))
        if cohosts:
            reg |= {(sid, r.bioguide) for sid, names in hn.items() if any(c in names.lower() for c in cohosts) and sid not in own}
    C["regular"] = [int((a, b) in reg) for a, b in zip(C.show_id, C.bioguide)]
    print(f"{int(C.regular.sum())} pairs dropped as regular/co-host relationships: " + "; ".join(f"{S.set_index('bioguide').loc[b, 'last']} on {nm_show.get(a, a)}" for a, b in sorted(reg) if ((C.show_id == a) & (C.bioguide == b)).any()))
    C = C[C.regular == 0].drop(columns="regular")
    C["tier"] = np.where(C.fp_markers.fillna(0) >= 1, "A", "B")
    share = aligned.set_index(["episode_id", "speaker"]).share
    C["speaker_share"] = [share.get((e, sp), np.nan) for e, sp in zip(C.episode_id, C.speaker)]
    C["n_guests"] = C.episode_id.map(guests.map(len)).fillna(0).astype(int)
    PR = pd.read_csv(FULL / "passage_roles.csv", dtype=str)
    scored_guest = PR[PR.role == "guest"].groupby("episode_id").size()
    C["n_scored_guest_passages"] = C.episode_id.map(scored_guest).fillna(0).astype(int)
    C["n_words"] = pd.to_numeric(C.n_words, errors="coerce")
    C["speaker_words"] = (C.n_words * C.speaker_share).round()
    C["show"] = C.show_id.map(nm_show)
    C = C.sort_values(["senator", "pub_date"])
    C.to_csv(OUT, index=False)
    # summary
    C["show"] = C.show_id.map(nm_show)
    ok = C[C.speaker.notna()]
    summ = C.groupby(["senator", "party", "nominate"]).agg(episodes=("episode_id", "nunique"), shows=("show_id", "nunique"), one_guest=("speaker", lambda s: s.notna().sum()),
                                                            words=("speaker_words", "sum"), scored=("n_scored_guest_passages", "sum"), fp=("tier", lambda x: (x == "A").mean()),
                                                            tierA=("tier", lambda x: int((x == "A").sum()))).reset_index().sort_values("tierA", ascending=False)
    lines = ["# Ruler senators appearing as podcast guests (inventory, no model calls)", "",
             f"Channels: episode title names the senator ({len(T)} pairs), or the diarized transcript names the senator within {WIN_BEFORE:.0f} s before to {WIN_AFTER:.0f} s after a guest-sized speaker's first long turn, said by someone other than that speaker, with a greeting phrase in the same window ({len(B)} pairs). "
             f"Combined: {len(C)} episode-senator pairs, {C.episode_id.nunique()} episodes, {C.show_id.nunique()} shows, {C.senator.nunique()} of {len(S)} ruler senators. "
             f"'identified' = a specific speaker is tied to the senator (the greeted speaker, or the only guest-sized voice in a title hit): {len(ok)} episodes, {ok.speaker_words.sum():,.0f} words. "
             f"'scored' = that episode's guest passages already in the pairwise run. Tier A = the identified speaker's own first 2,000 words contain at least one first-person Senate marker (my colleagues, I voted, my bill, on the floor, in the Senate...); tier B = greeting adjacency only. "
             f"Senators identified in more than {REGULAR_SHARE:.0%} of a show's episodes (at least 5) are treated as co-hosts or re-aired own shows and excluded.", "",
             "| senator | party | NOMINATE | episodes | tier A (first-person Senate markers) | shows | words (identified) | already scored guest passages |", "|---|---|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        lines.append(f"| {r.senator} | {r.party} | {r.nominate:+.2f} | {r.episodes} | {r.tierA} | {r.shows} | {r.words:,.0f} | {r.scored} |")
    lines += ["", "Shows hosting the most ruler senators:", ""]
    for s, n in C.groupby("show").senator.nunique().sort_values(ascending=False).head(15).items():
        lines.append(f"- {s}: {n} senators, {C[C.show == s].episode_id.nunique()} episodes")
    for tier in ["A", "B"]:
        q = ok[ok.tier == tier]
        lines += ["", f"Random sample of tier {tier} identifications ({len(q)} episodes; show | senator | channel | first-person markers | guest's opening words):", ""]
        for r in q.sample(min(20, len(q)), random_state=2).itertuples():
            lines.append(f"- {r.show} | {r.senator} | {r.channel} | fp {r.fp_markers:.0f} | {str(r.guest_opening)[:200]}")
    (ROOT / "results/senators_on_podcasts.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print(f"wrote {OUT} and results/senators_on_podcasts.md")


# ---------------------------------------------------------------- verify: a model reads the introduction and the speaker's words
VER = FULL / "senator_guest_verified.csv"
SYSTEM_V = ("You decide whether a speaker in a podcast transcript is a particular United States senator. You see (1) what the other speakers say "
            "around the moment this speaker first talks at length, and (2) samples of what the speaker says. Answer yes only if the speaker is clearly the named senator "
            "(introduced or addressed by name or title and responding, or speaking unmistakably as that senator about their own votes, bills, state or Senate work). "
            "Answer no if the speaker is someone else (a journalist, another guest, a host, a narrator, a different politician) or if the senator is only being talked about. "
            "Answer unsure if the evidence is thin. Transcripts are automatic and may misspell names.")


def _samples(segs, speaker, first, n_words=220):
    g = [x for x in segs if x["speaker"] == speaker and x["start"] >= first]
    words = " ".join(x.get("text", "") for x in g).split()
    if not words:
        return ""
    cuts = [0, len(words) // 3, (2 * len(words)) // 3]
    return "\n...\n".join(" ".join(words[c:c + n_words]) for c in cuts if c < len(words))


def _intro(segs, speaker, first, rx, span=1200):
    win = [x for x in segs if first - WIN_BEFORE <= x["start"] <= first + WIN_AFTER and x["speaker"] != speaker]
    text = " ".join(f"[{x['speaker']}] {x.get('text', '')}" for x in win)
    m = rx.search(text)
    c = m.start() if m else len(text) // 2
    return text[max(0, c - span // 2): c + span // 2]


def cmd_verify(args):
    sys.path.insert(0, str(ROOT / "step4_ideology"))
    import pairwise_scale as ps
    from concurrent.futures import ThreadPoolExecutor
    S = ruler_senators().set_index("bioguide")
    C = pd.read_csv(OUT, dtype={"show_id": str, "episode_id": str, "speaker": str, "bioguide": str})
    C = C[C.speaker.notna()].copy()
    done = pd.read_csv(VER, dtype=str) if VER.exists() and not args.fresh else pd.DataFrame(columns=["episode_id", "bioguide"])
    todo = C.merge(done[["episode_id", "bioguide"]].assign(_d=1), on=["episode_id", "bioguide"], how="left")
    todo = todo[todo._d.isna()].drop(columns="_d")
    if args.limit:
        todo = todo.sample(min(args.limit, len(todo)), random_state=0)
    print(f"{len(C)} identified rows; {len(done)} already verified; {len(todo)} to do")
    cl = ps.client(); schema = ps.jschema("verdict", {"is_senator": {"type": "string", "enum": ["yes", "no", "unsure"]}, "evidence": {"type": "string"}})
    cache = {}

    def one(r):
        key = (r.show_id, r.episode_id)
        if key not in cache:
            cache[key] = json.load(open(DIAR / r.show_id / f"{r.episode_id}.json"))["segments"]
        segs = cache[key]
        first = next((x["start"] for x in segs if x["speaker"] == r.speaker and len(x.get("text", "")) > 120), None)
        if first is None:
            return dict(episode_id=r.episode_id, bioguide=r.bioguide, is_senator="unsure", evidence="no long turn")
        sen = S.loc[r.bioguide]
        rx = re.compile(rf"\b{sen.pat_src}\b", re.I)
        prompt = (f"Show: {r.show}\nEpisode: {r.title}\nSenator in question: {sen['first']} {sen['last']} ({sen.party}-{sen.state})\n\n"
                  f"What other speakers say around this speaker's first long turn (speaker labels in brackets; the speaker in question is {r.speaker}):\n{_intro(segs, r.speaker, first, rx)}\n\n"
                  f"Samples of what {r.speaker} says, from the start, a third in, and two thirds in:\n{_samples(segs, r.speaker, first)}\n\n"
                  f"Is {r.speaker} Senator {sen['first']} {sen['last']}?")
        out = ps.ask(cl, SYSTEM_V, prompt, schema, 120) or {"is_senator": "unsure", "evidence": "call failed"}
        return dict(episode_id=r.episode_id, bioguide=r.bioguide, **out)

    rows = []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, out in enumerate(ex.map(one, list(todo.itertuples()))):
            rows.append(out)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}  ${ps.cost():.2f}", flush=True)
    V = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if len(done) else pd.DataFrame(rows)
    V.to_csv(VER, index=False)
    M = C.merge(V, on=["episode_id", "bioguide"])
    print(f"verdicts: {M.is_senator.value_counts().to_dict()}; by tier: {M.groupby('tier').is_senator.value_counts().unstack().to_dict()}; cost ${ps.cost():.2f}")
    yes = M[M.is_senator == "yes"]
    summ = yes.groupby(["senator", "party", "nominate"]).agg(episodes=("episode_id", "nunique"), shows=("show_id", "nunique"), words=("speaker_words", "sum")).reset_index().sort_values("episodes", ascending=False)
    print(summ.head(40).to_string(index=False))
    print(f"wrote {VER}")


# ---------------------------------------------------------------- passages: cut the verified senators' own speech into passages and add them to the pairwise pool
N_PER_SENATOR, PW_MIN, PW_MAX = 40, 120, 220
PURITY_MIN = 0.75
SEN_MATCHUPS, SEN_ANCHOR_MATCHUPS = 20, 20


def cut_passages(segs, speaker, first):
    """Contiguous runs of the speaker's words after their first long turn, cut into PW_MIN..PW_MAX-word passages."""
    out, buf, pur = [], [], []
    def flush():
        if len(buf) >= PW_MIN:
            out.append((" ".join(buf), float(np.nanmean(pur)) if pur else np.nan))
        buf.clear(); pur.clear()
    for x in segs:
        if x["start"] < first:
            continue
        if x["speaker"] != speaker:
            flush(); continue
        w = x.get("text", "").split()
        for t in w:
            buf.append(t)
            if len(buf) >= PW_MAX:
                pur.append(x.get("purity", np.nan)); flush()
        pur.append(x.get("purity", np.nan))
    flush()
    return out


def cmd_passages(args):
    S = ruler_senators().set_index("bioguide")
    C = pd.read_csv(OUT, dtype={"show_id": str, "episode_id": str, "speaker": str, "bioguide": str})
    V = pd.read_csv(VER, dtype=str)
    yes = C.merge(V, on=["episode_id", "bioguide"]); yes = yes[yes.is_senator == "yes"]
    rng = np.random.default_rng(7)
    P = pd.read_csv(FULL / "passages.csv", dtype=str)
    have = set(P.chunk_id); rows = []
    for bio, g in yes.groupby("bioguide"):
        cands = []   # (episode, show, k, text, purity, pub_date)
        for r in g.itertuples():
            segs = json.load(open(DIAR / r.show_id / f"{r.episode_id}.json"))["segments"]
            first = next((x["start"] for x in segs if x["speaker"] == r.speaker and len(x.get("text", "")) > 120), None)
            if first is None:
                continue
            ps_ = [x for x in cut_passages(segs, r.speaker, first) if not (x[1] < PURITY_MIN)]   # drop passages where another voice leaks in
            idx = rng.permutation(len(ps_))
            cands.append([(r.episode_id, r.show_id, int(k), ps_[k][0], ps_[k][1], str(r.pub_date)[:10]) for k in idx])
        # round-robin across episodes so one long interview does not dominate
        picked = []
        while len(picked) < N_PER_SENATOR and any(cands):
            for lst in cands:
                if lst and len(picked) < N_PER_SENATOR:
                    picked.append(lst.pop())
        name = f"{S.loc[bio, 'first']} {S.loc[bio, 'last']}"
        for ep, sid, k, text, pur, date in picked:
            cid = f"senpod_{bio}_{ep}_{k}"
            if cid in have:
                continue
            rows.append(dict(period=date[:4], show_id=f"SENPOD:{bio}", show_name=f"Sen. {name} (podcast guest)", chunk_id=cid, episode_id=ep, pub_date=date, label7="", text=text))
    new = pd.DataFrame(rows)
    new = new[new.period.isin([str(y) for y in range(2018, 2027)])]
    P2 = pd.concat([P, new], ignore_index=True); P2.to_csv(FULL / "passages.csv", index=False)
    print(f"added {len(new)} senator-guest passages for {new.show_id.nunique()} senators (median {new.groupby('show_id').size().median():.0f} each; "
          f"{new.groupby('show_id').episode_id.nunique().median():.0f} episodes each); passages.csv now {len(P2):,} rows")


def cmd_compare_sen(args):
    """Run the standard planner with smaller matchup counts: existing show-years are complete below the old counts, so only the senator entities get new matchups."""
    import pairwise_full as pf, pairwise_issue as pi, score_ideology
    pf.configure(); pi.MATCHUPS = SEN_MATCHUPS; pi.ANCHOR_MATCHUPS = SEN_ANCHOR_MATCHUPS
    pi.cmd_compare(args)


# ---------------------------------------------------------------- fit: each verified senator as an entity on the ruler, from already-scored passages
MIN_J = 16


def cmd_fit(args):
    sys.path.insert(0, str(ROOT / "step4_ideology"))
    import pairwise_scale as ps
    from pairwise_full import thin_show_years
    from scipy.stats import spearmanr, pearsonr
    S = ruler_senators().set_index("bioguide")
    C = pd.read_csv(OUT, dtype={"show_id": str, "episode_id": str, "speaker": str, "bioguide": str})
    V = pd.read_csv(VER, dtype=str)
    M = C.merge(V, on=["episode_id", "bioguide"]); yes = M[M.is_senator == "yes"]
    print(f"{len(yes)} verified (episode, speaker, senator) rows, {yes.bioguide.nunique()} senators")
    PR = pd.read_csv(FULL / "passage_roles.csv", dtype=str)
    PR = PR[PR.located == "1"].copy(); PR["top_speaker_share"] = pd.to_numeric(PR.top_speaker_share)
    key = {(e, sp): b for e, sp, b in zip(yes.episode_id, yes.speaker, yes.bioguide)}
    PR["senpod"] = [key.get((e, sp)) if share >= 0.8 else None for e, sp, share in zip(PR.episode_id, PR.top_speaker, PR.top_speaker_share)]
    sp_chunks = PR[PR.senpod.notna()]
    print(f"{len(sp_chunks)} already-scored passages are a verified senator speaking (>= 80% of the passage): {sp_chunks.senpod.nunique()} senators")
    role = dict(zip(PR.chunk_id, PR.role)); senpod = dict(zip(sp_chunks.chunk_id, sp_chunks.senpod))
    comp = pd.DataFrame([json.loads(l) for l in open(FULL / "comparisons.jsonl")])
    comp["period"] = comp.period.str.replace(r"^R(\d{4})$", r"\1", regex=True)
    thin = thin_show_years()
    comp = comp[~(pd.Series(list(zip(comp.period, comp.show_a))).isin(thin).values | pd.Series(list(zip(comp.period, comp.show_b))).isin(thin).values)]
    def lab(show, chunk):
        if show.startswith(("SEN:", "SENPOD:")):
            return show
        if chunk in senpod:
            return f"SENPOD:{senpod[chunk]}"
        r = role.get(chunk, "unlocated")
        return f"{show}:{r}" if r in ("host", "guest") else None
    comp["ent_a"] = [lab(s, c) for s, c in zip(comp.show_a, comp.chunk_a)]; comp["ent_b"] = [lab(s, c) for s, c in zip(comp.show_b, comp.chunk_b)]
    c = comp.dropna(subset=["ent_a", "ent_b"]).copy()
    c = c.assign(show_a=c.ent_a, show_b=c.ent_b, period="all")
    counts = pd.concat([c.show_a, c.show_b]).value_counts()
    drop = set(counts[counts < MIN_J].index) - set(x for x in counts.index if x.startswith("SEN:"))
    c = c[~(c.show_a.isin(drop) | c.show_b.isin(drop))]
    print(f"{len(c):,} comparisons; {sum(1 for x in counts.index if x.startswith('SENPOD:') and x not in drop)} senator-podcast entities with >= {MIN_J} judgments")
    dfa = ps.fit_period(c, "all", n_boot=args.boot)
    A = dfa[dfa.show_id.str.startswith("SEN:")].copy(); A["nominate"] = [S.nominate.get(x.split(":")[1], np.nan) for x in A.show_id]; A = A.dropna(subset=["nominate"])
    b, a = np.polyfit(A.nominate, A.theta, 1); dfa["nominate_scale"] = (dfa.theta - a) / b; dfa["se_nominate"] = dfa.se / b
    dfa.to_csv(FULL / "positions_senpod.csv", index=False)
    P = dfa[dfa.show_id.str.startswith("SENPOD:")].copy(); P["bioguide"] = P.show_id.str.split(":").str[1]
    F = dfa[dfa.show_id.str.startswith("SEN:")].set_index(dfa[dfa.show_id.str.startswith("SEN:")].show_id.str.split(":").str[1])
    P["floor"] = P.bioguide.map(F.nominate_scale); P["floor_se"] = P.bioguide.map(F.se_nominate)
    P["roll"] = P.bioguide.map(S.nominate); P["party"] = P.bioguide.map(S.party); P["name"] = [f"{S.loc[b, 'first']} {S.loc[b, 'last']}" for b in P.bioguide]
    used = pd.concat([c[["show_a", "chunk_a"]].set_axis(["ent", "chunk"], axis=1), c[["show_b", "chunk_b"]].set_axis(["ent", "chunk"], axis=1)]).drop_duplicates()
    used = used[used.ent.str.startswith("SENPOD:")]; used["bio"] = used.ent.str.split(":").str[1]
    pas = pd.read_csv(FULL / "passages.csv", dtype=str).set_index("chunk_id")
    used["episode_id"] = used.chunk.map(pas.episode_id); used["show_id"] = used.chunk.map(pas.show_id)
    ep_of_chunk = dict(zip(PR.chunk_id, PR.episode_id)); used["episode_id"] = used.episode_id.fillna(used.chunk.map(ep_of_chunk))
    show_of_ep = dict(zip(C.episode_id, C.show_id)); used["show_id"] = used.episode_id.map(show_of_ep)
    P["n_passages"] = P.bioguide.map(used.groupby("bio").chunk.nunique()); P["n_episodes"] = P.bioguide.map(used.groupby("bio").episode_id.nunique())
    P["n_shows"] = P.bioguide.map(used.groupby("bio").show_id.nunique())
    P["gap_floor"] = P.nominate_scale - P.floor; P["gap_roll"] = P.nominate_scale - P.roll
    P = P.sort_values("roll")
    P.to_csv(FULL / "senators_podcast_vs_floor.csv", index=False)
    rel = 1 - P.se.median() ** 2 / P.theta.var()
    lines = ["", "## Podcast speech versus floor speech, same ruler", "",
             f"Each verified senator becomes an entity SENPOD:<bioguide> built from passages cut from the senator's own verified guest speech (up to {N_PER_SENATOR} per senator, round-robin across episodes; {SEN_MATCHUPS} show + {SEN_ANCHOR_MATCHUPS} ruler matchups per senator-year, both orderings) plus any already-scored show passage that the diarization attributes to that senator (>= 80% of the words), "
             f"fitted pooled over 2018-2026 together with every show's host and guest entities and the 91 floor-speech anchors; entities need >= {MIN_J} judgments. {len(P)} senators qualify "
             f"({int(P.n_passages.sum())} passages, median {P.n_passages.median():.0f} per senator, median SE {P.se_nominate.median():.2f}; reliability across senators {rel:.2f}).", "",
             f"- Podcast position vs roll-call DW-NOMINATE: Pearson {pearsonr(P.nominate_scale, P.roll).statistic:.2f}, Spearman {spearmanr(P.nominate_scale, P.roll).statistic:.2f}.",
             f"- Floor-speech position vs roll-call, same senators: Pearson {pearsonr(P.floor, P.roll).statistic:.2f}, Spearman {spearmanr(P.floor, P.roll).statistic:.2f}.",
             f"- Podcast vs floor speech: Pearson {pearsonr(P.nominate_scale, P.floor).statistic:.2f}.",
             f"- Mean |podcast - roll-call| {P.gap_roll.abs().mean():.2f} vs mean |floor - roll-call| {(P.floor - P.roll).abs().mean():.2f}.",
             f"- Is podcast speech further from the centre than floor speech? mean |podcast| {P.nominate_scale.abs().mean():.2f} vs mean |floor| {P.floor.abs().mean():.2f}; "
             f"signed podcast - floor: Republicans {P[P.party == 'R'].gap_floor.mean():+.2f} (n {(P.party == 'R').sum()}), Democrats {P[P.party != 'R'].gap_floor.mean():+.2f} (n {(P.party != 'R').sum()}); "
             f"{(P.nominate_scale.abs() > P.floor.abs()).mean():.0%} of senators read more extreme on podcasts than on the floor.", "",
             "| senator | party | roll-call | floor speech (SE) | podcast (SE) | podcast - floor | passages / episodes / shows |", "|---|---|---|---|---|---|---|"]
    for r in P.itertuples():
        lines.append(f"| {r.name} | {r.party} | {r.roll:+.2f} | {r.floor:+.2f} ({r.floor_se:.2f}) | {r.nominate_scale:+.2f} ({r.se_nominate:.2f}) | {r.gap_floor:+.2f} | {int(r.n_passages)} / {int(r.n_episodes)} / {int(r.n_shows)} |")
    md = ROOT / "results/senators_on_podcasts.md"
    txt = md.read_text(); cut = txt.find("\n## Podcast speech versus floor speech")
    md.write_text((txt[:cut] if cut > 0 else txt) + "\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inventory"); i.add_argument("--workers", type=int, default=16); i.add_argument("--reuse-scan", action="store_true"); i.add_argument("--narrow", action="store_true")
    v = sub.add_parser("verify"); v.add_argument("--workers", type=int, default=12); v.add_argument("--limit", type=int, default=0); v.add_argument("--fresh", action="store_true")
    f = sub.add_parser("fit"); f.add_argument("--boot", type=int, default=100)
    sub.add_parser("passages")
    cs = sub.add_parser("compare"); cs.add_argument("--workers", type=int, default=12); cs.add_argument("--tpm", type=float, default=1_000_000); cs.add_argument("--tokens-per-call", type=float, default=320); cs.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "step4_ideology"))
    {"inventory": cmd_inventory, "verify": cmd_verify, "fit": cmd_fit, "passages": cmd_passages, "compare": cmd_compare_sen}[args.cmd](args)


if __name__ == "__main__":
    main()
