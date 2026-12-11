#!/usr/bin/env python3
"""Host versus guest on the pairwise scale.

Step 1, `tag`: give every show passage of the full-corpus pairwise run (data/output/pairwise/full/passages.csv)
the share of its words spoken by the show's host, by locating the passage text inside the episode's diarized
segments (data/diarization/<show>/<episode>.json; speaker roles from data/output/diarization/episode_speakers.csv).
No model calls. Output: data/output/pairwise/full/passage_roles.csv with
    chunk_id, episode_id, show_id, located, n_words, host_share, regular_share, guest_share, mean_purity, role, top_speaker, top_speaker_share
where role = host (host_share >= 0.8), guest (host_share <= 0.2, speaker is a guest or regular), else mixed;
episodes without aligned diarization get located = 0. Location is exact first (first and last 8 words), then
tolerant: the passage's word 4-grams vote for an offset into the episode word stream and the best offset is
accepted when at least MIN_FRAC of the 4-grams agree with it (within a slack of 10% of the passage length),
which recovers passages cut from the original transcript whose diarized segments carry the re-transcription.
`match` = exact | fuzzy, `match_frac` = share of 4-grams supporting the match (1.0 for exact).

    .venv/bin/python step4_ideology/pairwise_roles.py tag [--workers 8]
"""
import argparse
import json
import os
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
OUT = FULL / "passage_roles.csv"
HOST_MIN, GUEST_MAX = 0.8, 0.2


def norm(s: str) -> list[str]:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).split()


def find(hay: list[str], needle: list[str], start: int = 0) -> int:
    n = len(needle)
    if n == 0:
        return -1
    first = needle[0]
    j = start
    while True:
        try:
            j = hay.index(first, j)
        except ValueError:
            return -1
        if hay[j:j + n] == needle:
            return j
        j += 1


K, MIN_FRAC = 4, 0.5


def fuzzy_find(hay: list[str], needle: list[str]):
    """Return (start, end_exclusive, frac) of the best offset-consistent window, or None."""
    if len(needle) < K or len(hay) < K:
        return None
    index: dict[tuple, list[int]] = {}
    for p in range(len(hay) - K + 1):
        index.setdefault(tuple(hay[p:p + K]), []).append(p)
    grams = [(i, tuple(needle[i:i + K])) for i in range(len(needle) - K + 1)]
    votes: dict[int, int] = {}
    hits = []
    for i, g in grams:
        for p in index.get(g, ()):
            votes[p - i] = votes.get(p - i, 0) + 1
            hits.append((p - i, i, p))
    if not votes:
        return None
    slack = max(3, len(needle) // 10)
    best_off, best_n = None, 0
    for off in votes:
        n = sum(v for o, v in votes.items() if abs(o - off) <= slack)
        if n > best_n:
            best_off, best_n = off, n
    # count distinct passage grams supported (a gram may hit several positions)
    sup = {i for o, i, p in hits if abs(o - best_off) <= slack}
    frac = len(sup) / len(grams)
    if frac < MIN_FRAC:
        return None
    pos = [p for o, i, p in hits if abs(o - best_off) <= slack]
    return min(pos), max(pos) + K, frac


def tag_episode(job: tuple) -> list[dict]:
    show_id, episode_id, rows, roles = job
    f = DIAR / show_id / f"{episode_id}.json"
    out = []
    if not f.exists():
        return [dict(chunk_id=c, episode_id=episode_id, show_id=show_id, located=0) for c, _ in rows]
    segs = json.load(open(f))["segments"]
    words, seg_ix = [], []
    for i, s in enumerate(segs):
        w = norm(s.get("text", ""))
        words.extend(w); seg_ix.extend([i] * len(w))
    for chunk_id, text in rows:
        pw = norm(text)
        rec = dict(chunk_id=chunk_id, episode_id=episode_id, show_id=show_id, located=0, n_words=len(pw))
        k = min(8, len(pw))
        a = find(words, pw[:k])
        if a >= 0:
            b = find(words, pw[-k:], a)
            if b < 0 or b - a > 3 * len(pw):
                b = -1
        else:
            b = -1
        span = None
        if a >= 0 and b >= 0:
            span = range(a, b + k); rec.update(match="exact", match_frac=1.0)
        else:
            fz = fuzzy_find(words, pw)
            if fz is not None:
                span = range(fz[0], fz[1]); rec.update(match="fuzzy", match_frac=round(fz[2], 3))
        if span is not None:
            n = len(span)
            share = {"host": 0, "regular": 0, "guest": 0}
            spk_n: dict = {}
            pur = []
            for j in span:
                s = segs[seg_ix[j]]
                share[roles.get(s.get("speaker"), "guest")] += 1
                spk_n[s.get("speaker")] = spk_n.get(s.get("speaker"), 0) + 1
                pur.append(s.get("purity", np.nan))
            top = max(spk_n, key=spk_n.get)
            rec.update(located=1, host_share=share["host"] / n, regular_share=share["regular"] / n, guest_share=share["guest"] / n,
                       mean_purity=float(np.nanmean(pur)) if pur else np.nan, top_speaker=top, top_speaker_share=spk_n[top] / n)
            hs = rec["host_share"]
            rec["role"] = "host" if hs >= HOST_MIN else ("guest" if hs <= GUEST_MAX else "mixed")
        out.append(rec)
    return out


def cmd_tag(args) -> None:
    P = pd.read_csv(FULL / "passages.csv", dtype=str)
    P = P[~P.show_id.str.startswith("SEN:")]
    sp = pd.read_csv(SPK, dtype={"show_id": str, "episode_id": str})
    aligned = set(sp[sp.aligned == 1].episode_id)
    role_map = {}
    for (eid), g in sp.groupby("episode_id"):
        role_map[eid] = dict(zip(g.speaker, g.role))
    jobs = []
    for (show_id, episode_id), g in P.groupby(["show_id", "episode_id"]):
        if episode_id in aligned:
            jobs.append((show_id, episode_id, list(zip(g.chunk_id, g.text)), role_map.get(episode_id, {})))
    unaligned = P[~P.episode_id.isin(aligned)]
    print(f"{len(P)} passages, {P.episode_id.nunique()} episodes; {len(jobs)} episodes with aligned diarization, {len(unaligned)} passages without")
    recs = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, out in enumerate(ex.map(tag_episode, jobs, chunksize=64)):
            recs.extend(out)
            if i % 5000 == 0:
                print(f"  {i}/{len(jobs)} episodes", flush=True)
    R = pd.DataFrame(recs)
    R = pd.concat([R, unaligned[["chunk_id", "episode_id", "show_id"]].assign(located=0)], ignore_index=True)
    R.to_csv(OUT, index=False)
    loc = R[R.located == 1]
    print(f"located {len(loc)} of {len(R)} ({len(loc) / len(R):.1%}); match: {loc.match.value_counts().to_dict()}; roles: {loc.role.value_counts().to_dict()}")
    fz = loc[loc.match == "fuzzy"]
    if len(fz):
        print(f"fuzzy match_frac quantiles: {fz.match_frac.quantile([.1, .25, .5, .75, .9]).round(2).to_dict()}")
    print(f"host share quantiles: {loc.host_share.quantile([.1, .25, .5, .75, .9]).round(2).to_dict()}")
    print(f"wrote {OUT}")




# ---------------------------------------------------------------- step 2: refit with existing verdicts
PERIODS3 = {"2018-2021": (2018, 2021), "2022-2024": (2022, 2024), "2025-2026": (2025, 2026), "all": (2018, 2026)}
MIN_JUDGMENTS = 16
MIN_ENT_EPISODES = 3  # a host or guest entity must draw on at least this many episodes (one interview is one person, not the show's guests)
MAX_SE, MAX_ABS = 0.5, 1.6  # drop role entities whose position is degenerate (few, one-sided judgments)


def relabelled_comparisons() -> pd.DataFrame:
    from pairwise_full import MIN_EPISODES, thin_show_years
    R = pd.read_csv(OUT, dtype=str)
    role = dict(zip(R.chunk_id, R.role.fillna("unlocated")))
    episode = dict(zip(R.chunk_id, R.episode_id))
    comp = pd.DataFrame([json.loads(l) for l in open(FULL / "comparisons.jsonl")])
    comp = comp[~(comp.show_a.str.startswith("SENPOD:") | comp.show_b.str.startswith("SENPOD:"))]
    comp["period"] = comp.period.str.replace(r"^R(\d{4})$", r"\1", regex=True)
    thin = thin_show_years()
    comp = comp[~(pd.Series(list(zip(comp.period, comp.show_a))).isin(thin).values | pd.Series(list(zip(comp.period, comp.show_b))).isin(thin).values)]
    comp["ep_a"] = comp.chunk_a.map(episode); comp["ep_b"] = comp.chunk_b.map(episode)
    def lab(show, chunk):
        if show.startswith("SEN:"):
            return show
        r = role.get(chunk, "unlocated")
        return f"{show}:{r}" if r in ("host", "guest") else None
    comp["ent_a"] = [lab(s, c) for s, c in zip(comp.show_a, comp.chunk_a)]
    comp["ent_b"] = [lab(s, c) for s, c in zip(comp.show_b, comp.chunk_b)]
    kept = comp.dropna(subset=["ent_a", "ent_b"]).copy()
    kept["year"] = pd.to_numeric(kept.period, errors="coerce")
    return kept


def fit_roles(kept: pd.DataFrame, label: str, y1: int, y2: int, n_boot: int, nom) -> pd.DataFrame:
    import pairwise_scale as ps
    rr = kept[kept.period == "R"]
    c = pd.concat([kept[(kept.year >= y1) & (kept.year <= y2)], rr], ignore_index=True)
    c = c.assign(show_a=c.ent_a, show_b=c.ent_b, period=label)
    counts = pd.concat([c.show_a, c.show_b]).value_counts()
    ent_ep = pd.concat([c[["show_a", "ep_a"]].set_axis(["ent", "ep"], axis=1), c[["show_b", "ep_b"]].set_axis(["ent", "ep"], axis=1)])
    ent_ep = ent_ep[~ent_ep.ent.str.startswith("SEN:")].dropna()
    n_eps = ent_ep.groupby("ent").ep.nunique()
    top_share = ent_ep.groupby("ent").ep.agg(lambda e: e.value_counts(normalize=True).iloc[0])
    thin = set(counts[counts < MIN_JUDGMENTS].index) - set(s for s in counts.index if s.startswith("SEN:"))
    thin |= set(n_eps[n_eps < MIN_ENT_EPISODES].index)
    c = c[~(c.show_a.isin(thin) | c.show_b.isin(thin))]
    dfa = ps.fit_period(c, label, n_boot=n_boot)
    dfa["n_episodes"] = dfa.show_id.map(n_eps); dfa["top_episode_share"] = dfa.show_id.map(top_share).round(3)
    A = dfa[dfa.show_id.str.startswith("SEN:")].copy()
    A["nominate"] = [float(nom.nominate_dim1.get(("P1", s), np.nan)) for s in A.show_id]
    A = A.dropna(subset=["nominate"])
    b, a = np.polyfit(A.nominate, A.theta, 1)
    dfa["nominate_scale"] = (dfa.theta - a) / b; dfa["se_nominate"] = dfa.se / b
    dfa["window"] = label
    from scipy.stats import spearmanr
    dfa.attrs["senators_rho"] = spearmanr(A.theta, A.nominate).statistic
    dfa.attrs["n_comparisons"] = int((~c.show_a.str.startswith("SEN:")).sum())
    return dfa


def cmd_fit(args) -> None:
    sys.path.insert(0, str(ROOT / "step4_ideology"))
    import pairwise_scale as ps
    from scipy.stats import spearmanr
    nom = pd.read_csv(ps.ANCHORS, dtype=str).drop_duplicates(["period", "show_id"]).set_index(["period", "show_id"])
    kept = relabelled_comparisons()
    print(f"{len(kept):,} comparisons kept after relabelling (host/guest on both show sides)")
    whole = pd.read_csv(FULL / "positions_full.csv", dtype={"show_id": str})
    whole = whole[(whole.variant == "main") & ~whole.show_id.str.startswith("SEN:")]
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    nm = pd.read_csv(FULL / "passages.csv", dtype=str, usecols=["show_id", "show_name"]).drop_duplicates("show_id").set_index("show_id").show_name
    windows = list(PERIODS3.items()) + ([(str(y), (y, y)) for y in range(2018, 2027)] if args.yearly else [])
    fits, lines = [], ["# Host versus guest on the pairwise scale (existing verdicts, no new model calls)", ""]
    lines += [f"Passages tagged by host word share from the diarized segments: {OUT.name}. Role = host (share >= {HOST_MIN}), guest (<= {GUEST_MAX}, guests and regulars), mixed otherwise. "
              f"Comparisons whose show passages are both host or guest are kept ({len(kept):,} of 171,680), after dropping show-years built from fewer than 3 episodes as in the whole-show fit; each show becomes two entities, show:host and show:guest, fitted on the same 91-senator ruler. Entities with fewer than {MIN_JUDGMENTS} judgments or fewer than {MIN_ENT_EPISODES} episodes are dropped.", ""]
    for label, (y1, y2) in windows:
        dfa = fit_roles(kept, label, y1, y2, args.boot, nom)
        fits.append(dfa)
        d = dfa[~dfa.show_id.str.startswith("SEN:")].copy()
        d["show"] = d.show_id.str.rsplit(":", n=1).str[0]; d["role"] = d.show_id.str.rsplit(":", n=1).str[1]
        wide_ = d.pivot(index="show", columns="role", values="nominate_scale")
        wse = d.pivot(index="show", columns="role", values="se_nominate")
        both = wide_.dropna(subset=["host", "guest"]).copy()
        both["gap"] = both.host - both.guest; both["lean"] = both.index.map(so.lean).fillna("U")
        both["gap_se"] = np.sqrt(wse.loc[both.index, "host"] ** 2 + wse.loc[both.index, "guest"] ** 2)
        degen = (wse.loc[both.index, ["host", "guest"]].max(axis=1) > MAX_SE) | (both[["host", "guest"]].abs().max(axis=1) > MAX_ABS)
        n_degen = int(degen.sum()); both = both[~degen]
        rel = 1 - d.se.median() ** 2 / d.theta.var()
        w = whole[(whole.period >= y1) & (whole.period <= y2)].groupby("show_id").nominate_scale.mean()
        lines += [f"## {label}", "",
                  f"- {dfa.attrs['n_comparisons']:,} show comparisons; {int((d.role == 'host').sum())} host and {int((d.role == 'guest').sum())} guest entities; {len(both)} shows with both after dropping {n_degen} with a degenerate role position (SE > {MAX_SE} or |position| > {MAX_ABS}); reliability {rel:.2f}; senators vs NOMINATE rho {dfa.attrs['senators_rho']:.2f}.",
                  f"- Host minus guest, NOMINATE units: mean {both.gap.mean():+.3f} (SE of mean {both.gap.std() / np.sqrt(len(both)):.3f}), median {both.gap.median():+.3f}; "
                  f"liberal shows {both[both.lean == 'L'].gap.mean():+.3f} (n {(both.lean == 'L').sum()}), conservative shows {both[both.lean == 'R'].gap.mean():+.3f} (n {(both.lean == 'R').sum()}).",
                  f"- |host| minus |guest| (distance from the Senate midpoint): mean {(both.host.abs() - both.guest.abs()).mean():+.3f}; shows whose host is further out than their guests: {(both.host.abs() > both.guest.abs()).mean():.0%}.",
                  f"- Shows with gap more than 2 SE from zero: {(both.gap.abs() > 2 * both.gap_se).mean():.0%} ({(both.gap > 2 * both.gap_se).sum()} host right of guests, {(both.gap < -2 * both.gap_se).sum()} host left).",
                  f"- Host vs whole-show position: Spearman {spearmanr(both.host, both.index.map(w)).statistic:.2f}; guest vs whole-show: {spearmanr(both.guest, both.index.map(w)).statistic:.2f}; host vs guest: {spearmanr(both.host, both.guest).statistic:.2f}.", ""]
        if label == "all":
            ne = d.pivot(index="show", columns="role", values="n_episodes"); ts = d.pivot(index="show", columns="role", values="top_episode_share")
            top = both.assign(name=both.index.map(nm), g_eps=ne.loc[both.index, "guest"], g_top=ts.loc[both.index, "guest"]).sort_values("gap")
            fmt = lambda r: f"- {r.name}: host {r.host:+.2f}, guests {r.guest:+.2f}, gap {r.gap:+.2f} (SE {r.gap_se:.2f}; guest passages from {int(r.g_eps)} episodes, largest {r.g_top:.0%})"
            lines += ["Largest host-left-of-guests gaps:", ""] + [fmt(r) for r in top.head(8).itertuples()] + [""]
            lines += ["Largest host-right-of-guests gaps:", ""] + [fmt(r) for r in top.tail(8)[::-1].itertuples()] + [""]
            lines += ["Caveats on the guest entities. A guest position is whoever was not the host: co-hosts labelled as recurring voices, interviewees, and in a few cases a substitute reader. "
                      "Letters from an American is the clear case: its guest passages are President Biden (one 2022 interview, which was also that show-year's only episode and is now dropped), Antony Blinken, and Michael Moss reading Richardson's own letters while she travelled in 2025, so the remaining guest position is partly her text in another voice. "
                      "Entities drawing on fewer than 3 episodes are dropped; the episode counts above show how concentrated the rest are.", ""]
            cruz = d[d.show.map(nm).fillna("").str.contains("Ted Cruz")]
            sen = dfa[dfa.show_id == "SEN:C001098"]
            if len(cruz) and len(sen):
                lines += ["Ted Cruz, same ruler: " + "; ".join(f"Verdict {r.role} {r.nominate_scale:+.2f} (SE {r.se_nominate:.2f})" for r in cruz.itertuples()) + f"; Senate floor {sen.nominate_scale.iloc[0]:+.2f} (SE {sen.se_nominate.iloc[0]:.2f}); roll-call DW-NOMINATE +0.78.", ""]
    allf = pd.concat(fits); allf.to_csv(FULL / "positions_roles.csv", index=False)
    (ROOT / "results/pairwise_roles.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tag"); t.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("fit"); f.add_argument("--boot", type=int, default=100); f.add_argument("--yearly", action="store_true")
    args = ap.parse_args()
    {"tag": cmd_tag, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
