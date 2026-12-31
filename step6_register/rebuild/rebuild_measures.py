"""Three address measures per episode and show from the rebuilt tagging (Part 1b of the December 2026 rebuild).

  full       all speech, every episode: September counts (data/output/mfte_corpus) + the December pass on the rest
  host       host-only speech (aligned episodes with an identified host voice, purity >= 0.8)
  monologue  the host-only subset in monologue stretches at 30 s (15 s and 60 s as sensitivity)

The logic is mfte_address.py's: VIMP and PP2 per 10,000 words per episode, episodes >= 500 words, show means weighted
by episode words, each rate z-scored against the SAME 194-show reference scale as the paper (the mean and population SD
of the frozen step7_audience/inputs/mfte_show_scores.csv over the 194 reference shows), averaged into mfte_z. Nothing
frozen is rewritten; outputs go to step7_audience/inputs/rebuild/.

    .venv/bin/python step6_register/rebuild/rebuild_measures.py
"""
import argparse, glob, json, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REB = ROOT / "data/output/rebuild"
OUT = ROOT / "step7_audience/inputs/rebuild"; OUT.mkdir(parents=True, exist_ok=True)
REF = pd.read_csv(ROOT / "data/output/dirz_reference_scale.csv", dtype={"show_id": str}).show_id.tolist()
FROZEN = pd.read_csv(ROOT / "step7_audience/inputs/mfte_show_scores.csv", dtype={"show_id": str})
T = pd.read_csv(ROOT / "data/output/corpus_episode_table.csv", usecols=["show_id", "episode_id", "pub_date", "n_words"], dtype={"show_id": str, "episode_id": str})
FRAME = set(pd.read_csv(ROOT / "data/output/corpus.csv", dtype=str).collection_id) if (ROOT / "data/output/corpus.csv").exists() else set()
SCALE = {c: (FROZEN.loc[FROZEN.show_id.isin(REF), c].mean(), FROZEN.loc[FROZEN.show_id.isin(REF), c].std(ddof=0)) for c in ("vimp", "pp2")}
HOSTS = pd.read_csv(ROOT / "data/output/diarization/episode_hosts.csv", dtype={"show_id": str, "episode_id": str})[["show_id", "episode_id", "host_share"]]


MIN_EPISODES, MIN_WORDS = 10, 25_000   # per-show floor for the host-only and monologue measures (28 Dec 2026; the all-speech measure keeps the frozen rule)


def counts_from(folder):
    fr = [pd.read_csv(f, usecols=["Filename", "Words", "VIMP", "PP2"]) for f in sorted(glob.glob(str(folder / "shard*_MFTE/Statistics/counts_raw.csv")))]
    P = pd.concat(fr, ignore_index=True); parts = P.Filename.str.split("__", n=2)
    P["show_id"] = parts.str[0]; P["episode_id"] = parts.str[1]
    return P.groupby(["show_id", "episode_id"], as_index=False)[["Words", "VIMP", "PP2"]].sum()


def score(E, name, extra_show_cols=None):
    """E: show_id, episode_id, words, VIMP, PP2 (+ optional columns). Writes episode and show files, returns the show table."""
    E = E[E.words >= 500].copy()
    E["vimp"] = 1e4 * E.VIMP / E.words; E["pp2"] = 1e4 * E.PP2 / E.words
    E = E.merge(T[["show_id", "episode_id", "pub_date"]], on=["show_id", "episode_id"], how="left")
    E.to_csv(OUT / f"mfte_episode_rates_{name}.csv", index=False)
    g = E.groupby("show_id")
    S = pd.DataFrame({"vimp": g.apply(lambda d: np.average(d.vimp, weights=d.words), include_groups=False),
                      "pp2": g.apply(lambda d: np.average(d.pp2, weights=d.words), include_groups=False),
                      "episodes": g.size(), "words": g.words.sum()}).reset_index()
    if extra_show_cols is not None:
        S = S.merge(extra_show_cols, on="show_id", how="left")
    if name != "full":   # host-based measures: a show needs at least MIN_EPISODES episodes and MIN_WORDS words of the measured speech
        drop = S[(S.episodes < MIN_EPISODES) | (S.words < MIN_WORDS)]
        if len(drop):
            print(f"{name:10s} coverage floor ({MIN_EPISODES} episodes, {MIN_WORDS//1000}k words) drops {len(drop)} shows ({drop.show_id.isin(REF).sum()} reference): " + ", ".join(f"{r.show_id} ({r.episodes} ep, {r.words/1e3:.0f}k)" for r in drop.itertuples()), flush=True)
        S = S[(S.episodes >= MIN_EPISODES) & (S.words >= MIN_WORDS)].copy()
    for c in ("vimp", "pp2"):
        mu, sd = SCALE[c]; S[c + "_z"] = (S[c] - mu) / sd
    S["mfte_z"] = S[["vimp_z", "pp2_z"]].mean(axis=1)
    S["reference_show"] = S.show_id.isin(REF); S["in_frame"] = S.show_id.isin(FRAME) if FRAME else np.nan
    S = S.sort_values("mfte_z", ascending=False); S.to_csv(OUT / f"mfte_show_scores_{name}.csv", index=False)
    print(f"{name:10s} episodes {len(E):,} shows {S.show_id.nunique()} (reference {S.reference_show.sum()}) words {E.words.sum()/1e6:.0f}M; "
          f"reference-show mfte_z mean {S.loc[S.reference_show, 'mfte_z'].mean():+.3f} sd {S.loc[S.reference_show, 'mfte_z'].std(ddof=0):.3f}", flush=True)
    return S


def main(parts):
    t0 = time.time()
    print(f"reference scale (frozen, 194 shows): vimp mu {SCALE['vimp'][0]:.2f} sd {SCALE['vimp'][1]:.2f}; pp2 mu {SCALE['pp2'][0]:.1f} sd {SCALE['pp2'][1]:.1f}")
    if "full" in parts:
        A = counts_from(ROOT / "data/output/mfte_corpus"); B = counts_from(REB / "mfte_full")
        dup = set(zip(A.show_id, A.episode_id)) & set(zip(B.show_id, B.episode_id)); assert not dup, f"{len(dup)} episodes tagged twice"
        F = pd.concat([A.assign(pass_="sep"), B.assign(pass_="dec")], ignore_index=True).rename(columns={"Words": "words"})
        print(f"full: {len(A):,} episodes from the September pass + {len(B):,} from December")
        score(F[F.show_id.isin(set(T.show_id))], "full")
    if "host" in parts:
        H = pd.read_csv(REB / "host_episode_counts.csv", dtype={"show_id": str, "episode_id": str}).merge(HOSTS, on=["show_id", "episode_id"], how="left")
        hostE = H.rename(columns={"Words": "words"})[["show_id", "episode_id", "words", "VIMP", "PP2", "host_share", "tok_words", "mono15_tok_words", "mono30_tok_words", "mono60_tok_words"]].copy()
        for w in (15, 30, 60):
            hostE[f"mono{w}_share"] = hostE[f"mono{w}_tok_words"] / hostE.tok_words.clip(lower=1)
        gs = hostE.groupby("show_id").apply(lambda d: pd.Series({"host_share": np.average(d.host_share.fillna(d.host_share.mean()), weights=d.words) if d.words.sum() else np.nan,
                                                                **{f"mono{w}_share": d[f"mono{w}_tok_words"].sum() / max(d.tok_words.sum(), 1) for w in (15, 30, 60)}}), include_groups=False).reset_index()
        host = score(hostE, "host", gs)
        for w in (30, 15, 60):
            M = H.drop(columns=["Words", "VIMP", "PP2"]).rename(columns={f"mono{w}_tok_words": "words", f"mono{w}_vimp": "VIMP", f"mono{w}_pp2": "PP2"})[["show_id", "episode_id", "words", "VIMP", "PP2", "host_share"]].copy()
            score(M, "monologue" if w == 30 else f"monologue{w}", gs)
        # ---- command classes (Biber 2006 verb categories of the imperatives, as mfte_imperative_classes.py) on host and monologue text
        IMP = pd.read_csv(ROOT / "step7_audience/inputs/mfte_imperative_show_scores.csv", dtype={"show_id": str}); IMPREF = IMP[IMP.show_id.isin(REF)]
        keys = ["ACT", "COMM", "MENTAL", "CAUSE", "OCCUR", "EXIST", "ASPECT", "DOAUX", "NONE", "youknow", "lets"]
        for name, pref, wcol in (("host", "host_", "Words"), ("monologue", "mono30_", "mono30_tok_words")):
            Hm = H[H[wcol] >= 500]
            g = Hm.groupby("show_id")
            S = pd.DataFrame({"episodes": g.size(), "words": g[wcol].sum()})
            for k in keys:
                col = ("VIMP_" + k if k not in ("youknow", "lets") else k) + "_rate"
                S[col] = 1e4 * g[pref + k].sum() / g[wcol].sum()
                mu_, sd_ = IMPREF[col].mean(), IMPREF[col].std(ddof=0)   # the frozen all-speech reference scale, so the classes stay comparable
                S[col.replace("_rate", "_z")] = (S[col] - mu_) / sd_
            S = S.reset_index(); S["reference_show"] = S.show_id.isin(REF); S.to_csv(OUT / f"mfte_imperative_show_scores_{name}.csv", index=False)
            print(f"command classes on {name} text: {len(S)} shows; share of imperatives by class: " + ", ".join(f"{k} {Hm[pref + k].sum() / Hm[[pref + kk for kk in keys[:9]]].sum().sum():.1%}" for k in keys[:9]), flush=True)
    # ---- coverage over whatever exists
    def cov(name):
        E = pd.read_csv(OUT / f"mfte_episode_rates_{name}.csv", dtype={"show_id": str}); S = pd.read_csv(OUT / f"mfte_show_scores_{name}.csv", dtype={"show_id": str})
        r = S[S.reference_show]
        d = dict(measure=name, episodes=len(E), shows=S.show_id.nunique(), reference_shows=int(S.reference_show.sum()), words_M=round(E.words.sum() / 1e6, 1),
                 episodes_per_ref_show_median=float(r.episodes.median()), episodes_per_ref_show_min=int(r.episodes.min()))
        for c in ("host_share", "mono15_share", "mono30_share", "mono60_share"):
            if c in r:
                d[c + "_median"] = round(r[c].median(), 3); d[c + "_iqr"] = f"{r[c].quantile(.25):.3f}-{r[c].quantile(.75):.3f}"
        return d
    C = pd.DataFrame([cov(n) for n in ("full", "host", "monologue", "monologue15", "monologue60") if (OUT / f"mfte_show_scores_{n}.csv").exists()]); C.to_csv(OUT / "coverage.csv", index=False)
    print(C.to_string(index=False)); print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", default=["full", "host"]); a = ap.parse_args()
    main(a.parts)
