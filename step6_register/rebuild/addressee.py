"""Addressee validation of the address measure with a local open-weights judge (Part 1e of the December 2026 rebuild).

  sample   draw host-only passages: 20 per reference show (194), half from monologue stretches (no other voice within
           30 s of any segment) and half from dialogue stretches, one passage per episode where possible; 750-character
           chunks cut at sentence ends (step4_ideology.build_scoring_chunks.split_750), at least 300 characters.
           -> data/output/rebuild/addressee/passages.csv
  label    run the fixed prompt (step6_register/prompts/addressee.md) through the drift-experiment harness, two passes
           with the items in swapped order; resumable. -> data/output/rebuild/addressee/labels_<model>.jsonl
  report   self-consistency, label shares by stretch type and show, agreement with the MFTE host-only and monologue
           rates (when those exist), the 200-passage hand-labelling kit. -> data/output/rebuild/addressee/*.csv, report.md

    .venv/bin/python step6_register/rebuild/addressee.py sample
    .venv/bin/python step6_register/rebuild/addressee.py label --model local:Qwen/Qwen3-32B --shardwise --batch 32
    .venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B
"""
import argparse, json, random, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REB = ROOT / "data/output/rebuild"
OUT = REB / "addressee"
sys.path.insert(0, str(ROOT / "step4_ideology"))
from build_scoring_chunks import split_750  # noqa: E402

ADDR = ["listener", "guest_or_cohost", "quoted_or_hypothetical", "advertiser_read", "none"]
PROMPT_MD = (ROOT / "step6_register/prompts/addressee.md").read_text()


def prompt_parts():
    blocks = re.findall(r"```\n(.*?)```", PROMPT_MD, flags=re.S)
    system, user = blocks[0].strip(), blocks[1]
    head, rest = user.split("Item A, addressee.", 1)
    item_a, rest = ("Item A, addressee." + rest).split("Item B, directive.", 1)
    item_b, ret = ("Item B, directive." + rest).split("Return exactly:", 1)
    return system, head, item_a.strip(), item_b.strip()


SYSTEM, HEAD, ITEM_A, ITEM_B = prompt_parts()


def render(text, order):
    a = ITEM_A.replace("Item A, addressee.", "Item 1, addressee.") if order == "AB" else ITEM_A.replace("Item A, addressee.", "Item 2, addressee.")
    b = ITEM_B.replace("Item B, directive.", "Item 2, directive.") if order == "AB" else ITEM_B.replace("Item B, directive.", "Item 1, directive.")
    items = (a + "\n\n" + b) if order == "AB" else (b + "\n\n" + a)
    ret = ('{"addressee": "<listener|guest_or_cohost|quoted_or_hypothetical|advertiser_read|none>", "directive": "<yes|no>"}' if order == "AB"
           else '{"directive": "<yes|no>", "addressee": "<listener|guest_or_cohost|quoted_or_hypothetical|advertiser_read|none>"}')
    return HEAD.replace("{text}", text) + items + "\n\nReturn exactly: " + ret


# ------------------------------------------------------------------ sample
def cmd_sample(a):
    rng = random.Random(5)
    ref = pd.read_csv(ROOT / "data/output/dirz_reference_scale.csv", dtype={"show_id": str})
    names = ref.set_index("show_id").show.to_dict()
    rows = []
    for show in ref.show_id:
        f = REB / "host_segments" / f"{show}.jsonl"
        if not f.exists():
            continue
        eps = [json.loads(l) for l in open(f)]
        rng.shuffle(eps)
        got = {"monologue": [], "dialogue": []}
        for ep in eps:
            if all(len(v) >= a.per_type for v in got.values()):
                break
            segs = ep["segs"]
            # stretches: runs of consecutive host segments with the same 30 s monologue flag, broken by gaps over 60 s
            stretches, cur = [], []
            for s in segs:
                if cur and (s["m30"] != cur[-1]["m30"] or s["s"] - cur[-1]["e"] > 60):
                    stretches.append(cur); cur = []
                cur.append(s)
            if cur:
                stretches.append(cur)
            cands = {"monologue": [], "dialogue": []}
            for st in stretches:
                kind = "monologue" if st[0]["m30"] else "dialogue"
                text = " ".join(x["t"] for x in st)
                for ch in split_750(text):
                    if len(ch) >= a.min_chars:
                        cands[kind].append(dict(text=ch, start=st[0]["s"], end=st[-1]["e"], n_segments=len(st)))
            for kind in ("monologue", "dialogue"):
                if len(got[kind]) < a.per_type and cands[kind]:
                    c = rng.choice(cands[kind]); got[kind].append(dict(show_id=show, show=names[show], episode_id=ep["episode_id"], stretch=kind, **c))
        for kind in got:
            rows += got[kind]
    P = pd.DataFrame(rows)
    P.insert(0, "passage_id", [f"{r.show_id}_{r.episode_id}_{r.stretch[:3]}_{i}" for i, r in enumerate(P.itertuples())])
    OUT.mkdir(parents=True, exist_ok=True); P.to_csv(OUT / "passages.csv", index=False)
    per = P.groupby(["show_id", "stretch"]).size().unstack(fill_value=0)
    print(f"{len(P):,} passages from {P.show_id.nunique()} shows; {P.stretch.value_counts().to_dict()}; shows with fewer than {a.per_type} monologue passages: "
          f"{int((per.get('monologue', 0) < a.per_type).sum())}, fewer than {a.per_type} dialogue: {int((per.get('dialogue', 0) < a.per_type).sum())}")


# ------------------------------------------------------------------ label
def parse(txt):
    t = txt.strip()
    if t.startswith("```"):
        t = t.strip("`").removeprefix("json").strip()
    m = re.search(r"\{.*?\}", t, flags=re.S)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, None
    ad = str(obj.get("addressee", "")).strip().lower(); dr = str(obj.get("directive", "")).strip().lower()
    return (ad if ad in ADDR else None), (dr if dr in ("yes", "no") else None)


def cmd_label(a):
    from drift_experiment import backend
    P = pd.read_csv(OUT / "passages.csv", dtype=str)
    tag = a.model.split(":", 1)[-1].replace("/", "_")
    out = OUT / f"labels_{tag}.jsonl"
    done = set()
    if out.exists():
        done = {(json.loads(l)["passage_id"], json.loads(l)["order"]) for l in open(out)}
    items = [(f"{r.passage_id}|{o}", SYSTEM, render(r.text, o), None) for r in P.itertuples() for o in ("AB", "BA") if (r.passage_id, o) not in done]
    print(f"{len(items):,} calls to make ({len(done):,} done) with {a.model}", flush=True)
    if not items:
        return
    be = backend(a.model, batch=a.batch, shardwise=a.shardwise)
    t0 = time.time()
    with open(out, "a") as fh:
        for s in range(0, len(items), a.chunk):
            res = be.ask_text_many(items[s: s + a.chunk], max_new_tokens=48)
            for k, txt in res.items():
                pid, o = k.split("|"); ad, dr = parse(txt)
                fh.write(json.dumps(dict(passage_id=pid, order=o, addressee=ad, directive=dr, raw=txt, model=tag)) + "\n")
            fh.flush()
            print(f"  {min(s + a.chunk, len(items)):,}/{len(items):,}  {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ report
def load_labels(tag):
    L = pd.DataFrame([json.loads(l) for l in open(OUT / f"labels_{tag}.jsonl")])
    W = L.pivot(index="passage_id", columns="order", values=["addressee", "directive"])
    W.columns = [f"{a}_{b}" for a, b in W.columns]
    W["addressee"] = W.addressee_AB.fillna(W.addressee_BA); W["directive"] = W.directive_AB.fillna(W.directive_BA)
    W["addr_agree"] = (W.addressee_AB == W.addressee_BA) & W.addressee_AB.notna()
    W["dir_agree"] = (W.directive_AB == W.directive_BA) & W.directive_AB.notna()
    return W.reset_index()



def md(df):
    """markdown table without the tabulate dependency (index kept as the first column)"""
    df = df.reset_index(); cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(out)


YOU_RE = re.compile(r"\b(you|your|yours|yourself|yourselves|you're|you've|you'll|you'd|ya|y'all)\b", re.I)


def passage_segments(D):
    """attach to each passage its diarization segments: monologue flags under 15/30/60 s and, when align_host_tags.py has
    run, the MFTE second-person and imperative counts of those segments (presence of the language the item asks about)"""
    segdir = REB / "host_segment_tags"; have_tags = segdir.exists()
    flags = {w: [] for w in (15, 30, 60)}; pp2 = []; vimp = []; words = []
    by_show = {k: g for k, g in D.groupby("show_id")}
    out = {}
    for show, g in by_show.items():
        segs = {}
        for line in open(REB / "host_segments" / f"{show}.jsonl"):
            d = json.loads(line); segs[d["episode_id"]] = d["segs"]
        tags = {}
        if have_tags and (segdir / f"{show}.jsonl").exists():
            for line in open(segdir / f"{show}.jsonl"):
                d = json.loads(line); tags[d["episode_id"]] = d["segs"]
        for _, r in g.iterrows():
            ss = segs.get(r.episode_id, []); st, en = float(r.start), float(r.end)
            idx = [i for i, sg in enumerate(ss) if sg["s"] >= st - 0.05 and sg["e"] <= en + 0.05]
            rec = {f"mono{w}": bool(idx) and all(ss[i][f"m{w}"] for i in idx) for w in (15, 30, 60)}
            if r.episode_id in tags:
                tg = tags[r.episode_id]; rec["tag_words"] = sum(tg[i][2] for i in idx); rec["tag_vimp"] = sum(tg[i][3] for i in idx); rec["tag_pp2"] = sum(tg[i][4] for i in idx)
            out[r.passage_id] = rec
    X = pd.DataFrame.from_dict(out, orient="index"); X.index.name = "passage_id"
    return D.merge(X.reset_index(), on="passage_id", how="left"), have_tags and "tag_pp2" in X


def order_and_windows(D, have_tags, lines):
    """order effect of the two item orders, presence of second-person/imperative language, and which monologue window separates listener- from guest-directed passages"""
    D["n_you"] = D.text.map(lambda t: len(YOU_RE.findall(str(t))))
    ct = pd.crosstab(D.addressee_AB.fillna("(parse fail)"), D.addressee_BA.fillna("(parse fail)")); ct.index.name = "AB \\ BA"
    lines += ["## Order effect: addressee label in the two item orders", "", md(ct), ""]
    both = D[D.addressee_AB.ne("none") & D.addressee_BA.ne("none") & D.addressee_AB.notna() & D.addressee_BA.notna()]
    lines += [f"When both orders assign an addressee (neither says none), they agree on it in {(both.addressee_AB == both.addressee_BA).mean():.3f} of {len(both):,} passages. "
              f"The disagreement is about whether second-person or imperative language is present at all: order BA (directive item first) answers none for "
              f"{(D.addressee_BA == 'none').mean():.1%} of passages, order AB for {(D.addressee_AB == 'none').mean():.1%}.", ""]
    D["bucket"] = pd.cut(D.n_you, [-1, 0, 1, 3, 10**6], labels=["0", "1", "2-3", "4+"])
    g = D.groupby("bucket", observed=True)
    T = pd.DataFrame({"passages": g.size(), "addressee agreement": g.apply(lambda d: (d.addressee_AB == d.addressee_BA).mean()),
                      "none (AB)": g.apply(lambda d: (d.addressee_AB == "none").mean()), "none (BA)": g.apply(lambda d: (d.addressee_BA == "none").mean()),
                      "listener (AB)": g.apply(lambda d: (d.addressee_AB == "listener").mean()), "listener (BA)": g.apply(lambda d: (d.addressee_BA == "listener").mean()),
                      "directive agreement": g.apply(lambda d: (d.directive_AB == d.directive_BA).mean())}).round(3); T.index.name = "you-words in passage"
    lines += ["By the number of second-person words in the passage (regex on you/your/yours/yourself/y'all):", "", md(T), ""]
    if have_tags:
        D["present"] = (D.tag_pp2.fillna(0) + D.tag_vimp.fillna(0)) > 0
        lines += [f"Presence of second-person or imperative language is taken from the MFTE tags of the passage's own segments (PP2 + VIMP > 0): {D.present.mean():.1%} of passages; "
                  f"the regex you-count agrees with it in {((D.n_you > 0) == D.present).mean():.1%}.", ""]
    else:
        D["present"] = D.n_you > 0
        lines += [f"Presence of second-person language is the regex you-count > 0 ({D.present.mean():.1%} of passages); the MFTE tags of the segments were not yet aligned when this report ran.", ""]
    Pz = D[D.present]
    lines += [f"Among passages where that language is present, the label of record (order AB) says listener {Pz.addressee.eq('listener').mean():.3f}, guest or co-host {Pz.addressee.eq('guest_or_cohost').mean():.3f}, "
              f"quoted or hypothetical {Pz.addressee.eq('quoted_or_hypothetical').mean():.3f}, advertiser read {Pz.addressee.eq('advertiser_read').mean():.3f}, none {Pz.addressee.eq('none').mean():.3f} "
              f"(n {len(Pz):,}); order BA says listener {Pz.addressee_BA.eq('listener').mean():.3f} and none {Pz.addressee_BA.eq('none').mean():.3f}.", ""]
    # which window separates listener- from guest-directed passages
    LG = D[D.addressee.isin(["listener", "guest_or_cohost"])].copy(); LG["lis"] = LG.addressee.eq("listener")
    rows = []
    for w in (15, 30, 60):
        m = LG[f"mono{w}"].fillna(False).astype(bool)
        a, b = LG[m].lis.mean(), LG[~m].lis.mean()
        tp = (m & LG.lis).sum(); fp = (m & ~LG.lis).sum(); fn = (~m & LG.lis).sum(); tn = (~m & ~LG.lis).sum()
        phi = (tp * tn - fp * fn) / np.sqrt(float((tp + fp) * (tp + fn) * (fp + tn) * (fn + tn)) or 1)
        rows.append(dict(window=f"{w} s", monologue_passages=int(m.sum()), listener_share_monologue=round(a, 3), listener_share_dialogue=round(b, 3), difference=round(a - b, 3),
                         guest_share_in_monologue=round(1 - a, 3), phi=round(phi, 3)))
    Tw = pd.DataFrame(rows).set_index("window")
    best = Tw.phi.idxmax()
    lines += ["## Which monologue window separates listener- from guest-directed passages", "",
              f"Passages labelled listener or guest/co-host (order AB), n {len(LG):,}; a passage is monologue under a window when every one of its segments has no other voice within that window.", "",
              md(Tw), "", f"The {best} window separates best (largest phi); guest- or co-host-directed language still makes up {Tw.loc[best, 'guest_share_in_monologue']:.1%} of its monologue passages.", ""]
    return D

def cmd_report(a):
    P = pd.read_csv(OUT / "passages.csv", dtype=str); W = load_labels(a.model); D = P.merge(W, on="passage_id", how="left")
    lines = [f"# Addressee labels, {a.model}", "", f"{len(D):,} passages, {D.show_id.nunique()} shows; both passes parsed: addressee {D.addr_agree.notna().mean():.1%}, "
             f"parse failures per pass: {D.addressee_AB.isna().sum()} / {D.addressee_BA.isna().sum()} (addressee), {D.directive_AB.isna().sum()} / {D.directive_BA.isna().sum()} (directive)", "",
             f"Self-consistency (same answer in both item orders): addressee {D.addr_agree.mean():.3f}, directive {D.dir_agree.mean():.3f}", ""]
    ct = pd.crosstab(D.stretch, D.addressee, normalize="index").round(3)
    lines += ["## Addressee by stretch type (shares)", "", md(ct), ""]
    ct2 = pd.crosstab(D.stretch, D.directive, normalize="index").round(3)
    lines += ["## Directive to the listener by stretch type", "", md(ct2), ""]
    D, have_tags = passage_segments(D)
    D = order_and_windows(D, have_tags, lines)
    D["second_person"] = D.present   # the language is present (MFTE tags of the passage, or the regex when tags are not aligned yet)
    D["listener"] = D.addressee.eq("listener") & D.present
    D["directive_yes"] = D.directive.eq("yes")
    S = D.groupby(["show_id", "show"]).agg(n=("passage_id", "size"), n_sp=("second_person", "sum"), listener=("listener", "sum"), directive=("directive_yes", "sum"),
                                           mono_listener=("listener", lambda s: s[D.loc[s.index, "stretch"] == "monologue"].mean()),
                                           dial_listener=("listener", lambda s: s[D.loc[s.index, "stretch"] == "dialogue"].mean())).reset_index()
    S["listener_share_sp"] = S.listener / S.n_sp.replace(0, np.nan)   # listener-directed share of second-person/imperative passages
    S["listener_share_all"] = S.listener / S.n; S["directive_share"] = S.directive / S.n
    S.to_csv(OUT / f"show_shares_{a.model}.csv", index=False)
    # measurement noise: binomial sd of a share at the show's n against the spread of shares across shows
    p = S.listener_share_sp.mean(); noise = np.sqrt(p * (1 - p) / S.n_sp.replace(0, np.nan)).mean(); spread = S.listener_share_sp.std()
    lines += ["## Listener-directed share across shows", "", f"share of passages with second-person/imperative language that the label of record (order AB) marks as aimed at the listener: mean {p:.3f}, sd across shows {spread:.3f}, "
              f"binomial noise at the shows' n {noise:.3f}; reliability of the show share = 1 - noise^2 / sd^2 = {1 - noise**2 / spread**2:.2f}", "",
              f"monologue passages: listener share {D[D.stretch == 'monologue'].listener.mean():.3f}; dialogue passages: {D[D.stretch == 'dialogue'].listener.mean():.3f}", ""]
    # agreement with the MFTE host-only and monologue rates, when they exist
    for lab, fn in [("host-only", "mfte_show_scores_host.csv"), ("monologue", "mfte_show_scores_monologue.csv"), ("all speech", "mfte_show_scores_full.csv")]:
        f = ROOT / "step7_audience/inputs/rebuild" / fn
        if f.exists():
            M = pd.read_csv(f, dtype={"show_id": str}); X = S.merge(M, on="show_id")
            from scipy import stats
            r1 = stats.pearsonr(X.listener_share_sp.fillna(p), X.mfte_z)[0]; r2 = stats.pearsonr(X.directive_share, X.mfte_z)[0]; r3 = stats.spearmanr(X.listener_share_sp.fillna(p), X.mfte_z)[0]
            lines.append(f"- r(listener-directed share, {lab} mfte_z) = {r1:+.2f} (Spearman {r3:+.2f}); r(directive share, {lab} mfte_z) = {r2:+.2f}; n {len(X)}")
    # hand-labelling kit: 200 passages balanced on the model's labels
    rng = np.random.default_rng(5); kit = []
    for ad in ADDR:
        g = D[D.addressee == ad]
        kit.append(g.sample(min(len(g), 40), random_state=5))
    K = pd.concat(kit).sample(frac=1, random_state=5).head(200)
    K = K[["passage_id", "show", "stretch", "text"]].copy(); K["hand_addressee"] = ""; K["hand_directive"] = ""; K["note"] = ""
    K.to_csv(OUT / "handlabel_kit_200.csv", index=False)
    key = D.loc[D.passage_id.isin(K.passage_id), ["passage_id", "addressee", "directive", "addressee_AB", "addressee_BA", "directive_AB", "directive_BA"]]
    key.to_csv(OUT / "handlabel_kit_200_KEY.csv", index=False)
    lines += ["", f"Hand-labelling kit: {len(K)} passages (up to 40 per model addressee label) in handlabel_kit_200.csv; model labels in handlabel_kit_200_KEY.csv (do not open while coding)."]
    hl = OUT / "handlabel_kit_200_filled.csv"
    if hl.exists():
        Hh = pd.read_csv(hl, dtype=str).merge(key, on="passage_id")
        Hh = Hh[Hh.hand_addressee.notna() & Hh.hand_addressee.ne("")]
        lines += ["", f"## Against hand labels ({len(Hh)} coded)", ""]
        for ad in ADDR:
            tp = ((Hh.addressee == ad) & (Hh.hand_addressee == ad)).sum(); fp = ((Hh.addressee == ad) & (Hh.hand_addressee != ad)).sum(); fn = ((Hh.addressee != ad) & (Hh.hand_addressee == ad)).sum()
            lines.append(f"- {ad}: precision {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f} (n hand {tp + fn})")
        tp = ((Hh.directive == 'yes') & (Hh.hand_directive == 'yes')).sum(); fp = ((Hh.directive == 'yes') & (Hh.hand_directive != 'yes')).sum(); fn = ((Hh.directive != 'yes') & (Hh.hand_directive == 'yes')).sum()
        lines.append(f"- directive=yes: precision {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f}")
    else:
        lines += ["", "Hand labels not yet available (handlabel_kit_200_filled.csv): precision/recall per category will be reported when they are."]
    (OUT / f"report_{a.model}.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
    D.to_csv(OUT / f"passages_labelled_{a.model}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--per-type", type=int, default=10); s.add_argument("--min-chars", type=int, default=300)
    l = sub.add_parser("label"); l.add_argument("--model", default="local:Qwen/Qwen3-32B"); l.add_argument("--shardwise", action="store_true"); l.add_argument("--batch", type=int, default=32); l.add_argument("--chunk", type=int, default=640)
    r = sub.add_parser("report"); r.add_argument("--model", default="Qwen_Qwen3-32B")
    a = ap.parse_args()
    {"sample": cmd_sample, "label": cmd_label, "report": cmd_report}[a.cmd](a)
