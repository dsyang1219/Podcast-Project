#!/usr/bin/env python3
"""Build reference anchors for the pairwise scale: passages from US Senate floor
speeches (Congressional Record, govinfo) whose speakers have DW-NOMINATE scores
(Voteview). Anchors enter the same breakdown -> compare -> Bradley-Terry
pipeline as podcast passages (pairwise_scale.py), as pseudo-shows with ids
"SEN:<bioguide>". The fit then maps the latent scale onto NOMINATE units per
period and so bridges the two periods.

Sources (no API key needed):
  Voteview  https://voteview.com/static/data/out/members/HSall_members.csv
  govinfo   https://www.govinfo.gov/metadata/pkg/CREC-<date>/mods.xml (granule
            list with bioGuideId of each speaking member) and
            https://www.govinfo.gov/content/pkg/CREC-<date>/html/<granule>.htm

Sampling: --days random legislative days per period (dates are drawn until that
many issues with Senate speech exist); every Senate granule whose speaking
members are senators; paragraphs attributed to a senator by the "  Mr. NAME."
speaker tag (presiding officer, clerks, quoted material dropped); windows of
~125 words (the podcast passages average 123); up to --per-senator passages per
senator per period, senators with fewer than --min-passages dropped.

Output data/output/pairwise/anchors.csv with the passages.csv columns plus
bioguide, congress, party, state, nominate_dim1. Raw downloads are cached under
data/external/crec/.

    .venv/bin/python step4_ideology/senate_anchors.py --days 45 --per-senator 12
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "step4_ideology"))
from pairwise_scale import PERIODS, SEED, OUT  # noqa: E402

CACHE = ROOT / "data/external/crec"
VOTEVIEW = "https://voteview.com/static/data/out/members/HSall_members.csv"
MODS = "https://www.govinfo.gov/metadata/pkg/CREC-{d}/mods.xml"
NS = {"m": "http://www.loc.gov/mods/v3"}
WINDOW = 125
MIN_WORDS = 70
END_2026 = dt.date(2026, 6, 30)   # the corpus frame ends mid-2026
UA = {"User-Agent": "research-corpus-builder/1.0"}

SPEAKER = re.compile(r"^  (Mr|Ms|Mrs)\. ([A-Z][A-Za-z'\-]*[A-Z])(?: of [A-Z][a-z]+(?: [A-Z][a-z]+)?)?\. ?(.*)$")
NONSPEAKER = re.compile(r"^  The (ACTING PRESIDENT|PRESIDING OFFICER|PRESIDENT pro tempore|VICE PRESIDENT|SPEAKER|CHAIR|Clerk|clerk|legislative clerk|bill clerk|senior assistant|assistant legislative clerk|assistant bill clerk)")
PROCEDURAL = re.compile(r"unanimous consent|absence of a quorum|yield the floor|yield back|I yield|the clerk|call the roll|be printed in the Record|without objection|the previous order|be considered as read|dispensed with|ask that the|be laid upon the table|Record of the vote|rollcall vote", re.I)
HEADING = re.compile(r"^\s{4,}[A-Z0-9 ,.'\-\"]{6,}$")


def fetch(url: str, path: Path, pause: float = 0.4) -> str | None:
    if path.exists():
        return path.read_text(errors="ignore")
    for k in range(5):
        time.sleep(pause)
        try:
            r = requests.get(url, headers=UA, timeout=60, allow_redirects=True)
        except requests.RequestException:
            time.sleep(5 * (k + 1)); continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if r.status_code == 404 or r.url.rstrip("/").endswith("/error") or "Page Not Found" in r.text[:3000]:
            path.write_text(""); return None          # no issue that day / no such granule: cache the miss
        if r.status_code == 200:
            path.write_text(r.text); return r.text
        time.sleep(5 * (k + 1))
    return None


def senate_granules(mods_xml: str) -> list[dict]:
    root = ET.fromstring(mods_xml)
    out = []
    for r in root.findall("m:relatedItem", NS):
        if r.get("type") != "constituent":
            continue
        if "SENATE" not in [e.text for e in r.iter() if e.tag.endswith("granuleClass")]:
            continue
        members = [c for c in r.iter() if c.tag.endswith("congMember") and c.get("role") == "SPEAKING"]
        if not members or any(c.get("chamber") != "S" for c in members):
            continue
        urls = [e.text for e in r.iter() if e.tag.endswith("url") and e.text and e.text.endswith(".htm")]
        if not urls:
            continue
        title = r.find("m:titleInfo/m:title", NS)
        tags = {}
        for c in members:
            parsed = c.find('m:name[@type="parsed"]', NS)
            if parsed is not None and parsed.text:
                tags[re.sub(r"\s+of\s+.*$", "", parsed.text.strip()).upper()] = c.get("bioGuideId")
        out.append({"url": urls[0], "granule": urls[0].rsplit("/", 1)[-1][:-4], "title": (title.text or "") if title is not None else "", "tags": tags})
    return out


def speeches(granule_html: str, tags: dict[str, str]) -> dict[str, list[str]]:
    """paragraphs by bioguide id, in order."""
    txt = html.unescape(re.sub(r"<[^>]+>", "", granule_html))
    body = txt.split("www.gpo.gov]", 1)[-1]
    paras: list[str] = []
    cur: list[str] = []
    for line in body.splitlines():
        if not line.strip():
            if cur: paras.append("\n".join(cur)); cur = []
            continue
        if line.startswith("  ") and not line.startswith("   ") and cur:
            paras.append("\n".join(cur)); cur = []
        cur.append(line)
    if cur: paras.append("\n".join(cur))
    out: dict[str, list[str]] = {}
    speaker = None
    for p in paras:
        first = p.split("\n", 1)[0]
        if HEADING.match(first) or p.startswith("   "):
            continue                      # headings, quoted matter, tables
        if NONSPEAKER.match(first):
            speaker = None; continue
        m = SPEAKER.match(first)
        if m:
            key = f"{m.group(1)}. {m.group(2)}".upper()
            speaker = tags.get(key)
            text = m.group(3) + "\n" + p.split("\n", 1)[1] if "\n" in p else m.group(3)
        elif not first.startswith("  "):
            continue
        else:
            text = p
        if speaker is None:
            continue
        flat = re.sub(r"\s+", " ", text).strip()
        flat = re.sub(r"^Mr\. President, ?|^Madam President, ?", "", flat)
        if len(flat.split()) < 12 or PROCEDURAL.search(flat):
            continue
        out.setdefault(speaker, []).append(flat)
    return out


def windows(paragraphs: list[str], size: int = WINDOW) -> list[str]:
    words = " ".join(paragraphs).split()
    n = len(words)
    if n < MIN_WORDS:
        return []
    k = max(1, round(n / size))
    step = n / k
    return [" ".join(words[int(i * step): int((i + 1) * step)]) for i in range(k) if int((i + 1) * step) - int(i * step) >= MIN_WORDS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=45, help="legislative days per period")
    ap.add_argument("--per-senator", type=int, default=12)
    ap.add_argument("--min-passages", type=int, default=6)
    ap.add_argument("--max-per-granule", type=int, default=3)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    mem = pd.read_csv(CACHE / "HSall_members.csv") if (CACHE / "HSall_members.csv").exists() else None
    if mem is None:
        mem = pd.read_csv(VOTEVIEW); mem.to_csv(CACHE / "HSall_members.csv", index=False)
    sen = mem[(mem.chamber == "Senate") & (mem.congress >= 116)].copy()
    sen["party"] = sen.party_code.map({100: "D", 200: "R"}).fillna("I")
    byc = {(int(r.congress), r.bioguide_id): r for r in sen.itertuples()}

    rng = random.Random(SEED + 7)
    rows = []
    for period, (lo, hi) in PERIODS.items():
        start, end = dt.date(lo, 1, 3), min(dt.date(hi, 12, 31), END_2026)
        span = (end - start).days
        kept, tried = 0, set()
        while kept < args.days and len(tried) < 2000:
            d = start + dt.timedelta(days=rng.randrange(span))
            if d.weekday() >= 5 or d in tried:
                continue
            tried.add(d)
            ds = d.isoformat()
            mods = fetch(MODS.format(d=ds), CACHE / ds / "mods.xml")
            if not mods:
                continue
            grans = senate_granules(mods)
            congress = 116 + (d.year - 2019) // 2
            n_before = len(rows)
            with ThreadPoolExecutor(max_workers=4) as ex:
                pages = list(ex.map(lambda g: fetch(g["url"], CACHE / ds / (g["granule"] + ".htm"), pause=0.25), grans))
            for g, page in zip(grans, pages):
                if not page:
                    continue
                for bio, paras in speeches(page, g["tags"]).items():
                    r = byc.get((congress, bio))
                    if r is None or pd.isna(r.nominate_dim1):
                        continue
                    chunks = windows(paras)
                    rng.shuffle(chunks)
                    for k, text in enumerate(chunks[: args.max_per_granule]):
                        rows.append({"period": period, "show_id": f"SEN:{bio}", "show_name": f"Sen. {r.bioname} ({r.party}-{r.state_abbrev})",
                                     "chunk_id": f"sen_{bio}_{ds}_{g['granule'][-6:]}_{k}", "episode_id": g["granule"], "pub_date": ds,
                                     "label7": "", "text": text, "bioguide": bio, "congress": congress, "party": r.party,
                                     "state": r.state_abbrev, "nominate_dim1": float(r.nominate_dim1), "title": g["title"][:120]})
            if len(rows) > n_before:
                kept += 1
                print(f"{period} {ds}: {len(grans)} Senate granules, {len(rows) - n_before} passages (day {kept}/{args.days})", flush=True)
    df = pd.DataFrame(rows)
    # cap per senator per period, random across days
    df = df.sample(frac=1, random_state=SEED).groupby(["period", "show_id"]).head(args.per_senator)
    counts = df.groupby(["period", "show_id"]).size()
    keep = counts[counts >= args.min_passages].index
    df = df.set_index(["period", "show_id"]).loc[keep].reset_index().sort_values(["period", "show_id", "pub_date"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "anchors.csv", index=False)
    for period in PERIODS:
        d = df[df.period == period]
        s = d.drop_duplicates("show_id")
        print(f"{period}: {len(d):,} passages from {len(s)} senators ({(s.party == 'D').sum()} D, {(s.party == 'R').sum()} R, {(s.party == 'I').sum()} I); "
              f"NOMINATE range {s.nominate_dim1.min():+.2f} to {s.nominate_dim1.max():+.2f}, median words {d.text.str.split().str.len().median():.0f}")


if __name__ == "__main__":
    main()
