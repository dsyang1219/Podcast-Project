"""Assemble results/rebuild_full_corpus.md from the parts written by the December 2026 rebuild.

Parts (all optional; a missing part is reported as not run):
  data/output/rebuild/command_log.tsv            command log (logrun.sh)
  step7_audience/10_rebuild/verdict.md           hand-written verdict, movers and notes (first-person, written last)
  step7_audience/inputs/rebuild/coverage.csv     Part 1b coverage
  data/output/rebuild/checks_1c.md, checks_1d.md Part 1c, 1d
  data/output/rebuild/addressee/report_*.md      Part 1e
  data/output/rebuild/audience_tables.md         Part 2
  data/output/rebuild/external_tables.md         Part 3
Run: .venv/bin/python step7_audience/10_rebuild/write_report.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; REB = ROOT / "data/output/rebuild"; IN = ROOT / "step7_audience/inputs/rebuild"
HERE = Path(__file__).resolve().parent


def part(path, title, missing):
    p = Path(path)
    if not p.exists():
        return [f"## {title}", "", f"*Not run: {missing}*", ""]
    txt = p.read_text().strip()
    # demote headings of the part by one level so the report keeps its own hierarchy
    out = []
    for i, l in enumerate(txt.split("\n")):
        if i == 0 and l.startswith("# "):
            continue   # the part's own title duplicates the section heading
        out.append(("#" + l) if l.startswith("#") else l)
    return [f"## {title}", ""] + out + [""]


def command_log():
    p = REB / "command_log.tsv"
    if not p.exists():
        return ["*command log missing*", ""]
    L = pd.read_csv(p, sep="\t", header=None, names=["start_utc", "seconds", "rc", "command"], dtype=str); L = L[L.start_utc != "start_utc"]
    L["seconds"] = pd.to_numeric(L.seconds, errors="coerce")
    rows = ["| started (UTC) | runtime | rc | command |", "|---|---|---|---|"]
    for _, r in L.iterrows():
        s = r.seconds; rt = "" if pd.isna(s) else (f"{s/3600:.1f} h" if s >= 3600 else f"{s/60:.1f} min" if s >= 60 else f"{s:.0f} s")
        rows.append(f"| {r.start_utc} | {rt} | {r.rc} | `{r.command}` |")
    tot = L.seconds.sum()
    return rows + ["", f"Total logged runtime {tot/3600:.1f} h (GPU stages ran in one queue; CPU stages ran alongside where noted).", ""]


def coverage():
    p = IN / "coverage.csv"
    if not p.exists():
        return ["*coverage.csv missing*", ""]
    C = pd.read_csv(p)
    cols = list(C.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in C.iterrows():
        rows.append("| " + " | ".join("" if pd.isna(v) else (f"{v:,.0f}" if isinstance(v, float) and float(v).is_integer() and abs(v) > 50 else str(v)) for v in r.values) + " |")
    return rows + [""]


def main():
    verdict = (HERE / "verdict.md").read_text().strip() if (HERE / "verdict.md").exists() else "*Verdict not yet written.*"
    doc = ["# Rebuild of the listener-directed-address analysis on the finished corpus", "",
           "*December 2026. The paper's table of record stays the 31,191-episode / 194-show freeze of 18 September 2026; no file that it depends on was changed. "
           "Everything here was written under `step7_audience/inputs/rebuild/`, `data/output/rebuild/` and `figures/data/`. No paid API was called.*", "",
           "## Command log", ""] + command_log() + [verdict, "", "## Part 1b. Coverage of the rebuilt measures", ""] + coverage()
    doc += part(REB / "checks_1c.md", "Part 1c. Agreement with the frozen measure", "the rebuilt show scores do not exist yet")
    doc += part(REB / "checks_1d.md", "Part 1d. Stability", "the rebuilt episode rates do not exist yet")
    reps = sorted((REB / "addressee").glob("report_*.md")) if (REB / "addressee").exists() else []
    if reps:
        for r in reps:
            doc += part(r, f"Part 1e. Addressee validation ({r.stem.replace('report_', '')})", "")
    else:
        doc += ["## Part 1e. Addressee validation", "", "*Not run.*", ""]
    doc += part(REB / "audience_tables.md", "Part 2. Audience models with every exposure", "audience_rebuild.py has not run")
    doc += part(REB / "external_tables.md", "Part 3. Pew, reviews and command classes", "external_rebuild.py has not run")
    (ROOT / "results/rebuild_full_corpus.md").write_text("\n".join(doc) + "\n")
    print("wrote results/rebuild_full_corpus.md", len(doc), "lines")


if __name__ == "__main__":
    main()
