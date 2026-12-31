"""One pre-specified interaction, checked for fragility: address x political attention (continuous, z-scored) on
election distrust, net of one-sidedness, education and the paper's controls; on the three rebuilt measures with Holm
correction across the three. Also: one-sidedness x attention in the same model (the other half of the prediction),
simple slopes at attention -1 SD / mean / +1 SD, by year, and alternative splits (median, ceiling vs below, dropping
the ceiling group). Exploratory follow-up to moderation_rebuild (B).

    .venv/bin/python step7_audience/10_rebuild/attention_test.py [--B 2000]
Outputs data/output/rebuild/attention_test.csv and .md
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.argv, _argv = ["x"], sys.argv
exec(open(ROOT / "step7_audience/10_rebuild/item_scan_rebuild.py").read().split("SPECS = ")[0])   # R, NAMES, cr_all
sys.argv = _argv
ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); a = ap.parse_args()
REB = ROOT / "data/output/rebuild"; XC = ["x_full", "x_host", "x_listener"]

def model(d, y, cols, target, B):
    """y on cols + party, age, share_right, year; coefficient of target"""
    d = d.dropna(subset=[y] + cols)
    Xm = pd.get_dummies(d.pid, prefix="pid", drop_first=True).astype(float); Xm["age"] = d.age
    if d.share_right.nunique() > 1: Xm["share_right"] = d.share_right
    if d.year.nunique() > 1: Xm["year2"] = (d.year == 2).astype(float)
    for c in cols: Xm[c] = d[c]
    Xm = pd.concat([pd.Series(1.0, index=d.index, name="const"), Xm], axis=1); Xm = Xm.loc[:, Xm.std() > 0]
    r = cr_all(d[y].values, Xm.values, d.show_id.values, list(Xm.columns).index(target), B=B); r["N"] = len(d); r["G"] = d.show_id.nunique(); return r

R["attn_z"] = (R.attn - R.attn.mean()) / R.attn.std(); R["ceiling"] = (R.attn == R.attn.max()).astype(float)
rows = []
def rec(block, x, term, r, **kw): rows.append(dict(block=block, exposure=NAMES[x], term=term, b=r["b"], p2=r["p2"], pw=r["pw"], N=r["N"], G=r["G"], **kw))
for x in XC:
    d = R.dropna(subset=[x]).copy(); d["xz"] = (d[x] - d[x].mean()) / d[x].std()
    d["x_attn"] = d.xz * d.attn_z; d["os_attn"] = d.inten_z * d.attn_z
    base = ["xz", "inten_z", "edu_z", "attn_z", "x_attn", "os_attn"]
    rec("1 pre-specified", x, "address x attention", model(d, "elec_z", base, "x_attn", a.B))
    rec("1 pre-specified", x, "one-sidedness x attention (same model)", model(d, "elec_z", base, "os_attn", a.B))
    for lab, v in (("attention -1 SD", -1.0), ("attention mean", 0.0), ("attention +1 SD", 1.0)):
        dd = d.copy(); dd["attn_c"] = dd.attn_z - v; dd["x_attn"] = dd.xz * dd.attn_c; dd["os_attn"] = dd.inten_z * dd.attn_c
        rec("2 simple slopes", x, f"address at {lab}", model(dd, "elec_z", ["xz", "inten_z", "edu_z", "attn_c", "x_attn", "os_attn"], "xz", 600))
        rec("2 simple slopes", x, f"one-sidedness at {lab}", model(dd, "elec_z", ["xz", "inten_z", "edu_z", "attn_c", "x_attn", "os_attn"], "inten_z", 600))
    for yr in (1, 2):
        rec("3 by year", x, f"address x attention, Year {yr}", model(d[d.year == yr], "elec_z", base, "x_attn", 600))
    # alternative splits
    d["high4"] = (d.attn >= 4).astype(float)   # the two top categories (the median is at the ceiling, so a median split is the ceiling split)
    for lab, col in (("ceiling (5) vs below", "ceiling"), ("attention 4-5 vs 1-3", "high4")):
        dd = d.copy(); dd["x_split"] = dd.xz * dd[col]; dd["os_split"] = dd.inten_z * dd[col]
        rec("4 splits", x, f"address x {lab}", model(dd, "elec_z", ["xz", "inten_z", "edu_z", col, "x_split", "os_split"], "x_split", 600))
    dd = d[d.ceiling == 0].copy(); dd["x_attn"] = dd.xz * dd.attn_z; dd["os_attn"] = dd.inten_z * dd.attn_z
    rec("4 splits", x, "address x attention, ceiling group dropped", model(dd, "elec_z", base, "x_attn", 600))
    rec("5 cynicism", x, "address x attention on cynicism", model(d, "cyn4_z", base, "x_attn", 600))
    print("  done", x, flush=True)
T = pd.DataFrame(rows)
pre = T[(T.block == "1 pre-specified") & (T.term == "address x attention")]
T.loc[pre.index, "p_holm_cr2"] = multipletests(pre.p2, method="holm")[1]; T.loc[pre.index, "p_holm_wild"] = multipletests(pre.pw, method="holm")[1]
T.to_csv(REB / "attention_test.csv", index=False)
L = ["# Address x political attention on election distrust: one pre-specified interaction, checked for fragility", "",
     f"Pooled maximal match ({len(R)} listeners / {R.show_id.nunique()} shows). Attention continuous (Q19, z-scored; {int(R.ceiling.mean()*100)}% at the ceiling). Model: election distrust on address, one-sidedness, education, attention, address x attention and one-sidedness x attention, with party, age, share of right-leaning shows and year. CR2 p / wild p, cluster = show. Holm correction across the three measures for the pre-specified term.", ""]
L += ["| block | exposure | term | b | CR2 p | wild p | Holm (CR2 / wild) | N / shows |", "|---|---|---|---|---|---|---|---|"]
for r in T.itertuples():
    h = f"{r.p_holm_cr2:.3f} / {r.p_holm_wild:.3f}" if not pd.isna(r.p_holm_cr2) else ""
    L.append(f"| {r.block} | {r.exposure} | {r.term} | {r.b:+.3f} | {r.p2:.3f} | {r.pw:.3f} | {h} | {r.N} / {r.G} |")
(REB / "attention_test.md").write_text("\n".join(L) + "\n"); pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
