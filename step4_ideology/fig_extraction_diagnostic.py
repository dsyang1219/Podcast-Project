#!/usr/bin/env python3
"""Figure: the no-position rate of a judge's own extraction against its agreement with the fixed extraction and its precision (drift experiment).
    .venv/bin/python step4_ideology/fig_extraction_diagnostic.py  -> figures/drift_extraction_diagnostic.png"""
import json, sys
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "step4_ideology"))
import drift_experiment as de

P = de.all_passages().set_index("chunk_id")
pos = pd.read_csv(de.DOUT / "positions_by_judge.csv", dtype={"show_id": str}); T = pd.read_csv(de.DOUT / "drift_summary.csv").set_index("model")
short = {"gpt-4o-mini-2024-07-18": "gpt-4o-mini (2024)", "gpt-4.1-mini-2025-04-14": "gpt-4.1-mini (2025)", "gpt-5.4-mini-2026-03-17": "gpt-5.4-mini (2026)",
         "Qwen_Qwen3-14B": "Qwen3-14B (open)", "Qwen_Qwen3-32B": "Qwen3-32B (open)"}
rows = []
for m in short:
    f_ = de.DOUT / f"breakdowns_{m}.jsonl"
    if not f_.exists() or m not in T.index or pd.isna(T.loc[m].get("own_n")): continue
    b = pd.Series({json.loads(l)["chunk_id"]: json.loads(l)["positions"] for l in open(f_)})
    sh = b[P.loc[b.index, "kind"].values == "show"]; none = (sh.str.strip().str.lower() == "none").mean()
    sel = (pos.model == m) & (pos.period == "P2") & ~pos.show_id.str.startswith("SEN:")
    f = pos[sel & (pos.extraction == "fixed")].set_index("show_id").nominate_scale; o = pos[sel & (pos.extraction == "own")].set_index("show_id").nominate_scale
    j = pd.concat([f, o], axis=1, keys=["f", "o"]).dropna()
    rows.append(dict(model=short[m], none=none, rho=spearmanr(j.f, j.o).statistic, se=T.loc[m, "own_median_se_P2"]))
D = pd.DataFrame(rows); print(D.round(3).to_string())
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for a, col, ylab, title in [(ax[0], "rho", "Spearman with the same judge's fixed-extraction positions", "Agreement with the fixed extraction"),
                            (ax[1], "se", "median standard error (NOMINATE units)", "Precision of the positions")]:
    a.scatter(D.none * 100, D[col], s=60, color="#1f4e79", zorder=3)
    for k, r in D.iterrows():
        dx, dy = (6, 4) if not (col == "se" and r.model.startswith("gpt-4o")) else (-6, -14)       # keep the two tight OpenAI labels apart
        a.annotate(r.model, (r.none * 100, r[col]), xytext=(dx, dy), textcoords="offset points", fontsize=8, ha="left" if dx > 0 else "right")
    a.set_xlabel("share of show passages with no extracted position (%)", fontsize=9); a.set_ylabel(ylab, fontsize=9); a.set_title(title, fontsize=10, loc="left")
    a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.3); a.set_xlim(20, 85)
ax[0].set_ylim(0.3, 1.0); ax[1].set_ylim(0, 1.0)
fig.suptitle("The extraction step is where a judge fails: the no-position rate predicts it", fontsize=11, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(ROOT / "figures/drift_extraction_diagnostic.png", dpi=170); print("saved")
