"""Follow-up to moderation_rebuild (B): the address slope on election distrust and cynicism within terciles of political
attention, net of one-sidedness and education. Exploratory."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.argv, _argv = ["x"], sys.argv
exec(open(ROOT / "step7_audience/10_rebuild/item_scan_rebuild.py").read().split("SPECS = ")[0])
sys.argv = _argv
R["attn_t"] = pd.qcut(R.attn.rank(method="first"), 3, labels=["low", "mid", "high"])
print("attention values by tercile:", R.groupby("attn_t").attn.agg(["min", "max", "size"]).to_dict("index"))
rows = []
for x in ["x_full", "x_host", "x_listener"]:
    for y in ("elec_z", "cyn4_z"):
        for t in ("low", "mid", "high"):
            d = R[(R.attn_t == t)].dropna(subset=[x]).copy(); d["xz"] = (d[x] - R[x].mean()) / R[x].std()
            r = fit(d, y, "xz", ("inten_z", "edu_z"), drop=("attn",), B=400)
            rows.append(dict(exposure=NAMES[x], outcome=ITEMS[y[:-2]], tercile=t, b=r["b"], p2=r["p2"], pw=r["pw"], N=r["N"], G=r["G"]))
            # one-sidedness slope in the same tercile, for comparison
            r2 = fit(d, y, "inten_z", ("xz", "edu_z"), drop=("attn",), B=400)
            rows[-1].update(b_os=r2["b"], p_os=r2["p2"])
T = pd.DataFrame(rows); T.to_csv(ROOT / "data/output/rebuild/attention_slopes.csv", index=False)
pd.set_option("display.width", 200); print(T.round(3).to_string(index=False))
