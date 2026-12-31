"""Fourth exposure of the December 2026 rebuild: listener-directed address = host-only MFTE rate x listener-directed share.

For each show with host-only text and addressee labels: the host-only imperative and second-person rates per 10k words
(mfte_show_scores_host.csv) are multiplied by the show's listener-directed share (share of its sampled host passages with
second-person or imperative language that the Qwen3-32B label of record marks as aimed at the listener; show_shares_*.csv).
The two products are z-scored over the reference shows that have both ingredients (own scale, population SD) and averaged,
as mfte_z averages its two z's. Writes step7_audience/inputs/rebuild/listener_directed_show_scores.csv
(show_id, listener_share, n_passages, vimp_ld, pp2_ld, listener_z, reference_show).
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; IN = ROOT / "step7_audience/inputs/rebuild"; REB = ROOT / "data/output/rebuild"
H = pd.read_csv(IN / "mfte_show_scores_host.csv", dtype={"show_id": str})
S = pd.read_csv(REB / "addressee/show_shares_Qwen_Qwen3-32B.csv", dtype={"show_id": str})
D = H.merge(S[["show_id", "n", "n_sp", "listener_share_sp"]], on="show_id")
D = D[D.n_sp >= 5].copy()   # at least five passages with the language to estimate a share
D["vimp_ld"] = D.vimp * D.listener_share_sp; D["pp2_ld"] = D.pp2 * D.listener_share_sp
ref = D[D.reference_show]
for c in ("vimp_ld", "pp2_ld"):
    D[c + "_z"] = (D[c] - ref[c].mean()) / ref[c].std(ddof=0)
D["listener_z"] = (D.vimp_ld_z + D.pp2_ld_z) / 2
out = D[["show_id", "listener_share_sp", "n", "n_sp", "vimp", "pp2", "vimp_ld", "pp2_ld", "listener_z", "mfte_z", "reference_show"]].rename(columns={"listener_share_sp": "listener_share", "n": "n_passages", "n_sp": "n_passages_present", "mfte_z": "host_mfte_z"})
out.to_csv(IN / "listener_directed_show_scores.csv", index=False)
r = out[out.reference_show]
print(f"listener-directed address: {len(out)} shows ({len(r)} reference); r(listener_z, host mfte_z) over reference shows {r.listener_z.corr(r.host_mfte_z):+.3f}; "
      f"listener share mean {r.listener_share.mean():.3f} sd {r.listener_share.std():.3f}; passages with the language per show median {r.n_passages_present.median():.0f} (min {r.n_passages_present.min()})")
