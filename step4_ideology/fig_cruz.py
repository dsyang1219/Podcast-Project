#!/usr/bin/env python3
"""Ted Cruz on the Senate-anchored scale: his podcast (Verdict with Ted Cruz) against his own floor speeches and roll-call score.

Reads data/output/pairwise/full/positions_full.csv (whole-show by year, ruler senator by year) and positions_roles.csv
(host / co-host-and-guests by window). Writes figures/cruz_podcast_vs_floor.png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_report import BLUE, FIG, FULL, GRAY, GRID, INK, MUTE, ORANGE, RED  # noqa: E402  (also applies rcParams)

SHOW, SEN, ROLL = "1495601614", "SEN:C001098", 0.781
Z = 1.96


def main() -> None:
    W = pd.read_csv(FULL / "positions_full.csv", dtype={"show_id": str})
    W = W[W.variant == "main"]
    show = W[W.show_id == SHOW].set_index("period").sort_index()
    sen = W[W.show_id == SEN].set_index("period").sort_index()
    R = pd.read_csv(FULL / "positions_roles.csv", dtype={"show_id": str})
    pooled = R[R.window == "all"].set_index("show_id")
    host, guest, floor = (pooled.loc[f"{SHOW}:host"], pooled.loc[f"{SHOW}:guest"], pooled.loc[SEN])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.62})

    # ---- left: by year
    ax.axhline(ROLL, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(2017.75, ROLL + 0.025, "roll-call votes (DW-NOMINATE) +0.78", color=INK, fontsize=8.5, va="bottom")
    ax.fill_between(sen.index, sen.nominate_scale - Z * sen.se_nominate, sen.nominate_scale + Z * sen.se_nominate, color=GRAY, alpha=0.18, lw=0)
    ax.plot(sen.index, sen.nominate_scale, color=GRAY, lw=1.8, marker="o", ms=4, mfc="white", mew=1.4)
    ax.fill_between(show.index, show.nominate_scale - Z * show.se_nominate, show.nominate_scale + Z * show.se_nominate, color=RED, alpha=0.15, lw=0)
    ax.plot(show.index, show.nominate_scale, color=RED, lw=2, marker="o", ms=4.5)
    ax.text(2023.9, 1.12, "Verdict podcast, whole show", color=RED, fontsize=8.5, va="center", ha="left")
    ax.text(2018.0, 0.22, "Senate floor speeches*", color=GRAY, fontsize=8.5, va="center", ha="left")
    ax.set_xlim(2017.7, 2026.5); ax.set_ylim(0, 1.25)
    ax.set_xticks(range(2018, 2027)); ax.set_xticklabels([str(y) if y % 2 == 0 else "" for y in range(2018, 2027)])
    ax.set_ylabel("position, DW-NOMINATE units (Senate midpoint = 0)")
    ax.set_title("Ted Cruz by year: the podcast moves right, the floor speeches do not", loc="left", fontsize=9.5, color=INK)

    # ---- right: pooled 2018-2026
    items = [
        ("Roll-call votes\n(DW-NOMINATE)", ROLL, 0.0, INK),
        ("Verdict: Cruz as host\n(1,190 judgments)", host.nominate_scale, host.se_nominate, RED),
        ("Verdict: co-host and guests\n(276 judgments)", guest.nominate_scale, guest.se_nominate, ORANGE),
        ("Senate floor speeches\n(1,092 judgments)", floor.nominate_scale, floor.se_nominate, GRAY),
    ]
    ys = np.arange(len(items))[::-1]
    for y, (lab, x, se, c) in zip(ys, items):
        if se > 0:
            bx.plot([x - Z * se, x + Z * se], [y, y], color=c, lw=2, solid_capstyle="round")
        bx.plot(x, y, "o", color=c, ms=7, mec="white", mew=1.2)
        bx.text(x, y + 0.22, f"{x:+.2f}", color=c, ha="center", va="bottom", fontsize=9)
    bx.set_yticks(ys); bx.set_yticklabels([i[0] for i in items], fontsize=8.5, color=INK)
    bx.set_xlim(0.3, 1.0); bx.set_ylim(-0.5, len(items) - 0.3)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("position, pooled 2018-2026 (95% CI)")
    bx.set_title("Pooled 2018-2026: podcast voice matches the voting record;\nfloor speech reads about 0.3 more moderate", loc="left", fontsize=9.5, color=INK)
    ymid = (ys[2] + ys[3]) / 2
    bx.annotate("", xy=(floor.nominate_scale, ymid), xytext=(host.nominate_scale, ymid), arrowprops=dict(arrowstyle="<->", color=MUTE, lw=0.9))
    bx.text((floor.nominate_scale + host.nominate_scale) / 2, ymid + 0.08, f"gap {host.nominate_scale - floor.nominate_scale:+.2f}, about {abs(host.nominate_scale - floor.nominate_scale) / np.hypot(host.se_nominate, floor.se_nominate):.0f} SE",
            color=MUTE, ha="center", va="bottom", fontsize=8)

    fig.text(0.005, -0.03, "* The floor speeches are the same 24 passages from the 116th Congress (2019-21), refitted each year as part of the ruler; their wobble is estimation noise. Bands and bars are 95% CIs.\n"
             "Same 91-senator ruler throughout. Whole-show: 80 passages per show-year (SE about 0.08). Host and co-host positions from passages tagged by diarized speaker role. "
             "Sources: positions_full.csv, positions_roles.csv.", color=MUTE, fontsize=7.4, va="top")
    out = FIG / "cruz_podcast_vs_floor.png"
    fig.savefig(out)
    print(f"wrote {out}")
    print(f"host {host.nominate_scale:+.3f} ({host.se_nominate:.3f}); guest {guest.nominate_scale:+.3f} ({guest.se_nominate:.3f}); floor {floor.nominate_scale:+.3f} ({floor.se_nominate:.3f})")


if __name__ == "__main__":
    main()
