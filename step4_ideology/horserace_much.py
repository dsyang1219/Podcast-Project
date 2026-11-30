#!/usr/bin/env python3
"""Horse race: the pairwise position against the Much-rubric direction score, on external criteria.

Contenders (show level):
  much_prod   the production direction score `side` (Much et al. 7-point rubric, mean over all corpus passages)
  much_same   the same rubric's labels averaged over exactly the passages the pairwise pilot used (apples to apples)
  pw          pairwise position, whole-show speech, fixed Senate ruler (results/pairwise/positions_ruler.csv, NOMINATE units)
  pw_host     pairwise position, host-only speech (results/pairwise/positions_ruler_host.csv)

Criteria:
  DIME        hosts' campaign-finance CFscore (avg_host_cfscore)
  Brookings   partisan-leaning label, matched rows only (-1 liberal, 0 moderate, +1 conservative)
  listeners   Kettering Y1+Y2 pooled match (step7_audience/inputs/pooled_resp.pkl; restricted, not in git): party id
              (D -2, lean D -1, I 0, lean R +1, R +2) and Republican-minus-Democratic favourability (repfav - demfav)

For each criterion and period: Spearman/Pearson over the common show set; for listener outcomes also listener-level OLS
with show-clustered SEs, one contender at a time and jointly (pairwise + Much), standardised predictors.

    .venv/bin/python step4_ideology/horserace_much.py     -> results/pairwise_horserace.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
LABEL7 = {"strongly_liberal": -3, "moderately_liberal": -2, "slightly_liberal": -1, "moderate": 0,
          "slightly_conservative": 1, "moderately_conservative": 2, "strongly_conservative": 3}
PID = {"D": -2, "leanD": -1, "I": 0, "leanR": 1, "R": 2}
CONTENDERS = ["much_prod", "much_same", "pw", "pw_host"]
NAMES = {"much_prod": "Much rubric, production (all passages)", "much_same": "Much rubric, same passages as pairwise",
         "pw": "pairwise, whole-show (NOMINATE units)", "pw_host": "pairwise, host-only"}


def show_table(period: str) -> pd.DataFrame:
    d = pd.read_csv(ROOT / "step7_audience/inputs/directive_final.csv", dtype={"show_id": str}).set_index("show_id")
    t = d[["show", "side", "avg_host_cfscore"]].rename(columns={"side": "much_prod", "avg_host_cfscore": "dime"})
    p = pd.read_csv(ROOT / "data/output/pairwise/passages.csv", dtype=str)
    p["l7"] = p.label7.map(LABEL7)
    if period == "pooled":
        t["much_same"] = p.groupby("show_id").l7.mean()
    else:
        t["much_same"] = p[p.period == period].groupby("show_id").l7.mean()
    for col, f in [("pw", "positions_ruler.csv"), ("pw_host", "positions_ruler_host.csv")]:
        r = pd.read_csv(ROOT / "results/pairwise" / f, dtype={"show_id": str})
        r = r[~r.show_id.str.startswith("SEN:")]
        if period != "pooled":
            r = r[r.period == period]
        t[col] = r.groupby("show_id").nominate_scale.mean()
    lv = pd.read_csv(ROOT / "data/output/lean_validation.csv", dtype={"collection_id": str})
    lv = lv[lv.match_status == "matched"].set_index("collection_id")
    t["brookings"] = lv.brookings_partisan_leaning.map({"More Liberal": -1, "Moderate": 0, "More Conservative": 1})
    return t


def listeners() -> pd.DataFrame:
    P = pd.read_pickle(ROOT / "step7_audience/inputs/pooled_resp.pkl")
    P["show_id"] = P.show_id.astype(str)
    P["pid5"] = P.pid.map(PID)
    P["favdiff"] = pd.to_numeric(P.repfav, errors="coerce") - pd.to_numeric(P.demfav, errors="coerce")
    return P[["resp", "show_id", "pid5", "favdiff"]]


def corr_block(t: pd.DataFrame, crit: str, cols: list[str], min_n: int = 8):
    """correlations of each contender with a criterion over the shows that have ALL contenders in `cols` and the criterion."""
    d = t.dropna(subset=cols + [crit])
    rows = []
    for c in cols:
        if len(d) < min_n:
            rows.append((c, len(d), np.nan, np.nan)); continue
        rows.append((c, len(d), spearmanr(d[c], d[crit]).statistic, pearsonr(d[c], d[crit]).statistic))
    return rows


def ols_cluster(y, X, groups):
    X = sm.add_constant(X, has_constant="add")
    m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    return m


def listener_block(t: pd.DataFrame, L: pd.DataFrame, outcome: str, cols: list[str], min_listeners: int = 1):
    """listener-level OLS of outcome on each standardised contender (show-clustered), then joint pw + Much."""
    g = L.merge(t[cols], left_on="show_id", right_index=True, how="inner").dropna(subset=cols + [outcome])
    cnt = g.groupby("show_id").size(); g = g[g.show_id.map(cnt) >= min_listeners]
    for c in cols:
        g[c + "_z"] = (g[c] - g[c].mean()) / g[c].std()
    rows = []
    for c in cols:
        m = ols_cluster(g[outcome], g[[c + "_z"]], g.show_id)
        rows.append({"model": NAMES[c], "n_listeners": len(g), "n_shows": g.show_id.nunique(), "b": m.params[c + "_z"], "t": m.tvalues[c + "_z"], "r2": m.rsquared})
    for pwc in [c for c in cols if c.startswith("pw")]:
        for mc in [c for c in cols if c.startswith("much")]:
            m = ols_cluster(g[outcome], g[[pwc + "_z", mc + "_z"]], g.show_id)
            rows.append({"model": f"joint: {pwc} + {mc}", "n_listeners": len(g), "n_shows": g.show_id.nunique(),
                         "b": m.params[pwc + "_z"], "t": m.tvalues[pwc + "_z"], "b2": m.params[mc + "_z"], "t2": m.tvalues[mc + "_z"], "r2": m.rsquared})
    # show-level: mean outcome per show (shows with >= 3 listeners) vs each contender
    s = g.groupby("show_id").agg(y=(outcome, "mean"), n=(outcome, "size"))
    s = s[s.n >= 3].join(t[cols])
    show_rows = [(c, len(s), spearmanr(s[c], s.y).statistic, pearsonr(s[c], s.y).statistic) for c in cols]
    return rows, show_rows


def f(x, nd=2):
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def main():
    L = listeners()
    lines = ["# Horse race: pairwise position vs the Much-rubric direction score", "",
             "Contenders: " + "; ".join(f"`{c}` = {NAMES[c]}" for c in CONTENDERS) + ".",
             "Criteria: hosts' DIME CFscore; Brookings partisan-leaning label (matched rows only); Kettering listeners (Y1+Y2 pooled maximal match, "
             f"{L.resp.nunique():,} listeners / {L.show_id.nunique()} shows): party id on a 5-point scale (D -2 to R +2) and Republican-minus-Democratic favourability. "
             "Correlations are over the shows that have every contender in the row block, so each block compares like with like. Listener-level models are OLS with "
             "show-clustered SEs and standardised predictors; the joint model enters the pairwise position and a Much score together.", ""]
    for period in ["P2", "P1", "pooled"]:
        t = show_table(period)
        lines += [f"## {'Period ' + period if period != 'pooled' else 'Pooled (each measure averaged over the periods a show has)'}", ""]
        # correlations with the two whole-show Much scores and pw (host-only separately, smaller set)
        for crit, label in [("dime", "DIME CFscore"), ("brookings", "Brookings label")]:
            lines += [f"**{label}**", "", "| contender | n shows | Spearman | Pearson |", "|---|---|---|---|"]
            for c, n, rs, rp in corr_block(t, crit, ["much_prod", "much_same", "pw"]):
                lines.append(f"| {NAMES[c]} | {n} | {f(rs)} | {f(rp)} |")
            for c, n, rs, rp in corr_block(t, crit, ["much_prod", "much_same", "pw", "pw_host"]):
                if c in ("pw", "pw_host"):
                    lines.append(f"| {NAMES[c]} (host-only show set) | {n} | {f(rs)} | {f(rp)} |")
            lines.append("")
        for outcome, label in [("pid5", "listener party id (5-point)"), ("favdiff", "listener R-minus-D favourability")]:
            rows, show_rows = listener_block(t, L, outcome, ["much_prod", "much_same", "pw"])
            lines += [f"**{label}**", "", "| model | listeners | shows | b (per SD) | t | b Much | t Much | R2 |", "|---|---|---|---|---|---|---|---|"]
            for r in rows:
                lines.append(f"| {r['model']} | {r['n_listeners']} | {r['n_shows']} | {f(r['b'])} | {f(r['t'], 1)} | {f(r.get('b2', np.nan))} | {f(r.get('t2', np.nan), 1)} | {f(r['r2'], 3)} |")
            lines += ["", "Show-level (shows with >= 3 listeners, mean outcome): " + "; ".join(f"{NAMES[c]} Spearman {f(rs)} / Pearson {f(rp)} (n {n})" for c, n, rs, rp in show_rows), ""]
            rows_h, show_rows_h = listener_block(t, L, outcome, ["much_prod", "much_same", "pw", "pw_host"])
            lines += ["Host-only show set: " + "; ".join(f"{r['model']} b {f(r['b'])} t {f(r['t'], 1)} R2 {f(r['r2'], 3)}" for r in rows_h if not r["model"].startswith("joint")) +
                      f" (n {rows_h[0]['n_listeners']} listeners / {rows_h[0]['n_shows']} shows); joint pw_host + much_prod: b {f(rows_h[-2]['b'])} t {f(rows_h[-2]['t'], 1)} vs Much b {f(rows_h[-2]['b2'])} t {f(rows_h[-2]['t2'], 1)}.", ""]
        # how different are the contenders from each other
        d = t.dropna(subset=["much_prod", "much_same", "pw"])
        lines += [f"Between contenders (n {len(d)}): pw vs much_prod Spearman {f(spearmanr(d.pw, d.much_prod).statistic)}, pw vs much_same {f(spearmanr(d.pw, d.much_same).statistic)}, "
                  f"much_prod vs much_same {f(spearmanr(d.much_prod, d.much_same).statistic)}.", ""]
    out = ROOT / "results/pairwise_horserace.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
