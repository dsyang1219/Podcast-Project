#!/usr/bin/env python3
"""Better measurement models for the pairwise verdicts, fitted on the existing comparisons (no API calls).

1. Davidson (1970) tie model with an Agresti order-effect term: for a comparison listing a first and b second,
       P(a) = exp(b_a + g) / D,  P(b) = exp(b_b) / D,  P(tie) = nu * exp((b_a + g + b_b) / 2) / D,
   with g the advantage of being listed first (position bias) and nu the tie propensity. Compared with the
   pilot's MM fit that counts a tie as half a win and relies on both orderings to cancel g.
2. Hierarchical passage model: each passage has its own log-ability b_p = theta_show + delta_p with delta shrunk
   (empirical-Bayes ridge, variance re-estimated), giving a within-show dispersion per show.

Runs on the fixed-ruler assembly (whole-show verdicts of the anchored run + ruler comparisons), per period,
and reports positions, SEs (observed-information), validity and agreement with the MM fit.

    .venv/bin/python step4_ideology/bt_models.py  -> results/pairwise_bt_models.md, results/pairwise/positions_davidson.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "step4_ideology"))
from pairwise_scale import OUT, ANCHORS, PERIODS, RULER_PERIOD, bradley_terry  # noqa: E402


def assemble_ruler() -> pd.DataFrame:
    """same assembly as pairwise_scale.cmd_fit --ruler: show-show from the anchored run, ruler rows into every period."""
    ss = pd.DataFrame([json.loads(l) for l in open(OUT / "comparisons_anchored.jsonl")])
    ss = ss[~(ss.show_a.str.startswith("SEN:") | ss.show_b.str.startswith("SEN:"))]
    rr = pd.DataFrame([json.loads(l) for l in open(OUT / "comparisons_ruler.jsonl")])
    rr["period"] = rr.period.str.replace("^R(P)", r"\1", regex=True)
    parts = [ss]
    for period in PERIODS:
        r0 = rr[rr.period == "R"].copy(); r0["period"] = period
        parts += [rr[rr.period == period], r0]
    return pd.concat(parts, ignore_index=True)


def davidson_fit(c: pd.DataFrame, items: list[str], ridge: float = 0.01):
    """MLE of Davidson tie model with order effect. Returns (beta dict, se dict, g, nu, loglik)."""
    idx = {it: k for k, it in enumerate(items)}; n = len(items)
    a = c.show_a.map(idx).values; b = c.show_b.map(idx).values
    y = np.where(c.answer == "A", 0, np.where(c.answer == "B", 1, 2))
    def unpack(x):
        return x[:n], x[n], x[n + 1]
    def nll(x):
        beta, g, lognu = unpack(x)
        ea = beta[a] + g; eb = beta[b]; et = lognu + 0.5 * (ea + eb)
        m = np.maximum.reduce([ea, eb, et]); D = m + np.log(np.exp(ea - m) + np.exp(eb - m) + np.exp(et - m))
        ll = np.where(y == 0, ea, np.where(y == 1, eb, et)) - D
        return -ll.sum() + ridge * (beta ** 2).sum()
    def grad(x):
        beta, g, lognu = unpack(x)
        ea = beta[a] + g; eb = beta[b]; et = lognu + 0.5 * (ea + eb)
        m = np.maximum.reduce([ea, eb, et]); pa, pb, pt = np.exp(ea - m), np.exp(eb - m), np.exp(et - m); D = pa + pb + pt
        pa, pb, pt = pa / D, pb / D, pt / D
        ya, yb, yt = (y == 0).astype(float), (y == 1).astype(float), (y == 2).astype(float)
        # d ll / d ea = ya - pa + 0.5*(yt - pt); d ll / d eb = yb - pb + 0.5*(yt - pt); d ll / d lognu = yt - pt
        dea = ya - pa + 0.5 * (yt - pt); deb = yb - pb + 0.5 * (yt - pt)
        gb = np.zeros(n); np.add.at(gb, a, dea); np.add.at(gb, b, deb)
        return -np.concatenate([gb - 2 * ridge * beta, [dea.sum()], [(yt - pt).sum()]])
    x0 = np.zeros(n + 2); x0[n + 1] = np.log(max((y == 2).mean(), 1e-3))
    res = minimize(nll, x0, jac=grad, method="L-BFGS-B", options={"maxiter": 2000})
    beta, g, lognu = unpack(res.x); beta = beta - beta.mean()
    # observed information via finite-difference of the gradient (n+2 small enough)
    eps = 1e-4; H = np.zeros((n + 2, n + 2)); g0 = grad(res.x)
    for k in range(n + 2):
        xk = res.x.copy(); xk[k] += eps; H[:, k] = (grad(xk) - g0) / eps
    H = 0.5 * (H + H.T)
    try:
        cov = np.linalg.pinv(H)[:n, :n]
        C = np.eye(n) - np.ones((n, n)) / n          # positions are identified up to a common shift: SEs of mean-centred contrasts
        se = np.sqrt(np.maximum(np.diag(C @ cov @ C), 0))
    except np.linalg.LinAlgError:
        se = np.full(n, np.nan)
    return dict(zip(items, beta)), dict(zip(items, se)), g, np.exp(lognu), -res.fun


def hierarchical_fit(c: pd.DataFrame, shows: list[str], iters: int = 4):
    """passage-level abilities b_p = theta_s + delta_p, delta ~ N(0, s2) with s2 re-estimated (empirical Bayes); ties as half wins; order effect g."""
    pas = sorted(set(c.chunk_a) | set(c.chunk_b)); pidx = {p: k for k, p in enumerate(pas)}; m = len(pas)
    pshow = {}
    for r in c.itertuples():
        pshow[r.chunk_a] = r.show_a; pshow[r.chunk_b] = r.show_b
    sidx = {s: k for k, s in enumerate(shows)}; ps = np.array([sidx[pshow[p]] for p in pas]); n = len(shows)
    a = c.chunk_a.map(pidx).values; b = c.chunk_b.map(pidx).values
    ya = np.where(c.answer == "A", 1.0, np.where(c.answer == "Tie", 0.5, 0.0))
    s2 = 0.5
    theta = np.zeros(n); delta = np.zeros(m); g = 0.0
    for _ in range(iters):
        def nll(x):
            th, de, gg = x[:n], x[n:n + m], x[n + m]
            la = th[ps[a]] + de[a] + gg; lb = th[ps[b]] + de[b]
            z = la - lb; ll = ya * z - np.logaddexp(0, z)
            return -ll.sum() + (de ** 2).sum() / (2 * s2) + 0.01 * (th ** 2).sum()
        def grad(x):
            th, de, gg = x[:n], x[n:n + m], x[n + m]
            la = th[ps[a]] + de[a] + gg; lb = th[ps[b]] + de[b]
            p = 1 / (1 + np.exp(-(la - lb))); r = ya - p
            gth = np.zeros(n); gde = np.zeros(m)
            np.add.at(gth, ps[a], r); np.add.at(gth, ps[b], -r); np.add.at(gde, a, r); np.add.at(gde, b, -r)
            return -np.concatenate([gth - 0.02 * th, gde - de / s2, [r.sum()]])
        x0 = np.concatenate([theta, delta, [g]])
        res = minimize(nll, x0, jac=grad, method="L-BFGS-B", options={"maxiter": 3000})
        theta, delta, g = res.x[:n], res.x[n:n + m], res.x[n + m]
        s2 = max(float(np.mean(delta ** 2)) * 1.5, 0.05)     # crude EB update (shrinkage inflates by ~1.5)
    theta = theta - theta.mean()
    disp = pd.Series(delta).groupby(ps).std().reindex(range(n)).values
    return dict(zip(shows, theta)), dict(zip(shows, disp)), g, s2


def main():
    so = pd.read_csv(ROOT / "data/output/show_level_outcomes.csv", dtype={"show_id": str}).set_index("show_id")
    dime = pd.read_csv(ROOT / "data/output/shows_205_host_dime_scores.csv", dtype={"show_id": str}).set_index("show_id")
    nom = pd.read_csv(ANCHORS, dtype=str).drop_duplicates(["period", "show_id"]).set_index(["period", "show_id"])
    comp = assemble_ruler()
    lines = ["# Measurement models for the pairwise verdicts: Davidson ties + order effect, and a hierarchical passage model", "",
             "Fitted on the fixed-ruler assembly (whole-show show-show verdicts of the anchored run plus ruler comparisons; same data as results/pairwise_ruler.md). "
             "The pilot/ruler fits use Hunter's MM for Bradley-Terry with ties as half wins and both orderings to cancel position bias. "
             "Here: (1) Davidson's tie model with an Agresti order-effect term, fitted by maximum likelihood with observed-information SEs; "
             "(2) a passage-level model with show means and shrunken passage offsets, which yields a within-show dispersion.", ""]
    out = []
    for period in PERIODS:
        c = comp[comp.period == period].copy()
        items = sorted(set(c.show_a) | set(c.show_b)); shows = [i for i in items if not i.startswith("SEN:")]; sens = [i for i in items if i.startswith("SEN:")]
        # MM reference
        wins, ties = {}, {}
        for r in c.itertuples():
            if r.answer == "A": wins[(r.show_a, r.show_b)] = wins.get((r.show_a, r.show_b), 0) + 1
            elif r.answer == "B": wins[(r.show_b, r.show_a)] = wins.get((r.show_b, r.show_a), 0) + 1
            else: ties[(r.show_a, r.show_b)] = ties.get((r.show_a, r.show_b), 0) + 1
        mm = bradley_terry(items, wins, ties)
        beta, se, g, nu, ll = davidson_fit(c, items)
        th, disp, g2, s2 = hierarchical_fit(c, items)
        df = pd.DataFrame({"show_id": items, "mm": [mm[i] for i in items], "dav": [beta[i] for i in items], "dav_se": [se[i] for i in items],
                           "hier": [th[i] for i in items], "disp": [disp[i] for i in items]})
        df["period"] = period; df["kind"] = np.where(df.show_id.str.startswith("SEN:"), "senator", "show")
        sh = df[df.kind == "show"].copy(); A = df[df.kind == "senator"].copy()
        for col in ["mm", "dav", "hier"]:
            mu, sd = sh[col].mean(), sh[col].std(); df[col + "_z"] = (df[col] - mu) / sd; sh[col + "_z"] = (sh[col] - mu) / sd; A[col + "_z"] = (A[col] - mu) / sd
        sh["side"] = sh.show_id.map(so.side); sh["inten"] = sh.show_id.map(so.inten); sh["cf"] = pd.to_numeric(sh.show_id.map(dime.avg_host_cfscore), errors="coerce")
        A["nominate"] = [float(nom.nominate_dim1.get((RULER_PERIOD, s), np.nan)) for s in A.show_id]; A = A.dropna(subset=["nominate"])
        pA = np.exp(g) / (1 + np.exp(g)); tie_obs = (c.answer == "Tie").mean()
        rel_mm = None
        d = sh.dropna(subset=["side"]); dd = sh.dropna(subset=["cf"]); di = sh.dropna(subset=["inten"])
        lines += [f"## Period {period}: {len(shows)} shows, {len(sens)} senators, {len(c):,} comparisons", "",
                  f"- Davidson + order effect: first-listed advantage g = {g:+.3f} (P(A wins | equal positions) = {pA:.2f}); tie propensity nu = {nu:.3f} (observed tie rate {tie_obs:.3f}); log-likelihood {ll:,.0f}.",
                  f"- Agreement with the MM half-win fit: shows Spearman {spearmanr(sh.mm, sh.dav).statistic:.3f}, Pearson {pearsonr(sh.mm, sh.dav).statistic:.3f}; senators Spearman {spearmanr(A.mm, A.dav).statistic:.3f}. "
                  f"Hierarchical passage model vs MM: shows Spearman {spearmanr(sh.mm, sh.hier).statistic:.3f}; order effect in that model g = {g2:+.3f}; passage-offset variance {s2:.2f}.",
                  f"- Observed-information SE of Davidson positions: median {sh.dav_se.median():.2f} (position SD {sh.dav.std():.2f}); reliability ~ {1 - sh.dav_se.median() ** 2 / sh.dav.var():.2f}.",
                  f"- Validity, MM / Davidson / hierarchical: vs side Spearman {spearmanr(d.mm, d.side).statistic:.2f} / {spearmanr(d.dav, d.side).statistic:.2f} / {spearmanr(d.hier, d.side).statistic:.2f} (n {len(d)}); "
                  f"vs DIME {spearmanr(dd.mm, dd.cf).statistic:.2f} / {spearmanr(dd.dav, dd.cf).statistic:.2f} / {spearmanr(dd.hier, dd.cf).statistic:.2f} (n {len(dd)}); "
                  f"senators vs NOMINATE {spearmanr(A.mm, A.nominate).statistic:.2f} / {spearmanr(A.dav, A.nominate).statistic:.2f} / {spearmanr(A.hier, A.nominate).statistic:.2f} (n {len(A)}).",
                  f"- Within-show dispersion (SD of shrunken passage offsets): median {sh.disp.median():.2f}, IQR {sh.disp.quantile(.25):.2f}-{sh.disp.quantile(.75):.2f}; "
                  f"Spearman with one-sidedness `inten` {spearmanr(di.disp, di.inten).statistic:+.2f}, with |position| {spearmanr(sh.disp, sh.hier_z.abs()).statistic:+.2f} (n {len(di)}).",
                  "", "Most and least dispersed shows: " + ", ".join(f"{so.show.get(s, s)} ({v:.2f})" for s, v in sh.nlargest(4, 'disp')[['show_id', 'disp']].values) + " | " +
                  ", ".join(f"{so.show.get(s, s)} ({v:.2f})" for s, v in sh.nsmallest(4, 'disp')[['show_id', 'disp']].values), ""]
        big = sh.assign(dz=(sh.dav_z - sh.mm_z).abs()).nlargest(5, "dz")
        lines += ["Shows that move most between MM and Davidson (|dz|): " + ", ".join(f"{so.show.get(s, s)} ({v:.2f})" for s, v in big[['show_id', 'dz']].values) + ".", ""]
        out.append(df)
    allf = pd.concat(out); allf.to_csv(ROOT / "results/pairwise/positions_davidson.csv", index=False)
    lines += ["## Reading", "",
              "- If g is clearly positive and nu matches the observed tie rate, the half-win MM fit was relying on the both-orderings design to cancel a real position bias; the Davidson fit models it instead. "
              "Agreement between the two sets of positions tells us whether anything substantive changes.",
              "- The hierarchical model's dispersion is a candidate operationalisation of one-sidedness from the same measure, but with the pilot design each passage enters only 2-4 comparisons, so the passage offsets shrink to the floor and the dispersion is not estimable. Estimating it needs a design that compares passages of the same show against the ruler repeatedly.", ""]
    (ROOT / "results/pairwise_bt_models.md").write_text("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
