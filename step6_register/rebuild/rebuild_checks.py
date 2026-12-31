"""Parts 1c and 1d of the December 2026 rebuild: agreement of the rebuilt show measures with the frozen mfte_z, and the
stability checks of results/mfte_stability_checks.md (A ICC, B quarter fixed effects, C eight-event study with 300
placebo dates, D3 within-show conversational share) for each measure.

Reads step7_audience/inputs/rebuild/mfte_{show_scores,episode_rates}_<measure>.csv; writes
data/output/rebuild/checks_1c.md, checks_1d.md, movers_<measure>.csv and figures/data/address_ranking_194_rebuild.csv.

    .venv/bin/python step6_register/rebuild/rebuild_checks.py [--measures full host monologue monologue15 monologue60] [--placebos 300]
"""
import argparse, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "step7_audience/inputs/rebuild"; REB = ROOT / "data/output/rebuild"
REF = pd.read_csv(ROOT / "data/output/dirz_reference_scale.csv", dtype={"show_id": str}).show_id.tolist()
FROZEN = pd.read_csv(ROOT / "step7_audience/inputs/mfte_show_scores.csv", dtype={"show_id": str})[["show_id", "mfte_z"]].rename(columns={"mfte_z": "frozen_z"})
D = pd.read_csv(ROOT / "step7_audience/inputs/directive_final.csv", dtype={"show_id": str})[["show_id", "show", "lean", "side", "avg_host_cfscore", "solo"]]
T = pd.read_csv(ROOT / "data/output/corpus_episode_table.csv", usecols=["show_id", "episode_id", "pub_date"], dtype={"show_id": str, "episode_id": str})
T["dt"] = pd.to_datetime(T.pub_date, utc=True, errors="coerce").dt.tz_localize(None)
EVENTS = [("2020-11-03", "2020 election"), ("2021-01-06", "6 January"), ("2022-06-24", "Dobbs"), ("2022-11-08", "2022 midterm"),
          ("2024-07-13", "assassination attempt"), ("2024-07-21", "Biden withdrawal"), ("2024-11-05", "2024 election"), ("2025-01-20", "2025 inauguration")]
STYLE = ["T61", "T12", "T57", "T39", "T28", "T60", "T46", "T9", "T16", "T32", "T44", "T7", "T48", "T33", "T30"]   # results/mfte_stability_checks.md D2
rng = np.random.default_rng(5)
z = lambda s: (s - s.mean()) / s.std(ddof=0)


def md(df):
    """markdown table without the tabulate dependency"""
    cols = list(df.columns); out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def conv_share():
    """Episode-level conversational (style-topic) share from the 75-topic LDA on 500-word chunks (topic arm)."""
    L = pd.read_csv(ROOT / "topic_arm/output/lda_doctopic_k75_500.csv"); C = pd.read_csv(ROOT / "topic_arm/output/chunks_500_nolemma.csv", usecols=["collection_id", "episode_id", "chunk_id", "n_words"], dtype=str)
    L["conv"] = L[STYLE].sum(axis=1); L = L.merge(C, on="chunk_id"); L["n_words"] = L.n_words.astype(float)
    e = L.groupby(["collection_id", "episode_id"]).apply(lambda g: np.average(g.conv, weights=g.n_words), include_groups=False).rename("conv").reset_index()
    return e.rename(columns={"collection_id": "show_id"})


def auc(x, y):   # Mann-Whitney AUC of x for y==1
    a, b = x[y == 1], x[y == 0]
    return stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))


def part_1c(m, lines):
    S = pd.read_csv(IN / f"mfte_show_scores_{m}.csv", dtype={"show_id": str}); S = S[S.show_id.isin(REF)].merge(FROZEN, on="show_id").merge(D, on="show_id", how="left")
    S["diff"] = S.mfte_z - S.frozen_z
    r, rho = stats.pearsonr(S.mfte_z, S.frozen_z)[0], stats.spearmanr(S.mfte_z, S.frozen_z)[0]
    a, b = S.loc[S.lean == "R", "mfte_z"], S.loc[S.lean == "L", "mfte_z"]; d = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2); p = stats.ttest_ind(a, b, equal_var=False)[1]
    ok = S.avg_host_cfscore.notna(); rd = stats.pearsonr(S.loc[ok, "mfte_z"], S.loc[ok, "avg_host_cfscore"])[0]
    A = auc(S.mfte_z.values, (S.lean == "R").astype(int).values)
    lines += [f"### {m}", "", f"reference shows scored {len(S)} of 194; r with frozen mfte_z {r:.3f} (Spearman {rho:.3f}); mean difference new − frozen {S['diff'].mean():+.3f} SD (sd of differences {S['diff'].std():.3f}); "
              f"right − left gap d = {d:+.2f} (Welch p {p:.1e}, {len(a)} R / {len(b)} L); r with host DIME {rd:+.2f} (n {ok.sum()}); AUC for side {A:.2f}", ""]
    cols = ["show", "lean", "frozen_z", "mfte_z", "diff"] + [c for c in ("host_share", "mono30_share", "episodes") if c in S]
    up = S.nlargest(10, "diff")[cols]; dn = S.nsmallest(10, "diff")[cols]
    lines += ["ten largest movers up (new − frozen):", "", md(up), "", "ten largest movers down:", "", md(dn), ""]
    pd.concat([up.assign(direction="up"), dn.assign(direction="down")]).to_csv(REB / f"movers_{m}.csv", index=False)
    return S


def icc1(y, g):
    df = pd.DataFrame({"y": y, "g": g}); N = len(df); G = df.g.nunique(); n = df.groupby("g").size()
    gm = df.y.mean(); mb = df.groupby("g").y.mean()
    ssb = (n * (mb - gm) ** 2).sum(); ssw = ((df.y - df.g.map(mb)) ** 2).sum()
    msb, msw = ssb / (G - 1), ssw / (N - G); k0 = (N - (n ** 2).sum() / N) / (G - 1)
    icc = (msb - msw) / (msb + (k0 - 1) * msw); k = n.median()
    return icc, k * icc / (1 + (k - 1) * icc), k


def part_1d(m, lines, conv, n_placebo):
    E = pd.read_csv(IN / f"mfte_episode_rates_{m}.csv", dtype={"show_id": str, "episode_id": str}); E = E[E.show_id.isin(REF)].merge(T[["show_id", "episode_id", "dt"]], on=["show_id", "episode_id"], how="left")
    E["y"] = (z(E.vimp) + z(E.pp2)) / 2; E["y"] = E.y / E.y.std(ddof=0)   # episode address in SD units of the analysis episodes
    lines += [f"### {m}", "", f"episodes {len(E):,} | shows {E.show_id.nunique()} | dated {E.dt.notna().sum():,}", ""]
    for lab, col in (("composite", "y"), ("imperatives (VIMP)", "vimp"), ("second person (PP2)", "pp2")):
        i1, ik, k = icc1(E[col].values, E.show_id.values); lines.append(f"- A. ICC(1) {lab}: {i1:.3f}; ICC(1,k) at the median {k:.0f} episodes: {ik:.3f}")
    # B. two-way fixed effects, dated episodes 2018+
    B = E[E.dt.notna() & (E.dt >= "2018-01-01")].copy(); B["q"] = B.dt.dt.to_period("Q").astype(str)
    B["yw"] = B.y - B.groupby("show_id").y.transform("mean"); r2_show = 1 - (B.yw ** 2).sum() / ((B.y - B.y.mean()) ** 2).sum()
    Q = pd.get_dummies(B.q, drop_first=True).astype(float); Qw = Q - Q.groupby(B.show_id).transform("mean")
    import statsmodels.api as sm
    mq = sm.OLS(B.yw.values, Qw.values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(B.show_id)[0]})
    r2_within = 1 - (mq.resid ** 2).sum() / (B.yw ** 2).sum(); f = mq.f_test(np.eye(Qw.shape[1]))
    lines += ["", f"- B. Two-way fixed effects, {len(B):,} dated episodes 2018+, {B.q.nunique()} quarters: show fixed effects explain {100*r2_show:.1f}% of variance; quarter fixed effects add "
              f"{100*r2_within*(1-r2_show):.2f}% (within-show R2 {r2_within:.3f}); cluster-robust joint test F = {float(f.fvalue):.2f}, p = {float(f.pvalue):.3f}"]
    # C. event study with placebo dates
    dated = E[E.dt.notna()].copy()
    def shift(day, days=70):
        e0 = pd.Timestamp(day); w = dated[(dated.dt >= e0 - pd.Timedelta(days=days)) & (dated.dt <= e0 + pd.Timedelta(days=days))].copy()
        if len(w) < 100 or w.show_id.nunique() < 10:
            return np.nan, np.nan, len(w)
        w["post"] = (w.dt >= e0).astype(int); mdl = smf.ols("y ~ post + C(show_id)", data=w).fit(cov_type="cluster", cov_kwds={"groups": w.show_id})
        return mdl.params["post"], mdl.pvalues["post"], len(w)
    lo, hi = pd.Timestamp("2018-07-01"), pd.Timestamp("2026-04-01")
    pl = []
    for _ in range(n_placebo):
        d0 = lo + pd.Timedelta(days=int(rng.integers(0, (hi - lo).days))); s_, _, n_ = shift(d0.strftime("%Y-%m-%d"))
        if not np.isnan(s_): pl.append(s_)
    pl = np.array(pl)
    lines += ["", f"- C. Event study (show fixed effects, post minus pre within ±70 days, SEs clustered by show); placebo distribution from {len(pl)} random dates: sd {pl.std():.3f}, 95% range [{np.percentile(pl, 2.5):+.3f}, {np.percentile(pl, 97.5):+.3f}] SD", "",
              "| event | shift (SD of episode address) | cluster p | episodes | placebo rank |", "|---|---|---|---|---|"]
    for day, lab in EVENTS:
        s_, p_, n_ = shift(day); rank = (np.abs(pl) >= abs(s_)).mean() if not np.isnan(s_) else np.nan
        lines.append(f"| {lab} | {s_:+.3f} | {p_:.2f} | {n_:,} | {rank:.2f} |")
    # D3. conversational share within show
    X = E.merge(conv, on=["show_id", "episode_id"]); X["conv10"] = 10 * X.conv
    if len(X) > 500:
        md = smf.ols("y ~ conv10 + C(show_id)", data=X).fit(cov_type="cluster", cov_kwds={"groups": X.show_id})
        yw = X.y - X.groupby("show_id").y.transform("mean"); cw = X.conv10 - X.groupby("show_id").conv10.transform("mean"); r2w = np.corrcoef(yw, cw)[0, 1] ** 2
        sm_ = X.groupby("show_id").agg(y=("y", "mean"), conv=("conv", "mean")); rb = stats.pearsonr(sm_.y, sm_.conv)[0]
        lines += ["", f"- D3. Conversational share versus address, {len(X):,} episodes with topic proportions, {X.show_id.nunique()} shows: within show, +10 points conversational share -> address {md.params['conv10']:+.3f} SD "
                  f"(cluster p {md.pvalues['conv10']:.3f}), within R2 {r2w:.3f}; between shows r(conversational share, address) = {rb:+.2f}"]
    lines.append("")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--measures", nargs="+", default=["frozen", "full", "host", "monologue", "monologue15", "monologue60"]); ap.add_argument("--placebos", type=int, default=300)
    a = ap.parse_args(); t0 = time.time()
    meas = [m for m in a.measures if (IN / f"mfte_show_scores_{m}.csv").exists()]
    L1 = ["# 1c. Agreement of the rebuilt show measures with the frozen mfte_z (194 reference shows)", ""]; tables = {}
    for m in meas:
        tables[m] = part_1c(m, L1)
    # figure-ready ranking
    R = D[D.show_id.isin(REF)][["show_id", "show", "lean"]].merge(FROZEN, on="show_id", how="left")
    for m in [m for m in meas if m != "frozen"]:
        S = pd.read_csv(IN / f"mfte_show_scores_{m}.csv", dtype={"show_id": str})
        keep = ["show_id", "mfte_z"] + [c for c in ("host_share", "mono30_share", "episodes") if c in S and m == "host"]
        R = R.merge(S[keep].rename(columns={"mfte_z": f"{m}_z"}), on="show_id", how="left")
    if (IN / "listener_directed_show_scores.csv").exists():
        R = R.merge(pd.read_csv(IN / "listener_directed_show_scores.csv", dtype={"show_id": str})[["show_id", "listener_share", "listener_z"]], on="show_id", how="left")
    (ROOT / "figures/data").mkdir(parents=True, exist_ok=True); R.sort_values(f"{meas[0]}_z" if "host" not in meas else "host_z", ascending=False).to_csv(ROOT / "figures/data/address_ranking_194_rebuild.csv", index=False)
    (REB / "checks_1c.md").write_text("\n".join(L1) + "\n"); print("\n".join(L1))
    conv = conv_share(); L2 = ["# 1d. Stability of the rebuilt measures (analysis shows' episodes)", ""]
    for m in meas:
        part_1d(m, L2, conv, a.placebos); print(f"1d {m} done {time.time()-t0:.0f}s", flush=True)
    (REB / "checks_1d.md").write_text("\n".join(L2) + "\n"); print("\n".join(L2))
