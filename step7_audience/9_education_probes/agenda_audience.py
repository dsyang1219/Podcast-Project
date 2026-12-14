"""Does a show's coverage agenda predict who listens? Pooled maximal Kettering match (Y1 + Y2), the same frame,
controls and inference as edu_consequences.py (party dummies, attention, age, share of named shows leaning right,
year indicator; cluster = show; CR2 p with Satterthwaite df / wild cluster bootstrap p).

Exposure = mean over the shows a respondent named of the show's agenda share (show-level mean over its coded
show-years, data/output/agenda/show_year_shares_wide.csv), standardised over the corpus shows so a unit is one
corpus SD. Agenda quantities: elections-and-scandals share, politics-without-policy share (general politics +
media criticism), policy share, concentration (HHI over all codes), plus scandals alone, media criticism alone, ads.
Pre-specified outcomes: election distrust, institutional cynicism, education. Exploratory: the pooled item list,
BH within each exposure.

Models: agenda alone; net of one-sidedness (inten_z); net of one-sidedness and address (x). Output:
step7_audience/outputs/agenda_audience.log and results/agenda_audience.md.
"""
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
src = open('step7_audience/9_education_probes/edu_consequences.py').read().split('a_edu=fit(')[0]
exec(src)
from statsmodels.stats.multitest import multipletests  # noqa: E402

W = pd.read_csv('data/output/agenda/show_year_shares_wide.csv', dtype={'collection_id': str})
W['pwp'] = W['politics without policy']; W['es'] = W['elections and scandals']; W['ents'] = W['entertainment and personal']; W['ads'] = W['ads and housekeeping']
AG = {'es': 'elections and scandals share', 'pwp': 'politics without policy (general politics + media criticism)', 'policy': 'policy share',
      'hhi': 'agenda concentration (HHI)', '20b': 'scandals and investigations alone', 'M': 'media criticism alone', 'P': 'general politics alone', 'ads': 'ads and housekeeping', 'ents': 'entertainment and personal'}
show = W.groupby('collection_id')[list(AG)].mean()
Z = (show - show.mean()) / show.std(ddof=0)                      # corpus-SD units
Z.columns = [c + '_ag' for c in Z.columns]; Z = Z.reset_index().rename(columns={'collection_id': 'show_id'})

y1 = pd.read_csv('data/external/kettering/y1_match_maximal.csv', dtype={'show_id': str}); y2 = pd.read_csv('data/external/kettering/y2/y2_match_maximal.csv', dtype={'show_id': str}); y2['resp'] += 10**6
agg = pd.concat([y1, y2]).merge(Z, on='show_id').groupby('resp')[[c for c in Z.columns if c != 'show_id']].mean().reset_index()
R = R.merge(agg, on='resp', how='left')
print(f"listeners with agenda exposure: {R.es_ag.notna().sum()} of {len(R)} in {R.show_id.nunique()} shows")

out = []
def P(s=''): print(s); out.append(s)

# ---- show-level correlations among exposures and with the other show measures
sl = R.groupby('show_id').agg(n=('resp', 'size'), **{c: (c, 'first') for c in [k + '_ag' for k in AG]}, inten=('inten_z', 'first'), address=('x', 'first'), right=('share_right', 'first')).reset_index()
P("## Show-level correlations among the matched shows (n = %d)\n" % len(sl))
P("| | one-sidedness | address | right | " + " | ".join(AG) + " |"); P("|---|---|---|---|" + "---|" * len(AG))
for k in AG:
    c = sl[k + '_ag']
    P(f"| {k} | {c.corr(sl.inten):+.2f} | {c.corr(sl.address):+.2f} | {c.corr(sl.right):+.2f} | " + " | ".join(f"{c.corr(sl[j + '_ag']):+.2f}" for j in AG) + " |")

# ---- pre-specified outcomes
MAINY = [('elec_z', 'election distrust'), ('cyn4_z', 'institutional cynicism'), ('edu_z', 'education')]
P("\n## Pre-specified outcomes, pooled Y1 + Y2 (b per corpus SD of the agenda share; CR2 p / wild p)\n")
P("| exposure | outcome | alone | net of one-sidedness | net of one-sidedness + address | N / shows |"); P("|---|---|---|---|---|---|")
rows = []
for k, lab in AG.items():
    for y, yl in MAINY:
        a = fit(R, y, k + '_ag'); b = fit(R, y, k + '_ag', ('inten_z',)); c = fit(R, y, k + '_ag', ('inten_z', 'x'))
        rows.append(dict(exposure=k, outcome=y, b_alone=a['b'], p_alone=a['p2'], b_net=b['b'], p_net=b['p2'], pw_net=b['pw'], b_net2=c['b'], p_net2=c['p2']))
        P(f"| {lab} | {yl} | {a['b']:+.3f} ({a['p2']:.2f}/{a['pw']:.2f}) | {b['b']:+.3f} ({b['p2']:.2f}/{b['pw']:.2f}) | {c['b']:+.3f} ({c['p2']:.2f}/{c['pw']:.2f}) | {a['N']} / {a['G']} |")
pd.DataFrame(rows).to_csv('step7_audience/outputs/agenda_audience_main.csv', index=False)

# ---- does one-sidedness survive the agenda? (the reverse adjustment)
P("\n## One-sidedness net of each agenda share (does the agenda explain the one-sidedness link?)\n")
P("| agenda control | election distrust | cynicism | education |"); P("|---|---|---|---|")
base = {y: fit(R, y, 'inten_z') for y, _ in MAINY}
P("| none | " + " | ".join(f"{base[y]['b']:+.3f} ({base[y]['p2']:.2f})" for y, _ in MAINY) + " |")
for k, lab in AG.items():
    P(f"| {lab} | " + " | ".join((lambda r: f"{r['b']:+.3f} ({r['p2']:.2f})")(fit(R, y, 'inten_z', (k + '_ag',), B=200)) for y, _ in MAINY) + " |")

# ---- address net of the agenda (does the agenda explain the address -> education link?)
P("\n## Address on education, net of one-sidedness and each agenda share\n")
P("| agenda control | address b (CR2 p / wild p) | agenda b (CR2 p) |"); P("|---|---|---|")
r0 = fit(R, 'edu_z', 'x', ('inten_z',)); P(f"| none | {r0['b']:+.3f} ({r0['p2']:.2f}/{r0['pw']:.2f}) | |")
for k in ['es', 'pwp', 'M', '20b', 'P']:
    ra = fit(R, 'edu_z', 'x', ('inten_z', k + '_ag')); rk = fit(R, 'edu_z', k + '_ag', ('inten_z', 'x'), B=2)
    P(f"| {AG[k]} | {ra['b']:+.3f} ({ra['p2']:.2f}/{ra['pw']:.2f}) | {rk['b']:+.3f} ({rk['p2']:.2f}) |")
ra = fit(R, 'edu_z', 'x', ('inten_z', 'es_ag', 'pwp_ag')); P(f"| elections-and-scandals + politics-without-policy | {ra['b']:+.3f} ({ra['p2']:.2f}/{ra['pw']:.2f}) | |")

# ---- by year
P("\n## By survey year, net of one-sidedness\n")
P("| exposure | outcome | Y1 | Y2 |"); P("|---|---|---|---|")
for k in ['es', 'pwp', 'policy', 'hhi']:
    for y, yl in MAINY:
        r1 = fit(R[R.year == 1], y, k + '_ag', ('inten_z',), B=300); r2 = fit(R[R.year == 2], y, k + '_ag', ('inten_z',), B=300)
        P(f"| {AG[k]} | {yl} | {r1['b']:+.3f} ({r1['p2']:.2f}) | {r2['b']:+.3f} ({r2['p2']:.2f}) |")

# ---- exploratory item scan, BH within exposure
P("\n## Exploratory scan over the pooled items, net of one-sidedness (BH within exposure; items at q < .10)\n")
pooled = [q + '_z' for q in ITEMS if '(Y1)' not in ITEMS[q] and (q + '_z') in R.columns]
scan = []
for k in ['es', 'pwp', 'policy', 'hhi']:
    res = []
    for y in pooled:
        r = fit(R, y, k + '_ag', ('inten_z',), B=2)
        if np.isfinite(r['p2']): res.append(dict(exposure=k, item=y, label=ITEMS[y[:-2]], b=r['b'], p=r['p2'], N=r['N']))
    D = pd.DataFrame(res); D['q'] = multipletests(D.p, method='fdr_bh')[1]; scan.append(D)
    hits = D[D.q < .10].sort_values('q')
    P(f"**{AG[k]}**: {len(hits)} of {len(D)} items at q < .10" + ("" if hits.empty else " — " + "; ".join(f"{h.label} {h.b:+.2f} (p {h.p:.3f}, q {h.q:.2f})" for h in hits.itertuples())))
pd.concat(scan).to_csv('step7_audience/outputs/agenda_audience_scan.csv', index=False)

# ---- wider net: Y1-only items, pooled items without the one-sidedness control, behavioral traces
P("\n## Wider net\n")
y1items = [q + '_z' for q in ITEMS if '(Y1)' in ITEMS[q] and (q + '_z') in R.columns]
P("**Year-1-only items, net of one-sidedness (BH within exposure):**")
scan2 = []
for k in ['es', 'pwp', 'policy', 'hhi']:
    res = []
    for y in y1items:
        r = fit(R[R.year == 1], y, k + '_ag', ('inten_z',), B=2)
        if np.isfinite(r['p2']): res.append(dict(exposure=k, item=y, label=ITEMS[y[:-2]], b=r['b'], p=r['p2'], N=r['N']))
    D = pd.DataFrame(res); D['q'] = multipletests(D.p, method='fdr_bh')[1]; scan2.append(D)
    hits = D[D.q < .10].sort_values('q'); best = D.sort_values('p').head(2)
    P(f"- {AG[k]}: {len(hits)} of {len(D)} at q < .10; smallest p: " + "; ".join(f"{h.label} {h.b:+.2f} (p {h.p:.3f})" for h in best.itertuples()))
P("\n**Pooled items, agenda alone (no one-sidedness control; BH within exposure):**")
for k in ['es', 'pwp', 'policy', 'hhi']:
    res = []
    for y in pooled:
        r = fit(R, y, k + '_ag', B=2)
        if np.isfinite(r['p2']): res.append(dict(exposure=k, item=y, label=ITEMS[y[:-2]], b=r['b'], p=r['p2'], N=r['N']))
    D = pd.DataFrame(res); D['q'] = multipletests(D.p, method='fdr_bh')[1]; D['model'] = 'alone'; scan2.append(D)
    hits = D[D.q < .10].sort_values('q'); best = D.sort_values('p').head(3)
    P(f"- {AG[k]}: {len(hits)} of {len(D)} at q < .10" + ("; hits: " + "; ".join(f"{h.label} {h.b:+.2f} (p {h.p:.3f}, q {h.q:.2f})" for h in hits.itertuples()) if len(hits) else "; smallest p: " + "; ".join(f"{h.label} {h.b:+.2f} (p {h.p:.3f})" for h in best.itertuples())))
pd.concat(scan2).to_csv('step7_audience/outputs/agenda_audience_scan_wide.csv', index=False)
P("\n**Behavioral traces and composition, net of one-sidedness:**")
P("| exposure | sources named | names a mainstream outlet | age | household income | political attention |"); P("|---|---|---|---|---|---|")
for k in ['es', 'pwp', 'policy', 'hhi']:
    cells = []
    for y in ['n_src_z', 'mainstream_z', 'age', 'Q49_z', 'Q19_z']:
        r = fit(R, y, k + '_ag', ('inten_z',), B=200); cells.append(f"{r['b']:+.3f} ({r['p2']:.2f})")
    P(f"| {AG[k]} | " + " | ".join(cells) + " |")

# ---- show-level outcomes across the corpus (not audience): chart rank, persistence, reviews, cadence
so2 = pd.read_csv('data/output/show_level_outcomes.csv', dtype={'show_id': str}).merge(Z, on='show_id')
import statsmodels.api as sm
P("\n## Show-level outcomes across the corpus (n = %d shows with a chart record): partial correlation with each agenda share, controlling for lean (R dummy) and one-sidedness\n" % len(so2))
SO = [('log_rank', 'log mean chart rank (lower = better)'), ('persistence', 'chart persistence'), ('log_nrev', 'log Apple reviews'), ('mean_rating', 'mean rating'), ('share1', 'share of 1-star reviews'),
      ('log_epw', 'log episodes per week'), ('avg_episode_minutes', 'episode minutes'), ('ad_share', 'ad share (MFTE)'), ('outrage_z', 'outrage'), ('mfte_z', 'address')]
P("| outcome | " + " | ".join(AG[k] for k in ['es', 'pwp', 'policy', 'hhi', 'M']) + " |"); P("|---|" + "---|" * 5)
def pcorr(df, y, x):
    d = df[[y, x, 'R', 'inten']].dropna()
    if len(d) < 30: return np.nan, np.nan, len(d)
    Xc = sm.add_constant(d[['R', 'inten']].astype(float)); ry = sm.OLS(d[y].astype(float), Xc).fit().resid; rx = sm.OLS(d[x].astype(float), Xc).fit().resid
    from scipy.stats import pearsonr
    r = pearsonr(ry, rx); return r.statistic, r.pvalue, len(d)
for y, yl in SO:
    if y not in so2: continue
    cells = []
    for k in ['es', 'pwp', 'policy', 'hhi', 'M']:
        r, pv, n = pcorr(so2, y, k + '_ag'); cells.append(f"{r:+.2f} ({pv:.2f})" if np.isfinite(r) else "")
    P(f"| {yl} (n {n}) | " + " | ".join(cells) + " |")

hdr = ["# Coverage agenda and the audience\n",
       f"Pooled maximal Kettering match, {len(R)} listeners in {R.show_id.nunique()} shows (Y1 + Y2), same frame, controls and inference as the education probes (party dummies, attention, age, share of named shows leaning right, year; cluster = show; CR2 p with Satterthwaite df, wild cluster bootstrap p). Exposure = mean over named shows of the show's agenda share (show mean over coded years, standardised over the 219 corpus shows: b is per corpus SD). Agenda shares from step4_ideology/agenda.py on the random chunk sample; not yet validated against the gold sheet. Script step7_audience/9_education_probes/agenda_audience.py.\n"]
open('results/agenda_audience.md', 'w').write("\n".join(hdr + out) + "\n")
open('step7_audience/outputs/agenda_audience.log', 'w').write("\n".join(out) + "\n")
print("\nwrote results/agenda_audience.md")
