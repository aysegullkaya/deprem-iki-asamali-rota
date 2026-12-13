"""Stage 2 · extra analyses: fold-level statistics and the Samos preparedness map (English labels).
Outputs: results/fig_fold_box.png, results/fig_samos.png, results/extra_results2.json
"""
import os, json, warnings
import numpy as np, pandas as pd, networkx as nx, osmnx as ox, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon
from features import DATA

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'results')
plt.rcParams.update({'font.size': 10, 'figure.facecolor': 'white', 'font.family': 'DejaVu Sans'})
res = {}

# ---------- 1) fold-level comparison (10 spatial folds)
F = pd.read_csv(f'{OUT}/kmaras_per_fold.csv')
P = F.pivot(index='fold', columns='Model', values='pr_auc').dropna()
order = P.median().sort_values(ascending=False).index.tolist()
stat, p = friedmanchisquare(*[P[m] for m in order])
ranks = P.rank(axis=1, ascending=False).mean().sort_values()
res['friedman'] = {'chi2': float(stat), 'p': float(p), 'n_folds': int(len(P)), 'mean_rank': ranks.round(2).to_dict()}
ref = 'XGBoost'; rows = []
for m in order:
    if m == ref: continue
    w = wilcoxon(P[m], P[ref])
    rows.append({'model': m, 'median_diff': float((P[m] - P[ref]).median()), 'p': float(w.pvalue)})
W = pd.DataFrame(rows).sort_values('p').reset_index(drop=True)
k = len(W); W['p_holm'] = np.maximum.accumulate(np.minimum(1.0, (k - np.arange(k)) * W.p.values))   # Holm step-down
res['wilcoxon_vs_xgboost'] = W.to_dict('records')
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.boxplot([P[m] for m in order], labels=order, showmeans=True, meanprops=dict(marker='^', markerfacecolor='#E8862A', markeredgecolor='#E8862A'))
for i, m in enumerate(order):
    ax.scatter(np.full(len(P), i + 1) + np.random.default_rng(i).uniform(-0.12, 0.12, len(P)), P[m], s=10, color='#2F5D6A', alpha=0.6, zorder=3)
ax.set_ylabel('PR-AUC per spatial fold'); ax.tick_params(axis='x', rotation=35)
for t in ax.get_xticklabels(): t.set_ha('right')
ax.set_title(f'Friedman χ² = {stat:.1f}, p = {p:.2g} ({len(P)} folds)', fontsize=10)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_fold_box.png', dpi=200); plt.close()
print(json.dumps(res['friedman'], indent=1)); print(W.round(4).to_string())

# ---------- 2) Samos preparedness: single links to the hospital (no damage assumed)
HOSP = (37.76184, 26.96969)       # Samos General Hospital (OpenStreetMap)
Gs = ox.load_graphml(os.path.join(DATA, 'samos_drive.graphml'))
S = nx.Graph(ox.convert.to_undirected(Gs)); S = S.subgraph(max(nx.connected_components(S), key=len)).copy()
h = ox.distance.nearest_nodes(Gs, HOSP[1], HOSP[0])
crit = []
for u, v in nx.bridges(S):
    H = S.copy(); H.remove_edge(u, v); reach = nx.node_connected_component(H, h)
    cut = [n for n in S.nodes if n not in reach]
    crit.append({'u': u, 'v': v, 'cut': cut, 'km': sum(d['length'] for _, _, d in S.subgraph(cut).edges(data=True)) / 1000})
crit = pd.DataFrame(crit).sort_values('km', ascending=False).reset_index(drop=True)
se = ox.graph_to_gdfs(ox.convert.to_undirected(Gs), nodes=False).reset_index(); se = se.to_crs(se.estimate_utm_crs())
res['samos'] = {'road_km': float(se.length.sum() / 1000), 'bridges': int(len(crit)), 'top8_km': crit.km.head(8).round(1).tolist(),
                'bridges_cutting_over_1km': int((crit.km > 1).sum())}
fig, ax = plt.subplots(figsize=(9, 6))
se.plot(ax=ax, color='#B9C4C0', linewidth=0.6)
for i, r in crit.head(8).iterrows():
    se[se.u.isin(r.cut) & se.v.isin(r.cut)].plot(ax=ax, color='#E8862A', linewidth=1.1, alpha=0.6)
    e = se[((se.u == r.u) & (se.v == r.v)) | ((se.u == r.v) & (se.v == r.u))].iloc[[0]]
    e.plot(ax=ax, color='#C0392B', linewidth=5)
    pt = e.geometry.iloc[0].interpolate(0.5, normalized=True)
    ax.annotate(str(i + 1), (pt.x, pt.y), xytext=(6, 6), textcoords='offset points', fontsize=11, fontweight='bold', color='#7B1E1E')
hp = gpd.GeoSeries(gpd.points_from_xy([HOSP[1]], [HOSP[0]]), crs=4326).to_crs(se.crs).iloc[0]
ax.scatter(hp.x, hp.y, s=250, marker='P', color='#1F6FB2', zorder=6, label='Samos General Hospital')
ax.plot([], [], color='#C0392B', lw=5, label='single link to the hospital (top 8)')
ax.plot([], [], color='#E8862A', lw=2, label='network cut off if that link closes')
ax.legend(loc='lower left', fontsize=9); ax.set_axis_off()
plt.tight_layout(); plt.savefig(f'{OUT}/fig_samos.png', dpi=200); plt.close()
print(res['samos'])
json.dump(res, open(f'{OUT}/extra_results2.json', 'w'), indent=1, default=float)
print('DONE')
