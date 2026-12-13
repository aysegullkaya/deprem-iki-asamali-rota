"""Stage 2 · additional figures and analyses (English labels, new settings).

1. Copernicus EMS overview map (Kahramanmaraş, İzmir)
2. SHAP summary of the XGBoost risk model (trained on all of Kahramanmaraş)
3. Example trip: shortest vs risk-weighted route (out-of-fold XGBoost risk, 10-fold spatial CV)
4. İzmir risk map (model trained only on Kahramanmaraş)
5. Error propagation: Stage 1 building-class errors of the NEW SegFormer-B4 (100 epochs) applied to Stage 2 input
Outputs: results/  (png + extra_results.json)
"""
import os, json, time, warnings
import numpy as np, pandas as pd, geopandas as gpd, networkx as nx, osmnx as ox
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import LineString
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import xgboost as xgb, shap
from features import get, FEATS, DATA, load_raw

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
plt.rcParams.update({'font.size': 10, 'figure.facecolor': 'white', 'font.family': 'DejaVu Sans'})
N_FOLDS, BLOCK_M, SEED, ALPHA = 10, 1000, 0, 20
NICE = {'hw_rank': 'road class (0 motorway … 8 service)', 'length_m': 'segment length (m)', 'oneway': 'one-way',
        'n_destroyed_20m': 'destroyed buildings within 20 m', 'n_damaged_20m': 'damaged buildings within 20 m',
        'n_possibly_20m': 'possibly damaged within 20 m', 'n_destroyed_50m': 'destroyed buildings within 50 m',
        'n_damaged_50m': 'damaged buildings within 50 m', 'n_possibly_50m': 'possibly damaged within 50 m',
        'dist_destroyed_m': 'distance to nearest destroyed building (m)', 'dist_any_damage_m': 'distance to nearest damaged building (m)',
        'damage_per_100m': 'damaged buildings per 100 m'}

km, iz = get('kmaras'), get('izmir')
X, y = km[FEATS].astype(float), km.y.values.astype(int)
c = km.geometry.centroid
groups = (np.floor(c.x / BLOCK_M).astype(int) * 100000 + np.floor(c.y / BLOCK_M).astype(int)).values
SPW = (y == 0).sum() / y.sum()
XGB = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
           eval_metric='aucpr', scale_pos_weight=SPW, random_state=SEED, n_jobs=-1)
res = {}

# ---------- 1) Copernicus overview
fig, ax = plt.subplots(1, 2, figsize=(14, 6.3))
for a, city, title in zip(ax, ('kmaras', 'izmir'), ('Kahramanmaraş 2023 (EMSR648, AOI04)', 'İzmir 2020 (EMSR476, AOI01)')):
    aoi, roads, blds, _ = load_raw(city); crs = aoi.estimate_utm_crs()
    aoi.to_crs(crs).boundary.plot(ax=a, color='#10242B', linewidth=1)
    rd = roads.to_crs(crs); rd.plot(ax=a, color='#C9D1CD', linewidth=0.3)
    rd[rd.damage_gra != 'No visible damage'].plot(ax=a, color='#C0392B', linewidth=2.2)
    b = blds.to_crs(crs); b = b[b.damage_gra != 'No visible damage']
    for g, col in [('Possibly damaged', '#F4C542'), ('Damaged', '#E8862A'), ('Destroyed', '#7B1E1E')]:
        if (b.damage_gra == g).any():
            b[b.damage_gra == g].plot(ax=a, color=col, markersize=5, label=g.lower())
    a.set_axis_off(); a.set_title(title); a.legend(loc='lower left', fontsize=8, title='building damage', title_fontsize=8)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_ems_overview.png', dpi=200); plt.close()

# ---------- 2) SHAP
final = xgb.XGBClassifier(**XGB).fit(X, y)
sv = final.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
plt.figure(); shap.summary_plot(sv, X.rename(columns=NICE), show=False, max_display=10, plot_size=(9, 5.2))
plt.xlabel('SHAP value (impact on log-odds of damage)'); plt.tight_layout(); plt.savefig(f'{OUT}/fig_shap.png', dpi=200); plt.close()
imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False)
res['shap_mean_abs'] = imp.round(4).to_dict()

# ---------- out-of-fold XGBoost risk (same folds as compare_models.py), calibrated
folds = list(GroupKFold(N_FOLDS).split(X, y, groups))
fold_models = [(te, xgb.XGBClassifier(**XGB).fit(X.iloc[tr], y[tr])) for tr, te in folds]
def cv_score(Xp):
    s = np.zeros(len(Xp))
    for te, m in fold_models:
        s[te] = m.predict_proba(Xp.iloc[te])[:, 1]
    return s
oof = cv_score(X)
iso = IsotonicRegression(out_of_bounds='clip').fit(oof, y)
p, r, t = precision_recall_curve(y, oof); f = 2 * p * r / np.maximum(p + r, 1e-12); THR = float(t[np.argmax(f[:-1])])
top_reason = np.array(FEATS)[sv.argmax(1)]
res['flagged_top_reason'] = pd.Series(top_reason[oof >= THR]).value_counts().to_dict()

G = ox.convert.to_undirected(ox.load_graphml(os.path.join(DATA, 'kmaras_drive.graphml')))
key = list(zip(km.u, km.v, km.key)); truth = dict(zip(key, y))
def set_weights(score, name):
    rk, cl = dict(zip(key, iso.predict(score))), dict(zip(key, score >= THR))
    for u, v, k, d in G.edges(keys=True, data=True):
        d[name] = np.inf if cl[(u, v, k)] else d['length'] * (1 + ALPHA * rk[(u, v, k)])
for u, v, k, d in G.edges(keys=True, data=True):
    d['dmg'] = truth[(u, v, k)]; d['w_short'] = d['length']
set_weights(oof, 'w_risk')
def route(a, b, w):
    try: return nx.shortest_path(G, a, b, weight=w)
    except nx.NetworkXNoPath: return None
def walk(path, w):
    es = [min(G[a][b].values(), key=lambda d: d[w]) for a, b in zip(path[:-1], path[1:])]
    return sum(e['length'] for e in es), sum(e['dmg'] for e in es)
nodes = np.array([n for n in G.nodes if not any(d['dmg'] for _, _, d in G.edges(n, data=True))])

# ---------- 3) example trip
nd = ox.graph_to_gdfs(G, edges=False).to_crs(km.crs)
rng = np.random.default_rng(11); best = None
for _ in range(2500):
    a, b = rng.choice(nodes, 2, replace=False)
    if not 3000 < nd.loc[a].geometry.distance(nd.loc[b].geometry) < 5000: continue
    ps, pf = route(a, b, 'w_short'), route(a, b, 'w_risk')
    if ps is None or pf is None: continue
    (Ls, ds), (Lf, df) = walk(ps, 'w_short'), walk(pf, 'w_risk')
    if df == 0 and ds >= 3 and (best is None or ds > best[0]): best = (ds, ps, pf, Ls, Lf)
ds, ps, pf, Ls, Lf = best
line = lambda pth: gpd.GeoSeries([LineString([(nd.loc[n].geometry.x, nd.loc[n].geometry.y) for n in pth])], crs=km.crs)
ls, lf = line(ps), line(pf)
fig, ax = plt.subplots(figsize=(8.5, 7))
km.plot(ax=ax, color='#E9EDEA', linewidth=0.5)
kk = km.assign(risk=iso.predict(oof)).sort_values('risk')
kk.plot(ax=ax, column='risk', cmap='YlOrRd', vmin=0, vmax=0.6, linewidth=0.6 + 3 * kk.risk.clip(0, 0.6))
km[km.y == 1].plot(ax=ax, color='#7B1E1E', linewidth=1.2, linestyle=':')
ls.plot(ax=ax, color='#555555', linewidth=4, alpha=0.75, label=f'shortest route: {Ls / 1000:.1f} km, {ds} damaged segments')
lf.plot(ax=ax, color='#1F6FB2', linewidth=4, label=f'risk-weighted route: {Lf / 1000:.1f} km, 0 damaged segments')
ax.scatter(*ls.iloc[0].coords[0], s=110, c='k', zorder=5, label='start')
ax.scatter(*ls.iloc[0].coords[-1], s=200, marker='*', c='k', zorder=5, label='destination')
x0, y0, x1, y1 = pd.concat([ls, lf]).total_bounds
ax.set_xlim(x0 - 500, x1 + 500); ax.set_ylim(y0 - 500, y1 + 500); ax.set_axis_off(); ax.legend(loc='lower left', fontsize=8)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_route_example.png', dpi=200); plt.close()
res['example_route'] = {'shortest_km': Ls / 1000, 'shortest_damaged_segments': int(ds), 'safe_km': Lf / 1000}

# ---------- 4) İzmir map
iz_risk = iso.predict(final.predict_proba(iz[FEATS].astype(float))[:, 1])
_, _, bi, _ = load_raw('izmir'); bi = bi.to_crs(iz.crs); bi = bi[bi.damage_gra != 'No visible damage']
cx, cy = bi.geometry.x.median(), bi.geometry.y.median()
fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
iz.plot(ax=ax[0], color='#D5DDD8', linewidth=0.4); iz[iz.y == 1].plot(ax=ax[0], color='#C0392B', linewidth=3)
bi.plot(ax=ax[0], color='#10242B', markersize=25)
izr = iz.assign(risk=iz_risk).sort_values('risk')
iz.plot(ax=ax[1], color='#EEF1EE', linewidth=0.5)
izr.plot(ax=ax[1], column='risk', cmap='YlOrRd', vmin=0, vmax=0.6, linewidth=0.6 + 4 * izr.risk.clip(0, 0.6))
for a in ax: a.set_xlim(cx - 1800, cx + 1800); a.set_ylim(cy - 1800, cy + 1800); a.set_axis_off()
ax[0].set_title('Copernicus EMS: damaged roads (red), damaged buildings (dots)', fontsize=10)
ax[1].set_title(f'Predicted risk, model trained on Kahramanmaraş only (ROC-AUC {roc_auc_score(iz.y, iz_risk):.3f})', fontsize=10)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_izmir.png', dpi=200); plt.close()

# ---------- 5) error propagation with the NEW Stage 1 model (SegFormer-B4, 100 epochs, RescueNet test set)
M1 = {'Destroyed': (0.8450, 0.7097), 'Damaged': (0.7873, 0.5954), 'Possibly damaged': (0.7269, 0.7031)}   # (recall, precision)
LEVELS, SEEDS, TRIPS = [0, 1, 2], [0, 1, 2], 200
_, _, blds_all, _ = load_raw('kmaras'); blds_all = blds_all.to_crs(km.crs)
true_dmg, intact = blds_all[blds_all.damage_gra != 'No visible damage'], blds_all[blds_all.damage_gra == 'No visible damage']
edges = km[['geometry']]
def damage_features(pts):
    f = pd.DataFrame(index=edges.index)
    for rad in (20, 50):
        buf = gpd.GeoDataFrame(geometry=edges.buffer(rad), crs=km.crs)
        for g, tag in [('Destroyed', 'destroyed'), ('Damaged', 'damaged'), ('Possibly damaged', 'possibly')]:
            j = gpd.sjoin(buf, pts[pts.damage_gra == g][['geometry']], predicate='contains', how='left')
            f[f'n_{tag}_{rad}m'] = j.groupby(level=0).index_right.count()
    for g, tag in [('Destroyed', 'destroyed'), (None, 'any_damage')]:
        q = pts if g is None else pts[pts.damage_gra == g]
        near = gpd.sjoin_nearest(edges, q[['geometry']], distance_col='d', how='left')
        f[f'dist_{tag}_m'] = near.groupby(level=0).d.min().clip(upper=500)
    f['damage_per_100m'] = (f.n_destroyed_50m + f.n_damaged_50m) / (km.length_m / 100).clip(lower=0.2)
    out = km[FEATS].astype(float).copy(); out[f.columns] = f.fillna(0).values
    return out
def perturb(level, seed):
    if level == 0: return true_dmg
    rng = np.random.default_rng(seed); parts, pool, used = [], intact.sample(frac=1, random_state=seed), 0
    for g, (rec, prec) in M1.items():
        rec_l, prec_l = 1 - (1 - rec) * level, max(1 - (1 - prec) * level, 0.05)
        t = true_dmg[true_dmg.damage_gra == g]; kept = t[rng.random(len(t)) < rec_l]
        n_fp = int(round(len(kept) * (1 - prec_l) / prec_l))
        parts += [kept, pool.iloc[used:used + n_fp].assign(damage_gra=g)]; used += n_fp
    return gpd.GeoDataFrame(pd.concat(parts), crs=km.crs)
rng = np.random.default_rng(SEED); pairs = []
while len(pairs) < TRIPS:
    a, b = rng.choice(nodes, 2, replace=False)
    if nx.has_path(G, a, b): pairs.append((a, b))
base = np.mean([walk(route(a, b, 'w_short'), 'w_short')[1] > 0 for a, b in pairs])
rows = []
for lv in LEVELS:
    for sd in (SEEDS if lv else [0]):
        s = cv_score(damage_features(perturb(lv, sd)))
        set_weights(s, 'w_sens'); flag = s >= THR
        cross = np.mean([(lambda pth: walk(pth, 'w_sens')[1] > 0 if pth else False)(route(a, b, 'w_sens')) for a, b in pairs])
        rows.append({'level': lv, 'seed': sd, 'PR-AUC': average_precision_score(y, s), 'recall': y[flag].sum() / y.sum(),
                     'flagged': int(flag.sum()), 'trips_crossing': cross})
        print(rows[-1], flush=True)
E = pd.DataFrame(rows); agg = E.groupby('level').agg(['mean', 'std'])
res['error_propagation'] = {int(l): {k: [float(agg.loc[l, (k, 'mean')]), float(np.nan_to_num(agg.loc[l, (k, 'std')]))]
                                     for k in ('PR-AUC', 'recall', 'flagged', 'trips_crossing')} for l in LEVELS}
res['error_propagation_shortest'] = float(base); res['threshold'] = THR
labs = ['clean input', 'Stage 1 error (1×)', 'double error (2×)']
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
m_, s_ = agg['PR-AUC']['mean'].values, np.nan_to_num(agg['PR-AUC']['std'].values)
ax[0].bar(labs, m_, yerr=s_, capsize=5, color=['#1F6FB2', '#5B9BD5', '#9DC3E6'], width=0.55)
ax[0].axhline(y.mean(), color='#888', ls='--', lw=1)
for i, (v, e) in enumerate(zip(m_, s_)): ax[0].text(i, v + e + 0.015, f'{v:.3f}', ha='center')
ax[0].set_ylabel('PR-AUC'); ax[0].set_ylim(0, max(m_) * 1.3)
m_, s_ = 100 * agg['trips_crossing']['mean'].values, 100 * np.nan_to_num(agg['trips_crossing']['std'].values)
ax[1].bar(['shortest route'] + labs, [100 * base] + list(m_), yerr=[0] + list(s_), capsize=5, color=['#9AAFB0', '#1F6FB2', '#5B9BD5', '#9DC3E6'], width=0.55)
for i, v in enumerate([100 * base] + list(m_)): ax[1].text(i, v + 1.5, f'{v:.1f}%', ha='center')
ax[1].set_ylabel('trips crossing a damaged street (%)'); ax[1].tick_params(axis='x', labelsize=8)
for a in ax: a.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_error_propagation.png', dpi=200); plt.close()

json.dump(res, open(f'{OUT}/extra_results.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k != 'shap_mean_abs'}, indent=1, default=float))
print('DONE')
