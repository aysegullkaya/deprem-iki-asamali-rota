"""Aşama 2 · sokak kapanma riski için çok modelli karşılaştırma (gerçek veri: Copernicus EMS + OSM).

Önceki çalışmadan (ITS 2026 / Yunanistan) farklar:
  * 5 yerine 10 katlı mekânsal çapraz doğrulama (1 km blok, GroupKFold)
  * karar eşiği her dış katta, yalnızca eğitim bloklarında yapılan iç 3 katlı mekânsal CV ile seçilir (test sızıntısı yok)
  * XGBoost dışında 9 model + 2 taban çizgisi
Çıktılar: results/  (metrikler csv/json, ROC/PR eğrileri, karışıklık matrisleri, rota sonuçları)
"""
import os, json, time, warnings
import numpy as np, pandas as pd, networkx as nx, osmnx as ox
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
                             accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
                             matthews_corrcoef, balanced_accuracy_score)
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostClassifier
from features import get, FEATS, DATA

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)
N_FOLDS, N_INNER, BLOCK_M, SEED = 10, 3, 1000, 0
ALPHA, N_TRIPS = 20, 300
plt.rcParams.update({'font.size': 10, 'figure.facecolor': 'white', 'font.family': 'DejaVu Sans'})

km = get('kmaras'); iz = get('izmir')
X, y = km[FEATS].astype(float), km.y.values.astype(int)
Xi, yi = iz[FEATS].astype(float), iz.y.values.astype(int)
c = km.geometry.centroid
groups = (np.floor(c.x / BLOCK_M).astype(int) * 100000 + np.floor(c.y / BLOCK_M).astype(int)).values
SPW = (y == 0).sum() / y.sum()
print(f'Kahramanmaraş: {len(y):,} sokak, {y.sum()} hasarlı (%{100 * y.mean():.2f}), {len(np.unique(groups))} blok')

MODELS = {
    'Logistic Regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000)),
    'k-Nearest Neighbours': lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25, weights='distance')),
    'SVM (RBF)': lambda: make_pipeline(StandardScaler(), SVC(C=1.0, gamma='scale', class_weight='balanced')),
    'MLP': lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-3, max_iter=400,
                                                                                           early_stopping=True, random_state=SEED)),
    'Random Forest': lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight='balanced_subsample',
                                                     n_jobs=-1, random_state=SEED),
    'Extra Trees': lambda: ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight='balanced_subsample',
                                                   n_jobs=-1, random_state=SEED),
    'HistGradientBoosting': lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=4,
                                                                        class_weight='balanced', random_state=SEED),
    'LightGBM': lambda: lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                                          colsample_bytree=0.8, scale_pos_weight=SPW, random_state=SEED, verbose=-1, n_jobs=-1),
    'CatBoost': lambda: CatBoostClassifier(iterations=600, learning_rate=0.05, depth=5, auto_class_weights='Balanced',
                                          random_seed=SEED, verbose=0, thread_count=-1),
    'XGBoost': lambda: xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                                        min_child_weight=2, eval_metric='aucpr', scale_pos_weight=SPW, random_state=SEED, n_jobs=-1),
}


def score(m, Xp):
    return m.decision_function(Xp) if not hasattr(m, 'predict_proba') else m.predict_proba(Xp)[:, 1]


def best_f1_threshold(s, yt):
    p, r, t = precision_recall_curve(yt, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f[:-1])])


def cv_run(make):
    oof = np.zeros(len(y)); pred = np.zeros(len(y), int); fold_rows = []; t_fit = 0
    for k, (tr, te) in enumerate(GroupKFold(N_FOLDS).split(X, y, groups)):
        # iç mekânsal CV: eşik yalnızca eğitim bloklarından seçilir
        inner = np.zeros(len(tr))
        for itr, ite in GroupKFold(N_INNER).split(X.iloc[tr], y[tr], groups[tr]):
            inner[ite] = score(make().fit(X.iloc[tr[itr]], y[tr[itr]]), X.iloc[tr[ite]])
        thr = best_f1_threshold(inner, y[tr])
        t0 = time.time(); m = make().fit(X.iloc[tr], y[tr]); t_fit += time.time() - t0
        oof[te] = score(m, X.iloc[te]); pred[te] = (oof[te] >= thr).astype(int)
        yt, pt = y[te], pred[te]
        fold_rows.append(dict(fold=k + 1, n=len(te), pos=int(yt.sum()), thr=thr,
                              roc_auc=roc_auc_score(yt, oof[te]) if 0 < yt.sum() < len(yt) else np.nan,
                              pr_auc=average_precision_score(yt, oof[te]) if yt.sum() else np.nan,
                              f1=f1_score(yt, pt, zero_division=0), recall=recall_score(yt, pt, zero_division=0),
                              precision=precision_score(yt, pt, zero_division=0)))
    return oof, pred, pd.DataFrame(fold_rows), t_fit / N_FOLDS


def metrics_of(yt, s, p):
    tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
    return {'Accuracy': accuracy_score(yt, p), 'Balanced accuracy': balanced_accuracy_score(yt, p),
            'Precision': precision_score(yt, p, zero_division=0), 'Recall': recall_score(yt, p, zero_division=0),
            'F1': f1_score(yt, p, zero_division=0), 'MCC': matthews_corrcoef(yt, p),
            'ROC-AUC': roc_auc_score(yt, s), 'PR-AUC': average_precision_score(yt, s),
            'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn)}


# ---------- 1) Kahramanmaraş: 10 katlı mekânsal CV ----------
res, folds_all, oofs, preds, extra = [], [], {}, {}, {}
for name, make in MODELS.items():
    t0 = time.time()
    oof, pred, fr, tfit = cv_run(make)
    m = metrics_of(y, oof, pred)
    m.update({'Model': name, 'F1 (fold mean)': fr.f1.mean(), 'F1 (fold sd)': fr.f1.std(),
              'ROC-AUC (fold mean)': fr.roc_auc.mean(), 'ROC-AUC (fold sd)': fr.roc_auc.std(),
              'Train time (s)': tfit})
    # çıkarım hızı: tüm şehir için
    full = make().fit(X, y)
    t1 = time.time(); s_full = score(full, X); m['Inference (ms per 1000 streets)'] = 1000 * (time.time() - t1) / (len(X) / 1000)
    thr_full = best_f1_threshold(oof, y)
    # İzmir (görülmemiş şehir): tüm Kahramanmaraş ile eğitilmiş model, Kahramanmaraş OOF'tan seçilen eşik
    si = score(full, Xi); pi = (si >= thr_full).astype(int)
    extra[name] = {'izmir': {'ROC-AUC': roc_auc_score(yi, si), 'PR-AUC': average_precision_score(yi, si),
                             'Recall': recall_score(yi, pi, zero_division=0), 'Precision': precision_score(yi, pi, zero_division=0),
                             'F1': f1_score(yi, pi, zero_division=0), 'flagged': int(pi.sum()), 'caught': int(pi[yi == 1].sum())},
                   'thr_full': thr_full}
    res.append(m); fr['Model'] = name; folds_all.append(fr); oofs[name] = oof; preds[name] = pred
    print(f'{name:32s} ROC-AUC {m["ROC-AUC"]:.3f} PR-AUC {m["PR-AUC"]:.3f} F1 {m["F1"]:.3f} '
          f'R {m["Recall"]:.3f} P {m["Precision"]:.3f} | İzmir ROC {extra[name]["izmir"]["ROC-AUC"]:.3f} · {time.time() - t0:.0f}s', flush=True)

# taban çizgileri (eğitimsiz)
rule = -km.dist_any_damage_m.values
rnd = np.random.default_rng(SEED).random(len(y))
for name, s in [('Rule: distance to damage', rule), ('Random', rnd)]:
    thr = best_f1_threshold(s, y); p = (s >= thr).astype(int)
    m = metrics_of(y, s, p); m['Model'] = name; res.append(m)

R = pd.DataFrame(res).set_index('Model')
R.to_csv(f'{OUT}/kmaras_10fold_metrics.csv', float_format='%.4f')
pd.concat(folds_all).to_csv(f'{OUT}/kmaras_per_fold.csv', index=False, float_format='%.4f')
IZ = pd.DataFrame({k: v['izmir'] for k, v in extra.items()}).T
IZ.to_csv(f'{OUT}/izmir_transfer.csv', float_format='%.4f')
print(R[['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC', 'MCC']].round(3).to_string())
print(IZ.round(3).to_string())

# ---------- 2) Grafikler ----------
order = R.drop(['Random']).sort_values('PR-AUC', ascending=False).index
learned = [n for n in order if n in MODELS]
cols = plt.cm.tab10(np.linspace(0, 1, 10))
fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
for i, n in enumerate(learned):
    fpr, tpr, _ = roc_curve(y, oofs[n]); ax[0].plot(fpr, tpr, color=cols[i], lw=1.5, label=f'{n} ({R.loc[n, "ROC-AUC"]:.3f})')
    p, r, _ = precision_recall_curve(y, oofs[n]); ax[1].plot(r, p, color=cols[i], lw=1.5, label=f'{n} ({R.loc[n, "PR-AUC"]:.3f})')
fpr, tpr, _ = roc_curve(y, rule); ax[0].plot(fpr, tpr, 'k--', lw=1, label=f'Rule: distance ({R.loc["Rule: distance to damage", "ROC-AUC"]:.3f})')
p, r, _ = precision_recall_curve(y, rule); ax[1].plot(r, p, 'k--', lw=1, label=f'Rule: distance ({R.loc["Rule: distance to damage", "PR-AUC"]:.3f})')
ax[0].plot([0, 1], [0, 1], ':', color='grey'); ax[1].axhline(y.mean(), ls=':', color='grey')
ax[0].set(xlabel='False positive rate', ylabel='True positive rate (recall)', title='ROC curves (10-fold spatial CV)')
ax[1].set(xlabel='Recall', ylabel='Precision', title='Precision–recall curves')
ax[0].legend(fontsize=7.5, loc='lower right'); ax[1].legend(fontsize=7.5, loc='upper right')
plt.tight_layout(); plt.savefig(f'{OUT}/stage2_roc_pr.png', dpi=200); plt.close()

fig, axs = plt.subplots(2, 5, figsize=(16, 6.8))
for a, n in zip(axs.ravel(), learned):
    cm = confusion_matrix(y, preds[n], labels=[0, 1])
    a.imshow(cm / cm.sum(1, keepdims=True), cmap='Blues', vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, f'{v:,}', ha='center', va='center', fontsize=10, color='white' if cm[i, j] / cm[i].sum() > 0.5 else 'black')
    a.set_xticks([0, 1], ['intact', 'damaged']); a.set_yticks([0, 1], ['intact', 'damaged'])
    a.set_title(n, fontsize=9); a.set_xlabel('predicted', fontsize=8); a.set_ylabel('actual', fontsize=8)
plt.suptitle('Confusion matrices, Kahramanmaraş, 10-fold spatial CV (threshold chosen by inner CV)')
plt.tight_layout(); plt.savefig(f'{OUT}/stage2_confusion.png', dpi=200); plt.close()

# ---------- 3) Rota: her modelin riskiyle 300 rastgele yolculuk ----------
G = ox.convert.to_undirected(ox.load_graphml(os.path.join(DATA, 'kmaras_drive.graphml')))
key = list(zip(km.u, km.v, km.key)); truth = dict(zip(key, y))
for u, v, k, d in G.edges(keys=True, data=True):
    d['dmg'] = truth[(u, v, k)]; d['w_short'] = d['length']
nodes = np.array([n for n in G.nodes if not any(d['dmg'] for _, _, d in G.edges(n, data=True))])
rng = np.random.default_rng(SEED); pairs = []
while len(pairs) < N_TRIPS:
    a, b = rng.choice(nodes, 2, replace=False)
    if nx.has_path(G, a, b): pairs.append((a, b))


def walk(p, w):
    es = [min(G[a][b].values(), key=lambda d: d[w]) for a, b in zip(p[:-1], p[1:])]
    return sum(e['length'] for e in es), sum(e['dmg'] for e in es)


def trips(w):
    out = []
    for a, b in pairs:
        try:
            p = nx.shortest_path(G, a, b, weight=w); out.append(walk(p, w))
        except nx.NetworkXNoPath:
            out.append((np.nan, np.nan))
    return np.array(out, float)


base = trips('w_short')
route_rows = [{'Model': 'Shortest path (no damage information)', 'Trips crossing damage': np.mean(base[:, 1] > 0),
               'Extra length (median)': 0.0, 'No route': 0.0}]
for n in learned + ['Rule: distance to damage']:
    s = oofs[n] if n in oofs else rule
    thr = extra[n]['thr_full'] if n in extra else best_f1_threshold(rule, y)
    riskc = IsotonicRegression(out_of_bounds='clip').fit(s, y).predict(s)   # kalibre risk (0–1)
    rk, closed = dict(zip(key, riskc)), dict(zip(key, s >= thr))
    for u, v, k, d in G.edges(keys=True, data=True):
        d['w_m'] = np.inf if closed[(u, v, k)] else d['length'] * (1 + ALPHA * rk[(u, v, k)])
    t0 = time.time(); r = trips('w_m'); ms = 1000 * (time.time() - t0) / N_TRIPS
    ok = ~np.isnan(r[:, 0])
    route_rows.append({'Model': n, 'Trips crossing damage': np.mean(r[ok, 1] > 0),
                       'Extra length (median)': np.median(r[ok, 0] / base[ok, 0] - 1), 'No route': 1 - ok.mean(),
                       'ms per route': ms})
np.savez(f'{OUT}/oof_scores.npz', y=y, rule=rule, thr=np.array([extra[n]['thr_full'] for n in learned]), names=np.array(learned), **{f'm{i}': oofs[n] for i, n in enumerate(learned)})
RT = pd.DataFrame(route_rows).set_index('Model')
RT.to_csv(f'{OUT}/route_comparison.csv', float_format='%.4f')
print(RT.round(3).to_string())

json.dump({'n_streets': int(len(y)), 'n_damaged': int(y.sum()), 'base_rate': float(y.mean()),
           'n_blocks': int(len(np.unique(groups))), 'folds': N_FOLDS, 'inner_folds': N_INNER, 'trips': N_TRIPS,
           'izmir_streets': int(len(yi)), 'izmir_damaged': int(yi.sum())},
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('BİTTİ')
