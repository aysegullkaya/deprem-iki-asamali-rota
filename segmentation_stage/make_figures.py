"""Stage 1 · English tables and figures from the Colab outputs (no GPU needed).

Input : segmentation_stage/results/<model>/{test_metrics.json, test_cm.npy, test_roc_hist.npz, history.json}
        (copy of Drive: ResQRoad_model/segmentation_comparison/)
Output: segmentation_stage/results/en/{stage1_table.csv, stage1_class_iou.csv, fig_s1_roc_pr.png, fig_s1_confusion.png,
        fig_s1_class_iou.png, fig_s1_curves.png}
"""
import os, json, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results'); OUT = os.path.join(SRC, 'en'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'figure.facecolor': 'white', 'font.family': 'DejaVu Sans'})
ORDER = ['segformer_b4', 'segformer_b4_e25', 'segformer_b2', 'upernet_convnext', 'deeplabv3p_r101', 'pspnet_r101', 'unet_scse_r50', 'fpn_r50']
NAME = {'segformer_b4': 'SegFormer-B4 (proposed)', 'segformer_b4_e25': 'SegFormer-B4 (25 epochs)', 'segformer_b2': 'SegFormer-B2', 'upernet_convnext': 'UPerNet + ConvNeXt-S',
        'deeplabv3p_r101': 'DeepLabV3+ (ResNet-101)', 'pspnet_r101': 'PSPNet (ResNet-101)', 'unet_scse_r50': 'U-Net + scSE (ResNet-50)',
        'fpn_r50': 'FPN (ResNet-50)'}
CLASSES = ['background', 'water', 'building (no damage)', 'building (minor)', 'building (major)', 'building (destroyed)',
           'vehicle', 'road (clear)', 'road (blocked)', 'tree', 'pool']
KEYS = {'Piksel doğruluğu (Accuracy)': 'Pixel accuracy', 'mIoU': 'mIoU', 'Makro kesinlik': 'Macro precision',
        'Makro duyarlılık': 'Macro recall', 'Makro F1': 'Macro F1', 'Kapalı yol kesinlik': 'BR precision',
        'Kapalı yol duyarlılık': 'BR recall', 'Kapalı yol F1': 'BR F1', 'Kapalı yol IoU': 'BR IoU', 'Açık yol IoU': 'CR IoU',
        'Kapalı yol ROC-AUC': 'BR ROC-AUC', 'Kapalı yol PR-AUC': 'BR PR-AUC', 'Açık yol ROC-AUC': 'CR ROC-AUC',
        'Açık yol PR-AUC': 'CR PR-AUC', 'Parametre (M)': 'Params (M)', 'Çıkarım (ms/görüntü)': 'ms per image',
        'Eğitim süresi (saat)': 'Train hours', 'Epoch': 'Epochs', 'En iyi epoch': 'Best epoch', 'GPU': 'GPU'}


def curves(h):
    neg, pos = h[0][::-1].cumsum(), h[1][::-1].cumsum()
    tpr, fpr = pos / max(pos[-1], 1), neg / max(neg[-1], 1)
    prec = pos / np.maximum(pos + neg, 1)
    return fpr, tpr, prec


done = [m for m in ORDER if os.path.exists(f'{SRC}/{m}/test_metrics.json')]
M = {m: json.load(open(f'{SRC}/{m}/test_metrics.json')) for m in done}
T = pd.DataFrame({NAME[m]: {KEYS.get(k, k): v for k, v in M[m]['summary'].items()} for m in done}).T
T.to_csv(f'{OUT}/stage1_table.csv', float_format='%.4f')
IOU = pd.DataFrame({NAME[m]: M[m]['per_class']['iou'] for m in done}, index=CLASSES).T
IOU.to_csv(f'{OUT}/stage1_class_iou.csv', float_format='%.4f')
for k in ('precision', 'recall', 'f1'):
    pd.DataFrame({NAME[m]: M[m]['per_class'][k] for m in done}, index=CLASSES).T.to_csv(f'{OUT}/stage1_class_{k}.csv', float_format='%.4f')
print(T[['Pixel accuracy', 'mIoU', 'Macro F1', 'BR precision', 'BR recall', 'BR F1', 'BR IoU', 'BR ROC-AUC', 'BR PR-AUC', 'Params (M)', 'ms per image', 'Epochs']].to_string())

cols = plt.cm.tab10(np.arange(len(done)))
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
def roc8(m):
    if os.path.exists(f'{SRC}/{m}/roc_points.json'):
        r = json.load(open(f'{SRC}/{m}/roc_points.json'))['8']
        return np.array(r['fpr']), np.array(r['tpr']), np.array(r['prec'])
    return curves(np.load(f'{SRC}/{m}/test_roc_hist.npz')['8'])


for i, m in enumerate(done):
    fpr, tpr, prec = roc8(m)
    s = M[m]['summary']
    ax[0].plot(fpr, tpr, color=cols[i], lw=1.6, label=f'{NAME[m]} ({s["Kapalı yol ROC-AUC"]:.3f})')
    ax[1].plot(tpr, prec, color=cols[i], lw=1.6, label=f'{NAME[m]} ({s["Kapalı yol PR-AUC"]:.3f})')
ax[0].plot([0, 1], [0, 1], ':', color='grey')
ax[0].set(xlabel='False positive rate', ylabel='True positive rate', title='Blocked road: ROC (pixel level, test set)')
ax[1].set(xlabel='Recall', ylabel='Precision', title='Blocked road: precision–recall')
for a in ax: a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_s1_roc_pr.png', dpi=200); plt.close()

nr = math.ceil(len(done) / 4)
fig, axs = plt.subplots(nr, 4, figsize=(20, 5.2 * nr))
for a in np.ravel(axs): a.axis('off')
for a, m in zip(np.ravel(axs), done):
    cm = np.load(f'{SRC}/{m}/test_cm.npy')[1:, 1:]; cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    a.axis('on'); a.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    a.set_xticks(range(10)); a.set_xticklabels(CLASSES[1:], rotation=90, fontsize=7)
    a.set_yticks(range(10)); a.set_yticklabels(CLASSES[1:], fontsize=7); a.set_title(NAME[m], fontsize=10)
    for (i, j), v in np.ndenumerate(cmn):
        if v >= 0.05: a.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6, color='white' if v > 0.5 else 'black')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_s1_confusion.png', dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(11, 0.55 * len(done) + 2))
v = IOU.iloc[:, 1:].values * 100
ax.imshow(v, cmap='YlGn', vmin=0, vmax=100, aspect='auto')
ax.set_xticks(range(v.shape[1])); ax.set_xticklabels(IOU.columns[1:], rotation=30, ha='right')
ax.set_yticks(range(len(done))); ax.set_yticklabels(IOU.index)
for (i, j), x in np.ndenumerate(v): ax.text(j, i, f'{x:.1f}', ha='center', va='center', fontsize=9)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_s1_class_iou.png', dpi=200); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for i, m in enumerate(done):
    h = json.load(open(f'{SRC}/{m}/history.json'))
    ax[0].plot([r['epoch'] for r in h], [r['loss'] for r in h], color=cols[i], label=NAME[m])
    ax[1].plot([r['epoch'] for r in h], [r['val_miou'] for r in h], color=cols[i], label=NAME[m])
ax[0].set(xlabel='epoch', ylabel='training loss'); ax[1].set(xlabel='epoch', ylabel='validation mIoU'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_s1_curves.png', dpi=200); plt.close()
print('models:', len(done), '→', OUT)
