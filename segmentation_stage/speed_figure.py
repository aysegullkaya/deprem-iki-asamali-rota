"""Stage 1 speed–accuracy trade-off (from results/en/stage1_table.csv)."""
import os, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); T = pd.read_csv(f'{HERE}/results/en/stage1_table.csv', index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, k, lab in ((ax[0], 'mIoU', 'test mIoU'), (ax[1], 'BR IoU', 'blocked-road IoU')):
    for m, r in T.iterrows():
        a.scatter(r['ms per image'], r[k], s=12 + 2.2 * r['Params (M)'], color='#1F6FB2' if 'SegFormer' in m or 'UPerNet' in m else '#E8862A', alpha=0.8)
        a.annotate(m.replace(' (ResNet-101)', '').replace(' (ResNet-50)', ''), (r['ms per image'], r[k]), xytext=(5, 2), textcoords='offset points', fontsize=7)
    a.set_xlabel('inference time per 1024×768 frame (ms, L4)'); a.set_ylabel(lab); a.grid(alpha=0.3)
ax[0].scatter([], [], color='#1F6FB2', label='transformer / modern backbone'); ax[0].scatter([], [], color='#E8862A', label='ResNet CNN'); ax[0].legend(fontsize=7, loc='lower right')
plt.tight_layout(); plt.savefig(f'{HERE}/results/en/fig_s1_speed.png', dpi=200)
