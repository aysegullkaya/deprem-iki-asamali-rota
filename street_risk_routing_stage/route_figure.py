"""Trade-off between route safety and detour for each Stage 2 model (from route_comparison.csv)."""
import os, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); R = pd.read_csv(f'{HERE}/results/route_comparison.csv', index_col=0)
R = R.drop('Shortest path (no damage information)')
tree = {'Random Forest', 'Extra Trees', 'HistGradientBoosting', 'LightGBM', 'CatBoost', 'XGBoost'}
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for m, r in R.iterrows():
    c = '#1F6FB2' if m in tree else ('#888888' if m.startswith('Rule') else '#E8862A')
    ax.scatter(100 * r['Extra length (median)'], 100 * r['Trips crossing damage'], s=60, color=c, zorder=3)
    ax.annotate(m, (100 * r['Extra length (median)'], 100 * r['Trips crossing damage']), xytext=(5, 3), textcoords='offset points', fontsize=8)
ax.scatter([], [], color='#1F6FB2', label='tree ensembles'); ax.scatter([], [], color='#E8862A', label='other learners'); ax.scatter([], [], color='#888888', label='distance rule')
ax.set_xlabel('median extra route length (%)'); ax.set_ylabel('trips entering a damaged street (%)')
ax.set_title('Shortest path without damage information: 50% of trips enter a damaged street', fontsize=9)
ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f'{HERE}/results/fig_route_tradeoff.png', dpi=200)
