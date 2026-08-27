"""Figure: the predicted crossover between window pooling and graph topology.

Left panel  - macro-F1 of each model as window attribution purity falls while
              endpoint-group purity stays at 1.0.
Right panel - the graph's advantage over the best relation-free context model,
              with 95% confidence intervals over seeds, and the sign change.

Palette is Okabe-Ito with one darkened amber so every series clears 3:1 against the
page; every series also carries a distinct marker and dash pattern, so identity never
rests on colour alone (the figure must survive greyscale printing).
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

C = {'mlp': '#8A6A00', 'deepsets': '#009E73', 'settrans': '#0072B2', 'adaptive_host': '#D55E00'}
MK = {'mlp': 's', 'deepsets': 'o', 'settrans': '^', 'adaptive_host': 'D'}
DS = {'mlp': (0, (1, 1.6)), 'deepsets': (0, (5, 1.8)), 'settrans': (0, (3, 1.2, 1, 1.2)), 'adaptive_host': (0, ())}
LB = {'mlp': 'MLP (per flow)', 'deepsets': 'DeepSets', 'settrans': 'Window attention',
      'adaptive_host': 'Adaptive GNN (host graph)'}
ORDER = ['mlp', 'deepsets', 'settrans', 'adaptive_host']

rows = [json.loads(l) for l in open('/home/claude/work/results/context_probe.jsonl')]
by_m = {}
for r in rows:
    by_m.setdefault(r['m'], []).append(r)
ms = sorted(by_m)
wp = np.array([np.mean([r['window_purity'] for r in by_m[m]]) for m in ms])

plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1.25, 1]})

x = np.arange(len(ms))
for k in ORDER:
    mu = np.array([np.mean([r[k]['macro_f1'] for r in by_m[m]]) for m in ms])
    sd = np.array([np.std([r[k]['macro_f1'] for r in by_m[m]], ddof=1) for m in ms])
    ax.plot(x, mu, marker=MK[k], color=C[k], lw=1.6, ms=5, ls=DS[k], label=LB[k], zorder=3,
            markeredgecolor='white', markeredgewidth=0.6)
    ax.fill_between(x, mu - sd, mu + sd, color=C[k], alpha=0.13, lw=0, zorder=2)

ax.set_xticks(x)
ax.set_xticklabels(['%d\n%.2f' % (m, p) for m, p in zip(ms, wp)])
ax.set_xlabel('attack families per window  /  window attribution purity')
ax.set_ylabel('test macro-F1')
ax.set_xlim(-0.25, len(ms) - 1 + 0.25)
ax.set_ylim(0.28, 0.95)
ax.grid(axis='y', color='0.88', lw=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.set_title('Endpoint-group purity is 1.00 throughout', fontsize=8.5, loc='left', color='0.35')
ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.93), fontsize=7.2, frameon=False,
          handlelength=2.4, labelspacing=0.3, borderpad=0.2)

# ---- right panel: the advantage, with CIs ----
d_mu, d_lo, d_hi = [], [], []
for m in ms:
    rs = by_m[m]
    g = np.array([r['adaptive_host']['macro_f1'] for r in rs])
    free = np.maximum(np.array([r['deepsets']['macro_f1'] for r in rs]),
                      np.array([r['settrans']['macro_f1'] for r in rs]))
    d = g - free
    n = len(d)
    ci = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    d_mu.append(d.mean()); d_lo.append(d.mean() - ci); d_hi.append(d.mean() + ci)
d_mu = np.array(d_mu)

ax2.axhline(0, color='0.35', lw=0.9, zorder=1)
ax2.errorbar(x, d_mu, yerr=[d_mu - np.array(d_lo), np.array(d_hi) - d_mu],
             fmt='D', color='#D55E00', ms=5, lw=1.6, capsize=3, zorder=3,
             markeredgecolor='white', markeredgewidth=0.6)
ax2.plot(x, d_mu, color='#D55E00', lw=1.4, zorder=2)
ax2.set_xticks(x)
ax2.set_xticklabels(['%d' % m for m in ms])
ax2.set_xlabel('attack families per window')
ax2.set_ylabel('graph $-$ best relation-free')
ax2.grid(axis='y', color='0.88', lw=0.5, zorder=0)
ax2.set_axisbelow(True)
for s in ('top', 'right'):
    ax2.spines[s].set_visible(False)
ax2.set_xlim(-0.4, len(ms) - 0.6)
ax2.annotate('pooling wins', (0.66, 0.10), xycoords='axes fraction', fontsize=7.2, color='0.4')
ax2.annotate('topology wins', (0.05, 0.88), xycoords='axes fraction', fontsize=7.2, color='0.4')

fig.tight_layout()
fig.savefig('/home/claude/paper/figures/fig_criterion.pdf', bbox_inches='tight')
fig.savefig('/home/claude/paper/figures/fig_criterion.png', dpi=300, bbox_inches='tight')
print('wrote figures/fig_criterion.{pdf,png}')
