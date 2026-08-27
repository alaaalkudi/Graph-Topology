"""Aggregate the purity sweep: does the graph earn its cost as windows stop being one class?"""
import json, numpy as np
from scipy import stats

rows = [json.loads(l) for l in open('/home/claude/work/results/purity_sweep.jsonl')]
MODELS = ['mlp', 'deepsets', 'settrans', 'adaptive_host']
LABEL = {'mlp': 'MLP (per flow)', 'deepsets': 'DeepSets (window, no graph)',
         'settrans': 'Window attention (no graph)', 'adaptive_host': 'Adaptive GNN (host graph)'}

by_il = {}
for r in rows:
    by_il.setdefault(r['interleave'], []).append(r)

print('%-3s %6s %6s %7s  %s' % ('il', 'purity', 'lab/w', 'oracle',
                                '  '.join('%-14s' % m for m in MODELS)))
tex = []
for il in sorted(by_il):
    rs = by_il[il]
    pur = np.mean([r['test_purity']['purity'] for r in rs])
    lab = np.mean([r['test_purity']['labels_per_window'] for r in rs])
    orc = np.mean([r['test_purity']['oracle_macro_f1'] for r in rs])
    cells, means = [], {}
    for m in MODELS:
        v = np.array([r[m]['macro_f1'] for r in rs if m in r])
        means[m] = v
        cells.append('%.3f±%.3f' % (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0))
    print('%-3d %6.3f %6.2f %7.3f  %s' % (il, pur, lab, orc, '  '.join('%-14s' % c for c in cells)))

    g, s = means['adaptive_host'], means['deepsets']
    n = min(len(g), len(s))
    d = g[:n] - s[:n]
    if n >= 2:
        t, p = stats.ttest_rel(g[:n], s[:n])
        se = d.std(ddof=1) / np.sqrt(n)
        ci = stats.t.ppf(0.975, n - 1) * se
        delta = '$%+.3f$ [$%+.3f$, $%+.3f$], $p=%.3f$' % (d.mean(), d.mean() - ci, d.mean() + ci, p)
    else:
        delta = '$%+.3f$' % d.mean()
    tex.append('%d & %.3f & %.2f & %.3f & %s & %s & %s & %s & %s \\\\' % (
        il, pur, lab, orc,
        '%.3f\\,$\\pm$\\,%.3f' % (means['mlp'].mean(), means['mlp'].std(ddof=1)),
        '%.3f\\,$\\pm$\\,%.3f' % (means['deepsets'].mean(), means['deepsets'].std(ddof=1)),
        '%.3f\\,$\\pm$\\,%.3f' % (means['settrans'].mean(), means['settrans'].std(ddof=1)),
        '%.3f\\,$\\pm$\\,%.3f' % (means['adaptive_host'].mean(), means['adaptive_host'].std(ddof=1)),
        delta))
    print('    graph - set = %+.4f' % d.mean())

body = ['\\begin{tabular}{@{}rrrrccccl@{}}\\toprule',
        'Attacks & Window & Labels & Oracle & MLP & DeepSets & Window & Adaptive GNN & GNN $-$ DeepSets \\\\',
        'per window & purity & /window & macro-F1 & (per flow) & (no graph) & attention & (host graph) & $\\Delta$ [95\\% CI], $p$ \\\\\\midrule']
body += tex
body += ['\\bottomrule', '\\end{tabular}', '']
open('/home/claude/paper/tables/tab_purity_sweep.tex', 'w').write('\n'.join(body))
print('\nwrote tables/tab_purity_sweep.tex')
