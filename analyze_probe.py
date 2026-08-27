"""Aggregate the window-versus-topology probe and emit the LaTeX table."""
import json
import numpy as np
from scipy import stats

rows = [json.loads(l) for l in open('/home/claude/work/results/context_probe.jsonl')]
MODELS = ['mlp', 'deepsets', 'settrans', 'adaptive_host']
by_m = {}
for r in rows:
    by_m.setdefault(r['m'], []).append(r)


def agg(rs, key):
    v = np.array([r[key]['macro_f1'] for r in rs])
    return v


print('%-3s %8s %8s   %s' % ('m', 'win.pur', 'grp.pur',
                             ' '.join('%-16s' % k for k in MODELS)))
tex = []
for m in sorted(by_m):
    rs = by_m[m]
    wp = np.mean([r['window_purity'] for r in rs])
    gp = np.mean([r['group_purity'] for r in rs])
    cells = []
    vals = {}
    for k in MODELS:
        v = agg(rs, k)
        vals[k] = v
        cells.append('%.3f±%.3f' % (v.mean(), v.std(ddof=1)))
    print('%-3d %8.3f %8.3f   %s' % (m, wp, gp, ' '.join('%-16s' % c for c in cells)))

    # graph minus the best relation-free context model, paired by seed
    best_free = 'settrans' if vals['settrans'].mean() >= vals['deepsets'].mean() else 'deepsets'
    d = vals['adaptive_host'] - vals[best_free]
    n = len(d)
    t, p = stats.ttest_rel(vals['adaptive_host'], vals[best_free])
    se = d.std(ddof=1) / np.sqrt(n)
    ci = stats.t.ppf(0.975, n - 1) * se
    print('     graph - best relation-free (%s) = %+.3f [%+.3f, %+.3f], p=%.3f'
          % (best_free, d.mean(), d.mean() - ci, d.mean() + ci, p))
    tex.append('%d & %.2f & %.2f & %s & %s & %s & %s & $%+.3f$ [$%+.3f$, $%+.3f$] \\\\' % (
        m, wp, gp,
        '%.3f\\,$\\pm$\\,%.3f' % (vals['mlp'].mean(), vals['mlp'].std(ddof=1)),
        '%.3f\\,$\\pm$\\,%.3f' % (vals['deepsets'].mean(), vals['deepsets'].std(ddof=1)),
        '%.3f\\,$\\pm$\\,%.3f' % (vals['settrans'].mean(), vals['settrans'].std(ddof=1)),
        '%.3f\\,$\\pm$\\,%.3f' % (vals['adaptive_host'].mean(), vals['adaptive_host'].std(ddof=1)),
        d.mean(), d.mean() - ci, d.mean() + ci))

body = ['\\begin{tabular}{@{}rrrccccl@{}}\\toprule',
        'Families & Window & Group & MLP & DeepSets & Window & Adaptive GNN & GNN $-$ best \\\\',
        'per window & purity & purity & (per flow) & (no graph) & attention & (host graph) '
        '& relation-free [95\\% CI] \\\\\\midrule']
body += tex
body += ['\\bottomrule', '\\end{tabular}', '']
open('/home/claude/paper/tables/tab_probe.tex', 'w').write('\n'.join(body))
print('\nwrote tables/tab_probe.tex')
