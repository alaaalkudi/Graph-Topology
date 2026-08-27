"""Untouched-holdout test of the criterion, and the LaTeX table for it.

The holdout is a stride of CIC-DDoS2019 disjoint from every row the study used. Its test
split happens to contain only three distinct source and three destination hosts, against
238 and 293 in the slice the study used, so its endpoint-group partition is nearly the
window itself and its purity gap at W=2048 is +0.030 rather than +0.110. The criterion
therefore predicts that the graph advantage measured on the study's slice at that same
window size (+0.078, p=0.003) should not reappear here. The prediction was recorded in
results/holdout_prereg.json before any model was trained on these rows.
"""
import json
import numpy as np
from scipy import stats

HOLD = [json.loads(l) for l in open('/home/claude/work/results/hold.jsonl')]
CW = [json.loads(l) for l in open('/home/claude/work/results/ctxwin.jsonl')]
GP = json.load(open('/home/claude/work/results/endpoint_group_purity.json'))


def series(rows, model, dataset, W):
    return {r['seed']: r['multiclass']['macro_f1'] for r in rows
            if r['dataset'] == dataset and r['model'] == model and r['window'] == W}


def compare(D, A):
    ks = sorted(set(D) & set(A))
    d = np.array([D[k] for k in ks]); a = np.array([A[k] for k in ks])
    diff = a - d
    n = len(ks)
    t, p = stats.ttest_rel(a, d)
    try:
        _, pw = stats.wilcoxon(a, d)
    except ValueError:
        pw = float('nan')
    ci = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    return dict(n=n, d=d, a=a, diff=diff.mean(), lo=diff.mean() - ci, hi=diff.mean() + ci,
                t=t, p=p, pw=pw)


rows_tex = []
print('%-34s %6s %6s %6s %3s  %-14s %-14s %s'
      % ('slice', 'win', 'grp', 'gap', 'n', 'DeepSets', 'Adaptive GNN', 'GNN - DeepSets'))
for label, key, rows_src, dataset in [
        ("study's slice (W=2048)", 'ddos2019_W2048', CW, 'ddos2019'),
        ('untouched holdout (W=2048)', 'ddos2019hold_W2048', HOLD, 'ddos2019hold')]:
    g = GP[key]
    c = compare(series(rows_src, 'deepsets', dataset, 2048),
                series(rows_src, 'adaptive', dataset, 2048))
    print('%-34s %6.3f %6.3f %6.3f %3d  %.3f±%.3f   %.3f±%.3f   %+.3f [%+.3f,%+.3f] p=%.3f (Wilcoxon %.3f)'
          % (label, g['window'], g['group'], g['gap'], c['n'],
             c['d'].mean(), c['d'].std(ddof=1), c['a'].mean(), c['a'].std(ddof=1),
             c['diff'], c['lo'], c['hi'], c['p'], c['pw']))
    rows_tex.append('%s & %.3f & %.3f & $%+.3f$ & %d & %d & %.3f\\,$\\pm$\\,%.3f & %.3f\\,$\\pm$\\,%.3f '
                    '& $%+.3f$ [$%+.3f$, $%+.3f$], $p=%.3f$ \\\\'
                    % (label.replace(' (W=2048)', ''), g['window'], g['group'], g['gap'],
                       g['n_src'], g['n_dst'], c['n'] and c['d'].mean(), c['d'].std(ddof=1),
                       c['a'].mean(), c['a'].std(ddof=1),
                       c['diff'], c['lo'], c['hi'], c['p']))

body = ['\\begin{tabular}{@{}lrrrrrccl@{}}\\toprule',
        'Slice of CIC-DDoS2019 & Window & Group & Gap & Src & Dst & DeepSets & Adaptive GNN '
        '& GNN $-$ DeepSets \\\\',
        '($W=2048$, IP-only) & purity & purity & & hosts & hosts & (no graph) & (host graph) '
        '& $\\Delta$ [95\\% CI] \\\\\\midrule']
body += rows_tex
body += ['\\bottomrule', '\\end{tabular}', '']
open('/home/claude/paper/tables/tab_holdout.tex', 'w').write('\n'.join(body))
print('\nwrote tables/tab_holdout.tex')
