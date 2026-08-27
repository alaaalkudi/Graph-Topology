"""Out-of-sample test of the criterion on CIC-DDoS2019: does the graph's advantage over
relation-free pooling grow with the window, as the purity gap predicts?"""
import json
import numpy as np
from scipy import stats

CTX = [json.loads(l) for l in open('/home/claude/work/results/context.jsonl')]
CW = [json.loads(l) for l in open('/home/claude/work/results/ctxwin.jsonl')]
GP = json.load(open('/home/claude/work/results/endpoint_group_purity.json'))


def get(rows, model, W):
    return {r['seed']: r['multiclass']['macro_f1'] for r in rows
            if r['dataset'] == 'ddos2019' and r['model'] == model
            and r['window'] == W and r['endpoint'] == 'ip'}


# window purity / group purity, measured on the test split (results/group_purity.json)
PUR = {W: (GP['ddos2019_W%d' % W]['window'], GP['ddos2019_W%d' % W]['group'])
       for W in (512, 1024, 2048) if 'ddos2019_W%d' % W in GP}

tex = []
print('%-6s %6s %6s %6s  %-16s %-16s %s' % ('W', 'win', 'grp', 'gap', 'DeepSets', 'Adaptive GNN', 'GNN - DeepSets'))
for W, src in [(512, CTX), (1024, CW), (2048, CW)]:
    D, A = get(src, 'deepsets', W), get(src, 'adaptive', W)
    ks = sorted(set(D) & set(A))
    if not ks:
        continue
    d = np.array([D[k] for k in ks]); a = np.array([A[k] for k in ks])
    diff = a - d; n = len(ks)
    t, p = stats.ttest_rel(a, d)
    try:
        _, pw = stats.wilcoxon(a, d)
    except ValueError:
        pw = float('nan')
    ci = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    wp, gp = PUR.get(W, (float('nan'), float('nan')))
    gap = gp - wp
    print('%-6d %6.3f %6.3f %6.3f  %.3f±%.3f      %.3f±%.3f      %+.3f [%+.3f,%+.3f] p=%.3f (n=%d)'
          % (W, wp, gp, gap, d.mean(), d.std(ddof=1), a.mean(), a.std(ddof=1),
             diff.mean(), diff.mean() - ci, diff.mean() + ci, p, n))
    purity_cell = ('%.3f & %.3f & $%+.3f$' % (wp, gp, gap)) if wp == wp else 'n/r & n/r & n/r'
    tex.append('%d & %s & %d%s & %.3f\\,$\\pm$\\,%.3f & %.3f\\,$\\pm$\\,%.3f & $%+.3f$ [$%+.3f$, $%+.3f$], $p=%.3f$ \\\\'
               % (W, purity_cell, n, ('' if n >= 10 else '$^{\\ddagger}$'),
                  d.mean(), d.std(ddof=1), a.mean(), a.std(ddof=1),
                  diff.mean(), diff.mean() - ci, diff.mean() + ci, p))

body = ['\\begin{tabular}{@{}rrrrcccl@{}}\\toprule',
        '$W$ & Window & Group & Gap & Seeds & DeepSets & Adaptive GNN & GNN $-$ DeepSets \\\\',
        ' & purity & purity & & & (no graph) & (host graph) & $\\Delta$ [95\\% CI] \\\\\\midrule']
body += tex
body += ['\\bottomrule', '\\end{tabular}', '']
open('/home/claude/paper/tables/tab_ctxwin.tex', 'w').write('\n'.join(body))
print('\nwrote tables/tab_ctxwin.tex')
