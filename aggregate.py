"""Aggregate result JSONL files into tables (LaTeX + CSV) and figures."""
import json, os, collections
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = '/home/claude/work/results'
FIG = '/home/claude/paper/figures'
TAB = '/home/claude/paper/tables'
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})
PAL = {'adaptive': '#1b6ca8', 'adaptive-nbr': '#134e78', 'mlp': '#7a7a7a', 'sage': '#e07b39', 'gat': '#5aa469',
       'gcn': '#b366b3', 'rf': '#2c2c2c', 'histgb': '#8c6d31', 'logreg': '#bdbdbd'}
NAME = {'adaptive': 'Adaptive GNN (ours)', 'adaptive-nbr': 'Adaptive GNN, $\\alpha$-v2 (ours)', 'mlp': 'MLP', 'sage': 'GraphSAGE', 'gat': 'GAT',
        'gcn': 'GCN', 'rf': 'Random Forest', 'histgb': 'Hist.\ grad.\ boosting',
        'logreg': 'Logistic regression'}
DNAME = {'ciciot2023': 'CIC-IoT2023', 'ddos2019': 'CIC-DDoS2019', 'unswnb15': 'UNSW-NB15'}
ORDER = ['logreg', 'rf', 'histgb', 'mlp', 'gcn', 'sage', 'gat', 'adaptive', 'adaptive-nbr']


def load(tag):
    p = os.path.join(RES, f'{tag}.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def fmt(m, s, d=3):
    return f'{m:.{d}f}\\,$\\pm$\\,{s:.{d}f}'


def main_tables():
    rows = load('main')
    dedup = {}
    for r in rows:
        mkey = r['model'] + ('-nbr' if r.get('alpha_mode') == 'nbr' else '')
        dedup[(r['dataset'], mkey, r['seed'])] = r      # latest run wins
    by = collections.defaultdict(list)
    for (d, m, s_), r in sorted(dedup.items(), key=lambda kv: kv[0][2]):
        by[(d, m)].append(r)
    recs = []
    for (d, m), v in by.items():
        g = lambda f: np.array([f(x) for x in v])
        recs.append(dict(dataset=d, model=m, n=len(v),
                         macro_f1=g(lambda x: x['multiclass']['macro_f1']),
                         weighted_f1=g(lambda x: x['multiclass']['weighted_f1']),
                         bal_acc=g(lambda x: x['multiclass']['balanced_accuracy']),
                         bin_f1=g(lambda x: x['binary']['f1']),
                         fpr=g(lambda x: x['binary']['fpr']),
                         pr_auc=g(lambda x: x['binary']['pr_auc']),
                         params=v[0].get('n_params', 0),
                         us=g(lambda x: x.get('latency', {}).get('us_per_flow', x.get('us_per_flow', np.nan)))))
    df = pd.DataFrame(recs)
    # ---- significance vs adaptive (paired over seeds)
    sig = {}
    for d in df.dataset.unique():
        A = {x['seed']: x['multiclass']['macro_f1'] for x in by.get((d, 'adaptive'), [])}
        for m in df[df.dataset == d].model:
            B = {x['seed']: x['multiclass']['macro_f1'] for x in by[(d, m)]}
            common = sorted(set(A) & set(B))
            if m == 'adaptive' or len(common) < 3:
                sig[(d, m)] = None; continue
            t, p = stats.ttest_rel([A[s] for s in common], [B[s] for s in common])
            sig[(d, m)] = float(p)
    # ---- LaTeX main table (multi-class)
    L = []
    L.append('\\begin{tabular}{@{}llccc@{}}\\toprule')
    L.append('Dataset & Model & Macro-F1 & Weighted-F1 & Balanced acc. \\\\\\midrule')
    for d in ['ciciot2023', 'ddos2019', 'unswnb15']:
        sub = df[df.dataset == d].set_index('model')
        if len(sub) == 0: continue
        best = max(sub.loc[m, 'macro_f1'].mean() for m in ORDER if m in sub.index)
        first = True
        for m in ORDER:
            if m not in sub.index: continue
            r = sub.loc[m]
            mf = fmt(r.macro_f1.mean(), r.macro_f1.std())
            if abs(r.macro_f1.mean() - best) < 1e-9: mf = '\\textbf{' + mf + '}'
            p = sig.get((d, m))
            star = '' if p is None else ('$^{**}$' if p < 0.01 else ('$^{*}$' if p < 0.05 else ''))
            L.append(f"{DNAME[d] if first else ''} & {NAME[m]} & {mf}{star} & "
                     f"{fmt(r.weighted_f1.mean(), r.weighted_f1.std())} & "
                     f"{fmt(r.bal_acc.mean(), r.bal_acc.std())} \\\\")
            first = False
        L.append('\\midrule' if d != 'unswnb15' else '\\bottomrule')
    L.append('\\end{tabular}')
    open(os.path.join(TAB, 'tab_multiclass.tex'), 'w').write('\n'.join(L))
    # ---- LaTeX binary table
    L = ['\\begin{tabular}{@{}llccc@{}}\\toprule',
         'Dataset & Model & F1 & FPR & PR-AUC \\\\\\midrule']
    for d in ['ciciot2023', 'ddos2019', 'unswnb15']:
        sub = df[df.dataset == d].set_index('model'); first = True
        if len(sub) == 0: continue
        for m in ORDER:
            if m not in sub.index: continue
            r = sub.loc[m]
            L.append(f"{DNAME[d] if first else ''} & {NAME[m]} & {fmt(r.bin_f1.mean(), r.bin_f1.std())} & "
                     f"{fmt(r.fpr.mean(), r.fpr.std())} & {fmt(r.pr_auc.mean(), r.pr_auc.std())} \\\\")
            first = False
        L.append('\\midrule' if d != 'unswnb15' else '\\bottomrule')
    L.append('\\end{tabular}')
    open(os.path.join(TAB, 'tab_binary.tex'), 'w').write('\n'.join(L))
    # ---- cost table
    L = ['\\begin{tabular}{@{}lrrrr@{}}\\toprule',
         'Model & Parameters & \\multicolumn{3}{c}{Inference latency ($\\mu$s/flow, 1 CPU thread)} \\\\',
         ' & & CIC-IoT2023 & CIC-DDoS2019 & UNSW-NB15 \\\\\\midrule']
    for m in ORDER:
        cells = []
        for d in ['ciciot2023', 'ddos2019', 'unswnb15']:
            sub = df[(df.dataset == d) & (df.model == m)]
            cells.append(f'{np.nanmean(sub.iloc[0].us):.1f}' if len(sub) else '--')
        sub = df[df.model == m]
        par = f"{int(sub.iloc[0].params):,}" if m in ('mlp', 'gcn', 'sage', 'gat', 'adaptive') else '--'
        L.append(f"{NAME[m]} & {par} & " + ' & '.join(cells) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'tab_cost.tex'), 'w').write('\n'.join(L))
    # ---- CSV of everything
    flat = df.copy()
    for c in ['macro_f1', 'weighted_f1', 'bal_acc', 'bin_f1', 'fpr', 'pr_auc', 'us']:
        flat[c + '_mean'] = flat[c].apply(np.nanmean); flat[c + '_std'] = flat[c].apply(np.nanstd)
        flat = flat.drop(columns=c)
    flat['p_vs_adaptive'] = [sig.get((d, m)) for d, m in zip(flat.dataset, flat.model)]
    flat.sort_values(['dataset', 'model']).to_csv(os.path.join(TAB, 'main_summary.csv'), index=False)
    json.dump({f'{d}|{m}': p for (d, m), p in sig.items()}, open(os.path.join(TAB, 'sig.json'), 'w'), indent=1)
    return df, by


def fig_macro(df):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
    for ax, d in zip(axes, ['ciciot2023', 'ddos2019', 'unswnb15']):
        sub = df[df.dataset == d].set_index('model')
        ms = [m for m in ORDER if m in sub.index]
        if not ms: continue
        means = [sub.loc[m].macro_f1.mean() for m in ms]
        stds = [sub.loc[m].macro_f1.std() for m in ms]
        ax.barh(range(len(ms)), means, xerr=stds, color=[PAL[m] for m in ms], height=0.7,
                error_kw=dict(lw=0.8, capsize=2))
        ax.set_yticks(range(len(ms))); ax.set_yticklabels([NAME[m] for m in ms] if d == 'ciciot2023' else [''] * len(ms))
        ax.set_title(DNAME[d]); ax.set_xlabel('Macro-F1 (test)')
        lo = min(means) - 0.08; ax.set_xlim(max(0, lo), min(1, max(means) + 0.05))
        ax.invert_yaxis(); ax.grid(axis='x', lw=0.4, alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_macro_f1.pdf')); plt.close(fig)


def fig_perclass(by):
    """Per-class F1 on CIC-IoT2023: RF vs MLP vs adaptive (mean over seeds)."""
    d = 'ciciot2023'
    cls = by[(d, 'rf')][0]['classes']
    def pc(m):
        return np.mean([x['multiclass']['per_class']['f1'] for x in by[(d, m)]], 0)
    sup = by[(d, 'rf')][0]['multiclass']['per_class']['support']
    order = np.argsort(sup)
    def pcs(m):
        return np.std([x['multiclass']['per_class']['f1'] for x in by[(d, m)]], 0)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    y = np.arange(len(cls))
    for i, m in enumerate(['rf', 'mlp', 'adaptive']):
        ax.barh(y + (i - 1) * 0.27, pc(m)[order], xerr=pcs(m)[order], height=0.27,
                color=PAL[m], label=NAME[m], error_kw=dict(lw=0.5, capsize=1.2, ecolor='#333'))
    ax.set_yticks(y); ax.set_yticklabels([f'{cls[j]} (n={sup[j]})' for j in order], fontsize=7)
    ax.set_xlabel('Per-class F1 (test, mean of 3 seeds)'); ax.set_xlim(0, 1); ax.legend(loc='lower right')
    ax.grid(axis='x', lw=0.4, alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_perclass_ciciot.pdf')); plt.close(fig)


def fig_confusion(by):
    d = 'ddos2019'
    cls = by[(d, 'adaptive')][0]['classes']
    C = np.sum([np.array(x['confusion']) for x in by[(d, 'adaptive')]], 0).astype(float)
    C = C / C.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(C, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(cls))); ax.set_yticks(range(len(cls)))
    ax.set_xticklabels(cls, rotation=90, fontsize=7); ax.set_yticklabels(cls, fontsize=7)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    for i in range(len(cls)):
        for j in range(len(cls)):
            if C[i, j] >= 0.15:
                ax.text(j, i, f'{C[i,j]:.2f}', ha='center', va='center', fontsize=5.5,
                        color='white' if C[i, j] > 0.6 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.035, label='Row-normalised frequency')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_confusion_ddos.pdf')); plt.close(fig)


def fig_training(by):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, d in zip(axes, ['ciciot2023', 'ddos2019', 'unswnb15']):
        for m in ['adaptive', 'sage', 'gcn', 'gat', 'mlp']:
            hs = [x['history'] for x in by.get((d, m), []) if 'history' in x]
            if not hs: continue
            L = min(len(h) for h in hs)
            arr = np.array([[e['val_macro_f1'] for e in h[:L]] for h in hs])
            ax.plot(np.arange(L), arr.mean(0), color=PAL[m], lw=1.2, label=NAME[m])
        ax.set_title(DNAME[d]); ax.set_xlabel('Epoch'); ax.grid(lw=0.4, alpha=0.5)
    axes[0].set_ylabel('Validation macro-F1'); axes[-1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_training.pdf')); plt.close(fig)


def variant_name(r):
    if not r.get('use_knn', True) and r.get('use_host', False): return 'host graph only'
    if r.get('use_knn', True) and not r.get('use_host', True) and r['dataset'] == 'ddos2019': return 'kNN graph only'
    if r.get('no_gate') and r.get('no_alpha'): return 'no gate, no mixing (mean aggregation)'
    if r.get('no_gate'): return 'no edge gate'
    if r.get('no_alpha'): return 'no node mixing ($\\alpha_i=0.5$)'
    return 'full'


def ablation_table():
    rows = load('ablation')
    main = [r for r in load('main') if r['model'] in ('adaptive', 'mlp')]
    if not rows: return
    by = collections.defaultdict(list)
    for r in rows: by[(r['dataset'], variant_name(r))].append(r)
    for r in main: by[(r['dataset'], 'full' if r['model'] == 'adaptive' else 'no graph (MLP)')].append(r)
    VORD = ['full', 'no edge gate', 'no node mixing ($\\alpha_i=0.5$)', 'no gate, no mixing (mean aggregation)',
            'host graph only', 'kNN graph only', 'no graph (MLP)']
    L = ['\\begin{tabular}{@{}llcc@{}}\\toprule', 'Dataset & Variant & Macro-F1 & Binary F1 \\\\\\midrule']
    for d in ['ciciot2023', 'ddos2019', 'unswnb15']:
        first = True
        for v in VORD:
            rs = by.get((d, v))
            if not rs: continue
            mf = [x['multiclass']['macro_f1'] for x in rs]; bf = [x['binary']['f1'] for x in rs]
            L.append(f"{DNAME[d] if first else ''} & {v} & {fmt(np.mean(mf), np.std(mf))} & {fmt(np.mean(bf), np.std(bf))} \\\\")
            first = False
        L.append('\\midrule' if d != 'unswnb15' else '\\bottomrule')
    L.append('\\end{tabular}')
    open(os.path.join(TAB, 'tab_ablation.tex'), 'w').write('\n'.join(L))
    json.dump({f'{d}|{v}': [x['multiclass']['macro_f1'] for x in rs] for (d, v), rs in by.items()},
              open(os.path.join(TAB, 'ablation.json'), 'w'), indent=1)


def drift_table_fig():
    rows = load('drift')
    if not rows: return
    df = pd.DataFrame([dict(model=r['model'], knn=r['use_knn'], host=r['use_host'], seed=r['seed'],
                            direction=("Nov\\,3 $\\rightarrow$ Dec\\,1" if r["train_day"]=="2018-11-03" else "Dec\\,1 $\\rightarrow$ Nov\\,3"),
                            f1=r['binary']['f1'], fpr=r['binary']['fpr'], rec=r['binary']['recall'],
                            auc=r['binary']['roc_auc'], prauc=r['binary']['pr_auc']) for r in rows])
    df['graph'] = df.apply(lambda r: 'none' if r.model == 'mlp' else ('kNN+host' if r.knn and r.host else ('host' if r.host else 'kNN')), axis=1)
    g = df.groupby(['direction', 'model', 'graph']).agg(['mean', lambda x: np.std(x, ddof=0)])
    g.columns = pd.MultiIndex.from_tuples([(a, 'mean' if b == 'mean' else 'std') for a, b in g.columns])
    L = ['\\begin{tabular}{@{}lllcccc@{}}\\toprule',
         'Direction & Model & Graph & F1 & Recall & FPR & ROC-AUC \\\\\\midrule']
    last = None
    for (dirn, m, gr), r in g.iterrows():
        shown = dirn if dirn != last else ''
        if last is not None and dirn != last: L.append('\\midrule')
        last = dirn
        L.append(f"{shown} & {NAME[m].replace(' (ours)','')} & {gr} & {fmt(r[('f1','mean')], r[('f1','std')])} & "
                 f"{fmt(r[('rec','mean')], r[('rec','std')])} & {fmt(r[('fpr','mean')], r[('fpr','std')])} & "
                 f"{fmt(r[('auc','mean')], r[('auc','std')])} \\\\")
    L += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(TAB, 'tab_drift.tex'), 'w').write('\n'.join(L))
    df.to_csv(os.path.join(TAB, 'drift.csv'), index=False)


def escalation_fig():
    rows = load('escalation')
    if not rows: return
    ds = sorted(set(r['dataset'] for r in rows))
    fig, axes = plt.subplots(1, len(ds), figsize=(7.2, 3.0))
    for ax, d in zip(np.atleast_1d(axes), ds):
        rs = [r for r in rows if r['dataset'] == d]
        e = np.mean([r['edge_macro_f1'] for r in rs]); c = np.mean([r['cloud_macro_f1'] for r in rs])
        es = np.std([r['edge_macro_f1'] for r in rs]); cs = np.std([r['cloud_macro_f1'] for r in rs])
        ax.axhline(e, color='#555555', lw=1.0, ls='--', label='edge model alone')
        ax.axhline(c, color='k', lw=1.0, ls=':', label='cloud model alone')
        lo, hi = 1, 0
        for key, lab, mk, col in [('flow_policy', 'per-flow policy', 'o', PAL['adaptive']),
                                  ('window_policy', 'per-window policy', 's', '#d62728')]:
            rate = np.mean([[p['escalation_rate'] for p in r[key]] for r in rs], 0)
            f1 = np.mean([[p['macro_f1'] for p in r[key]] for r in rs], 0)
            f1s = np.std([[p['macro_f1'] for p in r[key]] for r in rs], 0)
            taus = [p['tau'] for p in rs[0][key]]
            o = np.argsort(rate, kind='stable')
            ax.errorbar(rate[o], f1[o], yerr=f1s[o], marker=mk, ms=4, lw=1.2, color=col, label=lab,
                        zorder=3, capsize=2.5, elinewidth=0.7, ecolor=col, alpha=0.95)
            lo = min(lo, (f1 - f1s).min()); hi = max(hi, (f1 + f1s).max())
            # annotate a few tau values on the per-flow curve
            if key == 'flow_policy':
                for t_, x_, y_ in zip(taus, rate, f1):
                    if t_ in (0.5, 0.9):
                        ax.annotate(r'$\tau$=%.1f' % t_, (x_, y_), textcoords='offset points', xytext=(6, -10),
                                    fontsize=6.5, color=col)
        ax.set_title(DNAME[d]); ax.set_xlabel('Escalated fraction'); ax.set_ylabel('Cascade macro-F1')
        ax.set_xlim(-0.03, 1.03); pad = 0.15 * (hi - lo + 1e-9); ax.set_ylim(lo - pad, hi + pad)
        ax.grid(lw=0.4, alpha=0.5)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 0.98)); fig.savefig(os.path.join(FIG, 'fig_escalation.pdf')); plt.close(fig)
    # table
    L = ['\\begin{tabular}{@{}llrrr@{}}\\toprule',
         'Dataset & Policy / $\\tau$ & Escalated fraction & Macro-F1 & $\\mu$s/flow \\\\\\midrule']
    for d in sorted(set(r['dataset'] for r in rows)):
        rs = [r for r in rows if r['dataset'] == d]
        le = np.mean([r['edge_latency']['us_per_flow'] for r in rs]); lc = np.mean([r['cloud_latency']['us_per_flow'] for r in rs])
        L.append(f"{DNAME[d]} & edge only & 0.00 & {np.mean([r['edge_macro_f1'] for r in rs]):.3f} & {le:.1f} \\\\")
        for i, p in enumerate(rs[0]['flow_policy']):
            if p['tau'] in (0.5, 0.7, 0.8, 0.9, 0.95):
                rate = np.mean([r['flow_policy'][i]['escalation_rate'] for r in rs])
                L.append(f" & per-flow, $\\tau$={p['tau']} & {rate:.2f} & "
                         f"{np.mean([r['flow_policy'][i]['macro_f1'] for r in rs]):.3f} & {le + rate * lc:.1f} \\\\")
        for i, p in enumerate(rs[0]['window_policy']):
            if p['tau'] in (0.8, 0.9, 0.95):
                rate = np.mean([r['window_policy'][i]['escalation_rate'] for r in rs])
                L.append(f" & per-window, $\\tau$={p['tau']} & {rate:.2f} & "
                         f"{np.mean([r['window_policy'][i]['macro_f1'] for r in rs]):.3f} & {le + rate * lc:.1f} \\\\")
        L.append(f" & cloud only & 1.00 & {np.mean([r['cloud_macro_f1'] for r in rs]):.3f} & {le + lc:.1f} \\\\")
        L.append('\\midrule')
    L[-1] = '\\bottomrule'; L.append('\\end{tabular}')
    open(os.path.join(TAB, 'tab_escalation.tex'), 'w').write('\n'.join(L))
    json.dump(dict(edge_params=rs[0]['edge_params'], cloud_params=rs[0]['cloud_params']), open(os.path.join(TAB, 'esc_meta.json'), 'w'))


if __name__ == '__main__':
    df, by = main_tables()
    fig_macro(df); fig_training(by)
    if ('ciciot2023', 'rf') in by and ('ciciot2023', 'adaptive') in by: fig_perclass(by)
    if ('ddos2019', 'adaptive') in by: fig_confusion(by)
    ablation_table(); drift_table_fig(); escalation_fig()
    print(open(os.path.join(TAB, 'tab_multiclass.tex')).read())
