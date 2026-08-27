"""Run the controlled window-versus-topology probe.

For each number of co-active attack families m, train four models under one recipe --
per-flow MLP, DeepSets, window attention, adaptive GNN on the host graph -- and record
macro-F1 alongside the two purity statistics that the criterion is built from:

    window attribution purity   how well the window as a whole names a flow's class
    endpoint-group purity       how well the flow's source-host group names it

The criterion predicts that the graph separates from the set model exactly where the
second exceeds the first.
"""
import json, os, sys, time
import numpy as np, torch
from sklearn.metrics import f1_score
import gnnlib as G
import context_probe as cp
from exp_metaverse import windows_from

torch.set_num_threads(1)
RES = '/home/claude/work/results'


def run(m, seed, n_windows=200, delta=0.30, epochs=50):
    d = cp.generate(n_windows=n_windows, m=m, delta=delta, seed=1000 + seed)
    X, y, yb, src, dst, win = d['X'], d['y'], d['yb'], d['src'], d['dst'], d['window']
    n_cls = len(d['classes'])
    wmax = win.max() + 1
    split = np.where(win < int(.7 * wmax), 'train',
                     np.where(win < int(.8 * wmax), 'val', 'test'))
    Z = G.standardise(X, split == 'train', seed=seed)

    te = split == 'test'
    host = np.array([s.split(':')[0] for s in src])
    wkey = np.array([str(w) for w in win])
    gkey = np.array(['%d|%s' % (w, h) for w, h in zip(win, host)])
    atk = y > 0
    out = dict(m=m, seed=seed, delta=delta, n_rows=int(len(y)),
               window_purity=cp.purity(y, wkey, restrict=te & atk),
               group_purity=cp.purity(y, gkey, restrict=te & atk))

    w = G.class_weights(y[split == 'train'], n_cls)
    for name, kind, uh in [('mlp', 'mlp', False), ('deepsets', 'deepsets', False),
                           ('settrans', 'settrans', False), ('adaptive_host', 'adaptive', True)]:
        wtr = windows_from(Z, y, yb, src, dst, win, split == 'train', use_knn=False, use_host=uh, seed=seed)
        wva = windows_from(Z, y, yb, src, dst, win, split == 'val', use_knn=False, use_host=uh, seed=seed)
        wte = windows_from(Z, y, yb, src, dst, win, split == 'test', use_knn=False, use_host=uh, seed=seed)
        torch.manual_seed(seed)
        if kind == 'mlp':
            mdl = G.MLPNet(Z.shape[1], 128, n_cls)
        elif kind == 'deepsets':
            mdl = G.DeepSetsNet(Z.shape[1], 128, n_cls)
        elif kind == 'settrans':
            mdl = G.SetTransformerNet(Z.shape[1], 128, n_cls)
        else:
            mdl = G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
        mdl, _, _ = G.train_model(mdl, wtr, wva, n_cls, epochs=epochs, weights=w, seed=seed, patience=8)
        yt, yp, _ = G.predict(mdl, wte)
        out[name] = dict(macro_f1=float(f1_score(yt, yp, average='macro')),
                         attack_macro_f1=float(f1_score(yt[yt > 0], yp[yt > 0],
                                                        average='macro', zero_division=0)))
        print('  m=%d seed=%d %-14s macro=%.4f attack=%.4f'
              % (m, seed, name, out[name]['macro_f1'], out[name]['attack_macro_f1']), flush=True)
    return out


if __name__ == '__main__':
    m, seed = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    r = run(m, seed)
    r['wall_s'] = time.time() - t0
    with open(os.path.join(RES, 'context_probe.jsonl'), 'a') as fh:
        fh.write(json.dumps(r) + '\n')
    print('done m=%d seed=%d in %.0fs' % (m, seed, r['wall_s']), flush=True)
