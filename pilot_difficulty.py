"""Fast pilot: which difficulty makes per-flow features uninformative enough that
cross-flow information decides the outcome?

If every model already scores near 1.0, the environment cannot show a crossover between
window pooling and graph topology, because nothing is failing. `difficulty` is the
fraction of attack flows drawn from a benign per-flow distribution, so raising it
removes per-flow signal without touching endpoint structure.
"""
import sys, time
import numpy as np, torch
from sklearn.metrics import f1_score
import gnnlib as G
import metaverse_sim as sim
from exp_metaverse import windows_from

torch.set_num_threads(1)


def one(difficulty, interleave, seed=0, n_windows=150, epochs=30):
    d = sim.generate(n_windows=n_windows, seed=1000 + seed,
                     interleave=interleave, difficulty=difficulty)
    X, y, yb, src, dst, win = d['X'], d['y'], d['yb'], d['src'], d['dst'], d['window']
    n_cls = len(d['classes'])
    wmax = win.max() + 1
    split = np.where(win < int(.7 * wmax), 'train',
                     np.where(win < int(.8 * wmax), 'val', 'test'))
    Z = G.standardise(X, split == 'train', seed=seed)
    w = G.class_weights(y[split == 'train'], n_cls)
    res = {}
    for name, kind, uh in [('mlp', 'mlp', False),
                           ('deepsets', 'deepsets', False),
                           ('adaptive_host', 'adaptive', True)]:
        wtr = windows_from(Z, y, yb, src, dst, win, split == 'train', use_knn=False, use_host=uh, seed=seed)
        wva = windows_from(Z, y, yb, src, dst, win, split == 'val', use_knn=False, use_host=uh, seed=seed)
        wte = windows_from(Z, y, yb, src, dst, win, split == 'test', use_knn=False, use_host=uh, seed=seed)
        torch.manual_seed(seed)
        if kind == 'mlp':
            m = G.MLPNet(Z.shape[1], 96, n_cls)
        elif kind == 'deepsets':
            m = G.DeepSetsNet(Z.shape[1], 96, n_cls)
        else:
            m = G.GNN(Z.shape[1], 96, n_cls, kind='adaptive')
        m, _, _ = G.train_model(m, wtr, wva, n_cls, epochs=epochs, weights=w, seed=seed, patience=6)
        yt, yp, _ = G.predict(m, wte)
        res[name] = float(f1_score(yt, yp, average='macro'))
    return res


if __name__ == '__main__':
    for diff in [0.8, 0.95, 1.0]:
        for il in [1, 4]:
            t0 = time.time()
            r = one(diff, il)
            print('difficulty=%.2f interleave=%d  mlp=%.3f deepsets=%.3f gnn=%.3f'
                  '  (gnn-set %+.3f)  %.0fs'
                  % (diff, il, r['mlp'], r['deepsets'], r['adaptive_host'],
                     r['adaptive_host'] - r['deepsets'], time.time() - t0), flush=True)
