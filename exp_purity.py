"""Purity sweep: when does graph topology add information beyond window pooling?

The synthetic environment injects one attack per window by default, which makes an
attacked window nearly one class -- the same regime as CIC-DDoS2019, and the regime in
which the paper found window pooling to match the graph. `interleave` raises the number
of *distinct attacks active simultaneously* in a window without changing any per-flow
distribution, so window-level pooling becomes progressively less informative while
endpoint structure stays exactly as separable as before. That is the one condition the
paper names but never tested.

For each (interleave, seed) this trains four models under an identical recipe --
per-flow MLP, DeepSets, window attention, and the adaptive GNN on the host graph -- and
records macro-F1 together with the measured purity of the generated windows.
"""
import json, os, sys, time
import numpy as np, torch
from sklearn.metrics import f1_score
import gnnlib as G
import metaverse_sim as sim
from exp_metaverse import windows_from

torch.set_num_threads(1)
RES = '/home/claude/work/results'
N_WINDOWS = 400


def purity_stats(y, win, n_cls):
    pur, nlab = [], []
    oracle = np.empty_like(y)
    for wv in np.unique(win):
        m = win == wv
        c = np.bincount(y[m], minlength=n_cls)
        oracle[m] = c.argmax()
        if m.sum() >= 8:
            pur.append(c.max() / m.sum())
            nlab.append((c > 0).sum())
    return dict(purity=float(np.mean(pur)),
                labels_per_window=float(np.mean(nlab)),
                oracle_macro_f1=float(f1_score(y, oracle, average='macro', zero_division=0)))


def run(interleave, seed):
    d = sim.generate(n_windows=N_WINDOWS, seed=1000 + seed, interleave=interleave)
    X, y, yb, src, dst, win = d['X'], d['y'], d['yb'], d['src'], d['dst'], d['window']
    n_cls = len(d['classes'])
    wmax = win.max() + 1
    split = np.where(win < int(0.7 * wmax), 'train',
                     np.where(win < int(0.8 * wmax), 'val', 'test'))
    Z = G.standardise(X, split == 'train', seed=seed)

    te = split == 'test'
    out = dict(interleave=interleave, seed=seed, n_rows=int(len(y)),
               test_purity=purity_stats(y[te], win[te], n_cls),
               train_purity=purity_stats(y[split == 'train'], win[split == 'train'], n_cls))

    configs = [('mlp',      dict(kind='mlp',      use_knn=False, use_host=False)),
               ('deepsets', dict(kind='deepsets', use_knn=False, use_host=False)),
               ('settrans', dict(kind='settrans', use_knn=False, use_host=False)),
               ('adaptive_host', dict(kind='adaptive', use_knn=False, use_host=True))]
    w = G.class_weights(y[split == 'train'], n_cls)
    for name, cfg in configs:
        uk, uh = cfg['use_knn'], cfg['use_host']
        wtr = windows_from(Z, y, yb, src, dst, win, split == 'train', use_knn=uk, use_host=uh, seed=seed)
        wva = windows_from(Z, y, yb, src, dst, win, split == 'val',   use_knn=uk, use_host=uh, seed=seed)
        wte = windows_from(Z, y, yb, src, dst, win, split == 'test',  use_knn=uk, use_host=uh, seed=seed)
        torch.manual_seed(seed)
        if cfg['kind'] == 'mlp':
            m = G.MLPNet(Z.shape[1], 128, n_cls)
        elif cfg['kind'] == 'deepsets':
            m = G.DeepSetsNet(Z.shape[1], 128, n_cls)
        elif cfg['kind'] == 'settrans':
            m = G.SetTransformerNet(Z.shape[1], 128, n_cls)
        else:
            m = G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
        m, hist, best = G.train_model(m, wtr, wva, n_cls, epochs=60, weights=w, seed=seed, patience=10)
        yt, yp, _ = G.predict(m, wte)
        out[name] = dict(macro_f1=float(f1_score(yt, yp, average='macro')),
                         weighted_f1=float(f1_score(yt, yp, average='weighted')),
                         n_params=G.count_params(m))
        print('  il=%d seed=%d %-14s %.4f' % (interleave, seed, name, out[name]['macro_f1']), flush=True)
    return out


if __name__ == '__main__':
    il, seed = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    r = run(il, seed)
    r['wall_s'] = time.time() - t0
    with open(os.path.join(RES, 'purity_sweep.jsonl'), 'a') as fh:
        fh.write(json.dumps(r) + '\n')
    print('done il=%d seed=%d in %.0fs' % (il, seed, r['wall_s']), flush=True)
