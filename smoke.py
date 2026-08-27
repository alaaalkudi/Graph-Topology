import time, numpy as np, torch
import gnnlib as G

z, meta = G.load('unswnb15')
X, y, yb, sp = z['X'], z['y'].astype(np.int64), z['y_bin'].astype(np.int64), z['split']
tr = sp == 'train'
Z = G.standardise(X, tr)
rng = np.random.default_rng(0)
idx = {s: rng.permutation(np.flatnonzero(sp == s)) for s in ('train', 'val', 'test')}

t0 = time.time()
w = {s: G.build_windows(Z[i], y[i], yb[i], W=2048, k=8, use_host=False, seed=0)
     for s, i in idx.items()}
print('windows built in %.1fs' % (time.time() - t0), {s: len(v) for s, v in w.items()})
print('edges per window', w['train'][0]['ei'].shape)

n_cls = len(meta['classes'])
for kind in ['mlp', 'sage', 'adaptive']:
    m = G.MLPNet(Z.shape[1], 64, n_cls) if kind == 'mlp' else G.GNN(Z.shape[1], 64, n_cls, kind=kind)
    t0 = time.time()
    out = m(w['train'][0]['x'], w['train'][0]['ei'], w['train'][0]['et'])
    print(kind, 'params', G.count_params(m), 'fwd %.3fs' % (time.time() - t0), out.shape)

m = G.GNN(Z.shape[1], 64, n_cls, kind='adaptive')
wts = G.class_weights(y[idx['train']], n_cls)
t0 = time.time()
m, hist, best = G.train_model(m, w['train'][:20], w['val'][:8], n_cls, epochs=3,
                              weights=wts, seed=0, log=True)
print('3 epochs on 20 windows: %.1fs' % (time.time() - t0))
