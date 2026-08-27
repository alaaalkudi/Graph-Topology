"""Evaluate all models on the synthetic metaverse traffic (Reviewer 5).

Same protocol as the public datasets: temporal split by window (no identifier or
port features), quantile normalisation fitted on train, host-interaction graph
from endpoints plus k-NN, tree baselines, 5 seeds. Also runs the host-vs-feature
graph ablation, which is the central conceptual claim.
"""
import json, os, time
import numpy as np, torch
import gnnlib as G
import metaverse_sim as sim
torch.set_num_threads(1)
RES = '/home/claude/work/results'
BEN = 0  # benign_sync is class 0, but binary uses yb directly


def build_split(seed):
    d = sim.generate(n_windows=400, seed=1000 + seed)
    X, y, yb, src, dst, win = d['X'], d['y'], d['yb'], d['src'], d['dst'], d['window']
    wmax = win.max() + 1
    tr = win < int(0.7 * wmax); va = (win >= int(0.7 * wmax)) & (win < int(0.8 * wmax)); te = win >= int(0.8 * wmax)
    split = np.where(tr, 'train', np.where(va, 'val', 'test'))
    Z = G.standardise(X, split == 'train', seed=seed)
    return d, Z, y, yb, split, src, dst, win


def windows_from(Z, y, yb, src, dst, win, sel, k=8, use_knn=True, use_host=True, seed=0):
    idx = np.flatnonzero(sel)
    ws = []
    for wv in np.unique(win[idx]):
        wi = idx[win[idx] == wv]
        if len(wi) < 8:
            continue
        rng = np.random.default_rng(seed * 100000 + int(wv))
        eis, ets = [], []
        Zw = torch.from_numpy(Z[wi])
        if use_knn:
            e = G.knn_edges(Zw, k); eis.append(e); ets.append(torch.zeros(e.shape[1], dtype=torch.long))
        if use_host:
            e = G.host_edges(src[wi], 3, rng); eis.append(e); ets.append(torch.ones(e.shape[1], dtype=torch.long))
            e = G.host_edges(dst[wi], 3, rng); eis.append(e); ets.append(torch.full((e.shape[1],), 2, dtype=torch.long))
        ei = torch.cat(eis, 1) if eis else torch.empty(2, 0, dtype=torch.long)
        et = torch.cat(ets) if ets else torch.empty(0, dtype=torch.long)
        ws.append(dict(x=Zw, ei=ei, et=et, y=torch.from_numpy(y[wi]), yb=torch.from_numpy(yb[wi])))
    return ws


def run_seed(seed):
    d, Z, y, yb, split, src, dst, win = build_split(seed)
    n_cls = len(d['classes'])
    out = {}
    # sklearn baselines
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.metrics import f1_score, average_precision_score
    tr = split == 'train'; te = split == 'test'
    for name, clf in [('rf', RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=seed, class_weight='balanced_subsample', min_samples_leaf=2)),
                      ('histgb', HistGradientBoostingClassifier(max_iter=300, random_state=seed, early_stopping=True, class_weight='balanced'))]:
        clf.fit(Z[tr], y[tr]); prob = clf.predict_proba(Z[te]); full = np.zeros((te.sum(), n_cls)); full[:, clf.classes_] = prob
        pred = full.argmax(1)
        out[name] = dict(macro_f1=float(f1_score(y[te], pred, average='macro')),
                         weighted_f1=float(f1_score(y[te], pred, average='weighted')),
                         bin_f1=float(f1_score(yb[te], (pred != 0).astype(int) if False else (np.isin(pred, [i for i, c in enumerate(d['classes']) if not c.startswith('benign')])).astype(int))),
                         bin_ap=float(average_precision_score(yb[te], 1 - full[:, [i for i, c in enumerate(d['classes']) if c.startswith('benign')]].sum(1))))
    # neural models incl graph ablations
    from sklearn.metrics import f1_score
    configs = [('mlp', dict(kind='mlp')), ('adaptive_knn', dict(kind='adaptive', use_knn=True, use_host=False)),
               ('adaptive_host', dict(kind='adaptive', use_knn=False, use_host=True)),
               ('adaptive_both', dict(kind='adaptive', use_knn=True, use_host=True)),
               ('adaptive_nbr_both', dict(kind='adaptive', use_knn=True, use_host=True, alpha_mode='nbr'))]
    benign_ids = [i for i, c in enumerate(d['classes']) if c.startswith('benign')]
    for name, cfg in configs:
        uk = cfg.get('use_knn', False); uh = cfg.get('use_host', False)
        wtr = windows_from(Z, y, yb, src, dst, win, split == 'train', use_knn=uk, use_host=uh, seed=seed)
        wva = windows_from(Z, y, yb, src, dst, win, split == 'val', use_knn=uk, use_host=uh, seed=seed)
        wte = windows_from(Z, y, yb, src, dst, win, split == 'test', use_knn=uk, use_host=uh, seed=seed)
        torch.manual_seed(seed)
        if cfg['kind'] == 'mlp':
            m = G.MLPNet(Z.shape[1], 128, n_cls)
        else:
            m = G.GNN(Z.shape[1], 128, n_cls, kind='adaptive', alpha_mode=cfg.get('alpha_mode', 'node'))
        w = G.class_weights(y[split == 'train'], n_cls)
        m, hist, best = G.train_model(m, wtr, wva, n_cls, epochs=60, weights=w, seed=seed, patience=10)
        yt, yp, logit = G.predict(m, wte)
        prob = torch.softmax(logit, 1).numpy()
        score = 1 - prob[:, benign_ids].sum(1)
        ybt = np.isin(yt, [i for i in range(n_cls) if i not in benign_ids]).astype(int)
        ypb = np.isin(yp, [i for i in range(n_cls) if i not in benign_ids]).astype(int)
        from sklearn.metrics import average_precision_score
        out[name] = dict(macro_f1=float(f1_score(yt, yp, average='macro')),
                         weighted_f1=float(f1_score(yt, yp, average='weighted')),
                         bin_f1=float(f1_score(ybt, ypb)), bin_ap=float(average_precision_score(ybt, score)),
                         n_params=G.count_params(m))
    return out


if __name__ == '__main__':
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t0 = time.time()
    res = run_seed(seed)
    res['seed'] = seed; res['wall_s'] = time.time() - t0
    with open(os.path.join(RES, 'metaverse.jsonl'), 'a') as fh:
        fh.write(json.dumps(res) + '\n')
    print('seed', seed, {k: round(v['macro_f1'], 3) for k, v in res.items() if isinstance(v, dict)}, flush=True)
