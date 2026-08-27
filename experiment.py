"""Experiment driver: one (dataset, model, seed) run per invocation."""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
import torch
import gnnlib as G

RES = '/home/claude/work/results'
os.makedirs(RES, exist_ok=True)

BENIGN = dict(ddos2019='BENIGN', ddos2019hold='BENIGN', ciciot2023='BenignTraffic', unswnb15='Normal', metaverse='avatar_sync')
HAS_HOST = dict(ddos2019=True, ddos2019hold=True, ciciot2023=False, unswnb15=False, metaverse=True)
# CIC-DDoS2019 rows are kept in capture-time order; the other two releases carry
# no timestamps, so their rows are shuffled before being cut into windows.
TIME_ORDERED = dict(ddos2019=True, ddos2019hold=True, ciciot2023=False, unswnb15=False, metaverse=True)

NEURAL = {'mlp', 'gcn', 'sage', 'gat', 'adaptive', 'deepsets', 'settrans'}


def transform_endpoints(arr, mode, seed):
    if mode == 'ipport' or arr is None:
        return arr
    ips = np.array([a.rsplit(':', 1)[0] for a in arr])
    ports = np.array([a.rsplit(':', 1)[1] for a in arr])
    if mode == 'ip':
        return ips
    if mode == 'port':
        return ports
    if mode == 'shufport':
        rng = np.random.default_rng(seed + 777)
        return np.char.add(np.char.add(ips, ':'), ports[rng.permutation(len(ports))])


def get_data(name, seed, W=2048, k=8, use_host=None, use_knn=True, m_host=3, endpoint='ipport'):
    z, meta = G.load(name)
    X = z['X']; y = z['y'].astype(np.int64); yb = z['y_bin'].astype(np.int64); sp = z['split']
    tr = sp == 'train'
    Z = G.standardise(X, tr)
    src = transform_endpoints(z['src'] if 'src' in z.files else None, endpoint, seed)
    dst = transform_endpoints(z['dst'] if 'dst' in z.files else None, endpoint, seed)
    if use_host is None:
        use_host = HAS_HOST[name]
    rng = np.random.default_rng(1000 + seed)
    idx = {}
    for s in ('train', 'val', 'test'):
        i = np.flatnonzero(sp == s)
        if TIME_ORDERED[name]:
            # keep capture order; rotate the window boundaries per seed so the
            # window partition is not identical across repetitions
            off = int(rng.integers(0, W))
            i = np.concatenate([i[off:], i[:off]]) if off else i
        else:
            i = rng.permutation(i)
        idx[s] = i
    wins = {}
    for s, i in idx.items():
        wins[s] = G.build_windows(Z[i], y[i], yb[i], W=W, k=k,
                                  src=(src[i] if src is not None else None),
                                  dst=(dst[i] if dst is not None else None),
                                  m_host=m_host, seed=seed, use_knn=use_knn,
                                  use_host=use_host)
    return Z, y, yb, sp, idx, wins, meta


def run_sklearn(model, Z, y, sp, idx, seed, n_cls):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    tri, tei = idx['train'], idx['test']
    Xtr, ytr, Xte, yte = Z[tri], y[tri], Z[tei], y[tei]
    if model == 'logreg':
        clf = LogisticRegression(max_iter=300, n_jobs=2, class_weight='balanced',
                                 random_state=seed)
    elif model == 'rf':
        clf = RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=seed,
                                     class_weight='balanced_subsample', min_samples_leaf=2)
    elif model == 'histgb':
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed,
                                             early_stopping=True, validation_fraction=0.1,
                                             class_weight='balanced')
    else:
        raise ValueError(model)
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob = clf.predict_proba(Xte)
    inf_s = time.perf_counter() - t0
    full = np.zeros((len(yte), n_cls))
    full[:, clf.classes_] = prob
    pred = full.argmax(1)
    return yte, pred, torch.log(torch.tensor(full).clamp(min=1e-12)).float(), \
        dict(fit_s=fit_s, us_per_flow=1e6 * inf_s / len(yte),
             n_params=int(getattr(clf, 'n_features_in_', 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--dropout', type=float, default=0.2)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--m-host', type=int, default=3)
    ap.add_argument('--endpoint', default='ipport', choices=['ipport','ip','port','shufport'])
    ap.add_argument('--window', type=int, default=2048)
    ap.add_argument('--use-host', type=int, default=-1)
    ap.add_argument('--use-knn', type=int, default=1)
    ap.add_argument('--no-gate', action='store_true')
    ap.add_argument('--no-alpha', action='store_true')
    ap.add_argument('--alpha-mode', default='node', choices=['node','nbr'])
    ap.add_argument('--tag', default='main')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    import sys as _sys; argstr=' '.join(_sys.argv[1:])

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    uh = None if a.use_host < 0 else bool(a.use_host)
    t_start = time.time()
    Z, y, yb, sp, idx, wins, meta = get_data(a.dataset, a.seed, W=a.window, k=a.k,
                                             use_host=uh, use_knn=bool(a.use_knn), m_host=a.m_host,
                                             endpoint=a.endpoint)
    n_cls = len(meta['classes'])
    ben = meta['classes'].index(BENIGN[a.dataset])

    rec = dict(argstr=argstr, dataset=a.dataset, model=a.model, seed=a.seed, tag=a.tag, lr=a.lr, dropout=a.dropout,
               n_classes=n_cls, n_features=int(Z.shape[1]), hidden=a.hidden,
               layers=a.layers, k=a.k, window=a.window,
               use_host=bool(uh if uh is not None else HAS_HOST[a.dataset]),
               use_knn=bool(a.use_knn), no_gate=a.no_gate, no_alpha=a.no_alpha, alpha_mode=a.alpha_mode, endpoint=a.endpoint,
               epochs_budget=a.epochs, classes=meta['classes'],
               n_windows={k: len(v) for k, v in wins.items()})

    if a.model in NEURAL:
        if a.model == 'mlp':
            model = G.MLPNet(Z.shape[1], a.hidden, n_cls, n_layers=a.layers, dropout=a.dropout)
        elif a.model == 'deepsets':
            model = G.DeepSetsNet(Z.shape[1], a.hidden, n_cls, n_layers=a.layers, dropout=a.dropout)
        elif a.model == 'settrans':
            model = G.SetTransformerNet(Z.shape[1], a.hidden, n_cls, n_layers=a.layers, dropout=a.dropout)
        else:
            model = G.GNN(Z.shape[1], a.hidden, n_cls, kind=a.model, n_layers=a.layers, dropout=a.dropout, alpha_mode=a.alpha_mode)
            if a.model == 'adaptive':
                for lay in model.layers:
                    if a.no_gate:
                        lay.gate = None
                    if a.no_alpha:
                        lay.alpha = None
                if a.no_gate or a.no_alpha:
                    _patch_adaptive(model, a.no_gate, a.no_alpha)
        w = G.class_weights(y[idx['train']], n_cls)
        t0 = time.time()
        model, hist, bestval = G.train_model(model, wins['train'], wins['val'], n_cls,
                                             epochs=a.epochs, weights=w, seed=a.seed,
                                             lr=a.lr, patience=a.patience)
        rec['fit_s'] = time.time() - t0
        rec['best_val_macro_f1'] = bestval
        rec['history'] = hist
        yte, pred, logits = G.predict(model, wins['test'])
        rec['n_params'] = G.count_params(model)
        rec['latency'] = G.latency(model, wins['test'])
    else:
        yte, pred, logits, extra = run_sklearn(a.model, Z, y, sp, idx, a.seed, n_cls)
        rec.update(extra)

    rec['multiclass'] = G.evaluate(yte, pred, logits, n_cls=n_cls)
    prob = torch.softmax(logits, 1).numpy()
    score_attack = 1.0 - prob[:, ben]
    rec['binary'] = G.binary_report((yte != ben).astype(int), (pred != ben).astype(int),
                                    score_attack)
    rec['confusion'] = G.confusion_matrix(yte, pred, labels=np.arange(n_cls)).tolist() \
        if hasattr(G, 'confusion_matrix') else None
    from sklearn.metrics import confusion_matrix
    rec['confusion'] = confusion_matrix(yte, pred, labels=np.arange(n_cls)).tolist()
    rec['wall_s'] = time.time() - t_start

    out = a.out or os.path.join(RES, f'{a.tag}.jsonl')
    with open(out, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    print(f"{a.dataset:12s} {a.model:9s} seed{a.seed} tag={a.tag} "
          f"macroF1={rec['multiclass']['macro_f1']:.4f} "
          f"wF1={rec['multiclass']['weighted_f1']:.4f} "
          f"bal={rec['multiclass']['balanced_accuracy']:.4f} "
          f"binF1={rec['binary']['f1']:.4f} FPR={rec['binary']['fpr']:.4f} "
          f"({rec['wall_s']:.0f}s)", flush=True)


def _patch_adaptive(model, no_gate, no_alpha):
    import torch.nn.functional as F

    def fwd(self, h, ei, et):
        n = h.shape[0]
        s, d = ei[0], ei[1]
        if s.numel() == 0:
            return self.self_lin(h)
        if no_gate:
            g = torch.ones(s.shape[0])
        else:
            p = self.gproj(h)
            g = torch.sigmoid(self.gate(torch.cat([p[s], p[d], self.rel(et)], 1))).squeeze(1)
        msg = self.nbr_lin(h[s]) * g.unsqueeze(1)
        den = torch.zeros(n).index_add_(0, d, g) + 1e-6
        agg = G.scatter_sum(msg, d, n) / den.unsqueeze(1)
        a = torch.full((n, 1), 0.5) if no_alpha else torch.sigmoid(self.alpha(h))
        return (1 - a) * self.self_lin(h) + a * agg

    for lay in model.layers:
        lay.forward = fwd.__get__(lay, type(lay))


if __name__ == '__main__':
    main()
