"""Secondary experiments on CIC-DDoS2019.

(1) Cross-day temporal drift: train on one capture day, test on the other.
    Day 2018-11-03 (testing-day captures: NetBIOS, LDAP, MSSQL, Portmap, Syn) and
    day 2018-12-01 (training-day captures: DrDoS_*, Syn, TFTP, UDP-lag, WebDDoS).
    Binary attack/benign task, since the class vocabularies differ across days.
(2) Two-tier escalation: a lightweight edge model handles every flow; windows whose
    mean edge-confidence falls below tau are escalated to the cloud GNN.  We sweep
    tau and record the escalation rate, the accuracy of the cascade, and its
    measured per-flow CPU latency.
(3) Graph-type ablation on the drift task: no graph (MLP) / kNN only / host only /
    kNN + host, for the adaptive layer.
"""
import argparse, json, os, time
import numpy as np, torch
import gnnlib as G
from experiment import get_data

RES = '/home/claude/work/results'


def split_by_day(name='ddos2019'):
    z, meta = G.load(name)
    return z, meta


def build(Z, y, yb, idx, src, dst, W, k, seed, use_knn, use_host):
    return G.build_windows(Z[idx], y[idx], yb[idx], W=W, k=k,
                           src=src[idx] if src is not None else None,
                           dst=dst[idx] if dst is not None else None,
                           seed=seed, use_knn=use_knn, use_host=use_host)


def run_drift(seed, model_kind, use_knn, use_host, hidden=128, epochs=40, patience=8, W=2048):
    z, meta = G.load('ddos2019')
    X, y, yb, day = z['X'], z['y'].astype(np.int64), z['y_bin'].astype(np.int64), z['day']
    src, dst = z['src'], z['dst']
    out = []
    for train_day, test_day in [('2018-11-03', '2018-12-01'), ('2018-12-01', '2018-11-03')]:
        tr_all = np.flatnonzero(day == train_day)
        te = np.flatnonzero(day == test_day)
        # validation: random 15% of the training day (both days are held out from
        # each other, so the drift test itself is unaffected); rows are ordered by
        # capture time before windowing
        rng0 = np.random.default_rng(seed)
        perm = rng0.permutation(len(tr_all))
        nva = int(0.15 * len(tr_all))
        va = np.sort(tr_all[perm[:nva]]); tr = np.sort(tr_all[perm[nva:]])
        tr = tr[np.argsort(z['t'][tr], kind='stable')]
        va = va[np.argsort(z['t'][va], kind='stable')]
        te = te[np.argsort(z['t'][te], kind='stable')]
        Z = G.standardise(X, np.isin(np.arange(len(X)), tr), seed=seed)
        rng = np.random.default_rng(seed)
        off = int(rng.integers(0, W))
        tr = np.concatenate([tr[off:], tr[:off]])
        wtr = build(Z, yb, yb, tr, src, dst, W, 8, seed, use_knn, use_host)
        wva = build(Z, yb, yb, va, src, dst, W, 8, seed, use_knn, use_host)
        wte = build(Z, yb, yb, te, src, dst, W, 8, seed, use_knn, use_host)
        torch.manual_seed(seed)
        if model_kind == 'mlp':
            m = G.MLPNet(Z.shape[1], hidden, 2)
        else:
            m = G.GNN(Z.shape[1], hidden, 2, kind=model_kind)
        w = G.class_weights(yb[tr], 2)
        t0 = time.time()
        m, hist, best = G.train_model(m, wtr, wva, 2, epochs=epochs, weights=w,
                                      seed=seed, patience=patience)
        yt, yp, logits = G.predict(m, wte)
        prob = torch.softmax(logits, 1)[:, 1].numpy()
        rep = G.binary_report(yt, yp, prob)
        rec = dict(exp='drift', seed=seed, model=model_kind, use_knn=use_knn, use_host=use_host, window=W,
                   train_day=train_day, test_day=test_day, n_train=int(len(tr)), n_test=int(len(te)),
                   fit_s=time.time() - t0, best_val_macro_f1=best, n_params=G.count_params(m),
                   binary=rep, epochs_run=len(hist))
        out.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != 'binary'}),
              'F1=%.4f FPR=%.4f AUC=%.4f' % (rep['f1'], rep['fpr'], rep['roc_auc']), flush=True)
    return out


def run_escalation(seed, dataset, hidden=128, epochs=60, patience=10, small_hidden=32):
    """Edge model: small MLP.  Cloud model: adaptive GNN.  Multi-class task."""
    from experiment import BENIGN
    Z, y, yb, sp, idx, wins, meta = get_data(dataset, seed)
    n_cls = len(meta['classes'])
    torch.manual_seed(seed)
    edge = G.MLPNet(Z.shape[1], small_hidden, n_cls, n_layers=1)
    cloud = G.GNN(Z.shape[1], hidden, n_cls, kind='adaptive')
    w = G.class_weights(y[idx['train']], n_cls)
    edge, _, _ = G.train_model(edge, wins['train'], wins['val'], n_cls, epochs=epochs,
                               weights=w, seed=seed, patience=patience)
    cloud, _, _ = G.train_model(cloud, wins['train'], wins['val'], n_cls, epochs=epochs,
                                weights=w, seed=seed, patience=patience)
    # per-window predictions & confidences
    yt, pe, le = G.predict(edge, wins['test'])
    _, pc, lc = G.predict(cloud, wins['test'])
    conf_e = torch.softmax(le, 1).max(1).values.numpy()
    sizes = [g['x'].shape[0] for g in wins['test']]
    bounds = np.cumsum([0] + sizes)
    # window-level mean confidence
    wconf = np.array([conf_e[a:b].mean() for a, b in zip(bounds[:-1], bounds[1:])])
    lat_e = G.latency(edge, wins['test'])
    lat_c = G.latency(cloud, wins['test'])
    from sklearn.metrics import f1_score
    rows = []
    for tau in [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.01]:
        esc = wconf < tau
        pred = pe.copy()
        for wi, e in enumerate(esc):
            if e:
                a, b = bounds[wi], bounds[wi + 1]
                pred[a:b] = pc[a:b]
        rate = float(esc.mean())
        us = lat_e['us_per_flow'] + rate * lat_c['us_per_flow']
        rows.append(dict(tau=tau, escalation_rate=rate,
                         macro_f1=float(f1_score(yt, pred, average='macro')),
                         weighted_f1=float(f1_score(yt, pred, average='weighted')),
                         us_per_flow=us))
        print(f'  tau={tau:.2f} esc={rate:.3f} macroF1={rows[-1]["macro_f1"]:.4f} us/flow={us:.1f}', flush=True)
    # flow-level (per-flow) confidence escalation as a second policy
    rows_flow = []
    for tau in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.01]:
        esc = conf_e < tau
        pred = np.where(esc, pc, pe)
        rate = float(esc.mean())
        rows_flow.append(dict(tau=tau, escalation_rate=rate,
                              macro_f1=float(f1_score(yt, pred, average='macro')),
                              weighted_f1=float(f1_score(yt, pred, average='weighted'))))
    rec = dict(exp='escalation', dataset=dataset, seed=seed,
               edge_params=G.count_params(edge), cloud_params=G.count_params(cloud),
               edge_latency=lat_e, cloud_latency=lat_c,
               edge_macro_f1=float(f1_score(yt, pe, average='macro')),
               cloud_macro_f1=float(f1_score(yt, pc, average='macro')),
               window_policy=rows, flow_policy=rows_flow)
    return [rec]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--model', default='adaptive')
    ap.add_argument('--use-knn', type=int, default=1)
    ap.add_argument('--use-host', type=int, default=1)
    ap.add_argument('--dataset', default='ciciot2023')
    ap.add_argument('--window', type=int, default=2048)
    a = ap.parse_args()
    if a.exp == 'drift':
        recs = run_drift(a.seed, a.model, bool(a.use_knn), bool(a.use_host), W=a.window)
    else:
        recs = run_escalation(a.seed, a.dataset)
    with open(os.path.join(RES, f'{a.exp}.jsonl'), 'a') as fh:
        for r in recs:
            fh.write(json.dumps(r) + '\n')
