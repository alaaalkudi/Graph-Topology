"""Adversarial / perturbation robustness (Reviewer 15).

Trains RF, MLP and the adaptive GNN (host+kNN) once per seed on a dataset, then
evaluates clean vs three perturbations applied to the TEST set only:
  (1) feature Gaussian perturbation: x <- x + eps * sigma_feature * N(0,1);
  (2) feature masking: a fraction of features set to the training mean (0 after
      standardisation);
  (3) graph perturbation (GNN only): a fraction of edges randomly rewired.
Reports macro-F1 and the degradation F1_clean - F1_perturbed for each model, so
that whether relational reasoning adds robustness can be read off directly.
"""
import json, os, sys, time
import numpy as np, torch
import gnnlib as G
from experiment import get_data, BENIGN
torch.set_num_threads(1)
RES = '/home/claude/work/results'
from sklearn.metrics import f1_score


def perturb_features(Z, eps, rng):
    return (Z + eps * rng.standard_normal(Z.shape).astype(np.float32)).astype(np.float32)


def mask_features(Z, frac, rng):
    Z = Z.copy(); m = rng.random(Z.shape[1]) < frac
    Z[:, m] = 0.0
    return Z


def rewire(windows, frac, rng):
    out = []
    for g in windows:
        ei = g['ei'].clone(); n = g['x'].shape[0]; E = ei.shape[1]
        if E:
            k = int(frac * E); idx = rng.choice(E, k, replace=False)
            ei[0, idx] = torch.from_numpy(rng.integers(0, n, k))
        out.append({**g, 'ei': ei})
    return out


def run(dataset, seed):
    Z, y, yb, sp, idx, wins, meta = get_data(dataset, seed)
    n_cls = len(meta['classes']); ben = meta['classes'].index(BENIGN[dataset])
    rng = np.random.default_rng(seed)
    res = {'dataset': dataset, 'seed': seed}
    # --- RF (features) ---
    from sklearn.ensemble import RandomForestClassifier
    tr = idx['train']; te = idx['test']
    rf = RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=seed, class_weight='balanced_subsample', min_samples_leaf=2).fit(Z[tr], y[tr])
    def rf_f1(Zt): return float(f1_score(y[te], rf.predict(Zt[te]), average='macro'))
    res['rf'] = dict(clean=rf_f1(Z),
                     noise=[rf_f1(perturb_features(Z, e, rng)) for e in (0.1, 0.25, 0.5)],
                     mask=[rf_f1(mask_features(Z, f, rng)) for f in (0.1, 0.25, 0.5)])
    # --- MLP + adaptive GNN ---
    for name, kind, uk, uh in [('mlp', 'mlp', False, False), ('adaptive', 'adaptive', True, None)]:
        Zt = Z  # standardised already
        w = G.class_weights(y[tr], n_cls)
        torch.manual_seed(seed)
        model = G.MLPNet(Z.shape[1], 128, n_cls) if kind == 'mlp' else G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
        model, _, _ = G.train_model(model, wins['train'], wins['val'], n_cls, epochs=60, weights=w, seed=seed, patience=10)
        def ev(perturb_Z=None, rewire_frac=0.0):
            # rebuild test windows with perturbed features if given
            if perturb_Z is None and rewire_frac == 0:
                ws = wins['test']
            else:
                # rebuild windows on perturbed standardised features, same partition
                Zp = perturb_Z if perturb_Z is not None else Z
                ws = _rebuild(dataset, seed, Zp, y, yb, idx, uk, uh)
                if rewire_frac: ws = rewire(ws, rewire_frac, rng)
            yt, yp, _ = G.predict(model, ws)
            return float(f1_score(yt, yp, average='macro'))
        entry = dict(clean=ev(),
                     noise=[ev(perturb_features(Z, e, rng)) for e in (0.1, 0.25, 0.5)],
                     mask=[ev(mask_features(Z, f, rng)) for f in (0.1, 0.25, 0.5)])
        if kind == 'adaptive':
            entry['rewire'] = [ev(rewire_frac=f) for f in (0.1, 0.25, 0.5)]
        res[name] = entry
    with open(os.path.join(RES, 'adversarial.jsonl'), 'a') as fh:
        fh.write(json.dumps(res) + '\n')
    print(dataset, seed, 'rf', round(res['rf']['clean'], 3), 'adaptive', round(res['adaptive']['clean'], 3), flush=True)


# helper: rebuild test windows on given feature matrix
_cache = {}
def _rebuild(dataset, seed, Z, y, yb, idx, use_knn, use_host):
    from experiment import HAS_HOST, TIME_ORDERED
    zmeta = G.load(dataset)[0]
    src = zmeta['src'] if 'src' in zmeta.files else None
    dst = zmeta['dst'] if 'dst' in zmeta.files else None
    uh = HAS_HOST[dataset] if use_host is None else use_host
    i = idx['test']
    return G.build_windows(Z[i], y[i], yb[i], W=2048, k=8,
                           src=(src[i] if src is not None else None),
                           dst=(dst[i] if dst is not None else None),
                           seed=seed, use_knn=use_knn, use_host=uh)


if __name__ == '__main__':
    ds = sys.argv[1]; seed = int(sys.argv[2])
    t0 = time.time(); run(ds, seed); print('  %.0fs' % (time.time() - t0))
