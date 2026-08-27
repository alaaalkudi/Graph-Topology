"""Extra baselines for the FGCS revision (3 seeds each):
  * XGBoost and LightGBM with standard settings;
  * endpoint-statistics baseline: RF and MLP whose feature vector is augmented
    with cheap per-window host-aggregate features (source fan-out, destination
    fan-in, counts) -- answers whether simple host aggregation replaces message
    passing on CIC-DDoS2019;
  * rule-based volumetric detector on CIC-DDoS2019 (binary): flag every flow
    whose destination endpoint receives more than theta flows in the window,
    theta chosen on validation.
"""
import json, os, sys
import numpy as np, torch
import gnnlib as G
from experiment import get_data
from sklearn.metrics import f1_score
RES = '/home/claude/work/results'


def host_stats(idsrc, iddst):
    """Per-flow window-level endpoint aggregates."""
    def counts(ids):
        u, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
        return cnt[inv]
    src_cnt = counts(idsrc); dst_cnt = counts(iddst)
    # fan-out: distinct dst per src ; fan-in: distinct src per dst
    def fan(a, b):
        import collections
        m = collections.defaultdict(set)
        for x, y_ in zip(a, b): m[x].add(y_)
        return np.array([len(m[x]) for x in a], dtype=np.float32)
    return np.stack([src_cnt, dst_cnt, fan(idsrc, iddst), fan(iddst, idsrc)], 1).astype(np.float32)


def run(dataset, seed):
    z, meta = G.load(dataset)
    Z, y, yb, sp, idx, wins, meta = get_data(dataset, seed)
    n_cls = len(meta['classes'])
    tr, va, te = idx['train'], idx['val'], idx['test']
    out = dict(dataset=dataset, seed=seed)
    # ---------- XGB / LGBM ----------
    import xgboost as xgb, lightgbm as lgb
    for name, mk in [('xgboost', lambda: xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                                                           subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                                                           n_jobs=2, random_state=seed, verbosity=0)),
                     ('lightgbm', lambda: lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.1,
                                                             subsample=0.8, colsample_bytree=0.8, n_jobs=2,
                                                             random_state=seed, class_weight='balanced', verbose=-1))]:
        clf = mk().fit(Z[tr], y[tr])
        pt = clf.predict(Z[te])
        out[name] = dict(macro=float(f1_score(y[te], pt, average='macro', zero_division=0)),
                         weighted=float(f1_score(y[te], pt, average='weighted', zero_division=0)))
        print(dataset, seed, name, round(out[name]['macro'], 4), flush=True)
    # ---------- endpoint-statistics augmentation (host datasets only) ----------
    if 'src' in z.files:
        src, dst = z['src'], z['dst']
        # window-level stats computed inside each 2048-row window of each split ordering
        Zaug = {}
        stats = np.zeros((len(y), 4), np.float32)
        for s_, i in idx.items():
            for a in range(0, len(i), 2048):
                b = min(a + 2048, len(i)); wi = i[a:b]
                stats[wi] = host_stats(src[wi], dst[wi])
        stats = np.log1p(stats)
        mu = stats[tr].mean(0); sd = stats[tr].std(0); sd[sd < 1e-8] = 1
        ZA = np.hstack([Z, ((stats - mu) / sd).astype(np.float32)])
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=seed,
                                    class_weight='balanced_subsample', min_samples_leaf=2).fit(ZA[tr], y[tr])
        out['rf_hoststats'] = dict(macro=float(f1_score(y[te], rf.predict(ZA[te]), average='macro', zero_division=0)))
        torch.manual_seed(seed); torch.set_num_threads(1)
        m = G.MLPNet(ZA.shape[1], 128, n_cls)
        w = G.class_weights(y[tr], n_cls)
        wtr = G.build_windows(ZA[idx['train']], y[idx['train']], yb[idx['train']], W=2048, k=8, use_knn=False, use_host=False, seed=seed)
        wva = G.build_windows(ZA[idx['val']], y[idx['val']], yb[idx['val']], W=2048, k=8, use_knn=False, use_host=False, seed=seed)
        wte = G.build_windows(ZA[idx['test']], y[idx['test']], yb[idx['test']], W=2048, k=8, use_knn=False, use_host=False, seed=seed)
        m, _, _ = G.train_model(m, wtr, wva, n_cls, epochs=60, weights=w, seed=seed, patience=10)
        yt, yp, _ = G.predict(m, wte)
        out['mlp_hoststats'] = dict(macro=float(f1_score(yt, yp, average='macro', zero_division=0)))
        print(dataset, seed, 'rf_hoststats', round(out['rf_hoststats']['macro'], 4),
              'mlp_hoststats', round(out['mlp_hoststats']['macro'], 4), flush=True)
        # ---------- rule-based volumetric detector (binary) ----------
        best_th, best_f1 = None, -1
        stats_raw = np.expm1(stats)
        for th in (50, 100, 200, 400, 800):
            pv = (stats_raw[va][:, 1] > th).astype(int)
            f = f1_score(yb[va], pv, zero_division=0)
            if f > best_f1: best_f1, best_th = f, th
        pt_ = (stats_raw[te][:, 1] > best_th).astype(int)
        out['rule_volumetric'] = dict(threshold=best_th, val_f1=float(best_f1),
                                      test_binary_f1=float(f1_score(yb[te], pt_, zero_division=0)))
        print(dataset, seed, 'rule_volumetric', out['rule_volumetric'], flush=True)
    with open(os.path.join(RES, 'extra_baselines.jsonl'), 'a') as fh:
        fh.write(json.dumps(out) + '\n')


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
