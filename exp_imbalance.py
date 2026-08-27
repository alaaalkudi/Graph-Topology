"""Class-imbalance sensitivity (Reviewer 13).

Compares, on CIC-IoT2023, three training regimes for RF, MLP and adaptive GNN:
  (a) class-capped (the paper's default, cap=20000);
  (b) natural imbalance (no cap, but total rows matched by global subsample);
  (c) class-weighted training on the natural distribution.
Test set is the SAME natural-distribution held-out split in every case, so the
regimes are comparable. Reports macro-F1, weighted-F1 and minority-class recall.
"""
import json, os, sys, time, glob
import numpy as np, torch, pandas as pd
import gnnlib as G
torch.set_num_threads(1)
RES = '/home/claude/work/results'
from sklearn.metrics import f1_score, recall_score


def load_natural(seed, cap_total=400000):
    fs = sorted(glob.glob('/home/claude/data/ciciot2023/*.csv'))
    rng = np.random.default_rng(seed)
    dfs = [pd.read_csv(f, low_memory=False) for f in fs]
    df = pd.concat(dfs, ignore_index=True)
    if len(df) > cap_total:
        df = df.iloc[rng.choice(len(df), cap_total, replace=False)].reset_index(drop=True)
    return df


def prep(df, seed, regime):
    rng = np.random.default_rng(seed)
    labels = sorted(df['label'].unique()); lab2 = {l: i for i, l in enumerate(labels)}
    y = df['label'].map(lab2).values.astype(np.int64)
    feat = [c for c in df.columns if c != 'label']
    X = df[feat].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how='all'); X = X.loc[:, X.nunique() > 1]
    split = np.array(['train'] * len(df), dtype='U5')
    for lab in np.unique(y):
        i = rng.permutation(np.flatnonzero(y == lab)); n = len(i)
        split[i[int(.7*n):int(.8*n)]] = 'val'; split[i[int(.8*n):]] = 'test'
    Xv = X.values
    med = np.nanmedian(Xv[split == 'train'], axis=0)
    Xv = np.where(np.isnan(Xv), med, Xv)
    Z = G.standardise(Xv, split == 'train', seed=seed)
    # training regime selection (test/val untouched, natural)
    keep = np.ones(len(df), bool)
    if regime == 'capped':
        cap = 20000
        for lab in np.unique(y):
            tri = np.flatnonzero((y == lab) & (split == 'train'))
            if len(tri) > cap:
                drop = rng.choice(tri, len(tri) - cap, replace=False); keep[drop] = False
    return Z, y, split, keep, labels


def run(seed):
    df = load_natural(seed)
    res = {'seed': seed}
    for regime in ['capped', 'natural', 'natural_weighted']:
        base = 'natural' if regime.startswith('natural') else 'capped'
        Z, y, split, keep, labels = prep(df, seed, base)
        n_cls = len(labels)
        trm = (split == 'train') & keep
        te = split == 'test'
        # minority = classes with < 200 test flows
        sup = np.bincount(y[te], minlength=n_cls)
        minority = np.flatnonzero((sup > 0) & (sup < 200))
        weighted = regime == 'natural_weighted'
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=seed,
                                    class_weight='balanced_subsample' if weighted else None,
                                    min_samples_leaf=2).fit(Z[trm], y[trm])
        pr = rf.predict(Z[te])
        entry = {'rf': dict(macro=float(f1_score(y[te], pr, average='macro')),
                            weighted=float(f1_score(y[te], pr, average='weighted')),
                            minority_recall=float(recall_score(y[te], pr, labels=minority, average='macro', zero_division=0)))}
        # neural (MLP + adaptive) as windows over shuffled rows
        rng = np.random.default_rng(seed)
        def mkwins(mask, uk, uh):
            i = rng.permutation(np.flatnonzero(mask))
            return G.build_windows(Z[i], y[i], y[i], W=2048, k=8, use_knn=uk, use_host=uh, seed=seed)
        for name, kind in [('mlp', 'mlp'), ('adaptive', 'adaptive')]:
            wtr = mkwins(trm, kind != 'mlp', False); wva = mkwins((split == 'val'), kind != 'mlp', False)
            wte = mkwins(te, kind != 'mlp', False)
            torch.manual_seed(seed)
            m = G.MLPNet(Z.shape[1], 128, n_cls) if kind == 'mlp' else G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
            w = G.class_weights(y[trm], n_cls) if weighted else torch.ones(n_cls)
            m, _, _ = G.train_model(m, wtr, wva, n_cls, epochs=50, weights=w, seed=seed, patience=8)
            yt, yp, _ = G.predict(m, wte)
            entry[name] = dict(macro=float(f1_score(yt, yp, average='macro')),
                               weighted=float(f1_score(yt, yp, average='weighted')),
                               minority_recall=float(recall_score(yt, yp, labels=minority, average='macro', zero_division=0)))
        res[regime] = entry
        print(seed, regime, {k: round(v['macro'], 3) for k, v in entry.items()}, flush=True)
    with open(os.path.join(RES, 'imbalance.jsonl'), 'a') as fh:
        fh.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
