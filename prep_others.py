"""Preprocess CIC-IoT2023 and UNSW-NB15 into flow tables.

Neither release exposes host identifiers, so these two datasets can only support
feature-similarity graphs; that limitation is stated explicitly in the paper.
"""
import glob, os, json
import numpy as np
import pandas as pd

OUT = '/home/claude/work/prepared'
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20240817)


# ----------------------------------------------------------------- CIC-IoT2023
def prep_ciciot(cap=20000):
    fs = sorted(glob.glob('/home/claude/data/ciciot2023/*.csv'))
    dfs = []
    for f in fs:
        d = pd.read_csv(f, low_memory=False)
        dfs.append(d)
        print('read', os.path.basename(f)[:12], d.shape, flush=True)
    df = pd.concat(dfs, ignore_index=True)
    del dfs
    print('pooled', df.shape, flush=True)

    # class-capped random subsample (order irrelevant: no timestamps in release)
    keep = []
    for lab, g in df.groupby('label', sort=False):
        idx = g.index.values
        if len(idx) > cap:
            idx = RNG.choice(idx, cap, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    df = df.loc[keep].reset_index(drop=True)
    print('after cap', df.shape, flush=True)

    featcols = [c for c in df.columns if c != 'label']
    X = df[featcols].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    nun = X.nunique()
    const = list(nun[nun <= 1].index)
    X = X.drop(columns=const)

    # stratified 70/10/20
    split = np.array(['train'] * len(df), dtype='U5')
    for lab, g in df.groupby('label', sort=False):
        idx = RNG.permutation(g.index.values)
        n = len(idx)
        i1, i2 = int(round(0.70 * n)), int(round(0.80 * n))
        split[idx[i1:i2]] = 'val'
        split[idx[i2:]] = 'test'

    med = X[split == 'train'].median()
    X = X.fillna(med).fillna(0.0).astype(np.float32)

    labels = sorted(df['label'].unique())
    lab2id = {l: i for i, l in enumerate(labels)}
    y = df['label'].map(lab2id).values.astype(np.int16)
    y_bin = (df['label'] != 'BenignTraffic').astype(np.int8).values

    np.savez_compressed(os.path.join(OUT, 'ciciot2023.npz'),
                        X=X.values, y=y, y_bin=y_bin, split=split)
    meta = dict(dataset='CIC-IoT2023', n=int(len(df)), n_features=int(X.shape[1]),
                features=list(X.columns), classes=labels, dropped_constant=const,
                cap=cap, source_rows=2618348, source_parts=len(fs),
                split_counts=pd.Series(split).value_counts().to_dict(),
                class_counts=df['label'].value_counts().to_dict(),
                class_by_split={s: df['label'][split == s].value_counts().to_dict()
                                for s in ('train', 'val', 'test')})
    json.dump(meta, open(os.path.join(OUT, 'ciciot2023_meta.json'), 'w'), indent=1, default=str)
    print('CIC-IoT2023 done', X.shape, len(labels), 'classes', flush=True)


# ------------------------------------------------------------------ UNSW-NB15
def prep_unsw():
    tr = pd.read_csv('/home/claude/data/unswnb15/UNSW_NB15_training-set.csv')
    te = pd.read_csv('/home/claude/data/unswnb15/UNSW_NB15_testing-set.csv')
    assert len(tr) == 175341 and len(te) == 82332, (len(tr), len(te))
    tr['_split'] = 'train'
    te['_split'] = 'test'
    df = pd.concat([tr, te], ignore_index=True)
    df['attack_cat'] = df['attack_cat'].astype(str).str.strip()

    # hold out 10% of the official training partition for validation
    tri = df.index[df['_split'] == 'train'].values
    val = RNG.choice(tri, int(round(0.10 * len(tri))), replace=False)
    df.loc[val, '_split'] = 'val'

    cats = ['proto', 'service', 'state']
    num = [c for c in df.columns if c not in cats + ['id', 'attack_cat', 'label', '_split']]
    Xn = df[num].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    med = Xn[df['_split'] == 'train'].median()
    Xn = Xn.fillna(med).fillna(0.0).astype(np.float32)

    # one-hot categoricals with vocabulary fitted on the training split only;
    # unseen test categories fall into an explicit <UNK> column
    oh = []
    ohnames = []
    for c in cats:
        vocab = sorted(df.loc[df['_split'] == 'train', c].astype(str).unique())
        v = df[c].astype(str).where(df[c].astype(str).isin(vocab), '<UNK>')
        dm = pd.get_dummies(v, prefix=c)
        for name in [f'{c}_{k}' for k in vocab] + [f'{c}_<UNK>']:
            if name not in dm.columns:
                dm[name] = False
        dm = dm[[f'{c}_{k}' for k in vocab] + [f'{c}_<UNK>']]
        oh.append(dm.values.astype(np.float32))
        ohnames += list(dm.columns)
    X = np.hstack([Xn.values] + oh).astype(np.float32)
    featnames = list(Xn.columns) + ohnames

    labels = sorted(df['attack_cat'].unique())
    lab2id = {l: i for i, l in enumerate(labels)}
    y = df['attack_cat'].map(lab2id).values.astype(np.int16)
    y_bin = df['label'].values.astype(np.int8)
    split = df['_split'].values.astype('U5')

    np.savez_compressed(os.path.join(OUT, 'unswnb15.npz'), X=X, y=y, y_bin=y_bin, split=split)
    meta = dict(dataset='UNSW-NB15', n=int(len(df)), n_features=int(X.shape[1]),
                features=featnames, classes=labels,
                split_counts=pd.Series(split).value_counts().to_dict(),
                class_counts=df['attack_cat'].value_counts().to_dict(),
                class_by_split={s: df['attack_cat'][split == s].value_counts().to_dict()
                                for s in ('train', 'val', 'test')},
                note='official train/test partitions of Moustafa & Slay; 10% of the '
                     'training partition held out for validation')
    json.dump(meta, open(os.path.join(OUT, 'unswnb15_meta.json'), 'w'), indent=1, default=str)
    print('UNSW-NB15 done', X.shape, len(labels), 'classes', flush=True)


if __name__ == '__main__':
    prep_unsw()
    prep_ciciot()
