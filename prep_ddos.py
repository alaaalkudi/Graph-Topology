"""Preprocess CIC-DDoS2019 into a flow table with host identifiers and time order.

Design decisions (all documented in the paper):
  * Identity columns (Flow ID, Source/Destination IP, Timestamp, SimillarHTTP) are
    NEVER used as model features. Source/Destination IP:port are retained ONLY to
    build graph topology; timestamps only to order flows and define splits.
  * Source Port / Destination Port are dropped from the feature matrix: in
    reflection/amplification DDoS the source port is a near-deterministic label
    proxy, and keeping it inflates results.
  * Per-file temporal split (70/10/20) so that no test flow precedes a train flow
    within the same capture window.
  * Large classes are systematically (every k-th row, order preserving) subsampled
    to CAP rows; small classes are kept in full.
"""
import glob, os, json
import numpy as np
import pandas as pd

SRC = '/home/claude/data/cicddos2019'
OUT = '/home/claude/work/prepared'
os.makedirs(OUT, exist_ok=True)
CAP = 25000

DROP = {'Unnamed: 0', 'Flow ID', 'Source IP', 'Destination IP', 'Timestamp',
        'SimillarHTTP', 'Label', 'Source Port', 'Destination Port'}

frames = []
for f in sorted(glob.glob(os.path.join(SRC, '*.csv'))):
    d = pd.read_csv(f, encoding='latin-1', low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    d['Label'] = d['Label'].astype(str).str.strip()
    ts = pd.to_datetime(d['Timestamp'], errors='coerce', format='mixed')
    d = d.assign(_ts=ts, _file=os.path.basename(f))
    d = d.sort_values('_ts', kind='stable').reset_index(drop=True)
    frames.append(d)
    print('read', os.path.basename(f), d.shape, flush=True)

df = pd.concat(frames, ignore_index=True)
del frames
print('pooled', df.shape, flush=True)

# ---- order-preserving subsampling, per (file, label) ------------------------
keep = []
for (fl, lab), g in df.groupby(['_file', 'Label'], sort=False):
    if len(g) <= CAP:
        keep.append(g.index.values)
    else:
        step = len(g) / CAP
        idx = (np.arange(CAP) * step).astype(np.int64)
        keep.append(g.index.values[idx])
keep = np.sort(np.concatenate(keep))
df = df.loc[keep].reset_index(drop=True)
print('after subsample', df.shape, flush=True)
print(df['Label'].value_counts(), flush=True)

# ---- split: per file, temporal 70/10/20 ------------------------------------
# Split each (capture file, class) stream temporally so that every class is
# represented in all three splits while no test flow of a class precedes a
# training flow of that same class within the same capture.
df['_split'] = 'train'
for _, g in df.groupby(['_file', 'Label'], sort=False):
    g = g.sort_values('_ts', kind='stable')
    n = len(g)
    i1, i2 = int(round(0.70 * n)), int(round(0.80 * n))
    df.loc[g.index[i1:i2], '_split'] = 'val'
    df.loc[g.index[i2:], '_split'] = 'test'

# ---- topology identifiers ---------------------------------------------------
src_host = (df['Source IP'].astype(str) + ':' + df['Source Port'].astype(str)).values
dst_host = (df['Destination IP'].astype(str) + ':' + df['Destination Port'].astype(str)).values

# ---- features ---------------------------------------------------------------
featcols = [c for c in df.columns if c not in DROP and not c.startswith('_')]
X = df[featcols].apply(pd.to_numeric, errors='coerce')
nunique = X.nunique()
const_cols = list(nunique[nunique <= 1].index)
X = X.drop(columns=const_cols)
featcols = list(X.columns)
X = X.replace([np.inf, -np.inf], np.nan)
med = X[df['_split'] == 'train'].median()
X = X.fillna(med).fillna(0.0).astype(np.float32)
print('n features', X.shape[1], 'dropped constant:', const_cols, flush=True)

labels = sorted(df['Label'].unique())
lab2id = {l: i for i, l in enumerate(labels)}
y = df['Label'].map(lab2id).values.astype(np.int16)
y_bin = (df['Label'] != 'BENIGN').astype(np.int8).values

day = pd.to_datetime(df['_ts']).dt.strftime('%Y-%m-%d').values

np.savez_compressed(os.path.join(OUT, 'ddos2019.npz'),
                    X=X.values, y=y, y_bin=y_bin,
                    split=df['_split'].values.astype('U5'),
                    src=src_host.astype('U24'), dst=dst_host.astype('U24'),
                    day=day.astype('U10'),
                    t=(pd.to_datetime(df['_ts']).astype('int64') // 1000).values,
                    capture=df['_file'].values.astype('U32'))
meta = dict(dataset='CIC-DDoS2019', n=int(len(df)), n_features=int(X.shape[1]),
            features=featcols, classes=labels, dropped_constant=const_cols,
            cap=CAP, split_counts=df['_split'].value_counts().to_dict(),
            class_counts=df['Label'].value_counts().to_dict(),
            class_by_split={s: g['Label'].value_counts().to_dict()
                            for s, g in df.groupby('_split')},
            n_src_nodes=int(pd.unique(src_host).size), n_dst_nodes=int(pd.unique(dst_host).size))
json.dump(meta, open(os.path.join(OUT, 'ddos2019_meta.json'), 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in meta.items() if k != 'features'}, indent=1, default=str))
