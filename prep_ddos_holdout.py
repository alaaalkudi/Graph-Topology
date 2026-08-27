"""Build an UNTOUCHED holdout slice of CIC-DDoS2019.

The main preparation keeps every k-th row of each (capture file, label) stream, where
k = len(stream)/25000. This script keeps a *disjoint* stride of the same streams -- rows
offset by half a step from the ones the study used -- so no flow in this slice has been
seen by any model, any hyper-parameter choice, any table or any figure in the paper.

It is an untouched sample, not an independent deployment: the same capture, the same
hosts and the same labelling procedure produced it, so it tests whether a conclusion
survives resampling and retraining, not whether it transfers to another network. That
distinction is stated wherever the results are used.

Everything else -- feature set, dropped columns, median imputation fitted on this
slice's own training portion, the per-(file,label) temporal 70/10/20 split, and the
endpoint construction -- follows the main pipeline exactly.
"""
import glob, json, os
import numpy as np
import pandas as pd

SRC = '/home/claude/data/cicddos2019'
OUT = '/home/claude/work/prepared'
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

df_all = pd.concat(frames, ignore_index=True)
del frames
print('pooled', df_all.shape, flush=True)

used, hold = [], []
for (fl, lab), g in df_all.groupby(['_file', 'Label'], sort=False):
    n = len(g)
    if n <= CAP:
        # the study used this stream whole; nothing of it is untouched
        used.append(g.index.values)
        continue
    step = n / CAP
    idx_used = (np.arange(CAP) * step).astype(np.int64)
    # the offset stride: half a step later, so the two index sets are disjoint
    idx_hold = np.minimum((np.arange(CAP) * step + step / 2).astype(np.int64), n - 1)
    idx_hold = np.setdiff1d(idx_hold, idx_used)
    used.append(g.index.values[idx_used])
    hold.append(g.index.values[idx_hold])

used_idx = np.sort(np.concatenate(used))
hold_idx = np.sort(np.concatenate(hold))
overlap = np.intersect1d(used_idx, hold_idx)
print('rows used by the study %d, untouched holdout %d, overlap %d'
      % (len(used_idx), len(hold_idx), len(overlap)), flush=True)
assert len(overlap) == 0, 'the holdout must share no row with the study'

df = df_all.loc[hold_idx].reset_index(drop=True)
del df_all
print('holdout', df.shape, flush=True)
print(df['Label'].value_counts(), flush=True)

df['_split'] = 'train'
for _, g in df.groupby(['_file', 'Label'], sort=False):
    g = g.sort_values('_ts', kind='stable')
    n = len(g)
    i1, i2 = int(round(0.70 * n)), int(round(0.80 * n))
    df.loc[g.index[i1:i2], '_split'] = 'val'
    df.loc[g.index[i2:], '_split'] = 'test'

src_host = (df['Source IP'].astype(str) + ':' + df['Source Port'].astype(str)).values
dst_host = (df['Destination IP'].astype(str) + ':' + df['Destination Port'].astype(str)).values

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

# the label vocabulary must match the study's, so that class indices are comparable
main_meta = json.load(open(os.path.join(OUT, 'ddos2019_meta.json')))
labels = main_meta['classes']
lab2id = {l: i for i, l in enumerate(labels)}
missing = sorted(set(df['Label'].unique()) - set(labels))
assert not missing, 'holdout carries labels the study never saw: %s' % missing
y = df['Label'].map(lab2id).values.astype(np.int16)
y_bin = (df['Label'] != 'BENIGN').astype(np.int8).values
day = pd.to_datetime(df['_ts']).dt.strftime('%Y-%m-%d').values

np.savez_compressed(os.path.join(OUT, 'ddos2019hold.npz'),
                    X=X.values, y=y, y_bin=y_bin,
                    split=df['_split'].values.astype('U5'),
                    src=src_host.astype('U24'), dst=dst_host.astype('U24'),
                    day=day.astype('U10'),
                    t=(pd.to_datetime(df['_ts']).astype('int64') // 1000).values,
                    capture=df['_file'].values.astype('U32'))
meta = dict(dataset='CIC-DDoS2019 (untouched holdout stride)', n=int(len(df)),
            n_features=int(X.shape[1]), features=featcols, classes=labels,
            dropped_constant=const_cols, cap=CAP,
            provenance='rows disjoint from prepared/ddos2019.npz by construction',
            split_counts=df['_split'].value_counts().to_dict(),
            class_counts=df['Label'].value_counts().to_dict(),
            n_src_nodes=int(pd.unique(src_host).size),
            n_dst_nodes=int(pd.unique(dst_host).size))
json.dump(meta, open(os.path.join(OUT, 'ddos2019hold_meta.json'), 'w'), indent=1, default=str)
print('wrote ddos2019hold.npz')
