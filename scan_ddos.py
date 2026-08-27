import glob, os, pandas as pd, numpy as np
fs = sorted(glob.glob('/home/claude/data/cicddos2019/*.csv'))
use = [' Source IP', ' Destination IP', ' Source Port', ' Destination Port', ' Protocol', ' Timestamp', ' Label']
rows = []
for f in fs:
    hdr = pd.read_csv(f, nrows=0, encoding='latin-1')
    cols = list(hdr.columns)
    pick = [c for c in cols if c.strip() in ('Source IP','Destination IP','Source Port','Destination Port','Protocol','Timestamp','Label','Inbound')]
    d = pd.read_csv(f, usecols=pick, encoding='latin-1', low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    ts = pd.to_datetime(d['Timestamp'], errors='coerce', format='mixed')
    lab = d['Label'].astype(str).str.strip()
    rows.append(dict(file=os.path.basename(f), n=len(d), t0=ts.min(), t1=ts.max(),
                     n_src=d['Source IP'].nunique(), n_dst=d['Destination IP'].nunique(),
                     nan_ts=int(ts.isna().sum()),
                     labels='; '.join(f'{k}:{v}' for k, v in lab.value_counts().items())))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('/home/claude/work/ddos_scan.csv', index=False)
