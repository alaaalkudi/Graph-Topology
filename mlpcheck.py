import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
from sklearn.metrics import f1_score
from sklearn.preprocessing import QuantileTransformer
import gnnlib as G
torch.set_num_threads(2)
z,meta=G.load('ciciot2023'); X=z['X']; y=z['y'].astype(int); sp=z['split']
tr,va,te=[np.flatnonzero(sp==s) for s in ('train','val','test')]
def run(Z, tag, bs=256, epochs=25, hid=256):
    n_cls=len(meta['classes'])
    m=nn.Sequential(nn.Linear(Z.shape[1],hid),nn.ReLU(),nn.LayerNorm(hid),nn.Linear(hid,hid),nn.ReLU(),nn.LayerNorm(hid),nn.Linear(hid,hid),nn.ReLU(),nn.Linear(hid,n_cls))
    opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-4)
    w=G.class_weights(y[tr],n_cls)
    Xt=torch.tensor(Z[tr]); yt=torch.tensor(y[tr]); Xv=torch.tensor(Z[va]); Xe=torch.tensor(Z[te])
    best=0;bs_state=None
    for ep in range(epochs):
        m.train(); perm=torch.randperm(len(Xt))
        for i in range(0,len(Xt),bs):
            b=perm[i:i+bs]; opt.zero_grad(); loss=F.cross_entropy(m(Xt[b]),yt[b],weight=w); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): pv=m(Xv).argmax(1).numpy()
        f=f1_score(y[va],pv,average='macro')
        if f>best: best=f; bs_state={k:v.clone() for k,v in m.state_dict().items()}
    m.load_state_dict(bs_state); m.eval()
    with torch.no_grad(): pe=m(Xe).argmax(1).numpy()
    print(tag,'bs',bs,'val',round(best,4),'test macroF1',round(f1_score(y[te],pe,average='macro'),4),flush=True)
t=time.time()
Z1=G.standardise(X,sp=='train'); run(Z1,'signedlog+z')
qt=QuantileTransformer(n_quantiles=1000,output_distribution='normal',random_state=0).fit(X[tr]); Z2=qt.transform(X).astype(np.float32); run(Z2,'quantile')
run(Z1,'signedlog+z bs2048',bs=2048)
print('time',time.time()-t)
