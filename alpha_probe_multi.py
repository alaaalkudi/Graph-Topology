import json, numpy as np, torch
import gnnlib as G
from experiment import get_data
torch.set_num_threads(1)
out=[]
for seed in (0,1,2):
    Z, y, yb, sp, idx, wins, meta = get_data('ddos2019', seed)
    n_cls=len(meta['classes']); torch.manual_seed(seed)
    m=G.GNN(Z.shape[1],128,n_cls,kind='adaptive')
    w=G.class_weights(y[idx['train']],n_cls)
    m,_,_=G.train_model(m,wins['train'],wins['val'],n_cls,epochs=60,weights=w,seed=seed,patience=10)
    rec={'seed':seed}
    for split in ('train','test'):
        vals={0:[],1:[]}
        hooks=[]
        def hf(i):
            def hook(mod,inp,o):
                h=inp[0]; a=torch.sigmoid(mod.alpha(h)).squeeze(1).detach().numpy(); vals[i].append(a)
            return hook
        for i,lay in enumerate(m.layers): hooks.append(lay.register_forward_hook(hf(i)))
        with torch.no_grad():
            for g in wins[split]: m(g['x'],g['ei'],g['et'])
        for h in hooks: h.remove()
        for i in (0,1):
            a=np.concatenate(vals[i])
            rec[f'{split}_layer{i}']=dict(mean=float(a.mean()),std=float(a.std()),
                                          p10=float(np.percentile(a,10)),p50=float(np.percentile(a,50)),p90=float(np.percentile(a,90)))
    out.append(rec); print(rec, flush=True)
json.dump(out, open('/home/claude/paper/tables/alpha_probe_multi.json','w'), indent=1)
