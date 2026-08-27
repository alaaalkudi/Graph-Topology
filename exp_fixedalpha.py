import sys, json, time
import numpy as np, torch
import gnnlib as G
from experiment import get_data, _patch_adaptive
from sklearn.metrics import f1_score
torch.set_num_threads(1)
alpha_val = float(sys.argv[1]); seed = int(sys.argv[2])
Z, y, yb, sp, idx, wins, meta = get_data('ddos2019', seed)
n_cls = len(meta['classes'])
torch.manual_seed(seed)
model = G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
# patch: fixed alpha at alpha_val, keep gate
def fwd(self, h, ei, et):
    n = h.shape[0]; s, d = ei[0], ei[1]
    if s.numel() == 0: return self.self_lin(h)
    p = self.gproj(h)
    g = torch.sigmoid(self.gate(torch.cat([p[s], p[d], self.rel(et)], 1))).squeeze(1)
    msg = self.nbr_lin(h[s]) * g.unsqueeze(1)
    den = torch.zeros(n).index_add_(0, d, g) + 1e-6
    agg = G.scatter_sum(msg, d, n) / den.unsqueeze(1)
    a = torch.full((n, 1), alpha_val)
    return (1 - a) * self.self_lin(h) + a * agg
for lay in model.layers: lay.forward = fwd.__get__(lay, type(lay))
w = G.class_weights(y[idx['train']], n_cls)
model, _, _ = G.train_model(model, wins['train'], wins['val'], n_cls, epochs=60, weights=w, seed=seed, patience=10)
yt, yp, _ = G.predict(model, wins['test'])
r = dict(exp='fixed_alpha', alpha=alpha_val, seed=seed,
         macro=float(f1_score(yt, yp, average='macro', zero_division=0)))
open('/home/claude/work/results/fixed_alpha.jsonl','a').write(json.dumps(r)+'\n')
print(r, flush=True)
