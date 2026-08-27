"""Instrument the mixing coefficient alpha_i of a trained adaptive GNN on CIC-DDoS2019.
Trains one model (seed 0, main-grid recipe), then records alpha per layer on the
training windows and on the test windows, and the window label purity."""
import json, numpy as np, torch
import gnnlib as G
from experiment import get_data
torch.set_num_threads(1)
Z, y, yb, sp, idx, wins, meta = get_data('ddos2019', 0)
n_cls = len(meta['classes'])
torch.manual_seed(0)
model = G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
w = G.class_weights(y[idx['train']], n_cls)
model, hist, best = G.train_model(model, wins['train'], wins['val'], n_cls, epochs=60, weights=w, seed=0, patience=10)
alphas = {}
def hook_factory(name):
    def hook(mod, inp, out):
        h = inp[0]
        a = torch.sigmoid(mod.alpha(h)).squeeze(1).detach().numpy()
        alphas.setdefault(name, []).append(a)
    return hook
for i, lay in enumerate(model.layers):
    lay.register_forward_hook(hook_factory(f'layer{i}'))
out = {}
for split in ['train', 'test']:
    alphas.clear()
    model.eval()
    purity = []
    with torch.no_grad():
        for g in wins[split]:
            model(g['x'], g['ei'], g['et'])
            yy = g['y'].numpy(); purity.append(np.bincount(yy).max() / len(yy))
    out[split] = {k: dict(mean=float(np.concatenate(v).mean()), std=float(np.concatenate(v).std()),
                          p10=float(np.percentile(np.concatenate(v), 10)), p90=float(np.percentile(np.concatenate(v), 90)))
                  for k, v in alphas.items()}
    out[split]['window_purity_mean'] = float(np.mean(purity))
    # alpha by class purity of window: low-purity vs high-purity windows (layer1)
    a1 = alphas['layer1']; hi = [a.mean() for a, p in zip(a1, purity) if p >= 0.95]; lo = [a.mean() for a, p in zip(a1, purity) if p < 0.8]
    out[split]['layer1_alpha_highpurity_windows'] = float(np.mean(hi)) if hi else None
    out[split]['layer1_alpha_lowpurity_windows'] = float(np.mean(lo)) if lo else None
    out[split]['n_lowpurity_windows'] = len(lo); out[split]['n_windows'] = len(purity)
# also gate statistics on test
gates = []
def ghook(mod, inp, out_):
    h, ei, et = inp
    p = mod.gproj(h); s, d = ei[0], ei[1]
    g = torch.sigmoid(mod.gate(torch.cat([p[s], p[d], mod.rel(et)], 1))).squeeze(1).detach().numpy()
    gates.append((g, et.numpy()))
hh = model.layers[0].register_forward_hook(ghook)
with torch.no_grad():
    for g in wins['test'][:30]: model(g['x'], g['ei'], g['et'])
gg = np.concatenate([a for a, _ in gates]); ee = np.concatenate([b for _, b in gates])
out['gate_test_layer0'] = {r: dict(mean=float(gg[ee == k].mean()), std=float(gg[ee == k].std())) for k, r in enumerate(['knn', 'src', 'dst']) if (ee == k).any()}
out['test_macro_f1'] = float(__import__('sklearn.metrics', fromlist=['f1_score']).f1_score(*G.predict(model, wins['test'])[:2], average='macro'))
json.dump(out, open('/home/claude/paper/tables/alpha_probe_ddos.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
