"""Edge-gate deep dive (Reviewer 4): gate value distribution by relation type,
by attack class, and correlation between mean incoming gate and per-node error.
Runs on CIC-DDoS2019 (host graph) and CIC-IoT2023 (kNN only)."""
import json, os, numpy as np, torch
import gnnlib as G
from experiment import get_data, BENIGN
torch.set_num_threads(1)
out = {}
for dataset in ['ddos2019', 'ciciot2023']:
    Z, y, yb, sp, idx, wins, meta = get_data(dataset, 0)
    n_cls = len(meta['classes'])
    torch.manual_seed(0)
    m = G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
    w = G.class_weights(y[idx['train']], n_cls)
    m, _, _ = G.train_model(m, wins['train'], wins['val'], n_cls, epochs=60, weights=w, seed=0, patience=10)
    gates = []
    def hook(mod, inp, o):
        h, ei, et = inp
        if ei.numel() == 0: return
        p = mod.gproj(h); s, d = ei[0], ei[1]
        g = torch.sigmoid(mod.gate(torch.cat([p[s], p[d], mod.rel(et)], 1))).squeeze(1)
        gates.append((g.detach().numpy(), et.numpy(), d.numpy()))
    hnd = m.layers[0].register_forward_hook(hook)
    yt, yp, _ = G.predict(m, wins['test'])
    # recompute per-window to align node errors with gates
    rel_names = ['knn', 'src', 'dst']
    allg = np.concatenate([a for a, _, _ in gates]) if gates else np.array([])
    alle = np.concatenate([b for _, b, _ in gates]) if gates else np.array([])
    entry = dict(dataset=dataset,
                 gate_by_relation={rel_names[k]: dict(mean=float(allg[alle == k].mean()),
                                                      std=float(allg[alle == k].std()),
                                                      frac_low=float((allg[alle == k] < 0.2).mean()),
                                                      frac_high=float((allg[alle == k] > 0.8).mean()),
                                                      n=int((alle == k).sum()))
                                   for k in range(3) if (alle == k).any()},
                 overall=dict(mean=float(allg.mean()), frac_low=float((allg < 0.2).mean()),
                              frac_high=float((allg > 0.8).mean())))
    # gate vs error: mean incoming gate per node, correlate with misclassification
    node_gate, node_err = [], []
    off = 0
    for (g, et, d), win in zip(gates, wins['test']):
        n = win['x'].shape[0]
        mg = np.zeros(n); cnt = np.zeros(n)
        np.add.at(mg, d, g); np.add.at(cnt, d, 1.0)
        mg = mg / np.clip(cnt, 1, None)
        yy = win['y'].numpy()
        pp = yp[off:off+n]; off += n
        node_gate.append(mg); node_err.append((pp != yy).astype(float))
    ng = np.concatenate(node_gate); ne = np.concatenate(node_err)
    if ng.std() > 0:
        entry['corr_meangate_error'] = float(np.corrcoef(ng, ne)[0, 1])
        entry['meangate_correct'] = float(ng[ne == 0].mean()); entry['meangate_wrong'] = float(ng[ne == 1].mean())
    out[dataset] = entry
    print(dataset, 'gate by relation:', {k: round(v['mean'], 3) for k, v in entry['gate_by_relation'].items()},
          'corr(gate,err)=', round(entry.get('corr_meangate_error', float('nan')), 3), flush=True)
json.dump(out, open('/home/claude/paper/tables/gate_probe.json', 'w'), indent=1)
