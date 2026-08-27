"""Cost decomposition and end-to-end pipeline timing (Reviewers 16, 17).

Measures, on one CPU thread, each stage separately for a 2048-flow window:
  T_pre    quantile-transform of raw features (edge side)
  T_edge   edge MLP inference
  T_graph  k-NN + host-relation construction (cloud side)
  T_gnn    adaptive GNN inference
  T_cls    argmax / thresholding (negligible, measured anyway)
plus memory of the loaded models, and an end-to-end estimate for the escalated
path that adds a modelled network transfer: bytes = flows x (4B x n_features +
~24B endpoint ids), over a stated backhaul (1 Gbps) with a stated RTT (20 ms).
The network figures are a transparent model, not a measurement, and are labelled
as such in the paper.
"""
import json, time, numpy as np, torch
import gnnlib as G
from experiment import get_data, BENIGN
torch.set_num_threads(1)


def med(f, r=7):
    ts = []
    for _ in range(r):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


out = {}
for dataset in ['ciciot2023', 'ddos2019']:
    z, meta = G.load(dataset)
    X = z['X']; sp = z['split']
    from sklearn.preprocessing import QuantileTransformer
    qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=200000, random_state=0)
    qt.fit(X[sp == 'train'])
    Z, y, yb, sp2, idx, wins, meta = get_data(dataset, 0)
    n_cls = len(meta['classes'])
    torch.manual_seed(0)
    edge = G.MLPNet(Z.shape[1], 32, n_cls, n_layers=1)
    cloud = G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
    w = G.class_weights(y[idx['train']], n_cls)
    edge, _, _ = G.train_model(edge, wins['train'][:30], wins['val'][:8], n_cls, epochs=8, weights=w, seed=0, patience=8)
    cloud, _, _ = G.train_model(cloud, wins['train'][:30], wins['val'][:8], n_cls, epochs=8, weights=w, seed=0, patience=8)
    gw = wins['test'][0]; n = gw['x'].shape[0]
    raw = X[idx['test'][:n]]
    src = z['src'][idx['test'][:n]] if 'src' in z.files else None
    dst = z['dst'][idx['test'][:n]] if 'dst' in z.files else None
    rng = np.random.default_rng(0)
    t_pre = med(lambda: qt.transform(raw))
    with torch.no_grad():
        t_edge = med(lambda: edge(gw['x'], None, None))
        t_knn = med(lambda: G.knn_edges(gw['x'], 8))
        t_host = med(lambda: (G.host_edges(src, 3, rng), G.host_edges(dst, 3, rng))) if src is not None else 0.0
        t_gnn = med(lambda: cloud(gw['x'], gw['ei'], gw['et']))
        logits = cloud(gw['x'], gw['ei'], gw['et'])
        t_cls = med(lambda: logits.argmax(1))
    # modelled network path for one escalated window
    n_feat = Z.shape[1]
    payload = n * (4 * n_feat + 24)
    bw = 1e9 / 8  # 1 Gbps in bytes/s
    rtt = 0.020
    t_net = rtt + payload / bw
    entry = dict(n_flows=n, n_features=int(n_feat),
                 T_pre_ms=1e3 * t_pre, T_edge_ms=1e3 * t_edge, T_knn_ms=1e3 * t_knn,
                 T_host_ms=1e3 * t_host, T_gnn_ms=1e3 * t_gnn, T_cls_ms=1e3 * t_cls,
                 payload_kB=payload / 1e3, T_net_modelled_ms=1e3 * t_net,
                 edge_path_ms=1e3 * (t_pre + t_edge + t_cls),
                 cloud_path_ms=1e3 * (t_pre + t_edge + t_net + t_knn + t_host + t_gnn + t_cls),
                 mem_edge_MB=sum(p.numel() * 4 for p in edge.parameters()) / 1e6,
                 mem_cloud_MB=sum(p.numel() * 4 for p in cloud.parameters()) / 1e6)
    out[dataset] = entry
    print(dataset, {k: round(v, 3) for k, v in entry.items()}, flush=True)
json.dump(out, open('/home/claude/paper/tables/cost_decomposition.json', 'w'), indent=1)
