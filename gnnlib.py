"""Core library: windowed graph construction, GNN layers, training, evaluation.

Everything here is plain PyTorch (sparse scatter aggregation), so results do not
depend on a particular PyTorch-Geometric build.
"""
from __future__ import annotations
import json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (f1_score, balanced_accuracy_score, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix,
                             roc_auc_score, average_precision_score)

PREP = '/home/claude/work/prepared'
DEV = torch.device('cpu')


# --------------------------------------------------------------------- data ---
def load(name):
    z = np.load(os.path.join(PREP, f'{name}.npz'), allow_pickle=False)
    meta = json.load(open(os.path.join(PREP, f'{name}_meta.json')))
    return z, meta


def standardise(X, tr_mask, method='quantile', clip=5.0, n_quantiles=1000, seed=0):
    """Feature normalisation fitted on the training split only.

    method='quantile' maps every feature through its training-set empirical CDF
    onto a standard normal (rank-Gaussianisation).  Flow statistics span many
    orders of magnitude with heavy tails; on such data plain z-scoring leaves a
    neural network with a badly conditioned input and is a well-documented reason
    why neural models look weaker than tree ensembles on tabular benchmarks.  Tree
    ensembles are invariant to any monotone per-feature transform, so this choice
    cannot advantage the neural models unfairly -- it only removes a handicap.
    """
    from sklearn.preprocessing import QuantileTransformer
    X = np.asarray(X, dtype=np.float32)
    if method == 'quantile':
        qt = QuantileTransformer(n_quantiles=min(n_quantiles, int(tr_mask.sum())),
                                 output_distribution='normal', subsample=200000,
                                 random_state=seed)
        qt.fit(X[tr_mask])
        Z = qt.transform(X)
    else:
        Xl = np.sign(X) * np.log1p(np.abs(X))
        mu = Xl[tr_mask].mean(0); sd = Xl[tr_mask].std(0); sd[sd < 1e-8] = 1.0
        Z = (Xl - mu) / sd
    return np.clip(Z, -clip, clip).astype(np.float32)


# ------------------------------------------------------- graph construction ---
def knn_edges(Z: torch.Tensor, k: int):
    """k nearest neighbours by Euclidean distance inside one window."""
    n = Z.shape[0]
    k = min(k, n - 1)
    if k <= 0:
        return torch.empty(2, 0, dtype=torch.long)
    d = torch.cdist(Z, Z)
    d.fill_diagonal_(float('inf'))
    idx = d.topk(k, largest=False).indices              # n x k
    src = idx.reshape(-1)
    dst = torch.arange(n).repeat_interleave(k)
    return torch.stack([src, dst])                      # message src -> dst


def host_edges(ids: np.ndarray, m: int, rng: np.random.Generator):
    """Connect flows that share a host identifier, at most m links per flow."""
    order = np.argsort(ids, kind='stable')
    sorted_ids = ids[order]
    bounds = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1], True])
    src, dst = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        grp = order[a:b]
        g = len(grp)
        if g < 2:
            continue
        mm = min(m, g - 1)
        # sample mm distinct partners per node via cyclic offsets
        offs = rng.choice(np.arange(1, g), size=mm, replace=False)
        for o in offs:
            src.append(grp)
            dst.append(np.roll(grp, int(o)))
    if not src:
        return torch.empty(2, 0, dtype=torch.long)
    return torch.stack([torch.from_numpy(np.concatenate(src)).long(),
                        torch.from_numpy(np.concatenate(dst)).long()])


def build_windows(Z, y, ybin, W, k, src=None, dst=None, m_host=3, seed=0,
                  use_knn=True, use_host=True):
    """Split a split's rows into consecutive windows and build one graph each."""
    rng = np.random.default_rng(seed)
    n = Z.shape[0]
    out = []
    for a in range(0, n, W):
        b = min(a + W, n)
        if b - a < 8:
            continue
        Zw = torch.from_numpy(Z[a:b])
        eis, ets = [], []
        if use_knn:
            e = knn_edges(Zw, k)
            eis.append(e); ets.append(torch.zeros(e.shape[1], dtype=torch.long))
        if use_host and src is not None:
            e = host_edges(src[a:b], m_host, rng)
            eis.append(e); ets.append(torch.ones(e.shape[1], dtype=torch.long))
            e = host_edges(dst[a:b], m_host, rng)
            eis.append(e); ets.append(torch.full((e.shape[1],), 2, dtype=torch.long))
        if eis:
            ei = torch.cat(eis, 1); et = torch.cat(ets)
        else:
            ei = torch.empty(2, 0, dtype=torch.long); et = torch.empty(0, dtype=torch.long)
        out.append(dict(x=Zw, ei=ei, et=et,
                        y=torch.from_numpy(y[a:b].astype(np.int64)),
                        yb=torch.from_numpy(ybin[a:b].astype(np.int64))))
    return out


# -------------------------------------------------------------------- layers ---
def scatter_mean(msg, dst, n):
    out = torch.zeros(n, msg.shape[1], dtype=msg.dtype)
    out.index_add_(0, dst, msg)
    cnt = torch.zeros(n, dtype=msg.dtype)
    cnt.index_add_(0, dst, torch.ones(dst.shape[0], dtype=msg.dtype))
    return out / cnt.clamp(min=1).unsqueeze(1)


def scatter_sum(msg, dst, n):
    out = torch.zeros(n, msg.shape[1], dtype=msg.dtype)
    out.index_add_(0, dst, msg)
    return out


class GCNLayer(nn.Module):
    def __init__(self, i, o):
        super().__init__(); self.lin = nn.Linear(i, o)

    def forward(self, h, ei, et):
        n = h.shape[0]
        s, d = ei[0], ei[1]
        deg = torch.zeros(n).index_add_(0, d, torch.ones(d.shape[0]))
        deg = deg + 1.0                      # self loop
        norm = (deg[s].clamp(min=1) * deg[d].clamp(min=1)).pow(-0.5)
        hh = self.lin(h)
        agg = scatter_sum(hh[s] * norm.unsqueeze(1), d, n)
        return agg + hh / deg.unsqueeze(1)


class SAGELayer(nn.Module):
    def __init__(self, i, o):
        super().__init__(); self.ls = nn.Linear(i, o); self.ln = nn.Linear(i, o)

    def forward(self, h, ei, et):
        n = h.shape[0]
        agg = scatter_mean(h[ei[0]], ei[1], n)
        return self.ls(h) + self.ln(agg)


class GATLayer(nn.Module):
    def __init__(self, i, o, heads=4):
        super().__init__()
        assert o % heads == 0
        self.h, self.dk = heads, o // heads
        self.lin = nn.Linear(i, o)
        self.a_s = nn.Parameter(torch.empty(heads, self.dk)); nn.init.xavier_uniform_(self.a_s)
        self.a_d = nn.Parameter(torch.empty(heads, self.dk)); nn.init.xavier_uniform_(self.a_d)

    def forward(self, h, ei, et):
        n = h.shape[0]
        z = self.lin(h).view(n, self.h, self.dk)
        s, d = ei[0], ei[1]
        e = F.leaky_relu((z[s] * self.a_s).sum(-1) + (z[d] * self.a_d).sum(-1), 0.2)
        e = e - e.max()
        ex = e.exp()
        den = torch.zeros(n, self.h).index_add_(0, d, ex) + 1e-16
        alpha = ex / den[d]
        msg = z[s] * alpha.unsqueeze(-1)
        out = torch.zeros(n, self.h, self.dk).index_add_(0, d, msg)
        return out.reshape(n, self.h * self.dk)


class AdaptiveLayer(nn.Module):
    """Proposed layer.

    Three mechanisms:
      (i)   a learned *relation-aware edge gate* g_ij in (0,1) that reweights and,
            at inference, prunes low-relevance edges;
      (ii)  a learned *per-node mixing coefficient* alpha_i that decides how much
            of the neighbourhood to accept versus the node's own representation --
            this is what makes the layer robust on heterophilous k-NN graphs where
            neighbours frequently carry a different label;
      (iii) degree-scaled normalisation so that hub flows (e.g. a victim host under
            a flood) do not dominate the aggregate.
    """

    def __init__(self, i, o, n_rel=3, gate_hidden=16, prune_tau=0.0, alpha_mode='node'):
        super().__init__()
        self.self_lin = nn.Linear(i, o)
        self.nbr_lin = nn.Linear(i, o)
        self.rel = nn.Embedding(n_rel, gate_hidden)
        # low-dimensional projection of endpoint states keeps the gate cheap
        self.gproj = nn.Linear(i, gate_hidden)
        self.gate = nn.Sequential(nn.Linear(3 * gate_hidden, gate_hidden),
                                  nn.ReLU(), nn.Linear(gate_hidden, 1))
        self.alpha_mode = alpha_mode
        if alpha_mode == 'nbr':
            # alpha_i = f(h_i, mean_j q_j, std_j q_j, log degree): the coefficient
            # sees how dispersed its neighbourhood is, not only its own state
            self.aproj = nn.Linear(i, gate_hidden)
            self.alpha = nn.Sequential(nn.Linear(3 * gate_hidden + 1, gate_hidden),
                                       nn.ReLU(), nn.Linear(gate_hidden, 1))
        else:
            self.alpha = nn.Linear(i, 1)
        self.prune_tau = prune_tau
        self.last_kept = 1.0

    def forward(self, h, ei, et):
        n = h.shape[0]
        s, d = ei[0], ei[1]
        if s.numel() == 0:
            return self.self_lin(h)
        p = self.gproj(h)
        g = torch.sigmoid(self.gate(torch.cat([p[s], p[d], self.rel(et)], 1))).squeeze(1)
        if self.prune_tau > 0 and not self.training:
            keep = g >= self.prune_tau
            self.last_kept = float(keep.float().mean())
            s, d, g = s[keep], d[keep], g[keep]
            if s.numel() == 0:
                return self.self_lin(h)
        msg = self.nbr_lin(h[s]) * g.unsqueeze(1)
        den = torch.zeros(n).index_add_(0, d, g) + 1e-6
        agg = scatter_sum(msg, d, n) / den.unsqueeze(1)
        if self.alpha_mode == 'nbr':
            q = self.aproj(h)
            mu = scatter_mean(q[s], d, n)
            var = scatter_mean(q[s] ** 2, d, n) - mu ** 2
            sdn = (var.clamp(min=0) + 1e-8).sqrt()
            deg = torch.zeros(n).index_add_(0, d, torch.ones(d.shape[0]))
            a = torch.sigmoid(self.alpha(torch.cat([q, mu, sdn,
                                                    deg.clamp(min=1).log().unsqueeze(1)], 1)))
        else:
            a = torch.sigmoid(self.alpha(h))
        return (1 - a) * self.self_lin(h) + a * agg


LAYERS = dict(gcn=GCNLayer, sage=SAGELayer, gat=GATLayer, adaptive=AdaptiveLayer)


class GNN(nn.Module):
    def __init__(self, d_in, d_hid, n_cls, kind='adaptive', n_layers=2,
                 dropout=0.2, prune_tau=0.0, alpha_mode='node'):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.LayerNorm(d_hid))
        L = LAYERS[kind]
        mk = (lambda i, o: L(i, o, prune_tau=prune_tau, alpha_mode=alpha_mode)) if kind == 'adaptive' else (lambda i, o: L(i, o))
        self.layers = nn.ModuleList([mk(d_hid, d_hid) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_hid) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_hid, n_cls)
        self.kind = kind

    def forward(self, x, ei, et):
        h = self.enc(x)
        for lay, nrm in zip(self.layers, self.norms):
            h = nrm(h + self.drop(F.relu(lay(h, ei, et))))
        return self.head(h)


class MLPNet(nn.Module):
    def __init__(self, d_in, d_hid, n_cls, n_layers=2, dropout=0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.LayerNorm(d_hid))
        self.body = nn.ModuleList([nn.Linear(d_hid, d_hid) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_hid) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_hid, n_cls)
        self.kind = 'mlp'

    def forward(self, x, ei=None, et=None):
        h = self.enc(x)
        for lay, nrm in zip(self.body, self.norms):
            h = nrm(h + self.drop(F.relu(lay(h))))
        return self.head(h)


class DeepSetsNet(nn.Module):
    """Graph-free window-context baseline (DeepSets / permutation-invariant pooling).

    Each flow sees its own features and a learned permutation-invariant summary of the
    *whole window* (mean, max and standard deviation of the encoded window), so it has
    access to other flows' features without any graph relation. Comparing this against
    the graph models separates "seeing the window" from "seeing who talked to whom".
    """

    def __init__(self, d_in, d_hid, n_cls, n_layers=2, dropout=0.2, pool='mms'):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.LayerNorm(d_hid))
        self.pool = pool
        n_ctx = {'mean': 1, 'mms': 3}[pool]
        self.ctx = nn.Sequential(nn.Linear(d_hid * n_ctx, d_hid), nn.ReLU(), nn.LayerNorm(d_hid))
        self.mix = nn.Linear(2 * d_hid, d_hid)
        self.body = nn.ModuleList([nn.Linear(d_hid, d_hid) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_hid) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_hid, n_cls)
        self.kind = 'deepsets'

    def forward(self, x, ei=None, et=None):
        h = self.enc(x)
        if self.pool == 'mean':
            c = h.mean(0, keepdim=True)
        else:
            c = torch.cat([h.mean(0, keepdim=True), h.max(0, keepdim=True).values,
                           h.std(0, unbiased=False, keepdim=True)], dim=1)
        c = self.ctx(c).expand(h.shape[0], -1)
        h = F.relu(self.mix(torch.cat([h, c], dim=1)))
        for lay, nrm in zip(self.body, self.norms):
            h = nrm(h + self.drop(F.relu(lay(h))))
        return self.head(h)


class SetTransformerNet(nn.Module):
    """Graph-free window-context baseline with attention over the whole window.

    A single multi-head self-attention block over the flows of a window (no relation
    structure, every flow may attend to every other), followed by the same residual
    body as the other neural models.
    """

    def __init__(self, d_in, d_hid, n_cls, n_layers=2, dropout=0.2, heads=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.LayerNorm(d_hid))
        self.attn = nn.MultiheadAttention(d_hid, heads, dropout=dropout, batch_first=True)
        self.anorm = nn.LayerNorm(d_hid)
        self.body = nn.ModuleList([nn.Linear(d_hid, d_hid) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_hid) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_hid, n_cls)
        self.kind = 'settrans'

    def forward(self, x, ei=None, et=None):
        h = self.enc(x)
        a, _ = self.attn(h.unsqueeze(0), h.unsqueeze(0), h.unsqueeze(0), need_weights=False)
        h = self.anorm(h + self.drop(a.squeeze(0)))
        for lay, nrm in zip(self.body, self.norms):
            h = nrm(h + self.drop(F.relu(lay(h))))
        return self.head(h)


# ------------------------------------------------------------------ training ---
def class_weights(y, n_cls, mode='sqrt'):
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    cnt[cnt == 0] = 1.0
    w = cnt.sum() / cnt
    if mode == 'sqrt':
        w = np.sqrt(w)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def train_model(model, tr_w, va_w, n_cls, y_key='y', epochs=40, lr=2e-3, wd=1e-4,
                weights=None, patience=8, seed=0, log=None):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, bad = -1.0, None, 0
    order = np.arange(len(tr_w))
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        model.train()
        rng.shuffle(order)
        tot = 0.0
        for i in order:
            g = tr_w[i]
            opt.zero_grad()
            out = model(g['x'], g['ei'], g['et'])
            loss = F.cross_entropy(out, g[y_key], weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach())
        sched.step()
        yt, yp, _ = predict(model, va_w, y_key)
        f1 = f1_score(yt, yp, average='macro', zero_division=0)
        hist.append(dict(epoch=ep, loss=tot / max(1, len(order)), val_macro_f1=float(f1)))
        if log:
            print(f'  ep{ep:02d} loss {tot/max(1,len(order)):.4f} val_macroF1 {f1:.4f}', flush=True)
        if f1 > best + 1e-5:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best


@torch.no_grad()
def predict(model, windows, y_key='y'):
    model.eval()
    ys, ps, logits = [], [], []
    for g in windows:
        out = model(g['x'], g['ei'], g['et'])
        logits.append(out)
        ps.append(out.argmax(1))
        ys.append(g[y_key])
    return (torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(logits))


# ---------------------------------------------------------------- evaluation ---
def evaluate(y_true, y_pred, logits=None, n_cls=None, binary_pos=None):
    r = dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        weighted_f1=float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
    )
    p, rc, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(n_cls) if n_cls else None, zero_division=0)
    r['per_class'] = dict(precision=p.tolist(), recall=rc.tolist(),
                          f1=f.tolist(), support=sup.tolist())
    if binary_pos is not None and logits is not None:
        prob = torch.softmax(logits, 1).numpy()
        pos = prob[:, binary_pos]
        yt = (y_true == binary_pos).astype(int)
        if yt.min() != yt.max():
            r['roc_auc'] = float(roc_auc_score(yt, pos))
            r['pr_auc'] = float(average_precision_score(yt, pos))
    return r


def binary_report(y_true_bin, y_pred_bin, score_attack=None):
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    out = dict(tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
               accuracy=float((tp + tn) / max(1, tp + tn + fp + fn)),
               precision=float(tp / max(1, tp + fp)),
               recall=float(tp / max(1, tp + fn)),
               fpr=float(fp / max(1, fp + tn)),
               f1=float(2 * tp / max(1, 2 * tp + fp + fn)))
    if score_attack is not None:
        out['roc_auc'] = float(roc_auc_score(y_true_bin, score_attack))
        out['pr_auc'] = float(average_precision_score(y_true_bin, score_attack))
    return out


def count_params(m):
    return int(sum(p.numel() for p in m.parameters()))


@torch.no_grad()
def latency(model, windows, repeats=3, threads=1):
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    model.eval()
    ws = windows[:min(20, len(windows))]
    for g in ws[:2]:
        model(g['x'], g['ei'], g['et'])
    ts, nn_ = [], 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        for g in ws:
            model(g['x'], g['ei'], g['et'])
        ts.append(time.perf_counter() - t0)
        nn_ = sum(g['x'].shape[0] for g in ws)
    torch.set_num_threads(old)
    t = float(np.median(ts))
    return dict(total_s=t, n_flows=int(nn_), us_per_flow=1e6 * t / max(1, nn_),
                ms_per_window=1e3 * t / max(1, len(ws)), threads=threads)
