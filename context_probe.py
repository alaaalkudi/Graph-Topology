"""A controlled environment that separates *window context* from *endpoint topology*.

Motivation. The paper's empirical finding is that on the data examined, a graph-free
model that pools over the window matches a GNN over the same window. That is a statement
about those datasets, not a principle. To state a principle one needs an environment in
which the two information sources can be dialled independently, and in which the point
where they diverge can be predicted before any model is trained.

Construction. There are F attack families and one benign class.

  * Per-flow features carry "attack versus benign" strongly, but carry *which family*
    only weakly: family f shifts one feature dimension by `delta`, against unit noise.
    A single flow therefore cannot be attributed (per-flow SNR = delta); the mean of n
    flows of one family can (SNR = delta*sqrt(n)).
  * Every family attacks the SAME victim service, so shared-destination structure is
    uninformative. Each family emits from its own pool of source hosts, so
    shared-source structure groups flows by family exactly.
  * `m` families are active simultaneously in an attacked window.

Predicted behaviour, before training:

  m = 1  the window's mean is shifted by delta*e_f, so pooling over the window
         identifies the family: a set model suffices and the graph adds nothing.
  m = F  the window's mean is shifted by the average of all F family directions,
         which is identical in every window: pooling is uninformative for
         attribution, while grouping by source host is exactly as informative as
         before. The graph should separate from the set model here and only here.

This is a constructed existence proof for the condition, not evidence about real
traffic. It is what turns "the graph did not help on our data" into "the graph helps
when, and only when, endpoint groups are purer in the label than the window is".
"""
import numpy as np

D = 8                       # feature dimensions
CLASSES = ['benign', 'atk_a', 'atk_b', 'atk_c', 'atk_d']
N_FAMILIES = 4


def generate(n_windows=200, m=1, delta=0.30, seed=0,
             flows_per_window=400, attack_frac=0.6, srcs_per_family=6):
    """Return the same dict schema as the other generators.

    `m` is the number of attack families active in one window (1..N_FAMILIES).
    `delta` is the per-family feature shift, in units of the per-flow noise s.d.
    """
    rng = np.random.default_rng(seed)
    m = int(np.clip(m, 1, N_FAMILIES))
    victim = '10.0.0.1:9000'

    rows, labels, src, dst, ts, wid = [], [], [], [], [], []
    for w in range(n_windows):
        fams = rng.choice(N_FAMILIES, size=m, replace=False)
        n_atk = int(flows_per_window * attack_frac)
        n_ben = flows_per_window - n_atk

        # benign: mean 0, its own hosts, ordinary services
        x = rng.normal(0.0, 1.0, size=(n_ben, D))
        for i in range(n_ben):
            rows.append(x[i])
            labels.append(0)
            src.append('192.168.%d.%d:%d' % (i // 250, i % 250 + 2, rng.integers(1024, 65535)))
            dst.append('10.0.0.1:%d' % rng.choice([80, 443, 1883]))
            ts.append(float(w)); wid.append(w)

        # attacks: shared mean shift on dim 0 (attack vs benign is easy per flow),
        # plus a weak family-specific shift on dim 1+f (attribution is not)
        per_fam = n_atk // m
        for f in fams:
            mu = np.zeros(D)
            mu[0] = 1.6                       # attack signature, strong
            mu[1 + int(f)] = delta            # family signature, weak
            xa = rng.normal(mu, 1.0, size=(per_fam, D))
            for i in range(per_fam):
                rows.append(xa[i])
                labels.append(1 + int(f))
                host = int(rng.integers(0, srcs_per_family))
                src.append('172.%d.%d.%d:%d' % (16 + int(f), host // 250, host % 250 + 2,
                                                rng.integers(1024, 65535)))
                dst.append(victim)            # every family hits the same service
                ts.append(float(w)); wid.append(w)

    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    yb = (y > 0).astype(np.int64)
    return dict(X=X, y=y, yb=yb, src=np.array(src), dst=np.array(dst),
                t=np.array(ts), window=np.array(wid), classes=CLASSES,
                features=['f%d' % i for i in range(D)])


def purity(y, keys, min_size=6, restrict=None):
    """Mean fraction of a group's flows carrying that group's majority label.

    `restrict` limits the count to a subset of flows (used to measure attribution
    purity among attack flows only: whether benign dominates a window says nothing
    about whether the window can name *which* attack a flow belongs to).
    """
    if restrict is not None:
        y = y[restrict]
        keys = keys[restrict]
    out = []
    order = np.argsort(keys, kind='stable')
    ks, ys = keys[order], y[order]
    edges = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < min_size:
            continue
        c = np.bincount(ys[a:b], minlength=int(y.max()) + 1)
        out.append(c.max() / (b - a))
    return float(np.mean(out)) if out else float('nan')


if __name__ == '__main__':
    for m in (1, 2, 3, 4):
        d = generate(n_windows=60, m=m, seed=0)
        y, win = d['y'], d['window']
        srch = np.array([s.split(':')[0] for s in d['src']])
        # group key must be unique per (window, host): groups live inside a window
        gkey = np.array(['%d|%s' % (w, h) for w, h in zip(win, srch)])
        wkey = np.array(['%d' % w for w in win])
        print('m=%d  window purity %.3f   source-group purity %.3f   rows %d'
              % (m, purity(y, wkey), purity(y, gkey), len(y)))
