"""Calibration + escalation-policy suite (FGCS revision).

Per dataset and seed:
  * trains the edge MLP-32 and cloud adaptive GNN with the standard recipe;
  * computes ECE (15 bins), Brier, NLL on the TEST split, before and after
    temperature scaling fitted on the VALIDATION split;
  * saves reliability-diagram bin data;
  * risk--coverage: selective macro-F1 versus coverage using calibrated edge
    confidence; also entropy and margin scores for comparison;
  * validation-selected escalation thresholds tau* (per-flow and per-window,
    chosen to maximise validation cascade macro-F1) and the test performance at
    tau*;
  * cascade error accounting at tau*: corrected (edge wrong -> cloud right) and
    introduced (edge right -> cloud wrong) decisions;
  * clustering: fraction of windows containing 90% of low-confidence flows.
"""
import json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
import gnnlib as G
from experiment import get_data
from sklearn.metrics import f1_score
torch.set_num_threads(1)
RES = '/home/claude/work/results'


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0; n = len(conf); rel = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.sum():
            acc = correct[m].mean(); cf = conf[m].mean()
            e += m.sum() / n * abs(acc - cf)
            rel.append(dict(bin=[float(a), float(b)], n=int(m.sum()), conf=float(cf), acc=float(acc)))
    return float(e), rel


def fit_temperature(logits, y, iters=200):
    T = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=iters)
    L = torch.tensor(logits); Y = torch.tensor(y)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(L / T.clamp(min=1e-2), Y); loss.backward(); return loss
    opt.step(closure)
    return float(T.detach().clamp(min=1e-2))


def metrics(logits, y, T=1.0):
    p = torch.softmax(torch.tensor(logits) / T, 1).numpy()
    conf = p.max(1); pred = p.argmax(1); correct = (pred == y).astype(float)
    n_cls = p.shape[1]
    onehot = np.eye(n_cls)[y]
    brier = float(((p - onehot) ** 2).sum(1).mean())
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
    e, rel = ece(conf, correct)
    return dict(ece=e, brier=brier, nll=nll, acc=float(correct.mean())), rel, p, conf, pred


def run(dataset, seed):
    Z, y, yb, sp, idx, wins, meta = get_data(dataset, seed)
    n_cls = len(meta['classes'])
    torch.manual_seed(seed)
    edge = G.MLPNet(Z.shape[1], 32, n_cls, n_layers=1)
    cloud = G.GNN(Z.shape[1], 128, n_cls, kind='adaptive')
    w = G.class_weights(y[idx['train']], n_cls)
    edge, _, _ = G.train_model(edge, wins['train'], wins['val'], n_cls, epochs=60, weights=w, seed=seed, patience=10)
    cloud, _, _ = G.train_model(cloud, wins['train'], wins['val'], n_cls, epochs=60, weights=w, seed=seed, patience=10)
    out = dict(dataset=dataset, seed=seed)
    # logits on val and test
    yv, pv_e, lv_e = G.predict(edge, wins['val']); _, pv_c, lv_c = G.predict(cloud, wins['val'])
    yt, pt_e, lt_e = G.predict(edge, wins['test']); _, pt_c, lt_c = G.predict(cloud, wins['test'])
    lv_e = lv_e.numpy(); lt_e = lt_e.numpy(); lv_c = lv_c.numpy(); lt_c = lt_c.numpy()
    # calibration of the EDGE model (the escalation score source)
    T = fit_temperature(lv_e, yv)
    pre, rel_pre, _, conf_pre, _ = metrics(lt_e, yt, 1.0)
    post, rel_post, p_cal, conf_cal, pred_e = metrics(lt_e, yt, T)
    out['edge_calibration'] = dict(temperature=T, pre=pre, post=post,
                                   reliability_pre=rel_pre, reliability_post=rel_post)
    Tc = fit_temperature(lv_c, yv)
    prec, _, _, _, _ = metrics(lt_c, yt, 1.0)
    postc, _, _, _, _ = metrics(lt_c, yt, Tc)
    out['cloud_calibration'] = dict(temperature=Tc, pre=prec, post=postc)
    # ---- risk-coverage with three scores (calibrated conf, margin, entropy) ----
    p_raw = torch.softmax(torch.tensor(lt_e), 1).numpy()
    srt = np.sort(p_raw, 1)
    margin = srt[:, -1] - srt[:, -2]
    ent = -(p_raw * np.log(np.clip(p_raw, 1e-12, 1))).sum(1)
    rc = {}
    for name, score in [('calibrated_conf', conf_cal), ('raw_conf', p_raw.max(1)), ('margin', margin), ('neg_entropy', -ent)]:
        order = np.argsort(-score)
        curve = []
        for cov in (0.5, 0.7, 0.8, 0.9, 0.95, 1.0):
            k = int(cov * len(yt)); sel = order[:k]
            curve.append(dict(coverage=cov, selective_macro_f1=float(f1_score(yt[sel], pred_e[sel], average='macro', zero_division=0)),
                              selective_acc=float((pred_e[sel] == yt[sel]).mean())))
        rc[name] = curve
    out['risk_coverage'] = rc
    # ---- validation-selected tau for per-flow policy (calibrated conf) ----
    pv_raw = torch.softmax(torch.tensor(lv_e) / T, 1).numpy(); conf_v = pv_raw.max(1); pe_v = pv_raw.argmax(1)
    taus = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
    best_tau, best_f1 = None, -1
    for tau in taus:
        esc = conf_v < tau
        pred = np.where(esc, pv_c, pe_v)
        f1 = f1_score(yv, pred, average='macro', zero_division=0)
        if f1 > best_f1: best_f1, best_tau = f1, tau
    esc_t = conf_cal < best_tau
    pred_t = np.where(esc_t, pt_c, pred_e)
    # error accounting at tau*
    corrected = int(((pred_e != yt) & (pred_t == yt) & esc_t).sum())
    introduced = int(((pred_e == yt) & (pred_t != yt) & esc_t).sum())
    out['per_flow_policy'] = dict(tau_star=best_tau, val_macro_f1=float(best_f1),
                                  test_macro_f1=float(f1_score(yt, pred_t, average='macro', zero_division=0)),
                                  edge_test_macro_f1=float(f1_score(yt, pred_e, average='macro', zero_division=0)),
                                  cloud_test_macro_f1=float(f1_score(yt, pt_c, average='macro', zero_division=0)),
                                  escalated_fraction=float(esc_t.mean()),
                                  corrected=corrected, introduced=introduced,
                                  net_corrections=corrected - introduced)
    # ---- clustering of low-confidence flows across windows ----
    sizes = [g['x'].shape[0] for g in wins['test']]; bounds = np.cumsum([0] + sizes)
    per_win = np.array([esc_t[a:b].sum() for a, b in zip(bounds[:-1], bounds[1:])])
    order = np.argsort(-per_win); cum = np.cumsum(per_win[order])
    total = max(1, per_win.sum())
    frac_windows_90 = float((cum < 0.9 * total).sum() + 1) / len(per_win)
    out['low_conf_clustering'] = dict(n_windows=len(per_win),
                                      frac_windows_holding_90pct=frac_windows_90,
                                      frac_windows_any=float((per_win > 0).mean()))
    with open(os.path.join(RES, 'calibration.jsonl'), 'a') as fh:
        fh.write(json.dumps(out) + '\n')
    print(dataset, seed, 'T=%.2f ECE %.3f->%.3f tau*=%.2f cascade %.4f (edge %.4f cloud %.4f) corr %d intro %d' % (
        T, pre['ece'], post['ece'], best_tau, out['per_flow_policy']['test_macro_f1'],
        out['per_flow_policy']['edge_test_macro_f1'], out['per_flow_policy']['cloud_test_macro_f1'],
        corrected, introduced), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
