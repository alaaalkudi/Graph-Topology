"""Systematically tuned tree baselines (Reviewer 14).

Small grid search for RF and HGB, selected on the VALIDATION split only
(no test leakage), then evaluated on test. 3 seeds per dataset. The outcome is
accepted either way; if the tuned trees widen their lead, that is the result.
"""
import json, os, sys, time
import numpy as np
import gnnlib as G
from experiment import get_data
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score
RES = '/home/claude/work/results'

RF_GRID = [dict(n_estimators=n, max_features=mf, min_samples_leaf=msl)
           for n in (200, 300) for mf in ('sqrt', 0.5) for msl in (2, 5, 10)]
HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=ml, max_iter=400)
            for lr in (0.05, 0.1, 0.2) for ml in (31, 63, 127)]


def run(dataset, seed):
    Z, y, yb, sp, idx, wins, meta = get_data(dataset, seed, use_host=False, use_knn=False)
    n_cls = len(meta['classes'])
    tr, va, te = idx['train'], idx['val'], idx['test']
    out = {'dataset': dataset, 'seed': seed}
    for name, grid, mk in [
        ('rf', RF_GRID, lambda p: RandomForestClassifier(n_jobs=2, random_state=seed,
                                                         class_weight='balanced_subsample', **p)),
        ('histgb', HGB_GRID, lambda p: HistGradientBoostingClassifier(random_state=seed,
                                                                      early_stopping=True,
                                                                      class_weight='balanced', **p))]:
        best, bestp, bestclf = -1, None, None
        for p in grid:
            clf = mk(p).fit(Z[tr], y[tr])
            f = f1_score(y[va], clf.predict(Z[va]), average='macro')
            if f > best:
                best, bestp, bestclf = f, p, clf
        pt = bestclf.predict(Z[te])
        out[name] = dict(params={k: str(v) for k, v in bestp.items()}, val_macro=best,
                         test_macro=float(f1_score(y[te], pt, average='macro')),
                         test_weighted=float(f1_score(y[te], pt, average='weighted')))
        print(dataset, seed, name, bestp, 'val %.4f test %.4f' % (best, out[name]['test_macro']), flush=True)
    with open(os.path.join(RES, 'tuned.jsonl'), 'a') as fh:
        fh.write(json.dumps(out) + '\n')


def run_best(dataset, seeds=(0, 1, 2)):
    Z, y, yb, sp, idx, wins, meta = get_data(dataset, 0, use_host=False, use_knn=False)
    n_cls = len(meta['classes'])
    tr, va, te = idx['train'], idx['val'], idx['test']
    chosen = {}
    for name, grid, mk in [
        ('rf', RF_GRID, lambda p, s_: RandomForestClassifier(n_jobs=2, random_state=s_,
                                                             class_weight='balanced_subsample', **p)),
        ('histgb', HGB_GRID, lambda p, s_: HistGradientBoostingClassifier(random_state=s_,
                                                                          early_stopping=True,
                                                                          class_weight='balanced', **p))]:
        best, bestp = -1, None
        for p in grid:
            clf = mk(p, 0).fit(Z[tr], y[tr])
            f = f1_score(y[va], clf.predict(Z[va]), average='macro')
            if f > best: best, bestp = f, p
            print(dataset, name, p, round(f, 4), flush=True)
        tests = []
        for s_ in seeds:
            clf = mk(bestp, s_).fit(Z[tr], y[tr])
            tests.append(float(f1_score(y[te], clf.predict(Z[te]), average='macro')))
        chosen[name] = dict(params={k: str(v) for k, v in bestp.items()}, val_macro=best,
                            test_macro_mean=float(np.mean(tests)), test_macro_std=float(np.std(tests)),
                            test_per_seed=tests)
        print(dataset, name, 'BEST', bestp, 'test %.4f±%.4f' % (np.mean(tests), np.std(tests)), flush=True)
    with open(os.path.join(RES, 'tuned.jsonl'), 'a') as fh:
        fh.write(json.dumps({'dataset': dataset, 'mode': 'tune0_eval3', **chosen}) + '\n')


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == 'best':
        run_best(sys.argv[1])
    else:
        run(sys.argv[1], int(sys.argv[2]))
