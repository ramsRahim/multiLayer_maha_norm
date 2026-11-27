"""
Exp 10 — how to combine the anchor term A and the added term B (offline, from the
per-sample scores saved by exp9_pipeline.py).

Rules (all calibration uses the held-out 20% of ID TRAINING data only):
  sum    : S = A + B                       (the Mahalanobis distance itself; LSF-C / LSF-B)
  fisher : -log p_A - log p_B, p = right-tail p-value w.r.t. held-out ID (Fisher's method)
  logsum : log A + log B
  zlog   : standardized log A + standardized log B (held-out ID mean / sd)
For each variant (F, BD), each candidate layer, each OOD set: AUROC and FPR95 vs the
ID test set. Also the anchor alone.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import auroc_d2, fpr95_d2, save_json, log

ap = argparse.ArgumentParser()
ap.add_argument('--npz', required=True)
ap.add_argument('--json', required=True, help='exp9 json for the same run (layer names, datasets)')
ap.add_argument('--out', required=True)
ap.add_argument('--variants', nargs='+', default=['F', 'BD'])
a = ap.parse_args()

Z = np.load(a.npz)
R = json.load(open(a.json))
names, dsets = R['layers'], R['datasets']
L = len(names)


def pval(ref, x):
    """Right-tail empirical p-value of x w.r.t. reference sample ref (add-one smoothing)."""
    ref = np.sort(ref)
    return (len(ref) - np.searchsorted(ref, x, side='left') + 1.0) / (len(ref) + 1.0)


def metrics(si, so):
    return [auroc_d2(si, so), fpr95_d2(si, so)]


out = {'model': R['model'], 'id_set': R['id_set'], 'layers': names, 'datasets': dsets,
       'anchor': {d: metrics(Z['anchor|val'], Z[f'anchor|{d}']) for d in dsets}, 'pairs': {}}
for l in range(L - 1):
    ent = {}
    for v in a.variants:
        k = f'{v}|{l}'
        if f'{k}|val|S' not in Z:
            continue
        Sv, Av = Z[f'{k}|val|S'].astype(np.float64), Z[f'{k}|val|A'].astype(np.float64)
        Sh, Ah = Z[f'{k}|ho|S'].astype(np.float64), Z[f'{k}|ho|A'].astype(np.float64)
        Bv, Bh = (Sv - Av).clip(min=1e-9), (Sh - Ah).clip(min=1e-9)
        Av, Ah = Av.clip(min=1e-9), Ah.clip(min=1e-9)
        lA, lB = np.log(Ah), np.log(Bh)

        def rules(S, A):
            B = (S - A).clip(min=1e-9); A = A.clip(min=1e-9)
            return {'sum': S,
                    'fisher': -np.log(pval(Ah, A)) - np.log(pval(Bh, B)),
                    'logsum': np.log(A) + np.log(B),
                    'zlog': (np.log(A) - lA.mean()) / lA.std() + (np.log(B) - lB.mean()) / lB.std()}

        rv = rules(Sv, Av)
        res = {r: {} for r in rv}
        for d in dsets:
            ro = rules(Z[f'{k}|{d}|S'].astype(np.float64), Z[f'{k}|{d}|A'].astype(np.float64))
            for r in rv:
                res[r][d] = metrics(rv[r], ro[r])
        ent[v] = res
    out['pairs'][names[l]] = ent
    sem = [d for d in dsets if d not in ('imagenet_c', 'imagenet_r', 'imagenet_v2', 'imagenet_es')]
    log(f'{names[l]:16s} ' + ' | '.join(
        f'{v}: ' + ' '.join(f'{r}={100*np.mean([ent[v][r][d][0]-out["anchor"][d][0] for d in sem]):+.2f}'
                             for r in ent[v]) for v in ent))
save_json(out, a.out)
