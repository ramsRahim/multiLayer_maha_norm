"""Stability of the dispersion rule to the random 80/20 split (and to the held-out fraction)."""
import argparse
import json
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault('MAHA_GPU', '1')
import common
from common import Layout, load_layer, load_labels, maha_all, log
from exp9_pipeline_lib import lw_from, class_means

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
ap.add_argument('--fracs', type=float, nargs='+', default=[0.2])
ap.add_argument('--max_holdout', type=int, default=50000)
ap.add_argument('--out', required=True)
a = ap.parse_args()
common.USE_GPU = True
lay = Layout(a.id_set, a.model); names = lay.layer_names(); L = len(names); C = 1000
y = load_labels(lay, 'cache_train')
X = {n: load_layer(lay.d('cache_train_inter'), n).astype(np.float32) for n in names}
log('loaded')
res = {}
for frac in a.fracs:
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        ho = np.zeros(len(y), bool)
        for c in range(C):
            idx = np.where(y == c)[0]
            if len(idx) >= 2:
                ho[rng.choice(idx, max(1, int(round(frac * len(idx)))), replace=False)] = True
        hidx = np.where(ho)[0]
        if len(hidx) > a.max_holdout:
            hidx = np.sort(rng.choice(hidx, a.max_holdout, replace=False))
        fit = ~ho
        xa = X[names[-1]][fit].astype(np.float64); ma = class_means(xa, y[fit], C); ra = xa - ma[y[fit]]; del xa
        sa = np.einsum('ij,ij->i', ra, ra); Gaa = ra.T @ ra
        sd = {}
        for l in names[:-1]:
            xl = X[l][fit].astype(np.float64); ml = class_means(xl, y[fit], C); rl = xl - ml[y[fit]]; del xl
            sl = np.einsum('ij,ij->i', rl, rl)
            G = np.block([[rl.T @ rl, rl.T @ ra], [ra.T @ rl, Gaa]]); del rl
            P = sla.pinvh(lw_from(G, float(sl @ sl + 2 * sl @ sa + sa @ sa), int(fit.sum())))
            Xh = np.concatenate([X[l][hidx], X[names[-1]][hidx]], 1).astype(np.float64)
            S, _ = maha_all(Xh, np.concatenate([ml, ma], 1), P)
            sd[l] = float(np.log(S.clip(min=1e-12)).std())
        pick = min(sd, key=sd.get)
        res[f'frac{frac}_seed{seed}'] = {'pick': pick, 'sdlog': sd}
        log(f'frac={frac} seed={seed}: pick={pick}  ' + ' '.join(f'{k[-2:]}:{v:.4f}' for k, v in sd.items()))
json.dump(res, open(a.out, 'w'), indent=1)
