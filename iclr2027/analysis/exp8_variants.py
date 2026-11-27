"""
Exp 8 — fusion variants for every candidate layer (one backbone, joint stats cached).

  F    : full joint Ledoit-Wolf covariance (LSF-C)
  BD   : block-diagonal, per-layer Ledoit-Wolf (LSF-B)
  CS-k : conditional-subspace fusion  A + B_k,  B_k = sum_{i<=k} (u_i^T r)^2 / lam_i
         over the top-k eigenpairs of the conditional covariance Sigma_{l|a};
         implemented as a single PSD quadratic form so min_c is exact.
         k = 'er'  -> effective rank exp(H) of the conditional spectrum (ID-only)
         k = frac  -> fixed fraction of D_l (analysis only)
Reports AUROC / FPR95 (ID = full ID test set) on every cached OOD set.
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, SEMANTIC, SHORT, log, load_layers, get_joint_stats,
                    maha_all, concat, auroc_d2, fpr95_d2, save_json)

COVARIATE = ['texture', 'imagenet_c', 'imagenet_r', 'imagenet_v2', 'imagenet_es']
ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--work', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis')
ap.add_argument('--fracs', type=float, nargs='*', default=[1 / 16, 1 / 8, 1 / 4, 1 / 2])
a = ap.parse_args()

lay = Layout(a.id_set, a.model)
names = lay.layer_names(); L = len(names); ANC = L - 1
js = get_joint_stats(lay, os.path.join(a.work, f'joint_{a.id_set}_{a.model}.npz'), names)
log('loading features')
val = load_layers(lay.d('cache_val_inter'), names)
dsets = [d for d in SEMANTIC + COVARIATE if os.path.isdir(lay.ood_dir(d))]
ood = {d: load_layers(lay.ood_dir(d), names) for d in dsets}


def eff_rank(ev):
    p = ev / ev.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def cs_precision(cov, Dl, k):
    """Precision of A + B_k for block order [b (layer l), a (anchor)]."""
    Sbb, Sba, Saa = cov[:Dl, :Dl], cov[:Dl, Dl:], cov[Dl:, Dl:]
    Saa_inv = sla.pinvh(Saa)
    K = Sba @ Saa_inv                                   # r = (b - mu_b) - K (a - mu_a)
    lam, U = np.linalg.eigh(Sbb - K @ Sba.T)
    lam, U = lam[::-1], U[:, ::-1]
    Pc = (U[:, :k] / lam[:k]) @ U[:, :k].T              # projected conditional precision
    P = np.zeros_like(cov)
    P[:Dl, :Dl] = Pc
    P[:Dl, Dl:] = -Pc @ K
    P[Dl:, :Dl] = -K.T @ Pc
    P[Dl:, Dl:] = Saa_inv + K.T @ Pc @ K
    return P, lam


def evaluate(P, m, S):
    di, _ = maha_all(concat(val, S), m, P)
    out = {}
    for d in dsets:
        do, _ = maha_all(concat(ood[d], S), m, P)
        out[d] = [auroc_d2(di, do), fpr95_d2(di, do)]
    return out


cov_a, _ = js.lw_cov([ANC]); P_a = sla.pinvh(cov_a)
res = {'model': a.model, 'id_set': a.id_set, 'layers': names, 'datasets': dsets,
       'anchor': evaluate(P_a, js.means[ANC], [ANC]), 'pairs': {}}
for l in range(L - 1):
    S = [l, ANC]; Dl = js.dims[l]; m = js.fused_means(S)
    cov, _ = js.lw_cov(S)
    ent = {'F': evaluate(sla.pinvh(cov), m, S)}
    cl, _ = js.lw_cov([l])
    Pbd = np.zeros_like(cov); Pbd[:Dl, :Dl] = sla.pinvh(cl); Pbd[Dl:, Dl:] = P_a
    ent['BD'] = evaluate(Pbd, m, S)
    _, lam = cs_precision(cov, Dl, 1)
    k_er = int(round(eff_rank(lam)))
    ent['k_er'] = k_er
    P, _ = cs_precision(cov, Dl, k_er); ent['CS_er'] = evaluate(P, m, S)
    for f in a.fracs:
        k = max(1, int(round(f * Dl)))
        P, _ = cs_precision(cov, Dl, k); ent[f'CS_{k}'] = evaluate(P, m, S)
    res['pairs'][names[l]] = ent
    sem = [d for d in SEMANTIC if d in dsets]
    g = lambda v: 100 * np.mean([ent[v][d][0] - res['anchor'][d][0] for d in sem])
    log(f'{names[l]} k_er={k_er:3d} | sem AUROC gain  F={g("F"):+.2f} BD={g("BD"):+.2f} '
        f'CS_er={g("CS_er"):+.2f} ' + ' '.join(f'{v}={g(v):+.2f}' for v in ent if v.startswith('CS_') and v != 'CS_er'))
save_json(res, os.path.join(a.out, f'exp8_variants_{a.id_set}_{a.model}.json'))
