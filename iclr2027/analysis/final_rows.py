"""
Exact LSF rows for the main tables: for given layers, fit on ALL ID training data and score
the full ID test set and every OOD set (no subsampling). Variants: F (LSF-C), BD (LSF-B).
Also the penultimate-only Ledoit-Wolf anchor. AUROC and FPR95 per dataset.
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import Layout, log, load_layer, load_labels, maha_all, auroc_d2, fpr95_d2, save_json
from exp9_pipeline_lib import lw_from, class_means

DS = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o',
      'imagenet_o', 'sun', 'places365', 'imagenet_c', 'imagenet_r', 'imagenet_v2', 'imagenet_es']
ap = argparse.ArgumentParser()
ap.add_argument('--id_set', required=True)
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--layers', nargs='+', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
lay = Layout(a.id_set, a.model); names = lay.layer_names(); anc = names[-1]; C = 1000
ytr = load_labels(lay, 'cache_train')
dsets = [d for d in DS if os.path.exists(os.path.join(lay.ood_dir(d), f'layer_{anc}_features_0.npy'))]


def stats(lname):
    x = load_layer(lay.d('cache_train_inter'), lname); m = class_means(x, ytr, C); r = x - m[ytr]
    s = np.einsum('ij,ij->i', r, r)
    return m, r, s


ma, ra, sa = stats(anc); n = len(ytr)
Gaa = ra.T @ ra
P_a = sla.pinvh(lw_from(Gaa, float(sa @ sa), n))
va = load_layer(lay.d('cache_val_inter'), anc)
od = {d: load_layer(lay.ood_dir(d), anc) for d in dsets}
si, _ = maha_all(va, ma, P_a)
res = {'model': a.model, 'id_set': a.id_set, 'datasets': dsets,
       'anchor': {d: [auroc_d2(si, so), fpr95_d2(si, so)] for d in dsets for so in [maha_all(od[d], ma, P_a)[0]]},
       'rows': {}}
log('anchor done')
for l in a.layers:
    ml, rl, sl = stats(l); Dl = rl.shape[1]
    Gll, Gla = rl.T @ rl, rl.T @ ra; del rl
    cov = lw_from(np.block([[Gll, Gla], [Gla.T, Gaa]]), float(sl @ sl + 2 * sl @ sa + sa @ sa), n)
    PF = sla.pinvh(cov)
    PB = np.zeros_like(cov); PB[:Dl, :Dl] = sla.pinvh(lw_from(Gll, float(sl @ sl), n)); PB[Dl:, Dl:] = P_a
    m = np.concatenate([ml, ma], 1)
    vl = np.concatenate([load_layer(lay.d('cache_val_inter'), l), va], 1)
    ol = {d: np.concatenate([load_layer(lay.ood_dir(d), l), od[d]], 1) for d in dsets}
    for v, P in (('F', PF), ('BD', PB)):
        s_id, _ = maha_all(vl, m, P)
        res['rows'][f'{v}|{l}'] = {d: [auroc_d2(s_id, so), fpr95_d2(s_id, so)]
                                   for d in dsets for so in [maha_all(ol[d], m, P)[0]]}
        log(f'{v} {l}: FPR95 ' + ' '.join(f'{d[:5]}={100*x[1]:.2f}' for d, x in res['rows'][f'{v}|{l}'].items()))
save_json(res, a.out)
