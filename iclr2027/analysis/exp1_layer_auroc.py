"""
Exp 0 + 1.
  0) Build the joint within-class Gram over all layers; verify that the exact
     subset Ledoit-Wolf reproduces the cached MM++ fits (single-layer `norm`,
     and the published pair block_04+norm).
  1) Single-layer Maha++ AUROC / FPR95 for every layer x OOD set  (oracle map:
     where is semantic-OOD information extractable at all?).
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, SEMANTIC, REFERENCE, SHORT, log, load_layers, load_labels,
                    get_joint_stats, maha_all, concat, auroc_d2, fpr95_d2, save_json)

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--work', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis')
a = ap.parse_args()

lay = Layout(a.id_set, a.model)
names = lay.layer_names()
L = len(names)
os.makedirs(a.work, exist_ok=True)
js = get_joint_stats(lay, os.path.join(a.work, f'joint_{a.id_set}_{a.model}.npz'), names)

# ── Exp 0: verification against cached MM++ artefacts ───────────────────────
meth = lay.d('cache_methods')
chk = {}
p_norm = os.path.join(meth, 'mm_pp_norm_prec.npy')
if os.path.exists(p_norm):
    cov, shr = js.lw_cov([L - 1])
    mine = sla.pinvh(cov)
    ref = np.load(p_norm)
    chk['norm_prec_rel_err'] = float(np.linalg.norm(mine - ref) / np.linalg.norm(ref))
    ref_m = np.load(os.path.join(meth, 'mm_pp_norm_mean.npy'))
    chk['norm_mean_max_abs_err'] = float(np.abs(js.means[L - 1] - ref_m).max())
p_pair = os.path.join(meth, 'mm_pp_topk2_delta_paper_cat_uw_prec.npy')
if os.path.exists(p_pair):
    l4 = names.index('block_04')
    cov, shr = js.lw_cov([l4, L - 1])
    mine = sla.pinvh(cov)
    ref = np.load(p_pair)
    chk['pair_04_norm_prec_rel_err'] = float(np.linalg.norm(mine - ref) / np.linalg.norm(ref))
log(f'verification: {chk}')

# ── load evaluation features ──────────────────────────────────────────────────
log('loading ID test + OOD features')
val = load_layers(lay.d('cache_val_inter'), names)
datasets = [d for d in SEMANTIC + REFERENCE if os.path.isdir(lay.ood_dir(d))]
ood = {d: load_layers(lay.ood_dir(d), names) for d in datasets}

# ── Exp 1: single-layer heatmap ───────────────────────────────────────────────
res = {'model': a.model, 'id_set': a.id_set, 'layers': names, 'datasets': datasets,
       'verification': chk, 'auroc': {}, 'fpr95': {}, 'shrinkage': {}}
id_score_check = None
for l in range(L):
    cov, shr = js.lw_cov([l])
    P = sla.pinvh(cov)
    d_id, _ = maha_all(val[l], js.means[l], P)
    res['shrinkage'][names[l]] = shr
    res['auroc'][names[l]] = {}
    res['fpr95'][names[l]] = {}
    for d in datasets:
        d_o, _ = maha_all(ood[d][l], js.means[l], P)
        res['auroc'][names[l]][d] = auroc_d2(d_id, d_o)
        res['fpr95'][names[l]][d] = fpr95_d2(d_id, d_o)
    if l == L - 1:
        ref = os.path.join(meth, 'mm_pp_norm_id_scores.npy')
        if os.path.exists(ref):
            r = np.load(ref).ravel()
            id_score_check = float(np.corrcoef(-d_id, r)[0, 1]) if len(r) == len(d_id) else None
    log(f'{names[l]:9s} shr={shr:.4f}  ' + '  '.join(
        f'{SHORT[d]}={100*res["auroc"][names[l]][d]:.2f}' for d in datasets))
res['verification']['norm_id_scores_corr'] = id_score_check

# published pair, for reference
l4 = names.index('block_04')
cov, _ = js.lw_cov([l4, L - 1]); P = sla.pinvh(cov)
m = js.fused_means([l4, L - 1])
d_id, _ = maha_all(concat(val, [l4, L - 1]), m, P)
res['mmpp_block04_norm'] = {}
for d in datasets:
    d_o, _ = maha_all(concat(ood[d], [l4, L - 1]), m, P)
    res['mmpp_block04_norm'][d] = [auroc_d2(d_id, d_o), fpr95_d2(d_id, d_o)]
log('MM++ (block_04+norm): ' + '  '.join(f'{SHORT[d]}={100*v[0]:.2f}/{100*v[1]:.1f}'
                                        for d, v in res['mmpp_block04_norm'].items()))
save_json(res, os.path.join(a.out, f'exp1_layer_auroc_{a.id_set}_{a.model}.json'))
