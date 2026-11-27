"""
Exp 4 — Failure complementarity.

At the operating point TPR(ID)=95%:
  * missed_by_anchor : OOD samples the anchor (Maha++ on norm) lets through
  * rescued          : fraction of those that the pair [l, norm] rejects
  * broken           : fraction of anchor-rejected OOD that the pair now lets through
FPR95(pair) = FPR95(anchor) * (1 - rescued) + (1 - FPR95(anchor)) * broken
Also the AUROC of the conditional term B restricted to anchor-missed OOD vs all ID,
i.e. does layer l carry signal exactly where the anchor fails?
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, SEMANTIC, REFERENCE, SHORT, log, load_layers, get_joint_stats,
                    maha_all, quad_at, concat, auroc_d2, save_json)

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--work', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis')
a = ap.parse_args()

lay = Layout(a.id_set, a.model)
names = lay.layer_names()
L = len(names); ANC = L - 1
js = get_joint_stats(lay, os.path.join(a.work, f'joint_{a.id_set}_{a.model}.npz'), names)
log('loading ID test + OOD features')
val = load_layers(lay.d('cache_val_inter'), names)
datasets = [d for d in SEMANTIC + REFERENCE if os.path.isdir(lay.ood_dir(d))]
ood = {d: load_layers(lay.ood_dir(d), names) for d in datasets}

cov_a, _ = js.lw_cov([ANC]); P_a = sla.pinvh(cov_a)
anc_id, _ = maha_all(val[ANC], js.means[ANC], P_a)
t_anc = np.quantile(anc_id, 0.95)
anc_od = {d: maha_all(ood[d][ANC], js.means[ANC], P_a)[0] for d in datasets}

res = {'model': a.model, 'id_set': a.id_set, 'layers': names, 'datasets': datasets, 'pairs': {}}
for l in range(L - 1):
    S = [l, ANC]
    cov, _ = js.lw_cov(S); P = sla.pinvh(cov); Dl = js.dims[l]
    P_aa = sla.pinvh(cov[Dl:, Dl:]); m = js.fused_means(S)
    dj_i, cs_i = maha_all(concat(val, S), m, P)
    B_i = dj_i - quad_at(val[ANC], js.means[ANC], P_aa, cs_i)
    t_pair = np.quantile(dj_i, 0.95)
    ent = {}
    for d in datasets:
        dj_o, cs_o = maha_all(concat(ood[d], S), m, P)
        B_o = dj_o - quad_at(ood[d][ANC], js.means[ANC], P_aa, cs_o)
        miss = anc_od[d] <= t_anc
        caught_pair = dj_o > t_pair
        ent[d] = dict(
            anchor_fpr95=float(miss.mean()),
            pair_fpr95=float((~caught_pair).mean()),
            rescued=float(caught_pair[miss].mean()) if miss.any() else None,
            broken=float((~caught_pair)[~miss].mean()) if (~miss).any() else None,
            B_auroc_on_anchor_missed=auroc_d2(B_i, B_o[miss]) if miss.sum() > 10 else None,
            B_auroc_on_anchor_caught=auroc_d2(B_i, B_o[~miss]) if (~miss).sum() > 10 else None,
            corr_anchor_B_ood=float(np.corrcoef(anc_od[d], B_o)[0, 1]))
    res['pairs'][names[l]] = ent
    log(f'{names[l]}: ' + ' '.join(
        f'{SHORT[d]} resc={100*e["rescued"]:.1f}/brk={100*e["broken"]:.1f}' for d, e in ent.items()
        if d in ('NINCO_OOD_classes', 'ssb_hard', 'imagenet_o', 'openimages_o')))
save_json(res, os.path.join(a.out, f'exp4_complementarity_{a.id_set}_{a.model}.json'))
