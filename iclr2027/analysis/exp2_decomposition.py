"""
Exp 2 — Gaussian chain-rule decomposition of the fused MM++ score.

For each candidate layer l and the anchor a (= final `norm`), with the joint
Ledoit-Wolf covariance of the pair [l, a]:

    d2_joint(x; c) = A_c(x) + B_c(x)
    A_c = (a - mu_a,c)^T  Sigma_aa^{-1}  (a - mu_a,c)            anchor term
    B_c = r_c^T Sigma_{l|a}^{-1} r_c,  r_c = (b - mu_b,c) - K (a - mu_a,c)   conditional term

evaluated at c* = argmin_c d2_joint (so A + B is exactly the MM++ pair score).

Reports per (l, dataset): AUROC/FPR95 of anchor-alone Maha++, of A, of B, of the
pair; ID/OOD moments of (A, B); the Gaussian-approximation prediction of the
pair AUROC from those moments; the deflection rule
    adding l helps  <=>  delta_B / delta_A > sqrt(1 + V_B / V_A) - 1;
and an oracle sweep over the weight w in  A + w B  (c* fixed).
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, SEMANTIC, REFERENCE, SHORT, log, load_layers, get_joint_stats,
                    maha_all, quad_at, concat, auroc_d2, fpr95_d2, gauss_auroc, save_json)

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

# anchor alone (its own LW fit) = Maha++
cov_a, _ = js.lw_cov([ANC]); P_a = sla.pinvh(cov_a)
anc_id, _ = maha_all(val[ANC], js.means[ANC], P_a)
anc_ood = {d: maha_all(ood[d][ANC], js.means[ANC], P_a)[0] for d in datasets}
anchor = {d: [auroc_d2(anc_id, anc_ood[d]), fpr95_d2(anc_id, anc_ood[d])] for d in datasets}
log('anchor Maha++: ' + '  '.join(f'{SHORT[d]}={100*v[0]:.2f}' for d, v in anchor.items()))

W_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def moments(A, B):
    return dict(mA=float(A.mean()), mB=float(B.mean()), vA=float(A.var()), vB=float(B.var()),
                cAB=float(np.cov(A, B)[0, 1]))


res = {'model': a.model, 'id_set': a.id_set, 'layers': names, 'datasets': datasets,
       'anchor_maha_pp': anchor, 'pairs': {}}
for l in range(L - 1):
    S = [l, ANC]
    cov, shr = js.lw_cov(S)
    P = sla.pinvh(cov)
    Dl = js.dims[l]
    P_aa = sla.pinvh(cov[Dl:, Dl:])          # anchor block of the SAME shrunk joint matrix
    m = js.fused_means(S)

    def decompose(feats):
        dj, cs = maha_all(concat(feats, S), m, P)
        A = quad_at(feats[ANC], js.means[ANC], P_aa, cs)
        return dj, A, dj - A

    dj_i, A_i, B_i = decompose(val)
    mi = moments(A_i, B_i)
    entry = {'shrinkage': shr, 'id_moments': mi, 'per_dataset': {}}
    line = []
    for d in datasets:
        dj_o, A_o, B_o = decompose(ood[d])
        mo = moments(A_o, B_o)
        dA, dB = mo['mA'] - mi['mA'], mo['mB'] - mi['mB']
        thr = np.sqrt(1 + mi['vB'] / mi['vA']) - 1
        pred_A = gauss_auroc(mi['mA'], mi['vA'], mo['mA'], mo['vA'])
        pred_AB = gauss_auroc(mi['mA'] + mi['mB'], mi['vA'] + mi['vB'] + 2 * mi['cAB'],
                              mo['mA'] + mo['mB'], mo['vA'] + mo['vB'] + 2 * mo['cAB'])
        sweep = {str(w): auroc_d2(A_i + w * B_i, A_o + w * B_o) for w in W_GRID}
        w_mf = (dB / mi['vB']) / (dA / mi['vA']) if dA > 0 else float('nan')
        entry['per_dataset'][d] = dict(
            pair=[auroc_d2(dj_i, dj_o), fpr95_d2(dj_i, dj_o)],
            A=[auroc_d2(A_i, A_o), fpr95_d2(A_i, A_o)],
            B=[auroc_d2(B_i, B_o), fpr95_d2(B_i, B_o)],
            ood_moments=mo, delta_A=dA, delta_B=dB, ratio=dB / dA if dA else float('nan'),
            threshold=thr, rule_says_add=bool(dB / dA > thr) if dA > 0 else None,
            gauss_pred_A=pred_A, gauss_pred_pair=pred_AB,
            w_sweep=sweep, w_matched_filter=w_mf,
            w_mf_auroc=auroc_d2(A_i + w_mf * B_i, A_o + w_mf * B_o) if np.isfinite(w_mf) else None)
        line.append(f'{SHORT[d]}={100*entry["per_dataset"][d]["pair"][0]:.2f}'
                    f'(B={100*entry["per_dataset"][d]["B"][0]:.1f},r={dB/dA:.2f})')
    res['pairs'][names[l]] = entry
    log(f'{names[l]}+norm shr={shr:.4f} ID mA={mi["mA"]:.0f} mB={mi["mB"]:.0f} '
        f'vA={mi["vA"]:.0f} vB={mi["vB"]:.0f} | ' + ' '.join(line))

save_json(res, os.path.join(a.out, f'exp2_decomposition_{a.id_set}_{a.model}.json'))
