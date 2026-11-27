"""
Exp 3 — Where in the spectrum does the semantic-OOD signal live?

Mahalanobis is a sum over eigen-directions of the (shrunk) covariance:
    d2 = sum_i z_i^2 / lambda_i,   z = U^T (x - mu_c*)
We split the eigen-index (sorted by decreasing lambda) into buckets and report,
per bucket, the mean ID and OOD contribution, the OOD excess (delta), the ID
variance, and the bucket's own AUROC.

Done for
  * the anchor alone (Maha++ on `norm`)            -> which directions detect OOD at the anchor
  * the conditional term B of each pair [l, norm]  -> which directions of layer l, AFTER
                                                     removing what the anchor predicts, detect OOD
Also: the same split w.r.t. the between-class subspace (top-k eigenvectors of the
class-mean scatter, k = rank-limited) vs its orthogonal complement.
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, SEMANTIC, REFERENCE, SHORT, log, load_layers, get_joint_stats,
                    maha_all, concat, auroc_d2, save_json)

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--work', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis')
ap.add_argument('--n_buckets', type=int, default=8)
a = ap.parse_args()

lay = Layout(a.id_set, a.model)
names = lay.layer_names()
L = len(names); ANC = L - 1
js = get_joint_stats(lay, os.path.join(a.work, f'joint_{a.id_set}_{a.model}.npz'), names)
log('loading ID test + OOD features')
val = load_layers(lay.d('cache_val_inter'), names)
datasets = [d for d in SEMANTIC + REFERENCE if os.path.isdir(lay.ood_dir(d))]
ood = {d: load_layers(lay.ood_dir(d), names) for d in datasets}


def bucket_contrib(R, lam, U, nb):
    """R: residuals [N, D]; returns per-bucket summed contributions [N, nb]."""
    Z2 = (R @ U) ** 2 / lam[None, :]
    edges = np.linspace(0, len(lam), nb + 1).astype(int)
    return np.stack([Z2[:, edges[k]:edges[k + 1]].sum(1) for k in range(nb)], 1), edges


def summarize(C_id, C_od):
    out = []
    for k in range(C_id.shape[1]):
        out.append(dict(id_mean=float(C_id[:, k].mean()), id_var=float(C_id[:, k].var()),
                        ood_mean=float(C_od[:, k].mean()),
                        delta=float(C_od[:, k].mean() - C_id[:, k].mean()),
                        auroc=auroc_d2(C_id[:, k], C_od[:, k])))
    return out


res = {'model': a.model, 'id_set': a.id_set, 'layers': names, 'datasets': datasets,
       'n_buckets': a.n_buckets}

# ── anchor alone ──────────────────────────────────────────────────────────────
cov_a, _ = js.lw_cov([ANC])
lam, U = np.linalg.eigh(cov_a); lam, U = lam[::-1], U[:, ::-1]
P_a = (U / lam) @ U.T
_, c_id = maha_all(val[ANC], js.means[ANC], P_a)
C_id, edges = bucket_contrib(val[ANC] - js.means[ANC][c_id], lam, U, a.n_buckets)
res['anchor'] = {'eig_edges': edges, 'eigvals_bucket_mean': [float(lam[edges[k]:edges[k+1]].mean())
                                                           for k in range(a.n_buckets)], 'per_dataset': {}}
for d in datasets:
    _, c_o = maha_all(ood[d][ANC], js.means[ANC], P_a)
    C_o, _ = bucket_contrib(ood[d][ANC] - js.means[ANC][c_o], lam, U, a.n_buckets)
    res['anchor']['per_dataset'][d] = summarize(C_id, C_o)
    log(f'anchor {SHORT[d]:7s} bucket AUROC: ' +
        ' '.join(f'{100*b["auroc"]:.1f}' for b in res['anchor']['per_dataset'][d]) +
        ' | delta: ' + ' '.join(f'{b["delta"]:.0f}' for b in res['anchor']['per_dataset'][d]))

# between-class subspace of the anchor (class-mean scatter, whitened by within-class)
mu = js.means[ANC]; mu_c = mu - mu.mean(0)
Sb = mu_c.T @ mu_c / len(mu)
gev, gvec = sla.eigh(Sb, cov_a)              # generalized: Sb v = g Sigma_w v
gev, gvec = gev[::-1], gvec[:, ::-1]
res['anchor_fisher_spectrum_top20'] = gev[:20].tolist()
res['anchor_fisher_trace'] = float(gev.sum())

# ── conditional term of each pair ─────────────────────────────────────────────
res['conditional'] = {}
for l in range(L - 1):
    S = [l, ANC]
    cov, _ = js.lw_cov(S)
    Dl = js.dims[l]
    Sbb, Sba, Saa = cov[:Dl, :Dl], cov[:Dl, Dl:], cov[Dl:, Dl:]
    K = Sba @ np.linalg.inv(Saa)
    Scond = Sbb - K @ Sba.T
    lam_c, U_c = np.linalg.eigh(Scond); lam_c, U_c = lam_c[::-1], U_c[:, ::-1]
    P = sla.pinvh(cov)
    m = js.fused_means(S)

    def resid(feats):
        _, cs = maha_all(concat(feats, S), m, P)
        rb = feats[l] - js.means[l][cs]
        ra = feats[ANC] - js.means[ANC][cs]
        return rb - ra @ K.T

    Cc_id, edges_c = bucket_contrib(resid(val), lam_c, U_c, a.n_buckets)
    ent = {'eig_edges': edges_c,
           'eigvals_bucket_mean': [float(lam_c[edges_c[k]:edges_c[k+1]].mean()) for k in range(a.n_buckets)],
           'logdet_ratio_per_dim': float((np.linalg.slogdet(Scond)[1] - np.linalg.slogdet(Sbb)[1]) / Dl),
           'per_dataset': {}}
    for d in datasets:
        Cc_o, _ = bucket_contrib(resid(ood[d]), lam_c, U_c, a.n_buckets)
        ent['per_dataset'][d] = summarize(Cc_id, Cc_o)
    res['conditional'][names[l]] = ent
    nm = 'NINCO_OOD_classes'
    log(f'B[{names[l]}] nu={np.exp(ent["logdet_ratio_per_dim"]):.3f} NINCO bucket AUROC: ' +
        ' '.join(f'{100*b["auroc"]:.1f}' for b in ent['per_dataset'][nm]) +
        ' | delta: ' + ' '.join(f'{b["delta"]:.1f}' for b in ent['per_dataset'][nm]))

save_json(res, os.path.join(a.out, f'exp3_spectral_{a.id_set}_{a.model}.json'))
