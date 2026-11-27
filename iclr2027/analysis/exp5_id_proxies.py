"""
Exp 5 — ID-only semantic-OOD criteria for choosing the layer to fuse with the anchor.

Uses ONLY the ID training set (no ID test images, no OOD images).

  (a) class-split pseudo-OOD: hold out a random `frac_unseen` of the classes as
      pseudo-OOD, hold out `frac_test` of every seen class as pseudo-ID; refit class
      means + joint LW on the remainder; report per-layer AUROC of anchor-alone,
      pair [l, norm], and the conditional term B. Repeated over seeds.
  (b) closed-form class-mean margin: for each class k, the Mahalanobis distance of
      mu_k to its nearest other class under the pair metric, split into anchor and
      conditional parts; signal-to-noise using the analytic ID variance
      2 tr((P Sigma_emp)^2).
  (c) baselines: the published entropy-density drop Delta_l, and LSF novelty nu(l|norm).

Outputs the criteria per layer; the comparison against the oracle gains of Exp 2
is done in compare_criteria.py.
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, log, load_layers, load_labels, get_joint_stats, JointStats,
                    maha_all, quad_at, concat, auroc_d2, fpr95_d2, save_json)

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--work', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
ap.add_argument('--frac_unseen', type=float, default=0.2)
ap.add_argument('--frac_test', type=float, default=0.2)
ap.add_argument('--max_ood', type=int, default=20000)
ap.add_argument('--n_classes', type=int, default=1000)
a = ap.parse_args()

lay = Layout(a.id_set, a.model)
names = lay.layer_names()
L = len(names); ANC = L - 1
js = get_joint_stats(lay, os.path.join(a.work, f'joint_{a.id_set}_{a.model}.npz'), names)
res = {'model': a.model, 'id_set': a.id_set, 'layers': names, 'args': vars(a)}

# ── (c) baselines from the full-train statistics ──────────────────────────────
H, rho = [], []
for l in range(L):
    cov, _ = js.lw_cov([l])
    ev = np.linalg.eigvalsh(cov).clip(min=1e-8)
    p = ev / ev.sum()
    H.append(float(-(p * np.log(p)).sum())); rho.append(H[-1] / len(ev))
delta = [float('nan')] + [rho[l - 1] - rho[l] for l in range(1, L)]
nu = []
for l in range(L - 1):
    cov, _ = js.lw_cov([l, ANC]); Dl = js.dims[l]
    Sbb, Sba, Saa = cov[:Dl, :Dl], cov[:Dl, Dl:], cov[Dl:, Dl:]
    Sc = Sbb - Sba @ np.linalg.solve(Saa, Sba.T)
    nu.append(float(np.exp((np.linalg.slogdet(Sc)[1] - np.linalg.slogdet(Sbb)[1]) / Dl)))
res['baselines'] = {'entropy': H, 'entropy_density': rho, 'entropy_drop': delta, 'lsf_nu': nu}
log('entropy drop: ' + ' '.join(f'{d:.4f}' for d in delta))

# ── (b) closed-form class-mean margin ─────────────────────────────────────────
def analytic_id_moments(P, layers):
    ix = js.cols(layers)
    Se = js.G[np.ix_(ix, ix)] / js.n
    PS = P @ Se
    return float(np.trace(PS)), float(2 * np.sum(PS * PS.T))


def nn_margin(Mu, P):
    """For each class: min over other classes of (mu_k - mu_c)^T P (mu_k - mu_c), and argmin."""
    MP = Mu @ P
    q = np.einsum('cd,cd->c', Mu, MP)
    D2 = q[:, None] + q[None, :] - 2 * MP @ Mu.T
    np.fill_diagonal(D2, np.inf)
    j = D2.argmin(1)
    return D2[np.arange(len(Mu)), j], j


cov_a, _ = js.lw_cov([ANC]); P_a = sla.pinvh(cov_a)
mA, vA = analytic_id_moments(P_a, [ANC])
marg_a, _ = nn_margin(js.means[ANC], P_a)
cf = {'anchor': dict(id_mean=mA, id_var=vA, margin_median=float(np.median(marg_a)),
                     snr=float(np.median(marg_a) / np.sqrt(vA))), 'pairs': {}}
log(f'closed-form anchor: E[d2]={mA:.1f} V={vA:.1f} median margin={np.median(marg_a):.1f} '
    f'snr={cf["anchor"]["snr"]:.3f}')
for l in range(L - 1):
    S = [l, ANC]
    cov, _ = js.lw_cov(S); P = sla.pinvh(cov); Dl = js.dims[l]
    P_aa = sla.pinvh(cov[Dl:, Dl:])
    Mu = js.fused_means(S)
    mj, vj = analytic_id_moments(P, S)
    marg, j = nn_margin(Mu, P)
    dA = js.means[ANC] - js.means[ANC][j]
    margA = np.einsum('cd,cd->c', dA @ P_aa, dA)
    margB = marg - margA
    # analytic ID moments of the conditional term alone: mean/var of (joint - anchor-block)
    ix = js.cols(S); Se = js.G[np.ix_(ix, ix)] / js.n
    Pcond = P.copy(); Pcond[Dl:, Dl:] -= P_aa        # B = r^T Pcond r  (quadratic form identity)
    PS = Pcond @ Se
    mB, vB = float(np.trace(PS)), float(2 * np.sum(PS * PS.T))
    cf['pairs'][names[l]] = dict(
        id_mean=mj, id_var=vj, margin_median=float(np.median(marg)),
        margin_A_median=float(np.median(margA)), margin_B_median=float(np.median(margB)),
        id_mean_B=mB, id_var_B=vB,
        snr=float(np.median(marg) / np.sqrt(vj)),
        snr_B=float(np.median(margB) / np.sqrt(vB)),
        snr_gain=float(np.median(marg) / np.sqrt(vj) - cf['anchor']['snr']))
    e = cf['pairs'][names[l]]
    log(f'closed-form {names[l]}: margin={e["margin_median"]:.1f} (A={e["margin_A_median"]:.1f} '
        f'B={e["margin_B_median"]:.1f}) V={vj:.0f} snr={e["snr"]:.3f} gain={e["snr_gain"]:+.3f}')
res['closed_form'] = cf

# ── (a) class-split pseudo-OOD ────────────────────────────────────────────────
log('loading train features for class-split')
feats = load_layers(lay.d('cache_train_inter'), names)
labels = load_labels(lay, 'cache_train')
split_res = {}
for seed in a.seeds:
    rng = np.random.default_rng(seed)
    unseen = rng.choice(a.n_classes, int(round(a.frac_unseen * a.n_classes)), replace=False)
    is_unseen = np.isin(labels, unseen)
    seen_classes = np.setdiff1d(np.arange(a.n_classes), unseen)
    remap = -np.ones(a.n_classes, dtype=np.int64); remap[seen_classes] = np.arange(len(seen_classes))
    test_mask = np.zeros(len(labels), bool)
    for c in seen_classes:
        idx = np.where(labels == c)[0]
        k = max(1, int(round(a.frac_test * len(idx))))
        test_mask[rng.choice(idx, k, replace=False)] = True
    fit_mask = (~is_unseen) & (~test_mask)
    ood_idx = np.where(is_unseen)[0]
    if len(ood_idx) > a.max_ood:
        ood_idx = rng.choice(ood_idx, a.max_ood, replace=False)
    log(f'seed {seed}: fit={fit_mask.sum()} pseudo-ID={test_mask.sum()} pseudo-OOD={len(ood_idx)}')
    jss = JointStats.build([f[fit_mask] for f in feats], remap[labels[fit_mask]],
                           len(seen_classes), names)
    pid = [f[test_mask] for f in feats]
    pod = [f[ood_idx] for f in feats]
    cov_a, _ = jss.lw_cov([ANC]); P_a = sla.pinvh(cov_a)
    ai, _ = maha_all(pid[ANC], jss.means[ANC], P_a)
    ao, _ = maha_all(pod[ANC], jss.means[ANC], P_a)
    out = {'anchor': [auroc_d2(ai, ao), fpr95_d2(ai, ao)], 'pairs': {}}
    for l in range(L - 1):
        S = [l, ANC]
        cov, _ = jss.lw_cov(S); P = sla.pinvh(cov); Dl = jss.dims[l]
        P_aa = sla.pinvh(cov[Dl:, Dl:]); m = jss.fused_means(S)
        di, ci = maha_all(concat(pid, S), m, P)
        do, co = maha_all(concat(pod, S), m, P)
        Bi = di - quad_at(pid[ANC], jss.means[ANC], P_aa, ci)
        Bo = do - quad_at(pod[ANC], jss.means[ANC], P_aa, co)
        out['pairs'][names[l]] = dict(pair=[auroc_d2(di, do), fpr95_d2(di, do)],
                                      B=[auroc_d2(Bi, Bo), fpr95_d2(Bi, Bo)],
                                      dA_ratio=float((Bo.mean() - Bi.mean()) /
                                                     max(1e-9, (do - Bo).mean() - (di - Bi).mean())))
    split_res[str(seed)] = out
    log(f'seed {seed}: anchor={100*out["anchor"][0]:.2f} | ' + ' '.join(
        f'{n[-2:]}:{100*(v["pair"][0]-out["anchor"][0]):+.2f}' for n, v in out['pairs'].items()))
    del jss
res['class_split'] = split_res
save_json(res, os.path.join(a.out, f'exp5_id_proxies_{a.id_set}_{a.model}.json'))
