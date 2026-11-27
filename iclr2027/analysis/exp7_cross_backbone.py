"""
Exp 7 — cross-backbone validation of ID-only layer-selection criteria (K = 2,
anchor = final `norm` layer), semantic OOD only.

Per backbone, memory-lean (two layers of training features in memory at a time):
  * pair statistics [l, anchor]: class means, within-class Gram, exact sklearn-LW;
  * ORACLE: AUROC / FPR95 gain of every pair over anchor-alone Maha++, measured with
    ID = EVALUATION half of the ID test set, on every available semantic OOD set;
  * CRITERIA (ID-only, SELECTION half of the ID test set, no OOD images):
      - sdlog : sd of log fused score on ID         (minimise)   <- proposed
      - icv   : mean / sd of fused score on ID      (maximise)
      - iqrlog: IQR of log fused score on ID        (minimise)
      - entropy_drop : published MM++ criterion     (maximise)
  * adaptive-K check: does sdlog(best pair) < sdlog(anchor) predict a positive gain?
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, SEMANTIC, NEAR, SHORT, log, load_layer, load_labels,
                    maha_all, auroc_d2, fpr95_d2, save_json)

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--models', nargs='+', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis/cross_backbone')
ap.add_argument('--half_seed', type=int, default=12345)
ap.add_argument('--n_classes', type=int, default=1000)
ap.add_argument('--max_ood', type=int, default=50000)
a = ap.parse_args()


def lw_from(G, q, n):
    p = G.shape[0]; emp = G / n
    mu = float(np.trace(emp) / p)
    d_ = float(np.sum(emp ** 2))
    beta_ = (1.0 / (p * n)) * (q / n - d_)
    delta = (d_ - p * mu ** 2) / p
    beta = min(beta_, delta)
    shr = 0.0 if (delta <= 0 or beta <= 0) else float(np.clip(beta / delta, 0, 1))
    cov = (1.0 - shr) * emp
    cov.flat[::p + 1] += shr * mu
    return cov


def class_means(x, y, C):
    m = np.zeros((C, x.shape[1])); np.add.at(m, y, x)
    return m / np.bincount(y, minlength=C).clip(min=1)[:, None]


def disp(S):
    S = np.asarray(S).clip(min=1e-12); lg = np.log(S)
    q25, q75 = np.quantile(S, [0.25, 0.75])
    return dict(sdlog=float(lg.std()), icv=float(S.mean() / S.std()),
                iqrlog=float(np.log(q75) - np.log(q25)))


def run_model(model):
    lay = Layout(a.id_set, model)
    names = lay.layer_names(); L = len(names); ANC = L - 1
    ytr = load_labels(lay, 'cache_train'); yva = load_labels(lay, 'cache_val')
    C = a.n_classes
    rng_h = np.random.default_rng(a.half_seed)
    sel = np.zeros(len(yva), bool)
    for c in range(C):
        idx = np.where(yva == c)[0]
        sel[rng_h.choice(idx, len(idx) // 2, replace=False)] = True
    ev = ~sel
    dsets = [d for d in SEMANTIC if os.path.isdir(lay.ood_dir(d))
             and os.path.exists(os.path.join(lay.ood_dir(d), f'layer_{names[ANC]}_features_0.npy'))]
    ood_idx = {}
    for d in dsets:
        n = np.load(os.path.join(lay.ood_dir(d), f'layer_{names[ANC]}_features_0.npy'), mmap_mode='r').shape[0]
        ood_idx[d] = np.arange(n) if n <= a.max_ood else np.random.default_rng(0).choice(n, a.max_ood, replace=False)

    def ood_layer(d, lname):
        return load_layer(lay.ood_dir(d), lname)[ood_idx[d]]

    # anchor
    xa = load_layer(lay.d('cache_train_inter'), names[ANC])
    assert len(xa) == len(ytr), f'{model}: train features {len(xa)} vs labels {len(ytr)}'
    ma = class_means(xa, ytr, C); ra = xa - ma[ytr]; del xa
    sa = np.einsum('ij,ij->i', ra, ra)
    Gaa = ra.T @ ra; n = len(ytr)
    va_a = load_layer(lay.d('cache_val_inter'), names[ANC])
    od_a = {d: ood_layer(d, names[ANC]) for d in dsets}
    P_a = sla.pinvh(lw_from(Gaa, float(sa @ sa), n))
    S_sel_a, _ = maha_all(va_a[sel], ma, P_a)
    S_ev_a, _ = maha_all(va_a[ev], ma, P_a)
    anchor = {d: [auroc_d2(S_ev_a, maha_all(od_a[d], ma, P_a)[0]),
                  fpr95_d2(S_ev_a, maha_all(od_a[d], ma, P_a)[0])] for d in dsets}
    res = {'model': model, 'id_set': a.id_set, 'layers': names, 'datasets': dsets,
           'anchor': {'oracle': anchor, 'crit': disp(S_sel_a)}, 'pairs': {}, 'entropy_density': {}}
    log(f'{model}: L={L} dsets={[SHORT[d] for d in dsets]} anchor ' +
        ' '.join(f'{SHORT[d]}={100*v[0]:.2f}' for d, v in anchor.items()))

    for l in range(L):
        xl = load_layer(lay.d('cache_train_inter'), names[l])
        ml = class_means(xl, ytr, C); rl = xl - ml[ytr]; del xl
        sl = np.einsum('ij,ij->i', rl, rl)
        Gll = rl.T @ rl
        ev_l = np.linalg.eigvalsh(lw_from(Gll, float(sl @ sl), n)).clip(min=1e-8)
        p = ev_l / ev_l.sum()
        res['entropy_density'][names[l]] = float(-(p * np.log(p)).sum() / len(p))
        if l == ANC:
            break
        Gla = rl.T @ ra; del rl
        G = np.block([[Gll, Gla], [Gla.T, Gaa]])
        q = float(sl @ sl + 2 * sl @ sa + sa @ sa)
        P = sla.pinvh(lw_from(G, q, n))
        m = np.concatenate([ml, ma], 1)
        vl = load_layer(lay.d('cache_val_inter'), names[l])
        Xv = np.concatenate([vl, va_a], 1); del vl
        S_sel, _ = maha_all(Xv[sel], m, P)
        S_ev, _ = maha_all(Xv[ev], m, P)
        orc = {}
        for d in dsets:
            So, _ = maha_all(np.concatenate([ood_layer(d, names[l]), od_a[d]], 1), m, P)
            orc[d] = [auroc_d2(S_ev, So), fpr95_d2(S_ev, So)]
        res['pairs'][names[l]] = {'oracle': orc, 'crit': disp(S_sel)}
        g = np.mean([orc[d][0] - anchor[d][0] for d in dsets]) * 100
        log(f'  {names[l]:18s} gain={g:+.2f} sdlog={res["pairs"][names[l]]["crit"]["sdlog"]:.4f}')
    return res


def evaluate(res):
    names = res['layers']; cand = [n for n in names[:-1] if n in res['pairs']]
    dsets = res['datasets']; near = [d for d in NEAR if d in dsets]
    anc = res['anchor']['oracle']
    gain = np.array([np.mean([res['pairs'][l]['oracle'][d][0] - anc[d][0] for d in dsets]) for l in cand]) * 100
    gnear = (np.array([np.mean([res['pairs'][l]['oracle'][d][0] - anc[d][0] for d in near]) for l in cand]) * 100
             if near else None)
    fgain = np.array([np.mean([anc[d][1] - res['pairs'][l]['oracle'][d][1] for d in dsets]) for l in cand]) * 100
    rho = np.array([res['entropy_density'][n] for n in names])
    drop = {names[i]: rho[i - 1] - rho[i] for i in range(1, len(names))}
    crit = {'sdlog': np.array([-res['pairs'][l]['crit']['sdlog'] for l in cand]),
            'icv': np.array([res['pairs'][l]['crit']['icv'] for l in cand]),
            'iqrlog': np.array([-res['pairs'][l]['crit']['iqrlog'] for l in cand]),
            'entropy_drop': np.array([drop.get(l, -np.inf) for l in cand])}
    from scipy.stats import spearmanr
    out = {'oracle_best': cand[int(np.argmax(gain))], 'oracle_best_gain': float(gain.max()),
           'oracle_gain': dict(zip(cand, gain.round(3).tolist())), 'criteria': {}}
    for k, v in crit.items():
        p = int(np.argmax(v)); ok = np.isfinite(v)
        out['criteria'][k] = dict(pick=cand[p], gain=float(gain[p]), regret=float(gain.max() - gain[p]),
                                  fpr_gain=float(fgain[p]),
                                  near_gain=float(gnear[p]) if gnear is not None else None,
                                  spearman=float(spearmanr(v[ok], gain[ok]).correlation))
    best_sd = res['pairs'][cand[int(np.argmax(crit['sdlog']))]]['crit']['sdlog']
    out['adaptive_fuse'] = bool(best_sd < res['anchor']['crit']['sdlog'])
    return out


os.makedirs(a.out, exist_ok=True)
for model in a.models:
    path = os.path.join(a.out, f'{a.id_set}_{model}.json')
    if os.path.exists(path):
        log(f'skip {model} (exists)'); continue
    try:
        r = run_model(model)
    except Exception as e:                      # keep going across backbones
        log(f'FAILED {model}: {type(e).__name__}: {e}'); continue
    r['eval'] = evaluate(r)
    ev = r['eval']
    log(f'== {model}: oracle best {ev["oracle_best"]} ({ev["oracle_best_gain"]:+.2f}) | ' +
        ' | '.join(f'{k}: {c["pick"]} gain={c["gain"]:+.2f} regret={c["regret"]:.2f} rho={c["spearman"]:.2f}'
                   for k, c in ev['criteria'].items()))
    save_json(r, path)
