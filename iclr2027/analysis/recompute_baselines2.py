"""
NNGuide, SCALE and KPCA recomputed on cached penultimate features (+ logits), for a grid of
their published hyperparameters. A setting is accepted only if it reproduces the published
numbers on the datasets other than NINCO (see compare against --paper JSON).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.special import logsumexp

sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE_ROOT, auroc_d2, fpr95_d2, save_json, log

DS = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o',
      'imagenet_c', 'imagenet_r', 'imagenet_v2', 'imagenet_es']
ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnet1k')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--head', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
R = os.path.join(CACHE_ROOT, f'cache_{a.id_set}')


def shards(d, p):
    fs = [f for f in os.listdir(d) if f.startswith(p) and f.endswith('.npy') and f[len(p):-4].isdigit()]
    return np.concatenate([np.load(os.path.join(d, f)) for f in sorted(fs, key=lambda s: int(s[len(p):-4]))])


tr = os.path.join(R, 'cache_train', a.model); va = os.path.join(R, 'cache_val', a.model)
Ftr = shards(tr, 'features_').astype(np.float32); Ltr = shards(tr, 'logits_').astype(np.float32)
Fva = shards(va, 'features_').astype(np.float32); Lva = shards(va, 'logits_').astype(np.float32)
H = np.load(a.head); W, b = H['w'].astype(np.float32), H['b'].astype(np.float32)
ood = {d: (shards(os.path.join(R, 'cache_ood', a.model, d), 'features_').astype(np.float32),
           shards(os.path.join(R, 'cache_ood', a.model, d), 'logits_').astype(np.float32))
       for d in DS if os.path.isdir(os.path.join(R, 'cache_ood', a.model, d))}
dev = 'cuda'
nz = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
res = {}


def record(name, si, so):
    res[name] = {d: [auroc_d2(-si, -so[d]), fpr95_d2(-si, -so[d])] for d in so}
    log(f'{name:28s} FPR95 ' + ' '.join(f'{d[:6]}={100*v[1]:.2f}' for d, v in res[name].items()))


# ── NNGuide (Park et al., 2023): energy(x) * mean top-k <x/|x|, bank_i/|bank_i| * energy_i>
def nnguide(frac, k, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(Ftr)) if frac >= 1 else rng.choice(len(Ftr), int(frac * len(Ftr)), replace=False)
    bank = nz(Ftr[idx]) * logsumexp(Ltr[idx], 1)[:, None]
    B = torch.from_numpy(bank.astype(np.float32)).to(dev)

    def score(F, L):
        q = torch.from_numpy(nz(F).astype(np.float32)).to(dev); out = []
        for s in range(0, len(q), 1024):
            out.append((q[s:s + 1024] @ B.T).topk(k, 1).values.mean(1).cpu().numpy())
        return np.concatenate(out) * logsumexp(L, 1)
    return score(Fva, Lva), {d: score(*v) for d, v in ood.items()}


for frac in (0.01, 1.0):
    for k in (10, 100):
        record(f'NNGuide_a{frac}_k{k}', *nnguide(frac, k))


# ── SCALE (Xu et al., 2024): x * exp(sum(x) / sum(x[x >= pct_p(x)])), then energy
def scale(F, p):
    t = np.percentile(F, p, axis=1, keepdims=True)
    s1 = F.sum(1); s2 = np.where(F >= t, F, 0).sum(1)
    r = s1 / s2
    return logsumexp((F * np.exp(r)[:, None]) @ W.T + b, 1)


for p in (65, 85, 90):
    record(f'SCALE_p{p}', scale(Fva, p), {d: scale(v[0], p) for d, v in ood.items()})


# ── KPCA (Fang et al., 2024): reconstruction error after PCA of normalized (CoP) or
#    normalized + random-Fourier (CoRP) features
def kpca_fit(Z, r):
    mu = Z.mean(0); C = np.cov((Z - mu).T, bias=True)
    ev, U = np.linalg.eigh(C); ev, U = ev[::-1], U[:, ::-1]
    q = int(np.searchsorted(np.cumsum(ev) / ev.sum(), r) + 1)
    return mu, U[:, :q]


def kpca_score(Z, mu, U):
    e = Z - mu
    return -(np.einsum('nd,nd->n', e, e) - np.einsum('nd,nd->n', e @ U, e @ U))


meth = os.path.join(R, 'cache_methods', a.model)
cop = os.path.join(meth, 'kpca_CoP_r0.99_basis.npz')
if os.path.exists(cop):
    z = np.load(cop); mu, U = z['mu'], z['u_q']
else:
    mu, U = kpca_fit(nz(Ftr).astype(np.float64), 0.99)
record('KPCA_CoP', kpca_score(nz(Fva), mu, U), {d: kpca_score(nz(v[0]), mu, U) for d, v in ood.items()})
corp = os.path.join(meth, 'kpca_CoRP_r0.5_g3.0_M4096_s0_basis.npz')
if os.path.exists(corp):
    z = np.load(corp); Wr, ur, mu, U = z['w'], z['u_rff'], z['mu'], z['u_q']
else:
    rng = np.random.default_rng(0)
    Wr = rng.normal(0, np.sqrt(2 * 3.0), (4096, 768)); ur = rng.uniform(0, 2 * np.pi, 4096)
    rff_tr = np.sqrt(2 / 4096) * np.cos(nz(Ftr).astype(np.float64) @ Wr.T + ur)
    mu, U = kpca_fit(rff_tr, 0.5); del rff_tr
rff = lambda F: np.sqrt(2 / 4096) * np.cos(nz(F).astype(np.float64) @ Wr.T + ur)
record('KPCA_CoRP', kpca_score(rff(Fva), mu, U), {d: kpca_score(rff(v[0]), mu, U) for d, v in ood.items()})
save_json(res, a.out)
