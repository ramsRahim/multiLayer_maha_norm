"""
Recompute penultimate-layer baselines on the cached features with the repository's own
estimators, so that every column of the main tables is computed on the same images.
Each recomputed baseline is accepted only if it reproduces the published numbers on the
datasets where the published evaluation and the cache agree (all except NINCO).

Methods: MSP, Energy, ReAct (q=0.99), Maha, rMaha, Maha++, rMaha++ (empirical covariance,
as in detection_methods.py), KNN (k=1000, normalized, full training set), AdaSCALE
(cached scores).
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.special import logsumexp, softmax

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
Ftr = shards(tr, 'features_').astype(np.float64); ytr = shards(tr, 'labels_true_').astype(np.int64)
Fva = shards(va, 'features_').astype(np.float64); Lva = shards(va, 'logits_').astype(np.float64)
H = np.load(a.head); W, b = H['w'].astype(np.float64), H['b'].astype(np.float64)
ood = {}
for d in DS:
    p = os.path.join(R, 'cache_ood', a.model, d)
    if os.path.isdir(p):
        ood[d] = (shards(p, 'features_').astype(np.float64), shards(p, 'logits_').astype(np.float64))
log(f'train {Ftr.shape} val {Fva.shape} ood {[(d, v[0].shape[0]) for d, v in ood.items()]}')
C = 1000


def gauss(F, norm):
    X = F / np.linalg.norm(F, axis=1, keepdims=True) if norm else F
    m = np.zeros((C, X.shape[1])); np.add.at(m, ytr, X); m /= np.bincount(ytr, minlength=C)[:, None]
    r = X - m[ytr]; P = np.linalg.inv(r.T @ r / len(r))
    mg = X.mean(0); rg = X - mg; Pg = np.linalg.inv(rg.T @ rg / len(rg))
    return m, P, mg, Pg


def maha_scores(X, m, P, mg=None, Pg=None, chunk=4096):
    out = np.empty(len(X))
    Pm = m @ P; mPm = np.einsum('cd,cd->c', m, Pm)
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]; xP = x @ P
        out[s:s + chunk] = (np.einsum('nd,nd->n', x, xP)[:, None] - 2 * x @ Pm.T + mPm[None]).min(1)
    if mg is not None:
        d = X - mg; out = out - np.einsum('nd,nd->n', d @ Pg, d)
    return -out                                   # higher = more ID


scores = {}
scores['MSP'] = (softmax(Lva, 1).max(1), {d: softmax(v[1], 1).max(1) for d, v in ood.items()})
scores['Energy'] = (logsumexp(Lva, 1), {d: logsumexp(v[1], 1) for d, v in ood.items()})
clip = np.quantile(Ftr, 0.99)
react = lambda F: logsumexp(np.clip(F, None, clip) @ W.T + b, 1)
scores['ReAct'] = (react(Fva), {d: react(v[0]) for d, v in ood.items()})
for name, norm in (('Maha', False), ('Maha++', True)):
    m, P, mg, Pg = gauss(Ftr, norm)
    tf = (lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)) if norm else (lambda X: X)
    scores[name] = (maha_scores(tf(Fva), m, P), {d: maha_scores(tf(v[0]), m, P) for d, v in ood.items()})
    rname = 'rMaha' if name == 'Maha' else 'rMaha++'
    scores[rname] = (maha_scores(tf(Fva), m, P, mg, Pg), {d: maha_scores(tf(v[0]), m, P, mg, Pg) for d, v in ood.items()})
    log(f'{name} done')

dev = 'cuda'
bank = torch.from_numpy((Ftr / np.linalg.norm(Ftr, axis=1, keepdims=True)).astype(np.float32)).to(dev)


def knn(F, K=1000, chunk=512):
    q = torch.from_numpy((F / np.linalg.norm(F, axis=1, keepdims=True)).astype(np.float32)).to(dev)
    out = []
    for s in range(0, len(q), chunk):
        sim = q[s:s + chunk] @ bank.T                       # cosine; L2^2 = 2 - 2 cos
        kth = sim.topk(K, dim=1).values[:, -1]
        out.append((-(2 - 2 * kth)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


scores['KNN'] = (knn(Fva), {d: knn(v[0]) for d, v in ood.items()})
log('KNN done')
meth = os.path.join(R, 'cache_methods', a.model)
for tag, name in (('adascale_a_p75-85_k1-5_l10_o0.05_e0.5_n5000_s0', 'AdaSCALE'),):
    pid = os.path.join(meth, f'{tag}_id_scores.npy')
    if os.path.exists(pid):
        o = {d: np.load(os.path.join(meth, f'{tag}_ood_{d}_scores.npy')) for d in ood
             if os.path.exists(os.path.join(meth, f'{tag}_ood_{d}_scores.npy'))}
        scores[name] = (np.load(pid).ravel(), o)

res = {}
for name, (si, so) in scores.items():
    res[name] = {d: [auroc_d2(-si, -so[d].ravel()), fpr95_d2(-si, -so[d].ravel())] for d in so}
    log(f'{name:8s} FPR95 ' + ' '.join(f'{d[:6]}={100*v[1]:.2f}' for d, v in res[name].items()))
save_json(res, a.out)
