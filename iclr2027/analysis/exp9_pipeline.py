"""
Exp 9 — the full revision pipeline, per (ID calibration set, backbone).

Selection statistics are computed from ID TRAINING data only: class statistics are
fit on a stratified 80% of the training set and the candidate fused scores are
evaluated on the held-out 20% (capped at --max_holdout). No ID test image and no
OOD image is used for selection.

Evaluation refits everything on 100% of the training set and scores the full ID
test set against every cached OOD set.

Variants per candidate layer l (anchor a = final layer):
  F   full joint Ledoit-Wolf covariance                         (LSF-C)
  BD  block-diagonal, per-layer Ledoit-Wolf                     (LSF-B)
  CS  conditional-subspace: anchor term + conditional term restricted to the
      top-k eigen-directions of Sigma_{l|a}, k = effective rank exp(H) of the
      conditional spectrum (no hyperparameter)
Per variant and layer we store: OOD AUROC / FPR95 per dataset, and held-out ID
statistics of the fused score S and of its anchor part A and added part B
(S = A + B exactly at the minimising class).
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, log, load_layer, load_labels, maha_all, quad_at,
                    auroc_d2, fpr95_d2, save_json)

COVARIATE = ['imagenet_c', 'imagenet_r', 'imagenet_v2', 'imagenet_es']
# The paper's semantic benchmark (OpenOOD v1.5 near/far; Textures = legacy 5,640-image DTD,
# which reproduces the published Maha++ numbers) plus three extra semantic sets.
SEMANTIC = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o',
            'imagenet_o', 'sun', 'places365']
ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--models', nargs='+', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis/pipeline')
ap.add_argument('--covariate', action='store_true', help='also evaluate covariate-shift sets')
ap.add_argument('--holdout_frac', type=float, default=0.2)
ap.add_argument('--max_holdout', type=int, default=50000)
ap.add_argument('--max_ood', type=int, default=50000)
ap.add_argument('--n_classes', type=int, default=1000)
ap.add_argument('--variants', nargs='+', default=['F', 'BD', 'CS'])
ap.add_argument('--score_dir', required=True, help='where per-sample scores (npz) are written')
ap.add_argument('--lean', action='store_true', help='memory-lean float32 statistics (for ImageNet-1K)')
a = ap.parse_args()


def lw_from(G, q, n):
    p = G.shape[0]; emp = G / n
    mu = float(np.trace(emp) / p); d_ = float(np.sum(emp ** 2))
    beta_ = (1.0 / (p * n)) * (q / n - d_); delta = (d_ - p * mu ** 2) / p
    beta = min(beta_, delta)
    shr = 0.0 if (delta <= 0 or beta <= 0) else float(np.clip(beta / delta, 0, 1))
    cov = (1.0 - shr) * emp
    cov.flat[::p + 1] += shr * mu
    return cov


def class_means(x, y, C):
    m = np.zeros((C, x.shape[1])); np.add.at(m, y, x)
    return m / np.bincount(y, minlength=C).clip(min=1)[:, None]


def eff_rank(ev):
    p = ev / ev.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


class Fit:
    """Per-layer class means, residual Gram blocks and ||r||^2 for a sample subset."""

    def __init__(self, x, y, C):
        self.m = class_means(x, y, C)
        r = x - self.m[y]
        self.r = r
        self.s = np.einsum('ij,ij->i', r, r)
        self.n = len(y)

    @property
    def G(self):
        return self.r.T @ self.r

    def cross(self, other):
        return self.r.T @ other.r


class LeanFit:
    """Same statistics as Fit, computed in float64 chunks from float32 features without
    materializing the residual matrix (memory-lean; used for the 1.28M-image ImageNet-1K set).
    Residual Gram = X^T X - sum_c n_c mu_c mu_c^T; cross-Gram analogous."""

    def __init__(self, x32, y, C, mask=None, chunk=131072):
        import scipy.sparse as sp
        self.x32, self.y, self.mask, self.chunk, self.C = x32, y, mask, chunk, C
        D = x32.shape[1]
        sums = np.zeros((C, D)); XtX = np.zeros((D, D)); cnt = np.zeros(C)
        for xc, yc in self._chunks():
            oh = sp.csr_matrix((np.ones(len(yc)), (yc, np.arange(len(yc)))), shape=(C, len(yc)))
            sums += oh @ xc; XtX += xc.T @ xc; cnt += np.bincount(yc, minlength=C)
        self.counts = cnt
        self.m = sums / cnt.clip(min=1)[:, None]
        self.G = XtX - (self.m.T * cnt) @ self.m
        self.n = int(cnt.sum())
        s = []
        for xc, yc in self._chunks():
            d = xc - self.m[yc]; s.append(np.einsum('ij,ij->i', d, d))
        self.s = np.concatenate(s)

    def _chunks(self):
        N = len(self.y)
        for a0 in range(0, N, self.chunk):
            sl = slice(a0, min(N, a0 + self.chunk))
            xc = self.x32[sl].astype(np.float64); yc = self.y[sl]
            if self.mask is not None:
                mk = self.mask[sl]; xc, yc = xc[mk], yc[mk]
            yield xc, yc

    def cross(self, other):
        XtY = np.zeros((self.x32.shape[1], other.x32.shape[1]))
        for (xc, _), (oc, _) in zip(self._chunks(), other._chunks()):
            XtY += xc.T @ oc
        return XtY - (self.m.T * self.counts) @ other.m


def precisions(fl, fa, Dl, variants):
    """Returns {variant: (P, P_anchor_part)} for block order [l, a]."""
    Gll = fl.G; Gla = fl.cross(fa); Gaa = fa.G
    n = fl.n
    out = {}
    cov = lw_from(np.block([[Gll, Gla], [Gla.T, Gaa]]),
                  float(fl.s @ fl.s + 2 * fl.s @ fa.s + fa.s @ fa.s), n)
    Saa_j = cov[Dl:, Dl:]
    if 'F' in variants:
        out['F'] = (sla.pinvh(cov), sla.pinvh(Saa_j))
    P_a = sla.pinvh(lw_from(Gaa, float(fa.s @ fa.s), n))
    if 'BD' in variants:
        P = np.zeros_like(cov)
        P[:Dl, :Dl] = sla.pinvh(lw_from(Gll, float(fl.s @ fl.s), n)); P[Dl:, Dl:] = P_a
        out['BD'] = (P, P_a)
    info = {}
    if 'CS' in variants:
        Sbb, Sba = cov[:Dl, :Dl], cov[:Dl, Dl:]
        Saa_inv = sla.pinvh(Saa_j)
        K = Sba @ Saa_inv
        lam, U = np.linalg.eigh(Sbb - K @ Sba.T); lam, U = lam[::-1], U[:, ::-1]
        k = max(1, int(round(eff_rank(lam.clip(min=1e-12)))))
        Pc = (U[:, :k] / lam[:k]) @ U[:, :k].T
        P = np.zeros_like(cov)
        P[:Dl, :Dl] = Pc; P[:Dl, Dl:] = -Pc @ K; P[Dl:, :Dl] = -K.T @ Pc
        P[Dl:, Dl:] = Saa_inv + K.T @ Pc @ K
        out['CS'] = (P, Saa_inv)
        info['k_cs'] = k
    return out, P_a, info


def id_stats(S, A):
    S = S.clip(min=1e-12); B = S - A
    lg = np.log(S)
    c = np.corrcoef(A, B)[0, 1] if B.std() > 0 else 0.0
    return dict(sdlog=float(lg.std()), mean=float(S.mean()), sd=float(S.std()),
                mA=float(A.mean()), mB=float(B.mean()), sdA=float(A.std()), sdB=float(B.std()),
                sdlogA=float(np.log(A.clip(min=1e-12)).std()), corrAB=float(c))


def run(model):
    lay = Layout(a.id_set, model)
    names = lay.layer_names(); L = len(names); ANC = L - 1; C = a.n_classes
    ytr = load_labels(lay, 'cache_train')
    rng = np.random.default_rng(0)
    ho = np.zeros(len(ytr), bool)
    for c in range(C):
        idx = np.where(ytr == c)[0]
        if len(idx) >= 2:
            ho[rng.choice(idx, max(1, int(round(a.holdout_frac * len(idx)))), replace=False)] = True
    fit = ~ho
    ho_idx = np.where(ho)[0]
    if len(ho_idx) > a.max_holdout:
        ho_idx = np.sort(rng.choice(ho_idx, a.max_holdout, replace=False))
    have = lambda d: os.path.exists(os.path.join(lay.ood_dir(d), f'layer_{names[ANC]}_features_0.npy'))
    sem = list(SEMANTIC)
    if not have('texture_legacy5640') and have('texture'):      # fall back to the OpenOOD v1.5 Textures
        sem[sem.index('texture_legacy5640')] = 'texture'
    dsets = [d for d in (sem + (COVARIATE if a.covariate else [])) if have(d)]
    ood_idx = {}
    for d in dsets:
        n = sum(np.load(os.path.join(lay.ood_dir(d), f), mmap_mode='r').shape[0]
                for f in os.listdir(lay.ood_dir(d)) if f.startswith(f'layer_{names[ANC]}_features_'))
        ood_idx[d] = np.arange(n) if n <= a.max_ood else np.sort(
            np.random.default_rng(0).choice(n, a.max_ood, replace=False))
    log(f'{model} [{a.id_set}] L={L} train={len(ytr)} fit={fit.sum()} holdout={len(ho_idx)} dsets={dsets}')

    FitC = LeanFit if a.lean else Fit

    def layer_all(lname):
        xtr = load_layer(lay.d('cache_train_inter'), lname, dtype=np.float32 if a.lean else np.float64)
        assert len(xtr) == len(ytr), f'{lname}: {len(xtr)} vs {len(ytr)} labels'
        xv = load_layer(lay.d('cache_val_inter'), lname)
        xo = {d: load_layer(lay.ood_dir(d), lname)[ood_idx[d]] for d in dsets}
        return xtr, xv, xo

    xtr, va_a, od_a = layer_all(names[ANC])
    if a.lean:
        Fa = LeanFit(xtr, ytr, C); Fa_fit = LeanFit(xtr, ytr, C, mask=fit)
    else:
        Fa = Fit(xtr, ytr, C); Fa_fit = Fit(xtr[fit], ytr[fit], C)
    ho_a = xtr[ho_idx].astype(np.float64)
    if not a.lean:
        del xtr
    P_a = sla.pinvh(lw_from(Fa.G, float(Fa.s @ Fa.s), Fa.n))
    P_a_fit = sla.pinvh(lw_from(Fa_fit.G, float(Fa_fit.s @ Fa_fit.s), Fa_fit.n))
    store = {}
    s_id, _ = maha_all(va_a, Fa.m, P_a)
    store['anchor|val'] = s_id.astype(np.float32)
    anchor = {'ood': {}}
    for d in dsets:
        so, _ = maha_all(od_a[d], Fa.m, P_a)
        store[f'anchor|{d}'] = so.astype(np.float32)
        anchor['ood'][d] = [auroc_d2(s_id, so), fpr95_d2(s_id, so)]
    sh, _ = maha_all(ho_a, Fa_fit.m, P_a_fit)
    store['anchor|ho'] = sh.astype(np.float32)
    anchor['id'] = id_stats(sh, sh)
    res = {'model': model, 'id_set': a.id_set, 'layers': names, 'datasets': dsets,
           'dims': [], 'anchor': anchor, 'pairs': {}, 'entropy_density': {}}

    for l in range(L):
        xtr, xv, xo = layer_all(names[l])
        res['dims'].append(int(xtr.shape[1]))
        Fl = FitC(xtr, ytr, C)
        ev = np.linalg.eigvalsh(lw_from(Fl.G, float(Fl.s @ Fl.s), Fl.n)).clip(min=1e-8)
        p = ev / ev.sum(); res['entropy_density'][names[l]] = float(-(p * np.log(p)).sum() / len(p))
        if l == ANC:
            break
        Fl_fit = LeanFit(xtr, ytr, C, mask=fit) if a.lean else Fit(xtr[fit], ytr[fit], C)
        ho_l = xtr[ho_idx].astype(np.float64)
        Dl = xtr.shape[1]
        Pfull, _, info_full = precisions(Fl, Fa, Dl, a.variants)
        Pfit, _, info_fit = precisions(Fl_fit, Fa_fit, Dl, a.variants)
        m_full = np.concatenate([Fl.m, Fa.m], 1); m_fit = np.concatenate([Fl_fit.m, Fa_fit.m], 1)
        Xv = np.concatenate([xv, va_a], 1); Xh = np.concatenate([ho_l, ho_a], 1)
        ent = {'info': info_full}
        for v in a.variants:
            P, P_anc = Pfull[v]
            si, ci = maha_all(Xv, m_full, P)
            store[f'{v}|{l}|val|S'] = si.astype(np.float32)
            store[f'{v}|{l}|val|A'] = quad_at(va_a, Fa.m, P_anc, ci).astype(np.float32)
            o = {}
            for d in dsets:
                so, co = maha_all(np.concatenate([xo[d], od_a[d]], 1), m_full, P)
                o[d] = [auroc_d2(si, so), fpr95_d2(si, so)]
                store[f'{v}|{l}|{d}|S'] = so.astype(np.float32)
                store[f'{v}|{l}|{d}|A'] = quad_at(od_a[d], Fa.m, P_anc, co).astype(np.float32)
            Pf, Pf_a = Pfit[v]
            sh, ch = maha_all(Xh, m_fit, Pf)
            Ah = quad_at(ho_a, Fa_fit.m, Pf_a, ch)
            store[f'{v}|{l}|ho|S'] = sh.astype(np.float32)
            store[f'{v}|{l}|ho|A'] = Ah.astype(np.float32)
            ent[v] = {'ood': o, 'id': id_stats(sh, Ah)}
        ent['info_fit'] = info_fit
        res['pairs'][names[l]] = ent
        sem = [d for d in SEMANTIC if d in dsets]
        log(f'  {names[l]:18s} ' + ' | '.join(
            f'{v}: gain={100*np.mean([ent[v]["ood"][d][0]-anchor["ood"][d][0] for d in sem]):+.2f} '
            f'sdlog={ent[v]["id"]["sdlog"]:.4f}' for v in a.variants) +
            (f' | k_cs={info_full.get("k_cs")}' if 'CS' in a.variants else ''))
        del Fl, Fl_fit, xv, xo, xtr
    os.makedirs(a.score_dir, exist_ok=True)
    np.savez(os.path.join(a.score_dir, f'{a.id_set}_{model}{"_cov" if a.covariate else ""}.npz'), **store)
    return res


os.makedirs(a.out, exist_ok=True)
for model in a.models:
    path = os.path.join(a.out, f'{a.id_set}_{model}{"_cov" if a.covariate else ""}.json')
    if os.path.exists(path):
        log(f'skip {model}'); continue
    try:
        r = run(model)
    except Exception as e:
        import traceback; traceback.print_exc()
        log(f'FAILED {model}: {type(e).__name__}: {e}'); continue
    save_json(r, path)
