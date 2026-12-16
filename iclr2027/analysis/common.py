"""
Shared utilities for the intermediate-layer OOD analysis (ICLR 2027 revision).

Conventions match detection_methods.evaluate_MM_plus_plus_topk_gating exactly:
  * each layer's feature is L2-normalised independently,
  * class means are means of the normalised features,
  * the tied covariance is the class-centred (within-class) covariance,
    Ledoit-Wolf shrunk with assume_centered=True, precision = pinvh(cov),
  * the score is -min_c (z - mu_c)^T P (z - mu_c)   (higher = more ID).

All Ledoit-Wolf fits for ANY layer subset are derived exactly from one joint
within-class Gram matrix G and the L x L norm accumulator M (see
iclr2027/lsf/joint_stats.py for the derivation), so single-layer, pair, and
triple fits are bit-for-bit what sklearn would produce on that subset.
"""

import json
import os
import time

import numpy as np
import scipy.linalg as sla
from sklearn.metrics import roc_auc_score

CACHE_ROOT = '/mnt/20TB/mmpp_caches'
SEMANTIC = ['NINCO_OOD_classes', 'ssb_hard', 'imagenet_o', 'openimages_o',
            'inaturalist', 'sun', 'places365']
REFERENCE = ['texture']
SHORT = {'NINCO_OOD_classes': 'NINCO', 'ssb_hard': 'SSB-H', 'imagenet_o': 'IN-O',
         'openimages_o': 'OI-O', 'inaturalist': 'iNat', 'sun': 'SUN',
         'places365': 'Places', 'texture': 'Texture'}
NEAR = ['NINCO_OOD_classes', 'ssb_hard']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ── paths / loading ───────────────────────────────────────────────────────────

class Layout:
    def __init__(self, id_set='imgnetlt', model='vit_base_patch16_224.augreg2_in21k_ft_in1k'):
        self.root = os.path.join(CACHE_ROOT, f'cache_{id_set}')
        self.model = model
        self.id_set = id_set

    def d(self, split):
        return os.path.join(self.root, split, self.model)

    def layer_names(self):
        with open(os.path.join(self.d('cache_train_inter'), 'layer_names.json')) as f:
            return json.load(f)

    def ood_dir(self, name):
        return os.path.join(self.d('cache_ood_inter'), name)


def _shards(directory, prefix):
    parts = [fn for fn in os.listdir(directory)
             if fn.startswith(prefix) and fn.endswith('.npy')
             and fn[len(prefix):-4].isdigit()]
    return sorted(parts, key=lambda s: int(s[len(prefix):-4]))   # NUMERIC order


def load_labels(lay, split):
    d = lay.d(split)
    return np.concatenate([np.load(os.path.join(d, p))
                           for p in _shards(d, 'labels_true_')]).astype(np.int64)


def load_layer(directory, lname, normalize=True, dtype=np.float64):
    parts = _shards(directory, f'layer_{lname}_features_')
    if not parts:
        raise FileNotFoundError(f'no shards for {lname} in {directory}')
    x = np.concatenate([np.load(os.path.join(directory, p)) for p in parts]).astype(dtype, copy=False)
    if normalize:
        # norms in float64 for accuracy, applied in place in the requested dtype
        x /= np.sqrt(np.einsum('ij,ij->i', x, x, dtype=np.float64)).clip(min=1e-10).astype(dtype)[:, None]
    return x


def load_layers(directory, names, normalize=True):
    return [load_layer(directory, n, normalize) for n in names]


# ── joint within-class statistics ─────────────────────────────────────────────

class JointStats:
    """
    G   [D,D]  sum_i (x_i - mu_{y_i})(x_i - mu_{y_i})^T   over all layers, concatenated
    M   [L,L]  sum_i s_il s_il',  s_il = ||x_i,l - mu_{y_i},l||^2
    means      list of [C, D_l] class means (normalised features)
    """

    def __init__(self, G, M, n, means, dims, names):
        self.G, self.M, self.n = G, M, int(n)
        self.means, self.dims, self.names = means, list(dims), list(names)
        self.off = np.concatenate([[0], np.cumsum(self.dims)]).astype(int)

    @classmethod
    def build(cls, feats, labels, n_classes, names):
        L = len(feats)
        dims = [f.shape[1] for f in feats]
        counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
        means = []
        for f in feats:
            m = np.zeros((n_classes, f.shape[1]))
            np.add.at(m, labels, f)
            means.append(m / counts.clip(min=1)[:, None])
        N = len(labels)
        X = np.empty((N, sum(dims)), dtype=np.float64)
        S = np.empty((N, L), dtype=np.float64)
        o = 0
        for l, f in enumerate(feats):
            xc = f - means[l][labels]
            X[:, o:o + dims[l]] = xc
            S[:, l] = np.einsum('ij,ij->i', xc, xc)
            o += dims[l]
        G = X.T @ X
        del X
        M = S.T @ S
        return cls(G, M, N, means, dims, names)

    def save(self, path):
        np.savez(path, G=self.G, M=self.M, n=self.n, dims=np.array(self.dims),
                 names=np.array(self.names), **{f'mean_{i}': m for i, m in enumerate(self.means)})

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        L = len(z['dims'])
        return cls(z['G'], z['M'], int(z['n']), [z[f'mean_{i}'] for i in range(L)],
                   z['dims'].tolist(), z['names'].tolist())

    def cols(self, layers):
        return np.concatenate([np.arange(self.off[l], self.off[l + 1]) for l in layers])

    def lw_cov(self, layers):
        """Exact sklearn LedoitWolf(assume_centered=True) covariance for this layer subset."""
        ix = self.cols(layers)
        Gs = self.G[np.ix_(ix, ix)]
        q = float(self.M[np.ix_(layers, layers)].sum())
        n, p = self.n, len(ix)
        emp = Gs / n
        mu = float(np.trace(emp) / p)
        delta_ = float(np.sum(emp ** 2))
        beta_ = (1.0 / (p * n)) * (q / n - delta_)
        delta = (delta_ - p * mu ** 2) / p
        beta = min(beta_, delta)
        shr = 0.0 if (delta <= 0 or beta <= 0) else float(np.clip(beta / delta, 0, 1))
        cov = (1.0 - shr) * emp
        cov.flat[::p + 1] += shr * mu
        return cov, shr

    def fused_means(self, layers):
        return np.concatenate([self.means[l] for l in layers], axis=1)


def get_joint_stats(lay, cache_path, names=None, labels=None, feats=None, n_classes=1000):
    if os.path.exists(cache_path):
        log(f'loading joint stats {cache_path}')
        return JointStats.load(cache_path)
    names = names or lay.layer_names()
    if feats is None:
        log('loading train features')
        feats = load_layers(lay.d('cache_train_inter'), names)
    if labels is None:
        labels = load_labels(lay, 'cache_train')
    assert all(len(f) == len(labels) for f in feats), 'feature/label length mismatch'
    log(f'building joint Gram  N={len(labels)}  D={sum(f.shape[1] for f in feats)}')
    js = JointStats.build(feats, labels, n_classes, names)
    js.save(cache_path)
    log('joint stats saved')
    return js


# ── scoring ───────────────────────────────────────────────────────────────────

USE_GPU = os.environ.get('MAHA_GPU', '0') == '1'


def _maha_all_gpu(X, means, prec, chunk=16384):
    # float64: the expansion x'Px - 2x'Pm + m'Pm cancels catastrophically in float32 when the precision is
    # ill-conditioned (near-constant early-block features); float32 here corrupted early-block LSF-B scores.
    import torch
    dev = 'cuda'
    DT = torch.float64
    P = torch.as_tensor(prec, dtype=DT, device=dev)
    M = torch.as_tensor(means, dtype=DT, device=dev)
    Pm = M @ P
    mPm = (M * Pm).sum(1)
    out = np.empty(len(X)); arg = np.empty(len(X), dtype=np.int64)
    for s in range(0, len(X), chunk):
        x = torch.as_tensor(X[s:s + chunk], dtype=DT, device=dev)
        d2 = (x @ P * x).sum(1, keepdim=True) - 2.0 * (x @ Pm.T) + mPm[None, :]
        v, a = d2.min(1)
        out[s:s + chunk] = v.double().cpu().numpy(); arg[s:s + chunk] = a.cpu().numpy()
    return out, arg


def maha_all(X, means, prec, chunk=8192):
    """Returns (d2_min [N], argmin [N]) for -min_c Mahalanobis."""
    if USE_GPU:
        try:
            return _maha_all_gpu(X, means, prec)
        except Exception as e:                      # shared GPU out of memory -> CPU fallback
            if 'out of memory' not in str(e).lower():
                raise
            import torch; torch.cuda.empty_cache()
    Pm = means @ prec
    mPm = np.einsum('cd,cd->c', means, Pm)
    out = np.empty(len(X)); arg = np.empty(len(X), dtype=np.int64)
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        xP = x @ prec
        d2 = np.einsum('nd,nd->n', x, xP)[:, None] - 2.0 * (x @ Pm.T) + mPm[None, :]
        a = np.argmin(d2, axis=1)
        out[s:s + chunk] = d2[np.arange(len(x)), a]
        arg[s:s + chunk] = a
    return out, arg


def quad_at(X, means, prec, cls):
    """(x - mu_cls)^T P (x - mu_cls) at a fixed class per sample."""
    d = X - means[cls]
    return np.einsum('nd,nd->n', d @ prec, d)


def concat(feats, layers):
    return np.concatenate([feats[l] for l in layers], axis=1)


# ── metrics (d2 convention: larger = more OOD) ────────────────────────────────

def auroc_d2(d2_id, d2_ood):
    y = np.r_[np.ones(len(d2_id)), np.zeros(len(d2_ood))]
    return float(roc_auc_score(y, -np.r_[d2_id, d2_ood]))


def fpr95_d2(d2_id, d2_ood):
    t = np.quantile(d2_id, 0.95)              # 95% of ID below threshold
    return float((d2_ood <= t).mean())


def gauss_auroc(mu_i, var_i, mu_o, var_o):
    from scipy.stats import norm
    return float(norm.cdf((mu_o - mu_i) / np.sqrt(var_i + var_o)))


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    log(f'wrote {path}')
