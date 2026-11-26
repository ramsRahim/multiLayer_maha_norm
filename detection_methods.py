"""OOD detection functions for the ImageNet-1K / ImageNet-LT benchmarks.

Every ``evaluate_*`` returns ``(scores_id, scores_ood)`` with higher = more
in-distribution. The left column is the method key evaluate.py uses.

Methods
-------
Output / logit-based
  - MSP                       : Max softmax probability                         [Hendrycks & Gimpel, ICLR 2017]
  - MaxLogit                  : Max logit value                                 [Hendrycks et al., ICML 2022]
  - Energy                    : Log-sum-exp of logits                           [Liu et al., NeurIPS 2020]
  - GEN                       : Generalized entropy of the top-M softmax probs  [Liu et al., CVPR 2023]
  - KL_Matching               : -min_c KL(p || d_c)                             [Hendrycks et al., ICML 2022]
  - ODIN                      : Temperature scaling + input perturbation        [Liang et al., ICLR 2018]
  - Energy+React              : Activation clipping + Energy                    [Sun et al., NeurIPS 2021]
  - ASH-S                     : Activation Shaping (sparse) + Energy            [Djurisic et al., ICLR 2023]
  - SCALE                     : Activation scaling + Energy                     [Xu et al., ICLR 2024]
  - AdaSCALE                  : SCALE with a per-sample adaptive percentile     [Regmi et al., ICML 2026]

Feature-space (non-Mahalanobis)
  - knn                       : K-th nearest neighbor distance                  [Sun et al., ICML 2022]
  - ViM                       : Virtual-logit Matching                          [Wang et al., CVPR 2022]
  - NECO                      : Neural-collapse PCA norm ratio x max logit      [Ammar et al., ICLR 2024]
  - NCI                       : Neural Collapse-based Inference                 [Liu & Qin, CVPR 2025]
  - fDBD                      : Fast Decision Boundary based OOD Detector       [Liu & Qin, ICML 2024]
  - NNGuide                   : Nearest Neighbor Guidance                       [Park et al., ICCV 2023]
  - KPCA_CoP / KPCA_CoRP      : Kernel-PCA reconstruction error                 [Fang et al., NeurIPS 2024]

Mahalanobis-based
  - Mahalanobis               : Mahalanobis distance, tied covariance           [Lee et al., NeurIPS 2018]
  - Mahalanobis_norm          : Maha++, Mahalanobis on L2-normalized features   [Mueller & Hein, ICML 2025]
  - Relative_Mahalanobis      : Relative Mahalanobis (RMDS)                     [Ren et al., arXiv 2021]
  - Relative_Mahalanobis_norm : RMDS on L2-normalized features                  [Ren et al. 2021 + Maha++]
  - (Maha_radial_norm, RS-Maha: disabled, beta-selection split unclear; see its section)
  - MahaVar                   : Maha L2 (ridge) + variance of class distances   [Kim & Yoon, NeurIPS 2026]
  - XMaha / XMaha_ln          : X-Mahalanobis, trace-weighted layer sum         [Wei et al., NeurIPS 2025]

Ours
  - MM_plus_plus              : LSF-C, Maha++ on K concatenated L2-norm layers  [ours]
  - MM_plus_plus_BD           : LSF-B, MM++ with cross-layer covariance zeroed  [ours]
  - PatchMaha                 : Maha++[global] + Maha++[patch-max] (val-tuned:   [ours]
                                s_g/sigma_g + s_p/sigma_p)
"""

import hashlib
import json as _json
import os
import numpy as np
import torch
from tqdm import tqdm
from scipy.special import logsumexp, softmax
from sklearn.covariance import EmpiricalCovariance


# ── Shared helpers ────────────────────────────────────────────────────────────

def _mmpp_l2_normalize(features):
    """Row-wise L2 normalisation in float64."""
    features = np.asarray(features, dtype=np.float64)
    return features / np.linalg.norm(features, axis=-1, keepdims=True).clip(min=1e-10)


def _fast_maha_scores(feats, means, prec):
    """-min_c (x - mu_c)^T P (x - mu_c) per row via the expanded quadratic form (no [N, C, D] tensor). Higher = more ID-like."""
    Pmu    = means @ prec
    mu_Pmu = np.sum(means * Pmu, axis=1)
    xP     = feats @ prec
    xPx    = np.sum(feats * xP, axis=1)
    return -np.min(xPx[:, None] - 2 * (xP @ means.T) + mu_Pmu[None, :], axis=1)


# ── Output / logit-based methods ──────────────────────────────────────────────

def evaluate_MSP(softmax_id_val, softmax_ood):
    """MSP (Hendrycks & Gimpel, ICLR 2017): max softmax probability.
    Ref: ``external/vim/benchmark.py``, 'MSP' block (lines 156-170).
    """
    score_id  = softmax_id_val.max(axis=-1)
    score_ood = softmax_ood.max(axis=-1)
    return score_id, score_ood


def evaluate_MaxLogit(logits_id_val, logits_ood):
    """MaxLogit (Hendrycks et al., ICML 2022): max_c of the raw logits.
    Ref: ``external/OpenOOD/openood/postprocessors/maxlogit_postprocessor.py``.
    """
    return logits_id_val.max(axis=-1), logits_ood.max(axis=-1)


def evaluate_Energy(logits_in_distribution, logits_out_of_distribution):
    """Energy (Liu et al., NeurIPS 2020): logsumexp of the logits.
    Ref: ``external/vim/benchmark.py``, 'Energy' block (lines 188-202).
    """
    score_id  = logsumexp(logits_in_distribution,   axis=1)
    score_ood = logsumexp(logits_out_of_distribution, axis=1)
    return score_id, score_ood


def evaluate_GEN(softmax_id_val, softmax_ood, gamma=0.1, M=100):
    """GEN (Liu et al., CVPR 2023): -sum over the top-M softmax probabilities of
    p^gamma (1 - p)^gamma.
    Ref: ``external/GEN/benchmark.py::generalized_entropy`` (gamma=0.1, M=100).
    """
    def _gen(probs):
        probs_sorted = np.sort(probs, axis=1)[:, -M:]
        return -np.sum(probs_sorted ** gamma * (1 - probs_sorted) ** gamma, axis=1)

    return _gen(softmax_id_val), _gen(softmax_ood)


def evaluate_KL_Matching(logits_id_train, train_labels, logits_id_val, logits_ood,
                         path, chunk=100000):
    """KL-Matching (Hendrycks et al., ICML 2022): S(x) = -min_c KL(p(x) || d_c),
    d_c = mean train softmax over samples with true label c.

    Ref: ``external/OpenOOD/openood/postprocessors/kl_matching_postprocessor.py``
    (KL via ``scipy.stats.entropy``). OpenOOD builds d_c on the ID *val* split
    grouped by *predicted* class; here it is fitted on train with true labels,
    as the val split is our ID test set.
    """
    import scipy.sparse as sp
    from scipy.special import xlogy

    ref_path = os.path.join(path, 'kl_matching_train_class_softmax.npy')
    if os.path.exists(ref_path):
        D = np.load(ref_path)
        print(f'[KL-Matching] Loaded class reference softmax from {ref_path}')
    else:
        if callable(logits_id_train):    # evaluate.py passes the lazily rebuilt train logits
            logits_id_train = logits_id_train()
        labels = np.asarray(train_labels).astype(np.int64)
        C = logits_id_train.shape[1]
        sums = np.zeros((C, C), dtype=np.float64)
        for s in range(0, len(labels), chunk):
            y = labels[s:s + chunk]
            onehot = sp.csr_matrix((np.ones(len(y)), (y, np.arange(len(y)))),
                                   shape=(C, len(y)))
            sums += onehot @ softmax(logits_id_train[s:s + chunk], axis=-1)
        counts = np.bincount(labels, minlength=C).astype(np.float64)
        if (counts == 0).any():
            raise ValueError(f'[KL-Matching] {int((counts == 0).sum())} classes '
                             f'have no train samples')
        D = sums / counts[:, None]
        np.save(ref_path, D)
    log_D = np.log(np.maximum(D, np.finfo(np.float64).tiny))

    def _score(logits):
        out = np.empty(len(logits), dtype=np.float64)
        for s in range(0, len(logits), chunk):
            p = softmax(logits[s:s + chunk], axis=-1)
            # KL(p || d_c) = sum_k p_k log p_k - sum_k p_k log d_ck, for all c
            kl = xlogy(p, p).sum(axis=1, keepdims=True) - p @ log_D.T
            out[s:s + chunk] = -kl.min(axis=1)
        return out

    return _score(logits_id_val), _score(logits_ood)


def evaluate_ODIN(model, dataset_val, dataset_ood, path,
                  T=1000, epsilon=0.0014, batch_size=64, n_workers=8,
                  input_std=(0.229, 0.224, 0.225)):
    """ODIN (Liang et al., ICLR 2018): max softmax of f(x~)/T with
    x~ = x - eps * sign(grad_x CE(f(x)/T, argmax f(x))) / std.

    Ref: ``external/odin/code/calData.py::testData`` and
    ``external/OpenOOD/openood/postprocessors/odin_postprocessor.py``. The
    gradient sign is binarised with ``ge(grad, 0)`` and divided by the model's
    own input-normalisation std (``input_std``) so the step is eps in pixel
    space. Scores are cached per (T, eps).
    """
    # Per-channel normalisation stds of the model input (used to rescale gradient)
    _STD = torch.tensor(input_std, dtype=torch.float32, device='cuda').view(1, 3, 1, 1)

    # 'v2': scores from the pre-fix version (gradient *ascent*, ImageNet std for
    # every model) must never be reloaded.
    tag = f'odin_v2_T{T}_eps{epsilon}'
    id_path  = os.path.join(path, f'{tag}_id_scores.npy')
    ood_path = os.path.join(path, f'{tag}_ood_{dataset_ood.__name__}_scores.npy')

    def _score_loader(loader, cache_path):
        if os.path.exists(cache_path):
            return np.load(cache_path)
        scores = []
        for images, _ in tqdm(loader, desc=f'ODIN {cache_path.split("/")[-1]}'):
            with torch.enable_grad():
                images = images.cuda().requires_grad_(True)
                # Forward pass
                logits = model(images)
                # Predicted class (for loss)
                pred   = logits.detach().argmax(dim=1)
                # Temperature-scaled cross-entropy loss on predicted class
                loss   = torch.nn.functional.cross_entropy(logits / T, pred)
                model.zero_grad()
                loss.backward()
            # Binarised gradient sign, normalised to image space
            grad   = (torch.ge(images.grad.data, 0).float() - 0.5) * 2
            grad   = grad / _STD                      # rescale by channel std
            # Perturbed image: step *against* the loss gradient
            x_hat  = (images.detach() - epsilon * grad).detach()
            # Score on perturbed image
            with torch.no_grad():
                logits_hat = model(x_hat) / T
                s = torch.softmax(logits_hat, dim=1).max(dim=1).values
            scores.append(s.cpu().numpy())
        out = np.concatenate(scores)
        np.save(cache_path, out)
        return out

    val_loader = torch.utils.data.DataLoader(
        dataset_val, batch_size=batch_size, shuffle=False,
        num_workers=n_workers, pin_memory=True)
    ood_loader = torch.utils.data.DataLoader(
        dataset_ood, batch_size=batch_size, shuffle=False,
        num_workers=n_workers, pin_memory=True)

    score_id  = _score_loader(val_loader,  id_path)
    score_ood = _score_loader(ood_loader,  ood_path)
    return score_id, score_ood


# ── Activation shaping + Energy (ReAct, SCALE, ASH-S, AdaSCALE) ───────────────

def evaluate_Energy_React(feature_id_train, feature_id_val, feature_ood, w, b, path, clip_quantile=0.99):
    """ReAct (Sun et al., NeurIPS 2021): energy of logits recomputed from features
    clipped at the ``clip_quantile`` quantile of all train activations.
    Ref: ``external/vim/benchmark.py``, 'Energy+React' block (lines 204-225).
    """
    # Caches are keyed by the quantile so a changed clip_quantile never reuses stale values.
    q_tag = f'q{clip_quantile:g}'
    clip_react_path = os.path.join(path, f'clip_react_{q_tag}.npy')
    if os.path.exists(clip_react_path):
        clip = np.load(clip_react_path)
    else:
        clip = np.quantile(feature_id_train, clip_quantile)
        np.save(clip_react_path, clip)
    print(f'clip quantile {clip_quantile}, clip {clip:.4f}')
    score_id_path = os.path.join(path, f'score_id_energy_react_{q_tag}.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        logit_id_val_clip = np.clip(feature_id_val, a_min=None, a_max=clip) @ w.T + b
        score_id = logsumexp(logit_id_val_clip, axis=-1)
        np.save(score_id_path, score_id)
    logit_ood_clip = np.clip(feature_ood, a_min=None, a_max=clip) @ w.T + b
    score_ood = logsumexp(logit_ood_clip, axis=-1)
    return score_id, score_ood


def _scale_transform(feats, percentile, chunk=100000):
    """SCALE's sharpening x * exp(sum(x) / sum(top-k x)), k = n - round(n p / 100). Ref: ``external/SCALE/openood/networks/scale_net.py::scale``."""
    n = feats.shape[1]
    k = n - int(np.round(n * percentile / 100.0))
    k = max(1, min(n, k))
    out = np.empty_like(feats)
    for s in range(0, feats.shape[0], chunk):
        e = min(s + chunk, feats.shape[0])
        x = feats[s:e]
        s1 = x.sum(axis=1)
        # sum of the k largest entries (torch.topk keeps sign, so does this)
        part = np.partition(x, n - k, axis=1)[:, n - k:]
        s2 = part.sum(axis=1)
        out[s:e] = x * np.exp(s1 / s2)[:, None]
    return out


def evaluate_SCALE(feature_id_val, feature_ood, w, b, path, percentile=85):
    """SCALE (Xu et al., ICLR 2024): energy of logits from _scale_transform-ed features.
    Ref: ``external/SCALE/openood/networks/scale_net.py`` (``forward_threshold``,
    ``scale``); percentile = 85 from ``configs/postprocessors/scale.yml``.
    """
    def _score(feats):
        shaped = _scale_transform(feats, percentile)
        return logsumexp(shaped @ w.T + b, axis=-1)

    score_id_path = os.path.join(path, f'score_id_scale_p{percentile}.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        score_id = _score(feature_id_val)
        np.save(score_id_path, score_id)
    score_ood = _score(feature_ood)
    return score_id, score_ood


def _ash_s_transform(feats, percentile, chunk=100000):
    """ASH-S shaping per sample: keep the k = n - round(n p / 100) largest activations,
    zero the rest, then multiply by exp(s1 / s2), s1 / s2 = sum before / after pruning.
    Ref: ``external/OpenOOD/openood/networks/ash_net.py::ash_s`` (the authors' code,
    andrijazz/ash); same as ``external/mahavar/ood_methods.py::score_ash_s`` up to ties
    (that one prunes by a quantile threshold instead of top-k and clamps s2 at 1e-8).
    """
    n = feats.shape[1]
    k = n - int(np.round(n * percentile / 100.0))
    k = max(1, min(n, k))
    out = np.zeros_like(feats)
    for s in range(0, feats.shape[0], chunk):
        e = min(s + chunk, feats.shape[0])
        x = feats[s:e]
        s1 = x.sum(axis=1)
        idx = np.argpartition(x, n - k, axis=1)[:, n - k:]     # top-k (signed, as torch.topk)
        kept = np.take_along_axis(x, idx, axis=1)
        s2 = kept.sum(axis=1)
        np.put_along_axis(out[s:e], idx, kept * np.exp(s1 / s2)[:, None], axis=1)
    return out


def evaluate_ASH_S(feature_id_val, feature_ood, w, b, path, percentile=90):
    """ASH-S (Djurisic et al., ICLR 2023): energy of logits from _ash_s_transform-ed
    pre-logit features. Ref: ``external/OpenOOD/openood/postprocessors/ash_postprocessor.py``
    (logsumexp of ``net.forward_threshold``); percentile = 90 from
    ``configs/postprocessors/ash.yml`` (fixed, no OOD-based sweep, as for SCALE).
    """
    def _score(feats):
        shaped = _ash_s_transform(np.asarray(feats, dtype=np.float64), percentile)
        return logsumexp(shaped @ w.T + b, axis=-1)

    score_id_path = os.path.join(path, f'score_id_ash_s_p{percentile}.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        score_id = _score(feature_id_val)
        np.save(score_id_path, score_id)
    score_ood = _score(feature_ood)
    return score_id, score_ood


def _adascale_features(model, images):
    """Pre-logit features via timm's ``forward_features`` + ``forward_head(pre_logits=True)`` (with gradients)."""
    feature_map = model.forward_features(images)
    try:
        features = model.forward_head(feature_map, pre_logits=True)
    except (TypeError, AttributeError) as exc:
        raise TypeError(
            'AdaSCALE requires model.forward_features(x) and '
            'model.forward_head(features, pre_logits=True).'
        ) from exc
    if isinstance(features, (tuple, list)):
        raise TypeError('AdaSCALE received multiple pre-logit feature tensors.')
    if features.ndim != 2:
        features = features.reshape(features.shape[0], -1)
    return features


def _adascale_perturbed_features(model, images, w, b, perturb_ratio,
                                 perturb_magnitude):
    """Features before/after AdaSCALE's input perturbation: the ``perturb_ratio``
    fraction of pixels with the smallest |grad of the predicted logit| moved by
    ``perturb_magnitude * sign(grad)``.
    Ref: ``external/AdaSCALE/openood/postprocessors/adascale_postprocessor.py::postprocess``.
    """
    with torch.enable_grad():
        images = images.detach().requires_grad_(True)
        features = _adascale_features(model, images)
        logits = torch.nn.functional.linear(features, w, b)
        labels = logits.detach().argmax(dim=1)
        selected = logits.gather(1, labels[:, None]).sum()
        grad = torch.autograd.grad(selected, images, only_inputs=True)[0]

    flat_grad = grad.detach().abs().flatten(1)
    n_pixels = int(flat_grad.shape[1] * perturb_ratio)
    mask = torch.zeros_like(flat_grad)
    if n_pixels > 0:
        indices = torch.topk(flat_grad, n_pixels, dim=1, largest=False).indices
        mask.scatter_(1, indices, 1)
    mask = mask.view_as(images)
    perturbed = images.detach() + grad.detach().sign() * mask * perturb_magnitude
    with torch.no_grad():
        features_perturbed = _adascale_features(model, perturbed)
    return features.detach(), features_perturbed


def _adascale_topk_sum(values, ranking, fraction_percent):
    """Sum of ``values`` at the top ``fraction_percent`` % coordinates of ``ranking``."""
    k = max(1, int(ranking.shape[1] * fraction_percent / 100.0))
    indices = torch.topk(ranking, k=k, dim=1).indices
    return torch.gather(values, 1, indices).sum(dim=1)


def _adascale_calibration_stat(features, features_perturbed, feature_shift,
                               k1, k2, lmbda):
    """C_o over the top-k2 % + lambda * Q over the top-k1 % activations
    (``AdaScalePostprocessor.set_hyperparam``, adascale_postprocessor.py:116-134).
    """
    correction = _adascale_topk_sum(
        torch.relu(features_perturbed), features, k2)
    shift = _adascale_topk_sum(feature_shift, features, k1)
    return correction + lmbda * shift


def _adascale_query_stat(features, features_perturbed, feature_shift,
                         k1, k2, lmbda):
    """Same statistic as _adascale_calibration_stat, for the ECDF lookup.

    The authors' ``get_percentile`` (adascale_postprocessor.py:69-82) uses k1/k2
    the other way round, because erratum commit 61e23f8 swapped them only in
    ``set_hyperparam``. The pre-erratum code (ed8bd2c, which produced the
    published numbers) and ``external/OpenOOD/.../adascale_postprocessor.py``
    are consistent, as here.
    """
    correction = _adascale_topk_sum(
        torch.relu(features_perturbed), features, k2)
    shift = _adascale_topk_sum(feature_shift, features, k1)
    return correction + lmbda * shift


def _adascale_percentiles(query_stat, sorted_calibration, min_percentile,
                          max_percentile):
    """p_min + (1 - ECDF(stat)) (p_max - p_min), right-continuous ECDF (statsmodels convention)."""
    cdf = torch.searchsorted(sorted_calibration, query_stat, right=True)
    cdf = cdf.to(query_stat.dtype) / sorted_calibration.numel()
    return min_percentile + (1.0 - cdf) * (max_percentile - min_percentile)


def _adascale_scale(features, percentiles):
    """Per-sample SCALE factor sum(relu x) / sum(top-k relu x) with adaptive k. Ref: ``external/AdaSCALE/openood/networks/adascale_net.py::ada_scale``."""
    positive = torch.relu(features)
    n = positive.shape[1]
    ks = n - torch.round(n * percentiles / 100.0).to(torch.long)
    ks = ks.clamp_(min=1, max=n)
    max_k = int(ks.max().item())
    values = torch.topk(positive, max_k, dim=1).values
    mask = torch.arange(max_k, device=features.device)[None, :] < ks[:, None]
    topk_sums = (values * mask).sum(dim=1, keepdim=True)
    return positive.sum(dim=1, keepdim=True) / topk_sums


# In-process store of AdaSCALE's percentile-independent passes (see evaluate_AdaSCALE).
_ADASCALE_MEMO = {}


def evaluate_AdaSCALE(model, dataset_val, dataset_ood, w, b, path,
                      variant='A', min_percentile=75, max_percentile=85,
                      k1=1, k2=5, lmbda=10, perturb_ratio=0.05,
                      perturb_magnitude=0.5, num_calibration_samples=5000,
                      batch_size=64, n_workers=8, seed=0):
    """AdaSCALE (Regmi, 2025): SCALE with a per-sample percentile set by
    perturbation sensitivity.

    Ref: ``external/AdaSCALE/openood/postprocessors/adascale_postprocessor.py``
    + ``openood/networks/adascale_net.py``. ``num_calibration_samples`` ID-val
    images build the ECDF; each image's percentile lies in
    [min_percentile, max_percentile]. Variant 'A' scales features by
    exp(scale), 'L' scales logits by scale^2. Defaults from
    ``configs/postprocessors/adascale_a.yml``; its percentile_list is the val-tuned
    sweep (evaluate.py TUNING_GRIDS). No caches: ``path`` is unused (kept for the
    common signature); a sweep reuses the gradient passes in memory.
    """
    variant = variant.upper()
    if variant not in ('A', 'L'):
        raise ValueError("AdaSCALE variant must be 'A' or 'L'.")
    if not (0 < min_percentile <= max_percentile < 100):
        raise ValueError('AdaSCALE percentiles must satisfy 0 < min <= max < 100.')
    if len(dataset_val) == 0:
        raise ValueError('AdaSCALE needs a non-empty ID validation set.')

    if w is None or b is None:
        raise ValueError('AdaSCALE requires a linear classifier weight and bias.')
    try:
        parameter = next(model.parameters())
    except StopIteration:
        parameter = torch.empty((), device=(
            'cuda' if torch.cuda.is_available() else 'cpu'))
    device, dtype = parameter.device, parameter.dtype
    w_t = torch.as_tensor(w, device=device, dtype=dtype)
    b_t = torch.as_tensor(b, device=device, dtype=dtype)

    # Nothing is written to disk. The gradient pass (features + query statistic) and the
    # calibration ECDF do not depend on the percentiles, so they are kept in memory
    # (_ADASCALE_MEMO, current model only) and every [min, max] percentile pair of a
    # val-tuned sweep is scored from them without another pass.
    key = (getattr(model, 'model_name', id(model)), variant, k1, k2, lmbda, perturb_ratio,
           perturb_magnitude, num_calibration_samples, seed)
    if _ADASCALE_MEMO.get('key') != key:
        _ADASCALE_MEMO.clear()
        _ADASCALE_MEMO['key'] = key

    loader_kwargs = dict(batch_size=batch_size, shuffle=False,
                         num_workers=n_workers, pin_memory=device.type == 'cuda')
    if n_workers > 0:
        loader_kwargs['persistent_workers'] = True

    calib_key = ('calibration', len(dataset_val))
    if calib_key not in _ADASCALE_MEMO:
        n_calibration = min(num_calibration_samples, len(dataset_val))
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(dataset_val), generator=generator)[:n_calibration]
        # Sorting changes only processing order, not the empirical distribution,
        # and avoids random disk seeks for ImageFolder datasets.
        subset = torch.utils.data.Subset(dataset_val, indices.sort().values.tolist())
        loader = torch.utils.data.DataLoader(subset, **loader_kwargs)
        stats = []
        for images, _ in tqdm(loader, desc=f'[AdaSCALE-{variant}] calibration'):
            images = images.to(device, non_blocking=True)
            features, features_perturbed = _adascale_perturbed_features(
                model, images, w_t, b_t, perturb_ratio, perturb_magnitude)
            feature_shift = (features - features_perturbed).abs()
            stat = _adascale_calibration_stat(
                features, features_perturbed, feature_shift, k1, k2, lmbda)
            stats.append(stat.cpu().numpy())
        _ADASCALE_MEMO[calib_key] = np.sort(np.concatenate(stats))
    sorted_calibration = torch.as_tensor(_ADASCALE_MEMO[calib_key], device=device, dtype=dtype)

    def _features_and_query(dataset):
        """Pre-logit features and query statistic of every image (one gradient pass)."""
        k = ('pass', getattr(dataset, '__name__', type(dataset).__name__), len(dataset))
        if k not in _ADASCALE_MEMO:
            loader = torch.utils.data.DataLoader(dataset, **loader_kwargs)
            feats, query = [], []
            for images, _ in tqdm(loader, desc=f'[AdaSCALE-{variant}] perturbation pass'):
                images = images.to(device, non_blocking=True)
                features, features_perturbed = _adascale_perturbed_features(
                    model, images, w_t, b_t, perturb_ratio, perturb_magnitude)
                feature_shift = (features - features_perturbed).abs()
                query.append(_adascale_query_stat(
                    features, features_perturbed, feature_shift, k1, k2, lmbda).cpu().numpy())
                feats.append(features.detach().cpu().numpy())
            _ADASCALE_MEMO[k] = (np.concatenate(feats), np.concatenate(query))
        return _ADASCALE_MEMO[k]

    def _score(feats, query, chunk=4096):
        scores = []
        for s in range(0, len(feats), chunk):
            features = torch.as_tensor(feats[s:s + chunk], device=device, dtype=dtype)
            q = torch.as_tensor(query[s:s + chunk], device=device, dtype=dtype)
            percentiles = _adascale_percentiles(
                q, sorted_calibration, min_percentile, max_percentile)
            scale = _adascale_scale(features, percentiles)
            if variant == 'A':
                shaped_logits = torch.nn.functional.linear(
                    features * torch.exp(scale), w_t, b_t)
            else:
                shaped_logits = torch.nn.functional.linear(features, w_t, b_t)
                shaped_logits = shaped_logits * scale.square()
            scores.append(torch.logsumexp(shaped_logits, dim=1).cpu().numpy())
        return np.concatenate(scores)

    return _score(*_features_and_query(dataset_val)), _score(*_features_and_query(dataset_ood))


# ── Feature-space methods (non-Mahalanobis) ───────────────────────────────────

def evaluate_KNN(feature_id_train, feature_id_val, feature_ood, path, K=1000):
    """KNN (Sun et al., ICML 2022): negative distance to the K-th nearest
    L2-normalised training feature, on the full train set. K is fixed per ID set
    (evaluate.py: ImageNet-1K K = 1000, the paper's ImageNet setting; ImageNet-LT
    K = 50, OpenOOD's default), never selected on held-out data.
    Ref: ``external/OpenOOD/openood/postprocessors/knn_postprocessor.py``.
    """
    import faiss

    def prepos_feat(x, chunk=100000):
        """Row-wise L2 normalisation in float64, then float32 (as before), chunked so no
        full-size float64 temporary is allocated. Row-wise, so chunking is bit-identical."""
        out = np.empty((len(x), x.shape[1]), dtype=np.float32)
        for s in range(0, len(x), chunk):
            c = np.asarray(x[s:s + chunk], dtype=np.float64)
            out[s:s + chunk] = c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-10)
        return out

    # The flat index is just the normalised train features (~4 GB per model), so it is
    # rebuilt in memory each call instead of being cached as trained.index (seconds).
    print('Building KNN index in memory...')
    index = faiss.IndexFlatL2(feature_id_train.shape[1])
    for s in range(0, len(feature_id_train), 200000):
        index.add(prepos_feat(feature_id_train[s:s + 200000]))
    # K = 1000 keeps the original cache name.
    scores_path = os.path.join(path, 'scores_id_knn.npy' if K == 1000
                               else f'scores_id_knn_k{K}.npy')
    if os.path.exists(scores_path):
        score_id = np.load(scores_path)
    else:
        D, _ = index.search(prepos_feat(feature_id_val), K)
        score_id = -D[:, -1]
        np.save(scores_path, score_id)
    D, _ = index.search(prepos_feat(feature_ood), K)
    score_ood = -D[:, -1]
    return score_id, score_ood


def _chunked_gram(feats, shift, chunk=100000):
    """(feats - shift)^T (feats - shift), accumulated in float64 chunks."""
    D = feats.shape[1]
    G = np.zeros((D, D), dtype=np.float64)
    for s in range(0, feats.shape[0], chunk):
        x = feats[s:s + chunk] - shift
        G += x.T @ x
    return G


def vim_default_dim(feat_dim):
    """Principal-space dimension rule of ``external/vim/benchmark.py`` (lines 230-235)."""
    if feat_dim >= 2048:
        return 1000
    if feat_dim >= 768:
        return 512
    return feat_dim // 2


def evaluate_ViM(feature_id_train, feature_id_val, feature_ood, w, b, path,
                 dim=None, chunk=100000):
    """ViM (Wang et al., CVPR 2022): energy minus alpha-scaled residual norm.

        u = -pinv(W) b,  NS = Cov(f_train - u) eigenvectors beyond the top ``dim``
        alpha = mean_train max-logit / mean_train ||(f - u) NS||
        S(x)  = logsumexp(W f + b) - alpha ||(f(x) - u) NS||

    Ref: ``external/vim/benchmark.py``, 'ViM' block (lines 227-267). ``dim``
    defaults to vim_default_dim (OpenOOD uses 256). ``eigh`` replaces ``eig``
    (symmetric matrix, same subspace).
    """
    D = feature_id_train.shape[1]
    if dim is None:
        dim = vim_default_dim(D)
    w = np.asarray(w, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    fit_path = os.path.join(path, f'vim_d{dim}_fit.npz')
    if os.path.exists(fit_path):
        blob = np.load(fit_path)
        u, NS, alpha = blob['u'], blob['NS'], float(blob['alpha'])
        print(f'[ViM] Loaded fit (dim={dim}, alpha={alpha:.4f}) from {fit_path}')
    else:
        u = -np.matmul(np.linalg.pinv(w), b)
        N = feature_id_train.shape[0]
        # EmpiricalCovariance(assume_centered=True).fit(f - u) == G / N
        cov = _chunked_gram(feature_id_train, u, chunk) / N
        eig_vals, eigen_vectors = np.linalg.eigh(cov)
        NS = np.ascontiguousarray(
            (eigen_vectors.T[np.argsort(eig_vals * -1)[dim:]]).T)
        max_logit_sum, vlogit_sum = 0.0, 0.0
        for s in range(0, N, chunk):
            f = feature_id_train[s:s + chunk]
            max_logit_sum += (f @ w.T + b).max(axis=-1).sum()
            vlogit_sum += np.linalg.norm((f - u) @ NS, axis=-1).sum()
        alpha = max_logit_sum / vlogit_sum
        print(f'[ViM] dim={dim}, alpha={alpha:.4f}')
        np.savez(fit_path, u=u, NS=NS, alpha=alpha)

    def _score(feats):
        energy = logsumexp(feats @ w.T + b, axis=-1)
        vlogit = np.linalg.norm((feats - u) @ NS, axis=-1) * alpha
        return -vlogit + energy

    score_id_path = os.path.join(path, f'score_id_vim_d{dim}.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        score_id = _score(feature_id_val)
        np.save(score_id_path, score_id)
    return score_id, _score(feature_ood)


def neco_arch_type(model_name):
    """Map a model name onto the ``model_architecture_type`` switch of
    ``external/neco/ood_methods.py::neco``; unlisted backbones take 'vit'.
    """
    name = model_name.lower()
    if 'deit' in name:
        return 'deit'
    if 'swin' in name:
        return 'swin'
    if 'resnet' in name or name.startswith('rn50'):
        return 'resnet'
    return 'vit'


def evaluate_NECO(feature_id_train, feature_id_val, feature_ood,
                  logits_id_val, logits_ood, path, neco_dim=100,
                  arch='vit', chunk=100000):
    """NECO (Ammar et al., ICLR 2024): ||PCA_d(z(x))|| / ||z(x)|| * max logit,
    z = StandardScaler(f), PCA fitted on the scaled train features.

    Ref: ``external/neco/ood_methods.py::neco`` (lines 225-285), including its
    switches: raw-feature denominator for 'deit'/'swin', no max-logit factor
    for 'resnet'. neco_dim = 100 is the released ``--neco_dim`` default. The
    full-rank sklearn PCA is computed as ``eigh`` of the scaled covariance
    (the projection norm depends only on the leading subspace).
    """
    tag = f'neco_d{neco_dim}'
    fit_path = os.path.join(path, f'{tag}_fit.npz')
    if os.path.exists(fit_path):
        blob = np.load(fit_path)
        ss_mean, ss_scale = blob['ss_mean'], blob['ss_scale']
        pca_mean, comps = blob['pca_mean'], blob['comps']
        print(f'[NECO] Loaded fit from {fit_path}')
    else:
        N = feature_id_train.shape[0]
        # StandardScaler: population std, zero-variance features left unscaled.
        ss_mean = feature_id_train.mean(axis=0)
        var = np.zeros_like(ss_mean)
        for s in range(0, N, chunk):
            var += ((feature_id_train[s:s + chunk] - ss_mean) ** 2).sum(axis=0)
        ss_scale = np.sqrt(var / N)
        ss_scale[ss_scale == 0.0] = 1.0
        # PCA on the scaled train set (its mean is ~0, kept for exactness).
        pca_mean = np.zeros_like(ss_mean)
        for s in range(0, N, chunk):
            pca_mean += ((feature_id_train[s:s + chunk] - ss_mean) / ss_scale).sum(axis=0)
        pca_mean /= N
        G = np.zeros((len(ss_mean), len(ss_mean)), dtype=np.float64)
        for s in range(0, N, chunk):
            z = (feature_id_train[s:s + chunk] - ss_mean) / ss_scale - pca_mean
            G += z.T @ z
        eig_vals, eig_vecs = np.linalg.eigh(G)
        comps = np.ascontiguousarray(eig_vecs[:, np.argsort(-eig_vals)[:neco_dim]])
        np.savez(fit_path, ss_mean=ss_mean, ss_scale=ss_scale,
                 pca_mean=pca_mean, comps=comps)

    def _score(feats, logits):
        z = (feats - ss_mean) / ss_scale
        reduced = np.linalg.norm((z - pca_mean) @ comps, axis=-1)
        complete = feats if arch in ('deit', 'swin') else z
        score = reduced / np.linalg.norm(complete, axis=-1)
        if arch != 'resnet':
            score = score * logits.max(axis=-1)
        return score

    score_id_path = os.path.join(path, f'score_id_{tag}_{arch}.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        score_id = _score(feature_id_val, logits_id_val)
        np.save(score_id_path, score_id)
    return score_id, _score(feature_ood, logits_ood)


def evaluate_NCI(feature_id_train, feature_id_val, feature_ood,
                 logits_id_val, logits_ood, w, path, alpha=1e-4):
    """NCI (Liu & Qin, CVPR 2025):
    <w_c, f - mu> / ||f - mu|| + alpha ||f||_1, c = argmax logits, mu = train mean.
    Ref: ``external/NCI-OOD/openood/postprocessors/nci_postprocessor.py``
    (``NCIPostprocessor.postprocess``); alpha = 1e-4 from ``configs/postprocessors/nci.yml``.
    """
    w = np.asarray(w, dtype=np.float64)
    mean_path = os.path.join(path, 'nci_train_mean.npy')
    if os.path.exists(mean_path):
        train_mean = np.load(mean_path)
    else:
        train_mean = feature_id_train.mean(axis=0)
        np.save(mean_path, train_mean)

    def _score(feats, logits):
        pred = logits.argmax(axis=1)
        centred = feats - train_mean
        proj = np.sum(w[pred] * centred, axis=1) / np.linalg.norm(centred, axis=1)
        return proj + alpha * np.abs(feats).sum(axis=1)

    return _score(feature_id_val, logits_id_val), _score(feature_ood, logits_ood)


def evaluate_fDBD(feature_id_train, feature_id_val, feature_ood,
                  logits_id_val, logits_ood, w, path, distance_as_normalizer=True,
                  chunk=10000):
    """fDBD (Liu & Qin, ICML 2024): mean feature-space distance to the decision
    boundaries between the predicted class c^ and every other class, divided by
    the distance to the train feature mean:

        S(x) = 1/||f - mu|| * 1/(C-1) sum_{c != c^} |l_c^(x) - l_c(x)| / ||w_c^ - w_c||

    Ref: ``external/OpenOOD/openood/postprocessors/fdbd_postprocessor.py``.
    ``distance_as_normalizer=False`` divides by ||f|| instead of ||f - mu|| (OpenOOD's
    validation-selected alternative; ``configs/postprocessors/fdbd.yml`` default True,
    sweep [True, False]). The 1/(C-1) factor (absent in OpenOOD) is a constant and
    does not change rankings.
    """
    w = np.asarray(w, dtype=np.float64)
    C = w.shape[0]
    mean_path = os.path.join(path, 'fdbd_train_mean.npy')
    if os.path.exists(mean_path):
        train_mean = np.load(mean_path)
    else:
        train_mean = feature_id_train.mean(axis=0)
        np.save(mean_path, train_mean)

    # denom[p, c] = ||w_p - w_c||, diagonal set to 1 (its numerator is 0).
    sq = np.sum(w ** 2, axis=1)
    denom = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (w @ w.T), 0.0))
    np.fill_diagonal(denom, 1.0)

    def _score(feats, logits):
        out = np.empty(len(feats), dtype=np.float64)
        for s in range(0, len(feats), chunk):
            l = logits[s:s + chunk]
            pred = l.argmax(axis=1)
            gap = np.abs(l - l[np.arange(len(l)), pred][:, None])
            boundary = np.sum(gap / denom[pred], axis=1) / (C - 1)
            centre = train_mean if distance_as_normalizer else 0.0
            out[s:s + chunk] = boundary / np.linalg.norm(feats[s:s + chunk] - centre, axis=1)
        return out

    return _score(feature_id_val, logits_id_val), _score(feature_ood, logits_ood)


def evaluate_NNGuide(feature_id_train, logits_id_train,
                     feature_id_val, logits_id_val,
                     feature_ood, logits_ood, path, k=10, bank_ratio=0.01, seed=0):
    """NNGuide (Park et al., ICCV 2023): energy times the mean of the k largest
    inner products with an energy-scaled bank of L2-normalised train features.

    Ref: ``external/nnguide/ood_detectors/nnguide.py`` (``NNGuideOODDetector``)
    + ``ood_detectors/assets.py::knn_score``; features normalised as in
    ``model_engines/assets.py:20``. Defaults: k = 10
    (``configs/detector/nnguide.yaml``) and a 1 % shuffled bank
    (``dataloaders/factory.py::subsample``); ``bank_ratio=1.0`` uses all of train.
    """
    normalizer = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-10)

    tag = f'k{k}_b{bank_ratio:g}' + (f'_s{seed}' if bank_ratio < 1.0 else '')
    index_path = os.path.join(path, f'nnguide_bank_{tag}.index')
    if os.path.exists(index_path):
        import faiss
        index = faiss.read_index(index_path)
        print(f'[NNGuide] Loaded guidance bank ({index.ntotal} vectors) from '
              f'{index_path}')
    else:
        N = feature_id_train.shape[0]
        if bank_ratio < 1.0:
            # dataloaders/factory.py::subsample -- shuffled indices, first n kept
            rng = np.random.RandomState(seed)
            idxes = np.arange(N)
            rng.shuffle(idxes)
            sel = np.sort(idxes[:int(N * bank_ratio)])
            print(f'[NNGuide] Guidance bank = {len(sel)} / {N} train samples '
                  f'(bankset_ratio={bank_ratio}, seed={seed}).')
        else:
            sel = slice(None)
            print(f'[NNGuide] Guidance bank = all {N} train samples.')
        if callable(logits_id_train):    # evaluate.py passes the lazily rebuilt train logits
            logits_id_train = logits_id_train()
        confs_train = logsumexp(logits_id_train[sel], axis=-1)
        bank = normalizer(feature_id_train[sel]) * confs_train[:, None]
        bank = np.ascontiguousarray(bank.astype(np.float32))
        import faiss
        index = faiss.IndexFlatIP(bank.shape[1])
        index.add(bank)
        faiss.write_index(index, index_path)
        del bank

    def _score(feats, logits):
        # knn_score(..., min=False) -> mean of the k retrieved inner products
        q = np.ascontiguousarray(normalizer(feats).astype(np.float32))
        D, _ = index.search(q, k)
        guidances = D.mean(axis=1)
        confs = logsumexp(logits, axis=-1)
        return guidances * confs

    score_id_path = os.path.join(path, f'score_id_nnguide_{tag}.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        score_id = _score(feature_id_val, logits_id_val)
        np.save(score_id_path, score_id)
    score_ood = _score(feature_ood, logits_ood)
    return score_id, score_ood


def _kpca_rff_map(x, w, u, M, chunk=100000):
    """Random-Fourier-feature map sqrt(2/M) cos(x W^T + u), applied in chunks."""
    out = np.empty((x.shape[0], M), dtype=np.float64)
    scale = np.sqrt(2.0 / M)
    for s in range(0, x.shape[0], chunk):
        e = min(s + chunk, x.shape[0])
        out[s:e] = scale * np.cos(x[s:e].dot(w.T) + u[np.newaxis, :])
    return out


def evaluate_KPCA(feature_id_train, feature_id_val, feature_ood, path,
                  method='CoP', exp_var_ratio=0.99, gamma=3.0, M=4096,
                  seed=0, chunk=100000):
    """Kernel-PCA reconstruction error (Fang et al., NeurIPS 2024), negated.

    Ref: ``external/ood-kernel-pca/CoP_CoRP_ImgNet.py`` (lines 87-149):
    cosine map z/||z||, (CoRP) RFF map of a Gaussian kernel, centre on the
    train mean, keep the q leading components reaching ``exp_var_ratio``,
    score = -||phi - U_q U_q^T phi||. Defaults from ``run_detection.sh``:
    CoP 0.99; CoRP 0.5 / gamma 3 / M 4096.
    """
    assert method in ('CoP', 'CoRP')
    normalizer = lambda x: x / (np.linalg.norm(x, ord=2, axis=-1, keepdims=True) + 1e-10)

    tag = (f'{method}_r{exp_var_ratio}' +
           (f'_g{gamma}_M{M}_s{seed}' if method == 'CoRP' else ''))
    basis_path = os.path.join(path, f'kpca_{tag}_basis.npz')

    ftest = np.ascontiguousarray(normalizer(feature_id_val))
    food = np.ascontiguousarray(normalizer(feature_ood))

    if os.path.exists(basis_path):
        blob = np.load(basis_path)
        u_q, mu = blob['u_q'], blob['mu']
        w = blob['w'] if method == 'CoRP' else None
        u_rff = blob['u_rff'] if method == 'CoRP' else None
        print(f'[KPCA/{method}] Loaded cached basis (q={u_q.shape[1]}) from {basis_path}')
    else:
        w = u_rff = None
        N = feature_id_train.shape[0]
        if method == 'CoRP':
            rng = np.random.RandomState(seed)
            m = feature_id_train.shape[1]
            # M i.i.d. samples from p(w) for the Gaussian kernel with variance gamma
            w = np.sqrt(2 * gamma) * rng.normal(size=(M, m))
            u_rff = 2 * np.pi * rng.rand(M)
            print(f'[KPCA/CoRP] RFF map: gamma={gamma}, M={M}, seed={seed}')
        D = M if method == 'CoRP' else feature_id_train.shape[1]

        def _mapped_chunk(s, e):
            """Phi(z) for train rows [s:e), never materialised for the full set
            (1.28M x 4096 would be ~42 GB in float64)."""
            f = np.ascontiguousarray(normalizer(feature_id_train[s:e]))
            if method == 'CoRP':
                f = _kpca_rff_map(f, w, u_rff, M, chunk)
            return f

        # Pass 1: training mean of the mapped features.
        acc = np.zeros(D, dtype=np.float64)
        for s in tqdm(range(0, N, chunk), desc=f'[KPCA/{method}] mean'):
            acc += _mapped_chunk(s, min(s + chunk, N)).sum(axis=0)
        mu = acc / N

        # Pass 2: scatter matrix of the centred mapped features.
        print(f'[KPCA/{method}] Running linear PCA in the mapped space '
              f'(N={N}, D={D})...')
        K = np.zeros((D, D), dtype=np.float64)
        for s in tqdm(range(0, N, chunk), desc=f'[KPCA/{method}] scatter'):
            fc = _mapped_chunk(s, min(s + chunk, N))
            fc -= mu
            K += fc.T.dot(fc)
        del fc
        u_full, s_vals, _ = np.linalg.svd(K)

        q, s_accuml = -1, np.zeros(D)
        total = s_vals.sum()
        for i in range(D):
            s_accuml[i] = s_vals[:i].sum() / total
            if i > 0 and q < 0:
                if s_accuml[i - 1] < exp_var_ratio and s_accuml[i] >= exp_var_ratio:
                    q = i
        if q < 0:
            # The reference code leaves q at -1 when the cumulative ratio never
            # crosses exp_var_ratio and then slices u_full[:, :q], i.e. keeps
            # D-1 components. Reproduced here so behaviour matches exactly.
            q = D - 1
            print(f'[KPCA/{method}] WARNING: cumulative explained variance never '
                  f'reaches {exp_var_ratio}; falling back to q = D - 1 = {q} '
                  f'(reference behaviour).')
        print(f'[KPCA/{method}] explained variance ratio = {exp_var_ratio}, '
              f'reduction dimension q = {q}')
        u_q = u_full[:, :q]
        del K, u_full

        blob = {'u_q': u_q, 'mu': mu}
        if method == 'CoRP':
            blob['w'], blob['u_rff'] = w, u_rff
        np.savez(basis_path, **blob)

    def _score(f):
        if method == 'CoRP':
            f = _kpca_rff_map(f, w, u_rff, M, chunk)
        f = f - mu
        recon = f.dot(u_q).dot(u_q.T)
        return -np.linalg.norm(f - recon, ord=2, axis=1)

    score_id_path = os.path.join(path, f'score_id_kpca_{tag}.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        score_id = _score(ftest)
        np.save(score_id_path, score_id)
    score_ood = _score(food)
    return score_id, score_ood


# ── Mahalanobis-based methods ─────────────────────────────────────────────────

def evaluate_Mahalanobis(feature_id_train, feature_id_val, feature_ood, train_labels, path):
    """Mahalanobis (Lee et al., NeurIPS 2018): -min_c squared Mahalanobis distance
    with class means and a tied EmpiricalCovariance fitted on train features.
    Ref: ``external/vim/benchmark.py``, 'Mahalanobis' block (lines 318-355).
    """
    mean_path = os.path.join(path, 'mean.npy')
    prec_path = os.path.join(path, 'prec.npy')
    if os.path.exists(mean_path) and os.path.exists(prec_path):
        mean = np.load(mean_path)
        prec = np.load(prec_path)
    else:
        print('Computing classwise means...')
        train_means, centered = [], []
        for i in tqdm(range(int(train_labels.max()) + 1)):
            fs = feature_id_train[train_labels == i]
            m  = fs.mean(axis=0)
            train_means.append(m)
            centered.extend(fs - m)
        ec = EmpiricalCovariance(assume_centered=True)
        ec.fit(np.array(centered).astype(np.float64))
        mean = np.array(train_means)
        prec = ec.precision_
        np.save(mean_path, mean)
        np.save(prec_path, prec)
    mean_t = torch.from_numpy(mean).cuda().double()
    prec_t = torch.from_numpy(prec).cuda().double()
    score_id_path = os.path.join(path, 'maha_id_scores.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        score_id = -np.array([(((f - mean_t) @ prec_t) * (f - mean_t)).sum(-1).min().cpu().item()
                               for f in tqdm(torch.from_numpy(feature_id_val).cuda().double())])
        np.save(score_id_path, score_id)
    score_ood = -np.array([(((f - mean_t) @ prec_t) * (f - mean_t)).sum(-1).min().cpu().item()
                            for f in tqdm(torch.from_numpy(feature_ood).cuda().double())])
    return score_id, score_ood


def evaluate_Mahalanobis_norm(feature_id_train, feature_id_val, feature_ood, train_labels, path):
    """Mahalanobis++ (Mueller & Hein, ICML 2025): evaluate_Mahalanobis on
    L2-normalised features (train, ID and OOD). Fit/score code as in
    ``external/vim/benchmark.py`` 'Mahalanobis' block (lines 318-355).
    """
    feature_id_val = feature_id_val / np.linalg.norm(feature_id_val, axis=-1, keepdims=True)
    feature_ood    = feature_ood    / np.linalg.norm(feature_ood,    axis=-1, keepdims=True)
    mean_path = os.path.join(path, 'mean_norm.npy')
    prec_path = os.path.join(path, 'prec_norm.npy')
    if os.path.exists(mean_path) and os.path.exists(prec_path):
        mean = np.load(mean_path)
        prec = np.load(prec_path)
    else:
        print('Computing classwise means (norm)...')
        feature_id_train = feature_id_train / np.linalg.norm(feature_id_train, axis=-1, keepdims=True)
        train_means, centered = [], []
        for i in tqdm(range(int(train_labels.max()) + 1)):
            fs = feature_id_train[train_labels == i]
            m  = fs.mean(axis=0)
            train_means.append(m)
            centered.extend(fs - m)
        ec = EmpiricalCovariance(assume_centered=True)
        ec.fit(np.array(centered).astype(np.float64))
        mean = np.array(train_means)
        prec = ec.precision_
        np.save(mean_path, mean)
        np.save(prec_path, prec)
    mean_t = torch.from_numpy(mean).cuda().double()
    prec_t = torch.from_numpy(prec).cuda().double()
    score_id_path = os.path.join(path, 'maha_id_scores_norm.npy')
    if os.path.exists(score_id_path):
        score_id = np.load(score_id_path)
    else:
        score_id = -np.array([(((f - mean_t) @ prec_t) * (f - mean_t)).sum(-1).min().cpu().item()
                               for f in tqdm(torch.from_numpy(feature_id_val).cuda().double())])
        np.save(score_id_path, score_id)
    score_ood = -np.array([(((f - mean_t) @ prec_t) * (f - mean_t)).sum(-1).min().cpu().item()
                            for f in tqdm(torch.from_numpy(feature_ood).cuda().double())])
    return score_id, score_ood


def _rel_maha_scores(feature_val, mean_t, prec_t, mean_global, prec_global,
                     score_id_class_path, score_id_rel_path):
    """Cached ID-val Relative-Mahalanobis scores: class score minus global-Gaussian score."""
    if os.path.exists(score_id_rel_path):
        return np.load(score_id_rel_path)
    if os.path.exists(score_id_class_path):
        score_id_c = np.load(score_id_class_path)
    else:
        score_id_c = -np.array([(((f - mean_t) @ prec_t) * (f - mean_t)).sum(-1).min().cpu().item()
                                 for f in tqdm(torch.from_numpy(feature_val).cuda().double())])
        np.save(score_id_class_path, score_id_c)
    score_id_g = -np.array([(((f - mean_global) @ prec_global) * (f - mean_global)).sum()
                             for f in tqdm(feature_val)])
    score_id = score_id_c - score_id_g
    np.save(score_id_rel_path, score_id)
    return score_id


def evaluate_Relative_Mahalanobis(feature_id_train, feature_id_val, feature_ood, train_labels, path):
    """Relative Mahalanobis (Ren et al., 2021, arXiv:2106.09022):
    max_c [-d_c(x) + d_0(x)], d_0 the distance under one global Gaussian.
    Ref: ``external/OpenOOD/openood/postprocessors/rmds_postprocessor.py``
    (``RMDSPostprocessor.setup`` / ``postprocess``).
    """
    mean_path = os.path.join(path, 'mean.npy')
    prec_path = os.path.join(path, 'prec.npy')
    if os.path.exists(mean_path) and os.path.exists(prec_path):
        mean = np.load(mean_path)
        prec = np.load(prec_path)
    else:
        print('Computing classwise means...')
        train_means, centered = [], []
        for i in tqdm(range(int(train_labels.max()) + 1)):
            fs = feature_id_train[train_labels == i]
            m  = fs.mean(axis=0)
            train_means.append(m)
            centered.extend(fs - m)
        ec = EmpiricalCovariance(assume_centered=True)
        ec.fit(np.array(centered).astype(np.float64))
        mean = np.array(train_means)
        prec = ec.precision_
        np.save(mean_path, mean)
        np.save(prec_path, prec)
    mean_g_path = os.path.join(path, 'mean-global.npy')
    prec_g_path = os.path.join(path, 'prec-global.npy')
    if os.path.exists(mean_g_path) and os.path.exists(prec_g_path):
        mean_global = np.load(mean_g_path)
        prec_global = np.load(prec_g_path)
    else:
        mg = feature_id_train.mean(axis=0)
        ec_g = EmpiricalCovariance(assume_centered=True)
        ec_g.fit((feature_id_train - mg).astype(np.float64))
        mean_global = mg
        prec_global = ec_g.precision_
        np.save(mean_g_path, mean_global)
        np.save(prec_g_path, prec_global)
    mean_t = torch.from_numpy(mean).cuda().double()
    prec_t = torch.from_numpy(prec).cuda().double()
    score_id = _rel_maha_scores(feature_id_val, mean_t, prec_t, mean_global, prec_global,
                                os.path.join(path, 'maha_id_scores.npy'),
                                os.path.join(path, 'rel_maha_id_scores.npy'))
    score_ood_c = -np.array([(((f - mean_t) @ prec_t) * (f - mean_t)).sum(-1).min().cpu().item()
                              for f in tqdm(torch.from_numpy(feature_ood).cuda().double())])
    score_ood_g = -np.array([(((f - mean_global) @ prec_global) * (f - mean_global)).sum()
                              for f in tqdm(feature_ood)])
    return score_id, score_ood_c - score_ood_g


def evaluate_Relative_Mahalanobis_norm(feature_id_train, feature_id_val, feature_ood, train_labels, path):
    """evaluate_Relative_Mahalanobis on L2-normalised features (Mahalanobis++
    normalisation applied to both the class and the global Gaussian).
    """
    feature_id_val = feature_id_val / np.linalg.norm(feature_id_val, axis=-1, keepdims=True)
    feature_ood    = feature_ood    / np.linalg.norm(feature_ood,    axis=-1, keepdims=True)
    mean_path = os.path.join(path, 'mean_norm.npy')
    prec_path = os.path.join(path, 'prec_norm.npy')
    if os.path.exists(mean_path) and os.path.exists(prec_path):
        mean = np.load(mean_path)
        prec = np.load(prec_path)
    else:
        print('Computing classwise means (norm)...')
        feature_id_train = feature_id_train / np.linalg.norm(feature_id_train, axis=-1, keepdims=True)
        train_means, centered = [], []
        for i in tqdm(range(int(train_labels.max()) + 1)):
            fs = feature_id_train[train_labels == i]
            m  = fs.mean(axis=0)
            train_means.append(m)
            centered.extend(fs - m)
        ec = EmpiricalCovariance(assume_centered=True)
        ec.fit(np.array(centered).astype(np.float64))
        mean = np.array(train_means)
        prec = ec.precision_
        np.save(mean_path, mean)
        np.save(prec_path, prec)
    mean_g_path = os.path.join(path, 'mean-global_norm.npy')
    prec_g_path = os.path.join(path, 'prec-global_norm.npy')
    if os.path.exists(mean_g_path) and os.path.exists(prec_g_path):
        mean_global = np.load(mean_g_path)
        prec_global = np.load(prec_g_path)
    else:
        mg = feature_id_train.mean(axis=0)
        ec_g = EmpiricalCovariance(assume_centered=True)
        ec_g.fit((feature_id_train - mg).astype(np.float64))
        mean_global = mg
        prec_global = ec_g.precision_
        np.save(mean_g_path, mean_global)
        np.save(prec_g_path, prec_global)
    mean_t = torch.from_numpy(mean).cuda().double()
    prec_t = torch.from_numpy(prec).cuda().double()
    score_id = _rel_maha_scores(feature_id_val, mean_t, prec_t, mean_global, prec_global,
                                os.path.join(path, 'maha_id_scores_norm.npy'),
                                os.path.join(path, 'rel_maha_id_scores_norm.npy'))
    score_ood_c = -np.array([(((f - mean_t) @ prec_t) * (f - mean_t)).sum(-1).min().cpu().item()
                              for f in tqdm(torch.from_numpy(feature_ood).cuda().double())])
    score_ood_g = -np.array([(((f - mean_global) @ prec_global) * (f - mean_global)).sum()
                              for f in tqdm(feature_ood)])
    return score_id, score_ood_c - score_ood_g


# ── RS-Maha: radially scaled Mahalanobis (Janiak et al., 2025) ────────────────
# DISABLED 2026-11-26: RS-Maha (Maha_radial_norm[_b<beta>]) is commented out because the
# ID split used for the beta-selection proxy is unclear in Janiak et al. (ICML 2026):
#   - Sec. 6.4 computes LID and the S_w slope "on a held-out portion of the ImageNet-1K
#     training features";
#   - App. B estimates LID "on an ID evaluation split (held out from the statistics used to
#     fit Mahalanobis covariances)";
#   - the rebuttal states "the computational cost is incurred once offline on ID validation
#     features, not at OOD evaluation time", i.e. ID validation samples,
# which contradicts both statements of the paper. Our implementation (proxy on 25 x 50k
# disjoint train subsets, LID k=50) is kept below for reference; uncomment to re-enable,
# together with the Maha_radial_norm entries in evaluate.py.

# def radial_scale(feats, beta, eps=1e-12):
#     """phi_beta(z) = z / ||z||^beta (Janiak et al., 2025, arXiv:2510.15202, Eq. 2);
#     beta = 0 is the identity, beta = 1 is L2 normalisation.
#     """
#     norms = np.linalg.norm(feats, axis=-1, keepdims=True).clip(min=eps)
#     return feats / (norms ** beta)
#
#
# def _sw_slope(feats, labels, n_classes=None):
#     """Least-squares slope of log-eigenvalue vs. index of the tied within-class
#     scatter (Janiak et al., 2025, App. B).
#     """
#     if n_classes is None:
#         n_classes = int(labels.max()) + 1
#     x = torch.as_tensor(feats, dtype=torch.float64, device='cuda')
#     y = torch.as_tensor(labels.astype(np.int64), device='cuda')
#     d = x.shape[1]
#     csum = torch.zeros(n_classes, d, dtype=torch.float64, device='cuda')
#     cnt = torch.zeros(n_classes, dtype=torch.float64, device='cuda')
#     csum.index_add_(0, y, x)
#     cnt.index_add_(0, y, torch.ones(len(y), dtype=torch.float64, device='cuda'))
#     mean = csum / cnt.clamp(min=1).unsqueeze(1)
#     # S_w = E[(x - mu_y)(x - mu_y)^T], via the one-pass scatter identity
#     sw = (x.T @ x - (mean * cnt.unsqueeze(1)).T @ mean) / float(len(y))
#     sw = 0.5 * (sw + sw.T)
#     ev = torch.linalg.eigvalsh(sw).cpu().numpy()[::-1]
#     ev = ev[ev > 0]
#     idx = np.arange(1, len(ev) + 1, dtype=np.float64)
#     return float(np.polyfit(idx, np.log(ev), 1)[0])
#
#
# def _lid(feats, ks=(10, 25, 50, 100), eps=1e-12):
#     """Dataset-mean local intrinsic dimensionality (Ma et al., 2018), averaged over
#     ``ks`` (Janiak et al., 2025, App. B).
#     """
#     x = torch.as_tensor(feats, dtype=torch.float32, device='cuda')
#     kmax = max(ks)
#     dists = []
#     for i in range(0, x.shape[0], 2048):
#         d = torch.cdist(x[i:i + 2048], x)
#         r, _ = torch.topk(d, kmax + 1, dim=1, largest=False)
#         dists.append(r[:, 1:])                       # drop self
#     r = torch.cat(dists).double().clamp(min=eps)     # [N, kmax]
#     out = []
#     for k in ks:
#         rk = r[:, k - 1:k]
#         lid = -1.0 / (torch.log(r[:, :k] / rk).mean(dim=1)).clamp(max=-1e-12)
#         out.append(lid[torch.isfinite(lid)].mean().item())
#     return float(np.mean(out))
#
#
# def beta_from_proxy_curve(beta_grid, P):
#     """Interior turning point of the proxy curve P(beta) (Janiak et al., 2025,
#     App. D.4, Eq. 34); falls back to argmax P when the curve is nearly monotone.
#     Returns (beta_hat, P_end, fallback_used).
#     """
#     P = np.asarray(P, dtype=np.float64)
#     beta_grid = np.asarray(beta_grid, dtype=np.float64)
#     p_end = 0.5 * (P[0] + P[-1])
#     dev = np.abs(P[1:-1] - p_end)
#     span = float(P.max() - P.min())
#     if span <= 0 or dev.max() < 0.05 * span:      # nearly monotone -> fallback
#         return float(beta_grid[int(np.argmax(P))]), p_end, True
#     return float(beta_grid[1 + int(np.argmax(dev))]), p_end, False
#
#
# def select_beta_id_only(feature_id_train, train_labels, path, beta_grid=None,
#                         n_geom=50000, lid_ks=(50,), seed=0, tag='maha_radial'):
#     """ID-only beta selection of Janiak et al. (2025, Sec. 6.4, Eq. 6):
#     P(beta) = mean LID * |within-class spectral slope|, then beta_from_proxy_curve.
#     No OOD data. Cached as JSON.
#
#     Since 2026-11-11: the train set is shuffled (seed) and cut into
#     len // n_geom disjoint subsets of exactly ``n_geom`` images (25 x 50k for
#     ImageNet-1K; the < n_geom remainder is unused). P_s(beta) is computed on every
#     subset s and the turning-point rule is applied to the mean curve
#     mean_s P_s(beta). LID uses the paper's fixed k = 50 (App. B).
#     The pre-2026-11-11 protocol (one 20k subsample, LID averaged over
#     k in {10, 25, 50, 100}) is n_geom=20000, lid_ks=(10, 25, 50, 100),
#     n_subsets=1 and is cached as '{tag}_beta_geometry.json'.
#     """
#     import json
#     if beta_grid is None:
#         beta_grid = np.round(np.arange(-2.0, 2.0001, 0.25), 4)   # paper: B in [-2, 2]
#     lid_ks = tuple(lid_ks)
#     legacy = (n_geom == 20000 and lid_ks == (10, 25, 50, 100))
#     suffix = '' if legacy else f'_full{n_geom // 1000}k_k{"-".join(map(str, lid_ks))}'
#     cache = os.path.join(path, f'{tag}_beta_geometry{suffix}.json')
#     if os.path.exists(cache):
#         with open(cache) as f:
#             rec = json.load(f)
#         return rec['beta_star'], rec
#
#     n = len(feature_id_train)
#     rng = np.random.RandomState(seed)
#     if legacy:
#         subsets = [rng.choice(n, size=min(n_geom, n), replace=False)]
#     else:
#         n_sub = max(1, n // n_geom)
#         perm = rng.permutation(n)
#         subsets = [perm[i * n_geom:(i + 1) * n_geom] for i in range(n_sub)]
#
#     lid = np.zeros((len(subsets), len(beta_grid)))
#     slope = np.zeros_like(lid)
#     for s, sel in enumerate(subsets):
#         sel = np.sort(sel)
#         sub, sub_y = feature_id_train[sel], train_labels[sel]
#         for j, b in enumerate(beta_grid):
#             z = radial_scale(sub, b)
#             lid[s, j] = _lid(z, ks=lid_ks)
#             slope[s, j] = _sw_slope(z, sub_y)
#         P_s = lid[s] * np.abs(slope[s])
#         b_s = beta_from_proxy_curve(beta_grid, P_s)[0]
#         print(f'[radial] subset {s + 1}/{len(subsets)} (n={len(sel)}): beta*_s={b_s:+.2f}  '
#               f'P=' + ' '.join(f'{p:.4f}' for p in P_s), flush=True)
#
#     product = lid * np.abs(slope)                     # [n_subsets, n_beta]
#     P = product.mean(axis=0)
#     beta_hat, p_end, fallback = beta_from_proxy_curve(beta_grid, P)
#     rec = {'protocol': ('legacy: 1 x 20k subsample, LID k-avg {10,25,50,100}' if legacy else
#                         f'{len(subsets)} disjoint x {n_geom} subsets of the shuffled train set '
#                         f'(seed {seed}, N={n}), LID k={lid_ks}, mean P over subsets'),
#            'n_train': int(n), 'n_geom': int(n_geom), 'n_subsets': len(subsets),
#            'lid_ks': list(lid_ks), 'seed': int(seed),
#            'beta_grid': [float(b) for b in beta_grid],
#            'lid': lid.mean(axis=0).tolist(), 'slope': slope.mean(axis=0).tolist(),
#            'product': P.tolist(),
#            'product_std': product.std(axis=0).tolist(),
#            'lid_per_subset': lid.tolist(), 'slope_per_subset': slope.tolist(),
#            'beta_star_per_subset': [beta_from_proxy_curve(beta_grid, p)[0] for p in product],
#            'beta_star': beta_hat, 'p_end': p_end, 'fallback_used': fallback}
#     print(f'[radial] mean-curve beta* = {beta_hat:+.2f} (fallback={fallback}); per-subset '
#           f'beta*: {rec["beta_star_per_subset"]}', flush=True)
#     os.makedirs(path, exist_ok=True)
#     with open(cache, 'w') as f:
#         json.dump(rec, f, indent=2)
#     return rec['beta_star'], rec
#
#
# def evaluate_Maha_radial_norm(feature_id_train, feature_id_val, feature_ood,
#                               train_labels, path, beta=None, n_classes=None):
#     """Mahalanobis on radially rescaled features phi_beta (Janiak et al., 2025,
#     arXiv:2510.15202). beta = 0 / 1 recover evaluate_Mahalanobis /
#     evaluate_Mahalanobis_norm; beta = None selects it with select_beta_id_only.
#     """
#     if n_classes is None:
#         n_classes = int(train_labels.max()) + 1
#     if beta is None:
#         beta, _ = select_beta_id_only(feature_id_train, train_labels, path)
#         print(f'[radial] ID-only selected beta = {beta}')
#
#     tag = f'maha_radial_b{beta:+.2f}'
#     mean_path = os.path.join(path, f'{tag}_mean.npy')
#     prec_path = os.path.join(path, f'{tag}_prec.npy')
#
#     if os.path.exists(mean_path) and os.path.exists(prec_path):
#         mean, prec = np.load(mean_path), np.load(prec_path)
#     else:
#         print(f'[radial] fitting class means + tied covariance at beta={beta}...')
#         ftr = radial_scale(feature_id_train, beta)
#         train_means, centered = [], []
#         for i in tqdm(range(n_classes)):
#             fs = ftr[train_labels == i]
#             m = fs.mean(axis=0) if len(fs) else np.zeros(ftr.shape[1])
#             train_means.append(m)
#             if len(fs):
#                 centered.append(fs - m)
#         ec = EmpiricalCovariance(assume_centered=True)
#         ec.fit(np.concatenate(centered).astype(np.float64))
#         mean, prec = np.array(train_means), ec.precision_
#         np.save(mean_path, mean)
#         np.save(prec_path, prec)
#         del ftr, centered
#
#     mean_t = torch.from_numpy(mean).cuda().double()
#     prec_t = torch.from_numpy(prec).cuda().double()
#     mp = mean_t @ prec_t
#     mq = (mp * mean_t).sum(-1)
#
#     def _score(feats):
#         z = torch.from_numpy(radial_scale(feats, beta)).cuda().double()
#         out = []
#         for i in range(0, z.shape[0], 4096):
#             f = z[i:i + 4096]
#             d = ((f @ prec_t) * f).sum(-1, keepdim=True) - 2.0 * (f @ mp.T) + mq
#             out.append((-d.min(dim=1).values).cpu().numpy())
#         return np.concatenate(out)
#
#     score_id_path = os.path.join(path, f'{tag}_id_scores.npy')
#     if os.path.exists(score_id_path):
#         score_id = np.load(score_id_path)
#     else:
#         score_id = _score(feature_id_val)
#         np.save(score_id_path, score_id)
#     return score_id, _score(feature_ood)


# ── MahaVar (Kim & Yoon, 2026) ────────────────────────────────────────────────

# alpha grid of the reference implementation (external/mahavar/run_experiment_fixed.ipynb, ALPHA_GRID)
MAHAVAR_ALPHA_GRID = (
    0.0,
    0.0001, 0.0003, 0.0005,
    0.001, 0.002, 0.003, 0.005, 0.007,
    0.01, 0.012, 0.015, 0.02, 0.03, 0.05,
    0.07, 0.1, 0.15, 0.2, 0.3, 0.5,
    0.7, 1.0, 2.0, 5.0, 10.0,
)


def mahavar_moments(feats, mean, prec, topk=None, batch_size=4096):
    """Per-sample min and variance of the class-wise squared Mahalanobis distances
    (MahaVar, arXiv:2605.14413, Eq. 5/9), over the ``topk`` nearest classes (all C
    when None). ``feats`` must be L2-normalised. The variance is the unbiased one
    (ddof=1), as torch's ``mah.var(dim=1)`` in the reference ``score_ours_l2``.
    """
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    mean_t = torch.as_tensor(mean, dtype=torch.float64, device=dev)
    prec_t = torch.as_tensor(prec, dtype=torch.float64, device=dev)
    pm = mean_t @ prec_t                          # (C, D)  P mu_c
    mpm = (pm * mean_t).sum(-1)                   # (C,)    mu_c^T P mu_c
    d_min, var = [], []
    for s in range(0, len(feats), batch_size):
        x = torch.as_tensor(feats[s:s + batch_size], dtype=torch.float64, device=dev)
        d = ((x @ prec_t) * x).sum(-1, keepdim=True) - 2.0 * x @ pm.T + mpm
        if topk is not None and topk < d.shape[1]:
            d = torch.topk(d, topk, dim=1, largest=False).values
        d_min.append(d.min(1).values.cpu())
        # Explicit two-pass variance: torch 1.13's CUDA var(dim) is off by ~1e-8
        # relative in float64 (exact on CPU), so this keeps scores device-independent.
        var.append(((d - d.mean(1, keepdim=True)) ** 2).sum(1).div(d.shape[1] - 1).cpu())
    return torch.cat(d_min).numpy(), torch.cat(var).numpy()


def select_mahavar_alpha(mom_id, mom_ood, grid=MAHAVAR_ALPHA_GRID):
    """Reference ``tune_alpha_maha``: the grid alpha with the highest AUROC of
    -dmin + alpha * var (ID = positive), first one kept on ties (strict >)."""
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([np.ones(mom_id.shape[1]), np.zeros(mom_ood.shape[1])])
    best_alpha, best_auroc = 0.0, 0.0
    for alpha in grid:
        s = np.concatenate([-mom_id[0] + alpha * mom_id[1], -mom_ood[0] + alpha * mom_ood[1]])
        auroc = roc_auc_score(y, s)
        if auroc > best_auroc:
            best_auroc, best_alpha = auroc, alpha
    return float(best_alpha), float(best_auroc)


def evaluate_MahaVar(feature_id_train, feature_id_val, feature_ood, train_labels, path,
                     tune, reg=1e-3, topk=None, info=None):
    """MahaVar (Kim & Yoon, 2026, arXiv:2605.14413, Eq. 9), following the authors'
    code (external/mahavar/ood_methods.py, compute_class_stats_l2 / score_ours_l2):

        S(x) = -min_c d_c(x) + alpha * Var_c[d_c(x)]      (Var unbiased, ddof=1)

    with d_c the squared Mahalanobis distance on L2-normalised (non-centred)
    features, class means and the tied covariance (1/N) + ``reg`` * I (their fixed
    eps = 1e-3 on the diagonal). alpha = 0 is the ridge-regularised Maha++.

    ``tune=(tune_mask, feature_ood_tune)`` (required) runs the reference protocol
    (OpenOOD v1.5): alpha is picked from MAHAVAR_ALPHA_GRID by AUROC of the ID rows
    ``tune_mask`` (OpenOOD val_imagenet, 5k) vs ``feature_ood_tune`` (val_openimage_o,
    1,763), and the ID scores are returned for the remaining rows only (test_imagenet,
    45k), so the tuning images never enter the ID test. There is no fixed-alpha mode.
    ``info`` (a dict), if given, receives alpha / val AUROC / ID-row counts.
    """
    fit_path = os.path.join(path, f'mahavar_fit_reg{reg:g}.npz')
    if os.path.exists(fit_path):
        fit = np.load(fit_path)
        mean, prec = fit['mean'], fit['prec']
    else:
        print(f'[MahaVar] Fitting class means + tied covariance (norm, reg={reg:g})...')
        feats = feature_id_train / np.linalg.norm(feature_id_train, axis=-1, keepdims=True)
        n_classes = int(train_labels.max()) + 1
        mean = np.stack([feats[train_labels == c].mean(axis=0) for c in range(n_classes)])
        feats -= mean[train_labels]
        cov = feats.T @ feats / len(feats)
        del feats
        prec = np.linalg.inv(cov + reg * np.eye(len(cov)))
        np.savez(fit_path, mean=mean, prec=prec)

    l2n = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    tag = 'all' if topk is None else f'k{topk}'
    prefix = os.path.join(path, f'mahavar_reg{reg:g}_{tag}_ddof1')

    mom_id_path = prefix + '_id_moments.npy'      # over all cached ID-test rows
    if os.path.exists(mom_id_path):
        mom_id = np.load(mom_id_path)
    else:
        mom_id = np.stack(mahavar_moments(l2n(feature_id_val), mean, prec, topk=topk))
        np.save(mom_id_path, mom_id)
    if len(mom_id[0]) != len(feature_id_val):
        raise RuntimeError(f'{mom_id_path} has {len(mom_id[0])} rows, ID test has {len(feature_id_val)}')
    mom_ood = np.stack(mahavar_moments(l2n(feature_ood), mean, prec, topk=topk))

    tune_mask, feature_ood_tune = tune
    tune_mask = np.asarray(tune_mask, dtype=bool)
    mom_ood_tune = np.stack(mahavar_moments(l2n(feature_ood_tune), mean, prec, topk=topk))
    alpha, val_auroc = select_mahavar_alpha(mom_id[:, tune_mask], mom_ood_tune)
    with open(prefix + '_openood_alpha.json', 'w') as fh:
        _json.dump({'alpha': alpha, 'val_auroc': val_auroc,
                    'n_id_tune': int(tune_mask.sum()), 'n_ood_tune': int(len(feature_ood_tune)),
                    'n_id_test': int((~tune_mask).sum()), 'grid': list(MAHAVAR_ALPHA_GRID)},
                   fh, indent=2)
    mom_id = mom_id[:, ~tune_mask]
    print(f'[MahaVar] reg={reg:g} {tag}: alpha={alpha:g} (OpenOOD val AUROC '
          f'{100 * val_auroc:.2f}%), {mom_id.shape[1]} ID-test rows')
    if info is not None:
        info.update({'alpha': float(alpha), 'n_id_test': int(mom_id.shape[1]),
                     'alpha_val_auroc': val_auroc, 'alpha_selection': 'openood_v1.5_val',
                     'n_id_tune': int(tune_mask.sum())})
    return -mom_id[0] + alpha * mom_id[1], -mom_ood[0] + alpha * mom_ood[1]


# ── X-Mahalanobis (NeurIPS 2025) ──────────────────────────────────────────────

def evaluate_XMaha(train_inter_path, layer_feats_val, layer_feats_ood,
                   train_labels, path, n_classes=None, cache_suffix='',
                   final_norm=None):
    """X-Mahalanobis (NeurIPS 2025), post-hoc on a frozen backbone.

    Port of the ``para == '_XMaha'`` branch of ``Trainer.test`` in
    ``external/X-Maha/train.py`` (lines 829-1010):

        g_l(x) = f_l(x) / ||f_l(x)||
        w_l    = tr Cov(g_l) / sum_j tr Cov(g_j)     (= sum of SVD values, train.py:858-881)
        phi(x) = sum_l w_l g_l(x)                    (train.py:890-897)
        S(x)   = -min_c (phi - mu_c)^T Prec (phi - mu_c), tied EmpiricalCovariance

    Upstream's PEFT fine-tuning and its CLIP-similarity term (off for the
    IN21K ViT, train.py:815-816) are not used.

    ``final_norm=None`` (method ``XMaha``) fuses the cached layers as stored:
    raw block CLS tokens plus 'norm' (13 layers for ViT-B). ``final_norm =
    {'weight', 'bias', 'eps'}`` (method ``XMaha_ln``) is upstream-faithful: the
    final LayerNorm is applied to every block's CLS token as in
    ``external/X-Maha/models/peft_vit.py:425`` and 'norm' is dropped (12 layers).
    For avg-pooled ViTs (EVA-02, BEiT-v2) the caller passes ``model.fc_norm``:
    the cached block features are patch-token means, so this is the same
    per-block pre-logit map. X-Maha's weighted sum needs every fused layer to
    have the same width; heterogeneous backbones (CNN stages, Swin) raise.
    """
    import json

    if n_classes is None:
        n_classes = int(train_labels.max()) + 1

    names_path = os.path.join(train_inter_path, 'layer_names.json')
    if not os.path.exists(names_path):
        raise FileNotFoundError(
            f'layer_names.json not found in {train_inter_path}. '
            f'Run extract_intermediate_features() first.'
        )
    with open(names_path) as f:
        layer_names = json.load(f)
    L = len(layer_names)
    assert len(layer_feats_val) == L, \
        f'Expected {L} val-layer arrays, got {len(layer_feats_val)}'
    assert len(layer_feats_ood) == L, \
        f'Expected {L} OOD-layer arrays, got {len(layer_feats_ood)}'

    os.makedirs(path, exist_ok=True)
    fp = mm_pp_fingerprint(train_inter_path, train_labels, layer_names)['sha256']

    if final_norm is not None:
        # Upstream-faithful mode: ln_post on every block's CLS, 'norm' dropped
        # (it equals LN(block_last CLS), already in the pool).
        keep = [l for l, n in enumerate(layer_names) if n.startswith('block_')]
        if not keep:
            raise ValueError('[X-Maha] final_norm given but no block_* layers in cache.')
        layer_names     = [layer_names[l] for l in keep]
        layer_feats_val = [layer_feats_val[l] for l in keep]
        layer_feats_ood = [layer_feats_ood[l] for l in keep]
        L = len(layer_names)
        ln_w = np.asarray(final_norm['weight'], dtype=np.float64)
        ln_b = np.asarray(final_norm['bias'], dtype=np.float64)
        ln_eps = float(final_norm['eps'])
        print(f'[X-Maha] Upstream-faithful mode: final LayerNorm on {L} pooled block features.')

    D_vals = sorted({int(f.shape[1]) for f in layer_feats_val})
    if len(D_vals) != 1:
        raise ValueError(f'[X-Maha] needs layers of one width (weighted sum); got widths {D_vals}. '
                         f'Heterogeneous backbones are not evaluated with X-Maha.')
    D_fused = D_vals[0]

    def _prep(feats, chunk=100000):
        """(Optional final LayerNorm, then) L2 normalisation, in place, chunked."""
        for s in range(0, feats.shape[0], chunk):
            x = feats[s:s + chunk]
            if final_norm is not None:
                x -= x.mean(axis=-1, keepdims=True)
                x /= np.sqrt((x * x).mean(axis=-1, keepdims=True) + ln_eps)
                x *= ln_w
                x += ln_b
            x /= np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-10)
        return feats

    def _load_train_layer(layer_name):
        """Concatenated, L2-normalised training features for one layer."""
        parts = sorted(
            [fn for fn in os.listdir(train_inter_path)
             if fn.startswith(f'layer_{layer_name}_features_') and fn.endswith('.npy')],
            key=lambda x: int(x.split('_')[-1].replace('.npy', ''))
        )
        if not parts:
            raise FileNotFoundError(
                f'No training features for {layer_name} in {train_inter_path}')
        f_l = np.concatenate(
            [np.load(os.path.join(train_inter_path, p)) for p in parts], axis=0
        ).astype(np.float64)
        return _prep(f_l)

    # ── Step 2: per-layer variance weights (cached) ──────────────────────────
    tag        = f'xmaha{"_ln" if final_norm is not None else ""}{cache_suffix}'
    trace_path = os.path.join(path, f'{tag}_layer_traces.npy')
    meta_path  = os.path.join(path, f'{tag}_meta.json')
    meta_ok    = False
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta_ok = _json.load(f).get('sha256') == fp
        except Exception:
            meta_ok = False

    if meta_ok and os.path.exists(trace_path):
        traces = np.load(trace_path)
    else:
        if os.path.exists(trace_path):
            print('[X-Maha] Layer-trace cache stale (fingerprint mismatch) — refitting.')
        traces = np.zeros(L, dtype=np.float64)
        for l, layer_name in enumerate(layer_names):
            print(f'[X-Maha] Layer {l+1}/{L} ({layer_name}): total variance...', flush=True)
            f_l = _load_train_layer(layer_name)
            f_l -= f_l.mean(axis=0)                  # global centering, as upstream
            traces[l] = float(np.einsum('ij,ij->', f_l, f_l) / f_l.shape[0])
            del f_l
        np.save(trace_path, traces)

    weights = traces / traces.sum()
    print(f'[X-Maha] Layer traces:  {traces.round(6)}')
    print(f'[X-Maha] Layer weights: {weights.round(4)}')

    # ── Step 3: additive fusion over layers of one width ─────────────────────
    print(f'[X-Maha] Additive fusion over {L} layers (dim={D_fused}).')
    fused_tag = tag

    mean_path      = os.path.join(path, f'{fused_tag}_means.npy')
    prec_path      = os.path.join(path, f'{fused_tag}_prec.npy')
    id_score_path  = os.path.join(path, f'{fused_tag}_id_scores.npy')
    fit_meta_path  = os.path.join(path, f'{fused_tag}_fit_meta.json')

    fit_ok = False
    if os.path.exists(fit_meta_path):
        try:
            with open(fit_meta_path) as f:
                fit_ok = _json.load(f).get('sha256') == fp
        except Exception:
            fit_ok = False
    if (os.path.exists(mean_path) or os.path.exists(prec_path)) and not fit_ok:
        print('[X-Maha] Fused caches stale (fingerprint mismatch) — refitting; '
              'stale ID scores discarded.')
        for p in (mean_path, prec_path, id_score_path):
            if os.path.exists(p):
                os.remove(p)

    # ── Step 4: fused class means + tied empirical precision ─────────────────
    if os.path.exists(mean_path) and os.path.exists(prec_path):
        print('[X-Maha] Loading cached fused class means + precision...')
        fused_means = np.load(mean_path)
        prec_fused  = np.load(prec_path)
    else:
        N_train     = len(train_labels)
        fused_train = np.zeros((N_train, D_fused), dtype=np.float64)
        for l, layer_name in enumerate(layer_names):
            print(f'[X-Maha] Layer {layer_name}: loading train features '
                  f'(w={weights[l]:.4f})...', flush=True)
            f_l = _load_train_layer(layer_name)
            fused_train += weights[l] * f_l
            del f_l

        fused_means = np.zeros((n_classes, D_fused), dtype=np.float64)
        for c in tqdm(range(n_classes), desc='[X-Maha] class means'):
            rows = fused_train[train_labels == c]
            if len(rows) > 0:
                fused_means[c] = rows.mean(axis=0)

        # Class-center in place, chunked: `fused_train -= fused_means[train_labels]`
        # would materialise a second [N_train, D_fused] float64 array.
        for start in range(0, N_train, 100000):
            stop = min(start + 100000, N_train)
            fused_train[start:stop] -= fused_means[train_labels[start:stop]]
        print(f'[X-Maha] Empirical covariance (no shrinkage) on all {N_train} '
              f'training samples...', flush=True)
        ec = EmpiricalCovariance(assume_centered=True)
        ec.fit(fused_train)
        prec_fused = ec.precision_
        del fused_train

        np.save(mean_path, fused_means)
        np.save(prec_path, prec_fused)
        with open(fit_meta_path, 'w') as f:
            _json.dump({'sha256': fp, 'fused_tag': fused_tag,
                        'n_layers': L, 'layer_names': layer_names,
                        'layer_weights': weights.tolist(),
                        'fit_samples': int(N_train)}, f, indent=2)
    with open(meta_path, 'w') as f:
        _json.dump({'sha256': fp, 'n_layers': L, 'layer_names': layer_names,
                    'layer_traces': traces.tolist()}, f, indent=2)

    # ── Step 5: score ────────────────────────────────────────────────────────
    def _fuse(layer_feats_list):
        N     = layer_feats_list[0].shape[0]
        fused = np.zeros((N, D_fused), dtype=np.float64)
        for l in range(L):
            fused += weights[l] * _prep(layer_feats_list[l].astype(np.float64))
        return fused

    if os.path.exists(id_score_path):
        score_id = np.load(id_score_path)
    else:
        print('[X-Maha] Computing ID val scores...')
        score_id = _fast_maha_scores(_fuse(layer_feats_val), fused_means, prec_fused)
        np.save(id_score_path, score_id)

    print('[X-Maha] Computing OOD scores...')
    score_ood = _fast_maha_scores(_fuse(layer_feats_ood), fused_means, prec_fused)

    return score_id, score_ood


# ── Ours: MM++ / LSF (multi-layer Mahalanobis++) ──────────────────────────────

MM_PP_META = 'mm_pp_cache_meta.json'


def mm_pp_fingerprint(train_inter_path, train_labels, layer_names):
    """SHA-256 of the train labels, layer names and shard sizes a set of MM++ caches was fit on."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(train_labels)).tobytes())
    h.update(_json.dumps(list(layer_names)).encode())
    for ln in layer_names:
        parts = sorted(
            [fn for fn in os.listdir(train_inter_path)
             if fn.startswith(f'layer_{ln}_features_') and fn.endswith('.npy')],
            key=lambda x: int(x.split('_')[-1].replace('.npy', '')))
        for fn in parts:
            st = os.stat(os.path.join(train_inter_path, fn))
            h.update(f'{fn}:{st.st_size}'.encode())
    return {'sha256': h.hexdigest(),
            'n_train': int(len(train_labels)),
            'n_layers': len(layer_names)}


def mm_pp_caches_valid(path, train_inter_path, train_labels, layer_names,
                       extra=('mean', 'prec')):
    """True iff every layer's ``mm_pp_{layer}_{extra}.npy`` exists and MM_PP_META matches the data fingerprint."""
    for ln in layer_names:
        for k in extra:
            if not os.path.exists(os.path.join(path, f'mm_pp_{ln}_{k}.npy')):
                return False
    meta_p = os.path.join(path, MM_PP_META)
    if not os.path.exists(meta_p):
        return False          # legacy cache of unknown provenance -> distrust
    try:
        with open(meta_p) as f:
            stored = _json.load(f)
    except Exception:
        return False
    return stored.get('sha256') == mm_pp_fingerprint(
        train_inter_path, train_labels, layer_names)['sha256']


def mm_pp_write_meta(path, train_inter_path, train_labels, layer_names):
    """Write the training-data fingerprint (MM_PP_META) next to the per-layer caches."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, MM_PP_META), 'w') as f:
        _json.dump(mm_pp_fingerprint(train_inter_path, train_labels, layer_names),
                   f, indent=2)


def _effective_rank(eigvals):
    """exp(Shannon entropy) of a normalised eigenvalue spectrum."""
    eigvals = eigvals[eigvals > 0]
    eigvals = eigvals / eigvals.sum()
    return float(np.exp(-np.dot(eigvals, np.log(eigvals))))


def fit_mmpp_layer_stats(train_inter_path, train_labels, path, n_classes=None):
    """Fit and cache the per-layer MM++ statistics read by the layer selection.

    For every cached layer l, on L2-normalised training features:
      mm_pp_{l}_mean.npy  class means                               [C, D]
      mm_pp_{l}_prec.npy  tied Ledoit-Wolf precision                [D, D]
      mm_pp_{l}_er.npy    effective rank of the within-class cov    (diagnostic)
      mm_pp_{l}_er_b.npy  effective rank of the class-mean cov      (diagnostic)
    and the training-data fingerprint (MM_PP_META) that validates them.
    Layers whose caches are already valid are skipped.
    """
    from sklearn.covariance import LedoitWolf

    train_labels = np.asarray(train_labels)
    if n_classes is None:
        n_classes = int(train_labels.max()) + 1
    with open(os.path.join(train_inter_path, 'layer_names.json')) as f:
        layer_names = _json.load(f)
    os.makedirs(path, exist_ok=True)
    caches_ok = mm_pp_caches_valid(path, train_inter_path, train_labels, layer_names,
                                   extra=('mean', 'prec', 'er', 'er_b'))

    for l, layer_name in enumerate(layer_names):
        if caches_ok:
            break
        tag = os.path.join(path, f'mm_pp_{layer_name}')
        print(f'[MM++] Layer {l+1}/{len(layer_names)} ({layer_name}): '
              f'class means + Ledoit-Wolf...', flush=True)
        f_train = _mmpp_load_train_layer(train_inter_path, layer_name, len(train_labels))
        means = np.zeros((n_classes, f_train.shape[1]), dtype=np.float64)
        for c in range(n_classes):
            rows = f_train[train_labels == c]
            if len(rows):
                means[c] = rows.mean(axis=0)
        for start in range(0, len(f_train), 100000):     # class-centre in place
            f_train[start:start + 100000] -= means[train_labels[start:start + 100000]]
        lw = LedoitWolf(assume_centered=True).fit(f_train)
        er = _effective_rank(np.linalg.eigvalsh(f_train.T @ f_train / len(f_train)))
        centred_means = means - means.mean(axis=0)
        er_b = _effective_rank(np.linalg.eigvalsh(centred_means.T @ centred_means / n_classes))
        np.save(f'{tag}_mean.npy', means)
        np.save(f'{tag}_prec.npy', lw.precision_)
        np.save(f'{tag}_er.npy', er)
        np.save(f'{tag}_er_b.npy', er_b)
        del f_train

    if not caches_ok:
        mm_pp_write_meta(path, train_inter_path, train_labels, layer_names)


def _mmpp_numeric_layer_shards(train_inter_path, layer_name):
    """One layer's feature shard filenames, in numeric (sample) order."""
    prefix = f'layer_{layer_name}_features_'
    parts = [
        fn for fn in os.listdir(train_inter_path)
        if fn.startswith(prefix) and fn.endswith('.npy')
        and fn[len(prefix):-4].isdigit()
    ]
    return sorted(parts, key=lambda fn: int(fn[len(prefix):-4]))


def _mmpp_load_train_layer(train_inter_path, layer_name, n_expected):
    """Concatenated, L2-normalised training features of one layer (length-checked against the labels)."""
    parts = _mmpp_numeric_layer_shards(train_inter_path, layer_name)
    if not parts:
        raise FileNotFoundError(
            f'No training features for {layer_name} in {train_inter_path}')
    features = np.concatenate(
        [np.load(os.path.join(train_inter_path, part)) for part in parts], axis=0)
    if len(features) != n_expected:
        raise RuntimeError(
            f'Training feature/label length mismatch for {layer_name}: '
            f'{len(features)} vs {n_expected}')
    return _mmpp_l2_normalize(features)


def _mmpp_select_by_rank_gap(prec_list, D_arr, K):
    """Paper Alg. 1: the final layer plus the K-1 earlier layers with the largest
    drop Delta_l = H_{l-1}/D_{l-1} - H_l/D_l in within-class relative rank, where
    H_l is the entropy of the tied-covariance spectrum (1 / precision eigenvalues,
    clipped at 1e-8)."""
    H = []
    for prec_l in prec_list:
        eig_cov = (1.0 / np.linalg.eigvalsh(prec_l).clip(min=1e-10)).clip(min=1e-8)
        lam_bar = eig_cov / eig_cov.sum()
        H.append(-float(np.sum(lam_bar * np.log(lam_bar))))
    rank = np.array(H, dtype=np.float64) / D_arr.clip(min=1)
    delta = rank[:-1] - rank[1:]
    print(f'[TopKGating] Relative rank H/D:        {rank.round(6)}')
    print(f'[TopKGating] Rank gaps Delta:          {np.round(delta, 4)}')

    final_idx = len(prec_list) - 1
    candidates = np.arange(len(delta) - 1)          # layers 1..L-2 (delta index + 1)
    extra = np.array([], dtype=int)
    if len(candidates) and K > 1:
        top = np.argsort(delta[candidates])[-min(K - 1, len(candidates)):]
        extra = candidates[top] + 1
    return np.sort(np.unique(np.concatenate([[final_idx], extra]))).astype(int)


def _block_diagonal_precision(precision, block_dims):
    """Precision of the block-diagonal part of the covariance inv(``precision``):
    cross-block covariance is zeroed, each diagonal block is kept and inverted."""
    covariance = np.linalg.inv(precision)
    covariance = 0.5 * (covariance + covariance.T)
    out = np.zeros_like(precision)
    start = 0
    for d in block_dims:
        out[start:start + d, start:start + d] = np.linalg.inv(covariance[start:start + d, start:start + d])
        start += d
    return out


def evaluate_MM_plus_plus_topk_gating(train_inter_path, layer_feats_val, layer_feats_ood,
                                       train_labels, path, n_classes=None, K=2, cache_suffix='',
                                       use_pinv=False, use_ec=False, block_diagonal=False):
    """MM++ (this paper, Alg. 1): Mahalanobis++ on the concatenation of K
    selected L2-normalised layers.

        phi(x) = [f_l(x) / ||f_l(x)||  for l in S],   |S| = K
        S(x)   = -min_c (phi(x) - mu_c)^T Sigma^-1 (phi(x) - mu_c)

    with class means and one tied Ledoit-Wolf covariance fitted on the full
    training set in the concatenated space. Layer set S: the final layer plus
    the K-1 largest within-class rank drops (``_mmpp_select_by_rank_gap``).
    ``use_ec`` / ``use_pinv`` replace
    Ledoit-Wolf with the plain empirical covariance / a pseudo-inverse.
    ``block_diagonal`` (method MM_plus_plus_BD) scores with the same fitted
    covariance after zeroing its cross-layer blocks (``_block_diagonal_precision``).
    Per-layer statistics come from ``fit_mmpp_layer_stats`` (refit when stale).
    """
    from sklearn.covariance import LedoitWolf

    if use_pinv and use_ec:
        raise ValueError('use_pinv and use_ec are mutually exclusive.')
    train_labels = np.asarray(train_labels)
    if n_classes is None:
        n_classes = int(train_labels.max()) + 1

    names_path = os.path.join(train_inter_path, 'layer_names.json')
    if not os.path.exists(names_path):
        raise FileNotFoundError(f'layer_names.json not found in {train_inter_path}.')
    with open(names_path) as f:
        layer_names = _json.load(f)
    L = len(layer_names)

    if not mm_pp_caches_valid(path, train_inter_path, train_labels, layer_names):
        print('[TopKGating] Per-layer caches missing or stale -- refitting...')
        fit_mmpp_layer_stats(train_inter_path, train_labels, path, n_classes=n_classes)
    mean_list = [np.load(os.path.join(path, f'mm_pp_{ln}_mean.npy')).astype(np.float64)
                 for ln in layer_names]
    D_vals = [m.shape[1] for m in mean_list]

    # ── Layer selection ──────────────────────────────────────────────────────
    prec_list = [np.load(os.path.join(path, f'mm_pp_{ln}_prec.npy')).astype(np.float64)
                 for ln in layer_names]
    sel_idx = _mmpp_select_by_rank_gap(prec_list, np.array(D_vals, dtype=np.float64), K)
    sel_str = 'delta_paper'
    del prec_list
    print(f'[TopKGating] Selected layers:          {[layer_names[i] for i in sel_idx]}')

    # ── Cache paths (tag kept identical to the pre-refactor concat caches) ──
    sel_dims  = [D_vals[i] for i in sel_idx]
    D_fused   = sum(sel_dims)
    prec_str  = '_pinv' if use_pinv else ('_ec' if use_ec else '')
    fused_tag = f'mm_pp_topk{K}_{sel_str}_cat_uw{prec_str}{cache_suffix}'
    fused_mean_path  = os.path.join(path, f'{fused_tag}_means.npy')
    fused_prec_path  = os.path.join(path, f'{fused_tag}_prec.npy')
    id_score_path    = os.path.join(path, f'{fused_tag}_id_scores.npy')
    fused_meta_path  = os.path.join(path, f'{fused_tag}_meta.json')

    # Fused stats inherit the per-layer fingerprint: refit them when it changes.
    fp = mm_pp_fingerprint(train_inter_path, train_labels, layer_names)['sha256']
    fused_ok = False
    if os.path.exists(fused_meta_path):
        try:
            with open(fused_meta_path) as f:
                fused_ok = _json.load(f).get('sha256') == fp
        except Exception:
            fused_ok = False
    if (os.path.exists(fused_mean_path) or os.path.exists(fused_prec_path)) and not fused_ok:
        print('[TopKGating] Fused caches stale (fingerprint mismatch) -- refitting.')
        for p in (fused_mean_path, fused_prec_path, id_score_path):
            if os.path.exists(p):
                os.remove(p)

    # ── Fit class means + tied precision in the concatenated space ──────────
    if os.path.exists(fused_mean_path) and os.path.exists(fused_prec_path):
        fused_means = np.load(fused_mean_path)
        prec_fused  = np.load(fused_prec_path)
    else:
        N_train     = len(train_labels)
        fused_train = np.zeros((N_train, D_fused), dtype=np.float64)
        fused_means = np.concatenate([mean_list[l] for l in sel_idx], axis=1)
        col = 0
        for l, d_l in zip(sel_idx, sel_dims):
            print(f'[TopKGating] Layer {layer_names[l]}: loading train features (dim={d_l})...')
            fused_train[:, col:col + d_l] = _mmpp_load_train_layer(
                train_inter_path, layer_names[l], N_train)
            col += d_l

        fused_train -= fused_means[train_labels]          # class-centre in place
        print(f'[TopKGating] Covariance fit on all {N_train} training samples.', flush=True)
        if use_pinv:
            S = fused_train.T @ fused_train / max(N_train - 1, 1)
            prec_fused = np.linalg.pinv(S, rcond=1e-10)
        elif use_ec:
            prec_fused = EmpiricalCovariance(assume_centered=True).fit(fused_train).precision_
        else:
            prec_fused = LedoitWolf(assume_centered=True).fit(fused_train).precision_
        del fused_train
        np.save(fused_mean_path, fused_means)
        np.save(fused_prec_path, prec_fused)
        with open(fused_meta_path, 'w') as f:
            _json.dump({'sha256': fp, 'fused_tag': fused_tag,
                        'lw_fit_samples': int(N_train),
                        'selected_layers': [layer_names[i] for i in sel_idx]}, f, indent=2)

    if block_diagonal:
        # Same fit, cross-layer covariance blocks zeroed; its own ID-score cache.
        prec_fused = _block_diagonal_precision(prec_fused, sel_dims)
        id_score_path = os.path.join(path, f'{fused_tag}_bd_id_scores.npy')

    # ── Score ────────────────────────────────────────────────────────────────
    def _score(layer_feats_list):
        fused = np.concatenate([_mmpp_l2_normalize(layer_feats_list[l]) for l in sel_idx],
                               axis=1)
        return _fast_maha_scores(fused, fused_means, prec_fused)

    if os.path.exists(id_score_path):
        score_id = np.load(id_score_path)
    else:
        score_id = _score(layer_feats_val)
        np.save(id_score_path, score_id)
    return score_id, _score(layer_feats_ood)


# ── Ours: PatchMaha (global + patch-max branches) ─────────────────────────────

def evaluate_PatchMaha(feature_id_train, feature_id_val, feature_ood,
                       patch_id_train, patch_id_val, patch_ood, train_labels, path,
                       tune=None, info=None):
    """PatchMaha: Maha++[F1] (global, s_g) and Maha++[F2] (patch, s_p) fused.

    F1 = the cached pre-logit feature (normed CLS for token-pooled ViTs), F2 =
    per-dim max over the final-normed patch tokens (utils.extract_patchmax_features).

    ``tune=None`` (not val-tuned): uniform sum S = s_g + s_p.

    ``tune=(tune_mask, feature_ood_tune, patch_ood_tune)`` (val-tuned, OpenOOD v1.5):
        S(x) = s_g(x) / sigma_g + s_p(x) / sigma_p
    with sigma_g, sigma_p the standard deviations of s_g, s_p over the whole OpenOOD
    validation set: the ID tuning rows ``tune_mask`` (val_imagenet, 5k) pooled with the
    OOD tuning set (val_openimage_o, 1,763; global / patch-max features given). No grid
    search. ID scores are returned for all rows (the caller keeps the test rows).
    ``info`` receives the sigmas.
    """
    s1_id, s1_ood = evaluate_Mahalanobis_norm(
        feature_id_train, feature_id_val, feature_ood, train_labels, path)

    l2 = lambda x: np.asarray(x, dtype=np.float64) / np.linalg.norm(
        np.asarray(x, dtype=np.float64), axis=-1, keepdims=True).clip(min=1e-10)
    mean_path = os.path.join(path, 'patchmax_mean_norm.npy')
    prec_path = os.path.join(path, 'patchmax_prec_norm.npy')
    if os.path.exists(mean_path) and os.path.exists(prec_path):
        mean, prec = np.load(mean_path), np.load(prec_path)
    else:
        n_classes = int(train_labels.max()) + 1
        f2 = l2(patch_id_train)
        mean = np.zeros((n_classes, f2.shape[1]), dtype=np.float64)
        for c in range(n_classes):
            rows = f2[train_labels == c]
            if len(rows):
                mean[c] = rows.mean(axis=0)
        for start in range(0, len(f2), 100000):          # class-centre in place
            f2[start:start + 100000] -= mean[train_labels[start:start + 100000]]
        prec = EmpiricalCovariance(assume_centered=True).fit(f2).precision_
        del f2
        np.save(mean_path, mean)
        np.save(prec_path, prec)
    score_id_path = os.path.join(path, 'patchmax_maha_id_scores_norm.npy')
    if os.path.exists(score_id_path):
        s2_id = np.load(score_id_path)
    else:
        s2_id = _fast_maha_scores(l2(patch_id_val), mean, prec)
        np.save(score_id_path, s2_id)
    s2_ood = _fast_maha_scores(l2(patch_ood), mean, prec)

    if tune is None:
        if info is not None:
            info.update({'fusion': 'uniform'})
        return s1_id + s2_id, s1_ood + s2_ood

    tune_mask, feature_ood_tune, patch_ood_tune = tune
    tune_mask = np.asarray(tune_mask, dtype=bool)
    _, t1_ood = evaluate_Mahalanobis_norm(            # global branch on the OOD tuning set
        feature_id_train, feature_id_val, feature_ood_tune, train_labels, path)
    t2_ood = _fast_maha_scores(l2(patch_ood_tune), mean, prec)
    sigma_g = float(np.r_[s1_id[tune_mask], t1_ood].std())
    sigma_p = float(np.r_[s2_id[tune_mask], t2_ood].std())
    print(f'[PatchMaha] sigma_g={sigma_g:.4g} sigma_p={sigma_p:.4g} (std over {int(tune_mask.sum())} '
          f'val_imagenet + {len(t1_ood)} val_openimage_o OpenOOD val samples)')
    if info is not None:
        info.update({'fusion': 'sigma_openood_val', 'sigma_g': sigma_g, 'sigma_p': sigma_p,
                     'n_id_tune': int(tune_mask.sum()), 'n_ood_tune': int(len(t1_ood))})
    return s1_id / sigma_g + s2_id / sigma_p, s1_ood / sigma_g + s2_ood / sigma_p
