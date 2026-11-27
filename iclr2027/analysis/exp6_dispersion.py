"""
Exp 6 — OOD-agnostic, ID-only criterion: dispersion of the fused ID score.

Model (multiplicative inflation): a semantic-OOD input's whitened residual is an
inflated copy of an ID residual, so its score S = d2 is distributed as (1+k) S_ID
for some unknown k > 0. Then log S_OOD = log S_ID + log(1+k): a pure location shift
of log S. For a location shift, AUROC is a decreasing function of the spread of
log S_ID; if two candidate scores have log-score distributions of the same shape,
the one with the smaller spread has higher AUROC for EVERY k (no OOD data, no k).

Criteria computed per candidate fused score (anchor alone, every pair [l, norm]):
  icv      = mean(S_ID) / sd(S_ID)                (delta-method ~ 1 / sd(log S))
  sdlog    = sd(log S_ID)
  iqrlog   = IQR(log S_ID)                         (robust spread)
  q95log   = log q95(S_ID) - log q50(S_ID)         (upper-tail spread -> FPR95)
on two kinds of held-out ID data:
  'val_sel'  : the SELECTION half of the ID test set (images unseen by the backbone),
               statistics from all training images  (same split as Exp 5b)
  'train_ho' : a held-out 20% of TRAINING images (seen by the backbone),
               statistics refit on the other 80%
The oracle is the real semantic-OOD gain measured on the EVALUATION half (Exp 5b).
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, log, load_layers, load_labels, get_joint_stats, JointStats,
                    maha_all, quad_at, concat, save_json)

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--work', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis')
ap.add_argument('--half_seed', type=int, default=12345)
ap.add_argument('--n_classes', type=int, default=1000)
ap.add_argument('--skip_train_ho', action='store_true')
a = ap.parse_args()

lay = Layout(a.id_set, a.model)
names = lay.layer_names()
L = len(names); ANC = L - 1
js = get_joint_stats(lay, os.path.join(a.work, f'joint_{a.id_set}_{a.model}.npz'), names)


def disp(S):
    S = np.asarray(S, dtype=np.float64).clip(min=1e-12)
    lg = np.log(S)
    q25, q50, q75, q95 = np.quantile(S, [0.25, 0.5, 0.75, 0.95])
    return dict(mean=float(S.mean()), sd=float(S.std()), icv=float(S.mean() / S.std()),
                sdlog=float(lg.std()), iqrlog=float(np.log(q75) - np.log(q25)),
                q95log=float(np.log(q95) - np.log(q50)))


def criteria_for(jst, feats):
    cov_a, _ = jst.lw_cov([ANC]); P_a = sla.pinvh(cov_a)
    S_a, _ = maha_all(feats[ANC], jst.means[ANC], P_a)
    out = {'anchor': disp(S_a), 'pairs': {}}
    for l in range(L - 1):
        S = [l, ANC]; cov, _ = jst.lw_cov(S); P = sla.pinvh(cov); Dl = jst.dims[l]
        P_aa = sla.pinvh(cov[Dl:, Dl:]); m = jst.fused_means(S)
        dj, cs = maha_all(concat(feats, S), m, P)
        A = quad_at(feats[ANC], jst.means[ANC], P_aa, cs); B = dj - A
        e = disp(dj)
        # matched-filter weight under the inflation model (signal ~ mean): maximise
        # (mA + w mB) / sd(A + w B)  ->  closed form for two correlated terms
        mA, mB = A.mean(), B.mean(); C = np.cov(A, B)
        w = (mB * C[0, 0] - mA * C[0, 1]) / max(mA * C[1, 1] - mB * C[0, 1], 1e-12)
        e['w_star'] = float(w)
        Sw = A + max(w, 0.0) * B
        e['icv_w_star'] = float(Sw.mean() / Sw.std())
        e['id_corrAB'] = float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]))
        out['pairs'][names[l]] = e
    return out


res = {'model': a.model, 'id_set': a.id_set, 'layers': names, 'args': vars(a)}

# ── val selection half ───────────────────────────────────────────────────────
va = load_layers(lay.d('cache_val_inter'), names)
yva = load_labels(lay, 'cache_val')
rng_h = np.random.default_rng(a.half_seed)
sel = np.zeros(len(yva), bool)
for c in range(a.n_classes):
    idx = np.where(yva == c)[0]
    sel[rng_h.choice(idx, len(idx) // 2, replace=False)] = True
res['val_sel'] = criteria_for(js, [f[sel] for f in va])
del va
r = res['val_sel']
log(f'val_sel anchor icv={r["anchor"]["icv"]:.3f} sdlog={r["anchor"]["sdlog"]:.3f}')
for n, e in r['pairs'].items():
    log(f'val_sel {n}: icv={e["icv"]:.3f} sdlog={e["sdlog"]:.3f} iqrlog={e["iqrlog"]:.3f} '
        f'q95log={e["q95log"]:.3f} w*={e["w_star"]:.2f} icv(w*)={e["icv_w_star"]:.3f} corrAB={e["id_corrAB"]:.2f}')

# ── held-out training fold ────────────────────────────────────────────────────
if not a.skip_train_ho:
    tr = load_layers(lay.d('cache_train_inter'), names)
    ytr = load_labels(lay, 'cache_train')
    rng = np.random.default_rng(0)
    ho = np.zeros(len(ytr), bool)
    for c in range(a.n_classes):
        idx = np.where(ytr == c)[0]
        ho[rng.choice(idx, max(1, int(round(0.2 * len(idx)))), replace=False)] = True
    jst = JointStats.build([f[~ho] for f in tr], ytr[~ho], a.n_classes, names)
    res['train_ho'] = criteria_for(jst, [f[ho] for f in tr])
    r = res['train_ho']
    log(f'train_ho anchor icv={r["anchor"]["icv"]:.3f} sdlog={r["anchor"]["sdlog"]:.3f}')
    for n, e in r['pairs'].items():
        log(f'train_ho {n}: icv={e["icv"]:.3f} sdlog={e["sdlog"]:.3f} iqrlog={e["iqrlog"]:.3f} '
            f'q95log={e["q95log"]:.3f}')
save_json(res, os.path.join(a.out, f'exp6_dispersion_{a.id_set}_{a.model}.json'))
